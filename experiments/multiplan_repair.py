"""Consistent repair from a few labeled plans (multi-plan repair) on the 124 TO instances.

Question: minimum-cost repair from ONE target plan is precision-blind.  How much of the
gap closes when the repair must also accept a few more valid plans (and, optionally,
answer a few validity queries)?  All repairs are MINIMUM-COST CONSISTENT repairs
(``cegis_repair.ConsistentRepairSolver``: insertions of target-alphabet actions, plus
an out-of-alphabet insertion that removes a method from the pruned grammar).  A cost
objective is indifferent among its optima, so every arm reports the UNIFORM expectation
over the full optimal pool (enumerated, capped), exactly as the selection experiments do.

Arms (per instance):
  teacher k     target + k valid plans drawn from the gold grammar's generator at lengths
                L-2..L+2 (seeded stream; simulated example plans), k in K_TEACHER.
  queries B     after k plans (k in K_QUERY_BASE), B validity queries chosen by maximal
                disagreement among the current optimal pool (draws at L from pool members);
                each answer becomes a constraint; if the pool empties, re-solve.
  siblings      the benchmark's OTHER plans of the same problem (real data, no simulated
                labels).  Grammar = union of the per-plan pruned grammars; the repair is then
                restricted to the target-pruned grammar (insertions of actions outside the
                target alphabet remove the method there) so that it is evaluated with the same
                estimator and grammar as every other arm.

Evaluation (identical to to_selector / to_selector_exec): gw_L on 200 draws (seed 9001)
from each member's own generator, window validity (60 draws per supported length L-2..L+2),
recall on held-out gold plans (seed 9002, 60 per supported window length) that are NOT
among the 8 teacher plans.  Pools above EVAL_CAP members are evaluated on a seeded
subsample (flagged).

Run:  python -m experiments.multiplan_repair [workers] [name]
"""
from __future__ import annotations

import glob
import json
import multiprocessing as mp
import os
import random
import signal
import statistics
import sys
import time

from tcr.cfg.membership import accepts
from tcr.core.types import Domain, Method
from tcr.data.sas_adapter import load_instance, parse_plan, parse_sas
from tcr.repair.prune import prune_for_plan

from .cegis_repair import OFF, ConsistentRepairSolver, enumerate_optimal
from .to_audit import ROOT, Labeler, restrict_alphabet
from .to_exact import PCFG
from .to_selector import _window

OUT = "results/multiplan_repair.jsonl"
K_TEACHER = (0, 1, 2, 4, 8)
K_QUERY_BASE = (0, 2)
Q_BUDGETS = (1, 2, 4, 8)
POOL_CAP = 300
EVAL_CAP = 60
SOLVE_S = 1200
ENUM_S = 900
CASE_S = 4 * 3600
SIB_K_CAP = 24        # archived protocol; None raises K to the certifying bound (safe_k)
SEEDS = dict(eval=9001, recall=9002, teacher=5001, query=5004, window=9100, subsample=11)


class _Timeout(Exception):
    pass


class Evaluator:
    def __init__(self, lab, L, held, seeds=None):
        self.lab, self.L, self.held = lab, L, held
        self.seeds = dict(SEEDS, **(seeds or {}))
        self.cache = {}

    def member(self, d, key):
        v = self.cache.get(key)
        if v is None:
            L, lab = self.L, self.lab
            pc = PCFG(d, L + 2)
            rng = random.Random(self.seeds["eval"])
            gw = statistics.mean(lab(pc.sample(L, rng)) for _ in range(200))
            ws = []
            for l in _window(L):
                if pc.length_prob(l) > 0:
                    r2 = random.Random(self.seeds["window"] + l)
                    ws.append(statistics.mean(lab(pc.sample(l, r2)) for _ in range(60)))
            rec = statistics.mean(accepts(d, w) for w in self.held) if self.held else None
            v = self.cache[key] = dict(gw_L=gw, gw_window=statistics.mean(ws), recall=rec)
        return v

    def pool(self, pool, complete):
        sub = pool
        if len(pool) > EVAL_CAP:
            sub = random.Random(self.seeds["subsample"]).sample(pool, EVAL_CAP)
        ev = [self.member(d, k) for d, k, _, _ in sub]
        mean = lambda key: (statistics.mean(e[key] for e in ev if e[key] is not None)
                            if any(e[key] is not None for e in ev) else None)
        return dict(pool_size=len(pool), complete=complete, enum_flag=True, evaluated=len(sub),
                    gw_L=mean("gw_L"), gw_window=mean("gw_window"), recall=mean("recall"),
                    gw_L_best=max(e["gw_L"] for e in ev), gw_L_worst=min(e["gw_L"] for e in ev),
                    precise_share=statistics.mean(e["gw_L"] == 1 for e in ev),
                    n_off_mean=statistics.mean(p[3] for p in sub),
                    n_insert_mean=statistics.mean(p[2] for p in sub))


def _solve_pool(S, k_cap=24):
    """Solve, then enumerate the optimum.  Returns (pool or None, r) where r carries the solver
    status (optimal = proved at the current K, global_certified, infeasible_at_k,
    infeasible_certified, stop_reason, kmax, safe_k) and the enumeration status
    (enum_exhausted, enum_cap_reached, enum_interrupted, n_distinct, fallback_used).
    r["complete"] -- every global minimizer is in the pool -- needs a global certificate, an
    exhausted enumeration below the cap, and no fallback.  Earlier versions dropped
    enumerate_optimal's flag and callers rebuilt it as optimal and len(pool) < POOL_CAP, which
    also marked time-cut enumerations complete; records written then are corrected in
    agg_multiplan (complete_of)."""
    r = S.solve(SOLVE_S, k_cap=k_cap)
    st = dict(enum_exhausted=False, enum_cap_reached=False, enum_interrupted=False, n_distinct=0,
              fallback_used=False)
    if r["atoms"] is None:
        return None, dict(r, complete=False, **st)
    pool, _ = enumerate_optimal(S, r["cost"], POOL_CAP, ENUM_S, status=st)
    if not pool:
        pool = [S.apply(r["atoms"])]
        st.update(fallback_used=True, enum_exhausted=False)
    complete = bool(r["global_certified"] and st["enum_exhausted"] and not st["fallback_used"])
    return pool, dict(r, complete=complete, **st)


STATUS_KEYS = ("global_certified", "infeasible_at_k", "infeasible_certified", "stop_reason",
               "kmax", "safe_k", "enum_exhausted", "enum_cap_reached", "enum_interrupted", "n_distinct",
               "fallback_used")


def status_of(r):
    """The solver/enumeration status fields of a _solve_pool result, for serialization."""
    return {k: r.get(k) for k in STATUS_KEYS}


def query_arm(S, pool, r, k, labeled, lab, ev, L, qseed, budgets=None, out=None):
    """Disagreement queries within the current optimal pool; each answer becomes a constraint and
    an empty pool triggers a re-solve.  Returns (rows at each budget reached, stop record).

    A row is written only after its label is incorporated and a consistent pool exists, so a
    missing budget means the loop stopped first.  stop = dict(answered, reason, satisfies_all)
    with reason budget | no_candidates | resolve_failed, and satisfies_all False when the
    last pool predates the last answer (a failed re-solve).  Filtering keeps completeness only
    if the filtered pool was complete; a re-solve takes its own flag."""
    budgets = budgets or Q_BUDGETS
    qrng = random.Random(qseed)
    accc, pcs = {}, {}

    def acc(p, w):
        v = accc.get((p[1], w))
        if v is None:
            v = accc[(p[1], w)] = accepts(p[0], w)
        return v

    rows, complete = [], r["complete"]
    q, resolves, n_pos, reason, ok = 0, 0, 0, "budget", True
    while q < max(budgets):
        mem = pool if len(pool) <= 40 else qrng.sample(pool, 40)
        cand = set()
        for p in mem:
            pc = pcs.get(p[1]) or pcs.setdefault(p[1], PCFG(p[0], L + 2))
            for _ in range(10):
                w = pc.sample(L, qrng)
                if w is not None and w not in labeled:
                    cand.add(w)
        if not cand:
            reason = "no_candidates"
            break
        cand = sorted(cand)
        qrng.shuffle(cand)
        cand = cand[:200]
        best, bs = cand[0], -1
        for w in cand:
            a = sum(acc(p, w) for p in pool)
            sc = min(a, len(pool) - a)
            if sc > bs:
                bs, best = sc, w
        y = lab(best)
        q += 1
        n_pos += y
        labeled[best] = y
        S.add_word(best, y)
        pool = [p for p in pool if acc(p, best) == y]
        if not pool:
            resolves += 1
            pool, r = _solve_pool(S)
            if pool is None:
                reason, ok = "resolve_failed", False
                break
            complete = r["complete"]
        if q in budgets:
            row = dict(k=k, B=q, cost=r["cost"], resolves=resolves, n_valid_answers=n_pos, **status_of(r))
            row.update(ev.pool(pool, complete))
            rows.append(row)
            if out is not None:
                out["pool"] = pool
    return rows, dict(answered=q, reason=reason, satisfies_all=ok, resolves=resolves,
                      positive_answers=[w for w, y in labeled.items() if y])


def _union_prune(flawed, plans):
    keep, comps = {}, set()
    for p in plans:
        d = prune_for_plan(flawed, p)
        for m in d.methods:
            keep[m.mid] = m
        comps |= set(d.compounds)
    order = [m for m in flawed.methods if m.mid in keep]
    prims = set().union(*[set(p) for p in plans])
    return Domain(frozenset(prims), frozenset(comps) | {flawed.initial}, tuple(order), flawed.initial)


def _restrict_to(rep: Domain, pf: Domain, alpha):
    """Repaired bodies for the target-pruned methods; other actions act as OFF."""
    body = {m.mid: m.body for m in rep.methods}
    ms = []
    for m in pf.methods:
        b = body.get(m.mid)
        if b is None:                       # removed by the union repair (cannot happen) -> OFF
            b = m.body + (OFF,)
        b = tuple(x if (x in alpha or x not in rep.primitives) else OFF for x in b)
        ms.append(Method(m.mid, m.head, b))
    full = Domain(pf.primitives | {OFF}, pf.compounds, tuple(ms), pf.initial)
    return restrict_alphabet(full, alpha)


def run_case(name, arms=("teacher", "queries", "siblings")):
    t0 = time.time()
    inst = load_instance(f"{ROOT}/{name}", name=name)
    T, L = inst.target, len(inst.target)
    alpha = set(T)
    pf = prune_for_plan(inst.flawed, T)
    pg = prune_for_plan(inst.gold, T)
    pcg = PCFG(pg, L + 2)
    lab = Labeler(inst.gold, alpha)
    ls = [l for l in _window(L) if pcg.length_prob(l) > 0]
    trng = random.Random(SEEDS["teacher"])
    teach, tries = [], 0
    while len(teach) < max(K_TEACHER) and tries < 4000:
        tries += 1
        w = pcg.sample(trng.choice(ls), trng)
        if w is not None and w != T and w not in teach:
            teach.append(w)
    erng = random.Random(SEEDS["recall"])
    held = []
    for l in ls:
        held += [pcg.sample(l, erng) for _ in range(60)]
    held = [w for w in held if w is not None and w != T and w not in set(teach)]
    ev = Evaluator(lab, L, held)
    rec = dict(name=name, domain=name.split("/")[0], problem=name.rsplit("/", 1)[0], L=L,
               pruned_methods=len(pf.methods), n_teacher_available=len(teach), n_heldout=len(held),
               teacher=[], queries=[], siblings=None)

    # ---- teacher arm
    for k in (K_TEACHER if "teacher" in arms else ()):
        if k > len(teach):
            break
        S = ConsistentRepairSolver(pf, alpha)
        S.add_word(T, True)
        for w in teach[:k]:
            S.add_word(w, True)
        ts = time.time()
        pool, r = _solve_pool(S)
        row = dict(k=k, cost=r["cost"], optimal=r["optimal"], seconds=round(time.time() - ts, 1), **status_of(r))
        if pool is not None:
            row.update(ev.pool(pool, r["complete"]))
        rec["teacher"].append(row)

    # ---- query arm (disagreement within the current optimal pool)
    for k in (K_QUERY_BASE if "queries" in arms else ()):
        if k > len(teach):
            break
        S = ConsistentRepairSolver(pf, alpha)
        S.add_word(T, True)
        labeled = {T: True}
        for w in teach[:k]:
            S.add_word(w, True)
            labeled[w] = True
        pool, r = _solve_pool(S)
        if pool is None:
            continue
        rows, stop = query_arm(S, pool, r, k, labeled, lab, ev, L, SEEDS["query"])
        rec["queries"] += rows
        rec.setdefault("query_stop", {})[str(k)] = stop

    # ---- real sibling plans of the same problem
    d = f"{ROOT}/{name}"
    model = parse_sas(f"{d}/out-fuzzed.sas")
    sibs = []
    for sd in sorted(glob.glob(os.path.dirname(d) + "/plan-*")):
        if sd != d and os.path.exists(sd + "/plan"):
            try:
                w = parse_plan(sd + "/plan", model)
            except KeyError:
                continue
            if accepts(restrict_alphabet(inst.gold, set(w)), w):
                sibs.append(w)
    if sibs and "siblings" in arms:
        plans = [T] + sibs
        pu = _union_prune(inst.flawed, plans)
        ua = set().union(*[set(p) for p in plans])
        S = ConsistentRepairSolver(pu, ua)
        for w in plans:
            S.add_word(w, True)
        ts = time.time()
        r = S.solve(SOLVE_S, k_cap=SIB_K_CAP)
        row = dict(n_siblings=len(sibs), union_methods=len(pu.methods), cost=r["cost"], optimal=r["optimal"])
        if r["atoms"] is not None:
            st = dict(fallback_used=False)
            upool, comp = enumerate_optimal(S, r["cost"], POOL_CAP, ENUM_S, status=st)
            if not upool:
                upool, st["fallback_used"] = [S.apply(r["atoms"])], True
            comp = bool(comp and r["global_certified"] and not st["fallback_used"])
            row.update(status_of(dict(r, **st)))
            seen = {}
            for dd, key, ni, no in upool:
                rd = _restrict_to(dd, pf, alpha)
                k2 = tuple(sorted((m.mid, m.body) for m in rd.methods))
                seen.setdefault(k2, (rd, k2, ni, no))
            restricted = list(seen.values())
            assert all(accepts(x[0], T) for x in restricted)
            row.update(ev.pool(restricted, comp))
            row["union_pool_size"] = len(upool)
        row["seconds"] = round(time.time() - ts, 1)
        rec["siblings"] = row
    rec["labeler"] = dict(n_labeled=len(lab.cache), spot_checked=lab.spot_checked, spot_disagree=lab.spot_disagree)
    rec["stage"] = "ok"
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def _work(name):
    signal.signal(signal.SIGALRM, lambda s, f: (_ for _ in ()).throw(_Timeout()))
    signal.alarm(CASE_S)
    t0 = time.time()
    try:
        rec = run_case(name)
    except _Timeout:
        rec = dict(name=name, stage="timeout")
    except Exception as e:  # noqa: BLE001
        rec = dict(name=name, stage="error", error=f"{type(e).__name__}: {str(e)[:300]}")
    finally:
        signal.alarm(0)
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


if __name__ == "__main__":
    names = sorted(json.loads(l)["name"] for l in open("results/to_selector_exec.jsonl")
                   if json.loads(l)["stage"] == "ok")
    if len(sys.argv) > 2:
        names = [n for n in names if n == sys.argv[2]]
    done = {json.loads(l)["name"] for l in open(OUT)} if os.path.exists(OUT) else set()
    todo = [n for n in names if n not in done]
    print(len(todo), "cases", flush=True)
    with open(OUT, "a") as f, mp.Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8, maxtasksperchild=1) as p:
        for rec in p.imap_unordered(_work, todo):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(rec["name"], rec["stage"], rec["seconds"], flush=True)
