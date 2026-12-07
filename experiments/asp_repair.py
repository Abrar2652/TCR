"""Exact enumeration of minimum-cost target-valid TO repairs (ASP / clingo).

EDIT SPACE (the incumbent's): insert terminals of the target alphabet anywhere
in existing method bodies of the PRUNED flawed grammar; no deletion, reordering
or new methods.  COST = number of inserted terminal occurrences.

ENCODING.  CYK-style derivability of target[i..j) with one choice variable per
(method, slot, k-th inserted terminal).  A method with body b1..bk is the
element sequence  slot0 b1 slot1 ... bk slotk.  An insertion applies to EVERY
use of the method (this coupling is what makes the problem NP-hard and what a
per-use error-correcting parser would get wrong).

    ins(M,S,J,T)      J-th inserted terminal of slot S of method M is T
    sd(M,S,I,X)       slot content equals target[I..X)
    seq(M,E,I,J)      elements E.. of M derive target[I..J)
    d(A,I,J)          compound A derives target[I..J)

COMPLETENESS.  With at most K insertions per slot the optimum c_K is exact as
soon as K >= c_K (no repair of cost <= c_K can put more than c_K terminals in
one slot).  ``min_cost_repairs`` raises K until that holds, then enumerates ALL
optimal models (opt-mode=optN, projected on ins/4).  Distinct ins-assignments
that yield the same repaired bodies (e.g. inserting t before vs after an
existing t) are deduplicated by the repaired method bodies.

SOLVER.  Optimization is core-guided (clasp ``--opt-strategy=usc``).  The first
runs used the default branch-and-bound, which found optimal models quickly
but could not PROVE optimality within the time limit on 46 instances; the
core-guided strategy proves the same optima in seconds.  The strategy changes
running time only: optimum and complete pools are identical (tests compare
both strategies with the brute force).

Result flags: exact_cost (K >= cost reached), complete_pool (enumeration
finished within the model cap and time limit).  Pools that are not complete are
labeled CAPPED and must not be described as M*.
"""
from __future__ import annotations

import time

import clingo

from tcr.core.types import Domain, Method

PROGRAM = """
pos(0..n).
{ ins(M,S,J,T) : term(T) } 1 :- slot(M,S), J=1..kmax.
:- ins(M,S,J,_), J>1, not ins(M,S,J-1,_).
hasins(M,S,J) :- ins(M,S,J,_).
sm(M,S,I,0) :- slot(M,S), pos(I).
sm(M,S,I,J) :- sm(M,S,I,J-1), ins(M,S,J,T), tok(I+J-1,T), J<=kmax.
sd(M,S,I,I+J) :- sm(M,S,I,J), not hasins(M,S,J+1), pos(I+J).
seq(M,E,I,I) :- mlen(M,E), pos(I).
seq(M,E,I,J) :- eslot(M,E,S), sd(M,S,I,X), seq(M,E+1,X,J).
seq(M,E,I,J) :- eterm(M,E,T), tok(I,T), seq(M,E+1,I+1,J).
seq(M,E,I,J) :- ecomp(M,E,B), d(B,I,X), seq(M,E+1,X,J).
d(A,I,J) :- head(M,A), seq(M,0,I,J).
:- not d(start,0,n).
#minimize { 1,M,S,J : ins(M,S,J,_) }.
#show ins/4.
"""


def _facts(domain: Domain, target, kmax):
    tid = {}

    def T(x):
        return tid.setdefault(x, f"t{len(tid)}")

    lines = [f"#const n={len(target)}.", f"#const kmax={kmax}."]
    for i, t in enumerate(target):
        lines.append(f"tok({i},{T(t)}).")
    for t in sorted(set(target)):
        lines.append(f"term({T(t)}).")
    cid = {c: f"c{i}" for i, c in enumerate(sorted(domain.compounds))}
    cid[domain.initial] = "start"
    mids = []
    for mi, m in enumerate(domain.methods):
        mids.append(m.mid)
        lines.append(f"head({mi},{cid[m.head]}).")
        e = 0
        for s in range(len(m.body) + 1):
            lines.append(f"slot({mi},{s}). eslot({mi},{e},{s}).")
            e += 1
            if s < len(m.body):
                b = m.body[s]
                if b in domain.primitives:
                    if b in tid or b in target:
                        lines.append(f"eterm({mi},{e},{T(b)}).")
                    else:
                        lines.append(f"eterm({mi},{e},dead).")
                else:
                    lines.append(f"ecomp({mi},{e},{cid.get(b, 'deadc')}).")
                e += 1
        lines.append(f"mlen({mi},{e}).")
    inv = {v: k for k, v in tid.items()}
    return "\n".join(lines), mids, inv


def _apply(domain: Domain, mids, inv, atoms):
    """atoms: iterable of (m_index, slot, j, term_symbol) -> repaired Domain, key."""
    per = {}
    for mi, s, j, t in atoms:
        per.setdefault(mi, {}).setdefault(s, {})[j] = inv[t]
    methods = list(domain.methods)
    for mi, slots in per.items():
        m = methods[mi]
        body = []
        for s in range(len(m.body) + 1):
            for j in sorted(slots.get(s, {})):
                body.append(slots[s][j])
            if s < len(m.body):
                body.append(m.body[s])
        methods[mi] = Method(m.mid, m.head, tuple(body))
    d = Domain(domain.primitives, domain.compounds, tuple(methods), domain.initial)
    key = tuple(sorted((methods[mi].mid, methods[mi].body) for mi in per))
    return d, key


OPT_STRATEGY = "usc"   # "bb" = clasp default (branch-and-bound)
THREADS = 1


def _solve(domain, target, kmax, mode, model_cap, time_limit, threads=None, strategy=None):
    facts, mids, inv = _facts(domain, target, kmax)
    strategy = strategy or OPT_STRATEGY
    ctl = clingo.Control(["--warn=none", f"-t{threads or THREADS}"]
                         + ([f"--opt-strategy={strategy}"] if strategy != "bb" else []))
    ctl.add("base", [], facts + PROGRAM)
    t0 = time.time()
    ctl.ground([("base", [])])
    tg = time.time() - t0
    ctl.configuration.solve.models = 0
    if mode == "optN":
        ctl.configuration.solve.opt_mode = "optN"
        ctl.configuration.solve.project = "show"
    models, cost = [], [None]

    def on_model(m):
        c = m.cost[0] if m.cost else 0
        if mode == "optN":
            if not m.optimality_proven:
                return True
        cost[0] = c
        atoms = [(a.arguments[0].number, a.arguments[1].number, a.arguments[2].number,
                  a.arguments[3].name) for a in m.symbols(shown=True)]
        if mode == "optN":
            models.append(atoms)
            return len(models) < model_cap
        models[:] = [atoms]
        return True

    with ctl.solve(on_model=on_model, async_=True) as h:
        finished = h.wait(max(1.0, time_limit - tg))
        if not finished:
            h.cancel()
            h.wait()
        res = h.get()
    return dict(sat=bool(models), cost=cost[0], models=models, mids=mids, inv=inv,
                exhausted=bool(finished and res.exhausted), ground_s=tg, total_s=time.time() - t0,
                interrupted=not finished)


def min_cost_repairs(domain: Domain, target, model_cap: int = 2000, time_limit: float = 300.0,
                     k_start: int = 2, k_max: int = 12, strategy=None):
    """Return dict(cost, repairs=[(Domain, key)], exact_cost, complete_pool, ...)."""
    t0 = time.time()
    k = k_start
    info = dict(cost=None, repairs=[], exact_cost=False, complete_pool=False, kmax=None,
                n_models=0, status="", seconds=0.0, strategy=strategy or OPT_STRATEGY)
    while True:
        left = time_limit - (time.time() - t0)
        if left <= 1:
            info["status"] = "timeout_cost"
            break
        r = _solve(domain, target, k, "opt", 1, left, strategy=strategy)
        if r["interrupted"]:
            info["status"] = "timeout_cost"
            info["cost_upper_bound"] = r["cost"]
            break
        if not r["sat"]:
            if k >= k_max:
                info["status"] = "unsat_within_kmax"
                break
            k = min(k_max, k * 2)
            continue
        c = r["cost"]
        if c > k:
            k = c
            continue
        info.update(cost=c, exact_cost=True, kmax=k)
        info["native_first"] = _apply(domain, r["mids"], r["inv"], r["models"][0])  # solver's own optimum
        left = time_limit - (time.time() - t0)
        if left <= 1:
            info["status"] = "timeout_enum"
            break
        e = _solve(domain, target, k, "optN", model_cap, left, strategy=strategy)
        seen = {}
        for atoms in e["models"]:
            d, key = _apply(domain, e["mids"], e["inv"], atoms)
            seen.setdefault(key, d)
        info["repairs"] = [(d, key) for key, d in sorted(seen.items())]
        info["n_models"] = len(e["models"])
        info["complete_pool"] = bool(e["exhausted"] and len(e["models"]) < model_cap)
        info["status"] = "ok" if info["complete_pool"] else ("capped" if len(e["models"]) >= model_cap else "timeout_enum")
        break
    info["seconds"] = time.time() - t0
    return info


def exhaustive_min_cost(domain: Domain, target, max_cost: int = 2):
    """Independent brute force (no beam): all multisets of single insertions of
    target-alphabet terminals up to max_cost; returns (cost, set of body-keys)."""
    from itertools import combinations_with_replacement

    from tcr.cfg.membership import accepts

    alpha = sorted(set(target))
    singles = [(mi, pos, a) for mi, m in enumerate(domain.methods)
               for pos in range(len(m.body) + 1) for a in alpha]
    if accepts(domain, target):
        return 0, {()}
    for c in range(1, max_cost + 1):
        found = set()
        # generate by sequential insertion with dedup on resulting bodies
        frontier = {(): domain}
        for _ in range(c):
            nxt = {}
            for key, d in frontier.items():
                for mi, m in enumerate(d.methods):
                    for pos in range(len(m.body) + 1):
                        for a in alpha:
                            nb = m.body[:pos] + (a,) + m.body[pos:]
                            ms = list(d.methods)
                            ms[mi] = Method(m.mid, m.head, nb)
                            d2 = Domain(d.primitives, d.compounds, tuple(ms), d.initial)
                            k2 = tuple(sorted((x.mid, x.body) for x, y in zip(d2.methods, domain.methods) if x.body != y.body))
                            nxt.setdefault(k2, d2)
            frontier = nxt
        for k2, d2 in frontier.items():
            if accepts(d2, target):
                found.add(k2)
        if found:
            return c, found
    return None, set()
