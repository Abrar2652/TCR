"""Does consistent repair depend on WHERE the example plans come from?

The main experiment (multiplan_repair) draws example plans from the target-pruned gold
grammar's own generator (uniform method choice, lengths L-2..L+2, seed 5001).  One may
object that this flatters the method: the evaluation estimator uses the same kind of
generator.  This module re-solves the two-plan arm with example plans chosen by other rules,
all valid in the gold domain unless stated, on the main-text cohort (cohort2):

  std     the first two plans of the main experiment's stream (reproduces teacher_2)
  near    the two valid window plans closest to the target (Levenshtein), from a separate
          candidate stream (seed 5101, 400 draws): plans a modeler gets by editing the target
  far     the two valid window plans farthest from the target, same candidate stream
  long    two distinct valid plans of lengths L+3..L+6 (outside the evaluation window;
          seed 5102), when the gold grammar has any
  noisy   one valid plan (std's first) plus one gold-INVALID plan labeled valid: a plan that
          a member of the minimum-cost set M* accepts but gold rejects (a leak the modeler
          mislabels).  Its consistent repair must accept a gold-invalid plan.
  one     std's first plan alone (the reference for noisy: what the valid plan gives by itself)

Every arm is evaluated with multiplan_repair's Evaluator (same seeds, same caps) on ONE
held-out set per instance: window draws (seed 9002) that are not the target and not used as
an example plan by any arm, and k = 0 (uniform over M*) is re-evaluated on that same set, so
all differences are paired.

Writes results/label_source.jsonl.
Run:  python -m experiments.label_source [workers]
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import random
import signal
import sys
import time

from tcr.cfg.membership import accepts
from tcr.data.sas_adapter import load_instance
from tcr.repair.prune import prune_for_plan

from .agg_multiplan import _in_c2
from .cegis_repair import ConsistentRepairSolver
from .multiplan_repair import K_TEACHER, POOL_CAP, SEEDS, Evaluator, _solve_pool, status_of
from .to_audit import ROOT, Labeler
from .to_exact import PCFG
from .to_selector import _window

IN = "results/multiplan_repair.jsonl"
OUT = "results/label_source.jsonl"
CASE_S = 3 * 3600
SEED_CAND, SEED_LONG, SEED_LEAK = 5101, 5102, 5103
N_CAND = 400


def _lev(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def run_case(name, only=None, k_cap=24):
    inst = load_instance(f"{ROOT}/{name}", name=name)
    T, L = inst.target, len(inst.target)
    alpha = set(T)
    pf = prune_for_plan(inst.flawed, T)
    pg = prune_for_plan(inst.gold, T)
    pcg = PCFG(pg, L + 2)
    lab = Labeler(inst.gold, alpha)
    ls = [l for l in _window(L) if pcg.length_prob(l) > 0]

    # std: identical stream to multiplan_repair
    trng = random.Random(SEEDS["teacher"])
    teach, tries = [], 0
    while len(teach) < max(K_TEACHER) and tries < 4000:
        tries += 1
        w = pcg.sample(trng.choice(ls), trng)
        if w is not None and w != T and w not in teach:
            teach.append(w)
    std = teach[:2]

    # near / far: separate candidate stream, ranked by edit distance to the target
    crng = random.Random(SEED_CAND)
    cand = set()
    for _ in range(N_CAND):
        w = pcg.sample(crng.choice(ls), crng)
        if w is not None and w != T:
            cand.add(w)
    ranked = sorted(cand, key=lambda w: (_lev(w, T), w))
    near = ranked[:2]
    far = sorted(cand, key=lambda w: (-_lev(w, T), w))[:2]

    # long: valid plans just outside the evaluation window
    pcl = PCFG(pg, L + 6)
    ll = [l for l in range(L + 3, L + 7) if pcl.length_prob(l) > 0]
    lrng = random.Random(SEED_LONG)
    long_, tries = [], 0
    while ll and len(long_) < 2 and tries < 400:
        tries += 1
        w = pcl.sample(lrng.choice(ll), lrng)
        if w is not None and w not in long_:
            long_.append(w)

    # M* (k = 0) and a leak for the noisy arm
    S0 = ConsistentRepairSolver(pf, alpha)
    S0.add_word(T, True)
    pool0, r0 = _solve_pool(S0)
    if pool0 is None:
        return dict(name=name, stage="no_pool")
    leak = None
    krng = random.Random(SEED_LEAK)
    for p in sorted(pool0, key=lambda p: str(p[1]))[:40]:
        pc = PCFG(p[0], L + 2)
        for l in [L] + [x for x in _window(L) if x != L]:
            if pc.length_prob(l) <= 0:
                continue
            for _ in range(20):
                w = pc.sample(l, krng)
                if w is not None and w != T and not lab(w):
                    leak = w
                    break
            if leak:
                break
        if leak:
            break

    used = set(teach) | set(near) | set(far) | set(long_) | ({leak} if leak else set())
    erng = random.Random(SEEDS["recall"])
    held = []
    for l in ls:
        held += [pcg.sample(l, erng) for _ in range(60)]
    held = [w for w in held if w is not None and w != T and w not in used]
    ev = Evaluator(lab, L, held)

    rec = dict(name=name, domain=name.split("/")[0], L=L, n_heldout=len(held),
               n_candidates=len(cand), dist=dict(std=[_lev(w, T) for w in std], near=[_lev(w, T) for w in near],
                                                 far=[_lev(w, T) for w in far]),
               has_long=len(long_) == 2, has_leak=leak is not None, arms={})
    rec["arms"]["k0"] = dict(cost=r0["cost"], optimal=r0["optimal"],
                             **ev.pool(pool0, r0["complete"]))

    plans = dict(std=std, near=near, far=far, one=std[:1])
    if len(long_) == 2:
        plans["long"] = long_
    for arm, ws in (plans.items() if not only or "plans" in only else ()):
        if len(ws) < (1 if arm == "one" else 2):
            continue
        S = ConsistentRepairSolver(pf, alpha)
        S.add_word(T, True)
        for w in ws:
            assert lab(w), (arm, "example plan must be gold-valid")
            S.add_word(w, True)
        ts = time.time()
        pool, r = _solve_pool(S)
        row = dict(cost=r["cost"], optimal=r["optimal"], unsat=r["unsat"], interrupted=r["interrupted"],
                   kmax=r["kmax"], seconds=round(time.time() - ts, 1))
        if pool is not None:
            row.update(ev.pool(pool, r["complete"]))
        rec["arms"][arm] = row
    if leak is not None and (not only or "noisy" in only):
        S = ConsistentRepairSolver(pf, alpha)
        S.add_word(T, True)
        S.add_word(std[0], True)
        S.add_word(leak, True)                    # mislabeled: gold rejects it
        ts = time.time()
        pool, r = _solve_pool(S, k_cap=k_cap)
        row = dict(cost=r["cost"], optimal=r["optimal"], unsat=r["unsat"], interrupted=r["interrupted"],
                   seconds=round(time.time() - ts, 1), leak_len=len(leak), example_len=len(std[0]), **status_of(r))
        if pool is not None:
            row.update(ev.pool(pool, r["complete"]))
        rec["arms"]["noisy"] = row
    rec["stage"] = "ok"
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


class _Timeout(Exception):
    pass


if __name__ == "__main__":
    names = sorted(json.loads(l)["name"] for l in open(IN) if _in_c2(json.loads(l)))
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
