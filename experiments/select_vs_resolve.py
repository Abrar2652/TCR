"""Selection within M* by two example plans versus re-solving the repair with them.

Isolates whether re-solving matters.  For every instance finished by multiplan_repair with at
least two example plans, recompute the minimum-cost set M* (same solver and caps as the k = 0
arm), keep the members that accept the same two example plans (identical teacher stream), and
evaluate the kept members with the same estimator and seeds as multiplan_repair (uniform over
them; at most EVAL_CAP evaluated).  If no member of M* accepts both plans, selection within M*
cannot use them at all (recorded as n_consistent_in_mstar = 0; the aggregator then falls back to
uniform over M*).  The re-solved arm is multiplan_repair's teacher_2.

Writes results/select_vs_resolve.jsonl.
Run:  python -m experiments.select_vs_resolve [workers]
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

from .cegis_repair import ConsistentRepairSolver
from .multiplan_repair import K_TEACHER, SEEDS, Evaluator, _solve_pool
from .to_audit import ROOT, Labeler
from .to_exact import PCFG
from .to_selector import _window

IN = "results/multiplan_repair.jsonl"
OUT = "results/select_vs_resolve.jsonl"
CASE_S = 3 * 3600


class _Timeout(Exception):
    pass


def run_case(name):
    inst = load_instance(f"{ROOT}/{name}", name=name)
    T, L = inst.target, len(inst.target)
    alpha = set(T)
    pf = prune_for_plan(inst.flawed, T)
    pg = prune_for_plan(inst.gold, T)
    pcg = PCFG(pg, L + 2)
    ls = [l for l in _window(L) if pcg.length_prob(l) > 0]
    trng = random.Random(SEEDS["teacher"])            # identical to multiplan_repair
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
    S = ConsistentRepairSolver(pf, alpha)
    S.add_word(T, True)
    pool, r = _solve_pool(S)
    if pool is None:
        return dict(name=name, stage="no_pool")
    two = teach[:2]
    kept = [p for p in pool if all(accepts(p[0], w) for w in two)]
    rec = dict(name=name, mstar_size=len(pool), mstar_complete=bool(r["optimal"]) and len(pool) < 300,
               n_consistent_in_mstar=len(kept))
    if kept:
        ev = Evaluator(Labeler(inst.gold, alpha), L, held)
        rec.update({k: v for k, v in ev.pool(kept, False).items() if k in ("gw_L", "recall", "gw_window", "evaluated")})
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


if __name__ == "__main__":
    names = sorted(json.loads(l)["name"] for l in open(IN)
                   if json.loads(l).get("stage") == "ok" and json.loads(l)["n_teacher_available"] >= 2)
    done = {json.loads(l)["name"] for l in open(OUT)} if os.path.exists(OUT) else set()
    todo = [n for n in names if n not in done]
    print(len(todo), "cases", flush=True)
    with open(OUT, "a") as f, mp.Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8, maxtasksperchild=1) as p:
        for rec in p.imap_unordered(_work, todo):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(rec["name"], rec["stage"], rec["seconds"], flush=True)
