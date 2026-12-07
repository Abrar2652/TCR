"""Do consistent optima insert where the benchmark removed actions?  (edit-location accuracy)

Proposition 4(iii) suggests a mechanism: an extra valid plan through another branch makes the
shared (gold) insertion cheaper than a target-local one.  This module tests it directly against
the benchmark's ground truth.  For every instance finished by multiplan_repair it re-solves the
k = 0 (the minimum-cost set M*), k = 2 and k = 8 example-plan arms with the same seeds
(identical teacher stream) and compares each member of the optimal pool with the removals:

  deleted[m]   multiset of actions removed from method m (gold body minus flawed body)
  correct      an inserted action t in method m with t still unmatched in deleted[m]
  ins_precision = correct / inserted          (members with at least one insertion)
  off_gold     share of OFF edits on methods that the gold restriction also switches off
               (gold re-inserts an action outside the target alphabet there)
  exact_gold   the member's edits equal the gold restriction's edits on the methods it touches

Per pool the uniform expectation over all enumerated members (no evaluation subsample).
It also records how many distinct held-out recall plans each instance has (the recall set is
drawn with replacement from the gold window; see multiplan_repair).

Writes results/location_accuracy.jsonl.
Run:  python -m experiments.location_accuracy [workers]
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import random
import signal
import statistics
import sys
import time
from collections import Counter

from tcr.data.sas_adapter import load_instance
from tcr.repair.prune import prune_for_plan

from .cegis_repair import ConsistentRepairSolver
from .multiplan_repair import K_TEACHER, SEEDS, _solve_pool
from .to_audit import ROOT
from .to_exact import PCFG
from .to_selector import _window

IN = "results/multiplan_repair.jsonl"
OUT = "results/location_accuracy.jsonl"
ARMS = (0, 2, 8)
CASE_S = 3600


class _Timeout(Exception):
    pass


def _edits(member, pf, deleted, alpha):
    body = {m.mid: m.body for m in member.methods}
    ins = corr = off = off_gold = 0
    exact = True
    for m in pf.methods:
        dl = deleted.get(m.mid, Counter())
        gold_off = any(t not in alpha for t in dl)
        b = body.get(m.mid)
        if b is None:                                  # switched off (OFF edit)
            off += 1
            off_gold += gold_off
            exact &= gold_off
            continue
        added = Counter(b) - Counter(m.body)
        if not added:
            continue
        left = Counter(dl)
        for t, c in added.items():
            ins += c
            hit = min(c, left[t])
            corr += hit
            left[t] -= hit
        exact &= (not gold_off) and added == Counter({t: c for t, c in dl.items() if t in alpha})
    return dict(ins=ins, corr=corr, off=off, off_gold=off_gold, exact=exact)


def run_case(name):
    inst = load_instance(f"{ROOT}/{name}", name=name)
    T, L = inst.target, len(inst.target)
    alpha = set(T)
    pf = prune_for_plan(inst.flawed, T)
    pg = prune_for_plan(inst.gold, T)
    gold = {m.mid: m.body for m in inst.gold.methods}
    deleted = {m.mid: Counter(gold[m.mid]) - Counter(m.body) for m in pf.methods if m.mid in gold}
    deleted = {k: v for k, v in deleted.items() if v}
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
    rec = dict(name=name, domain=name.split("/")[0], n_teacher_available=len(teach),
               n_heldout=len(held), n_heldout_distinct=len(set(held)),
               n_deleted_methods=len(deleted), n_deleted=sum(sum(v.values()) for v in deleted.values()),
               arms=[])
    for k in ARMS:
        if k > len(teach):
            break
        S = ConsistentRepairSolver(pf, alpha)
        S.add_word(T, True)
        for w in teach[:k]:
            S.add_word(w, True)
        pool, r = _solve_pool(S)
        if pool is None:
            rec["arms"].append(dict(k=k, cost=None))
            continue
        es = [_edits(d, pf, deleted, alpha) for d, _, _, _ in pool]
        withins = [e for e in es if e["ins"]]
        withoff = [e for e in es if e["off"]]
        rec["arms"].append(dict(
            k=k, cost=r["cost"], pool=len(pool),
            ins_precision=statistics.mean(e["corr"] / e["ins"] for e in withins) if withins else None,
            ins_mean=statistics.mean(e["ins"] for e in es),
            corr_mean=statistics.mean(e["corr"] for e in es),
            off_mean=statistics.mean(e["off"] for e in es),
            off_gold=statistics.mean(e["off_gold"] / e["off"] for e in withoff) if withoff else None,
            exact_share=statistics.mean(e["exact"] for e in es)))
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
    names = sorted(json.loads(l)["name"] for l in open(IN) if json.loads(l).get("stage") == "ok")
    done = {json.loads(l)["name"] for l in open(OUT)} if os.path.exists(OUT) else set()
    todo = [n for n in names if n not in done]
    print(len(todo), "cases", flush=True)
    with open(OUT, "a") as f, mp.Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8, maxtasksperchild=1) as p:
        for rec in p.imap_unordered(_work, todo):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(rec["name"], rec["stage"], rec["seconds"], flush=True)
