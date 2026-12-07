"""Run-to-run variation of the main consistent-repair comparison across independent seed tuples.

The consistent-repair results use one seed per random stream: the example plans
(demonstrations), the query candidates, the evaluation subsample of large pools, and the
evaluation draws (gw_L, window, held-out recall plans).  Problem-cluster bootstrap intervals
quantify variation over cases, not over these streams.  This module repeats the three main arms
-- target only (M*), target + two example plans, and two plans followed by up to four
disagreement queries -- under five prespecified seed tuples on the frozen main cohort (cohort2 of
agg_multiplan, fixed from multiplan_repair.jsonl before any rerun).  Tuple 0 is the published
tuple and checks this code against multiplan_repair.jsonl.  Within a tuple all arms share the
case, the evaluation streams and the resource limits (multiplan_repair: 1,200 s per solve, 900 s
and 300 members per enumeration, 60 evaluated members, 4 h per task).  The target-only pool does
not depend on any seed; it is recomputed per task and recorded with its enumeration status.

Recall is reported twice: as in the paper (held-out gold window plans excluding the target and
this tuple's eight drawn plans) and query-disjoint (also excluding every string the queries
labeled valid in this case and tuple, for all three arms), with the number of reference plans
removed.  Label consumption (queries answered, stop reason, whether the final pool satisfies all
answers) is recorded per task.

Run:       python -m experiments.demo_seeds [workers]
Aggregate: python -m experiments.demo_seeds agg
"""
from __future__ import annotations

import collections
import json
import multiprocessing as mp
import os
import random
import signal
import statistics
import sys
import time

from tcr.cfg.membership import accepts
from tcr.data.sas_adapter import load_instance
from tcr.repair.prune import prune_for_plan

from .agg_multiplan import _in_c2, _prob
from .agg_to import cluster_boot
from .cegis_repair import ConsistentRepairSolver
from .multiplan_repair import (CASE_S, EVAL_CAP, K_TEACHER, Evaluator, _solve_pool, _Timeout, query_arm,
                               status_of)
from .to_audit import ROOT, Labeler
from .to_exact import PCFG
from .to_selector import _window

OUT = "results/demo_seeds.jsonl"
SUMMARY = "results/demo_seeds_summary.json"
MP = "results/multiplan_repair.jsonl"
# seed tuples, fixed before running; tuple 0 = multiplan_repair.SEEDS (published)
TUPLES = [dict(teacher=5001, query=5004, subsample=11, eval=9001, window=9100, recall=9002)] + [
    dict(teacher=5300 + i, query=5400 + i, subsample=5500 + i, eval=5600 + i, window=5700 + 100 * i,
         recall=5900 + i) for i in range(1, 5)]
K, B = 2, 4


def _subsample(pool, seeds):
    return pool if len(pool) <= EVAL_CAP else random.Random(seeds["subsample"]).sample(pool, EVAL_CAP)


def run_case(name, t):
    seeds = TUPLES[t]
    inst = load_instance(f"{ROOT}/{name}", name=name)
    T, L = inst.target, len(inst.target)
    alpha = set(T)
    pf = prune_for_plan(inst.flawed, T)
    pg = prune_for_plan(inst.gold, T)
    pcg = PCFG(pg, L + 2)
    lab = Labeler(inst.gold, alpha)
    ls = [l for l in _window(L) if pcg.length_prob(l) > 0]
    trng = random.Random(seeds["teacher"])            # exactly as multiplan_repair.run_case
    teach, tries = [], 0
    while len(teach) < max(K_TEACHER) and tries < 4000:
        tries += 1
        w = pcg.sample(trng.choice(ls), trng)
        if w is not None and w != T and w not in teach:
            teach.append(w)
    erng = random.Random(seeds["recall"])
    held = []
    for l in ls:
        held += [pcg.sample(l, erng) for _ in range(60)]
    held = [w for w in held if w is not None and w != T and w not in set(teach)]
    ev = Evaluator(lab, L, held, seeds=seeds)
    rec = dict(name=name, tuple=t, seeds=seeds, L=L, n_teacher_available=len(teach), n_heldout=len(held),
               arms={}, pools={})
    if len(teach) < K:
        rec["stage"] = "short"            # seed-dependent availability, reported separately
        return rec
    finals = {}
    for arm, k in (("k0", 0), ("k2", K)):
        S = ConsistentRepairSolver(pf, alpha)
        S.add_word(T, True)
        labeled = {T: True}
        for w in teach[:k]:
            S.add_word(w, True)
            labeled[w] = True
        ts = time.time()
        pool, r = _solve_pool(S)
        row = dict(cost=r["cost"], optimal=r["optimal"], seconds=round(time.time() - ts, 1), **status_of(r))
        if pool is not None:
            row.update(ev.pool(pool, r["complete"]))
            finals[arm] = pool
        rec["arms"][arm] = row
        if arm == "k2" and pool is not None:
            ts = time.time()
            qout = {}
            rows, stop = query_arm(S, pool, r, k, labeled, lab, ev, L, seeds["query"], budgets=(1, 2, 3, B), out=qout)
            last = rows[-1] if rows else None
            rec["arms"]["k2q4"] = dict(last or {}, seconds=round(time.time() - ts, 1),
                                       fourth_label_incorporated=any(x["B"] == B for x in rows))
            rec["query_stop"] = {k2: v for k2, v in stop.items() if k2 != "positive_answers"}
            pos_q = {tuple(w) for w in stop["positive_answers"]} - {tuple(T)} - {tuple(w) for w in teach[:k]}
            rec["query_stop"]["n_positive_query_strings"] = len(pos_q)
            if "pool" in qout:
                finals["k2q4"] = qout["pool"]
            rec["_pos_q"] = sorted(pos_q)
    # query-disjoint recall: drop positive query strings from the reference plans, all arms
    pos_q = {tuple(w) for w in rec.pop("_pos_q", [])}
    held_dj = [w for w in held if tuple(w) not in pos_q]
    rec["recall_disjoint_removed"] = len(held) - len(held_dj)
    rec["recall_disjoint_support"] = len(held_dj)
    for arm in ("k0", "k2", "k2q4"):
        if arm in finals and held_dj:
            sub = _subsample(finals[arm], seeds)
            rec["arms"][arm]["recall_disjoint"] = statistics.mean(
                statistics.mean(accepts(d, w) for w in held_dj) for d, _, _, _ in sub)
    rec["stage"] = "ok" if all(rec["arms"].get(a, {}).get("gw_L") is not None for a in ("k0", "k2")) else "unsolved"
    return rec


def _work(task):
    name, t = task
    signal.signal(signal.SIGALRM, lambda s, f: (_ for _ in ()).throw(_Timeout()))
    signal.alarm(CASE_S)
    t0 = time.time()
    try:
        rec = run_case(name, t)
    except _Timeout:
        rec = dict(name=name, tuple=t, stage="timeout")
    except Exception as e:  # noqa: BLE001
        rec = dict(name=name, tuple=t, stage="error", error=f"{type(e).__name__}: {str(e)[:300]}")
    finally:
        signal.alarm(0)
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def cohort():
    recs = [json.loads(l) for l in open(MP)]
    return sorted(r["name"] for r in recs if r["stage"] == "ok" and _in_c2(r)), {r["name"]: r for r in recs}


def _boot(pairs):
    pairs = [(c, v) for c, v in pairs if v is not None]
    if len(pairs) < 2:
        return None
    lo, hi = cluster_boot(pairs)
    return dict(mean=statistics.mean(v for _, v in pairs), ci95_cluster_problem=[lo, hi], n=len(pairs))


def agg():
    names, MPR = cohort()
    by = {(r["name"], r["tuple"]): r for r in map(json.loads, open(OUT))}
    nt = len(TUPLES)
    out = dict(tuples=TUPLES, cohort=len(names), stages={str(t): dict(collections.Counter(
        by[(n, t)]["stage"] if (n, t) in by else "missing" for n in names)) for t in range(nt)})
    # tuple 0 reproduces the published records
    rep = collections.Counter()
    for n in names:
        r = by.get((n, 0))
        if not r or r["stage"] != "ok":
            continue
        t0 = next(x for x in MPR[n]["teacher"] if x["k"] == 0)
        t2 = next(x for x in MPR[n]["teacher"] if x["k"] == 2)
        q4 = [x for x in MPR[n]["queries"] if x["k"] == 2 and x["B"] <= 4]
        rep["n"] += 1
        rep["k0_gw_L_equal"] += abs(r["arms"]["k0"]["gw_L"] - t0["gw_L"]) < 1e-9
        rep["k2_gw_L_equal"] += abs(r["arms"]["k2"]["gw_L"] - t2["gw_L"]) < 1e-9
        if q4 and r["arms"].get("k2q4", {}).get("gw_L") is not None:
            last = max(q4, key=lambda x: x["B"])
            rep["k2q4_compared"] += 1
            rep["k2q4_gw_L_equal"] += abs(r["arms"]["k2q4"]["gw_L"] - last["gw_L"]) < 1e-9
    out["reproduce_tuple0"] = dict(rep)

    def val(r, arm, key):
        a = r["arms"].get(arm) or {}
        return a.get(key)

    per = {}
    for t in range(nt):
        rs = [by[(n, t)] for n in names if (n, t) in by and by[(n, t)]["stage"] == "ok"]
        blk = dict(n_ok=len(rs))
        if not rs:                                     # tuple not started yet (partial aggregation)
            per[str(t)] = blk
            continue
        for arm in ("k0", "k2", "k2q4"):
            v = [val(r, arm, "gw_L") for r in rs if val(r, arm, "gw_L") is not None]
            rc = [val(r, arm, "recall") for r in rs if val(r, arm, "recall") is not None]
            blk[arm] = dict(n=len(v), gw_L=statistics.mean(v) if v else None, n_recall=len(rc),
                            recall=statistics.mean(rc) if rc else None)
        for arm in ("k2", "k2q4"):
            blk[f"gain_{arm}_gw_L"] = _boot([(_prob(r["name"]), val(r, arm, "gw_L") - val(r, "k0", "gw_L"))
                                            for r in rs if val(r, arm, "gw_L") is not None])
            blk[f"gain_{arm}_recall"] = _boot([(_prob(r["name"]), val(r, arm, "recall") - val(r, "k0", "recall"))
                                              for r in rs if val(r, arm, "recall") is not None
                                              and val(r, "k0", "recall") is not None])
        for arm in ("k2", "k2q4"):
            blk[f"gain_{arm}_recall_disjoint"] = _boot([(_prob(r["name"]), val(r, arm, "recall_disjoint")
                                                         - val(r, "k0", "recall_disjoint")) for r in rs
                                                        if val(r, arm, "recall_disjoint") is not None
                                                        and val(r, "k0", "recall_disjoint") is not None])
        qs = [r for r in rs if "query_stop" in r]
        blk["labels"] = dict(n=len(qs), fourth_incorporated=sum(bool(val(r, "k2q4", "fourth_label_incorporated")) for r in qs),
                             answered_mean=statistics.mean(r["query_stop"]["answered"] for r in qs) if qs else None,
                             stop_reasons=dict(collections.Counter(r["query_stop"]["reason"] for r in qs)),
                             removed_reference_plans_mean=statistics.mean(r["recall_disjoint_removed"] for r in rs),
                             support_lost_cases=sum(r["recall_disjoint_support"] == 0 < r["n_heldout"] for r in rs))
        sub4 = [r for r in qs if val(r, "k2q4", "fourth_label_incorporated")]
        blk["gain_k2q4_gw_L_fourth_incorporated"] = _boot([(_prob(r["name"]), val(r, "k2q4", "gw_L") - val(r, "k0", "gw_L"))
                                                          for r in sub4])
        blk["short"] = sum(by[(n, t)]["stage"] == "short" for n in names if (n, t) in by)
        per[str(t)] = blk
    out["per_tuple"] = per
    # across tuples, on the cases solved under every tuple (same case set for every tuple)
    full = [n for n in names if all((n, t) in by and by[(n, t)]["stage"] == "ok"
                                    and val(by[(n, t)], "k2q4", "gw_L") is not None for t in range(nt))]
    out["n_all_tuples"] = len(full)
    acc = collections.defaultdict(list)
    for t in (range(nt) if full else ()):
        rs = [by[(n, t)] for n in full]
        for arm in ("k0", "k2", "k2q4"):
            acc[f"{arm}_gw_L"].append(statistics.mean(val(r, arm, "gw_L") for r in rs))
            rc = [val(r, arm, "recall") for r in rs if val(r, arm, "recall") is not None]
            acc[f"{arm}_recall"].append(statistics.mean(rc))
        for arm in ("k2", "k2q4"):
            acc[f"gain_{arm}_gw_L"].append(statistics.mean(val(r, arm, "gw_L") - val(r, "k0", "gw_L") for r in rs))
            g = [val(r, arm, "recall") - val(r, "k0", "recall") for r in rs
                 if val(r, arm, "recall") is not None and val(r, "k0", "recall") is not None]
            acc[f"gain_{arm}_recall"].append(statistics.mean(g))
    out["across_tuples"] = {k: dict(values=v, mean=statistics.mean(v), sd=statistics.stdev(v) if len(v) > 1 else None,
                                    min=min(v), max=max(v)) for k, v in acc.items()} if full else {}
    out["every_tuple_gain_ci_above_0"] = {
        f"{arm}_{m}": all((per[str(t)].get(f"gain_{arm}_{m}") or {}).get("ci95_cluster_problem", [0])[0] > 0
                          for t in range(nt)) for arm in ("k2", "k2q4") for m in ("gw_L", "recall")}
    # per case: dependence on the draw
    sds = [statistics.stdev([val(by[(n, t)], "k2", "gw_L") for t in range(nt)]) for n in full]
    imp = [sum(val(by[(n, t)], "k2", "gw_L") > val(by[(n, t)], "k0", "gw_L") + 1e-9 for t in range(nt)) for n in full]
    out["per_case"] = dict(k2_gw_L_sd_median=statistics.median(sds), k2_gw_L_sd_mean=statistics.mean(sds),
                           improved_all_tuples=sum(i == nt for i in imp), improved_no_tuple=sum(i == 0 for i in imp)) if full else {}
    json.dump(out, open(SUMMARY, "w"), indent=1)
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "agg":
        print(json.dumps(agg(), indent=1))
        sys.exit()
    names, _ = cohort()
    done = {(json.loads(l)["name"], json.loads(l)["tuple"]) for l in open(OUT)} if os.path.exists(OUT) else set()
    todo = [(n, t) for t in range(len(TUPLES)) for n in names if (n, t) not in done]
    print(len(todo), "tasks", flush=True)
    with open(OUT, "a") as f, mp.Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8, maxtasksperchild=1) as p:
        for rec in p.imap_unordered(_work, todo):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(rec["name"], rec["tuple"], rec["stage"], rec["seconds"], flush=True)
