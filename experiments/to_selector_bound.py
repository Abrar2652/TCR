"""Query-complexity and noisy-validator analysis of limited-feedback selection
on the exact minimum-cost pools (follow-up to to_selector.py).

For every instance with a pool the candidates, the query pool Q and the
candidate-by-query acceptance matrix are RE-DERIVED with the seeds of
to_selector.run_case; the zero-noise curve is compared with the stored record
(``rederivation_matches``), so this file cannot silently analyse a different pool.

A. Behaviour classes.  Candidates are grouped by their acceptance vector on Q
   (k classes).  ``realizable``: some class agrees with the gold labels on all
   of Q.  Greedy halving over classes (ask the query that splits the consistent
   classes most evenly, discard the inconsistent ones) is run to termination;
   Proposition C (FORMAL_SPEC) bounds its queries by k - 1 and any strategy's
   worst case from below by ceil(log2 k).
B. Noisy validator.  Each answer is flipped with probability eta; the selector
   is the agreement-scoring rule of to_selector (never eliminates), with the
   disagreement and the passive query policy; 5 noise seeds.

Run:  python -m experiments.to_selector_bound [workers]
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import random
import signal
import statistics
import sys
import time

from tcr.cfg.membership import accepts
from tcr.data.masking import build_mask, decode_repaired_domain
from tcr.data.sas_adapter import load_instance
from tcr.repair.prune import prune_for_plan

from . import asp_repair
from .to_audit import BASE, ROOT, Labeler
from .to_exact import PCFG
from .to_selector import CONFIG, Cand, _argmax, _expected, _window

OUT = "results/to_selector_bound.jsonl"
ETAS = (0.0, 0.1, 0.2)
BUDGETS = (0, 1, 2, 4, 8, 16, 32)
NOISE_SEEDS = (0, 1, 2, 3, 4)


class _Timeout(Exception):
    pass


def _simulate(policy, eta, rng, cands_n, Q, vec, yQ, M):
    score = [0] * cands_n
    asked, res = set(), {}
    for b in range(0, max(BUDGETS) + 1):
        if b in BUDGETS:
            lead = _argmax(score)
            res[str(b)] = dict(tie_size=len(lead), queries=len(asked), **{k: _expected(M[k], lead) for k in M})
        if b == max(BUDGETS) or len(asked) == len(Q):
            continue
        lead = _argmax(score)
        rem = [qi for qi in range(len(Q)) if qi not in asked]
        if policy == "disagreement":
            best, pick = -1, None
            for qi in rem:
                a = sum(vec[qi][i] for i in lead)
                s = min(a, len(lead) - a)
                if s > best:
                    best, pick = s, qi
            if best <= 0:
                for qi in rem:
                    a = sum(vec[qi])
                    if 0 < a < cands_n:
                        pick = qi
                        break
        else:
            pick = rng.choice(rem)
        asked.add(pick)
        y = yQ(pick) ^ (eta > 0 and rng.random() < eta)
        for i in range(cands_n):
            score[i] += vec[pick][i] == y
    for b in BUDGETS:
        res.setdefault(str(b), res[str(max(int(k) for k in res))])
    return res


def _work(arg):
    name, stored = arg
    signal.signal(signal.SIGALRM, lambda s, f: (_ for _ in ()).throw(_Timeout()))
    signal.alarm(4 * 3600)
    t0 = time.time()
    cfg = CONFIG
    rec = dict(name=name, domain=name.split("/")[0], split=stored["split"], pass_=stored.get("pass", 1))
    try:
        inst = load_instance(f"{ROOT}/{name}", name=name)
        target, L = inst.target, len(inst.target)
        pf = prune_for_plan(inst.flawed, target)
        pg = prune_for_plan(inst.gold, target)
        strategy = "usc" if stored.get("pass") == 3 else "bb"
        pool = asp_repair.min_cost_repairs(pf, target, cfg["pool_model_cap"], 7200, strategy=strategy)
        reps = pool["repairs"]
        rec.update(cost=pool["cost"], pool_size=len(reps), complete_pool=pool["complete_pool"],
                   same_pool_size=len(reps) == stored["pool_size"], same_cost=pool["cost"] == stored["cost"])
        native_key = pool["native_first"][1]
        if len(reps) > cfg["eval_candidates_cap"]:
            cached_keys = set()
            for model in ("openai-o4-mini-high", "openai-gpt-oss-120b-high"):
                lp = f"{BASE}/zenodo/data/model_runs/{model}/{name.replace('/', '_')}/llm_processed.txt"
                if os.path.exists(lp):
                    rep = decode_repaired_domain(pf, build_mask(pf), open(lp).read())
                    if accepts(rep, target):
                        cached_keys.add(tuple(sorted((a.mid, a.body) for a, b in zip(rep.methods, pf.methods) if a.body != b.body)))
            rng = random.Random(cfg["subsample_seed"])
            keep = rng.sample(range(len(reps)), cfg["eval_candidates_cap"])
            must = [i for i, (_, k) in enumerate(reps) if k == native_key or k in cached_keys]
            reps = [reps[i] for i in sorted(set(keep) | set(must))]
        cands = [Cand(d, k, L) for d, k in reps]
        alphabet = set(target)
        for c in cands:
            alphabet |= set(c.d.primitives)
        lab = Labeler(inst.gold, alphabet)
        pcg = PCFG(pg, L + 2)
        erng = random.Random(cfg["eval"]["seed"] + 1)
        heldout_pos = []
        for l in _window(L):
            if pcg.length_prob(l) > 0:
                heldout_pos += [pcg.sample(l, erng) for _ in range(cfg["eval"]["n_recall_each"])]
        heldout_pos = [w for w in heldout_pos if w is not None and w != target]
        M = dict(gw_L=[], recall=[])
        for c in cands:
            rng = random.Random(cfg["eval"]["seed"])
            M["gw_L"].append(statistics.mean(lab(c.pc.sample(L, rng)) for _ in range(cfg["eval"]["n_L"])))
            M["recall"].append(statistics.mean(c.acc(w) for w in heldout_pos) if heldout_pos else None)
        fb = cfg["feedback"]
        qrng = random.Random(fb["seed"] + 3)
        Q = set()
        for c in cands:
            for _ in range(fb["query_pool_draws_per_candidate"]):
                Q.add(c.pc.sample(L, qrng))
        Q.discard(None)
        Q = sorted(Q)
        qrng.shuffle(Q)
        Q = Q[: fb["query_pool_cap"]]
        vec = [[c.acc(w) for c in cands] for w in Q]
        y = [lab(w) for w in Q]
        # ---- A. behaviour classes and greedy halving
        cols = {}
        for i in range(len(cands)):
            cols.setdefault(tuple(v[i] for v in vec), []).append(i)
        classes = list(cols)
        k = len(classes)
        agree = [sum(a == b for a, b in zip(cl, y)) for cl in classes]
        realizable = max(agree) == len(Q) if Q else True
        alive, asked, status = list(range(k)), 0, "separated"
        while len(alive) > 1:
            best, pick = 0, None
            for qi in range(len(Q)):
                a = sum(classes[j][qi] for j in alive)
                s = min(a, len(alive) - a)
                if s > best:
                    best, pick = s, qi
            if pick is None:
                break
            asked += 1
            nxt = [j for j in alive if classes[j][pick] == y[pick]]
            if not nxt:
                status = "unrealizable_detected"
                break
            alive = nxt
        best_cls = [j for j in range(k) if agree[j] == max(agree)] if Q else [0]
        best_idx = [i for j in best_cls for i in cols[classes[j]]]
        rec["classes"] = dict(n_queries_pool=len(Q), k=k, log2k_ceil=math.ceil(math.log2(k)) if k > 1 else 0, k_minus_1=k - 1,
                              realizable=realizable, greedy_queries=asked, greedy_status=status, n_alive=len(alive),
                              gold_positive_share_of_Q=statistics.mean(y) if Q else None,
                              best_agreement=max(agree) / len(Q) if Q else None,
                              best_class_gw_L=_expected(M["gw_L"], best_idx), best_class_recall=_expected(M["recall"], best_idx),
                              pool_best_gw_L=max(M["gw_L"]), pool_mean_gw_L=statistics.mean(M["gw_L"]))
        # ---- B. noisy validator
        rec["noisy"] = {}
        for eta in ETAS:
            runs = {}
            for pol in ("disagreement", "passive"):
                seeds = NOISE_SEEDS if (eta > 0 or pol == "passive") else (0,)
                rs = [_simulate(pol, eta, random.Random(1000 * s + int(eta * 100) + (7 if pol == "passive" else 0)),
                                len(cands), Q, vec, lambda qi: y[qi], M) for s in seeds]
                runs[pol] = {b: {m: _expected([r[b][m] for r in rs], range(len(rs))) for m in ("gw_L", "recall")} for b in rs[0]}
            rec["noisy"][str(eta)] = runs
        s0 = stored["limited"]["disagreement"]
        rec["rederivation_matches"] = all(abs(rec["noisy"]["0.0"]["disagreement"][b]["gw_L"] - s0[b]["gw_L"]) < 1e-9
                                          for b in s0 if b in rec["noisy"]["0.0"]["disagreement"])
        rec["stage"] = "ok"
    except _Timeout:
        rec["stage"] = "timeout"
    except Exception as e:  # noqa: BLE001
        rec.update(stage="error", error=f"{type(e).__name__}: {str(e)[:200]}")
    finally:
        signal.alarm(0)
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


if __name__ == "__main__":
    stored = {}
    for f in ("to_selector_ipc.jsonl", "to_selector_ipc_large.jsonl", "to_selector_ipc_coreguided.jsonl"):
        p = f"results/{f}"
        if os.path.exists(p):
            for l in open(p):
                r = json.loads(l)
                if r["stage"] == "ok":
                    stored[r["name"]] = dict(split=r["split"], pool_size=r["pool_size"], cost=r["cost"],
                                             limited=r["limited"], **({"pass": r["pass"]} if "pass" in r else {}))
    done = {json.loads(l)["name"] for l in open(OUT)} if os.path.exists(OUT) else set()
    todo = [(n, s) for n, s in sorted(stored.items()) if n not in done]
    print(len(todo), "pools", flush=True)
    with open(OUT, "a") as f, mp.Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8, maxtasksperchild=2) as pool:
        for rec in pool.imap_unordered(_work, todo):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(rec["name"], rec["stage"], rec.get("rederivation_matches"), rec.get("classes", {}).get("k"), rec["seconds"], flush=True)
