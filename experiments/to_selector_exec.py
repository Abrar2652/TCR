"""Zero-label executability selectors, off-length queries and window precision per candidate.

Answers three questions about the minimum-cost sets (same pools, seeds and candidates as
`to_selector_bound`):
  1. Does a selector that uses only the problem's action model (no validity labels) close
     the gap?  exec_goal: prefer the candidate whose length-L draws most often execute from
     the initial state and reach the goal; exec_only: most often execute.  Ties are
     counted in expectation.  Also: 4 / 8 disagreement queries with the executability
     score as tie-break among the agreement leaders.
  2. Do queries still help when they are drawn at lengths other than the evaluation
     length L (lengths L-2, L-1, L+1, L+2)?
  3. Is the "precise member at L" classification stable on the window L-2..L+2?

Run:  python -m experiments.to_selector_exec [workers]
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

from tcr.cfg.membership import accepts
from tcr.data.masking import build_mask, decode_repaired_domain
from tcr.data.sas_adapter import load_instance
from tcr.repair.prune import prune_for_plan

from . import asp_repair
from .sas_exec import execute, parse_exec
from .to_audit import BASE, ROOT, Labeler
from .to_exact import PCFG
from .to_selector import CONFIG, Cand, _argmax, _expected, _window

OUT = "results/to_selector_exec.jsonl"
N_EXEC = 200          # draws at L per candidate for the executability score
N_WIN = 100           # draws per window length per candidate for window validity
BUDGETS = (0, 1, 2, 4, 8, 16)


class _Timeout(Exception):
    pass


def _leads(cands_n, Q, vec, y):
    """Disagreement policy (as in to_selector_bound, eta = 0); return leader sets per budget."""
    score = [0] * cands_n
    asked, res = set(), {}
    for b in range(0, max(BUDGETS) + 1):
        if b in BUDGETS:
            res[b] = _argmax(score)
        if b == max(BUDGETS) or len(asked) == len(Q):
            continue
        lead = _argmax(score)
        rem = [qi for qi in range(len(Q)) if qi not in asked]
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
        if pick is None:
            pick = rem[0]
        asked.add(pick)
        for i in range(cands_n):
            score[i] += vec[pick][i] == y[pick]
    for b in BUDGETS:
        res.setdefault(b, res[max(k for k in res)])
    return res


def _work(arg):
    name, stored = arg
    signal.signal(signal.SIGALRM, lambda s, f: (_ for _ in ()).throw(_Timeout()))
    signal.alarm(4 * 3600)
    t0 = time.time()
    cfg = CONFIG
    rec = dict(name=name, domain=name.split("/")[0], split=stored["split"])
    try:
        inst = load_instance(f"{ROOT}/{name}", name=name)
        target, L = inst.target, len(inst.target)
        pf = prune_for_plan(inst.flawed, target)
        strategy = "usc" if stored.get("pass") == 3 else "bb"
        pool = asp_repair.min_cost_repairs(pf, target, cfg["pool_model_cap"], 7200, strategy=strategy)
        reps = pool["repairs"]
        rec.update(cost=pool["cost"], pool_size=len(reps), complete_pool=pool["complete_pool"])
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
        rec["evaluated_subsample"] = len(reps) < rec["pool_size"]
        cands = [Cand(d, k, L) for d, k in reps]
        alphabet = set(target)
        for c in cands:
            alphabet |= set(c.d.primitives)
        lab = Labeler(inst.gold, alphabet)
        ex = parse_exec(f"{ROOT}/{name}/out-fuzzed.sas")
        # evaluation metric, identical to to_selector_bound (held-out gw at L)
        gw_L = []
        for c in cands:
            rng = random.Random(cfg["eval"]["seed"])
            gw_L.append(statistics.mean(lab(c.pc.sample(L, rng)) for _ in range(cfg["eval"]["n_L"])))
        # 1. executability scores (no validity labels)
        exec_goal, exec_only = [], []
        for c in cands:
            rng = random.Random(4242)
            ws = [c.pc.sample(L, rng) for _ in range(N_EXEC)]
            r = [execute(ex, w)[:2] for w in ws if w is not None]
            exec_only.append(statistics.mean(e for e, _ in r) if r else 0.0)
            exec_goal.append(statistics.mean(e and g for e, g in r) if r else 0.0)
        # 3. window validity per candidate (mean over window lengths with support)
        gw_win = []
        for c in cands:
            vals = []
            for l in _window(L):
                if c.pc.length_prob(l) > 0:
                    rng = random.Random(9000 + l)
                    vals.append(statistics.mean(lab(c.pc.sample(l, rng)) for _ in range(N_WIN)))
            gw_win.append(statistics.mean(vals) if vals else None)
        # queries at L (same construction as to_selector_bound) and off-length queries
        fb = cfg["feedback"]

        def qpool(lengths, seed):
            qrng = random.Random(seed)
            Q = set()
            for c in cands:
                for _ in range(fb["query_pool_draws_per_candidate"]):
                    l = qrng.choice(lengths)
                    if c.pc.length_prob(l) > 0:
                        Q.add(c.pc.sample(l, qrng))
            Q.discard(None)
            Q = sorted(Q)
            qrng.shuffle(Q)
            return Q[: fb["query_pool_cap"]]

        Q_L = qpool([L], fb["seed"] + 3)
        Q_off = qpool([l for l in _window(L) if l != L and l > 0], fb["seed"] + 5)
        out = {}
        for tag, Q in (("at_L", Q_L), ("off_length", Q_off)):
            if not Q:
                out[tag] = None
                continue
            vec = [[c.acc(w) for c in cands] for w in Q]
            y = [lab(w) for w in Q]
            leads = _leads(len(cands), Q, vec, y)
            out[tag] = {str(b): _expected(gw_L, leads[b]) for b in BUDGETS}
            if tag == "at_L":
                tb = {}
                for b in BUDGETS:
                    lead = leads[b]
                    m = max(exec_goal[i] for i in lead)
                    tb[str(b)] = _expected(gw_L, [i for i in lead if exec_goal[i] == m])
                out["at_L_exec_tiebreak"] = tb
        rec["queries"] = out
        allc = list(range(len(cands)))
        rec["selectors"] = dict(
            uniform=_expected(gw_L, allc),
            exec_goal=_expected(gw_L, [i for i in allc if exec_goal[i] == max(exec_goal)]),
            exec_only=_expected(gw_L, [i for i in allc if exec_only[i] == max(exec_only)]),
            best=max(gw_L))
        rec["exec_tie_size"] = sum(1 for v in exec_goal if v == max(exec_goal))
        rec["exec_goal_range"] = [min(exec_goal), max(exec_goal)]
        rec["precise"] = dict(
            at_L=max(gw_L) == 1,
            window=any(v == 1 for v in gw_win if v is not None),
            at_L_and_window=any(a == 1 and w == 1 for a, w in zip(gw_L, gw_win)))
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
                    stored[r["name"]] = dict(split=r["split"], **({"pass": r["pass"]} if "pass" in r else {}))
    done = {json.loads(l)["name"] for l in open(OUT)} if os.path.exists(OUT) else set()
    todo = [(n, s) for n, s in sorted(stored.items()) if n not in done]
    if len(sys.argv) > 2:
        todo = [t for t in todo if t[0] == sys.argv[2]]
    print(len(todo), "pools", flush=True)
    with open(OUT, "a") as f, mp.Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8, maxtasksperchild=2) as pool:
        for rec in pool.imap_unordered(_work, todo):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(rec["name"], rec["stage"], rec.get("selectors"), rec["seconds"], flush=True)
