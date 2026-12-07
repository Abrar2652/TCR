"""Run the hidden-gold learners on every real IPC primitive-removal case."""
from __future__ import annotations

import json
import os
import random
import statistics
import sys
import time
from collections import defaultdict

from . import posets as P
from .po_corpus import corpus
from .po_learner import (HiddenGold, _random_extension, run_binary, run_edge_teacher,
                         safe_order, to_order)

BUDGETS = [0, 1, 2, 4, 8, 16]
MAXQ = 64
POLICIES = ["disagreement", "random_dist", "passive"]


def eval_snapshot(n, R, p, hyps, gold, rng):
    safe = gold.evaluate(safe_order(n, R, p, hyps))
    sample = hyps if len(hyps) <= 300 else rng.sample(hyps, 300)
    ms = [gold.evaluate(to_order(n, R, p, h)) for h in sample]
    return dict(n_survivors=len(hyps), identified=len(hyps) == 1,
                safe_precision=safe["precision"], safe_recall=safe["recall"], safe_exact=safe["exact"],
                rand_precision=statistics.mean(m["precision"] for m in ms),
                rand_recall=statistics.mean(m["recall"] for m in ms),
                rand_exact=statistics.mean(m["exact"] for m in ms))


def run_unit(m, p, semantics, target_seed, max_width=12):
    n = len(m["names"])
    O = P.closure(n, m["order"])
    R = P.retained_induced(n, O, p) if semantics == "induced" else P.retained_explicit(n, m["order"], p)
    target = _random_extension(n, O, random.Random(1000 * target_seed + p))
    base = dict(domain=m["domain"], method=m["name"], file=m["file"], n=n, p=p, semantics=semantics,
                is_prim=bool(m["isprim"][p]),
                target_seed=target_seed, n_incident_covers=len(P.incident_covers(n, O, p)),
                gold_is_chain=P.count_linext(n, O) == 1)
    out = []
    for pol in POLICIES:
        gold = HiddenGold(n, O, p)
        r = run_binary(n, R, p, target, gold, pol, MAXQ, random.Random(7 + target_seed), semantics)
        hist = r["history"]
        rec = dict(base, policy=pol, n_hyp0=r["n_hyp0"], stop=r["stop"], queries_total=r["queries"],
                   truncated=r["truncated"], sampled_queries=r["sampled_queries"],
                   seconds=round(r["seconds"], 4),
                   queries_to_identify=r["queries"] if len(hist[-1]) == 1 else None,
                   n_label_calls=gold.n_queries("label"), n_edge_calls=gold.n_queries("edge"), by_budget={})
        erng = random.Random(3)
        for b in BUDGETS + [MAXQ]:
            snap = hist[min(b, len(hist) - 1)]
            e = eval_snapshot(n, R, p, snap, gold, erng)
            e["queries_used"] = min(b, len(hist) - 1)
            rec["by_budget"][str(b)] = e
        if pol == "disagreement" and len(hist) > 1 and len(hist[1]) >= 2:
            a, b2 = hist[1][0], hist[1][1]
            rec["indistinguishable_after_1_query"] = dict(
                query=[list(x) if isinstance(x, tuple) else x for x in gold.log[0][1:]],
                hyp_a=sorted(to_order(n, R, p, a) - set(R)), hyp_b=sorted(to_order(n, R, p, b2) - set(R)))
        out.append(rec)
    # zero-query baseline: order p exactly as in the target (maximal target-compatible order)
    pos = {x: i for i, x in enumerate(target)}
    Ct = set(R) | {(x, p) for x in range(n) if x != p and pos[x] < pos[p]} | {(p, x) for x in range(n) if x != p and pos[x] > pos[p]}
    gold = HiddenGold(n, O, p)
    e = gold.evaluate(Ct)
    out.append(dict(base, policy="target_order", exact=e["exact"], precision=e["precision"], recall=e["recall"],
                    n_added_covers=len(P.incident(P.covers(n, Ct), p)), n_label_calls=0, n_edge_calls=0))
    e = gold.evaluate(R)
    out.append(dict(base, policy="unordered", exact=e["exact"], precision=e["precision"], recall=e["recall"],
                    n_label_calls=0, n_edge_calls=0))
    gold = HiddenGold(n, O, p)
    C, calls = run_edge_teacher(n, R, p, gold)
    e = gold.evaluate(C)
    out.append(dict(base, policy="edge_teacher", calls=calls, exact=e["exact"], precision=e["precision"],
                    recall=e["recall"], n_edge_calls=gold.n_queries("edge"), n_label_calls=gold.n_queries("label")))
    return out


def run(out_dir="results", seeds=(0, 1, 2), semantics_list=("induced", "explicit"), limit=None):
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    recs = []
    k = 0
    for m in corpus():
        n = len(m["names"])
        if n < 2 or n > 12:
            continue
        for p in range(n):
            if not P.incident(m["order"], p):
                continue
            k += 1
            if limit and k > limit:
                break
            for sem in semantics_list:
                for s in seeds:
                    recs.extend(run_unit(m, p, sem, s))
    if not limit:
        for n in (3, 4, 5):          # exhaustive tiny posets: every poset, every p
            for rows in P.all_posets(n):
                O = P.pairs_from_rows(rows)
                cov = P.covers(n, O)
                m = dict(domain="tiny", name=f"poset{n}_{hash(rows) & 0xffffff:x}", file=str(rows),
                         names=tuple(f"a{i}" for i in range(n)), isprim=(True,) * n, order=cov)
                for p in range(n):
                    if not P.incident(cov, p):
                        continue
                    for sem in semantics_list:
                        recs.extend(run_unit(m, p, sem, 0))
    with open(f"{out_dir}/po_learner_runs.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    summ = summarize(recs)
    summ["seconds"] = time.time() - t0
    json.dump(summ, open(f"{out_dir}/po_learner_summary.json", "w"), indent=1)
    return summ


def _mm(vals):
    vals = [v for v in vals if v is not None]
    return statistics.mean(vals) if vals else None


def summarize(recs):
    out = {}
    groups = {"primitive_all": lambda r: r["is_prim"],
              "primitive_chain_gold": lambda r: r["is_prim"] and r["gold_is_chain"],
              "primitive_nonchain_gold": lambda r: r["is_prim"] and not r["gold_is_chain"],
              "any_subtask_nonchain_gold": lambda r: not r["gold_is_chain"],
              "tiny_all": lambda r: r["domain"] == "tiny",
              "tiny_nonchain_gold": lambda r: r["domain"] == "tiny" and not r["gold_is_chain"]}
    for sem in sorted({r["semantics"] for r in recs}):
        for gname, gf in groups.items():
            rs = [r for r in recs if r["semantics"] == sem and gf(r) and (gname.startswith("tiny") or r["domain"] != "tiny")]
            if rs:
                out[f"{sem}/{gname}"] = _summ(rs)
    return out


def _summ(rs):
    if True:
        S = {}
        sem = rs[0]["semantics"]
        S["n_runs_per_policy"] = sum(r["policy"] == "disagreement" for r in rs)
        S["n_cases"] = len({(r["domain"], r["method"], r["file"], r["n"], r["p"]) for r in rs})
        for pol in POLICIES:
            rp = [r for r in rs if r["policy"] == pol]
            tab = {}
            for b in [str(x) for x in BUDGETS + [MAXQ]]:
                row = {}
                for key in ("identified", "safe_precision", "safe_recall", "rand_precision", "rand_recall",
                            "rand_exact", "n_survivors", "queries_used"):
                    row[key] = _mm([r["by_budget"][b][key] for r in rp])
                    bd = defaultdict(list)
                    for r in rp:
                        bd[r["domain"]].append(r["by_budget"][b][key])
                    row[key + "_domain_macro"] = _mm([_mm(v) for v in bd.values()])
                    row[key + "_leave_pcp_out"] = _mm([r["by_budget"][b][key] for r in rp if r["domain"] != "PCP"])
                row["per_domain_identified"] = {d: _mm([r["by_budget"][b]["identified"] for r in rp if r["domain"] == d])
                                                for d in sorted({r["domain"] for r in rp})}
                row["per_domain_safe_precision"] = {d: _mm([r["by_budget"][b]["safe_precision"] for r in rp if r["domain"] == d])
                                                    for d in sorted({r["domain"] for r in rp})}
                tab[b] = row
            qi = [r["queries_to_identify"] for r in rp if r["queries_to_identify"] is not None]
            S[pol] = dict(by_budget=tab, frac_identified_within_max=len(qi) / len(rp),
                          mean_queries_to_identify=_mm(qi), max_queries_to_identify=max(qi) if qi else None,
                          median_queries_to_identify=statistics.median(qi) if qi else None,
                          mean_n_hyp0=_mm([r["n_hyp0"] for r in rp]), max_n_hyp0=max(r["n_hyp0"] for r in rp),
                          any_truncated=any(r["truncated"] for r in rp),
                          any_sampled_queries=any(r["sampled_queries"] for r in rp),
                          stops=dict((k, sum(r["stop"] == k for r in rp)) for k in ("identified", "budget", "exhausted")),
                          mean_seconds=_mm([r["seconds"] for r in rp]),
                          privileged_calls=sum(r["n_edge_calls"] for r in rp))
        et = [r for r in rs if r["policy"] == "edge_teacher"]
        S["edge_teacher"] = dict(n=len(et), exact=_mm([r["exact"] for r in et]), mean_calls=_mm([r["calls"] for r in et]),
                                 mean_incident_covers=_mm([r["n_incident_covers"] for r in et]),
                                 calls_equal_covers_plus_2=all(r["calls"] == r["n_incident_covers"] + 2 for r in et),
                                 binary_label_calls=sum(r["n_label_calls"] for r in et))
        ex = next((r for r in rs if r.get("indistinguishable_after_1_query")), None)
        if ex:
            S["example_indistinguishable_pair"] = dict(domain=ex["domain"], method=ex["method"], p=ex["p"],
                                                       **ex["indistinguishable_after_1_query"])
        for pol in ("target_order", "unordered"):
            rp = [r for r in rs if r["policy"] == pol]
            bd = defaultdict(list)
            for r in rp:
                bd[r["domain"]].append(r)
            S[pol] = dict(n=len(rp), exact=_mm([r["exact"] for r in rp]), precision=_mm([r["precision"] for r in rp]),
                          recall=_mm([r["recall"] for r in rp]), min_recall=min(r["recall"] for r in rp),
                          min_precision=min(r["precision"] for r in rp),
                          precision_domain_macro=_mm([_mm([r["precision"] for r in v]) for v in bd.values()]),
                          recall_domain_macro=_mm([_mm([r["recall"] for r in v]) for v in bd.values()]),
                          exact_domain_macro=_mm([_mm([r["exact"] for r in v]) for v in bd.values()]))
        return S


if __name__ == "__main__":
    s = run(limit=int(sys.argv[1]) if len(sys.argv) > 1 else None)
    for sem, S in s.items():
        if not isinstance(S, dict):
            continue
        print(sem, S["n_cases"], S["edge_teacher"], "\n  target_order", S["target_order"], "\n  unordered", S["unordered"])
        for pol in POLICIES:
            print(" ", pol, {b: (round(v["identified"], 3), round(v["safe_precision"], 3), round(v["rand_precision"], 3), round(v["rand_recall"], 3), round(v["n_survivors"], 1))
                             for b, v in S[pol]["by_budget"].items()}, S[pol]["mean_queries_to_identify"], S[pol]["max_queries_to_identify"])
