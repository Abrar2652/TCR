"""Aggregate the non-chain PO benchmark (po_nonchain_runs.jsonl) per source tier."""
from __future__ import annotations

import json
import random
import statistics
from collections import defaultdict

BUD = ["0", "1", "2", "4", "8", "16"]
NB = ["1", "2", "4", "8", "16", "32"]


def _m(xs):
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs) if xs else None


def _boot(groups, fn, n=2000, seed=0):
    """Cluster bootstrap over posets; groups: dict cluster -> list of rows."""
    rng = random.Random(seed)
    keys = sorted(groups)
    vals = []
    for _ in range(n):
        rows = [r for k in rng.choices(keys, k=len(keys)) for r in groups[k]]
        v = fn(rows)
        if v is not None:
            vals.append(v)
    vals.sort()
    return [vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]] if vals else None


def _tier(rs):
    by = defaultdict(list)
    for r in rs:
        by[r["policy"]].append(r)
    posets = {(r["domain"], r["file"], r["method"]) for r in rs}
    units = {(r["domain"], r["file"], r["method"], r["p"]) for r in rs}
    out = dict(n_posets=len(posets), n_units=len(units), n_domains=len({r["domain"] for r in rs}),
               mean_n=_m([r["n"] for r in by["unordered"]]), mean_gold_linext=_m([r.get("gold_linext") for r in by["unordered"]]),
               mean_incident_covers=_m([r["n_incident_covers"] for r in by["unordered"]]))
    for pol in ("unordered", "target_order", "edge_teacher"):
        v = by[pol]
        out[pol] = dict(n=len(v), exact=_m([r["exact"] for r in v]), precision=_m([r["precision"] for r in v]),
                        recall=_m([r["recall"] for r in v]), calls=_m([r.get("calls") for r in v]))
    g = defaultdict(list)
    for r in by["target_order"]:
        g[(r["domain"], r["file"], r["method"])].append(r)
    out["target_order"]["exact_ci95_poset_cluster"] = _boot(g, lambda rows: _m([r["exact"] for r in rows]))
    out["target_order"]["recall_ci95_poset_cluster"] = _boot(g, lambda rows: _m([r["recall"] for r in rows]))
    for pol in ("disagreement", "random_dist", "passive"):
        v = by[pol]
        q = [r["queries_to_identify"] for r in v if r["queries_to_identify"] is not None]
        out[pol] = dict(n=len(v), identified_share=len(q) / len(v) if v else None,
                        queries_mean=_m(q), queries_median=statistics.median(q) if q else None, queries_max=max(q) if q else None,
                        mean_hypotheses=_m([r["n_hyp0"] for r in v]), truncated=sum(r["truncated"] for r in v),
                        sampled_queries=sum(r["sampled_queries"] for r in v),
                        by_budget={b: dict(identified=_m([r["by_budget"][b]["identified"] for r in v]),
                                           safe_precision=_m([r["by_budget"][b]["safe_precision"] for r in v]),
                                           safe_recall=_m([r["by_budget"][b]["safe_recall"] for r in v]),
                                           rand_precision=_m([r["by_budget"][b]["rand_precision"] for r in v]),
                                           rand_recall=_m([r["by_budget"][b]["rand_recall"] for r in v])) for b in BUD})
        if pol == "disagreement":
            g = defaultdict(list)
            for r in v:
                g[(r["domain"], r["file"], r["method"])].append(r)
            out[pol]["queries_mean_ci95_poset_cluster"] = _boot(g, lambda rows: _m([r["queries_to_identify"] for r in rows]))
    nz = [r for r in by["noisy"] if r.get("stage") == "ok"]
    out["noisy"] = dict(n_skipped=sum(r.get("stage") != "ok" for r in by["noisy"]),
                        truth_in_space=_m([r["truth_in_space"] for r in nz]))
    for eta in sorted({r["eta"] for r in nz}):
        for learner in ("bayes", "eliminate"):
            v = [r for r in nz if r["eta"] == eta and r["learner"] == learner]
            out["noisy"][f"eta={eta}|{learner}"] = dict(
                n=len(v), collapsed=_m([r["collapsed"] for r in v]),
                exact={b: _m([r["by_budget"][b]["exact"] for r in v]) for b in NB},
                precision={b: _m([r["by_budget"][b]["precision"] for r in v]) for b in NB},
                recall={b: _m([r["by_budget"][b]["recall"] for r in v]) for b in NB})
    return out


def run(out_dir="results"):
    rs = [json.loads(l) for l in open(f"{out_dir}/po_nonchain_runs.jsonl")]
    out = dict(census=json.load(open(f"{out_dir}/po_nonchain_census.json")), tiers={})
    for src in ("methods", "unfolded", "synthetic"):
        v = [r for r in rs if r["source"] == src]
        if not v:
            continue
        out["tiers"][src] = _tier(v)
        if src != "synthetic":
            pv = [r for r in v if r["is_prim"]]
            if pv:
                out["tiers"][src + "_primitive_only"] = _tier(pv)
            out["tiers"][src + "_per_domain"] = {d: {k: t[k] for k in ("n_posets", "n_units", "unordered", "target_order")} | {
                "disagreement_queries_mean": t["disagreement"]["queries_mean"]}
                for d in sorted({r["domain"] for r in v}) for t in [_tier([r for r in v if r["domain"] == d])]}
        else:
            for fam in sorted({r["domain"].split("/")[0] for r in v}):
                t = _tier([r for r in v if r["domain"].split("/")[0] == fam])
                out["tiers"][f"synthetic:{fam}"] = {k: t[k] for k in ("n_posets", "n_units", "mean_gold_linext", "unordered", "target_order", "edge_teacher")} | {
                    "disagreement": {k: t["disagreement"][k] for k in ("identified_share", "queries_mean", "queries_max")},
                    "passive": {k: t["passive"][k] for k in ("identified_share", "queries_mean")}}
    json.dump(out, open(f"{out_dir}/po_nonchain_summary.json", "w"), indent=1)
    return out


if __name__ == "__main__":
    o = run()
    for k, t in o["tiers"].items():
        if "target_order" in t and "disagreement" in t:
            print(k, t.get("n_posets"), t.get("n_units"), "target-order exact", t["target_order"]["exact"],
                  "recall", t["target_order"]["recall"], "queries", t["disagreement"].get("queries_mean"))
