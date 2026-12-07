"""Aggregate the TO selector / limited-feedback experiment (IPC and synthetic)."""
from __future__ import annotations

import json
import os
import statistics
from collections import Counter, defaultdict

from .agg_to import cluster_boot

METRICS = ("gw_L", "gw_window_mean", "exact_distinct_L", "recall", "recall_novel")
SELS = ["uniform", "native_first", "target_local_neg", "branch_diverse_neg", "branch_diverse_pos_then_neg",
        "privileged_gold_structural", "oracle_ceiling_gw_L", "cached_o4", "cached_gpt-oss"]


def _m(x):
    x = [v for v in x if v is not None]
    return statistics.mean(x) if x else None


def table(cases, baseline="uniform"):
    out = {}
    for s in SELS:
        cs = [c for c in cases if s in c["selectors"]]
        if not cs:
            continue
        row = dict(n=len(cs), mean_tie_size=_m([c["selectors"][s]["tie_size"] for c in cs]))
        for k in METRICS:
            row[k] = _m([c["selectors"][s].get(k) for c in cs])
        d = [(c["problem"], c["selectors"][s]["gw_L"] - c["selectors"][baseline]["gw_L"]) for c in cs]
        row["gw_L_minus_uniform"] = dict(mean=_m([v for _, v in d]), ci95_cluster_problem=cluster_boot(d),
                                         improved=sum(v > 1e-9 for _, v in d), tied=sum(abs(v) <= 1e-9 for _, v in d),
                                         harmed=sum(v < -1e-9 for _, v in d))
        dw = [(c["problem"], c["selectors"][s]["gw_window_mean"] - c["selectors"][baseline]["gw_window_mean"]) for c in cs]
        row["gw_window_minus_uniform"] = dict(mean=_m([v for _, v in dw]), ci95_cluster_problem=cluster_boot(dw),
                                              improved=sum(v > 1e-9 for _, v in dw), tied=sum(abs(v) <= 1e-9 for _, v in dw),
                                              harmed=sum(v < -1e-9 for _, v in dw))
        dr = [(c["problem"], c["selectors"][s]["recall"] - c["selectors"][baseline]["recall"]) for c in cs
              if c["selectors"][s].get("recall") is not None and c["selectors"][baseline].get("recall") is not None]
        row["recall_minus_uniform"] = dict(n=len(dr), mean=_m([v for _, v in dr]), ci95_cluster_problem=cluster_boot(dr),
                                           improved=sum(v > 1e-9 for _, v in dr), harmed=sum(v < -1e-9 for _, v in dr))
        out[s] = row
    return out


def limited(cases):
    out = {}
    if not cases:
        return out
    budgets = sorted(cases[0]["limited"]["disagreement"], key=int)
    for b in budgets:
        row = {}
        for k in ("gw_L", "recall", "gw_window_mean"):
            a = [(c["problem"], c["limited"]["disagreement"][b][k]) for c in cases]
            p = [(c["problem"], _m([s[b][k] for s in c["limited"]["passive_random"]])) for c in cases]
            ceil = [c["selectors"]["oracle_ceiling_gw_L"][k] for c in cases]
            uni = [c["selectors"]["uniform"][k] for c in cases]
            d = [(x[0], x[1] - y[1]) for x, y in zip(a, p) if x[1] is not None and y[1] is not None]
            row[k] = dict(disagreement=_m([v for _, v in a]), passive_random=_m([v for _, v in p]),
                          uniform_zero_feedback=_m(uni), gold_ceiling=_m(ceil),
                          disagreement_minus_passive=dict(mean=_m([v for _, v in d]), ci95_cluster_problem=cluster_boot(d),
                                                          improved=sum(v > 1e-9 for _, v in d), tied=sum(abs(v) <= 1e-9 for _, v in d),
                                                          harmed=sum(v < -1e-9 for _, v in d)))
        dz = [(c["problem"], c["limited"]["disagreement"][b]["gw_L"] - c["selectors"]["uniform"]["gw_L"]) for c in cases]
        row["disagreement_gw_L_minus_zero_feedback"] = dict(mean=_m([v for _, v in dz]), ci95_cluster_problem=cluster_boot(dz),
                                                            improved=sum(v > 1e-9 for _, v in dz), tied=sum(abs(v) <= 1e-9 for _, v in dz),
                                                            harmed=sum(v < -1e-9 for _, v in dz))
        row["mean_queries_used"] = _m([c["limited"]["disagreement"][b]["queries"] for c in cases])
        row["mean_tie_size"] = _m([c["limited"]["disagreement"][b]["tie_size"] for c in cases])
        out[b] = row
    return out


def summarize(recs, label):
    st = Counter(r["stage"] for r in recs)
    ok = [r for r in recs if r["stage"] == "ok"]
    multi = [r for r in ok if r["pool_size"] > 1]
    def _rng(r, k):
        v = r["pool_metric_range"].get(k)
        return bool(v) and v[0] < v[1] - 1e-9
    informative = [r for r in ok if _rng(r, "gw_L") or _rng(r, "gw_window_mean") or _rng(r, "recall")]
    informative_L = [r for r in ok if _rng(r, "gw_L")]
    held = [r for r in ok if r.get("split") == "heldout"]
    out = dict(label=label, stages=dict(st), n_ok=len(ok), n_problems=len({r["problem"] for r in ok}),
               per_domain_ok=dict(Counter(r["domain"] for r in ok)),
               per_domain_not_ok=dict(Counter(r["domain"] for r in recs if r["stage"] != "ok")),
               complete_pools=sum(r["complete_pool"] for r in ok), capped_pools=sum(not r["complete_pool"] for r in ok),
               evaluated_subsample=sum(r["evaluated_subsample"] for r in ok),
               pool_size=dict(median=statistics.median([r["pool_size"] for r in ok]) if ok else None,
                              max=max([r["pool_size"] for r in ok], default=None),
                              n_single=sum(r["pool_size"] == 1 for r in ok), n_multi=len(multi)),
               duplicates_removed_total=sum(r["duplicates_removed"] for r in ok),
               min_cost=dict(Counter(r["cost"] for r in ok)),
               n_informative=len(informative), n_informative_at_L=len(informative_L),
               informative_definition="pool members differ on held-out gw_L, gw_window_mean or recall",
               pool_contains_gw_L_1=sum(r["selectors"]["oracle_ceiling_gw_L"]["gw_L"] >= 1.0 for r in ok),
               pool_contains_gw_L_1_among_informative=sum(r["selectors"]["oracle_ceiling_gw_L"]["gw_L"] >= 1.0 for r in informative),
               pool_seconds=dict(median=statistics.median([r["pool_seconds"] for r in ok]) if ok else None,
                                 max=max([r["pool_seconds"] for r in ok], default=None)),
               total_seconds=sum(r.get("seconds", 0) for r in recs),
               split=dict(Counter(r.get("split") for r in ok)),
               labeler_spot=dict(checked=sum(r["labeler"]["spot_checked"] for r in ok),
                                 disagree=sum(r["labeler"]["spot_disagree"] for r in ok)),
               feedback_labels=dict(target_local=_m([r["feedback"]["labels_spent"]["target_local"] for r in ok]),
                                    branch_diverse=_m([r["feedback"]["labels_spent"]["branch_diverse"] for r in ok]),
                                    teacher_positives=_m([r["feedback"]["n_teacher_pos"] for r in ok]),
                                    teacher_pos_overlap_with_heldout=_m([r["feedback"]["teacher_pos_overlap_with_heldout_pos"] for r in ok])))
    # cached LLM outputs vs exact minimum cost
    cached = {}
    for lab in ("o4", "gpt-oss"):
        cs = [r for r in recs if r.get("cached", {}).get(lab) and r.get("cost") is not None]
        cached[lab] = dict(n=len(cs), at_min_cost=sum(r["cached"][lab]["cost"] == r["cost"] for r in cs),
                           above_min_cost=sum(r["cached"][lab]["cost"] > r["cost"] for r in cs),
                           below_min_cost=sum(r["cached"][lab]["cost"] < r["cost"] for r in cs),
                           in_pool=sum(r["cached"][lab]["in_pool"] for r in cs),
                           mean_excess_cost=_m([r["cached"][lab]["cost"] - r["cost"] for r in cs]),
                           max_excess_cost=max([r["cached"][lab]["cost"] - r["cost"] for r in cs], default=None))
    out["cached_vs_min_cost"] = cached
    out["selectors"] = dict(full_population=table(ok), multi_candidate=table(multi), informative=table(informative),
                            heldout_split=table(held), heldout_informative=table([r for r in informative if r.get("split") == "heldout"]))
    out["limited_feedback"] = dict(full_population=limited(ok), informative=limited(informative),
                                   heldout_informative=limited([r for r in informative if r.get("split") == "heldout"]))
    bd = defaultdict(list)
    for r in informative:
        bd[r["domain"]].append(r)
    out["per_domain_informative"] = {d: dict(n=len(v), uniform=_m([r["selectors"]["uniform"]["gw_L"] for r in v]),
                                             branch_diverse=_m([r["selectors"]["branch_diverse_neg"]["gw_L"] for r in v]),
                                             target_local=_m([r["selectors"]["target_local_neg"]["gw_L"] for r in v]),
                                             ceiling=_m([r["selectors"]["oracle_ceiling_gw_L"]["gw_L"] for r in v]),
                                             q8=_m([r["limited"]["disagreement"]["8"]["gw_L"] for r in v]),
                                             passive8=_m([_m([s["8"]["gw_L"] for s in r["limited"]["passive_random"]]) for r in v]))
                                     for d, v in sorted(bd.items())}
    # one success and one residual failure (worked examples)
    succ = max(informative, key=lambda r: r["limited"]["disagreement"]["16"]["gw_L"] - r["selectors"]["uniform"]["gw_L"], default=None)
    fail = max(informative, key=lambda r: r["selectors"]["oracle_ceiling_gw_L"]["gw_L"] - r["limited"]["disagreement"]["16"]["gw_L"], default=None)
    for nm, r in (("example_success", succ), ("example_residual_failure", fail)):
        if r:
            out[nm] = dict(name=r["name"], pool_size=r["pool_size"], cost=r["cost"], uniform=r["selectors"]["uniform"]["gw_L"],
                           ceiling=r["selectors"]["oracle_ceiling_gw_L"]["gw_L"],
                           by_budget={b: v["gw_L"] for b, v in r["limited"]["disagreement"].items()},
                           recall_by_budget={b: v["recall"] for b, v in r["limited"]["disagreement"].items()})
    return out


def summarize_bound(recs):
    """Query-complexity and noisy-validator analysis (to_selector_bound.py)."""
    ok = [r for r in recs if r["stage"] == "ok"]
    match = [r for r in ok if r["rederivation_matches"]]
    out = dict(n=len(recs), n_ok=len(ok), n_rederivation_matches=len(match),
               stages={s: sum(r["stage"] == s for r in recs) for s in sorted({r["stage"] for r in recs})})
    # A pool larger than the evaluation cap is subsampled and always keeps the solver's own first
    # optimum, which depends on the solver run; such pools can differ from the stored record by
    # that one candidate (rederivation_matches = False).  They are analysed all the same.
    out["mismatch_only_in_subsampled_pools"] = all(r["pool_size"] > 300 for r in ok if not r["rederivation_matches"])
    for label, v in (("all_pools", ok), ("multi_class", [r for r in ok if r["classes"]["k"] > 1]),
                     ("multi_class_heldout", [r for r in ok if r["classes"]["k"] > 1 and r["split"] == "heldout"]),
                     ("multi_class_exact_rederivation", [r for r in match if r["classes"]["k"] > 1])):
        if not v:
            continue
        c = [r["classes"] for r in v]
        real = [x for x in c if x["realizable"]]
        out[label] = dict(
            n=len(v), k_mean=_m([x["k"] for x in c]), k_median=statistics.median(x["k"] for x in c), k_max=max(x["k"] for x in c),
            realizable=len(real), greedy_queries_mean=_m([x["greedy_queries"] for x in c]),
            greedy_queries_max=max(x["greedy_queries"] for x in c),
            greedy_within_k_minus_1=sum(x["greedy_queries"] <= x["k_minus_1"] for x in c),
            realizable_greedy_queries_mean=_m([x["greedy_queries"] for x in real]),
            realizable_log2k_mean=_m([x["log2k_ceil"] for x in real]),
            realizable_greedy_equals_log2k=sum(x["greedy_queries"] == x["log2k_ceil"] for x in real),
            realizable_identified=sum(x["n_alive"] == 1 and x["greedy_status"] == "separated" for x in real),
            unrealizable_detected_by_elimination=sum(x["greedy_status"] == "unrealizable_detected" for x in c),
            best_agreement_mean=_m([x["best_agreement"] for x in c]),
            best_class_gw_L=_m([x["best_class_gw_L"] for x in c]), pool_best_gw_L=_m([x["pool_best_gw_L"] for x in c]),
            pool_mean_gw_L=_m([x["pool_mean_gw_L"] for x in c]),
            noisy={eta: {pol: {b: {m: _m([r["noisy"][eta][pol][b][m] for r in v]) for m in ("gw_L", "recall")}
                               for b in ("0", "1", "2", "4", "8", "16", "32")} for pol in ("disagreement", "passive")}
                   for eta in ("0.0", "0.1", "0.2")})
    return out


def run(out_dir="results"):
    out = {}
    for label, f in (("ipc", "to_selector_ipc.jsonl"), ("synthetic", "to_selector_synthetic.jsonl")):
        p = f"{out_dir}/{f}"
        if os.path.exists(p):
            recs = [json.loads(l) for l in open(p)]
            for extra in ("to_selector_ipc_large.jsonl", "to_selector_ipc_coreguided.jsonl"):
                p2 = f"{out_dir}/{extra}"
                if label == "ipc" and os.path.exists(p2):
                    over = {r["name"]: r for r in map(json.loads, open(p2))}
                    recs = [over.pop(r["name"], r) for r in recs] + list(over.values())
            out[label] = summarize(recs, label)
            if label == "synthetic":
                fam = defaultdict(list)
                for r in recs:
                    if r["stage"] == "ok":
                        fam[r["family"]].append(r)
                out["synthetic_per_family"] = {f2: dict(n=len(v), pool_size=sorted({r["pool_size"] for r in v}),
                                                        **{s: _m([r["selectors"][s]["gw_L"] for r in v]) for s in SELS if s in v[0]["selectors"]},
                                                        uniform_gw_window=_m([r["selectors"]["uniform"]["gw_window_mean"] for r in v]),
                                                        branch_diverse_gw_window=_m([r["selectors"]["branch_diverse_neg"]["gw_window_mean"] for r in v]),
                                                        target_local_gw_window=_m([r["selectors"]["target_local_neg"]["gw_window_mean"] for r in v]),
                                                        uniform_recall=_m([r["selectors"]["uniform"]["recall"] for r in v]),
                                                        branch_diverse_recall=_m([r["selectors"]["branch_diverse_neg"]["recall"] for r in v]))
                                                for f2, v in fam.items()}
    pb = f"{out_dir}/to_selector_bound.jsonl"
    if os.path.exists(pb):
        out["bound"] = summarize_bound([json.loads(l) for l in open(pb)])
    json.dump(out, open(f"{out_dir}/to_selector_summary.json", "w"), indent=1)
    return out


if __name__ == "__main__":
    o = run()
    for lab in ("ipc", "synthetic"):
        if lab not in o:
            continue
        s = o[lab]
        print(lab, {k: s[k] for k in ("stages", "n_ok", "complete_pools", "pool_size", "n_informative", "pool_contains_gw_L_1",
                                      "pool_contains_gw_L_1_among_informative", "min_cost", "split", "cached_vs_min_cost")})
        for pop in ("full_population", "informative", "heldout_informative"):
            print(" ", pop)
            for sel, row in s["selectors"][pop].items():
                print(f"    {sel:30s} n={row['n']:3d} gw_L={row['gw_L']:.3f} win={row['gw_window_mean']:.3f} rec={row['recall'] if row['recall'] is None else round(row['recall'],3)} "
                      f"d={row['gw_L_minus_uniform']['mean']:+.3f} {row['gw_L_minus_uniform']['ci95_cluster_problem']} +{row['gw_L_minus_uniform']['improved']}/={row['gw_L_minus_uniform']['tied']}/-{row['gw_L_minus_uniform']['harmed']}")
            for b, row in s["limited_feedback"].get(pop, {}).items():
                g = row["gw_L"]
                print(f"    q={b:>2s} active={g['disagreement']:.3f} passive={g['passive_random']:.3f} ceil={g['gold_ceiling']:.3f} "
                      f"diff={g['disagreement_minus_passive']['mean']:+.3f} {g['disagreement_minus_passive']['ci95_cluster_problem']} rec_active={row['recall']['disagreement']} rec_passive={row['recall']['passive_random']}")
    print(json.dumps(o.get("synthetic_per_family"), indent=0)[:1500])
