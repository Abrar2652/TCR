"""Aggregate the real-IPC TO audit into flow tables, Table-2 recalculation from
raw records, per-length / execution-aware tables and paired comparisons."""
from __future__ import annotations

import csv
import json
import os
import random
import statistics
from collections import Counter, defaultdict

from .to_audit import BASE, csv_name
from .to_exact import wilson, zero_error_upper

MODELS = ["openai-o4-mini-high", "openai-gpt-oss-120b-high"]
SHORT = {"openai-o4-mini-high": "o4-mini", "openai-gpt-oss-120b-high": "gpt-oss-120b"}


def load(model, d="results/to_audit"):
    return {r["name"]: r for r in map(json.loads, open(f"{d}/{model}.jsonl"))}


def _mean(x):
    x = [v for v in x if v is not None]
    return statistics.mean(x) if x else None


def _med(x):
    x = [v for v in x if v is not None]
    return statistics.median(x) if x else None


def cluster_boot(pairs, n=4000, seed=0, stat=statistics.mean):
    """pairs: list of (cluster, value). Resample CLUSTERS (problems)."""
    g = defaultdict(list)
    for c, v in pairs:
        if v is not None:
            g[c].append(v)
    groups = list(g.values())
    if len(groups) < 2:
        return None
    rng = random.Random(seed)
    bs = []
    for _ in range(n):
        vals = []
        for _ in range(len(groups)):
            vals.extend(groups[rng.randrange(len(groups))])
        bs.append(stat(vals))
    bs.sort()
    return [bs[int(0.025 * n)], bs[int(0.975 * n)]]


def case_stats(r):
    """Per-case derived quantities at the target length."""
    L = str(r["L"])
    e = r["per_length"][L]
    runs = e["draw_runs"]
    n = sum(x["n"] for x in runs)
    v = sum(x["valid"] for x in runs)
    out = dict(name=r["name"], domain=r["domain"], problem=r["problem"], L=r["L"],
               ambiguous=r["structure"]["ambiguous"], orig_ambiguous=r.get("original_ambiguous_flag"),
               gw=v / n if n else None, gw_n=n, gw_valid=v,
               gw_seed_sd=statistics.pstdev([x["valid"] / x["n"] for x in runs]) if len(runs) > 1 else None,
               gw_100=_mean([x["valid_first100"] / 100 for x in runs]),
               gw_100_seed_sd=statistics.pstdev([x["valid_first100"] / 100 for x in runs]) if len(runs) > 1 else None,
               dup_rate_800=_mean([1 - x["distinct"] / x["n"] for x in runs]),
               length_prob=e["length_prob"],
               exact=(e["exact_distinct"] or {}).get("precision") if e.get("exact_distinct") else None,
               exact_n=(e["exact_distinct"] or {}).get("n") if e.get("exact_distinct") else None,
               orig=(r.get("original_statistic") or {}).get("estimate"),
               binary_fail=r["binary_negative_test"]["fails"], n_neg=r["binary_negative_test"]["n_neg"],
               llm_cost=r["llm_cost"])
    h = e["heldout_gold"]
    out["recall_L"] = h["accepted"] / h["n"] if h["n"] else None
    out["recall_L_distinct"] = h["distinct_accepted"] / h["distinct"] if h.get("distinct") else None
    hw = [r["per_length"][l]["heldout_gold"] for l in r["per_length"]]
    nn = sum(x["n"] for x in hw)
    out["recall_window"] = sum(x["accepted"] for x in hw) / nn if nn else None
    out["recall_window_n"] = nn
    ws = []
    for l, el in r["per_length"].items():
        if el["draw_runs"]:
            ws.append(sum(x["valid"] for x in el["draw_runs"]) / sum(x["n"] for x in el["draw_runs"]))
    out["gw_window_uniform_mixture"] = _mean(ws)
    out["window_supported"] = len(ws)
    tab = Counter()
    for c in e.get("exec_crosstab", []):
        tab[(c["gold_member"], c["executable"], c["goal"])] += c["n"]
    out["exec_tab"] = tab
    return out


def summarize_cohort(cs, label):
    if not cs:
        return dict(label=label, n=0)
    cl = lambda k: [(c["problem"], c[k]) for c in cs]
    out = dict(label=label, n=len(cs), n_problems=len({c["problem"] for c in cs}),
               domains=dict(Counter(c["domain"] for c in cs)))
    for k in ("gw", "exact", "orig", "recall_L", "recall_window", "gw_window_uniform_mixture", "gw_100"):
        vals = [c[k] for c in cs if c[k] is not None]
        out[k] = dict(n=len(vals), mean=_mean(vals), median=_med(vals),
                      ci95_cluster_problem=cluster_boot(cl(k)),
                      n_below_0p5=sum(v < 0.5 for v in vals), n_equal_1=sum(v >= 1.0 for v in vals),
                      n_equal_0=sum(v <= 0.0 for v in vals))
    # frequency / severity / detection
    over = [c for c in cs if c["gw"] is not None and c["gw_valid"] < c["gw_n"]]
    clean = [c for c in cs if c["gw"] is not None and c["gw_valid"] == c["gw_n"]]
    out["over_acceptance_frequency"] = dict(k=len(over), n=len(over) + len(clean),
                                            rate=len(over) / max(1, len(over) + len(clean)),
                                            wilson=wilson(len(over), len(over) + len(clean)))
    out["severity_given_over_acceptance"] = dict(mean_invalid_mass=_mean([1 - c["gw"] for c in over]),
                                                 median_invalid_mass=_med([1 - c["gw"] for c in over]))
    out["zero_error_cases"] = dict(n=len(clean), draws_each=clean[0]["gw_n"] if clean else None,
                                   upper95_invalid_mass=zero_error_upper(clean[0]["gw_n"]) if clean else None,
                                   n_confirmed_exact=sum(c["exact"] == 1.0 for c in clean))
    k = sum(c["binary_fail"] for c in cs)
    out["binary_negative_test"] = dict(k=k, n=len(cs), rate=k / len(cs), wilson=wilson(k, len(cs)),
                                       mean_n_neg=_mean([c["n_neg"] for c in cs]),
                                       detection_given_over_accepting=dict(
                                           k=sum(c["binary_fail"] for c in over), n=len(over)),
                                       false_alarm_given_no_observed_invalid=dict(
                                           k=sum(c["binary_fail"] for c in clean), n=len(clean)))
    out["crosstab_binary_vs_gw_below_0p5"] = {
        f"binary_fail={b}|gw<0.5={g}": sum(1 for c in cs if c["gw"] is not None and c["binary_fail"] == b and (c["gw"] < 0.5) == g)
        for b in (True, False) for g in (True, False)}
    out["estimator_stability"] = dict(
        mean_abs_gw100_minus_gw800=_mean([abs(c["gw_100"] - c["gw"]) for c in cs if c["gw"] is not None]),
        mean_seed_sd_800=_mean([c["gw_seed_sd"] for c in cs]),
        mean_seed_sd_100=_mean([c["gw_100_seed_sd"] for c in cs]),
        mean_dup_rate_800=_mean([c["dup_rate_800"] for c in cs]),
        mean_length_yield=_mean([c["length_prob"] for c in cs]), min_length_yield=min(c["length_prob"] for c in cs))
    both = [c for c in cs if c["orig"] is not None and c["gw"] is not None]
    out["original_statistic_vs_new"] = dict(
        n=len(both), mean_orig=_mean([c["orig"] for c in both]), mean_gw=_mean([c["gw"] for c in both]),
        mean_exact=_mean([c["exact"] for c in both if c["exact"] is not None]),
        n_exact=sum(c["exact"] is not None for c in both),
        mean_abs_orig_minus_gw=_mean([abs(c["orig"] - c["gw"]) for c in both]),
        mean_abs_orig_minus_exact=_mean([abs(c["orig"] - c["exact"]) for c in both if c["exact"] is not None]),
        max_abs_orig_minus_exact=max([abs(c["orig"] - c["exact"]) for c in both if c["exact"] is not None], default=None))
    tab = Counter()
    for c in cs:
        tab.update(c["exec_tab"])
    tot = sum(tab.values())
    sol = sum(v for (g, e, go), v in tab.items() if e and go)
    gsol = sum(v for (g, e, go), v in tab.items() if g and e and go)
    gm = sum(v for (g, e, go), v in tab.items() if g)
    ex = sum(v for (g, e, go), v in tab.items() if e)
    out["execution"] = dict(
        n_draws=tot, cells=[dict(gold_member=g, executable=e, goal=go, n=v) for (g, e, go), v in sorted(tab.items())],
        gold_member_draws=gm, executable_draws=ex, executable_and_goal_draws=sol,
        gold_member_given_repaired_solution=dict(numerator=gsol, denominator=sol, value=gsol / sol if sol else None),
        retained_fraction=sol / tot if tot else None,
        executable_given_gold_member=dict(numerator=sum(v for (g, e, go), v in tab.items() if g and e), denominator=gm),
        solution_given_gold_member=dict(numerator=gsol, denominator=gm),
        non_member_but_solution=sum(v for (g, e, go), v in tab.items() if (not g) and e and go))
    # per-case macro version (each case weight 1)
    per = []
    for c in cs:
        t = c["exec_tab"]
        s = sum(v for (g, e, go), v in t.items() if e and go)
        if s:
            per.append((c["problem"], sum(v for (g, e, go), v in t.items() if g and e and go) / s))
    out["execution"]["per_case_gold_member_given_solution"] = dict(
        n_cases_with_any_solution_draw=len(per), mean=_mean([v for _, v in per]), ci95_cluster_problem=cluster_boot(per))
    return out


def per_length_table(recs):
    tab = {}
    for off in range(-2, 3):
        gw, ex, rc, sup, gsup = [], [], [], 0, 0
        for r in recs:
            e = r["per_length"].get(str(r["L"] + off))
            if e is None:
                continue
            if e["draw_runs"]:
                sup += 1
                gw.append(sum(x["valid"] for x in e["draw_runs"]) / sum(x["n"] for x in e["draw_runs"]))
            if e.get("exact_distinct") and e["exact_distinct"].get("precision") is not None:
                ex.append(e["exact_distinct"]["precision"])
            h = e["heldout_gold"]
            if h["n"]:
                gsup += 1
                rc.append(h["accepted"] / h["n"])
        tab[f"L{off:+d}"] = dict(n_cases=len(recs), repaired_support=sup, zero_support=len(recs) - sup,
                                 gold_pruned_support=gsup, gw_mean=_mean(gw), gw_median=_med(gw),
                                 exact_n=len(ex), exact_mean=_mean(ex), recall_n=len(rc), recall_mean=_mean(rc))
    return tab


def fp_length_distribution(recs):
    h = Counter()
    for r in recs:
        for x in r["unconditional"]["hist"]:
            h[(x["len_minus_L"], x["gold_member"])] += x["n"]
    offs = sorted({k[0] for k in h})
    return [dict(len_minus_L=o, invalid=h[(o, False)], valid=h[(o, True)]) for o in offs]


def flow(model, recs):
    rows = [r for r in csv.DictReader(open(f"{BASE}/zenodo/data/raw/{csv_name(model)}")) if r["path"]]
    st = Counter(r["status"] for r in rows)
    stages = Counter(r["stage"] for r in recs.values())
    scored = [r for r in recs.values() if r["stage"] == "scored"]
    by = [r["bytes"] for r in recs.values() if "bytes" in r]
    return dict(csv_rows=len(rows), csv_status=dict(st), audit_stages=dict(stages),
                cache_available=sum(b.get("available", False) for b in by),
                masked_rules_bytes_equal=sum(b.get("rules_bytes_equal", False) for b in by),
                masked_target_bytes_equal=sum(b.get("target_bytes_equal", False) for b in by),
                bytes_checked=len(by),
                decoded=len(by), target_success=sum(r.get("target_success", False) for r in recs.values()),
                scored=len(scored),
                llm_repair_only_insertions=sum(r["llm_only_insertions"] for r in scored),
                structurally_ambiguous=sum(r["structure"]["ambiguous"] for r in scored),
                per_domain_scored=dict(Counter(r["domain"] for r in scored)),
                per_domain_unscored=dict(Counter(r["domain"] for r in recs.values()
                                                 if r["stage"] not in ("scored", "not_audited"))),
                labeler_spot_checks=sum(r["labeler"]["spot_checked"] for r in scored),
                labeler_spot_disagreements=sum(r["labeler"]["spot_disagree"] for r in scored),
                pcfg_not_converged=sum(not r["pcfg"]["converged"] for r in scored),
                seconds_total=sum(r.get("seconds", 0) for r in scored))


def run(out_dir="results"):
    out = dict(models={})
    data = {m: load(m) for m in MODELS}
    scored = {m: {n: r for n, r in data[m].items() if r["stage"] == "scored"} for m in MODELS}
    common = sorted(set(scored[MODELS[0]]) & set(scored[MODELS[1]]))
    out["overlap"] = dict(scored_o4=len(scored[MODELS[0]]), scored_oss=len(scored[MODELS[1]]), common=len(common),
                          only_o4=len(set(scored[MODELS[0]]) - set(common)), only_oss=len(set(scored[MODELS[1]]) - set(common)))
    cs_all = {}
    for m in MODELS:
        cs = {n: case_stats(r) for n, r in scored[m].items()}
        cs_all[m] = cs
        cohorts = {
            "full_scored": list(cs.values()),
            "common_instances": [cs[n] for n in common],
            "structurally_ambiguous": [c for c in cs.values() if c["ambiguous"]],
            "structurally_unambiguous": [c for c in cs.values() if not c["ambiguous"]],
            "common_structurally_ambiguous": [cs[n] for n in common if cs[n]["ambiguous"]],
        }
        mo = dict(flow=flow(m, data[m]), cohorts={k: summarize_cohort(v, k) for k, v in cohorts.items()},
                  per_length_full=per_length_table(list(scored[m].values())),
                  per_length_common=per_length_table([scored[m][n] for n in common]),
                  false_positive_length_distribution=fp_length_distribution(list(scored[m].values())),
                  per_domain={})
        for d in sorted({c["domain"] for c in cs.values()}):
            dc = [c for c in cs.values() if c["domain"] == d]
            s = summarize_cohort(dc, d)
            mo["per_domain"][d] = dict(n=len(dc), n_ambiguous=sum(c["ambiguous"] for c in dc),
                                       gw_mean=s["gw"]["mean"], gw_median=s["gw"]["median"],
                                       exact_n=s["exact"]["n"], exact_mean=s["exact"]["mean"],
                                       recall_window_mean=s["recall_window"]["mean"],
                                       binary_fail=s["binary_negative_test"]["k"],
                                       over_accepting=s["over_acceptance_frequency"]["k"],
                                       gold_member_given_solution=s["execution"]["gold_member_given_repaired_solution"],
                                       solution_given_gold_member=s["execution"]["solution_given_gold_member"],
                                       retained_fraction=s["execution"]["retained_fraction"])
        # agreement between the original ambiguity flag and the structural one
        ab = Counter((c["ambiguous"], c["orig_ambiguous"]) for c in cs.values())
        mo["ambiguity_flags"] = [dict(structural=k[0], original_sample_based=k[1], n=v) for k, v in ab.items()]
        out["models"][SHORT[m]] = mo
    # paired differences on shared cases (descriptive; NOT a ranking of LLMs)
    a, b = cs_all[MODELS[0]], cs_all[MODELS[1]]
    diffs = [(a[n]["problem"], a[n]["gw"] - b[n]["gw"]) for n in common if a[n]["gw"] is not None and b[n]["gw"] is not None]
    out["paired_o4_minus_oss_gw"] = dict(n=len(diffs), mean=_mean([d for _, d in diffs]),
                                         ci95_cluster_problem=cluster_boot(diffs),
                                         n_identical_repair_metric=sum(abs(d) < 1e-12 for _, d in diffs),
                                         n_o4_higher=sum(d > 1e-12 for _, d in diffs), n_oss_higher=sum(d < -1e-12 for _, d in diffs))
    json.dump(out, open(f"{out_dir}/to_audit_summary.json", "w"), indent=1, default=str)
    with open(f"{out_dir}/to_audit_cases.jsonl", "w") as f:
        for m in MODELS:
            for c in cs_all[m].values():
                c = dict(c, model=SHORT[m])
                c["exec_tab"] = [dict(gold_member=k[0], executable=k[1], goal=k[2], n=v) for k, v in c["exec_tab"].items()]
                f.write(json.dumps(c) + "\n")
    return out


if __name__ == "__main__":
    o = run()
    print(json.dumps(o["overlap"]), json.dumps(o["paired_o4_minus_oss_gw"]))
    for m, mo in o["models"].items():
        print(m, json.dumps(mo["flow"]))
        for k, c in mo["cohorts"].items():
            if c["n"]:
                print("  ", k, c["n"], {x: (c[x]["n"], round(c[x]["mean"], 4) if c[x]["mean"] is not None else None,
                                         round(c[x]["median"], 4) if c[x]["median"] is not None else None)
                                     for x in ("gw", "exact", "orig", "recall_L", "recall_window")},
                      "freq", c["over_acceptance_frequency"]["k"], "/", c["over_acceptance_frequency"]["n"],
                      "bin", c["binary_negative_test"]["k"], "exec", c["execution"]["gold_member_given_repaired_solution"],
                      c["execution"]["solution_given_gold_member"])
        print("  per_length", json.dumps(mo["per_length_full"]))
