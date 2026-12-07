"""Aggregate multiplan_repair.jsonl -> multiplan_repair_summary.json.

Per instance, every arm reports the uniform expectation over its optimal consistent pool.
Paired differences against k = 0 (the minimum-cost set M*, same run, same evaluation) with
95% problem-cluster bootstrap intervals (4,000 replicates, as agg_to).  When an instance has
fewer than k distinct valid plans in the gold window, all available plans are used
(``k_eff``); such instances are counted.  Recall is measured on held-out gold window plans
that are not among the 8 example plans, so it exists only where such plans remain
(``n_recall`` per arm).

Run:  python -m experiments.agg_multiplan
"""
from __future__ import annotations

import json
import os
import statistics

from .agg_to import cluster_boot
from .to_selector import split_of

IN = "results/multiplan_repair.jsonl"
OUT = "results/multiplan_repair_summary.json"
SIB = "results/sibling_alphabet.json"  # from experiments.sibling_alphabet (optional)
LOC = "results/location_accuracy.jsonl"  # from experiments.location_accuracy (optional)
FRONT = "results/to_frontier.jsonl"     # cost layers c*, c*+1, c*+2 without labels
SVR = "results/select_vs_resolve.jsonl"  # from experiments.select_vs_resolve (optional)
LSRC = "results/label_source.jsonl"  # from experiments.label_source (optional)
LLM = "results/llm_multiplan.jsonl"  # from experiments.llm_multiplan (optional)
EVAL_CAP = 60
ENUM_S = 900  # multiplan_repair.ENUM_S
EPS = 1e-9
METRICS = ("gw_L", "recall", "gw_window", "precise_share", "gw_L_best", "cost")


def complete_of(row):
    """Whether an arm's optimal pool is known to be completely enumerated.  Rows written before
    multiplan_repair._solve_pool propagated enumerate_optimal's flag (no ``enum_flag``) set
    complete = optimal and pool < 300, which a time-cut enumeration (ENUM_S = 900 s) also
    satisfies; for them the flag is trusted only when solve + enumeration took < 900 s, since
    only then can the enumeration not have been cut."""
    if not row or not row.get("complete"):
        return False
    return bool(row.get("enum_flag")) or row.get("seconds", ENUM_S) < ENUM_S


def _prob(name):
    return name.rsplit("/", 1)[0]


def _teacher(r, k):
    rows = [x for x in r["teacher"] if x.get("gw_L") is not None]
    if not rows:
        return None
    cand = [x for x in rows if x["k"] <= k]
    return max(cand, key=lambda x: x["k"]) if cand else None


def _query(r, k, B):
    """State after B queries.  The loop stops early when no unlabeled draw remains; the
    pool is then unchanged, so the last state (or the pre-query pool) is carried forward.
    The arm exists only if k plans were available."""
    if k > r["n_teacher_available"]:
        return None
    rows = [x for x in r["queries"] if x["k"] == k and x["B"] <= B]
    if rows:
        return max(rows, key=lambda x: x["B"])
    return next((x for x in r["teacher"] if x["k"] == k and x.get("gw_L") is not None), None)


def _in_c2(r):
    """Main-text cohort: >= 2 valid window plans and every reported arm present."""
    if r["n_teacher_available"] < 2:
        return False
    t2, b4 = _teacher(r, 2), _query(r, 2, 4)
    return t2 is not None and t2["k"] == 2 and b4 is not None and b4.get("gw_L") is not None


def _paired(recs, f, g, key):
    d = []
    for r in recs:
        a, b = f(r), g(r)
        if a is None or b is None or a.get(key) is None or b.get(key) is None:
            continue
        d.append((_prob(r["name"]), a[key] - b[key]))
    if not d:
        return None
    v = [x for _, x in d]
    return dict(n=len(v), mean=statistics.mean(v), ci95_cluster_problem=cluster_boot(d),
                improved=sum(x > EPS for x in v), tied=sum(abs(x) <= EPS for x in v),
                harmed=sum(x < -EPS for x in v))


def _means(recs, f):
    out = {}
    for key in METRICS:
        xs = [f(r)[key] for r in recs if f(r) is not None and f(r).get(key) is not None]
        out[key] = statistics.mean(xs) if xs else None
    out["n"] = sum(f(r) is not None for r in recs)
    out["n_recall"] = sum(f(r) is not None and f(r).get("recall") is not None for r in recs)
    return out


def _block(recs):
    base = lambda r: _teacher(r, 0)
    out = dict(n=len(recs), arms={}, diffs={})
    arms = {f"teacher_{k}": (lambda k: lambda r: _teacher(r, k))(k) for k in (0, 1, 2, 4, 8)}
    for k in (0, 2):
        for B in (1, 2, 4, 8):
            arms[f"plans{k}_queries{B}"] = (lambda k, B: lambda r: _query(r, k, B))(k, B)
    arms["siblings"] = lambda r: r.get("siblings") if r.get("siblings") and r["siblings"].get("gw_L") is not None else None
    for name, f in arms.items():
        out["arms"][name] = _means(recs, f)
        if name != "teacher_0":
            out["diffs"][name] = {key: _paired(recs, f, base, key) for key in ("gw_L", "recall", "gw_window")}
    # beyond the selection ceiling: instances where the arm's uniform expectation exceeds the best member of M*
    for name in ("teacher_1", "teacher_2", "teacher_4", "teacher_8", "plans2_queries4", "siblings"):
        f = arms[name]
        xs = [(f(r)["gw_L"], base(r)["gw_L_best"]) for r in recs if f(r) is not None and base(r) is not None]
        out.setdefault("above_mstar_best", {})[name] = dict(n=len(xs), above=sum(a > b + EPS for a, b in xs),
                                                           mean_arm=statistics.mean(a for a, _ in xs) if xs else None,
                                                           mean_mstar_best=statistics.mean(b for _, b in xs) if xs else None)
    # same-instances siblings comparison
    sib = [r for r in recs if arms["siblings"](r) is not None]
    out["siblings_cohort"] = dict(n=len(sib), mstar=_means(sib, base), siblings=_means(sib, arms["siblings"]),
                                  n_siblings_total=sum(r["siblings"]["n_siblings"] for r in sib))
    # why validity queries alone can lower gw_L: instances harmed after 4 queries, split by
    # whether the queries emptied the pool and forced a re-solve (higher cost level)
    qh = []
    for r in recs:
        a, b = _query(r, 0, 4), base(r)
        if a is None or b is None or a.get("gw_L") is None:
            continue
        dlt = a["gw_L"] - b["gw_L"]
        if dlt < -EPS:
            qh.append((dlt, (a.get("resolves") or 0) > 0, (a.get("cost") or 0) > (b.get("cost") or 0)))
    no_res = [abs(x) for x, res, _ in qh if not res]
    out["query4_harm"] = dict(harmed=len(qh), resolved=sum(res for _, res, _ in qh),
                              cost_up=sum(c for _, _, c in qh),
                              median_abs_drop_no_resolve=statistics.median(no_res) if no_res else None,
                              no_resolve_below_0p01=sum(x <= 0.01 for x in no_res),
                              max_abs_drop_no_resolve=max(no_res) if no_res else None)
    out["k_eff_short"] = {k: sum(r["n_teacher_available"] < k for r in recs) for k in (1, 2, 4, 8)}
    out["no_window_plans"] = sum(r["n_teacher_available"] == 0 for r in recs)
    out["pool_complete_k0"] = sum(complete_of(base(r)) for r in recs)
    return out


def _robust(recs, arms_of):
    """Checks a skeptical reader asks for, on one cohort (``recs``)."""
    base = lambda r: _teacher(r, 0)
    t2 = lambda r: _teacher(r, 2)
    b4 = lambda r: _query(r, 2, 4)
    out = {}
    # best member of M* is a subsample maximum when the pool is capped or subsampled
    full = [r for r in recs if complete_of(base(r)) and base(r)["evaluated"] == base(r)["pool_size"]]
    def vs_best(rs, f):
        xs = [(f(r)["gw_L"], base(r)["gw_L_best"]) for r in rs if f(r) is not None and f(r).get("gw_L") is not None]
        return dict(n=len(xs), arm=statistics.mean(a for a, _ in xs) if xs else None,
                    best=statistics.mean(b for _, b in xs) if xs else None, above=sum(a > b + EPS for a, b in xs))
    out["full_eval"] = dict(n=len(full), teacher_2=vs_best(full, t2), plans2_queries4=vs_best(full, b4))
    # leave one domain out
    doms = sorted({r["domain"] for r in recs})
    lodo = {}
    for d in doms:
        rs = [r for r in recs if r["domain"] != d]
        g = [t2(r)["gw_L"] - base(r)["gw_L"] for r in rs if t2(r) and t2(r).get("gw_L") is not None]
        vb = vs_best(rs, b4)
        lodo[d] = dict(n=len(rs), teacher_2_gain=statistics.mean(g) if g else None,
                       plans2_queries4=vb["arm"], best=vb["best"])
    out["leave_one_domain_out"] = lodo
    gains = {d: sum(_teacher(r, 8)["gw_L"] - base(r)["gw_L"] for r in recs if r["domain"] == d) for d in doms}
    tot = sum(gains.values())
    out["share_of_8plan_gain"] = {d: (v / tot if tot else None) for d, v in gains.items()}
    # validity queries that stopped before the budget (no unlabeled disagreement string, or re-solve failed)
    out["queries_stopped_before"] = {B: sum(1 for r in recs if not any(x["k"] == 0 and x["B"] == B for x in r["queries"]))
                                     for B in (1, 2, 4, 8)}
    # OFF edits (switching a method off) in the consistent optima
    out["off_used"] = {name: sum(1 for r in recs if f(r) is not None and (f(r).get("n_off_mean") or 0) > 0)
                       for name, f in arms_of.items()}
    sib = [r for r in recs if arms_of["siblings"](r) is not None]
    sr = [(arms_of["siblings"](r).get("recall"), base(r).get("recall")) for r in sib]
    sr = [(a, b) for a, b in sr if a is not None and b is not None]
    out["siblings"] = dict(n=len(sib), cost=statistics.mean(arms_of["siblings"](r)["cost"] for r in sib) if sib else None,
                           cost_mstar=statistics.mean(base(r)["cost"] for r in sib) if sib else None,
                           recall_harmed=sum(a < b - EPS for a, b in sr), recall_n=len(sr))
    return out


def _location(names):
    if not os.path.exists(LOC):
        return None
    rows = [json.loads(l) for l in open(LOC)]
    rows = [x for x in rows if x.get("stage") == "ok" and x["name"] in names]
    out = dict(n=len(rows), complete=len(rows) == len(names))
    for k in (0, 2, 8):
        a = [next((y for y in x["arms"] if y["k"] == k), None) for x in rows]
        a = [y for y in a if y and y.get("cost") is not None]
        ip = [y["ins_precision"] for y in a if y.get("ins_precision") is not None]
        out[f"k{k}"] = dict(n=len(a), ins_precision=statistics.mean(ip) if ip else None,
                            exact_share=statistics.mean(y["exact_share"] for y in a) if a else None,
                            corr_mean=statistics.mean(y["corr_mean"] for y in a) if a else None,
                            ins_mean=statistics.mean(y["ins_mean"] for y in a) if a else None)
    # paired on instances with both k=0 and k=2 and insertions in both
    pr = []
    for x in rows:
        a0 = next((y for y in x["arms"] if y["k"] == 0), None)
        a2 = next((y for y in x["arms"] if y["k"] == 2), None)
        if a0 and a2 and a0.get("ins_precision") is not None and a2.get("ins_precision") is not None:
            pr.append((x["name"].rsplit("/", 1)[0], a2["ins_precision"] - a0["ins_precision"]))
    if pr:
        v = [d for _, d in pr]
        out["k2_minus_k0_ins_precision"] = dict(n=len(v), mean=statistics.mean(v), ci95_cluster_problem=cluster_boot(pr),
                                                improved=sum(d > EPS for d in v), harmed=sum(d < -EPS for d in v))
    out["heldout_distinct_median"] = statistics.median(x["n_heldout_distinct"] for x in rows) if rows else None
    out["heldout_distinct_min"] = min((x["n_heldout_distinct"] for x in rows if x["n_heldout"] > 0), default=None)
    out["heldout_distinct_lt20"] = sum(0 < x["n_heldout_distinct"] < 20 for x in rows)
    return out


def _budget(names):
    """Budget-matched control: mean precision at L of unlabeled repairs one and two insertions
    above c* (to_frontier layers; distinct precision where the slice is enumerable, else
    generator-weighted; higher layers are capped, solver-ordered subsets, not uniform)."""
    if not os.path.exists(FRONT):
        return None
    F = {json.loads(l)["name"]: json.loads(l) for l in open(FRONT)}
    rows = []
    for n in names:
        f = F.get(n)
        if not f or f.get("stage") != "ok":
            continue
        L = {x["cost"] - f["min_cost"]: x for x in f["layers"]}
        if all(d in L and L[d].get("mean_precision") is not None for d in (0, 1, 2)):
            rows.append(L)
    if not rows:
        return None
    return dict(n=len(rows), **{f"mean_c{d}": statistics.mean(L[d]["mean_precision"] for L in rows) for d in (0, 1, 2)},
                **{f"complete_c{d}": sum(bool(L[d]["complete"]) for L in rows) for d in (0, 1, 2)})


def _consumption(recs):
    """Labels actually consumed by the query arms.  A query row is written only after its label is
    incorporated and a consistent pool exists, so an instance whose largest recorded budget is
    below 4 stopped first (no unlabeled splitting string, or a failed re-solve); the fixed-budget
    arm then carries the last state forward (_query).  Reports both policies side by side."""
    out = {}
    for k, arm in ((0, "plans0_queries4"), (2, "plans2_queries4")):
        fixed = [r for r in recs if _query(r, k, 4) is not None and _query(r, k, 4).get("gw_L") is not None]
        inc = [r for r in fixed if any(x["k"] == k and x["B"] == 4 for x in r["queries"])]
        top = [max([x["B"] for x in r["queries"] if x["k"] == k] or [0]) for r in fixed]
        out[arm] = dict(n_fixed_budget=len(fixed), n_fourth_incorporated=len(inc),
                        largest_budget_reached={str(b): top.count(b) for b in sorted(set(top))},
                        fixed_budget=_paired(fixed, lambda r: _query(r, k, 4), lambda r: _teacher(r, 0), "gw_L"),
                        fourth_incorporated=_paired(inc, lambda r: _query(r, k, 4), lambda r: _teacher(r, 0), "gw_L"))
    return out


def _svr(recs):
    """Selection within M* by the same two example plans versus re-solving with them."""
    if not os.path.exists(SVR):
        return None
    V = {json.loads(l)["name"]: json.loads(l) for l in open(SVR)}
    rows = [(r, V[r["name"]]) for r in recs if r["name"] in V and V[r["name"]].get("stage") == "ok"]
    out = dict(n=len(rows), complete=len(rows) == len(recs))
    if not rows:
        return out
    empty = [(r, v) for r, v in rows if v["n_consistent_in_mstar"] == 0]
    out["empty"] = len(empty)
    out["empty_complete_pool"] = sum(1 for _, v in empty if v["mstar_complete"])
    sel = [(r, v) for r, v in rows if v["n_consistent_in_mstar"] > 0 and v.get("gw_L") is not None]
    out["nonempty"] = len(sel)
    if sel:
        out["select_gw_L"] = statistics.mean(v["gw_L"] for _, v in sel)
        out["select_recall"] = statistics.mean(v["recall"] for _, v in sel if v.get("recall") is not None)
        out["resolve_gw_L_same"] = statistics.mean(_teacher(r, 2)["gw_L"] for r, _ in sel)
        out["resolve_recall_same"] = statistics.mean(_teacher(r, 2)["recall"] for r, _ in sel if _teacher(r, 2).get("recall") is not None)
        out["mstar_gw_L_same"] = statistics.mean(_teacher(r, 0)["gw_L"] for r, _ in sel)
    # selection falls back to uniform over M* when no member accepts both plans
    fb = [v["gw_L"] if v["n_consistent_in_mstar"] > 0 else _teacher(r, 0)["gw_L"] for r, v in rows]
    out["select_with_fallback_gw_L"] = statistics.mean(fb)
    out["resolve_gw_L"] = statistics.mean(_teacher(r, 2)["gw_L"] for r, _ in rows)
    out["mstar_gw_L"] = statistics.mean(_teacher(r, 0)["gw_L"] for r, _ in rows)
    d = [(_prob(r["name"]), _teacher(r, 2)["gw_L"] - x) for (r, _), x in zip(rows, fb)]
    out["resolve_minus_select"] = dict(mean=statistics.mean(x for _, x in d), ci95_cluster_problem=cluster_boot(d),
                                       improved=sum(x > EPS for _, x in d), harmed=sum(x < -EPS for _, x in d))
    return out



def _label_source(names):
    """Example-plan source robustness on cohort2 (experiments.label_source): every arm paired with
    k = 0 re-evaluated on the same held-out plans; the noisy arm is also paired with 'one'
    (the same valid plan alone) on the instances where the noisy problem was solvable."""
    if not os.path.exists(LSRC):
        return None
    recs = [json.loads(l) for l in open(LSRC)]
    recs = [r for r in recs if r["name"] in names]
    ok = [r for r in recs if r.get("stage") == "ok"]
    arm = lambda a: (lambda r: r["arms"].get(a) if r["arms"].get(a, {}).get("gw_L") is not None else None)
    out = dict(n=len(ok), complete=len(recs) == len(names), failed=[(r["name"], r.get("stage")) for r in recs if r not in ok])
    for a in ("std", "near", "far", "long", "one", "noisy"):
        out[a] = dict(means=_means(ok, arm(a)), k0=_means([r for r in ok if arm(a)(r)], arm("k0")),
                      **{f"gain_{key}": _paired(ok, arm(a), arm("k0"), key) for key in ("gw_L", "recall", "gw_window")})
    leak = [r for r in ok if r.get("has_leak")]
    out["noisy_detect"] = dict(n_leak=len(leak),
                               unsat=sum(1 for r in leak if r["arms"].get("noisy", {}).get("unsat")),
                               interrupted=sum(1 for r in leak if r["arms"].get("noisy", {}).get("interrupted")),
                               solved=sum(1 for r in leak if arm("noisy")(r)))
    out["noisy_vs_one"] = {key: _paired(ok, arm("noisy"), arm("one"), key) for key in ("gw_L", "recall")}
    out["far_minus_near"] = _paired(ok, arm("far"), arm("near"), "gw_L")
    out["dist_mean"] = {a: statistics.mean(sum(r["dist"][a]) / 2 for r in ok) for a in ("near", "std", "far")} if ok else None
    out["has_long"] = sum(1 for r in ok if r.get("has_long"))
    return out

def _llm(recs):
    """LLM baseline (experiments.llm_multiplan) against exact repair given the same information:
    condition 'target' against k = 0 (M*), condition 'plans2' against k = 2.  A sample succeeds
    if it is a legal insertion-only repair deriving the target ('target') and also both
    example plans ('plans2').  Per instance the LLM value is the mean over its successful
    samples (a uniform choice among them), paired with the exact arm on the same held-out
    plans; instances without a successful sample are counted, not imputed."""
    if not os.path.exists(LLM):
        return None
    L = {json.loads(l)["name"]: json.loads(l) for l in open(LLM)}
    rows = [(r, L[r["name"]]) for r in recs if r["name"] in L and L[r["name"]].get("stage") == "ok"]
    out = dict(n=len(rows), complete=len(rows) == len(recs))
    for cond, k, need in (("target", 0, "valid"), ("plans2", 2, "consistent")):
        ex = (lambda k: lambda r: _teacher(r, k))(k)
        samp = [(r, s) for r, x in rows for s in x["conds"].get(cond, [])]
        succ = [(r, s) for r, s in samp if s.get(need)]
        c = dict(samples=len(samp), parsed=sum(bool(s.get("parsed")) for _, s in samp),
                 legal=sum(bool(s.get("legal")) for _, s in samp), valid=sum(bool(s.get("valid")) for _, s in samp),
                 consistent=sum(bool(s.get("consistent")) for _, s in samp), success=len(succ),
                 at_exact_cost=sum(s["insertions"] == ex(r)["cost"] for r, s in succ),
                 above_exact_cost=sum(s["insertions"] > ex(r)["cost"] for r, s in succ),
                 below_exact_cost=sum(s["insertions"] < ex(r)["cost"] for r, s in succ))
        per = []
        for r, x in rows:
            ok = [s for s in x["conds"].get(cond, []) if s.get(need) and s.get("gw_L") is not None]
            if ok:
                per.append((r, {key: (statistics.mean(v) if (v := [s[key] for s in ok if s.get(key) is not None]) else None)
                                for key in ("gw_L", "recall", "gw_window")}))
        c["instances_success"] = len(per)
        c["instances_none"] = len(rows) - len(per)
        sub = [r for r, _ in per]
        llm_of = {r["name"]: v for r, v in per}
        f = lambda r: llm_of.get(r["name"])
        c["llm_means"] = {key: (statistics.mean(v) if (v := [f(r)[key] for r in sub if f(r)[key] is not None]) else None)
                          for key in ("gw_L", "recall", "gw_window")}
        c["exact_means"] = _means(sub, ex)
        c["llm_minus_exact"] = {key: _paired(sub, f, ex, key) for key in ("gw_L", "recall", "gw_window")}
        # variation across the three independent samples: each sample index alone, with its
        # failure-inclusive coverage (instances where that sample succeeded, of all instances)
        bys = {}
        for si in sorted({s["sample"] for _, s in samp}):
            one = {r["name"]: s for r, x in rows for s in x["conds"].get(cond, []) if s["sample"] == si}
            okr = [r for r, _ in rows if one.get(r["name"], {}).get(need) and one[r["name"]].get("gw_L") is not None]
            g = lambda r, si=si, one=one: one[r["name"]]
            bys[str(si)] = dict(instances=len(rows), success=len(okr), failures=len(rows) - len(okr),
                                llm_gw_L=statistics.mean(g(r)["gw_L"] for r in okr) if okr else None,
                                exact_gw_L=statistics.mean(ex(r)["gw_L"] for r in okr) if okr else None,
                                llm_minus_exact_gw_L=_paired(okr, g, ex, "gw_L"),
                                llm_minus_exact_recall=_paired(okr, g, ex, "recall"))
        c["by_sample"] = bys
        out[cond] = c
    return out


def run():
    recs = [json.loads(l) for l in open(IN)]
    ok = [r for r in recs if r.get("stage") == "ok" and _teacher(r, 0) is not None]
    summ = dict(n_records=len(recs), n_ok=len(ok),
                stages={s: sum(r.get("stage") == s for r in recs) for s in {r.get("stage") for r in recs}},
                failed=[(r["name"], r.get("stage"), r.get("error")) for r in recs if r not in ok],
                all=_block(ok),
                heldout=_block([r for r in ok if split_of(_prob(r["name"])) == "heldout"]),
                informative=_block([r for r in ok if r["n_teacher_available"] > 0]),
                cohort2=_block([r for r in ok if _in_c2(r)]),
                heldout_cohort2=_block([r for r in ok if _in_c2(r) and split_of(_prob(r["name"])) == "heldout"]))
    if os.path.exists(SIB):
        sa = json.load(open(SIB))
        # same instances as the siblings arm (solved and evaluated), so the alphabet count
        # and the effect estimates share one denominator
        names = {r["name"] for r in ok if r.get("siblings") and r["siblings"].get("gw_L") is not None}
        rows = [x for x in sa["rows"] if x["name"] in names]
        summ["sibling_alphabet"] = dict(n_instances=len(rows), complete=len(rows) == len(names),
                                        n_siblings=sum(x["n_siblings"] for x in rows),
                                        inside_target_alphabet=sum(x["inside_target_alphabet"] for x in rows))
    c2 = [r for r in ok if _in_c2(r)]
    # arms whose recorded "complete" cannot be trusted (enumeration may have been time-cut)
    summ["complete_flag_downgraded"] = {str(k): sum(1 for r in ok for t in r["teacher"]
                                                    if t["k"] == k and t.get("complete") and not complete_of(t))
                                        for k in (0, 1, 2, 4, 8)}
    summ["cohort2_excluded_missing_arm"] = sum(1 for r in ok if r["n_teacher_available"] >= 2 and not _in_c2(r))
    arms_of = {f"teacher_{k}": (lambda k: lambda r: _teacher(r, k))(k) for k in (0, 2, 8)}
    arms_of.update({f"plans{k}_queries{B}": (lambda k, B: lambda r: _query(r, k, B))(k, B) for k in (0, 2) for B in (4, 8)})
    arms_of["siblings"] = lambda r: r.get("siblings") if r.get("siblings") and r["siblings"].get("gw_L") is not None else None
    # example-plan solves that found no model within the time limit (the arm then falls back to
    # the largest k with a model; such instances are excluded from cohort2)
    summ["unsolved_teacher"] = dict(solves=sum(1 for r in ok for x in r["teacher"] if x.get("gw_L") is None),
                                    instances=sum(1 for r in ok if any(x.get("gw_L") is None for x in r["teacher"])))
    summ["nonoptimal_solves"] = sum(1 for r in ok for x in r["teacher"]
                                    if x.get("gw_L") is not None and x.get("optimal") is False)
    summ["robust_cohort2"] = _robust(c2, arms_of)
    summ["robust_all"] = _robust(ok, arms_of)
    summ["location"] = _location({r["name"] for r in ok})
    summ["location_cohort2"] = _location({r["name"] for r in c2})
    summ["budget_cohort2"] = _budget([r["name"] for r in c2])
    summ["select_vs_resolve_cohort2"] = _svr(c2)
    summ["label_consumption_cohort2"] = _consumption(c2)
    summ["label_source_cohort2"] = _label_source({r["name"] for r in c2})
    summ["llm_cohort2"] = _llm(c2)
    by_dom = {}
    for r in ok:
        by_dom.setdefault(r["domain"], []).append(r)
    summ["by_domain"] = {d: dict(n=len(rs), **{f"teacher_{k}": _means(rs, (lambda k: lambda r: _teacher(r, k))(k))["gw_L"]
                                               for k in (0, 2, 8)})
                         for d, rs in sorted(by_dom.items())}
    json.dump(summ, open(OUT, "w"), indent=1)
    return summ


if __name__ == "__main__":
    s = run()
    print("ok", s["n_ok"], s["stages"])
    for blk in ("all", "heldout", "informative", "cohort2"):
        b = s[blk]
        print(f"== {blk} n={b['n']}  no_window_plans={b['no_window_plans']} k_eff_short={b['k_eff_short']}")
        for a, m in b["arms"].items():
            d = b["diffs"].get(a, {}).get("gw_L")
            dr = b["diffs"].get(a, {}).get("recall")
            print(f"  {a:18s} n={m['n']:3d} gw={m['gw_L']:.3f} rec={m['recall'] if m['recall'] is None else round(m['recall'],3)} "
                  f"win={m['gw_window']:.3f} cost={m['cost']:.2f}"
                  + (f"  dgw={d['mean']:+.3f} {[round(x,3) for x in d['ci95_cluster_problem']]} {d['improved']}/{d['tied']}/{d['harmed']}" if d else "")
                  + (f"  drec={dr['mean']:+.3f}" if dr else ""))
        print("  query4 harm:", b["query4_harm"])
        print("  above M* best:", {k: (v["above"], v["n"]) for k, v in b["above_mstar_best"].items()})
    print("sibling alphabet:", s.get("sibling_alphabet"))
    print("robust cohort2:", json.dumps(s["robust_cohort2"], indent=0))
    print("location:", json.dumps(s["location"], indent=0))
    print(json.dumps(s["by_domain"], indent=0))
