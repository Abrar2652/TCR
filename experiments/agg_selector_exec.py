"""Aggregate to_selector_exec.jsonl -> to_selector_exec_summary.json.

Paired differences per pool, 95% problem-cluster bootstrap (4,000 replicates), as in agg_to.
Sanity: the uniform value must match to_selector_bound's pool_mean_gw_L on the same pool.

Run:  python -m experiments.agg_selector_exec
"""
from __future__ import annotations

import json
import statistics

from .agg_to import cluster_boot

IN = "results/to_selector_exec.jsonl"
BOUND = "results/to_selector_bound.jsonl"
OUT = "results/to_selector_exec_summary.json"
EPS = 1e-9


def _prob(name):
    return name.rsplit("/", 1)[0]


def _paired(recs, f, g):
    d = [(_prob(r["name"]), f(r) - g(r)) for r in recs if f(r) is not None and g(r) is not None]
    v = [x for _, x in d]
    if not v:
        return None
    return dict(n=len(v), mean=statistics.mean(v), ci95_cluster_problem=cluster_boot(d),
                improved=sum(x > EPS for x in v), tied=sum(abs(x) <= EPS for x in v),
                harmed=sum(x < -EPS for x in v))


def _block(recs):
    out = dict(n=len(recs))
    sel = lambda k: (lambda r: r["selectors"][k])
    out["means"] = {k: statistics.mean(r["selectors"][k] for r in recs)
                    for k in ("uniform", "exec_goal", "exec_only", "best")}
    out["exec_goal_minus_uniform"] = _paired(recs, sel("exec_goal"), sel("uniform"))
    out["exec_only_minus_uniform"] = _paired(recs, sel("exec_only"), sel("uniform"))
    q = lambda t, b: (lambda r: (r["queries"].get(t) or {}).get(str(b)))
    out["queries_at_L"] = {b: statistics.mean(q("at_L", b)(r) for r in recs) for b in (0, 1, 2, 4, 8, 16)}
    out["queries_exec_tiebreak"] = {b: statistics.mean(q("at_L_exec_tiebreak", b)(r) for r in recs)
                                    for b in (0, 1, 2, 4, 8, 16)}
    for b in (4, 8):
        out[f"tiebreak_minus_at_L_{b}"] = _paired(recs, q("at_L_exec_tiebreak", b), q("at_L", b))
        out[f"at_L_{b}_minus_uniform"] = _paired(recs, q("at_L", b), sel("uniform"))
    off = [r for r in recs if r["queries"].get("off_length")]
    out["off_length"] = dict(
        n=len(off),
        means={b: statistics.mean(q("off_length", b)(r) for r in off) for b in (0, 1, 2, 4, 8, 16)},
        at_L_means_same_pools={b: statistics.mean(q("at_L", b)(r) for r in off) for b in (0, 4, 8, 16)},
        **{f"off_{b}_minus_uniform": _paired(off, q("off_length", b), sel("uniform")) for b in (4, 8)},
        **{f"off_{b}_minus_at_L_{b}": _paired(off, q("off_length", b), q("at_L", b)) for b in (4, 8)})
    return out


def run():
    recs = [json.loads(l) for l in open(IN)]
    ok = [r for r in recs if r["stage"] == "ok"]
    bound = {}
    for l in open(BOUND):
        b = json.loads(l)
        if b.get("classes"):
            bound[b["name"]] = b["classes"]["pool_mean_gw_L"]
    mism = [r["name"] for r in ok if r["name"] in bound and abs(bound[r["name"]] - r["selectors"]["uniform"]) > 1e-6]
    prec = {}
    for tag, rs in (("all", ok), ("complete", [r for r in ok if r["complete_pool"]]),
                    ("capped", [r for r in ok if not r["complete_pool"]])):
        prec[tag] = dict(n=len(rs), **{k: sum(r["precise"][k] for r in rs) for k in ("at_L", "window", "at_L_and_window")})
    summ = dict(
        n_records=len(recs), n_ok=len(ok), stages={s: sum(r["stage"] == s for r in recs) for s in {r["stage"] for r in recs}},
        sanity_uniform_matches_bound=dict(checked=sum(r["name"] in bound for r in ok), mismatches=mism),
        exec_tie_size_median=statistics.median(r["exec_tie_size"] for r in ok),
        exec_goal_max_zero=sum(r["exec_goal_range"][1] == 0 for r in ok),
        exec_goal_constant=sum(r["exec_goal_range"][0] == r["exec_goal_range"][1] for r in ok),
        all=_block(ok), heldout=_block([r for r in ok if r["split"] == "heldout"]),
        precise=prec)
    json.dump(summ, open(OUT, "w"), indent=1)
    return summ


if __name__ == "__main__":
    s = run()
    print(json.dumps({k: s[k] for k in ("n_ok", "stages", "sanity_uniform_matches_bound", "exec_goal_max_zero",
                                        "exec_goal_constant", "precise")}, indent=1))
    for blk in ("all", "heldout"):
        b = s[blk]
        print(blk, b["n"], {k: round(v, 3) for k, v in b["means"].items()})
        for k in ("exec_goal_minus_uniform", "exec_only_minus_uniform", "tiebreak_minus_at_L_4", "tiebreak_minus_at_L_8"):
            print("  ", k, b[k] and {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in b[k].items()})
        print("   queries", {k: round(v, 3) for k, v in b["queries_at_L"].items()})
        o = b["off_length"]
        print("   off_length n", o["n"], {k: round(v, 3) for k, v in o["means"].items()},
              "at_L same", {k: round(v, 3) for k, v in o["at_L_means_same_pools"].items()})
        for k in ("off_4_minus_uniform", "off_4_minus_at_L_4"):
            print("  ", k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in o[k].items()})
