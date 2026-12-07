"""fig_ceiling: per instance, the validity range of the minimum-cost set M* against
consistent repair from labeled plans.

One message: in most instances every minimum-cost repair admits gold-invalid plans, so no
tie-break among them can be precise, yet re-solving with two labeled plans (and four
queries) goes above the best member of M*.

Demo followed: figures4papers/figure_Brainteaser/plot_brute_force.py (thin range bars
with black edges) and figure_VIGIL/plot_posttraining.py (marker overlays, frameon=False
legend). House rcParams from style.py.
Data: results/multiplan_repair.jsonl; cohort and arm selection reuse
experiments.agg_multiplan (_in_c2, _teacher, _query) so the instance set is exactly cohort2.
"""
from __future__ import annotations

import json
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

from style import PALETTE, RESULTS, TEXT_W, apply_style, run_qa, save

sys.path.insert(0, str(RESULTS.parent))  # experiment modules sit next to results/
from experiments.agg_multiplan import _in_c2, _query, _teacher, complete_of  # noqa: E402

NAME = "fig_ceiling"
SRC_FILE = RESULTS / "multiplan_repair.jsonl"
SUMMARY = RESULTS / "multiplan_repair_summary.json"
EPS = 1e-9
EDGE = 0.8
C_PLANS = PALETTE["blue_main"]
C_PQ = PALETTE["red_strong"]


def load():
    recs = [json.loads(l) for l in SRC_FILE.read_text().splitlines() if l.strip()]
    rows = []
    for r in recs:
        if r["stage"] != "ok" or not _in_c2(r):
            continue
        m, t2, q4 = _teacher(r, 0), _teacher(r, 2), _query(r, 2, 4)
        assert m["k"] == 0 and t2["k"] == 2
        rows.append(dict(name=r["name"], worst=m["gw_L_worst"], best=m["gw_L_best"], uniform=m["gw_L"],
                         plans2=t2["gw_L"], plans2_q4=q4["gw_L"],
                         full_eval=complete_of(m) and m["evaluated"] == m["pool_size"]))
    return rows


def stats(rows):
    imp = [x for x in rows if x["best"] < 1 - EPS]
    full_imp = [x for x in imp if x["full_eval"]]
    out = dict(n=len(rows), n_precise_member=len(rows) - len(imp), n_all_imprecise=len(imp),
               n_full_eval_all_imprecise=len(full_imp))
    for arm in ("plans2", "plans2_q4"):
        out[f"{arm}_above_best"] = sum(x[arm] > x["best"] + EPS for x in imp)
        out[f"{arm}_above_best_full_eval"] = sum(x[arm] > x["best"] + EPS for x in full_imp)
        out[f"{arm}_above_best_any"] = sum(x[arm] > x["best"] + EPS for x in rows)
        out[f"{arm}_below_uniform"] = sum(x[arm] < x["uniform"] - EPS for x in rows)
        out[f"{arm}_mean"] = float(np.mean([x[arm] for x in rows]))
    out["uniform_mean"] = float(np.mean([x["uniform"] for x in rows]))
    out["best_mean"] = float(np.mean([x["best"] for x in rows]))
    return out


def main():
    apply_style()
    rows = load()
    s = stats(rows)
    # cross-check against the paper's summary (Table 3 / fig_labels source)
    arms = json.loads(SUMMARY.read_text())["cohort2"]["arms"]
    assert s["n"] == 95
    assert abs(s["uniform_mean"] - arms["teacher_0"]["gw_L"]) < 1e-9
    assert abs(s["best_mean"] - arms["teacher_0"]["gw_L_best"]) < 1e-9
    assert abs(s["plans2_mean"] - arms["teacher_2"]["gw_L"]) < 1e-9
    assert abs(s["plans2_q4_mean"] - arms["plans2_queries4"]["gw_L"]) < 1e-9
    above = json.loads(SUMMARY.read_text())["cohort2"]["above_mstar_best"]
    assert s["plans2_q4_above_best_any"] == above["plans2_queries4"]["above"]  # the count in the main text

    groups = [sorted([x for x in rows if x["best"] >= 1 - EPS], key=lambda x: (x["uniform"], x["worst"])),
              sorted([x for x in rows if x["best"] < 1 - EPS], key=lambda x: (x["best"], x["uniform"]))]
    gap = 4
    xs = [np.arange(len(groups[0])), len(groups[0]) + gap + np.arange(len(groups[1]))]

    fig, ax = plt.subplots(figsize=(TEXT_W, 1.85))
    fig.subplots_adjust(left=0.062, right=0.995, bottom=0.145, top=0.875)
    for g, x in zip(groups, xs):
        for xi, r in zip(x, g):
            lo, hi = r["worst"], r["best"]
            h = max(hi - lo, 0.012)
            ax.add_patch(Rectangle((xi - 0.36, min(lo, 1 - h)), 0.72, h, facecolor=PALETTE["neutral"],
                                   edgecolor="black", lw=0.5, zorder=1))
        ax.plot(x, [r["uniform"] for r in g], ls="none", marker="o", ms=3.0, mfc="white", mec="black",
                mew=EDGE, zorder=3, label="uniform candidate")
        ax.plot(x, [r["plans2"] for r in g], ls="none", marker="D", ms=3.0, mfc=C_PLANS, mec="black",
                mew=EDGE, zorder=4, label="2 plans")
        ax.plot(x, [r["plans2_q4"] for r in g], ls="none", marker="^", ms=3.6, mfc=C_PQ, mec="black",
                mew=EDGE, zorder=5, label="2 plans + 4 queries")
    split = len(groups[0]) + (gap - 1) / 2
    ax.axvline(split, color="black", lw=0.8, ls=(0, (3, 2)), zorder=0, gid="qa-skip")

    ax.set_xlim(-1.2, xs[1][-1] + 1.2)
    ax.set_ylim(-0.03, 1.06)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticks([np.mean(xs[0]), np.mean(xs[1])])
    ax.set_xticklabels([f"Some candidate had no invalid draw ({len(groups[0])} instances)",
                        f"All evaluated candidates had invalid draws ({len(groups[1])} instances)"])
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_ylabel("$\\mathrm{gw}_L$ (held-out)")
    handles = [Rectangle((0, 0), 1, 1, facecolor=PALETTE["neutral"], edgecolor="black", lw=0.5,
                         label="evaluated range"),
               Line2D([0], [0], ls="none", marker="o", ms=3.5, mfc="white", mec="black", mew=EDGE,
                      label="uniform candidate"),
               Line2D([0], [0], ls="none", marker="D", ms=3.5, mfc=C_PLANS, mec="black", mew=EDGE,
                      label="2 plans"),
               Line2D([0], [0], ls="none", marker="^", ms=4.0, mfc=C_PQ, mec="black", mew=EDGE,
                      label="2 plans + 4 queries")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=8.2,
              columnspacing=1.6, handletextpad=0.4, borderaxespad=0.2)

    qa = run_qa(fig, NAME, TEXT_W, 1.85)
    out = save(fig, NAME)
    return {"source": "results/multiplan_repair.jsonl",
            "keys": "cohort2 via experiments.agg_multiplan._in_c2; teacher k=0 gw_L_worst/gw_L_best/gw_L, "
                    "teacher k=2 gw_L, queries k=2 B=4 gw_L",
            "cross_check": "multiplan_repair_summary.json cohort2.arms teacher_0 (gw_L, gw_L_best), "
                           "teacher_2, plans2_queries4 means match to 1e-9",
            "claim": "S2/S13 (inherent imprecision of M*) and C6 (labeled re-solving exceeds the best member of M*)",
            "values": s, "qa": qa, "files": out}


if __name__ == "__main__":
    res = main()
    print(json.dumps({k: v for k, v in res.items()}, indent=1))
