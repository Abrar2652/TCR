"""fig_labels: consistent repair from a few labeled plans (full width, two panels).

Demo followed: figures4papers/figure_VIGIL/plot_posttraining.py (budget curves with
line + marker handles, dashed black alpha reference line via axhline) and
figure_MACL/plot_exp_sub.py (multi-panel row, per-method style dict). House rcParams,
palette, QA and export in style.py.
Data: results/multiplan_repair_summary.json, block "cohort2" (instances whose
gold window has at least two valid plans besides the target, so all three arms exist):
  arms.teacher_<k>.{gw_L,recall}          k = 0, 1, 2, 4, 8 valid example plans
  arms.plans0_queries<B>.{gw_L,recall}    B = 1, 2, 4, 8 validity queries (re-solve when the pool empties)
  arms.plans2_queries<B>.{gw_L,recall}    2 example plans, then B queries (x = 2 + B labels)
  arms.teacher_0.gw_L_best                best member of the minimum-cost set (selection ceiling)
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np

from style import PALETTE, RESULTS, TEXT_W, apply_style, panel_label, run_qa, save

NAME = "fig_labels"
SRC_FILE = RESULTS / "multiplan_repair_summary.json"
BLOCK = "cohort2"

STYLE = {  # arm -> (legend label, color, linestyle, marker)
    "plans": ("Example plans", PALETTE["blue_main"], "-", "o"),
    "queries": ("Validity queries", PALETTE["red_strong"], "-", "s"),
    "both": ("2 plans, then queries", PALETTE["teal"], "-", "D"),
}


def load():
    d = json.loads(SRC_FILE.read_text())[BLOCK]
    A = d["arms"]
    series = {"plans": [(k, A[f"teacher_{k}"]) for k in (0, 1, 2, 4, 8)],
              "queries": [(0, A["teacher_0"])] + [(B, A[f"plans0_queries{B}"]) for B in (1, 2, 4, 8)],
              "both": [(2, A["teacher_2"])] + [(2 + B, A[f"plans2_queries{B}"]) for B in (1, 2, 4, 8)]}
    return d["n"], series, A["teacher_0"]["gw_L_best"]


def line(ax, x, y, label, color, ls, marker):
    ax.plot(x, y, color=color, ls=ls, marker=marker, markerfacecolor=color,
            markeredgecolor="black", markeredgewidth=0.5, lw=1.2, label=label, zorder=3)


def main():
    apply_style()
    n, series, best = load()
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 1.85))
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.215, top=0.93, wspace=0.2)
    ticks = [0, 1, 2, 4, 6, 8, 10]
    for ax, key, ylab in ((axes[0], "gw_L", r"$\mathrm{gw}_L$ (fresh draws)"), (axes[1], "recall", "Recall (reference draws)")):
        if key == "gw_L":
            ax.axhline(best, color="black", ls="--", lw=1.0, alpha=0.6, zorder=1, label="Best evaluated")
        for arm, pts in series.items():
            lab, col, ls, mk = STYLE[arm]
            line(ax, [x for x, _ in pts], [p[key] for _, p in pts], lab, col, ls, mk)
        ax.set_xticks(ticks)
        ax.set_xlim(-0.4, 10.4)
        ax.set_xlabel("Feedback budget per instance")
        ax.set_ylabel(ylab)
    lo = min(min(p[k] for pts in series.values() for _, p in pts) for k in ("gw_L", "recall"))
    for ax in axes:
        ax.set_ylim(np.floor(lo * 10) / 10 - 0.05, 1.0)
    axes[0].legend(loc="lower right", ncols=2)
    axes[1].legend(loc="lower right", ncols=1)
    for ax, letter in zip(axes, "ab"):
        panel_label(ax, letter, dx_pt=-30)
    qa = run_qa(fig, NAME, 7.0, 1.9)
    out = save(fig, NAME)
    vals = {arm: [(x, round(p["gw_L"], 4), round(p["recall"], 4)) for x, p in pts] for arm, pts in series.items()}
    return {"source": "results/multiplan_repair_summary.json",
            "keys": f"{BLOCK}.arms.{{teacher_k,plans0_queriesB,plans2_queriesB}}.{{gw_L,recall}}; "
                    f"{BLOCK}.arms.teacher_0.gw_L_best",
            "notes": "means over the cohort; paired-difference CIs are in the summary file, not drawn",
            "values": {"n": n, "best_in_mstar": best, **vals}, "qa": qa, "files": out}


if __name__ == "__main__":
    res = main()
    print(json.dumps(res, indent=1))
