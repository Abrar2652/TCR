"""fig_feedback: limited validity feedback (full width, two panels).

Demo followed: figures4papers/figure_VIGIL/plot_posttraining.py (budgets
plotted at evenly spaced categorical positions with the raw budget as tick
label, a dashed black alpha reference line via axhline, Line2D legend handles
with line + marker) and figure_MACL/plot_exp_sub.py (multi-panel row with
per-method style dict: color / linestyle / marker). House rcParams in style.py.
Data: results/to_selector_summary.json
  (a) ipc.limited_feedback.heldout_informative.<budget>.gw_L.*
  (b) bound.multi_class_heldout.noisy.<eta>.{disagreement,passive}.<budget>.gw_L
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from style import PALETTE, RESULTS, TEXT_W, apply_style, dodged_x, panel_label, run_qa, save

NAME = "fig_feedback"
SRC_FILE = RESULTS / "to_selector_summary.json"

STYLE_A = {  # key in gw_L -> (legend label, color, linestyle, marker)
    "disagreement": ("Disagreement", PALETTE["blue_main"], "-", "o"),
    "passive_random": ("Passive (random)", PALETTE["red_strong"], "-", "s"),
    "uniform_zero_feedback": ("No feedback", PALETTE["gray_mid"], ":", "^"),
}
STYLE_B = {  # (policy, eta) -> (label, color, linestyle, marker)
    ("disagreement", "0.0"): (r"Disagreement, $\eta=0$", PALETTE["blue_main"], "-", "o"),
    ("disagreement", "0.1"): (r"Disagreement, $\eta=0.1$", PALETTE["blue_secondary"], "-", "D"),
    ("disagreement", "0.2"): (r"Disagreement, $\eta=0.2$", "#8DB0DA", "-", "^"),
    ("passive", "0.2"): (r"Passive, $\eta=0.2$", PALETTE["red_strong"], "-", "s"),
}


def load():
    d = json.loads(SRC_FILE.read_text())
    lf = d["ipc"]["limited_feedback"]["heldout_informative"]
    budgets_a = sorted(lf, key=int)
    a = {k: [lf[b]["gw_L"][k] for b in budgets_a] for k in list(STYLE_A) + ["gold_ceiling"]}
    last = lf[budgets_a[-1]]["disagreement_gw_L_minus_zero_feedback"]
    n_a = last["improved"] + last["tied"] + last["harmed"]
    mc = d["bound"]["multi_class_heldout"]
    noisy = mc["noisy"]
    budgets_b = sorted(noisy["0.0"]["disagreement"], key=int)
    b = {f"{pol}|eta={eta}": [noisy[eta][pol][x]["gw_L"] for x in budgets_b] for pol, eta in STYLE_B}
    return budgets_a, a, n_a, budgets_b, b, mc["n"]


def line(ax, x, y, label, color, ls, marker, z=3):
    ax.plot(x, y, color=color, ls=ls, marker=marker, markerfacecolor=color,
            markeredgecolor="black", markeredgewidth=0.5, lw=1.2, label=label, zorder=z)


def main():
    apply_style()
    budgets_a, a, n_a, budgets_b, b, n_b = load()
    # spot checks against the summary file
    assert n_a == 67 and n_b == 66
    assert [round(v, 3) for v in a["disagreement"]] == [0.358, 0.427, 0.468, 0.547, 0.576, 0.577]
    assert round(a["passive_random"][budgets_a.index("4")], 3) == 0.454
    assert round(a["gold_ceiling"][0], 3) == 0.616 and len(set(a["gold_ceiling"])) == 1
    assert [round(b[f"disagreement|eta={e}"][-1], 3) for e in ("0.0", "0.1", "0.2")] == [0.581, 0.555, 0.506]
    assert round(b["passive|eta=0.2"][-1], 3) == 0.461

    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 1.85))
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.215, top=0.93, wspace=0.2)

    # (a) ------------------------------------------------------------------
    ax = axes[0]
    xa = np.arange(len(budgets_a))
    ax.axhline(a["gold_ceiling"][0], color="black", ls="--", lw=1.0, alpha=0.6, zorder=1,
               label="Best in pool")
    keys_a = ("disagreement", "passive_random", "uniform_zero_feedback")
    for xx, key in zip(dodged_x([a[k] for k in keys_a]), keys_a):
        lab, col, ls, mk = STYLE_A[key]
        line(ax, xx, a[key], lab, col, ls, mk)
    ax.set_xticks(xa)
    ax.set_xticklabels(budgets_a)
    ax.set_xlim(-0.3, len(xa) - 0.7)
    h, l = ax.get_legend_handles_labels()
    order = [l.index(s) for s in ("Disagreement", "Passive (random)", "No feedback", "Best in pool")]
    ax.legend([h[i] for i in order], [l[i] for i in order], loc="lower right", ncols=2,
              bbox_to_anchor=(1.0, 0.0))

    # (b) ------------------------------------------------------------------
    ax = axes[1]
    xb = np.arange(len(budgets_b))
    xs_b = dodged_x([b[f"{pol}|eta={eta}"] for pol, eta in STYLE_B])
    for xx, ((pol, eta), (lab, col, ls, mk)) in zip(xs_b, STYLE_B.items()):
        line(ax, xx, b[f"{pol}|eta={eta}"], lab, col, ls, mk, z=4 if pol == "disagreement" else 3)
    ax.set_xticks(xb)
    ax.set_xticklabels(budgets_b)
    ax.set_xlim(-0.3, len(xb) - 0.7)
    ax.legend(loc="lower right", ncols=2, bbox_to_anchor=(1.0, 0.0))

    for ax, letter in zip(axes, "ab"):
        ax.set_ylim(0.20, 0.65)
        ax.set_yticks([0.2, 0.3, 0.4, 0.5, 0.6])
        ax.set_xlabel("Validity queries (budget)")
        ax.set_ylabel(r"Held-out $\mathrm{gw}_L$")
        panel_label(ax, letter, dx_pt=-30)

    qa = run_qa(fig, NAME, 7.0, 1.9)
    out = save(fig, NAME)
    return {"source": "results/to_selector_summary.json",
            "keys": {"a": "ipc.limited_feedback.heldout_informative.<budget>.gw_L."
                          "{disagreement,passive_random,uniform_zero_feedback,gold_ceiling}; "
                          "n = improved+tied+harmed of <16>.disagreement_gw_L_minus_zero_feedback",
                     "b": "bound.multi_class_heldout.noisy.<eta>.{disagreement,passive}.<budget>.gw_L; "
                          "n = bound.multi_class_heldout.n"},
            "cross_check": "to_selector_summary.json: limited feedback, heldout_informative; "
                           "S9 noisy validator multi_class_heldout",
            "notes": "file stores no per-curve intervals (only paired-difference CIs), so none drawn",
            "values": {"a": {"n": n_a, "budgets": [int(x) for x in budgets_a], **a},
                       "b": {"n": n_b, "budgets": [int(x) for x in budgets_b], **b}},
            "qa": qa, "files": out}


if __name__ == "__main__":
    res = main()
    print(json.dumps({k: v for k, v in res.items() if k != "values"}, indent=1))
