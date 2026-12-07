"""fig_overview: the method pipeline (full width, concept figure for the README).

Demo followed: figures4papers/figure_VIGIL/plot_concept.py (concept-figure patterns: axis
turned off, rounded boxes with black edges, annotate arrows), with the house rcParams and
mechanical QA of style.py. Contains no data.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from style import PALETTE, TEXT_W, apply_style, run_qa, save

NAME = "fig_overview"
FIG_H = 2.3


def box(ax, x, y, w, h, head, lines, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=5",
                                fc=fc, ec="black", lw=0.6))
    ax.text(x + w / 2, y + h - 7, head, ha="center", va="top", fontsize=7.5, fontweight="bold",
            gid="qa-free")
    for i, ln in enumerate(lines):
        ax.text(x + w / 2, y + h - 20 - 9.5 * i, ln, ha="center", va="top", fontsize=6.5, gid="qa-free")


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=0.7, shrinkA=0, shrinkB=0,
                                mutation_scale=7))


def main():
    apply_style()
    W, H = TEXT_W * 72, FIG_H * 72
    fig = plt.figure(figsize=(TEXT_W, FIG_H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_axis_off()

    bw, bh, top = 78, 64, H - 8 - 64
    xs = [6, 6 + (bw + 14), 6 + 2 * (bw + 14)]
    box(ax, xs[0], top, bw, bh, "Input", ["flawed TO-HTN domain", "(actions removed)", "+ target plan π*"],
        PALETTE["neutral"])
    box(ax, xs[1], top, bw, bh, "Target pruning", ["keep methods usable", "for π* (grammar view:", "domain = CFG)"],
        "white")
    box(ax, xs[2], top, bw, bh, "Minimum-cost set M*", ["all repairs with the", "fewest insertions,", "enumerated by ASP"],
        PALETTE["blue_light"])
    for i in range(2):
        arrow(ax, xs[i] + bw, top + bh / 2, xs[i + 1], top + bh / 2)

    # three ways of choosing a repair, stacked to the right of M*
    cw, ch, gap = 114, 40, 6
    cx = xs[2] + bw + 18
    cy = [H - 8 - ch - k * (ch + gap) for k in range(3)]
    box(ax, cx, cy[0], cw, ch, "Precision audit", ["LLM repairs and M* members:", "is the gap a tie-break?"],
        PALETTE["red_1"])
    box(ax, cx, cy[1], cw, ch, "Validity queries", ["select within M* by", "few gold yes/no answers"],
        PALETTE["green_1"])
    box(ax, cx, cy[2], cw, ch, "Consistent repair", ["re-solve: accept plans labeled", "valid, reject those labeled invalid"],
        PALETTE["green_2"])
    for y in cy:
        arrow(ax, xs[2] + bw, top + bh / 2, cx, y + ch / 2)

    ex = cx + cw + 16
    ew = W - 6 - ex
    eh = cy[0] + ch - cy[2]
    box(ax, ex, cy[2], ew, eh, "Evaluation",
        ["gw_L: validity of", "fresh draws at |π*|", "window |π*|±2", "recall: held-out", "gold plans",
         "edit locations vs.", "true removals"],
        "white")
    for y in cy:
        arrow(ax, cx + cw, y + ch / 2, ex, y + ch / 2)

    # bottom strip: what the guarantees say
    ax.text(6, 15.5, "Theory: equal-cost repairs can differ in language; deciding precision is undecidable for "
                     "recursive domains;", fontsize=6.5, ha="left", va="baseline", gid="qa-free")
    ax.text(6, 6.5, "consistent repair is NP-complete, and feasible whenever the labels come from the "
                    "target-pruned gold domain.", fontsize=6.5, ha="left", va="baseline", gid="qa-free")
    qa = run_qa(fig, NAME, TEXT_W, FIG_H)
    out = save(fig, NAME)
    return {"source": "none (concept figure)", "qa": qa, "files": out}


if __name__ == "__main__":
    print(main())
