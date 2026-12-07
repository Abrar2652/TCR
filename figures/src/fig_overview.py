"""fig_overview: method overview, illustrated step strip (panels 1-4) plus measured results (panel 5).

Panels 1-4 are an illustration of the leak gadget of fig_gadget (S -> Main | Alt, Main -> a Mid b,
Alt -> a b Mid, crit removed from the shared Mid): the missing action, the two one-action edits,
what each edit lets the other branch derive, and how two labeled examples select the edit to Mid.
The strip was generated with the scientific-schematics skill (Nano Banana Pro image model with a
rubric review; prompt, score and log in assets/overview_steps_*), checked by eye for
correctness against the gadget, and is used as a fixed raster asset.  It carries no numbers.

Panel 5 is drawn here with the house style of style.py: target-only (teacher_0) and two-example
(teacher_2) validity and recall from results/multiplan_repair_summary.json, block
"cohort2"; the case counts printed in the panel are the n and n_recall fields of that block.

Demo followed: figures4papers/figure_VIGIL/plot_concept.py (image panel + annotated axis), with
the house rcParams, palette and mechanical QA of style.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

from style import RESULTS, TEXT_W, apply_style, run_qa, save

NAME = "fig_overview"
ASSET = Path(__file__).resolve().parent / "assets" / "overview_steps.png"
EDGE = 0.8
RIGHT_W = 1.42                     # inches for panel 5
SANS = "DejaVu Sans"               # matches the sans-serif lettering of the illustrated strip
ARMS = [("teacher_0", "Target only", "#8C8C8C", "o"), ("teacher_2", "Two examples", "#0072B2", "s")]
ROW_LABELS = [("A", 820, 150), ("B", 820, 435)]   # panel-3 row labels, image pixel coordinates


def main():
    apply_style()
    c2 = json.loads((RESULTS / "multiplan_repair_summary.json").read_text())["cohort2"]
    arms = c2["arms"]
    n, n_rec = arms["teacher_0"]["n"], arms["teacher_0"]["n_recall"]
    assert all(arms[k]["n"] == n and arms[k]["n_recall"] == n_rec for k, *_ in ARMS)

    img = Image.open(ASSET).convert("RGB")
    w_px, h_px = img.size
    left_w = TEXT_W - RIGHT_W - 0.08
    fig_h = round(left_w * h_px / w_px + 0.06, 3)
    fig = plt.figure(figsize=(TEXT_W, fig_h))

    ax = fig.add_axes([0.0, 0.03 / fig_h, left_w / TEXT_W, 1 - 0.06 / fig_h])
    ax.imshow(img, interpolation="lanczos")
    ax.set_axis_off()
    for lab, x, y in ROW_LABELS:
        ax.text(x, y, lab, ha="center", va="center", fontsize=9, fontweight="bold", fontfamily=SANS, gid="qa-free")

    bx = fig.add_axes([(left_w + 0.16) / TEXT_W, 0.33, (RIGHT_W - 0.1) / TEXT_W, 0.56])
    bx.text(0.0, 1.06, "5  Results", transform=bx.transAxes, fontsize=9, fontweight="bold", fontfamily=SANS,
            va="bottom", ha="left")
    ys = {"gw_L": (1.0, f"Validity ({n} cases)"), "recall": (0.0, f"Recall ({n_rec} cases)")}
    for key, (y0, lab) in ys.items():
        bx.text(0.0, y0 + 0.36, lab, fontsize=8.2, va="center", fontfamily=SANS)
        for i, (arm, name, col, mk) in enumerate(ARMS):
            v = arms[arm][key]
            y = y0 + 0.10 - 0.24 * i
            bx.plot([0, v], [y, y], color=col, lw=1.6, solid_capstyle="butt", zorder=2)
            bx.plot([v], [y], marker=mk, ms=5, mfc=col, mec="black", mew=EDGE, ls="none", zorder=3)
            bx.text(v + 0.05, y, f"{v:.2f}", fontsize=8.2, va="center", fontfamily=SANS)
    bx.set(xlim=(0, 1.18), ylim=(-0.45, 1.55), yticks=[], xticks=[0, 0.5, 1.0])
    bx.set_xticklabels(["0", "0.5", "1"], fontfamily=SANS)
    for s in ("left", "top", "right"):
        bx.spines[s].set_visible(False)
    hs = [plt.Line2D([], [], color=c, lw=1.6, marker=m, ms=5, mfc=c, mec="black", mew=EDGE) for _, _, c, m in ARMS]
    bx.legend(hs, [a[1] for a in ARMS], loc="upper center", bbox_to_anchor=(0.45, -0.16), ncol=1,
              prop={"family": SANS, "size": 8.2}, frameon=False, handlelength=1.6)
    qa = run_qa(fig, NAME, TEXT_W, fig_h)
    return {"source": "results/multiplan_repair_summary.json",
            "asset": "figures/src/assets/overview_steps.png (scientific-schematics, reviewed 9.2/10)",
            "claim": "equal-cost edits differ on the other branch; two examples select the shared edit and raise validity and recall",
            "qa": qa, "files": save(fig, NAME),
            "values": {k: {"gw_L": arms[k]["gw_L"], "recall": arms[k]["recall"]} for k, *_ in ARMS}}


if __name__ == "__main__":
    main()
