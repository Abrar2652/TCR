"""fig_audit: empirical CDF of per-case generator-weighted validity at L.

Demo followed: figures4papers/figure_VIGIL/plot_posttraining.py (line plot on
clean axes, light reference line drawn with alpha, legend with Line2D handles,
frameon=False) and figure_VIGIL/plot_concept.py (annotate() with "->" arrows
and the vlines reference). House rcParams from figure_MACL (style.py).
Data: results/to_audit_cases.jsonl, field `gw`, grouped by `model`.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from style import COLUMN_W, PALETTE, RESULTS, apply_style, run_qa, save

NAME = "fig_audit"
SRC_FILE = RESULTS / "to_audit_cases.jsonl"
MODELS = {  # model key -> (label, color, linestyle)
    "o4-mini": ("o4-mini", PALETTE["blue_main"], "-"),
    "gpt-oss-120b": ("gpt-oss-120b", PALETTE["red_strong"], "--"),
}
THRESH = 0.5
EXPECT = {"o4-mini": (145, 0.389, 0.1575), "gpt-oss-120b": (139, 0.361, 0.1545)}


def load():
    rows = [json.loads(l) for l in SRC_FILE.read_text().splitlines() if l.strip()]
    return {m: np.array([r["gw"] for r in rows if r["model"] == m], float) for m in MODELS}


def main():
    apply_style()
    data = load()
    stats = {}
    for m, g in data.items():
        n, mean, med = EXPECT[m]
        assert len(g) == n and round(g.mean(), 3) == mean and round(float(np.median(g)), 4) == med, m
        stats[m] = {"n": int(len(g)), "mean": float(g.mean()), "median": float(np.median(g)),
                    "n_below_half": int((g < THRESH).sum()),
                    "ecdf_at_half": float((g <= THRESH).mean())}

    fig, ax = plt.subplots(figsize=(COLUMN_W, 1.85))
    fig.subplots_adjust(left=0.135, right=0.985, bottom=0.215, top=0.97)
    ax.axvline(THRESH, color="black", alpha=0.25, lw=0.8, zorder=0, gid="qa-skip")
    handles = []
    for m, g in data.items():
        label, color, ls = MODELS[m]
        xs = np.sort(g)
        ys = np.arange(1, len(xs) + 1) / len(xs)
        ax.step(np.r_[0.0, xs], np.r_[0.0, ys], where="post", color=color, ls=ls,
                lw=1.2, label=label, zorder=3)
        handles.append(Line2D([0], [0], color=color, ls=ls, lw=1.2, label=f"{label} ($n={len(g)}$)"))

    # Each annotation approaches its curve's crossing of 0.5 from the free side
    # (gpt-oss-120b crosses higher, so from above-left; o4-mini from below-right).
    s_o4, s_gpt = stats["o4-mini"], stats["gpt-oss-120b"]
    assert s_gpt["ecdf_at_half"] > s_o4["ecdf_at_half"]
    ax.annotate(f"{s_gpt['n_below_half']}/{s_gpt['n']} below 0.5",
                xy=(THRESH, s_gpt["ecdf_at_half"]), xytext=(0.08, 0.86),
                fontsize=8.2, color=MODELS["gpt-oss-120b"][1], ha="left", va="center",
                arrowprops=dict(arrowstyle="->", lw=0.6, color=MODELS["gpt-oss-120b"][1],
                                shrinkA=1, shrinkB=1.5))
    ax.annotate(f"{s_o4['n_below_half']}/{s_o4['n']} below 0.5",
                xy=(THRESH, s_o4["ecdf_at_half"]), xytext=(0.60, 0.47),
                fontsize=8.2, color=MODELS["o4-mini"][1], ha="left", va="center",
                arrowprops=dict(arrowstyle="->", lw=0.6, color=MODELS["o4-mini"][1],
                                shrinkA=1, shrinkB=1.5))
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 0.02))

    ax.set_xlim(-0.02, 1.03)
    ax.set_ylim(0, 1.03)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("Generator-weighted validity at target length $L$")
    ax.set_ylabel("Cumulative share of cases")

    qa = run_qa(fig, NAME, COLUMN_W, 1.9)
    out = save(fig, NAME)
    return {"source": "results/to_audit_cases.jsonl",
            "keys": "rows grouped by `model`; value `gw` (generator-weighted validity at L, "
                    "4000 draws per case); ECDF over cases",
            "cross_check": "to_audit_summary.json: cohort full_scored "
                           "(0.389/0.1575/96 of 145; 0.361/0.1545/95 of 139)",
            "values": {**stats, **{f"{m}_gw_sorted": sorted(map(float, g)) for m, g in data.items()}},
            "qa": qa, "files": out}


if __name__ == "__main__":
    res = main()
    print(json.dumps({k: v for k, v in res.items() if k != "values"}, indent=1))
    print({m: {k: v for k, v in s.items()} for m, s in res["values"].items() if not m.endswith("sorted")})
