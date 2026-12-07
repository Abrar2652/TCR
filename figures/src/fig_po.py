"""fig_po: partial-order learning (full width, three panels).

Demos followed:
  (a), (c) bars: figures4papers/figure_ImmunoStruct/plot_bars.py (ax.bar with
      yerr + capsize whiskers, legend gathered from a bar call) and
      figure_Brainteaser/plot_brute_force.py (edgecolor='black' bars, in-place
      value text on each bar);
  (b) line panel: figure_VIGIL/plot_posttraining.py (budgets at evenly spaced
      categorical positions, line + marker Line2D legend);
  multi-panel row: figure_MACL/plot_exp_sub.py. House rcParams in style.py.
Data: results/po_learner_summary.json (IPC-2020 corpus) and
      results/po_nonchain_summary.json (non-chain tiers).
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np

from style import PALETTE, RESULTS, TEXT_W, apply_style, dodged_x, panel_label, run_qa, save

NAME = "fig_po"
LEARNER = RESULTS / "po_learner_summary.json"
NONCHAIN = RESULTS / "po_nonchain_summary.json"
TIERS = [  # (key, tick label, color)
    ("corpus", "IPC-2020\ncorpus", PALETTE["green_3"]),
    ("methods", "Non-chain\nmethods", PALETTE["red_1"]),
    ("unfolded", "Unfolded\nnetworks", PALETTE["red_2"]),
    ("synthetic", "Controlled\nposets", PALETTE["red_strong"]),
]
POLICIES = {  # key -> (label, color, marker)
    "disagreement": ("Disagreement", PALETTE["blue_main"], "o"),
    "random_dist": ("Random", PALETTE["teal"], "^"),  # caption: random distinguishing queries
    "passive": ("Passive", PALETTE["red_strong"], "s"),
}
ETAS = ["0.05", "0.1", "0.2"]
MAXQ = 64  # passive/identified_share is "identified within 64 queries"


def load():
    lr = json.loads(LEARNER.read_text())["induced/primitive_all"]
    nc = json.loads(NONCHAIN.read_text())["tiers"]
    a = [{"tier": "corpus", "exact": lr["target_order"]["exact"], "ci95": None,
          "n_units": lr["n_cases"], "n_runs": lr["target_order"]["n"]}]
    for key in ("methods", "unfolded", "synthetic"):
        to = nc[key]["target_order"]
        a.append({"tier": key, "exact": to["exact"], "ci95": to["exact_ci95_poset_cluster"],
                  "n_units": nc[key]["n_units"], "n_runs": to["n"]})
    u = nc["unfolded"]
    budgets = sorted(u["disagreement"]["by_budget"], key=int)
    b = {p: {"by_budget": [u[p]["by_budget"][x]["identified"] for x in budgets],
             "identified_share_at_64": u[p]["identified_share"],
             "queries_max": u[p]["queries_max"], "n_runs": u[p]["n"]} for p in POLICIES}
    noisy = u["noisy"]
    c = {lrn: [noisy[f"eta={e}|{lrn}"]["exact"]["32"] for e in ETAS] for lrn in ("bayes", "eliminate")}
    c_n = {e: noisy[f"eta={e}|bayes"]["n"] for e in ETAS}
    return a, budgets, b, c, c_n


def main():
    apply_style()
    a, budgets, b, c, c_n = load()
    # spot checks against the summary files
    assert [round(r["exact"], 3) for r in a] == [0.997, 0.439, 0.006, 0.128]
    assert [round(v, 3) for v in c["bayes"]] == [1.0, 1.0, 0.976]
    assert [round(v, 3) for v in c["eliminate"]] == [0.837, 0.560, 0.511]
    assert max(b[p]["queries_max"] for p in b) < MAXQ  # 64-query point = final share

    fig, axes = plt.subplots(1, 3, figsize=(TEXT_W, 1.85),
                             gridspec_kw={"width_ratios": [1.17, 1.15, 0.9]})
    fig.subplots_adjust(left=0.062, right=0.995, bottom=0.235, top=0.93, wspace=0.36)

    # (a) target-order exactly-gold share by tier ------------------------------
    ax = axes[0]
    x = np.arange(len(TIERS))
    vals = np.array([r["exact"] for r in a])
    lo = np.array([r["exact"] - r["ci95"][0] if r["ci95"] else 0.0 for r in a])
    hi = np.array([r["ci95"][1] - r["exact"] if r["ci95"] else 0.0 for r in a])
    has_ci = np.array([r["ci95"] is not None for r in a])
    ax.bar(x, vals, width=0.66, color=[t[2] for t in TIERS], edgecolor="black", linewidth=0.6,
           zorder=2)
    ax.errorbar(x[has_ci], vals[has_ci], yerr=[lo[has_ci], hi[has_ci]], fmt="none",
                ecolor="black", elinewidth=0.6, capsize=2.0, capthick=0.6, zorder=3)
    for xi, v, h, ci in zip(x, vals, hi, has_ci):
        top = v + (h if ci else 0.0)
        ax.text(xi, top + 0.035, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([t[1] for t in TIERS], fontsize=7, linespacing=0.95)
    ax.tick_params(axis="x", length=0, pad=2.5)
    ax.set_xlim(-0.55, len(x) - 0.45)
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("Exactly-gold share")

    # (b) unfolded tier, share identified vs budget, with a break before 64 -----
    ax = axes[1]
    pos = np.arange(len(budgets), dtype=float)
    pos64 = pos[-1] + 1.35
    # coincident points (all start at 0; disagreement and random both reach 1;
    # nearby points at 4 queries) are dodged horizontally, the rest sit on ticks
    allx = np.r_[pos, pos64]
    ally = [b[p]["by_budget"] + [b[p]["identified_share_at_64"]] for p in POLICIES]
    xs_all = dodged_x(ally, x=allx, tol=0.045, step=0.24)
    for xs, ys, (p, (lab, col, mk)) in zip(xs_all, ally, POLICIES.items()):
        ax.plot(xs[:-1], ys[:-1], color=col, marker=mk, markerfacecolor=col, markeredgecolor="black",
                markeredgewidth=0.5, lw=1.2, label=lab, zorder=3)
        ax.plot(xs[-2:], ys[-2:], color=col, lw=0.9, ls=":", zorder=2,
                label="_nolegend_", gid="qa-skip")
        ax.plot(xs[-1:], ys[-1:], color=col, marker=mk, markerfacecolor=col, markeredgecolor="black",
                markeredgewidth=0.5, ls="none", label="_nolegend_", zorder=3)
    ax.set_xticks(list(pos) + [pos64])
    ax.set_xticklabels(budgets + [str(MAXQ)])
    ax.set_xlim(-0.35, pos64 + 0.35)
    ax.set_ylim(-0.03, 1.08)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    # axis-break marker on the x axis between 16 and 64
    xb = (pos[-1] + pos64) / 2
    for dx in (-0.07, 0.07):
        ax.plot([xb + dx - 0.06, xb + dx + 0.06], [-0.055, 0.0 - 0.005], color="black", lw=0.7,
                transform=ax.get_xaxis_transform(), clip_on=False, gid="qa-skip")
    ax.set_xlabel("Query budget")
    ax.set_ylabel("Share identified")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0))

    # (c) exact-gold share at 32 queries under label noise ---------------------
    ax = axes[2]
    xe = np.arange(len(ETAS))
    wdt, gap = 0.34, 0.05
    bars_b = ax.bar(xe - (wdt + gap) / 2, c["bayes"], width=wdt, color=PALETTE["blue_main"],
                    edgecolor="black", linewidth=0.6, label="Bayesian (MAP)", zorder=2)
    bars_e = ax.bar(xe + (wdt + gap) / 2, c["eliminate"], width=wdt, color=PALETTE["neutral"],
                    edgecolor="black", linewidth=0.6, label="Elimination", zorder=2)
    for bars in (bars_b, bars_e):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.025, f"{v:.2f}", ha="center",
                    va="bottom", fontsize=6.5)
    ax.set_xticks(xe)
    ax.set_xticklabels([f"{float(e):g}" for e in ETAS])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, len(xe) - 0.4)
    ax.set_ylim(0, 1.32)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel(r"Label noise $\eta$ (after 32 queries)")
    ax.set_ylabel("Exactly-gold share")
    ax.legend(loc="upper center", ncols=2, bbox_to_anchor=(0.5, 1.02), handlelength=1.2,
              columnspacing=0.8)

    for ax, letter in zip(axes, "abc"):
        panel_label(ax, letter, dx_pt=-30)

    qa = run_qa(fig, NAME, 7.0, 1.9)
    out = save(fig, NAME)
    return {"source": ["results/po_learner_summary.json",
                       "results/po_nonchain_summary.json"],
            "keys": {"a_corpus": "po_learner_summary.json: induced/primitive_all.target_order.exact; "
                                 "n_units = induced/primitive_all.n_cases",
                     "a_tiers": "po_nonchain_summary.json: tiers.{methods,unfolded,synthetic}."
                                "target_order.{exact,exact_ci95_poset_cluster}; n_units",
                     "b": "po_nonchain_summary.json: tiers.unfolded.{disagreement,random_dist,passive}."
                          "by_budget.<0..16>.identified; 64 = .identified_share (max queries < 64)",
                     "c": "po_nonchain_summary.json: tiers.unfolded.noisy['eta=<e>|bayes'|"
                          "'eta=<e>|eliminate'].exact['32']"},
            "cross_check": "po_learner_summary.json (induced/primitive_all), po_nonchain_summary.json",
            "values": {"a": a, "b": {"budgets": [int(v) for v in budgets] + [MAXQ], **b},
                       "c": {"etas": ETAS, **c, "n_runs": c_n}},
            "qa": qa, "files": out}


if __name__ == "__main__":
    res = main()
    print(json.dumps({k: v for k, v in res.items() if k != "values"}, indent=1))
