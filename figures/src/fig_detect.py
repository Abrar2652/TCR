"""fig_detect: invalid probability mass of every over-accepting cached LLM repair, split by
whether a fixed negative test set catches it.

One message: a fixed negative test misses almost half of the over-accepting repairs, and
most of the missed ones still put more than half of their mass on gold-invalid plans, so
pass/fail testing hides severe imprecision, not only marginal leaks.

Demo followed: figures4papers/figure_ImmunoStruct (jittered strip with black-edged
markers) and figure_VIGIL/plot_posttraining.py (clean axes, light reference line).
House rcParams from style.py.
Data: results/to_audit_cases.jsonl; over-accepting = gw_valid < gw_n (at least one
gold-invalid draw in 4,000); invalid mass = 1 - gw; caught = binary_fail.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np

from style import COLUMN_W, PALETTE, RESULTS, apply_style, run_qa, save

NAME = "fig_detect"
SRC_FILE = RESULTS / "to_audit_cases.jsonl"
MODELS = ("o4-mini", "gpt-oss-120b")
EXPECT = {"o4-mini": (105, 56), "gpt-oss-120b": (108, 62)}  # paper Table 2 (caught by a negative test)
EDGE = 0.8
C_CAUGHT = PALETTE["blue_main"]
C_MISSED = PALETTE["red_strong"]


def load():
    rows = [json.loads(l) for l in SRC_FILE.read_text().splitlines() if l.strip()]
    out = {}
    for m in MODELS:
        leak = [r for r in rows if r["model"] == m and r["gw_valid"] < r["gw_n"]]
        out[m] = {"caught": np.array([1 - r["gw"] for r in leak if r["binary_fail"]]),
                  "missed": np.array([1 - r["gw"] for r in leak if not r["binary_fail"]])}
        n, c = EXPECT[m]
        assert len(leak) == n and len(out[m]["caught"]) == c, m
    return out


def main():
    apply_style()
    data = load()
    stats = {m: {k: {"n": int(len(v)), "median": float(np.median(v)), "n_above_half": int((v > 0.5).sum()),
                     "n_above_0.9": int((v > 0.9).sum())} for k, v in d.items()} for m, d in data.items()}
    tot_missed = sum(stats[m]["missed"]["n"] for m in MODELS)
    tot_leak = sum(stats[m]["missed"]["n"] + stats[m]["caught"]["n"] for m in MODELS)
    tot_missed_half = sum(stats[m]["missed"]["n_above_half"] for m in MODELS)

    fig, ax = plt.subplots(figsize=(COLUMN_W, 1.75))
    fig.subplots_adjust(left=0.365, right=0.975, bottom=0.235, top=0.975)
    ax.axvline(0.5, color="black", alpha=0.25, lw=0.8, zorder=0, gid="qa-skip")
    rng = np.random.default_rng(0)  # jitter only; positions on x are the data
    ylabels, ys = [], []
    y = 3.0
    for m in MODELS:
        for key, col, lab in (("caught", C_CAUGHT, "caught"), ("missed", C_MISSED, "missed")):
            v = data[m][key]
            jit = rng.uniform(-0.22, 0.22, len(v))
            ax.plot(v, y + jit, ls="none", marker="o", ms=3.0, mfc=col, mec="black", mew=EDGE,
                    alpha=0.9, zorder=3, label=f"{m} {lab}")
            med = float(np.median(v))
            ax.plot([med, med], [y - 0.36, y + 0.36], color="black", lw=1.6, zorder=4, solid_capstyle="butt",
                    label=f"{m} {lab} median")
            ylabels.append(f"{m}, {lab} ({len(v)})")
            ys.append(y)
            y -= 1.0
        y -= 0.4
    ax.set_yticks(ys)
    ax.set_yticklabels(ylabels)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(min(ys) - 0.55, max(ys) + 0.55)
    ax.set_xlim(-0.02, 1.02)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("Invalid probability mass at $L$ ($1-\\mathrm{gw}_L$)")
    for lab in ax.get_yticklabels():
        lab.set_color(C_MISSED if "missed" in lab.get_text() else C_CAUGHT)

    qa = run_qa(fig, NAME, COLUMN_W, 1.9)
    out = save(fig, NAME)
    return {"source": "results/to_audit_cases.jsonl",
            "keys": "per model: rows with gw_valid < gw_n; x = 1 - gw; split by binary_fail; "
                    "black tick = median; vertical jitter only (seed 0)",
            "cross_check": "paper Table 2: 105/56 (o4-mini), 108/62 (gpt-oss-120b)",
            "claim": "A4 (frequency vs severity vs detection)",
            "values": {"per_model": stats, "missed_total": tot_missed, "over_accepting_total": tot_leak,
                       "missed_with_invalid_mass_above_half": tot_missed_half},
            "qa": qa, "files": out}


if __name__ == "__main__":
    res = main()
    print(json.dumps(res, indent=1))
