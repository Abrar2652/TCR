"""fig_overview: method overview drawn from scratch (vector), four illustrated steps plus measured results.

Panels 1-4 illustrate the leak gadget of fig_gadget (S -> Main | Alt, Main -> a Mid b, Alt -> a b Mid,
crit removed from the shared Mid) with the same visual vocabulary as fig_gadget: compound tasks are
rounded blue nodes (sans serif), actions are square chips (italic serif), an inserted action is a green
chip, a plan the intended domain rejects has red chips, check marks are blue and crosses red.
  1  the missing action: Main and Alt both use the shared Mid, whose action crit was removed;
  2  two one-action edits (into Main, or into the shared Mid) both restore the target a crit b;
  3  what each edit lets the Alt branch derive (the Main edit leaks a b and loses a b crit);
  4  two labeled examples (a b crit valid, a b invalid) make solving again choose the Mid edit.
Every string shown in panels 2-4 is recomputed from the grammars below with fig_gadget's language()
and asserted, so the drawing cannot drift from the example.  Panels 1-4 carry no measured numbers.

Panel 5: target-only (teacher_0) and two-example (teacher_2) target-length validity and recall from
results/multiplan_repair_summary.json, block "cohort2"; the case counts printed in the panel
are the n and n_recall fields of that block.

Demos followed: figures4papers/figure_Dispersion/plot_illustration.py (pictorial elements from patches
and FancyArrowPatch on an axis-off canvas) and figure_VIGIL/plot_concept.py (concept panels next to a
data panel), with the house rcParams, palette and mechanical QA of style.py.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon

from fig_gadget import GOLD, REPAIR_G, REPAIR_MAIN, TARGET, language
from style import PALETTE, RESULTS, TEXT_W, apply_style, run_qa, save

NAME = "fig_overview"
FIG_H = 2.42
FS = 8.2
SANS = "DejaVu Sans"
EDGE = 0.5
RIGHT_W = 1.42                      # inches for panel 5
ARMS = [("teacher_0", "Target only", "#8C8C8C", "o"), ("teacher_2", "Two examples", PALETTE["blue_main"], "s")]
BOUNDS = [0.0, 106.0, 208.0, 302.0, 397.0]   # panel x-ranges in points (1 data unit = 1 pt)
CARD_FC = "#F5F5F5"

KIND = {  # boxstyle, pad (fraction of font size), face, font family, italic, text color, edge style
    "t": ("square", 0.22, "white", None, True, "black", "-"),
    "bad": ("square", 0.22, PALETTE["red_1"], None, True, "black", "-"),
    "ghost": ("square", 0.22, "white", None, True, PALETTE["gray_mid"], "--"),
    "ins": ("round", 0.22, PALETTE["green_2"], None, True, "black", "-"),
    "nt": ("round", 0.28, PALETTE["blue_light"], SANS, False, "black", "-"),
    "op": (None, 0.0, None, None, False, "black", "-"),
}


def row(ax, r, x, y, toks, align="left", gap=2.4):
    """Draw a row of chips centred vertically on y; return per-chip geometry in points."""
    inv = ax.transData.inverted()
    arts = []
    for tok, kind in toks:
        style, pad, fc, fam, ital, col, ls = KIND[kind]
        kw = dict(fontsize=FS, va="center", ha="left", color=col, gid="qa-free", zorder=4)
        if fam:
            kw["fontfamily"] = fam
        if ital:
            kw["fontstyle"] = "italic"
        if style:
            kw["bbox"] = dict(boxstyle=f"{style},pad={pad}", fc=fc, ec="black", lw=EDGE, ls=ls)
        t = ax.text(0, y, tok, **kw)
        bb = t.get_window_extent(r)
        (x0, y0), (x1, y1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        p = pad * FS if style else 0.0
        arts.append((t, x1 - x0, p, (y1 - y0) / 2 + p))
    total = sum(w + 2 * p for _, w, p, _ in arts) + gap * (len(arts) - 1)
    cx = {"left": x, "center": x - total / 2, "right": x - total}[align]
    out = []
    for t, w, p, hh in arts:
        t.set_x(cx + p)
        out.append(dict(x0=cx, x1=cx + w + 2 * p, xc=cx + p + w / 2, top=y + hh, bot=y - hh))
        cx += w + 2 * p + gap
    return out


def line(ax, xs, ys, **kw):
    kw.setdefault("color", "black")
    kw.setdefault("lw", 0.6)
    ax.plot(xs, ys, gid="qa-skip", solid_capstyle="round", zorder=2, **kw)


def arrow(ax, a, b, ls="-", rad=0.0, col="black"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=6, lw=0.6, color=col, ls=ls,
                                 shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}", zorder=3))


def card(ax, x0, y0, x1, y1, fc=CARD_FC, lw=EDGE):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=4",
                                fc=fc, ec="black", lw=lw, zorder=1))


def text(ax, x, y, s, **kw):
    kw.setdefault("fontsize", FS)
    kw.setdefault("va", "center")
    return ax.text(x, y, s, gid="qa-free", zorder=4, **kw)


def mark(ax, x, y, ok, ha="left"):
    s, col = ("✓", PALETTE["blue_main"]) if ok else ("✗", PALETTE["red_strong"])
    return text(ax, x, y, s, fontfamily=SANS, color=col, fontweight="bold", ha=ha)


def header(ax, x0, num, label, top):
    ax.add_patch(Circle((x0 + 8.5, top - 8.0), 6.0, fc=PALETTE["blue_main"], ec="black", lw=EDGE, zorder=3))
    text(ax, x0 + 8.5, top - 8.0, str(num), color="white", fontweight="bold", ha="center")
    text(ax, x0 + 18.0, top - 8.0, label, fontweight="bold", ha="left")


def gear(ax, cx, cy, r_out=8.5, r_in=6.6, teeth=8):
    ang = np.linspace(0, 2 * np.pi, teeth * 4, endpoint=False) + np.pi / (teeth * 4)
    rad = np.where((np.arange(teeth * 4) // 2) % 2 == 0, r_out, r_in)
    ax.add_patch(Polygon(np.c_[cx + rad * np.cos(ang), cy + rad * np.sin(ang)], closed=True,
                         fc=PALETTE["blue_secondary"], ec="black", lw=EDGE, zorder=3))
    ax.add_patch(Circle((cx, cy), 2.6, fc="white", ec="black", lw=EDGE, zorder=4))


def tree(ax, head, chips):
    """Fan-out connectors from a head node to the chips of its body."""
    for c in chips:
        line(ax, [head["xc"], c["xc"]], [head["bot"], c["top"]])


def chips_of(s):
    return [(tok, "t") for tok in s]


def main():
    apply_style()
    gold = language(GOLD)
    lang_main, lang_mid = language(REPAIR_MAIN), language(REPAIR_G)
    assert TARGET in lang_main and TARGET in lang_mid
    leak = sorted(lang_main - gold)
    lost = sorted(gold - lang_main)
    alt_mid = sorted(s for s in lang_mid if s != TARGET)
    assert leak == [("a", "b")] and lost == [("a", "b", "crit")] and alt_mid == [("a", "b", "crit")]
    assert lang_mid == gold
    valid_ex, invalid_ex = ("a", "b", "crit"), ("a", "b")
    assert valid_ex in gold and invalid_ex not in gold
    assert valid_ex in lang_mid and invalid_ex not in lang_mid      # Mid edit is consistent
    assert invalid_ex in lang_main and valid_ex not in lang_main    # Main edit violates both labels

    c2 = json.loads((RESULTS / "multiplan_repair_summary.json").read_text())["cohort2"]
    arms = c2["arms"]
    n, n_rec = arms["teacher_0"]["n"], arms["teacher_0"]["n_recall"]
    assert all(arms[k]["n"] == n and arms[k]["n_recall"] == n_rec for k, *_ in ARMS)

    W, H = TEXT_W * 72, FIG_H * 72
    fig = plt.figure(figsize=(TEXT_W, FIG_H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_axis_off()
    r = fig.canvas.get_renderer()
    top = H - 2
    for xb in BOUNDS[1:]:
        line(ax, [xb, xb], [6, H - 6], color=PALETTE["neutral"], lw=0.6)

    # ---- 1  missing action -------------------------------------------------------------
    x0, x1 = BOUNDS[0], BOUNDS[1]
    cx = (x0 + x1) / 2
    header(ax, x0, 1, "Missing action", top)
    s = row(ax, r, cx, 141, [("S", "nt")], "center")[0]
    mn = row(ax, r, cx - 25, 119, [("Main", "nt")], "center")[0]
    al = row(ax, r, cx + 25, 119, [("Alt", "nt")], "center")[0]
    tree(ax, s, [mn, al])
    body_m = row(ax, r, cx - 25, 96, [("a", "t"), ("Mid", "nt"), ("b", "t")], "center")
    body_a = row(ax, r, cx + 25, 96, [("a", "t"), ("b", "t"), ("Mid", "nt")], "center")
    tree(ax, mn, body_m)
    tree(ax, al, body_a)
    mid = row(ax, r, cx + 4, 70, [("Mid", "nt")], "center")[0]
    for c in (body_m[1], body_a[2]):
        arrow(ax, (c["xc"], c["bot"]), (mid["xc"] + (c["xc"] - mid["xc"]) * 0.25, mid["top"]), ls=(0, (2, 1.5)))
    text(ax, mid["x0"] - 3, 70, "shared", ha="right", fontstyle="italic", color=PALETTE["gray_dark"])
    ghost = row(ax, r, cx + 4, 48, [("crit", "ghost")], "center")[0]
    line(ax, [mid["xc"], ghost["xc"]], [mid["bot"], ghost["top"]], ls=(0, (2, 1.5)), color=PALETTE["gray_mid"])
    text(ax, ghost["x1"] + 3, 48, "missing", ha="left", fontstyle="italic", color=PALETTE["red_strong"])
    card(ax, x0 + 9, 8, x1 - 9, 37)
    text(ax, cx, 29, "target plan", ha="center", color=PALETTE["gray_dark"])
    row(ax, r, cx, 17, chips_of(TARGET), "center")

    # ---- 2  two one-action edits -------------------------------------------------------
    x0, x1 = BOUNDS[1], BOUNDS[2]
    cx = (x0 + x1) / 2
    header(ax, x0, 2, "Two minimal edits", top)
    for (ytop, head, body, lab) in (
            (154, "Main", [("a", "t"), ("crit", "ins"), ("Mid", "nt"), ("b", "t")], "Main edit"),
            (101, "Mid", [("crit", "ins")], "Mid edit")):
        card(ax, x0 + 5, ytop - 50, x1 - 5, ytop)
        text(ax, x0 + 10, ytop - 9, lab, ha="left", color=PALETTE["gray_dark"])
        text(ax, x1 - 10, ytop - 9, "+1 action", ha="right", color="black",
             bbox=dict(boxstyle="round,pad=0.2", fc=PALETTE["green_1"], ec="black", lw=EDGE))
        hd = row(ax, r, cx, ytop - 21, [(head, "nt")], "center")[0]
        bd = row(ax, r, cx, ytop - 41, body, "center", gap=3.0)
        tree(ax, hd, bd)
    text(ax, cx, 36, "both now derive", ha="center", color=PALETTE["gray_dark"])
    t_row = row(ax, r, cx - 5, 20, chips_of(TARGET), "center")
    mark(ax, t_row[-1]["x1"] + 3, 20, True)

    # ---- 3  test the other branch ------------------------------------------------------
    x0, x1 = BOUNDS[2], BOUNDS[3]
    cx = (x0 + x1) / 2
    header(ax, x0, 3, "Test other branch", top)
    alt = row(ax, r, x0 + 8, 139, [("Alt", "nt")], "left")[0]
    text(ax, alt["x1"] + 4, 139, "then derives", ha="left", color=PALETTE["gray_dark"])
    # Main edit: leaks a b, loses a b crit
    card(ax, x0 + 5, 79, x1 - 5, 127)
    text(ax, x0 + 10, 118, "Main edit", ha="left", color=PALETTE["gray_dark"])
    lk = row(ax, r, x0 + 11, 102, [(tok, "bad") for tok in leak[0]], "left")
    mark(ax, lk[-1]["x1"] + 3, 102, False)
    text(ax, lk[-1]["x1"] + 13, 102, "invalid", ha="left", color=PALETTE["red_strong"])
    ls_ = row(ax, r, x0 + 11, 87, [(tok, "ghost") for tok in lost[0]], "left")
    mark(ax, ls_[-1]["x1"] + 3, 87, False)
    text(ax, ls_[-1]["x1"] + 13, 87, "lost", ha="left", color=PALETTE["red_strong"])
    # Mid edit: keeps a b crit
    card(ax, x0 + 5, 33, x1 - 5, 73)
    text(ax, x0 + 10, 64, "Mid edit", ha="left", color=PALETTE["gray_dark"])
    kp = row(ax, r, x0 + 11, 47, chips_of(alt_mid[0]), "left")
    mark(ax, kp[-1]["x1"] + 3, 47, True)
    text(ax, kp[-1]["x1"] + 13, 47, "kept", ha="left", color=PALETTE["blue_main"])
    text(ax, cx, 17, "edits differ here", ha="center", fontstyle="italic", color=PALETTE["gray_dark"])

    # ---- 4  labeled examples select the edit -------------------------------------------
    x0, x1 = BOUNDS[3], BOUNDS[4]
    cx = (x0 + x1) / 2
    header(ax, x0, 4, "Add examples", top)
    ex_rows = []
    for (y, s_, ok) in ((136, valid_ex, True), (114, invalid_ex, False)):
        card(ax, x0 + 5, y - 9, x1 - 5, y + 9, fc=PALETTE["green_1"] if ok else PALETTE["red_1"])
        ch = row(ax, r, x0 + 10, y, chips_of(s_), "left")
        mark(ax, ch[-1]["x1"] + 3, y, ok)
        text(ax, x1 - 9, y, "valid" if ok else "invalid", ha="right",
             color=PALETTE["blue_main"] if ok else PALETTE["red_strong"])
        ex_rows.append(ch)
    gx, gy = x0 + 20, 84
    gear(ax, gx, gy)
    arrow(ax, (gx, 104), (gx, gy + 9.5))
    text(ax, gx + 13, gy, "solve again", ha="left")
    arrow(ax, (gx, gy - 9.5), (gx, 64))
    card(ax, x0 + 5, 40, x1 - 5, 62, fc=PALETTE["green_1"], lw=1.0)
    ch = row(ax, r, x0 + 10, 51, [("Mid", "nt"), ("→", "op"), ("crit", "ins")], "left")
    mark(ax, ch[-1]["x1"] + 4, 51, True)
    text(ax, x0 + 10, 26, "Main edit", ha="left", color=PALETTE["gray_mid"])
    mark(ax, x0 + 49, 26, False)
    text(ax, x1 - 9, 26, "ruled out", ha="right", color=PALETTE["red_strong"])

    # ---- 5  measured comparison --------------------------------------------------------
    x0 = BOUNDS[4]
    header(ax, x0 + 1, 5, "Results", top)
    left_in = (x0 + 12) / 72
    bx = fig.add_axes([left_in / TEXT_W, 0.30, (TEXT_W - left_in - 0.05) / TEXT_W, 0.56])
    ys = {"gw_L": (1.0, f"Validity ({n} cases)"), "recall": (0.0, f"Recall ({n_rec} cases)")}
    for key, (y0, lab) in ys.items():
        bx.text(0.0, y0 + 0.36, lab, fontsize=FS, va="center")
        for i, (arm, _name, col, mk) in enumerate(ARMS):
            v = arms[arm][key]
            y = y0 + 0.10 - 0.24 * i
            bx.plot([0, v], [y, y], color=col, lw=1.6, solid_capstyle="butt", zorder=2)
            bx.plot([v], [y], marker=mk, ms=5, mfc=col, mec="black", mew=0.8, ls="none", zorder=3)
            bx.text(v + 0.05, y, f"{v:.2f}", fontsize=FS, va="center")
    bx.set(xlim=(0, 1.18), ylim=(-0.45, 1.55), yticks=[], xticks=[0, 0.5, 1.0])
    bx.set_xticklabels(["0", "0.5", "1"])
    for sp in ("left", "top", "right"):
        bx.spines[sp].set_visible(False)
    hs = [plt.Line2D([], [], color=c, lw=1.6, marker=m, ms=5, mfc=c, mec="black", mew=0.8) for _, _, c, m in ARMS]
    bx.legend(hs, [a[1] for a in ARMS], loc="upper center", bbox_to_anchor=(0.45, -0.14), ncol=1,
              frameon=False, handlelength=1.6)

    qa = run_qa(fig, NAME, TEXT_W, FIG_H)
    return {"source": "results/multiplan_repair_summary.json",
            "claim": "equal-cost edits differ on the other branch; two examples select the shared edit and raise validity and recall",
            "qa": qa, "files": save(fig, NAME),
            "values": {k: {"gw_L": arms[k]["gw_L"], "recall": arms[k]["recall"]} for k, *_ in ARMS}}


if __name__ == "__main__":
    print(json.dumps(main()["qa"]))
