"""fig_gadget: the leak gadget, two equal-cost repairs (single column, concept).

Demo followed: figures4papers/figure_VIGIL/plot_concept.py (concept-figure
patterns: axis turned off, white rounded text boxes via bbox=dict(boxstyle=
"round,pad=...")), with the house rcParams of figure_MACL (see style.py).
Precision and recall are computed here by enumerating both languages; no number
is typed by hand.
"""
from __future__ import annotations

from fractions import Fraction
from itertools import product

import matplotlib.pyplot as plt

from style import COLUMN_W, PALETTE, apply_style, run_qa, save

NAME = "fig_gadget"
FIG_H = 1.49

# Gold grammar: a minimal leak gadget whose Alt branch survives target pruning (its direct
# actions a, b form a subsequence of the target a crit b; tests/test_gadget_pruned.py).
GOLD = {"S": [["Main"], ["Alt"]], "Main": [["a", "Mid", "b"]],
        "Alt": [["a", "b", "Mid"]], "Mid": [["crit"]]}
DAMAGED = {**GOLD, "Mid": [[]]}                         # crit deleted from Mid
REPAIR_G = {**DAMAGED, "Mid": [["crit"]]}               # (a) insert into the shared Mid
REPAIR_MAIN = {**DAMAGED, "Main": [["a", "crit", "Mid", "b"]]}  # (b) into Main only
TARGET = ("a", "crit", "b")


def language(grammar, sym="S"):
    if sym not in grammar:
        return {(sym,)}
    out = set()
    for body in grammar[sym]:
        for parts in product(*(language(grammar, s) for s in body)):
            out.add(tuple(t for p in parts for t in p))
    return out


def precision_recall(rep, gold):
    hit = len(rep & gold)
    return Fraction(hit, len(rep)), Fraction(hit, len(gold))


def fmt(fr: Fraction) -> str:
    return str(fr.numerator) if fr.denominator == 1 else f"{fr.numerator}/{fr.denominator}"


# token kinds: nt (nonterminal, sans), t (terminal, italic serif), op, ins (inserted)
def rules_for(grammar, inserted):
    rows = [[("S", "nt"), ("→", "op"), ("Main", "nt"), ("|", "op"), ("Alt", "nt")]]
    for head in ("Main", "Alt", "Mid"):
        body = grammar[head][0]
        row = [(head, "nt"), ("→", "op")]
        if not body:
            row.append(("ε", "t"))
        for i, s in enumerate(body):
            kind = "nt" if s in grammar else "t"
            if (head, i) == inserted:
                kind = "ins"
            row.append((s, kind))
        rows.append(row)
    return rows


def draw_tokens(ax, x, y, tokens, renderer, gap=2.6):
    inv = ax.transData.inverted()
    for tok, kind in tokens:
        kw = dict(fontsize=8.2, va="baseline", ha="left")
        pad = 0.0
        if kind == "nt":
            kw.update(fontfamily="DejaVu Sans", fontsize=8.2)
        elif kind == "op" and tok == "|":
            kw.update(fontfamily="DejaVu Sans", fontsize=8.2)
        elif kind in ("t", "ins"):
            kw.update(fontstyle="italic")
        if kind == "ins":
            pad = 0.22 * 7
            kw.update(bbox=dict(boxstyle="round,pad=0.22", fc=PALETTE["green_2"],
                                ec="black", lw=0.5))
        t = ax.text(x + pad, y, tok, **kw)
        bb = t.get_window_extent(renderer)
        w = inv.transform((bb.x1, 0))[0] - inv.transform((bb.x0, 0))[0]
        x += w + 2 * pad + gap
    return x


def draw_chips(ax, x, y, string, accepted, renderer):
    inv = ax.transData.inverted()
    fill = "white" if accepted else PALETTE["red_1"]
    for tok in string:
        t = ax.text(x + 1.5, y, tok, fontsize=8.2, fontstyle="italic", va="baseline",
                    ha="left", bbox=dict(boxstyle="square,pad=0.22", fc=fill, ec="black", lw=0.5))
        bb = t.get_window_extent(renderer)
        x += inv.transform((bb.x1, 0))[0] - inv.transform((bb.x0, 0))[0] + 3.0 + 2.6
    mark, col = ("✓", PALETTE["blue_main"]) if accepted else ("✗", PALETTE["red_strong"])
    ax.text(x + 1.0, y, mark, fontsize=8.2, fontfamily="DejaVu Sans", color=col,
            va="baseline", ha="left", fontweight="bold")
    note = "gold" if accepted else "gold-rejected"
    ax.text(x + 9.0, y, note, fontsize=8.2, va="baseline", ha="left",
            color="black" if accepted else PALETTE["red_strong"])


def main():
    apply_style()
    gold_lang = language(GOLD)
    panels = []
    for letter, rep, ins in (("a", REPAIR_G, ("Mid", 0)), ("b", REPAIR_MAIN, ("Main", 1))):
        lang = language(rep)
        assert TARGET in lang, "both repairs must make the target derivable"
        p, r = precision_recall(lang, gold_lang)
        panels.append((letter, rep, ins, lang, p, r))

    W, H = COLUMN_W * 72, FIG_H * 72
    fig = plt.figure(figsize=(COLUMN_W, FIG_H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_axis_off()
    renderer = fig.canvas.get_renderer()
    ax.plot([W / 2, W / 2], [6, H - 6], color=PALETTE["neutral"], lw=0.6, gid="qa-skip")

    prov = {}
    for k, (letter, rep, ins, lang, p, r) in enumerate(panels):
        x0 = 4 + k * (W / 2)
        ax.text(x0, H - 4, f"({letter})", fontsize=8.2, fontweight="bold", va="top", ha="left")
        y = H - 21
        for row in rules_for(rep, ins):
            draw_tokens(ax, x0 + 3, y, row, renderer)
            y -= 12.0
        y -= 2.0
        ordered = sorted(lang, key=lambda s: (s != TARGET, s))
        for s in ordered:
            draw_chips(ax, x0 + 3, y, s, s in gold_lang, renderer)
            y -= 13.5
        ax.text(x0 + 3, y + 1.0, f"precision {fmt(p)},  recall {fmt(r)}", fontsize=8.2,
                va="baseline", ha="left")
        prov[f"panel_{letter}"] = {
            "repair": "insert crit into Mid" if letter == "a" else "insert crit into Main",
            "language": sorted(" ".join(s) for s in lang),
            "leaked": sorted(" ".join(s) for s in lang - gold_lang),
            "precision": float(p), "recall": float(r),
            "precision_fraction": fmt(p), "recall_fraction": fmt(r)}

    qa = run_qa(fig, NAME, COLUMN_W, 1.5)
    out = save(fig, NAME)
    return {"source": "schematic; leak gadget that survives target pruning: "
                      "S -> Main | Alt, Main -> a Mid b, Alt -> a b Mid, Mid -> crit (deleted)",
            "keys": "precision/recall computed in fig_gadget.py by enumerating languages",
            "gold_language": sorted(" ".join(s) for s in gold_lang),
            "values": prov, "qa": qa, "files": out}


if __name__ == "__main__":
    import json
    print(json.dumps(main(), indent=1))
