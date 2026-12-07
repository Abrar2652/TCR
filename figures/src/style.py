"""House style, export and QA shared by the figures.

Follows figures4papers
(figures4papers):
  * rcParams block: figure_MACL/plot_exp_sub.py::apply_plot_style
    (top/right spines off, frameless legend, axes linewidth), scaled from the
    demo's 16-24 pt poster sizes down to AAAI print sizes (7-8 pt);
  * palette: scientific-figure-making/references/api.md (PALETTE);
  * export: dpi=300 PNG as in every demo, plus a vector PDF
    (design-theory.md, section 2), with TrueType (Type 42) fonts.
Font: a Times-like serif, STIX General, replaces the
demos' Helvetica.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.text import Text  # noqa: E402
import numpy as np  # noqa: E402

SRC = Path(__file__).resolve().parent
FIG_DIR = SRC.parent
ROOT = SRC.parents[1]
RESULTS = ROOT / "results"

# AAAI two-column geometry (inches).
COLUMN_W = 3.3
TEXT_W = 7.0
MAX_H = 1.9

# scientific-figure-making/references/api.md PALETTE (+ the demo grays).
PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "blue_light": "#B7CAE2",  # figure_MACL MACL-curr
    "green_1": "#DDF3DE", "green_2": "#AADCA9", "green_3": "#8BCF8B",
    "red_1": "#F6CFCB", "red_2": "#E9A6A1", "red_strong": "#B64342",
    "neutral": "#CFCECE", "gray_mid": "#767676", "gray_dark": "#4D4D4D",
    "teal": "#42949E", "violet": "#9A4D8E",
}

TICK_PT = 8.2
LABEL_PT = 8.2
NOTE_PT = 8.2
EDGE_LW = 0.5


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": LABEL_PT,
        "axes.labelsize": LABEL_PT,
        "xtick.labelsize": TICK_PT,
        "ytick.labelsize": TICK_PT,
        "legend.fontsize": NOTE_PT,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.pad": 2.0,
        "ytick.major.pad": 2.0,
        "axes.labelpad": 2.5,
        "legend.frameon": False,
        "legend.handlelength": 1.8,
        "legend.borderaxespad": 0.3,
        "legend.borderpad": 0.2,
        "legend.labelspacing": 0.25,
        "legend.columnspacing": 1.0,
        "legend.handletextpad": 0.4,
        "lines.linewidth": 1.2,
        "lines.markersize": 3.6,
        "lines.markeredgewidth": EDGE_LW,
        "lines.markeredgecolor": "black",
        "patch.edgecolor": "black",
        "errorbar.capsize": 2.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 300,
    })


def panel_label(ax, letter: str, dx_pt: float = -26.0, dy_pt: float = 2.0):
    """'(a)'-style panel tag at the axes' top-left corner (not a title)."""
    from matplotlib.transforms import ScaledTranslation
    tr = ax.transAxes + ScaledTranslation(dx_pt / 72, dy_pt / 72, ax.figure.dpi_scale_trans)
    return ax.text(0, 1, f"({letter})", transform=tr, ha="left", va="bottom",
                   fontsize=LABEL_PT, fontweight="bold")


def dodged_x(series, x=None, tol=0.012, step=0.15):
    """Horizontal dodge applied ONLY to coincident points.

    series: list of y-arrays (one per curve, same length). Points of different
    curves whose y-values differ by less than `tol` at the same x are spread
    symmetrically by `step` x-units, so every marker stays visible while all
    other points sit exactly on their tick. Returns one x-array per curve.
    """
    ys = np.array(series, float)
    base = np.arange(ys.shape[1], dtype=float) if x is None else np.asarray(x, float)
    xs = np.tile(base, (ys.shape[0], 1))
    for j in range(ys.shape[1]):
        done = set()
        for i in range(ys.shape[0]):
            if i in done:
                continue
            grp = [k for k in range(ys.shape[0])
                   if k not in done and abs(ys[k, j] - ys[i, j]) < tol]
            done.update(grp)
            if len(grp) > 1:
                offs = (np.arange(len(grp)) - (len(grp) - 1) / 2) * step
                for k, o in zip(grp, offs):
                    xs[k, j] += o
    return xs


# --------------------------------------------------------------------------- QA

def _visible_texts(fig):
    out = []
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        if t.axes is not None and not t.axes.get_visible():
            continue
        out.append(t)
    return out


def _data_artists(fig):
    """Line2D / LineCollection / Rectangle artists that carry data (not decoration)."""
    lines, rects = [], []
    for ax in fig.axes:
        for ln in ax.get_lines():
            if ln.get_visible() and ln.get_gid() != "qa-skip":
                lines.append(ln)
        for coll in ax.collections:
            if isinstance(coll, LineCollection) and coll.get_visible() and coll.get_gid() != "qa-skip":
                lines.append(coll)
        for p in ax.patches:
            if isinstance(p, Rectangle) and p.get_visible() and p.get_gid() != "qa-skip":
                rects.append(p)
    return lines, rects


def _segments_display(artist):
    if isinstance(artist, Line2D):
        xy = artist.get_transform().transform(np.column_stack(artist.get_data()).astype(float))
        if artist.get_linestyle() in ("None", "", " ", "none"):
            return [], xy  # markers only
        return [xy], xy if artist.get_marker() not in (None, "", "None", " ") else np.empty((0, 2))
    segs = [artist.get_transform().transform(np.asarray(s, float)) for s in artist.get_segments()]
    return segs, np.empty((0, 2))


def _bbox_hits_polyline(bb, poly, n=40):
    for p, q in zip(poly[:-1], poly[1:]):
        ts = np.linspace(0, 1, n)[:, None]
        pts = p + ts * (q - p)
        inside = ((pts[:, 0] > bb.x0) & (pts[:, 0] < bb.x1)
                  & (pts[:, 1] > bb.y0) & (pts[:, 1] < bb.y1))
        if inside.any():
            return True
    return False


def run_qa(fig, name: str, max_w: float, max_h: float, exempt_pairs=()) -> dict:
    """Mechanical checks of the user's figure rules; raises on any failure."""
    problems = []
    w, h = fig.get_size_inches()
    if w > max_w + 1e-6 or h > max_h + 1e-6:
        problems.append(f"size {w:.2f}x{h:.2f} in exceeds {max_w}x{max_h}")
    # 1) no titles
    if getattr(fig, "_suptitle", None) is not None and fig._suptitle.get_text():
        problems.append("suptitle present")
    for ax in fig.axes:
        for loc in ("left", "center", "right"):
            if ax.get_title(loc=loc):
                problems.append(f"axes title '{ax.get_title(loc=loc)}'")
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    fb = fig.bbox
    texts = _visible_texts(fig)
    boxes = [t.get_window_extent(r) for t in texts]
    # 2) font sizes and in-canvas
    for t, bb in zip(texts, boxes):
        if t.get_fontsize() < 6.0:
            problems.append(f"text '{t.get_text()}' is {t.get_fontsize()} pt")
        if bb.x0 < fb.x0 - 0.5 or bb.y0 < fb.y0 - 0.5 or bb.x1 > fb.x1 + 0.5 or bb.y1 > fb.y1 + 0.5:
            problems.append(f"text '{t.get_text()}' leaves the canvas")
    # 3) text-text overlap
    exempt = {frozenset(p) for p in exempt_pairs}
    for (t1, b1), (t2, b2) in itertools.combinations(zip(texts, boxes), 2):
        if frozenset((t1.get_text(), t2.get_text())) in exempt:
            continue
        ov_w = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
        ov_h = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
        if ov_w > 0.5 and ov_h > 0.5:
            problems.append(f"text overlap: '{t1.get_text()}' / '{t2.get_text()}'")
    # 4) legends and free-standing annotations must not sit on data
    lines, rects = _data_artists(fig)
    guarded = []
    for ax in fig.axes:
        leg = ax.get_legend()
        if leg is not None:
            guarded.append(("legend", leg.get_window_extent(r), ax))
        for t in ax.texts:
            if t.get_visible() and t.get_text().strip() and t.get_gid() != "qa-free":
                guarded.append((f"text '{t.get_text()}'", t.get_window_extent(r), ax))
    for label, bb, ax in guarded:
        bb = bb.expanded(1.0, 1.0)
        for art in lines:
            if art.axes is not ax:
                continue
            segs, marks = _segments_display(art)
            if any(_bbox_hits_polyline(bb, s) for s in segs if len(s) > 1):
                problems.append(f"{label} crosses line '{art.get_label()}'")
            elif len(marks) and (((marks[:, 0] > bb.x0) & (marks[:, 0] < bb.x1)
                                  & (marks[:, 1] > bb.y0) & (marks[:, 1] < bb.y1)).any()):
                problems.append(f"{label} covers a marker of '{art.get_label()}'")
        for p in rects:
            if p.axes is not ax:
                continue
            pb = p.get_window_extent(r)
            if min(pb.x1, bb.x1) - max(pb.x0, bb.x0) > 0.5 and min(pb.y1, bb.y1) - max(pb.y0, bb.y0) > 0.5:
                problems.append(f"{label} overlaps a bar")
    # 5) black edges on bars, patches and markers
    black = to_rgba("black")
    for p in rects:
        if p.get_height() == 0 and p.get_width() == 0:
            continue
        if to_rgba(p.get_edgecolor())[:3] != black[:3] or p.get_linewidth() <= 0:
            problems.append("bar/patch without black edge")
    for art in lines:
        if isinstance(art, Line2D) and art.get_marker() not in (None, "", "None", " "):
            if to_rgba(art.get_markeredgecolor())[:3] != black[:3]:
                problems.append(f"marker of '{art.get_label()}' lacks a black edge")
    for ax in fig.axes:
        leg = ax.get_legend()
        if leg is None:
            continue
        for hnd in leg.legend_handles:
            if isinstance(hnd, Rectangle) and to_rgba(hnd.get_edgecolor())[:3] != black[:3]:
                problems.append("legend patch without black edge")
            if isinstance(hnd, Line2D) and hnd.get_marker() not in (None, "", "None", " "):
                if to_rgba(hnd.get_markeredgecolor())[:3] != black[:3]:
                    problems.append("legend marker without black edge")
    report = {"figure": name, "size_in": [round(w, 3), round(h, 3)],
              "n_texts": len(texts), "problems": problems}
    if problems:
        raise SystemExit(f"[QA FAIL] {name}:\n  " + "\n  ".join(problems))
    return report


def save(fig, name: str) -> dict:
    """Vector PDF + 300-dpi PNG at the exact requested size; verify both."""
    pdf = FIG_DIR / f"{name}.pdf"
    png = FIG_DIR / f"{name}.png"
    fig.savefig(pdf)
    fig.savefig(png, dpi=300)
    w, h = fig.get_size_inches()
    plt.close(fig)
    from PIL import Image
    with Image.open(png) as im:
        px = im.size
        dpi = im.info.get("dpi", (0, 0))
    ok_png = abs(px[0] - round(w * 300)) <= 1 and abs(px[1] - round(h * 300)) <= 1 and round(dpi[0]) == 300
    raw = pdf.read_bytes()
    no_type3 = b"/Type3" not in raw
    if not (ok_png and no_type3):
        raise SystemExit(f"[QA FAIL] {name}: png {px} @ {dpi} dpi, Type3 fonts: {not no_type3}")
    return {"pdf": pdf.name, "png": png.name, "png_px": list(px), "png_dpi": 300,
            "pdf_type3_fonts": False}


def dump_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, sort_keys=False) + "\n")
