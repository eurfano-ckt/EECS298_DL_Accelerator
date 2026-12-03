"""Figures for the EECS 298 paper (dataflow/paper). Vector PDFs in ../, PNG previews in ./preview/.

    python dataflow/paper/figures/src/make_figures.py

Every number is either read from the repo's result files or copied from the Vitis csynth reports
(dataflow/results/df_v1/, dataflow/results/df_v2/, results/v0_baseline_float/); sources are noted inline.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
PREV = HERE / "preview"
PREV.mkdir(exist_ok=True)
REPO = HERE.parents[3]
QRES = REPO / "dataflow" / "quant" / "results"

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 7,
    "axes.linewidth": 0.6, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.3, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
})

# palette (muted, matching the reference figures)
INK = "#1F2430"
GRAY = "#6B7280"
LINE = "#B9BFC9"
BLUE, BLUE_L, BLUE_XL = "#6F8FCB", "#AFC3E6", "#DCE5F4"
ORNG, ORNG_L, ORNG_XL = "#E07B39", "#F2B98C", "#FBE5D0"
GREEN_XL, GRAY_XL, PURP_XL = "#E3EBDF", "#E8EAEE", "#E9E5F2"
RED = "#C0392B"

# ---- data -----------------------------------------------------------------------------------------
LAYERS = ["conv0", "s1.c1", "s1.c2", "s2.c1", "s2.c2", "s2.sc", "s3.c1", "s3.c2", "s3.sc"]
# per-layer interval (cycles/image) from the per-module csynth reports. csynth gives a min-max range
# from the READ_ROWS tripcount guess; the true value is the min for stride-1 and the max for stride-2 layers.
CYC_F = [223491, 371971, 370947, 328577, 321158, 169574, 162369, 305414, 149302]    # Dataflow, float
CYC_Q = [210179, 216323, 216323, 180865, 172678, 168294, 162049, 157958, 148982]    # Dataflow + mixed precision
II2 = {1, 2, 3, 4, 7}                                                                # MAC loop II=2 in the float run
# whole-design utilization (csynth totals; K26: 117,120 LUT, 234,240 FF, 1,248 DSP, 288 BRAM_18K)
CAP = {"LUT": 117120, "FF": 234240, "DSP": 1248, "BRAM": 288}
DES = {"Baseline": {"LUT": 4398, "FF": 3158, "DSP": 12, "BRAM": 234},
       "Dataflow": {"LUT": 60955, "FF": 67071, "DSP": 256, "BRAM": 352},
       "Dataflow + MP": {"LUT": 39679, "FF": 34314, "DSP": 53, "BRAM": 100}}
W_BITS = [8, 6, 6, 6, 6, 8, 8, 4, 8, 8]   # final mixed config, weights (conv0 .. s3.sc, fc)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.01)
    fig.savefig(PREV / f"{name}.png", bbox_inches="tight", pad_inches=0.01, dpi=200)
    plt.close(fig)


# ---- drawing helpers (inch coordinates) -------------------------------------------------------------
def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


def panel(ax, x, y, w, h, title, head, hh=0.27, fs=8.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                fc="#FAFAFB", ec=LINE, lw=0.8))
    ax.add_patch(FancyBboxPatch((x + 0.012, y + h - hh), w - 0.024, hh - 0.012,
                                boxstyle="round,pad=0,rounding_size=0.05", fc=head, ec="none"))
    ax.text(x + w / 2, y + h - hh / 2 - 0.005, title, ha="center", va="center", fontsize=fs,
            fontweight="bold", color=INK)


def box(ax, x, y, w, h, text="", fc=BLUE_XL, ec=None, fs=6.5, tc=INK, bold=False, r=0.03, lw=0.6, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec or fc, lw=lw, **kw))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
                fontweight="bold" if bold else "normal", linespacing=1.05)


def arrow(ax, x1, y1, x2, y2, color=GRAY, lw=0.8, ms=5, ls="-", cs="arc3"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=f"-|>,head_length={ms * 0.11:.3f},head_width={ms * 0.065:.3f}",
                                 mutation_scale=10, color=color, lw=lw, linestyle=ls, connectionstyle=cs,
                                 shrinkA=0, shrinkB=0))


def txt(ax, x, y, s, fs=6.5, **kw):
    kw.setdefault("ha", "center"); kw.setdefault("va", "center"); kw.setdefault("color", INK)
    ax.text(x, y, s, fontsize=fs, **kw)


# =====================================================================================================
# Figure 1: framework overview
def fig_framework():
    W, H = 7.0, 2.05
    fig, ax = canvas(W, H)
    y0, ph = 0.04, 1.97
    P = [(0.03, 1.05), (1.20, 1.28), (2.60, 1.86), (4.58, 1.40), (6.10, 0.87)]

    # (A) model
    x, w = P[0]
    panel(ax, x, y0, w, ph, "ResNet-8", GRAY_XL)
    items = [("Input 3×32×32", GRAY_XL), ("conv0, 16 ch", BLUE_XL), ("Stack 1, 16 ch", BLUE_L),
             ("Stack 2, 32 ch", BLUE_L), ("Stack 3, 64 ch", BLUE_L), ("Pool + FC → 10", BLUE_XL)]
    bw, bh, gap = 0.80, 0.16, 0.07
    ytop = y0 + ph - 0.50
    for i, (t, c) in enumerate(items):
        yy = ytop - i * (bh + gap)
        box(ax, x + (w - bw) / 2 - 0.05, yy, bw, bh, t, fc=c, fs=6.2)
        if i < len(items) - 1:
            arrow(ax, x + w / 2 - 0.05, yy - 0.005, x + w / 2 - 0.05, yy - gap + 0.008, ms=3.5, lw=0.6)
        if 2 <= i <= 4:  # residual shortcut around each stack
            xs = x + (w - bw) / 2 - 0.05 + bw
            ax.add_patch(FancyArrowPatch((xs, yy + bh * 0.85), (xs, yy + bh * 0.15),
                         arrowstyle="-|>,head_length=0.12,head_width=0.06", color=ORNG, lw=0.6,
                         connectionstyle="arc3,rad=-1.1", shrinkA=0, shrinkB=0))
    txt(ax, x + w / 2, y0 + 0.20, "77,706 parameters\n12.5 M MACs / image", fs=5.8, color=GRAY)

    # (B) baseline
    x, w = P[1]
    panel(ax, x, y0, w, ph, "1. Baseline", BLUE_XL)
    txt(ax, x + w / 2, y0 + ph - 0.40, "one shared engine, 32-bit float", fs=6.2, style="italic", color=GRAY)
    box(ax, x + 0.10, y0 + 1.07, 0.52, 0.30, "weight\nROM", fc=BLUE_L, fs=6.2)
    box(ax, x + 0.10, y0 + 0.66, 0.52, 0.30, "3 feature\nbuffers", fc=BLUE_L, fs=6.2)
    cx1, cx2, cy = x + 0.80, x + 1.08, y0 + 0.97
    ax.add_patch(Circle((cx1, cy), 0.10, fc=ORNG_L, ec=ORNG, lw=0.6)); txt(ax, cx1, cy, "×", fs=8)
    ax.add_patch(Circle((cx2, cy), 0.10, fc=ORNG_L, ec=ORNG, lw=0.6)); txt(ax, cx2, cy, "+", fs=8)
    arrow(ax, x + 0.62, y0 + 1.22, cx1 - 0.09, cy + 0.05, lw=0.6, ms=3.5)
    arrow(ax, x + 0.62, y0 + 0.81, cx1 - 0.09, cy - 0.05, lw=0.6, ms=3.5)
    arrow(ax, cx1 + 0.10, cy, cx2 - 0.10, cy, lw=0.6, ms=3.5)
    ax.add_patch(FancyArrowPatch((cx2 + 0.07, cy - 0.07), (cx2 - 0.07, cy - 0.07),
                 arrowstyle="-|>,head_length=0.12,head_width=0.06", color=ORNG, lw=0.6,
                 connectionstyle="arc3,rad=-1.6", shrinkA=0, shrinkB=0))
    txt(ax, x + w / 2, y0 + 0.36, "one multiply-add at a time,\nlayer after layer", fs=6.2)

    # (C) dataflow
    x, w = P[2]
    panel(ax, x, y0, w, ph, "2. Layer-pipelined dataflow", ORNG_XL)
    txt(ax, x + w / 2, y0 + ph - 0.40, "one engine per layer, connected by FIFOs", fs=6.2, style="italic", color=GRAY)
    names = ["c0", "S1", "S2", "S3", "FC"]
    nb, sp = 0.24, 0.355
    xs0 = x + (w - (4 * sp + nb)) / 2
    yr = y0 + 1.22
    for i, n in enumerate(names):
        box(ax, xs0 + i * sp, yr, nb, 0.22, n, fc=ORNG_L if n.startswith("S") else BLUE_XL, fs=6.3)
        if i < 4:
            fx = xs0 + i * sp + nb
            for k in range(3):  # FIFO glyph
                ax.add_patch(Rectangle((fx + 0.022 + k * 0.022, yr + 0.07), 0.016, 0.08, fc=GRAY, ec="none"))
            arrow(ax, fx + 0.088, yr + 0.11, fx + sp - nb, yr + 0.11, lw=0.6, ms=3.2)
    # three techniques
    ty = y0 + 0.50
    cw = (w - 0.12) / 3
    for k, lab in enumerate(["3-row\nline buffer", "SIMD × PE\nmultipliers", "pipelined\nMAC loop"]):
        cx = x + 0.06 + k * cw + cw / 2
        if k == 0:
            for r in range(5):
                for c in range(6):
                    fc = ORNG_L if 1 <= r <= 3 else "white"
                    ax.add_patch(Rectangle((cx - 0.18 + c * 0.06, ty + 0.04 + (4 - r) * 0.06), 0.06, 0.06,
                                           fc=fc, ec=LINE, lw=0.35))
        elif k == 1:
            for r in range(3):
                for c in range(4):
                    ax.add_patch(Circle((cx - 0.15 + c * 0.1, ty + 0.10 + r * 0.09), 0.033, fc=ORNG_L, ec=ORNG, lw=0.4))
        else:
            for r in range(4):
                for s, c in enumerate([BLUE_L, ORNG_L, ORNG]):
                    ax.add_patch(Rectangle((cx - 0.20 + (r + s) * 0.065, ty + 0.25 - r * 0.07), 0.06, 0.055,
                                           fc=c, ec="none"))
        txt(ax, cx, ty - 0.13, lab, fs=5.9)

    # (D) mixed precision
    x, w = P[3]
    panel(ax, x, y0, w, ph, "3. Mixed precision", GREEN_XL)
    txt(ax, x + w / 2, y0 + ph - 0.40, "4–8-bit integers, chosen per layer", fs=6.2, style="italic", color=GRAY)
    bx0, by0, bwid = x + 0.14, y0 + 0.78, 0.098
    for i, b in enumerate(W_BITS):
        hgt = b / 8 * 0.48
        c = BLUE if b == 8 else (BLUE_L if b == 6 else ORNG)
        ax.add_patch(Rectangle((bx0 + i * (bwid + 0.022), by0), bwid, hgt, fc=c, ec="none"))
        txt(ax, bx0 + i * (bwid + 0.022) + bwid / 2, by0 + hgt + 0.045, str(b), fs=5.6)
    ax.plot([bx0 - 0.02, bx0 + 10 * (bwid + 0.022)], [by0, by0], color=GRAY, lw=0.5)
    txt(ax, x + w / 2, by0 - 0.07, "weight bits: conv0 … FC", fs=5.7, color=GRAY)
    txt(ax, x + w / 2, y0 + 0.36, "greedy search: fewest bits\nwithin 1 point of float accuracy", fs=6.2)

    # (E) target
    x, w = P[4]
    panel(ax, x, y0, w, ph, "Vitis HLS", PURP_XL)
    cxx, cyy, s = x + w / 2, y0 + 1.12, 0.36
    ax.add_patch(Rectangle((cxx - s / 2, cyy - s / 2), s, s, fc="#4B5563", ec="none"))
    for k in range(5):
        o = -s / 2 + 0.05 + k * (s - 0.1) / 4
        for (dx, dy, ww, hh) in [(o, s / 2, 0.025, 0.05), (o, -s / 2 - 0.05, 0.025, 0.05),
                                 (s / 2, o, 0.05, 0.025), (-s / 2 - 0.05, o, 0.05, 0.025)]:
            ax.add_patch(Rectangle((cxx + dx - (0.0125 if hh > ww else 0), cyy + dy - (0.0125 if ww > hh else 0)),
                                   ww, hh, fc="#4B5563", ec="none"))
    txt(ax, cxx, cyy, "K26", fs=6.5, color="white", fontweight="bold")
    txt(ax, x + w / 2, y0 + 0.55, "Kria KR260\nxck26, 100 MHz\n288 BRAM18K\n1,248 DSP", fs=6.0, linespacing=1.15)
    txt(ax, x + w / 2, y0 + ph - 0.40, "2023.2", fs=6.2, style="italic", color=GRAY)

    for (xa, wa), (xb, _) in zip(P[:-1], P[1:]):
        arrow(ax, xa + wa + 0.005, y0 + ph / 2, xb - 0.005, y0 + ph / 2, color=INK, lw=1.0, ms=5)
    save(fig, "fig_framework")


# =====================================================================================================
# Figure 2: (a) process network, (b) conv engine
def fig_architecture():
    W, H = 7.0, 2.62
    fig, ax = canvas(W, H)
    # ---- (a) process network
    ya = 1.56
    txt(ax, 0.02, H - 0.08, "(a) Layer pipeline: one hardware process per layer, connected by FIFOs (18 processes)", fs=7.2, ha="left", fontweight="bold")
    bh = 0.24
    x = 0.04
    def node(xx, w, t, fc):
        box(ax, xx, ya + 0.34, w, bh, t, fc=fc, fs=6.2)
        return xx + w
    def link(xa, xb, y=ya + 0.34 + bh / 2):
        for k in range(2):
            ax.add_patch(Rectangle((xa + 0.02 + k * 0.02, y - 0.035), 0.013, 0.07, fc=GRAY, ec="none"))
        arrow(ax, xa + 0.065, y, xb, y, lw=0.6, ms=3.0)
    xe = node(x, 0.36, "load", GRAY_XL); x = xe + 0.12; link(xe, x)
    xe = node(x, 0.44, "conv0\n3×1", BLUE_XL)
    stack_specs = [("Stack 1 · 16×32×32", ["8×2", "8×2"], None, "skip FIFO ≥ 1,535"),
                   ("Stack 2 · 32×16×16", ["2×4", "4×4"], "1×1", "skip FIFO ≥ 1,024"),
                   ("Stack 3 · 64×8×8", ["1×8", "2×8"], "1×1", "skip FIFO ≥ 1,024")]
    ymain = ya + 0.34 + bh / 2
    yskip = ya + 0.06
    for title, lanes, short, fifo in stack_specs:
        xs = xe + 0.10
        sw = 1.64
        ax.add_patch(FancyBboxPatch((xs, ya - 0.06), sw, 0.82, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc=ORNG_XL, ec="none", zorder=0))
        txt(ax, xs + sw / 2, ya + 0.69, title, fs=6.1, color=GRAY)
        arrow(ax, xe, ymain, xs + 0.07, ymain, lw=0.6, ms=3.0)
        ax.add_patch(Circle((xs + 0.09, ymain), 0.025, fc=INK, ec="none"))       # fork (dup)
        c1x = xs + 0.18
        node(c1x, 0.40, f"3×3\n{lanes[0]}", ORNG_L)
        link(c1x + 0.40, c1x + 0.50)
        node(c1x + 0.50, 0.40, f"3×3\n{lanes[1]}", ORNG_L)
        addx = c1x + 1.20
        arrow(ax, c1x + 0.90, ymain, addx - 0.06, ymain, lw=0.6, ms=3.0)
        ax.add_patch(Circle((addx, ymain), 0.06, fc="white", ec=INK, lw=0.6)); txt(ax, addx, ymain, "+", fs=7)
        # skip path
        ax.plot([xs + 0.09, xs + 0.09], [ymain, yskip + 0.09], color=GRAY, lw=0.6)
        sx = c1x
        if short:
            box(ax, sx, yskip, 0.30, 0.18, short, fc=ORNG_L, fs=6.0)
            arrow(ax, xs + 0.09, yskip + 0.09, sx, yskip + 0.09, lw=0.6, ms=3.0)
            sx += 0.36
        else:
            arrow(ax, xs + 0.09, yskip + 0.09, sx, yskip + 0.09, lw=0.6, ms=3.0)
        nq = 7 if short else 10
        for k in range(nq):
            ax.add_patch(Rectangle((sx + k * 0.05, yskip + 0.035), 0.038, 0.11, fc=GRAY, ec="none"))
        txt(ax, sx + nq * 0.05 / 2, yskip - 0.06, fifo, fs=5.6, color=GRAY)
        ax.plot([sx + nq * 0.05 + 0.02, addx], [yskip + 0.09, yskip + 0.09], color=GRAY, lw=0.6)
        arrow(ax, addx, yskip + 0.09, addx, ymain - 0.06, lw=0.6, ms=3.0)
        xe = addx + 0.06
    x = xe + 0.10; link(xe, x)
    xe = node(x, 0.46, "pool\n+ FC", BLUE_XL); x = xe + 0.10; link(xe, x)
    node(x, 0.36, "store", GRAY_XL)
    txt(ax, 0.04, ya + 0.04, "lanes: SIMD × PE", fs=5.8, ha="left", color=GRAY)

    ax.plot([0.02, W - 0.02], [1.43, 1.43], color=LINE, lw=0.5)

    # ---- (b) conv engine (full width)
    txt(ax, 0.02, 1.33, "(b) Convolution engine (one per layer)", fs=7.2, ha="left", fontweight="bold")
    yc = 0.62                       # centre line of the datapath
    # line buffer
    for r in range(3):
        for c in range(9):
            ax.add_patch(Rectangle((0.22 + c * 0.10, yc - 0.20 + r * 0.13), 0.10, 0.13,
                                   fc=ORNG_L if 3 <= c <= 5 else "white", ec=LINE, lw=0.4))
    txt(ax, 0.67, yc - 0.36, "line buffer: last K rows\n(K × W × C$_{in}$)", fs=6.1)
    arrow(ax, 1.17, yc, 1.55, yc, lw=0.7, ms=3.5)
    txt(ax, 1.36, yc + 0.10, "SIMD inputs", fs=5.9, color=GRAY)
    # multipliers, adder trees, accumulators
    gx, rows_y = 1.72, [yc + 0.22, yc, yc - 0.22]
    for y in rows_y:
        for c in range(4):
            ax.add_patch(Circle((gx + c * 0.22, y), 0.075, fc=ORNG_L, ec=ORNG, lw=0.5))
            txt(ax, gx + c * 0.22, y, "×", fs=6.5)
        arrow(ax, gx + 3 * 0.22 + 0.085, y, 2.66, y, lw=0.5, ms=3)
        box(ax, 2.67, y - 0.085, 0.26, 0.17, "Σ", fc=ORNG_XL, ec=ORNG, fs=7)
        arrow(ax, 2.93, y, 3.12, y, lw=0.5, ms=3)
        for k in range(4):
            ax.add_patch(Rectangle((3.13 + k * 0.08, y - 0.075), 0.075, 0.15, fc=BLUE_XL, ec=BLUE, lw=0.4))
    # weight ROM (packed words), one bank per PE
    box(ax, 1.45, yc + 0.40, 1.30, 0.22, "weight ROM, one bank per PE", fc=BLUE_L, fs=6.2)
    arrow(ax, 2.05, yc + 0.40, 2.05, rows_y[0] + 0.085, lw=0.6, ms=3)
    for k in range(6):
        ax.add_patch(Rectangle((2.86 + k * 0.055, yc + 0.43), 0.055, 0.16, fc=BLUE if k % 2 else BLUE_L, ec="white", lw=0.4))
    txt(ax, 3.22, yc + 0.51, "packed word", fs=5.8, color=GRAY, ha="left")
    txt(ax, gx + 0.33, yc - 0.40, "SIMD × PE multipliers", fs=6.1)
    txt(ax, 2.80, yc - 0.40, "adder trees", fs=6.1)
    txt(ax, 3.28, yc - 0.40, "  accumulators", fs=6.1, ha="left")
    # requantize and output
    arrow(ax, 3.46, yc, 3.75, yc, lw=0.6, ms=3)
    box(ax, 3.76, yc - 0.21, 0.92, 0.42, "round, saturate,\nReLU", fc=GREEN_XL, ec="#7FA36E", fs=6.2)
    arrow(ax, 4.68, yc, 4.98, yc, lw=0.6, ms=3)
    txt(ax, 5.00, yc, "output\nstream", fs=6.1, ha="left")
    # key facts
    box(ax, 5.62, yc - 0.30, 1.33, 0.60, "", fc=GRAY_XL, r=0.04)
    facts = ["SIMD × PE multiply-adds", "per clock cycle", "",
             "loop order: kernel pos. →", "input group → output", "group (innermost)"]
    for i, t in enumerate(facts):
        txt(ax, 5.70, yc + 0.21 - i * 0.085, t, fs=5.8, ha="left")
    save(fig, "fig_architecture")


# =====================================================================================================
# Figure: ResNet-8 architecture with parameters and MACs per stage (BN folded; counts checked to sum to
# 77,706 parameters and 12,501,632 MACs)
def fig_resnet():
    W, H = 7.0, 1.62
    fig, ax = canvas(W, H)
    yc = 0.98                                   # main data path
    ysk = 1.40                                  # skip path
    SLATE = "#3B4656"

    def prism(x, h, t, col):                    # feature map: front face t wide, h tall, with depth
        d = 0.07
        y0 = yc - h / 2
        ax.add_patch(Rectangle((x, y0), t, h, fc=col, ec="white", lw=0.4, zorder=3))
        ax.add_patch(plt.Polygon([(x, y0 + h), (x + d, y0 + h + d * 0.8), (x + t + d, y0 + h + d * 0.8), (x + t, y0 + h)],
                                 fc=col, ec="white", lw=0.4, alpha=0.75, zorder=3))
        ax.add_patch(plt.Polygon([(x + t, y0), (x + t + d, y0 + d * 0.8), (x + t + d, y0 + h + d * 0.8), (x + t, y0 + h)],
                                 fc=col, ec="white", lw=0.4, alpha=0.55, zorder=3))
        return x + t + d

    def conv(x, label, h=0.42, w=0.15):
        box(ax, x, yc - h / 2, w, h, "", fc=SLATE, r=0.02)
        ax.text(x + w / 2, yc, label, rotation=90, ha="center", va="center", fontsize=5.8, color="white")
        return x + w

    def stats(xm, name, p, m):
        txt(ax, xm, 0.33, name, fs=6.5, fontweight="bold")
        txt(ax, xm, 0.14, f"{p} params\n{m} MACs", fs=5.9, color=GRAY, linespacing=1.15)

    box(ax, 0.03, yc - 0.21, 0.52, 0.42, "Image\n3×32×32", fc=GRAY_XL, fs=6.4, bold=True)
    arrow(ax, 0.56, yc, 0.68, yc, ms=4.5)
    xe = conv(0.69, "3×3 conv")
    arrow(ax, xe, yc, xe + 0.08, yc, ms=4)
    xe = prism(xe + 0.09, 0.62, 0.05, BLUE_L)
    txt(ax, 0.92, yc - 0.44, "16×32×32", fs=5.8)
    stats(0.92, "conv0", "448", "0.44 M")

    specs = [("Stack 1", "16×32×32", 0.62, 0.05, BLUE_L, ("3×3 conv", "3×3 conv"), False, "4,640", "4.72 M"),
             ("Stack 2", "32×16×16", 0.44, 0.09, BLUE, ("3×3 /2", "3×3 conv"), True, "14,432", "3.67 M"),
             ("Stack 3", "64×8×8", 0.30, 0.15, "#3F5A99", ("3×3 /2", "3×3 conv"), True, "57,536", "3.67 M")]
    for name, dims, h, t, col, labs, short, p, m in specs:
        xs = xe + 0.12
        sw = 1.30
        ax.add_patch(FancyBboxPatch((xs, 0.45), sw, 1.12, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc="#F4F5F8", ec="none", zorder=0))
        arrow(ax, xe, yc, xs + 0.10, yc, ms=4)
        fork = xs + 0.10
        ax.add_patch(Circle((fork, yc), 0.022, fc=INK, ec="none", zorder=4))
        arrow(ax, fork, yc, fork + 0.10, yc, ms=4)
        x1 = conv(fork + 0.11, labs[0])
        arrow(ax, x1, yc, x1 + 0.10, yc, ms=4)
        x2 = conv(x1 + 0.11, labs[1])
        addx = x2 + 0.22
        arrow(ax, x2, yc, addx - 0.065, yc, ms=4)
        ax.add_patch(Circle((addx, yc), 0.065, fc="white", ec=INK, lw=0.7, zorder=4)); txt(ax, addx, yc - 0.005, "+", fs=7.5, zorder=5)
        # skip path above
        ax.plot([fork, fork], [yc, ysk], color=ORNG, lw=0.8, zorder=0.5)
        if short:
            bx = (fork + addx) / 2 - 0.25
            ax.plot([fork, bx], [ysk, ysk], color=ORNG, lw=0.8, zorder=0.5)
            box(ax, bx, ysk - 0.08, 0.50, 0.16, "1×1 conv /2", fc="white", ec=ORNG, fs=5.6)
            ax.plot([bx + 0.50, addx], [ysk, ysk], color=ORNG, lw=0.8, zorder=0.5)
        else:
            ax.plot([fork, addx], [ysk, ysk], color=ORNG, lw=0.8, zorder=0.5)
            txt(ax, (fork + addx) / 2, ysk + 0.07, "identity", fs=5.6, color=ORNG)
        arrow(ax, addx, ysk, addx, yc + 0.065, color=ORNG, lw=0.8, ms=4)
        arrow(ax, addx + 0.065, yc, addx + 0.14, yc, ms=4)
        xe = prism(addx + 0.15, h, t, col)
        txt(ax, addx + 0.15 + (t + 0.07) / 2, yc - h / 2 - 0.10, dims, fs=5.8)
        stats(xs + sw / 2, name, p, m)
        xe = max(xe, xs + sw - 0.04)
    arrow(ax, xe, yc, xe + 0.14, yc, ms=4.5)
    box(ax, xe + 0.15, yc - 0.21, 0.60, 0.42, "Pool\n+ FC", fc=SLATE, tc="white", fs=6.5, bold=True)
    stats(xe + 0.45, "Pool + FC", "650", "640")
    arrow(ax, xe + 0.76, yc, xe + 0.88, yc, ms=4.5)
    box(ax, xe + 0.89, yc - 0.21, 0.50, 0.42, "10\nclasses", fc=GRAY_XL, fs=6.4, bold=True)
    print("resnet figure right edge:", round(xe + 1.39, 2))
    save(fig, "fig_resnet")


# =====================================================================================================
# Figure 3: quantization study
def fig_quant():
    e1 = json.load(open(QRES / "e1_uniform.json"))
    e2 = json.load(open(QRES / "e2_sensitivity.json"))
    def get(kind, b, cal):  # outlier clipping (p99.99) was only run at low widths; fall back to max range
        rows = [r["acc"] for r in e1["rows"] if r["kind"] == kind and r["bits"] == b and r["calib"] == cal]
        return rows[0] if rows else get(kind, b, "max")
    bits = [16, 12, 10, 8, 7, 6, 5, 4, 3]
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.35, 1.42), gridspec_kw={"wspace": 0.42})
    xs = range(len(bits))
    a.plot(xs, [100 * get("WA", k, "max") for k in bits], "-o", color=ORNG, ms=2.6, lw=1.1, label="weights + act.")
    a.plot(xs, [100 * get("W", k, "max") for k in bits], "-s", color=BLUE, ms=2.4, lw=1.0, label="weights only")
    a.plot(xs, [100 * get("A", k, "p99.99") for k in bits], "-^", color=GRAY, ms=2.6, lw=1.0, label="act. only")
    a.axhline(100 * e1["float_acc"], color=INK, lw=0.5, ls=":")
    a.text(8.2, 100 * e1["float_acc"] + 2.5, "float", fontsize=5.8, ha="right")
    a.set_xticks(list(xs)); a.set_xticklabels([str(k) for k in bits])
    a.set_xlabel("bits (same in every layer)"); a.set_ylabel("accuracy (%)")
    a.set_ylim(0, 95); a.legend(frameon=False, loc="lower left", handlelength=1.6, borderaxespad=0.2)
    a.set_title("(a) uniform width", fontsize=7, pad=2)
    N = {"conv0": 432, "s1_conv1": 2304, "s1_conv2": 2304, "s2_conv1": 4608, "s2_conv2": 9216, "s2_short": 512,
         "s3_conv1": 18432, "s3_conv2": 36864, "s3_short": 2048, "fc": 640}
    tot = sum(N.values())
    short = {"conv0": "conv0", "s1_conv1": "s1.c1", "s1_conv2": "s1.c2", "s2_conv1": "s2.c1", "s2_conv2": "s2.c2",
             "s2_short": "s2.sc", "s3_conv1": "s3.c1", "s3_conv2": "s3.c2", "s3_short": "s3.sc", "fc": "FC"}
    for r in e2["rows"]:
        if r["kind"] != "w":
            continue
        n = r["name"]; sx = 100 * N[n] / tot; dy = -100 * r["delta"]["4"]
        hi = n in ("conv0", "s3_conv2", "s1_conv1")
        b.scatter(sx, dy, s=11 if hi else 7, color=ORNG if hi else BLUE, zorder=3, lw=0)
        if hi:
            off = {"conv0": (3, -2), "s3_conv2": (-26, 5), "s1_conv1": (3, 1)}[n]
            b.annotate(short[n], (sx, dy), xytext=off, textcoords="offset points", fontsize=6)
    b.set_xlabel("share of all weights (%)"); b.set_ylabel("acc. drop at 4-bit (pts)")
    b.set_xlim(-2, 52); b.set_ylim(-3, 60)
    b.set_title("(b) one layer at 4-bit weights", fontsize=7, pad=2)
    for s in (a, b):
        s.spines[["top", "right"]].set_visible(False)
    save(fig, "fig_quant")


# =====================================================================================================
# Figure 4: utilization of the K26
def fig_util():
    res = ["LUT", "FF", "DSP", "BRAM"]
    names = list(DES)
    cols = [GRAY, BLUE_L, ORNG]
    fig, ax = plt.subplots(figsize=(3.35, 1.30))
    h = 0.25
    for j, n in enumerate(names):
        vals = [100 * DES[n][r] / CAP[r] for r in res]
        ys = [i + (j - 1) * h for i in range(len(res))]
        ax.barh(ys, vals, height=h * 0.92, color=cols[j], label=n, edgecolor="none")
        for y, v in zip(ys, vals):
            ax.text(v + 1.2, y, f"{v:.0f}" if v >= 1 else f"{v:.1f}", va="center", fontsize=5.6,
                    color=RED if v > 100 else INK, fontweight="bold" if v > 100 else "normal")
    ax.axvline(100, color=INK, lw=0.7, ls="--")
    ax.text(102, 1.5, "chip\ncapacity", fontsize=5.8, ha="left", va="center")
    ax.set_yticks(range(len(res))); ax.set_yticklabels(res); ax.invert_yaxis()
    ax.set_xlabel("utilization of the K26 (%)"); ax.set_xlim(0, 132); ax.set_ylim(3.45, -0.45)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower center", ncol=3, handlelength=1.2, borderaxespad=0.0, bbox_to_anchor=(0.5, 1.0))
    save(fig, "fig_util")


# =====================================================================================================
# Figure 5: per-layer intervals
def fig_layers():
    fig, ax = plt.subplots(figsize=(3.35, 1.42))
    xs = range(len(LAYERS)); w = 0.38
    f = [c / 1e3 for c in CYC_F]; q = [c / 1e3 for c in CYC_Q]
    ax.bar([i - w / 2 for i in xs], f, w, color=BLUE_L, label="Dataflow (float)", edgecolor="none")
    ax.bar([i + w / 2 for i in xs], q, w, color=ORNG, label="Dataflow + MP", edgecolor="none")
    for i in II2:
        ax.text(i - w / 2, f[i] - 8, "II=2", ha="center", fontsize=5.2, color=RED, rotation=90, va="top")
    ax.axhline(max(f), color=BLUE, lw=0.6, ls="--"); ax.axhline(max(q), color=ORNG, lw=0.6, ls="--")
    ax.text(8.75, max(f) + 8, f"{max(f):.0f}K", fontsize=5.8, ha="right", color=BLUE)
    ax.text(8.75, max(q) + 8, f"{max(q):.0f}K", fontsize=5.8, ha="right", color=ORNG)
    ax.set_xticks(list(xs)); ax.set_xticklabels(LAYERS, rotation=0, fontsize=5.9)
    ax.set_ylabel("cycles / image (K)"); ax.set_ylim(0, 450)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.13), handlelength=1.2)
    save(fig, "fig_layers")


if __name__ == "__main__":
    fig_framework(); fig_resnet(); fig_architecture(); fig_quant(); fig_util(); fig_layers()
    print("figures written to", OUT)
