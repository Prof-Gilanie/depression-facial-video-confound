"""Method diagrams for the revised paper (Figs 1-6), drawn from the implemented model.

    python make_method_figs.py            -> work/paper_figs/fig1_framework.png ... fig6_lstm.png

Every label is taken from config.py / models.py, so the diagrams describe the network that
produced the results: YOLO face crops at 224 px, sequences of 32 frames, ConvNeXt-Tiny with SE
and CBAM on the last feature map, LSTM(256), head 256-128, four classes.
No participant image appears in any figure.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

import config as C

OUT = C.RUNS_DIR.parent / "paper_figs"
OUT.mkdir(parents=True, exist_ok=True)

INK, MUTED, LINE = "#1f2933", "#5b6770", "#8a949c"
BLUE, BLUE_L = "#257de0", "#dbeafb"
ORANGE, ORANGE_L = "#f47230", "#fde6d9"
GREY_L = "#eef1f4"
FS = 8.5
plt.rcParams.update({"font.size": FS, "font.family": "DejaVu Sans", "text.color": INK})

T = C.SEQ_LEN
HEAD = "–".join(str(h) for h in C.HEAD_UNITS)


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, fill=GREY_L, edge=LINE, fs=FS, bold=False, sub=None, lw=1.0):
    """Box centred on (x, y). 'sub' is a second, muted line."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                fc=fill, ec=edge, lw=lw, zorder=2))
    if sub:
        ax.text(x, y + 0.085, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal", zorder=3)
        ax.text(x, y - 0.10, sub, ha="center", va="center", fontsize=fs - 1.3, color=MUTED, zorder=3)
    else:
        ax.text(x, y, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal", zorder=3)


def arrow(ax, p, q, color=INK, lw=1.1, style="-|>", rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=9, lw=lw, color=color, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=4))


def group(ax, x0, y0, x1, y1, label, color=BLUE):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="none", ec=color, lw=1.0, ls=(0, (4, 3)), zorder=1))
    ax.text(x0 + 0.06, y1 - 0.05, label, ha="left", va="top", fontsize=FS - 1, color=color)


def op(ax, x, y, sym, r=0.11):
    ax.add_patch(plt.Circle((x, y), r, fc="white", ec=INK, lw=1.0, zorder=3))
    ax.text(x, y, sym, ha="center", va="center", fontsize=FS + 1, zorder=4)


def save(fig, name):
    fig.savefig(OUT / name, dpi=300, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


# ------------------------------------------------------------------ Fig 1: whole pipeline
def fig1():
    W, H = 6.67, 3.0
    fig, ax = canvas(W, H)
    bw, bh, y1 = 1.32, 0.52, 2.55
    xs = [0.80, 2.49, 4.18, 5.87]
    top = [("Facial video", "one per participant"), ("Frame sampling", f"{C.EXTRACT_FPS} frames per second"),
           ("YOLO face crop", f"{C.IMG_SIZE} × {C.IMG_SIZE} px"), ("Sequences", f"{T} consecutive frames")]
    for x, (a, b) in zip(xs, top):
        box(ax, x, y1, bw, bh, a, sub=b)
    for a, b in zip(xs[:-1], xs[1:]):
        arrow(ax, (a + bw / 2, y1), (b - bw / 2, y1))
    # second row: encoder group
    y2 = 1.38
    ex = [0.78, 1.73, 2.68, 3.83]
    ew = [1.00, 0.58, 1.00, 0.98]
    enc = [("ConvNeXt-Tiny", "7 × 7 × 768 map", BLUE_L, BLUE), ("SE", "channel", ORANGE_L, ORANGE),
           ("CBAM", "channel, spatial", ORANGE_L, ORANGE), ("Average pool", "768-d embedding", BLUE_L, BLUE)]
    group(ax, 0.20, y2 - 0.50, 4.40, y2 + 0.62, f"Spatial encoder, applied to each of the {T} frames with shared weights")
    for x, w, (a, b, f, e) in zip(ex, ew, enc):
        box(ax, x, y2 - 0.06, w, bh, a, fill=f, edge=e, sub=b)
    for i in range(3):
        arrow(ax, (ex[i] + ew[i] / 2, y2 - 0.06), (ex[i + 1] - ew[i + 1] / 2, y2 - 0.06))
    # sequences -> encoder (elbow)
    ax.plot([xs[3], xs[3], 0.08, 0.08], [y1 - bh / 2, 2.12, 2.12, y2 - 0.06], color=INK, lw=1.1, zorder=4,
            solid_joinstyle="miter")
    arrow(ax, (0.08, y2 - 0.06), (ex[0] - ew[0] / 2, y2 - 0.06))
    # LSTM + head
    box(ax, 4.98, y2 - 0.06, 0.96, bh, f"LSTM ({C.LSTM_UNITS})", fill=BLUE_L, edge=BLUE, sub="last hidden state")
    box(ax, 6.10, y2 - 0.06, 1.04, bh, "Dense head", sub=f"{HEAD}, dropout")
    arrow(ax, (ex[3] + ew[3] / 2, y2 - 0.06), (4.98 - 0.48, y2 - 0.06))
    arrow(ax, (4.98 + 0.48, y2 - 0.06), (6.10 - 0.52, y2 - 0.06))
    # third row: outputs
    y3 = 0.36
    box(ax, 5.61, y3, 1.96, bh, "Softmax over four classes", sub="normal · mild · moderate · severe")
    box(ax, 2.70, y3, 2.50, bh, "Participant-level prediction", fill=GREY_L, sub="majority vote over the participant's sequences")
    arrow(ax, (6.10, y2 - 0.06 - bh / 2), (6.10, y3 + bh / 2))
    arrow(ax, (5.61 - 0.98, y3), (2.70 + 1.25, y3))
    save(fig, "fig1_framework.png")


# ------------------------------------------------------------------ Fig 2: ConvNeXt-Tiny
def fig2():
    W, H = 6.67, 2.75
    fig, ax = canvas(W, H)
    y, bh = 2.05, 0.62
    items = [("Input frame", None, f"{C.IMG_SIZE}×{C.IMG_SIZE}×3", GREY_L, LINE, 0.84),
             ("Stem", "4×4 conv, stride 4", "56×56×96", BLUE_L, BLUE, 1.06),
             ("Stage 1", "3 blocks", "56×56×96", BLUE_L, BLUE, 0.72),
             ("Stage 2", "3 blocks", "28×28×192", BLUE_L, BLUE, 0.72),
             ("Stage 3", "9 blocks", "14×14×384", BLUE_L, BLUE, 0.72),
             ("Stage 4", "3 blocks", "7×7×768", BLUE_L, BLUE, 0.72),
             ("Average pool", None, "768-d", GREY_L, LINE, 0.88)]
    gap = (W - 0.16 - sum(i[5] for i in items)) / (len(items) - 1)
    x = 0.08; cx = []
    for name, sub, shape, f, e, w in items:
        c = x + w / 2; cx.append((c, w))
        box(ax, c, y, w, bh, name, fill=f, edge=e, sub=sub)
        ax.text(c, y - bh / 2 - 0.13, shape, ha="center", va="center", fontsize=FS - 1.3, color=MUTED)
        x += w + gap
    for i, ((a, wa), (b, wb)) in enumerate(zip(cx[:-1], cx[1:])):
        arrow(ax, (a + wa / 2, y), (b - wb / 2, y))
        if 2 <= i <= 4:      # downsampling between stages
            ax.text((a + wa / 2 + b - wb / 2) / 2, y + 0.42, "↓2", ha="center", va="center", fontsize=FS - 1.3, color=MUTED)
    ax.text(W / 2, 2.63, "Layer normalisation and a 2×2 stride-2 convolution halve the resolution between stages (↓2)",
            ha="center", va="center", fontsize=FS - 1.3, color=MUTED)
    # block detail
    yb, hb = 0.55, 0.46
    group(ax, 0.10, 0.12, W - 0.10, 1.22, "One ConvNeXt block")
    parts = [("7×7 depthwise\nconv", 0.98), ("Layer\nnorm", 0.62), ("1×1 conv\n(4× wider)", 0.86), ("GELU", 0.56), ("1×1 conv", 0.70)]
    x = 0.62; pc = []
    for t, w in parts:
        c = x + w / 2; pc.append((c, w)); box(ax, c, yb, w, hb, t, fill="white", edge=BLUE, fs=FS - 0.8); x += w + 0.22
    xin, xadd, xout = 0.28, x + 0.08, x + 0.52
    arrow(ax, (xin, yb), (pc[0][0] - pc[0][1] / 2, yb))
    for (a, wa), (b, wb) in zip(pc[:-1], pc[1:]):
        arrow(ax, (a + wa / 2, yb), (b - wb / 2, yb))
    op(ax, xadd, yb, "+")
    arrow(ax, (pc[-1][0] + pc[-1][1] / 2, yb), (xadd - 0.11, yb))
    arrow(ax, (xadd + 0.11, yb), (xout, yb))
    ax.plot([xin + 0.14, xin + 0.14, xadd], [yb, 0.98, 0.98], color=INK, lw=1.0, ls=(0, (3, 2)), zorder=4)
    arrow(ax, (xadd, 0.98), (xadd, yb + 0.11), ls=(0, (3, 2)), lw=1.0)
    ax.text((xin + xadd) / 2 + 0.3, 1.06, "skip connection", ha="center", va="center", fontsize=FS - 1.3, color=MUTED)
    save(fig, "fig2_convnext.png")


# ------------------------------------------------------------------ Fig 3: time-distributed encoder
def fig3():
    W, H = 6.67, 2.3
    fig, ax = canvas(W, H)
    xs = [0.95, 2.25, 3.55, 5.50]; lab = ["1", "2", "3", str(T)]
    yf, ye, yo = 1.95, 1.18, 0.42
    for x, l in zip(xs, lab):
        box(ax, x, yf, 0.92, 0.42, f"Frame {l}", fill=GREY_L, sub=None)
        box(ax, x, ye, 1.08, 0.50, "Encoder", fill=BLUE_L, edge=BLUE, sub="shared weights")
        box(ax, x, yo, 0.92, 0.42, f"e$_{{{l}}}$  (768-d)", fill=ORANGE_L, edge=ORANGE)
        arrow(ax, (x, yf - 0.21), (x, ye + 0.25)); arrow(ax, (x, ye - 0.25), (x, yo + 0.21))
    for y in (yf, ye, yo):
        ax.text(4.53, y, "···", ha="center", va="center", fontsize=FS + 4, color=MUTED)
    arrow(ax, (0.30, 0.08), (6.25, 0.08), color=MUTED, lw=0.9)
    ax.text(6.30, 0.08, "time", ha="left", va="center", fontsize=FS - 1.3, color=MUTED)
    save(fig, "fig3_time_distributed.png")


# ------------------------------------------------------------------ Fig 4: SE
def fig4():
    W, H = 6.67, 1.75
    fig, ax = canvas(W, H)
    yt, ym = 1.30, 0.40
    box(ax, 0.62, ym, 1.00, 0.50, "Feature map", fill=BLUE_L, edge=BLUE, sub="H × W × C")
    seq = [("Global\naverage pool", 1.00, 1.60), ("Dense\nC / %d" % C.SE_REDUCTION, 0.70, 2.68), ("ReLU", 0.52, 3.50),
           ("Dense\nC", 0.60, 4.27), ("Sigmoid", 0.66, 5.10)]
    for t, w, x in seq:
        box(ax, x, yt, w, 0.50, t, fill=ORANGE_L, edge=ORANGE, fs=FS - 0.5)
    ax.text(1.60, 0.93, "squeeze", ha="center", fontsize=FS - 1.3, color=MUTED)
    ax.text(3.89, 0.93, "excitation", ha="center", fontsize=FS - 1.3, color=MUTED)
    ax.plot([0.62, 0.62], [ym + 0.25, yt], color=INK, lw=1.1, zorder=4)
    arrow(ax, (0.62, yt), (1.10, yt))
    for (t, w, x), (t2, w2, x2) in zip(seq[:-1], seq[1:]):
        arrow(ax, (x + w / 2, yt), (x2 - w2 / 2, yt))
    xo = 5.10
    op(ax, xo, ym, "×")
    arrow(ax, (xo, yt - 0.25), (xo, ym + 0.11))
    ax.text(xo + 0.10, 0.84, "channel weights\n1 × 1 × C", ha="left", va="center", fontsize=FS - 1.3, color=MUTED)
    arrow(ax, (1.12, ym), (xo - 0.11, ym))
    box(ax, 6.10, ym, 1.02, 0.50, "Recalibrated", fill=BLUE_L, edge=BLUE, sub="H × W × C")
    arrow(ax, (xo + 0.11, ym), (6.10 - 0.51, ym))
    save(fig, "fig4_se.png")


# ------------------------------------------------------------------ Fig 5: CBAM
def fig5():
    W, H = 6.67, 2.2
    fig, ax = canvas(W, H)
    ym, yt = 0.34, 1.44
    ya, yb = yt + 0.18, yt - 0.18
    box(ax, 0.42, ym, 0.68, 0.46, "Input", fill=BLUE_L, edge=BLUE, sub="H × W × C")
    box(ax, 6.34, ym, 0.58, 0.46, "Output", fill=BLUE_L, edge=BLUE)
    x1, x2 = 3.30, 5.84
    op(ax, x1, ym, "×"); op(ax, x2, ym, "×")
    arrow(ax, (0.76, ym), (x1 - 0.11, ym)); arrow(ax, (x1 + 0.11, ym), (x2 - 0.11, ym)); arrow(ax, (x2 + 0.11, ym), (6.05, ym))
    # channel attention
    group(ax, 0.92, 0.84, 3.52, 2.12, "Channel attention", color=ORANGE)
    t = 1.06
    ax.plot([t, t], [ym, ya], color=INK, lw=1.1, zorder=4)
    box(ax, 1.60, ya, 0.74, 0.28, "Avg pool", fill="white", edge=ORANGE, fs=FS - 0.8)
    box(ax, 1.60, yb, 0.74, 0.28, "Max pool", fill="white", edge=ORANGE, fs=FS - 0.8)
    arrow(ax, (t, ya), (1.23, ya)); arrow(ax, (t, yb), (1.23, yb))
    box(ax, 2.48, yt, 0.66, 0.60, "Shared\nMLP", fill=ORANGE_L, edge=ORANGE, fs=FS - 0.5)
    arrow(ax, (1.97, ya), (2.15, ya - 0.06)); arrow(ax, (1.97, yb), (2.15, yb + 0.06))
    op(ax, 3.00, yt, "+", r=0.09)
    arrow(ax, (2.81, yt), (2.91, yt))
    box(ax, x1, yt, 0.26, 0.26, "σ", fill="white", edge=INK, fs=FS)
    arrow(ax, (3.09, yt), (x1 - 0.13, yt))
    arrow(ax, (x1, yt - 0.13), (x1, ym + 0.11))
    ax.text(x1 - 0.07, 0.64, "1 × 1 × C", ha="right", va="center", fontsize=FS - 1.6, color=MUTED)
    # spatial attention
    group(ax, 3.66, 0.84, 6.06, 2.12, "Spatial attention", color=BLUE)
    t = 3.80
    ax.plot([t, t], [ym, ya], color=INK, lw=1.1, zorder=4)
    box(ax, 4.46, ya, 1.00, 0.28, "Avg over channels", fill="white", edge=BLUE, fs=FS - 1.6)
    box(ax, 4.46, yb, 1.00, 0.28, "Max over channels", fill="white", edge=BLUE, fs=FS - 1.6)
    arrow(ax, (t, ya), (3.96, ya)); arrow(ax, (t, yb), (3.96, yb))
    box(ax, 5.30, yt, 0.50, 0.60, f"{C.CBAM_KERNEL}×{C.CBAM_KERNEL}\nconv", fill=BLUE_L, edge=BLUE, fs=FS - 0.5)
    arrow(ax, (4.96, ya), (5.05, ya - 0.06)); arrow(ax, (4.96, yb), (5.05, yb + 0.06))
    box(ax, x2, yt, 0.26, 0.26, "σ", fill="white", edge=INK, fs=FS)
    arrow(ax, (5.55, yt), (x2 - 0.13, yt))
    arrow(ax, (x2, yt - 0.13), (x2, ym + 0.11))
    ax.text(x2 - 0.07, 0.64, "H × W × 1", ha="right", va="center", fontsize=FS - 1.6, color=MUTED)
    save(fig, "fig5_cbam.png")


# ------------------------------------------------------------------ Fig 6: LSTM over the sequence
def fig6():
    W, H = 6.67, 1.85
    fig, ax = canvas(W, H)
    xs = [0.62, 1.74, 2.86, 4.46]; lab = ["1", "2", "3", str(T)]
    ye, yl = 0.52, 1.42
    for x, l in zip(xs, lab):
        box(ax, x, ye, 0.86, 0.40, f"e$_{{{l}}}$  (768-d)", fill=ORANGE_L, edge=ORANGE)
        box(ax, x, yl, 0.86, 0.52, "LSTM cell", fill=BLUE_L, edge=BLUE, sub=f"{C.LSTM_UNITS} units")
        arrow(ax, (x, ye + 0.20), (x, yl - 0.26))
    arrow(ax, (xs[0] + 0.43, yl), (xs[1] - 0.43, yl)); arrow(ax, (xs[1] + 0.43, yl), (xs[2] - 0.43, yl))
    arrow(ax, (xs[2] + 0.43, yl), (3.50, yl)); arrow(ax, (3.82, yl), (xs[3] - 0.43, yl))
    ax.text(3.66, yl, "···", ha="center", va="center", fontsize=FS + 4, color=MUTED)
    ax.text(3.66, ye, "···", ha="center", va="center", fontsize=FS + 4, color=MUTED)
    ax.text((xs[0] + xs[1]) / 2, yl + 0.14, "h, c", ha="center", va="center", fontsize=FS - 1.3, color=MUTED)
    ax.text((xs[1] + xs[2]) / 2, yl + 0.14, "h, c", ha="center", va="center", fontsize=FS - 1.3, color=MUTED)
    xh = 5.86
    box(ax, xh, yl, 1.36, 0.52, "Dense head", sub=f"{HEAD}, dropout")
    arrow(ax, (xs[3] + 0.43, yl), (xh - 0.68, yl))
    ax.text((xs[3] + 0.43 + xh - 0.68) / 2, yl + 0.14, f"h$_{{{T}}}$", ha="center", va="center", fontsize=FS - 1, color=MUTED)
    box(ax, xh, ye, 1.36, 0.40, "Softmax, 4 classes")
    arrow(ax, (xh, yl - 0.26), (xh, ye + 0.20))
    ax.text(0.19, 0.10, "h: hidden state; c: cell state. Both pass from one frame to the next, and only the last hidden state is classified.",
            ha="left", va="center", fontsize=FS - 1.3, color=MUTED)
    save(fig, "fig6_lstm.png")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5(); fig6()
