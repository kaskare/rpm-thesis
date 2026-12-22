#!/usr/bin/env python3
"""Generate additional flagship thesis figures (Figures 5.1 and 7.2) in pure matplotlib (white background).

  1. docs/figures/iraven_learning_curve.{pdf,png}  (Figure 5.1: sample efficiency + parameter efficiency on I-RAVEN)
  2. docs/figures/ladder_of_priors.{pdf,png}       (Figure 7.2: five-rung ladder of numerical priors at 100 puzzles)

All numbers are taken directly from docs/RESULTS.md (§1, §4, §8) and docs/ARITHMETIC.md (Chapter 7 tables).
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, MUTED, GRID, AXIS = "#111111", "#444444", "#777777", "#e6e6e6", "#bdbdbd"
BLUE, TEAL, ORANGE, RED, PURPLE, GRAY = "#1f6feb", "#169c73", "#e66100", "#c92a2a", "#7048e8", "#5c5c5c"


def style_ax(ax):
    ax.set_facecolor("#ffffff")
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(length=2.5, pad=3, colors=INK2)


def make_fig_5_1():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7.8,
        "axes.linewidth": 0.8,
        "text.color": INK,
        "axes.labelcolor": INK2,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.7, 3.35), facecolor="#ffffff",
                                   gridspec_kw={"width_ratios": [1.18, 1.0]})

    # --- Left panel: I-RAVEN sample efficiency (unseen validation, 7,000 puzzles) ---
    N = np.array([300, 1000, 3000, 6000])
    series = [
        ("Facet (labels, 3 seeds)",    [90.4, 94.4, 96.4, 96.9], [0.3, 0.3, 0.3, 0.4], BLUE,   "-",  "o", 1.9),
        ("Facet end to end (3 seeds)", [90.1, 94.2, 96.1, 96.7], [0.2, 0.3, 0.3, 0.4], TEAL,   "--", "s", 1.6),
        ("Attribute GNN B (3 seeds)",  [86.8, 94.2, 96.1, 95.8], [1.1, 0.6, 0.8, 1.0], PURPLE, "-.", "^", 1.4),
        ("Per-attribute MLP (3 seeds)", [56.2, 79.1, 90.7, 94.7], [0.3, 0.3, 0.2, 0.1], "#b8860b", ":", "p", 1.5),
        ("Object GNN (3 seeds)",       [28.8, 67.7, 86.7, 90.3], [0.7, 1.3, 0.5, 0.9], GRAY,   "-",  "D", 1.3),
        ("Recognizer + Transformer 64", [18.9, 35.9, 87.6, 91.4], None,                 ORANGE, "--", "v", 1.5),
        ("ViT 224",                    [15.6, 18.6, 45.8, 93.4], None,                 RED,    "-",  "P", 1.7),
    ]
    style_ax(ax1)
    ax1.set_xscale("log")
    ax1.set_xlim(235, 7600)
    ax1.set_ylim(5, 103)
    ax1.set_xticks(N)
    ax1.set_xticklabels(["300", "1,000", "3,000", "6,000"])
    ax1.minorticks_off()
    ax1.set_yticks([12.5, 25, 50, 75, 100])
    ax1.set_yticklabels(["12.5", "25", "50", "75", "100"])
    ax1.axhline(12.5, color=MUTED, lw=0.8, ls=":", zorder=1)
    ax1.text(255, 9.8, "chance 12.5%", fontsize=6.4, color=MUTED, ha="left", va="top")

    for label, y, sd, col, ls, mk, lw in series:
        if sd is not None:
            ax1.errorbar(N, y, yerr=sd, fmt="none", ecolor=col, elinewidth=0.9, capsize=2.0, zorder=3)
        ax1.plot(N, y, color=col, ls=ls, lw=lw, marker=mk, ms=4.5, mfc=col, mec="#ffffff", mew=0.8,
                 label=label, zorder=4)

    # The gap at 300 puzzles between two models that read the same recognizer; it does not say which property earns it
    ax1.annotate("", xy=(300, 88.5), xytext=(300, 20.8),
                 arrowprops=dict(arrowstyle="<->", color=INK, lw=0.85, shrinkA=1, shrinkB=1))
    ax1.text(332, 79.5, "71 points apart,\nsame labels", fontsize=6.4, color=INK,
             va="center", ha="left",
             bbox=dict(boxstyle="round,pad=0.22", fc="#ffffff", ec=GRID, lw=0.7))

    ax1.set_xlabel("training puzzles per layout")
    ax1.set_ylabel("matched accuracy (%)")
    ax1.set_title("Accuracy and training data (unseen puzzles)", loc="left", fontsize=8.4, fontweight="bold", pad=6)
    ax1.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor=GRID, fontsize=6.2,
               handlelength=2.0, borderpad=0.35, labelspacing=0.28)

    # --- Right panel: Test accuracy vs parameter count (14,000 test puzzles) ---
    style_ax(ax2)
    pts = [
        # (params_k, test_acc, sd, label, color, marker, tx, ty, ha, use_arrow)
        (267,   97.0, 0.3, "Facet (labels) 267k",      BLUE,      "o", 620,   99.8, "left",   True),
        (592,   96.8, 0.3, "Facet, end to end 592k",   TEAL,      "s", 1600,  96.8, "left",   True),
        (267,   95.8, 1.1, "Attr GNN B",               PURPLE,    "^", 145,   96.8, "right",  True),
        (266,   95.2, 0.6, "Attr GNN A",               "#9c78d8", "^", 145,   93.4, "right",  True),
        (265,   90.5, 1.0, "Obj GNN (1×)",             GRAY,      "D", 450,   89.6, "left",   True),
        (4258,  92.3, 1.8, "Obj GNN (16×)\n4.26M",     GRAY,      "D", 4258,  86.8, "center", True),
        (264,   73.0, 0.9, "MLP 264k",                 "#8d6e63", "X", 390,   73.0, "left",   False),
        (335,   78.7, 0.0, "ViT 64 (335k)",            RED,       "P", 480,   78.7, "left",   False),
        (3753,  93.1, 0.0, "ViT 224 (3.75M)",          RED,       "P", 7000,  94.4, "left",   True),
        (89500, 94.6, 0.1, "Per-attribute MLP\n(rebuilt, 89.5M)", ORANGE,   "v", 85000, 89.5, "right",  True),
    ]
    ax2.set_xscale("log")
    ax2.set_xlim(42, 180000)
    ax2.set_ylim(68, 102.2)
    ax2.set_xticks([250, 1000, 10000, 100000])
    ax2.set_xticklabels(["250k", "1M", "10M", "100M"])
    ax2.minorticks_off()
    ax2.set_yticks([70, 75, 80, 85, 90, 95, 100])
    ax2.axhline(98.3, color=MUTED, lw=0.8, ls="--", zorder=1)
    ax2.text(155000, 98.7, "rules given: 98.3%", fontsize=6.2, color=MUTED, ha="right", va="bottom")

    for pk, acc, sd, lbl, col, mk, tx, ty, ha, arr in pts:
        if sd > 0:
            ax2.errorbar([pk], [acc], yerr=[sd], fmt="none", ecolor=col, elinewidth=0.9, capsize=2.0, zorder=3)
        ax2.scatter([pk], [acc], color=col, marker=mk, s=34, edgecolors="#ffffff", linewidths=0.7, zorder=4)
        if arr:
            ax2.annotate(lbl, xy=(pk, acc), xytext=(tx, ty), fontsize=6.0, color=INK, ha=ha, va="center",
                         linespacing=1.05, arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.65, shrinkA=1, shrinkB=3))
        else:
            ax2.text(tx, ty, lbl, fontsize=6.0, color=INK, ha=ha, va="center", linespacing=1.05)

    ax2.set_xlabel("number of weights (log scale)")
    ax2.set_title("Accuracy and size (test split)", loc="left", fontsize=8.4, fontweight="bold", pad=6)

    fig.tight_layout(w_pad=1.6)
    os.makedirs("docs/figures", exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"docs/figures/iraven_learning_curve.{ext}", dpi=240, facecolor="#ffffff")
    print("wrote docs/figures/iraven_learning_curve.{png,pdf}")


def make_fig_7_2():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7.8,
        "axes.linewidth": 0.8,
        "text.color": INK,
        "axes.labelcolor": INK2,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.7, 3.25), sharey=True, facecolor="#ffffff",
                                   gridspec_kw={"width_ratios": [1.15, 1.0]})

    # --- Left panel: Midpoint at 100 puzzles across the 5-rung ladder ---
    style_ax(ax1)
    rungs_m = ["None\n(1,250)", "Shift\n(50)", "Doubling\n(26)", "Full scaling\n(1)", "Linear fit\n(no training)"]
    x = np.arange(len(rungs_m))
    counting = [5.0, 80.0, 94.3, 100.0, np.nan]
    repaired = [5.0, 59.9, 89.2, 100.0, 99.8]
    repaired_sd = [0.5, 4.5, 2.7, 0.0, 0.0]
    w = 0.34

    b1 = ax1.bar(x[:4] - w / 2, counting[:4], width=w, color="#d0e2ff", edgecolor=BLUE, lw=0.8,
                 label="counting learner", zorder=3)
    b2 = ax1.bar(x[:4] + w / 2, repaired[:4], width=w, color=BLUE, edgecolor="#ffffff", lw=0.5,
                 yerr=repaired_sd[:4], capsize=2.2, error_kw=dict(ecolor=INK, elinewidth=0.9),
                 label="trained model (3 seeds)", zorder=4)
    ax1.bar([x[4]], [repaired[4]], width=w, color=TEAL, edgecolor="#ffffff", lw=0.5,
            label="linear fit, no training", zorder=4)

    # Mark initial pooled-descriptor failures on Doubling & Affine
    ax1.scatter([x[2] + w / 2, x[3] + w / 2], [49.9, 46.7], marker="x", s=26, color=RED, lw=1.2, zorder=5,
                label="first row descriptor")

    for xi, yi in zip(x[:4] + w / 2, repaired[:4]):
        ax1.text(xi, yi + (5.8 if xi == x[1] + w / 2 else 3.2), f"{yi:.1f}", ha="center", va="bottom",
                 fontsize=6.3, color=INK, fontweight="bold")
    ax1.text(x[4], 102.5, "99.8", ha="center", va="bottom", fontsize=6.3, color=TEAL, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(rungs_m, fontsize=6.7)
    ax1.set_ylim(0, 126)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_ylabel("exact accuracy, 100 training puzzles (%)")
    ax1.set_title("Midpoint (orbits in parentheses)", loc="left", fontsize=8.0, fontweight="bold", pad=6)
    ax1.legend(loc="upper left", ncol=2, frameon=True, facecolor="#ffffff", edgecolor=GRID, fontsize=5.8,
               borderpad=0.3, labelspacing=0.25, columnspacing=0.8)

    # --- Right panel: Sum at 100 puzzles (ceilings vs plus & linear fit) ---
    style_ax(ax2)
    rungs_s = ["None", "Shift", "Doubling", "Full\nscaling", "Addition\nfacts", "Linear fit\n(no training)"]
    xs = np.arange(len(rungs_s))
    vals_s = [4.8, 4.0, 3.4, 1.2, 98.2, 99.6]
    sds_s = [0.6, 1.8, 0.8, 0.2, 0.8, 0.0]
    ceil_s = [np.nan, 7.9, 7.2, 1.4, 100.0, np.nan]
    cols_s = [GRAY, RED, RED, RED, ORANGE, TEAL]

    ax2.bar(xs, vals_s, width=0.52, color=cols_s, edgecolor="#ffffff", lw=0.5,
            yerr=sds_s, capsize=2.0, error_kw=dict(ecolor=INK, elinewidth=0.9), zorder=4)
    for i in (1, 2, 3):
        ax2.plot([xs[i] - 0.34, xs[i] + 0.34], [ceil_s[i], ceil_s[i]], color=INK, lw=1.2, ls="--", zorder=5)
    ax2.text(2.0, 21.0, "dashed lines: ceilings\n7.9, 7.2 and 1.4", ha="center", va="bottom", fontsize=6.2, color=INK2)
    for xi, yi in zip(xs, vals_s):
        ax2.text(xi, yi + (3.0 if yi > 50 else 5.8 if xi in (1, 2) else 3.2), f"{yi:.1f}",
                 ha="center", va="bottom", fontsize=6.3, color=INK, fontweight="bold")

    ax2.set_xticks(xs)
    ax2.set_xticklabels(rungs_s, fontsize=6.4)
    ax2.set_title("Sum", loc="left", fontsize=8.0, fontweight="bold", pad=6)

    fig.tight_layout(w_pad=1.4)
    for ext in ("png", "pdf"):
        fig.savefig(f"docs/figures/ladder_of_priors.{ext}", dpi=240, facecolor="#ffffff")
    print("wrote docs/figures/ladder_of_priors.{png,pdf}")


if __name__ == "__main__":
    make_fig_5_1()
    make_fig_7_2()
