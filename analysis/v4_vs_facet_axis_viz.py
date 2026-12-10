#!/usr/bin/env python3
"""Draw the facet model with values as constants and plus (core/pynl/facet_axis.py) next to row recursion v4
(core/pynl/facet_recursion_v4.py), both reading the same complete row of a Progression +2 puzzle.

    python3 analysis/v4_vs_facet_axis_viz.py      (base Anaconda; matplotlib is not in pynl) -> docs/figures/v4_vs_facet_axis.{png,pdf}
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

FIGDIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "figures")
GRAY, GRAY_E = "#F1EFE8", "#5F5E5A"
PURPLE, PURPLE_E, PURPLE_T = "#EEEDFE", "#534AB7", "#3C3489"
CORAL, CORAL_E, CORAL_T = "#FAECE7", "#993C1D", "#712B13"
TEAL, TEAL_E, TEAL_T = "#E1F5EE", "#0F6E56", "#085041"
PASS, FAIL = "#1D9E75", "#D85A30"

VALUES = ["4", "6", "8", "…", "18", "20"]
XS = [10, 25, 40, 52.5, 65, 80]          # panel centres; the dots column is narrower


def box(ax, x, y, w, h, title, body, fill, edge, tcol, size=8.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fill, ec=edge, lw=0.8))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=9.5, weight="bold", color=tcol)
    if body:
        ax.text(x + w / 2, y + h - 5.6, body, ha="center", va="top", fontsize=size, color=tcol, linespacing=1.35)


def arrow(ax, x1, y1, x2, y2, col="#5F5E5A", lw=0.9):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=col, lw=lw,
                                                                  shrinkA=0, shrinkB=0, mutation_scale=9))


def panels(ax, y, labels):
    for x, v, lab in zip(XS, VALUES, labels):
        if v == "…":
            ax.text(x, y + 3, "…", ha="center", va="center", fontsize=13, color=GRAY_E)
            continue
        ax.add_patch(FancyBboxPatch((x - 5.5, y), 11, 6, boxstyle="round,pad=0.3,rounding_size=1", fc=GRAY,
                                    ec=GRAY_E, lw=0.7))
        ax.text(x, y + 3, v, ha="center", va="center", fontsize=12, weight="bold", color="#2C2C2A")
        if lab:
            ax.text(x, y - 1.6, lab, ha="center", va="top", fontsize=7.6, color=GRAY_E)


def facet_axis(ax):
    ax.set_title("Facet model with values as constants and plus\n358,944 learned weights; pools the panels",
                 fontsize=12, weight="bold", pad=6)
    ax.text(45, 97.5, "a complete row of a Progression +2 puzzle (rows of 10)", ha="center", fontsize=8.4,
            color=GRAY_E, style="italic")
    panels(ax, 88, ["first", "middle", "middle", "", "middle", "last"])
    for x in XS:
        if x != 52.5:
            arrow(ax, x, 85.4, x, 81.2)
    box(ax, 2, 70, 86, 10.5, "Kernel along the values (f0, width 32)",
        "each panel's value lights up its neighbours on the value line 0..50,\none learned vector per offset −2..+2",
        PURPLE, PURPLE_E, PURPLE_T)
    box(ax, 2, 55, 86, 12.5, "Two facet layers (widths 64 and 128)",
        "every panel gets a message from the panels of each column role (first, middle, last),\n"
        "AVERAGED over the panels of that role; one weight matrix per role pair (7 per layer)",
        PURPLE, PURPLE_E, PURPLE_T)
    for x in XS:
        if x != 52.5:
            ax.plot([x, 45], [54.6, 47.6], color=CORAL_E, lw=0.9)
    arrow(ax, 45, 47.6, 45, 47.0, col=CORAL_E)
    box(ax, 10, 35, 70, 11.5, "Row relation (pools)",
        "AVERAGE over the panels of each role, then AVERAGE over the 51 values\n"
        "(the version without column averages uses a MAX over the row instead)",
        CORAL, CORAL_E, CORAL_T)
    arrow(ax, 30, 34.6, 24, 31.2)
    box(ax, 2, 21, 41, 10, "Context (pools)", "AVERAGE of rows 1 and 2", CORAL, CORAL_E, CORAL_T)
    box(ax, 47, 21, 41, 10, "Plus walk (learned)", "reads the panels directly: a state carried\nalong the row through plus, 128 × 128 per direction",
        PURPLE, PURPLE_E, PURPLE_T)
    arrow(ax, 22.5, 20.6, 35, 15.8)
    arrow(ax, 67.5, 20.6, 55, 15.8)
    box(ax, 10, 4.5, 70, 11, "Answer (learned)",
        "reads the question row by role, gives a score to every value 0..50,\nsoftmax over the values",
        PURPLE, PURPLE_E, PURPLE_T)
    ax.text(45, 0.5, "Tied to the row length: a middle panel counts 1 in a row of 3 and 1/8 in a row of 10.",
            ha="center", fontsize=8.4, color=CORAL_T, weight="bold")


def v4(ax):
    ax.set_title("Row recursion v4\n1,705 learned weights; no pooling, walks along the row",
                 fontsize=12, weight="bold", pad=6)
    ax.text(45, 97.5, "the same row, read panel by panel from left to right", ha="center", fontsize=8.4,
            color=GRAY_E, style="italic")
    panels(ax, 88, ["", "", "", "", "", ""])
    facts = {10: "no left\nneighbour", 25: "step +2\nleft step: none", 40: "step +2\nleft step +2",
             65: "step +2\nleft step +2", 80: "step +2\nleft step +2\n= running sum? no"}
    for x, f in facts.items():
        ax.text(x, 85.8, f, ha="center", va="top", fontsize=6.9, color=GRAY_E, linespacing=1.2)
    for x in XS:
        if x == 52.5:
            continue
        ax.add_patch(FancyBboxPatch((x - 5.5, 71), 11, 4.6, boxstyle="round,pad=0.3,rounding_size=1", fc=PURPLE,
                                    ec=PURPLE_E, lw=0.7))
        ax.text(x, 73.3, "check + end" if x == 80 else "check", ha="center", va="center", fontsize=7.6,
                color=PURPLE_T, weight="bold")
        arrow(ax, x, 77.2, x, 76.3)
    ax.text(45, 68.6, "the SAME learned check at every panel: facts → two tanh layers (16) → 8 channels, "
            "min(1, 1.1·sigmoid)", ha="center", fontsize=7.8, color=PURPLE_T)

    # three channels through the fixed AND
    rows = [("Progression +2 channel", [1, 1, 1, None, 1, 1], 1),
            ("Constant channel", [1, 0, 0, None, 0, 0], 0),
            ("Arithmetic channel", [1, 1, 1, None, 1, 1], 0)]
    for i, (name, vals, end) in enumerate(rows):
        y = 60 - 7 * i
        ax.text(XS[0] - 2.5, y + 3.1, name, ha="left", va="center", fontsize=7.8, color=TEAL_T, weight="bold")
        prev = None
        for x, v in zip(XS, vals):
            if v is None:
                ax.text(x, y, "…", ha="center", va="center", fontsize=10, color=GRAY_E)
                continue
            if prev is not None:
                arrow(ax, prev + 2.2, y, x - 2.2, y, col=TEAL_E, lw=0.7)
            ax.add_patch(Circle((x, y), 1.9, fc=PASS if v else FAIL, ec="none"))
            ax.text(x, y, str(v), ha="center", va="center", fontsize=7.5, color="white", weight="bold")
            prev = x
        ax.text(88.5, y, "→ end " + ("1" if end else "0"), ha="left", va="center", fontsize=7.8,
                color=PASS if end else FAIL, weight="bold")
    ax.text(45, 42.2, "Constant fails at panel 2 (the step is not 0) and stays 0.  Arithmetic passes every neighbour "
            "check,\nbut the end check fails: 20 is not the running sum.  Only Progression +2 stays open.",
            ha="center", va="top", fontsize=7.6, color=GRAY_E, linespacing=1.3)
    box(ax, 2, 22.5, 86, 12, "Fixed AND per channel (written in, no weights)",
        "ok(panel) = relu(ok(left) + check(panel) − 1)       end = relu(ok(last) + end check − 1)\n"
        "rule channels = those still open at the end of BOTH rows 1 and 2",
        TEAL, TEAL_E, TEAL_T)
    arrow(ax, 45, 22.1, 45, 17.4)
    box(ax, 2, 4.5, 86, 12.5, "Answer at the missing panel (learned: 8 + 1 weights)",
        "every value V is checked there with the same two checks; V scores if the rule channels pass:\n"
        "for a question row 6, 8, …, 20, the value 22 passes, 21 and 24 fail; softmax over the values",
        PURPLE, PURPLE_E, PURPLE_T)
    ax.text(45, 0.5, "Any row length: a longer row only adds links to the chain; nothing is averaged.",
            ha="center", fontsize=8.4, color=TEAL_T, weight="bold")


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axs = plt.subplots(1, 2, figsize=(17, 10.5))
    for ax in axs:
        ax.set_xlim(0, 100)
        ax.set_ylim(-1, 100)
        ax.axis("off")
    facet_axis(axs[0])
    v4(axs[1])
    leg = [("learned", PURPLE, PURPLE_E), ("pools (average or max)", CORAL, CORAL_E),
           ("fixed, written in", TEAL, TEAL_E)]
    for i, (lab, fc, ec) in enumerate(leg):
        fig.patches.append(FancyBboxPatch((0.33 + 0.13 * i, 0.012), 0.012, 0.018, boxstyle="round,pad=0.001",
                                          fc=fc, ec=ec, lw=0.8, transform=fig.transFigure))
        fig.text(0.347 + 0.13 * i, 0.021, lab, fontsize=9, va="center")
    fig.tight_layout(rect=(0, 0.035, 1, 1), w_pad=3)
    os.makedirs(FIGDIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, f"v4_vs_facet_axis.{ext}"), dpi=200, facecolor="white")
    print("wrote", os.path.join(FIGDIR, "v4_vs_facet_axis.png"))


if __name__ == "__main__":
    main()
