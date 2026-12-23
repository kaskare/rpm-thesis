#!/usr/bin/env python3
"""Figure H.1 of the thesis: four puzzles of I-RAVEN-Weave (`iraven_iq_v2_1` in the code), each with its matrix, its
eight candidates and the right one framed. Run from the repository root with the base Anaconda (it needs matplotlib):

    python3 analysis/weave_figure.py        # docs/figures/iraven_weave.pdf and .png
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "data_prep")
import render_iraven_iq_v2 as RR

PUZZLES = [(104, "(a) Rows and columns"), (913, "(b) Whole matrix"), (2689, "(c) Moving objects"), (7257, "(d) Line drawings")]
W, H = 6.3, 4.55            # inches: the text width
S, C, GAP = 0.60, 0.435, 0.035  # side of a matrix panel, of a candidate, and the gap between panels


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42, "text.color": "#111111"})
    z = np.load("experiments/baselines/data/iraven_iq_v2_1.npz")
    meta = json.loads(str(z["meta"]))
    vals, right, cfg = z["unseen_vals"], z["unseen_y"], z["unseen_cfg"]
    cache = RR.StampCache(round_frames=True)
    fig = plt.figure(figsize=(W, H))

    def panel(x, y, side, objs, frame=0.6, color="#777777"):
        ax = fig.add_axes([x / W, 1 - (y + side) / H, side / W, side / H])
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(frame); sp.set_color(color)
        if objs is None:
            ax.text(0.5, 0.5, "?", ha="center", va="center", fontsize=15, transform=ax.transAxes)
        else:
            ax.imshow(RR.render_panel_160(cache, layout, objs), cmap="gray", vmin=0, vmax=255, interpolation="antialiased")

    for n, (i, title) in enumerate(PUZZLES):
        layout = meta["constellations"][cfg[i]]
        objs = [[o for o in p if o[0] >= 0] for p in vals[i]]
        x0, y0 = 0.02 + (n % 2) * 3.2, 0.02 + (n // 2) * 2.32
        fig.text(x0 / W, 1 - (y0 + 0.12) / H, title, fontsize=8.5, fontweight="bold")
        for p in range(9):
            panel(x0 + p % 3 * (S + GAP), y0 + 0.2 + p // 3 * (S + GAP), S, objs[p] if p < 8 else None)
        for c in range(8):
            r, q = c // 2, c % 2
            x, y = x0 + 3 * (S + GAP) + 0.16 + q * (C + 0.07), y0 + 0.2 + r * (C + 0.045)
            panel(x, y, C, objs[8 + c], *((1.8, "#111111") if c == right[i] else ()))
        print(title, "layout", layout, "right candidate", right[i] + 1)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join("docs", "figures", f"iraven_weave.{ext}"), dpi=260)


if __name__ == "__main__":
    main()
