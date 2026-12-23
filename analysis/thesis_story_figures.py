#!/usr/bin/env python3
"""Thesis figures that show an idea instead of describing it (Chapters 1 to 7). No training, about 20 seconds.

    /mnt/appl/software/Anaconda3/2024.02-1/bin/python3 analysis/thesis_story_figures.py [name ...]   # from the repo root

  one_assumption    1.2    the same built-in assumption saves an example on one rule and breaks the other
  layouts_rules     2.1    the seven I-RAVEN layouts (real panels) and the four rules (drawn examples)
  remove_symmetry   3.4    symmetry built in, broken by labels, broken by separate weights
  three_cases       3.5    where a transformed puzzle can land: generated, never generated, generated with another answer
  orbits            3.6    one training row on the tables of midpoint and sum: a whole orbit right, or one row of it
  coverage          3.6.2  the rows of the midpoint that 100 puzzles determine, for four symmetries (real training rows)
  pipeline          4.1    from the images to the chosen candidate (the puzzle of iraven_puzzle)
  what_is_a_node    4.6    one panel as one vector, as objects, and as attributes of objects
  what_closes_gap   5.4    accuracy with 300 puzzles per layout, from no structure to the facet model
  held_out          6.4    exact size on a combination of rule and attribute that training never showed
  shortcut          6.5    where the missing value of a Distribute row stands, and accuracy when rows 1 and 2 are exchanged
  rows_answered     7.5    which unseen midpoint rows the trained model answers (stored predictions, three seeds)
  value_tiles       7.9    exact accuracy per rule for three ways to represent values

Every accuracy is written as in the chapter and looked up there (`said`), so a number that changes in the text stops the
script. Rows, orbits and predictions come from the data and from experiments/twins_eval, not from the text.
"""
import collections
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

sys.path.insert(0, "analysis")
import rule_orbits as R
import thesis_figures as T
from thesis_figures import INK, INK2, MUTED, LIGHT, FAINT, canvas, draw_entity, draw_matrix, draw_panel, save

BLUE, ORANGE = "#257de0", "#f47230"          # right, or with the symmetry; wrong, or without it
PALE_BLUE, PALE_ORANGE = "#d3e5f9", "#fde3d6"
TWINS = "data/iravenx_twins/midpoint/center_single_shuffle_n_3_maxval_50.json"
LAYOUTS = [("center_single", "center\nsingle"), ("distribute_four", "2×2 grid"), ("distribute_nine", "3×3 grid"),
           ("left_center_single_right_center_single", "left-right"), ("up_center_single_down_center_single", "up-down"),
           ("in_center_single_out_center_single", "in-out"), ("in_distribute_four_out_center_single", "in-out grid")]


def said(chapter, text):
    """The number that a chapter gives as `text`; stops if the chapter does not contain it."""
    with open(f"docs/thesis/{chapter}.md", encoding="utf-8") as f:
        assert text in f.read(), f"{chapter} does not say '{text}'"
    return float(text.split("±")[0].strip(" %*|"))


def arrow(ax, p, q, color=INK, lw=1.0, rad=0.0, style="-|>", ls="-", size=8, z=5):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=size, color=color, lw=lw, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=z))


def box(ax, x, y, w, h, text="", fc="white", ec=INK, lw=0.8, fs=8, color=INK, weight="normal", round_=0.04, z=3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={round_}", fc=fc, ec=ec, lw=lw, zorder=z))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, fontweight=weight, zorder=z + 1,
                linespacing=1.25)


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, pad=4)


# ------------------------------------------------------------------------------------------------ Chapter 1
def fig_one_assumption():
    fig, ax = canvas(6.3, 2.62)
    u = 0.092                                             # inches per unit of the number line

    def line(x0, y, vals, answer, step, good, given=None, truth=None):
        ax.plot([x0, x0 + 29 * u], [y, y], color=LIGHT, lw=0.8, zorder=1)
        for t in range(0, 30, 5):
            ax.plot([x0 + t * u] * 2, [y - 0.03, y + 0.03], color=LIGHT, lw=0.8, zorder=1)
            ax.text(x0 + t * u, y - 0.075, str(t), ha="center", va="top", fontsize=6, color=MUTED)
        for v in vals:
            ax.add_patch(Circle((x0 + v * u, y), 0.034, fc=INK, ec=INK, zorder=4))
        color = INK if given else (BLUE if good else ORANGE)
        ax.add_patch(Circle((x0 + answer * u, y), 0.05, fc=color, ec="white", lw=0.8, zorder=5))
        arrow(ax, (x0 + vals[1] * u, y + 0.06), (x0 + answer * u, y + 0.07), color=color, rad=-0.75 if step == 1 else -0.5, lw=1.1, size=6)
        ax.text(x0 + (vals[1] + answer) / 2 * u, y + (0.15 if step == 1 else 0.2), f"+{step}", ha="center", va="bottom", fontsize=7.5, color=color)
        if truth:
            ax.add_patch(Circle((x0 + truth * u, y), 0.058, fc="white", ec=INK, lw=1.2, zorder=5))
            ax.text(x0 + truth * u, y + 0.1, f"correct: {truth}", ha="center", va="bottom", fontsize=7)

    for x0, name, a1, a2, step, truth in ((0.12, "The size grows by one", 5, 15, 1, None), (3.5, "The third number is the sum", 7, 17, 3, 27)):
        good = truth is None
        ax.text(x0, 2.55, name, fontsize=9, fontweight="bold", va="top")
        ax.text(x0, 2.2, f"training example: 3, 4, {a1}", fontsize=7.5, color=INK2, va="center")
        line(x0, 1.68, (3, 4), a1, step, True, given=True)
        ax.text(x0, 1.12, f"new puzzle: 13, 14, ?   the model answers {a2}", fontsize=7.5, color=INK2, va="center")
        line(x0, 0.6, (13, 14), a2, step, good, truth=truth)
        ax.text(x0, 0.12, "Right, without another example" if good else "Wrong, whatever the number of examples", fontsize=8,
                color=INK, va="center", fontweight="bold")
    ax.plot([3.18, 3.18], [0.05, 2.55], color=FAINT, lw=0.9)
    save(fig, "one_assumption")


# ------------------------------------------------------------------------------------------------ Chapter 2
def obj(t, size=4, color=4, yx=(0.5, 0.5), hw=1.0):
    return {"bbox": [yx[0], yx[1], hw, hw], "type": t, "size": size, "color": color, "angle": 3}


def fig_layouts_rules():
    fig, ax = canvas(6.3, 3.62)
    s, gap = 0.74, 0.178
    ax.text(0.02, 3.58, "Seven layouts", fontsize=9, fontweight="bold", va="top")
    for k, (cfg, name) in enumerate(LAYOUTS):
        panels, _, _ = T.read_iraven(cfg, {"distribute_four": 140, "distribute_nine": 12}.get(cfg, 6))
        x = 0.02 + k * (s + gap)
        draw_panel(ax, x, 2.58, s, max(panels[:3], key=len), cfg)
        ax.text(x + s / 2, 2.53, name, ha="center", va="top", fontsize=7, color=INK2, linespacing=1.1)
    ax.text(0.02, 2.12, "Four rules, each acting along the rows", fontsize=9, fontweight="bold", va="top")
    four = [(0.27, 0.27), (0.27, 0.73), (0.73, 0.27), (0.73, 0.73)]
    many = lambda n, t: [obj(t, 4, 5, four[i], 0.46) for i in range(n)]
    rules = [
        ("Constant", "same type", [[[obj(t)] for _ in range(3)] for t in (2, 1, 4)]),
        ("Progression", "size grows by one step", [[[obj(t, z + d)] for d in range(3)] for t, z in ((3, 0), (0, 2), (4, 1))]),
        ("Arithmetic", "numbers add up", [[many(a, t), many(b, t), many(a + b, t)] for t, a, b in ((1, 1, 2), (4, 2, 2), (0, 1, 1))]),
        ("Distribute Three", "same three types", [[[obj(t)] for t in row] for row in ((0, 1, 4), (4, 0, 1), (1, 4, 0))]),
    ]
    c, g = 0.43, 0.035
    for k, (name, what, rows) in enumerate(rules):
        x0 = 0.02 + k * 1.62
        ax.text(x0, 1.83, name, fontsize=8, va="center", fontweight="bold")
        ax.text(x0, 1.67, what, fontsize=7, va="center", color=INK2)
        for r, row in enumerate(rows):
            for j, objs in enumerate(row):
                draw_panel(ax, x0 + j * (c + g), 1.56 - (r + 1) * (c + g), c, objs, "center_single")
    save(fig, "layouts_rules")


# ------------------------------------------------------------------------------------------------ Chapter 3
def fig_remove_symmetry():
    fig, ax = canvas(6.3, 3.2)
    cols = [("Symmetry built in", ("W", "W"), None, "yes", "yes"), ("Labels", ("W", "W"), ("[1, 0]", "[0, 1]"), "yes", "no"),
            ("Separate weights", (r"$W_{\mathrm{left}}$", r"$W_{\mathrm{right}}$"), None, "no", "no")]
    for k, (name, w, tags, shared, exact) in enumerate(cols):
        x0 = 0.05 + k * 2.14
        ax.text(x0, 3.17, name, fontsize=9, fontweight="bold", va="top")
        px, s = x0 + 0.36, 1.12                            # a panel of the layout left-right
        ax.add_patch(Rectangle((px, 2.2), s, 0.66, fc="white", ec=INK, lw=0.9))
        ax.plot([px + s / 2] * 2, [2.2, 2.86], color=INK, lw=0.6)
        for j, (t, col) in enumerate(((0, 3), (4, 6))):
            xc = px + s * (0.25 + 0.5 * j)
            own = k == 2 and j == 1
            draw_entity(ax, xc - 0.27, 2.26, 0.54, obj(t, 4, col), 0.6)
            arrow(ax, (xc, 2.17), (xc, 1.86), color=INK2, lw=0.9)
            box(ax, xc - 0.24, 1.55, 0.48, 0.29, w[j], fc=PALE_ORANGE if own else PALE_BLUE, ec=ORANGE if own else BLUE, fs=8.5)
            arrow(ax, (xc, 1.53), (xc, 1.24), color=INK2, lw=0.9)
            ax.add_patch(Circle((xc, 1.16), 0.07, fc="white", ec=INK, lw=0.9))
            if tags:
                side = -1 if j == 0 else 1
                xt = xc + side * 0.5
                box(ax, xt - 0.2, 1.94, 0.4, 0.18, tags[j], fc="white", ec=ORANGE, fs=6.8, round_=0.02)
                arrow(ax, (xt - side * 0.21, 2.03), (xc + side * 0.02, 2.03), color=ORANGE, lw=0.9, size=6)
        if w[0] == w[1]:
            ax.text(px + s / 2, 1.695, "=", ha="center", va="center", fontsize=8, color=BLUE, fontweight="bold", zorder=5)
        for y, what, val in ((0.66, "weights shared", shared), (0.38, "exactly equivariant", exact)):
            ax.add_patch(Circle((x0 + 0.06, y), 0.05, fc=BLUE if val == "yes" else "white", ec=BLUE if val == "yes" else ORANGE, lw=1.2))
            ax.text(x0 + 0.18, y, f"{what}: {val}", fontsize=8, va="center")
        if k:
            ax.plot([x0 - 0.13] * 2, [0.27, 3.15], color=FAINT, lw=0.9)
    save(fig, "remove_symmetry")


def number_row(ax, x, y, vals, side=0.27, hot=None, fs=7.5, colors=None):
    for i, v in enumerate(vals):
        c = (colors or {}).get(i)
        ax.add_patch(Rectangle((x + i * side, y), side, side, fc=c[0] if c else "white", ec=c[1] if c else INK2, lw=1.3 if c else 0.6, zorder=4 if c else 3))
        ax.text(x + (i + 0.5) * side, y + side / 2, str(v), ha="center", va="center", fontsize=fs, zorder=6)


def fig_three_cases():
    fig, ax = canvas(6.3, 3.05)
    cases = [("Data symmetry", "Exchange rows 1 and 2", "in", "The same answer:\nsaves training data",
              [(1, 2, 3), (6, 7, 8), (4, 5, 6)], [(6, 7, 8), (1, 2, 3), (4, 5, 6)], BLUE),
             ("Out of support", "Exchange columns 1 and 2", "out", "Never generated:\ncannot contradict the data",
              [(1, 2, 3), (6, 7, 8), (4, 5, 6)], [(2, 1, 3), (7, 6, 8), (5, 4, 6)], INK2),
             ("Conflict", "Add 10 to all values", "in", "Another answer:\na ceiling on accuracy",
              [(1, 2, 3), (6, 7, 13), (4, 5, 9)], [(11, 12, 23), (16, 17, 33), (14, 15, 29)], ORANGE)]
    side = 0.25
    for k, (name, what, where, verdict, before, after, color) in enumerate(cases):
        x0 = 0.05 + k * 2.14
        ax.text(x0, 3.02, name, fontsize=9, fontweight="bold", va="top")
        ax.text(x0, 2.78, what, fontsize=7.5, color=INK2, va="top")
        ax.add_patch(Ellipse((x0 + 0.72, 2.12), 1.42, 0.82, fc="#f3f3f1", ec=LIGHT, lw=0.8, zorder=1))
        ax.text(x0 + 0.72, 1.795, "generated puzzles", fontsize=6.3, color=MUTED, ha="center", va="center")
        p, q = (x0 + 0.38, 2.12), ((x0 + 1.06, 2.2) if where == "in" else (x0 + 1.72, 2.3))
        ax.add_patch(Circle(p, 0.065, fc=INK, ec="white", zorder=6))
        ax.add_patch(Circle(q, 0.065, fc=INK if name == "Data symmetry" else ("white" if where == "out" else ORANGE), ec=INK if where == "out" else "white",
                            lw=1.0, ls="--" if where == "out" else "-", zorder=6))
        arrow(ax, (p[0] + 0.08, p[1] + 0.03), (q[0] - 0.09, q[1] + 0.02), color=INK2, rad=-0.25, size=7)
        for r in range(3):
            y = 1.36 - r * side
            q3 = r == 2
            shown = lambda rows: rows[r]
            number_row(ax, x0, y, shown(before), side, colors={2: (PALE_BLUE, BLUE)} if q3 else None, fs=7)
            ok = name == "Data symmetry"
            cells = {2: ((PALE_BLUE, BLUE) if ok else ("white", LIGHT) if where == "out" else (PALE_ORANGE, ORANGE))} if q3 else None
            number_row(ax, x0 + 1.12, y, shown(after), side, colors=cells, fs=7)
        arrow(ax, (x0 + 0.81, 1.24), (x0 + 1.07, 1.24), color=INK2, size=7)
        if name == "Conflict":
            ax.text(x0 + 1.12 + 2.5 * side, 0.8, "not 19", fontsize=6.8, ha="center", va="top", color=INK)
        ax.text(x0, 0.52, verdict, fontsize=8, va="top", linespacing=1.3)
        if k:
            ax.plot([x0 - 0.12] * 2, [0.12, 3.0], color=FAINT, lw=0.9)
    save(fig, "three_cases")


def table_axes(ax, title, sub):
    ax.set_xlim(-1, 51)
    ax.set_ylim(-1, 51)
    ax.set_aspect("equal")
    ax.set_xticks([0, 25, 50])
    ax.set_yticks([0, 25, 50])
    ax.tick_params(length=2, pad=2, labelsize=7)
    for s in ax.spines.values():
        s.set_color(LIGHT)
    ax.set_title(title, loc="left", fontsize=9, fontweight="bold", pad=17)
    ax.text(0, 1.025, sub, transform=ax.transAxes, fontsize=7.5, color=INK2, va="bottom")


def fig_orbits():
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.62))
    a0, b0 = 10, 24
    for ax, rule in zip(axes, ("midpoint", "sum")):
        rows = [r[:3] for r in R.table_rows(rule)]
        c0 = dict(((a, b), c) for a, b, c in rows)[(a0, b0)]
        orbit = [(a, b, c) for a, b, c in rows if b - a == b0 - a0]
        right = [(a, b) for a, b, c in orbit if c - b == c0 - b0]
        wrong = [(a, b) for a, b, c in orbit if c - b != c0 - b0]
        other = [(a, b) for a, b, c in rows if b - a != b0 - a0]
        ax.scatter(*zip(*other), marker="s", s=5.2, color="#e2e2de", lw=0, zorder=2)
        if wrong:
            ax.scatter(*zip(*wrong), marker="s", s=15, color=ORANGE, lw=0, zorder=3)
        ax.scatter(*zip(*right), marker="s", s=15, color=BLUE, lw=0, zorder=4)
        ax.scatter([a0], [b0], marker="o", s=62, facecolors="none", edgecolors=INK, lw=1.3, zorder=6)
        name = "Midpoint" if rule == "midpoint" else "Sum"
        table_axes(ax, f"{name}: {len(right)} of {len(orbit)} rows right", f"trained on one row, {a0}, {b0}, {c0}")
        ax.set_xlabel("first number, a", fontsize=8)
        print(f"  {rule}: orbit of step {b0 - a0} has {len(orbit)} rows, {len(right)} right; table {len(rows)} rows, "
              f"{len({b - a for a, b, c in rows})} steps")
    axes[0].set_ylabel("second number, b", fontsize=8)
    axes[0].annotate("training row", xy=(a0 + 1.3, b0 - 1.0), xytext=(25, 9), fontsize=7.5, va="center", zorder=8,
                     bbox=dict(fc="white", ec="none", pad=1.5), arrowprops=dict(arrowstyle="-", color=INK, lw=0.7, shrinkB=2))
    h = [plt.Line2D([], [], ls="none", marker="s", ms=6, mfc=c, mec="none") for c in (BLUE, ORANGE, "#d3d3ce")]
    fig.legend(h, ["same orbit, answered correctly", "same orbit, answered incorrectly", "other orbits, still unknown"], loc="lower center", ncol=3,
               frameon=False, fontsize=7.5, handletextpad=0.3, columnspacing=1.6, bbox_to_anchor=(0.5, -0.015))
    fig.tight_layout(rect=(0, 0.075, 1, 1), w_pad=2.2)
    save(fig, "orbits")


def fig_coverage():
    train = R.rows(TWINS, 0, 100, False)
    unseen = R.rows(TWINS, 6300, 1000, False)
    table = [r[:3] for r in R.table_rows("midpoint")]
    fig, axes = plt.subplots(1, 4, figsize=(6.3, 2.2))
    kinds = [("table", "None"), ("diagonal", "Shift"), ("doubling", "Shift and doubling"), ("scaling", "Shift and scaling")]
    ch3 = "ch3_pricing_proofs"
    for ax, (kind, name), given in zip(axes, kinds, ("5.0%", "80.0%", "94.3%", "100.0%")):
        seen = {R.ORBIT[kind](a, b) for a, b, _ in train}
        known = [(a, b) for a, b, _ in table if R.ORBIT[kind](a, b) in seen]
        rest = [(a, b) for a, b, _ in table if R.ORBIT[kind](a, b) not in seen]
        got = 100 * np.mean([R.ORBIT[kind](a, b) in seen for a, b, _ in unseen])
        assert abs(got - said(ch3, given)) < 0.06, (kind, got)
        orbits = len({R.ORBIT[kind](a, b) for a, b, _ in table})
        if rest:
            ax.scatter(*zip(*rest), marker="s", s=1.5, color="#dcdcd8", lw=0, zorder=2)
        ax.scatter(*zip(*known), marker="s", s=1.9, color=BLUE, lw=0, zorder=3)
        ax.scatter([a for a, _, _ in train], [b for _, b, _ in train], marker="o", s=5, color=INK, lw=0, zorder=4)
        table_axes(ax, "", "")
        ax.set_title(name, loc="left", fontsize=8, fontweight="bold", pad=15)
        ax.text(0, 1.03, f"{orbits:,} orbit{'s' if orbits > 1 else ''}, {given.replace('.0', '')} solved", transform=ax.transAxes, fontsize=6.9, color=INK2, va="bottom")
        ax.set_xlabel("a", fontsize=8, labelpad=1)
        if ax is not axes[0]:
            ax.set_yticklabels([])
        print(f"  {name}: {orbits} orbits, {len(known)} of {len(table)} table rows known, {got:.1f}% of the unseen rows")
    axes[0].set_ylabel("b", fontsize=8, labelpad=0)
    h = [plt.Line2D([], [], ls="none", marker="o", ms=3.4, mfc=INK, mec="none"), plt.Line2D([], [], ls="none", marker="s", ms=5, mfc=BLUE, mec="none"),
         plt.Line2D([], [], ls="none", marker="s", ms=5, mfc="#dcdcd8", mec="none")]
    fig.legend(h, [f"training row ({len(train)} in 100 puzzles)", "determined by them", "still unknown"], loc="lower center", ncol=3, frameon=False,
               fontsize=7.5, handletextpad=0.3, columnspacing=1.6, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=0.6)
    save(fig, "coverage")


# ------------------------------------------------------------------------------------------------ Chapter 4
def code(objs):
    """The 62 numbers of a panel (4.1): thermometer codes of type, size and colour averaged, the number, 22 positions."""
    therm = lambda v: (np.arange(10) < v).astype(float)
    pos = np.zeros(22)
    for o in objs:
        pos[o["slot"]] = 1                                 # the four places of the 2x2 grid, slots 1 to 4
    return [np.mean([therm(o[k]) for o in objs], axis=0) for k in ("type", "size", "color")] + [therm(len(objs)), pos]


def draw_code(ax, x, y, vec, h, w):
    for i, v in enumerate(vec):
        ax.add_patch(Rectangle((x + i * w, y), w, h, fc=str(1 - 0.85 * v), ec="#c9c9c4", lw=0.25, zorder=4))


def fig_pipeline():
    cfg, idx, split = T.PUZZLE
    panels, _, answer = T.read_iraven(cfg, idx, split)
    fig, ax = canvas(6.3, 3.3)
    head = lambda x, t, y=3.26: ax.text(x, y, t, fontsize=8, fontweight="bold", va="top")
    head(0.03, "Eight context panels")
    draw_matrix(ax, panels, cfg, 0.03, 3.02, 0.43, 0.035)
    arrow(ax, (1.47, 2.33), (1.66, 2.33), lw=1.1)
    box(ax, 1.69, 2.08, 0.72, 0.5, "SlotViT", fc=PALE_BLUE, ec=BLUE, fs=8.5)
    ax.text(2.05, 2.02, "or labels", fontsize=6.8, color=INK2, ha="center", va="top")
    arrow(ax, (2.44, 2.33), (2.63, 2.33), lw=1.1)
    head(2.68, "Object lists")
    rows = [("panel", "place", "type", "size", "colour")]
    for p in range(4):
        rows += [(str(p + 1), str(o["slot"]), T.TYPES[o["type"]], str(o["size"]), str(o["color"])) for o in panels[p]]
    rows = rows[:7] + [("…",) * 5]
    xs = (2.70, 3.04, 3.36, 3.94, 4.24)
    for r, row in enumerate(rows):
        for x, t in zip(xs, row):
            ax.text(x, 2.93 - r * 0.155, t, fontsize=6.7, color=MUTED if r == 0 else INK, va="center")
    arrow(ax, (4.66, 2.33), (4.85, 2.33), lw=1.1)
    box(ax, 4.88, 2.08, 0.82, 0.5, "facet\nmodel", fc=PALE_BLUE, ec=BLUE, fs=8.5)
    # down to the prediction
    arrow(ax, (5.29, 2.05), (5.29, 1.50), lw=1.1)
    head(3.02, "Predicted panel, 62 numbers", 1.72)
    w, x = 0.047, 3.02
    for vec, name in zip(code(panels[8 + answer]), ("type", "size", "colour", "number", "places")):
        draw_code(ax, x, 1.24, vec, 0.2, w)
        ax.text(x + len(vec) * w / 2, 1.2, name, fontsize=6.6, color=INK2, ha="center", va="top")
        x += len(vec) * w + 0.05
    # the candidates, only for scoring
    ax.plot([0.03, 6.27], [0.94, 0.94], color=LIGHT, lw=0.8, ls=(0, (3, 2)))
    head(1.05, "Only at evaluation: the nearest candidate", 0.89)
    s = 0.5
    for k in range(8):
        xk = 0.03 + k * (s + 0.12)
        draw_panel(ax, xk, 0.13, s, panels[8 + k], cfg, frame=2.0 if k == answer else 0.6)
        ax.text(xk + s / 2, 0.09, str(k + 1), fontsize=6.5, ha="center", va="top", color=INK if k == answer else INK2, fontweight="bold" if k == answer else "normal")
    xa = 0.03 + answer * (s + 0.12) + s / 2
    ax.plot([2.94, xa], [1.34, 1.34], color=BLUE, lw=1.1)
    arrow(ax, (xa, 1.345), (xa, 0.66), color=BLUE, lw=1.1)
    ax.text(5.15, 0.38, f"answer:\ncandidate {answer + 1}", fontsize=8, va="center", linespacing=1.3)
    save(fig, "pipeline")
    print(f"  puzzle {idx}, answer {answer + 1}")


def fig_what_is_a_node():
    ch5 = "ch5_solver_results"
    fig, ax = canvas(6.3, 2.75)
    things = [obj(0, 5, 3, (0.28, 0.28), 0.5), obj(4, 4, 7, (0.72, 0.72), 0.5)]
    ax.text(0.03, 2.71, "A panel", fontsize=9, fontweight="bold", va="top")
    draw_panel(ax, 0.03, 1.32, 1.05, things, "distribute_four")
    names = ("type", "size", "colour")
    cols = [("One vector", "MLP", said(ch5, "25.5 ± 0.6"), said(ch5, "72.4 ± 1.0")),
            ("One node per object", "Object GNN", said(ch5, "28.8 ± 0.7"), said(ch5, "90.3 ± 0.9")),
            ("One node per attribute", "Attribute GNN A", said(ch5, "85.5 ± 1.2"), said(ch5, "95.1 ± 0.6"))]
    for k, (name, model, low, full) in enumerate(cols):
        x0 = 1.42 + k * 1.68
        ax.plot([x0 - 0.14] * 2, [0.05, 2.7], color=FAINT, lw=0.9)
        ax.text(x0, 2.71, name, fontsize=9, fontweight="bold", va="top")
        if k == 0:
            for i in range(12):
                ax.add_patch(Rectangle((x0 + 0.08 + i * 0.105, 1.74), 0.105, 0.24, fc=str(0.95 - 0.12 * ((i * 5) % 6)), ec="white", lw=0.5))
            ax.add_patch(Rectangle((x0 + 0.08, 1.74), 12 * 0.105, 0.24, fill=False, ec=INK, lw=0.9))
        elif k == 1:
            for j, th in enumerate(things):
                c = (x0 + 0.38 + j * 0.72, 1.86)
                ax.add_patch(Circle(c, 0.28, fc="white", ec=INK, lw=0.9, zorder=2))
                draw_entity(ax, c[0] - 0.24, c[1] - 0.24, 0.48, dict(th, bbox=[0.5, 0.5, 0.8, 0.8]), 0.6)
        else:
            for i, at in enumerate(names):
                xc = x0 + 0.24 + i * 0.5
                ax.text(xc, 2.36, at, fontsize=7, ha="center", va="center", color=INK2)
                for j, th in enumerate(things):
                    c = (xc, 2.08 - j * 0.5)
                    ax.add_patch(Circle(c, 0.17, fc=PALE_BLUE, ec=BLUE, lw=0.9, zorder=2))
                    e = {"type": obj(th["type"], 3, 0), "size": obj(3 if j == 0 else 2, 0, 0), "colour": obj(1, 3, th["color"])}[at]
                    if at == "size":
                        ax.text(*c, str(th["size"]), fontsize=8, ha="center", va="center", zorder=4)
                    else:
                        draw_entity(ax, c[0] - 0.14, c[1] - 0.14, 0.28, e, 0.6)
        ax.text(x0, 1.2, model, fontsize=8, va="center", color=INK2)
        for y, what, v in ((0.86, "300 puzzles per layout", low), (0.36, "6,000 puzzles per layout", full)):
            ax.text(x0, y + 0.13, what, fontsize=6.8, color=MUTED, va="center")
            ax.add_patch(Rectangle((x0, y - 0.08), 1.08, 0.13, fc="#eeeeeb", ec="none"))
            ax.add_patch(Rectangle((x0, y - 0.08), 1.08 * v / 100, 0.13, fc=BLUE if k == 2 else "#8d8d88", ec="none"))
            ax.text(x0 + 1.13, y - 0.015, f"{v:.1f}%", fontsize=7.5, va="center")
    ax.text(0.03, 0.87, "matched\naccuracy", fontsize=7.5, color=INK2, va="center", linespacing=1.25)
    save(fig, "what_is_a_node")


# ------------------------------------------------------------------------------------------------ Chapter 5
def fig_what_closes_gap():
    ch5 = "ch5_solver_results"
    bars = [("ViT, width 224", "images only", said(ch5, "15.6 (0.2)".split(" (")[0]), None, 0),
            ("Recognizer + Transformer", "objects recognised", said(ch5, "18.9"), None, 0),
            ("MLP", "labels, one vector", said(ch5, "25.5 ± 0.6"), 0.6, 0),
            ("Object GNN", "graph of objects", said(ch5, "28.8 ± 0.7"), 0.7, 0),
            ("Per-attribute MLP", "one network per attribute", said(ch5, "56.2 ± 0.3"), 0.3, 1),
            ("Attribute GNN A", "graph of attributes, shared weights", said(ch5, "85.5 ± 1.2"), 1.2, 1),
            ("Attribute GNN B", "exact symmetries", said(ch5, "86.8 ± 1.1"), 1.1, 1),
            ("Facet model", "logical template", said(ch5, "90.4 ± 0.3"), 0.3, 1)]
    fig, ax = plt.subplots(figsize=(6.3, 3.1))
    ys = [7.6, 6.6, 5.6, 4.6, 3.0, 2.0, 1.0, 0.0]
    for y, (name, what, v, sd, split) in zip(ys, bars):
        ax.barh(y, v, height=0.68, color=BLUE if split else "#9a9a95", zorder=3)
        if sd:
            ax.errorbar(v, y, xerr=sd, color=INK, capsize=2, elinewidth=0.9, capthick=0.9, zorder=4)
        ax.text(v + (2.6 if sd else 1.4), y, f"{v:.1f}", va="center", fontsize=8)
        ax.text(-1.5, y + 0.2, name, ha="right", va="center", fontsize=8)
        ax.text(-1.5, y - 0.25, what, ha="right", va="center", fontsize=6.6, color=MUTED)
    ax.axvline(12.5, color=INK2, lw=0.9, ls=(0, (3, 2)), zorder=5)
    ax.text(13.3, 8.32, "chance", fontsize=7, color=INK2, va="center")
    ax.axhline(3.8, xmin=-0.42, color=LIGHT, lw=0.8, clip_on=False)
    ax.text(100, 6.6, "attributes mixed in\none representation", ha="right", va="center", fontsize=8, color=INK2, linespacing=1.3)
    ax.text(100, 3.2, "attributes kept apart", ha="right", va="center", fontsize=8, color=BLUE if False else INK2)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.55, 8.6)
    ax.set_yticks([])
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("matched accuracy on unseen puzzles (%), 300 training puzzles per layout")
    ax.grid(axis="x", color=FAINT, lw=0.6)
    ax.set_axisbelow(True)
    clean(ax)
    ax.spines["left"].set_visible(False)
    fig.subplots_adjust(left=0.33, right=0.985, top=0.99, bottom=0.17)
    save(fig, "what_closes_gap")


# ------------------------------------------------------------------------------------------------ Chapter 6
def dumbbells(ax, rows, left, right, xlim, note=None):
    """rows: (name, value before, value after, symmetric?)."""
    n = len(rows)
    for i, (name, before, after, sym) in enumerate(rows):
        y = n - 1 - i
        color = BLUE if sym else ORANGE
        if abs(before - after) > 0.8:
            ax.annotate("", xy=(after, y), xytext=(before, y), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6, shrinkA=3, shrinkB=2, mutation_scale=9))
        if before == after:
            ax.scatter([after], [y], s=34, color=color, zorder=5)
            ax.text(after - 1.8, y, f"{after:.1f}", ha="right", va="center", fontsize=7.5)
            ax.text(after + 1.8, y, "unchanged", ha="left", va="center", fontsize=7.5, color=INK2)
        else:
            ax.scatter([before], [y], s=34, facecolors="white", edgecolors=INK, lw=1.1, zorder=4)
            ax.scatter([after], [y], s=34, color=color, zorder=5)
            ax.text(min(before, after) - 1.8, y, f"{after:.1f}", ha="right", va="center", fontsize=7.5)
            ax.text(max(before, after) + 1.8, y, f"{before:.1f}", ha="left", va="center", fontsize=7.5, color=INK2)
        ax.text(xlim[0] - 1.5, y, name, ha="right", va="center", fontsize=8)
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_yticks([])
    ax.grid(axis="x", color=FAINT, lw=0.6)
    ax.set_axisbelow(True)
    clean(ax)
    ax.spines["left"].set_visible(False)
    h = [plt.Line2D([], [], ls="none", marker="o", ms=5.5, mfc="white", mec=INK, mew=1.1), plt.Line2D([], [], ls="none", marker="o", ms=5.5, mfc=BLUE, mec=BLUE),
         plt.Line2D([], [], ls="none", marker="o", ms=5.5, mfc=ORANGE, mec=ORANGE)]
    return h, [left, right + " (symmetry built in)", right + " (no exact symmetry)"]


def fig_held_out():
    ch6 = "ch6_symmetry_buys_costs"
    fig = plt.figure(figsize=(6.3, 2.75))
    ax = fig.add_axes([0.012, 0.2, 0.27, 0.68])
    ax.set_xlim(0, 3)
    ax.set_ylim(4.0, -0.05)
    ax.axis("off")
    rules = ("Constant", "Progression", "Arithmetic", "Distribute")
    for r, rule in enumerate(rules):
        ax.text(-0.02 + 0.88, r + 0.5, rule, ha="right", va="center", fontsize=7.2, color=INK2)
        for c in range(3):
            x = 0.95 + c * 0.68
            hole, never = (r, c) == (1, 1), (r, c) == (2, 0)
            ax.add_patch(Rectangle((x, r + 0.08), 0.62, 0.84, fc="white" if hole or never else PALE_BLUE, ec=ORANGE if hole else (LIGHT if never else "white"),
                                   lw=1.8 if hole else 0.6, zorder=3))
            if hole:
                ax.text(x + 0.31, r + 0.5, "?", ha="center", va="center", fontsize=11, fontweight="bold", zorder=4)
            if never:
                ax.text(x + 0.31, r + 0.5, "–", ha="center", va="center", fontsize=9, color=MUTED, zorder=4)
    for c, at in enumerate(("type", "size", "colour")):
        ax.text(0.95 + c * 0.68 + 0.31, -0.05, at, ha="center", va="bottom", fontsize=7.2, color=INK2)
    fig.text(0.005, 0.985, "Seen in training", fontsize=9, fontweight="bold", va="top")
    fig.text(0.005, 0.12, "blue: rule and attribute occur together\n?: removed before training", fontsize=6.8, color=INK2, va="center", linespacing=1.35)
    fig.text(0.475, 0.985, "Exact size on the missing combination (%)", fontsize=9, fontweight="bold", va="top")
    ax = fig.add_axes([0.475, 0.245, 0.51, 0.655])
    rows = [("Facet model", said(ch6, "89.1 ± 0.7"), said(ch6, "88.6 ± 1.0"), True), ("Attribute GNN B", said(ch6, "87.4 ± 1.8"), said(ch6, "84.7 ± 0.6"), True),
            ("Facet model, labels", said(ch6, "88.9 ± 0.4"), said(ch6, "61.8 ± 6.8"), False),
            ("Attribute GNN A", said(ch6, "86.2 ± 0.4"), said(ch6, "35.4 ± 8.5"), False), ("Object GNN", said(ch6, "83.2%"), said(ch6, "20.6%"), False),
            ("MLP", said(ch6, "68.0%"), said(ch6, "19.7%"), False), ("ViT, width 224", said(ch6, "48.9%"), said(ch6, "18.5%"), False)]
    h, l = dumbbells(ax, rows, "trained with it", "trained without it", (0, 100))
    ax.set_xticks([0, 25, 50, 75, 100])
    fig.legend(h, l, loc="lower right", ncol=1, frameon=False, fontsize=7, handletextpad=0.2, bbox_to_anchor=(0.995, -0.03), labelspacing=0.25)
    ax.set_position([0.475, 0.31, 0.51, 0.59])
    save(fig, "held_out")


def fig_shortcut():
    ch6 = "ch6_symmetry_buys_costs"
    with open(T.IRAVENX) as f:
        data = json.load(f)
    # the regularity, counted: where the missing value of a Distribute row stands in rows 1 and 2
    places, total = collections.Counter(), 0
    for i in range(6000):
        s = data[str(i)]
        for att in R.ATTRS:
            if s["rules"][0][att] == "Distribute_Three":
                rows = [[int(p[0][att]) for p in s["rpm"][70 + 10 * r:80 + 10 * r]] for r in range(2)]
                missing = int(s["rpm"][99 + int(s["target"])][0][att])
                total += 1
                places[tuple(sorted(c + 1 for c in range(10) if rows[r][c] == missing) for r in range(2)).__repr__()] += 1
    print(f"  the missing value stands in (columns of row 1, columns of row 2): {places.most_common(3)} of {total}")
    puzzle, att = 1, "Type"
    shown = [[int(p[0][att]) for p in data[str(puzzle)]["rpm"][70 + 10 * r:80 + 10 * r]] for r in range(3)]
    missing = int(data[str(puzzle)]["rpm"][99 + int(data[str(puzzle)]["target"])][0][att])
    fig, ax = canvas(6.3, 4.35)
    side = 0.292
    spots = [(0, 1), (1, 0)]                               # row 1, column 2 and row 2, column 1
    assert all(shown[r][c] == missing for r, c in spots)
    for k, (title, order) in enumerate((("As generated", (0, 1)), ("Rows 1 and 2 exchanged", (1, 0)))):
        x0 = 0.03 + k * 3.26
        ax.text(x0, 4.31, title, fontsize=9, fontweight="bold", va="top")
        rows = [shown[order[0]], shown[order[1]], shown[2][:9] + ["?"]]
        for r, row in enumerate(rows):
            marks = {}
            for (rr, cc) in spots:
                if rr == r:
                    marks[cc] = (PALE_BLUE, BLUE) if row[cc] == missing else (PALE_ORANGE, ORANGE)
            number_row(ax, x0, 3.75 - r * (side + 0.05), row, side, fs=7.2, colors=marks)
        found = [rows[r][c] for r, c in spots]
        text = f"The marked places hold {found[0]}, the answer." if found[0] == found[1] == missing else f"The same places hold {found[0]} and {found[1]}. The answer is still {missing}."
        ax.text(x0, 2.93, text, fontsize=7.8, va="center")
    rows = [("Copy links, content-based gates", said(ch6, "93.7 ± 1.3"), said(ch6, "93.7 ± 1.3"), True), ("Facet model", said(ch6, "87.4 ± 1.8"), said(ch6, "87.4 ± 1.8"), True),
            ("Attribute GNN B", said(ch6, "85.8%"), said(ch6, "85.8%"), True),
            ("Copy links, one gate per panel", said(ch6, "97.7 ± 0.6"), round(np.mean([said(ch6, "60.0%"), said(ch6, "58.8%"), said(ch6, "59.9%")]), 1), False),
            ("Attribute GNN A", said(ch6, "95.0%"), said(ch6, "55.5"), False), ("MLP", said(ch6, "84.4%"), said(ch6, "47.7"), False),
            ("Object GNN", said(ch6, "84.0%"), said(ch6, "52.7"), False), ("ViT, width 64", said(ch6, "52.9%"), said(ch6, "38.5"), False)]
    ax.text(0.03, 2.66, "Accuracy of trained models (matched, %)", fontsize=9, fontweight="bold", va="top")
    bx = fig.add_axes([0.31, 0.135, 0.67, 0.43])
    h, l = dumbbells(bx, rows, "as generated", "rows exchanged", (25, 108))
    bx.set_xticks([25, 50, 75, 100])
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7.3, handletextpad=0.2, columnspacing=1.4, bbox_to_anchor=(0.5, -0.005))
    save(fig, "shortcut")


# ------------------------------------------------------------------------------------------------ Chapter 7
def fig_rows_answered():
    with open(TWINS) as f:
        data = json.load(f)
    train = R.rows(TWINS, 0, 100, False)
    steps = {b - a for a, b, _ in train}
    rows = []
    for i in range(1000):
        p = data[str(6300 + i)]
        for k, att in enumerate(R.ATTRS):
            if p["rules"][0][att] == "Arithmetic":
                v = lambda j: int(p["rpm"][j][0][att])
                rows.append((i, k, v(6), v(7), int(p["rpm"][8 + int(p["target"])][0][att])))
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.62))
    for ax, model, name in zip(axes, ("shared", "pervalue"), ("With the shift symmetry", "Without it")):
        outs = []
        for s in (1, 2, 3):
            with open(f"experiments/twins_eval/{model}_midpoint_n100_selexact_s{s}.json") as f:
                outs.append(json.load(f))
        hits = np.array([[o[i][k] == c for o in outs] for i, k, a, b, c in rows])
        new = np.array([b - a not in steps for _, _, a, b, _ in rows])
        A, B_ = np.array([r[2] for r in rows]), np.array([r[3] for r in rows])
        right = hits.sum(1) >= 2
        print(f"  {model}: exact {100 * hits.mean():.1f}% over three seeds; rows with a new step {new.sum()}, answered by any seed {int(hits[new].any(1).sum())}; "
              f"right in at least two seeds {right.sum()} of {len(rows)}")
        for d in sorted({b - a for _, _, a, b, _ in rows} | steps):
            if model == "shared" and d in steps:
                ax.plot([max(0, -d), min(50, 50 - d)], [max(0, d), min(50, 50 + d)], color="#dfe9f5", lw=2.6, zorder=1, solid_capstyle="butt")
        kinds = [(right, "o", BLUE, BLUE, 9), (~right & ~new, "o", "white", "#8d8d88", 8), (~right & new, "x", ORANGE, ORANGE, 13)] if model == "shared" else \
                [(right, "o", BLUE, BLUE, 9), (~right, "o", "white", "#8d8d88", 8)]
        for m, mk, fc, ec, sz in kinds:
            ax.scatter(A[m], B_[m], marker=mk, s=sz, zorder=3, lw=1.0 if mk == "x" else 0.7, **({"color": ec} if mk == "x" else {"facecolors": fc, "edgecolors": ec}))
        table_axes(ax, name, f"{100 * hits.mean():.1f}% of the 505 unseen rows")
        ax.set_xlabel("first number, a", fontsize=8)
    ch7 = "ch7_sum_midpoint"
    said(ch7, "60.3 ± 2.7"), said(ch7, "5.0 ± 0.5")
    axes[0].set_ylabel("second number, b", fontsize=8)
    h = [plt.Line2D([], [], ls="none", marker="o", ms=4, mfc=BLUE, mec=BLUE), plt.Line2D([], [], ls="none", marker="o", ms=4, mfc="white", mec="#8d8d88"),
         plt.Line2D([], [], ls="none", marker="x", ms=4.5, mec=ORANGE, mew=1.1), plt.Line2D([], [], color="#cfdff0", lw=3)]
    fig.legend(h, ["answered correctly", "answered incorrectly", "incorrect, and the step is new", "steps b − a seen in training"], loc="lower center", ncol=4, frameon=False,
               fontsize=7.2, handletextpad=0.5, columnspacing=1.0, handlelength=1.3)
    fig.tight_layout(rect=(0, 0.055, 1, 1), w_pad=2.2)
    save(fig, "rows_answered")


def fig_value_tiles():
    ch7 = "ch7_sum_midpoint"
    for t in ("97.5 / 92.8 / 22.9 / 39.6", "**100 / 100 / 100** / 10.3 ± 0.3", "0.6% (*1–5%*)"):
        with open(f"docs/thesis/{ch7}.md", encoding="utf-8") as f:
            assert t in f.read(), t
    names = ["Thermometer codes", "Unnamed values", "Unnamed values and\naddition facts"]
    blocks = [("Values 0–50, as in training", [[97.5, 92.8, 22.9, 39.6], [100, 100, 100, 10.3], [100, 100, 100, 100]]),
              ("Values 0–1,000, never seen", [None, [100, 100, 100, 0.6], [100, 100, 100, 100]])]
    fig, ax = canvas(6.3, 2.05)
    w, h, g = 0.53, 0.36, 0.03
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#a9cdf5", BLUE])
    for b, (title, rows) in enumerate(blocks):
        x0 = 1.42 + b * 2.46
        ax.text(x0, 2.02, title, fontsize=8.5, fontweight="bold", va="top")
        for c, rule in enumerate(("Const.", "Progr.", "Distr.", "Arithm.")):
            ax.text(x0 + c * (w + g) + w / 2 + (0.08 if c == 3 else 0), 1.73, rule, fontsize=7.5, ha="center", va="center", color=INK2)
        ax.plot([x0, x0 + 3 * w + 2 * g], [1.6, 1.6], color=INK2, lw=0.9)
        ax.text(x0 + 1.5 * w + g, 1.53, "preserved by shifts", fontsize=6.6, ha="center", va="center", color=INK2)
        ax.plot([x0 + 3 * (w + g) + 0.08, x0 + 4 * w + 3 * g + 0.08], [1.6, 1.6], color=INK2, lw=0.9)
        ax.text(x0 + 3.5 * w + 3 * g + 0.08, 1.53, "not", fontsize=6.6, ha="center", va="center", color=INK2)
        for r, row in enumerate(rows):
            y = 1.43 - (r + 1) * (h + g)
            if row is None:
                ax.add_patch(Rectangle((x0, y), 4 * w + 3 * g + 0.08, h, fc="white", ec=LIGHT, lw=0.8, ls=(0, (3, 2))))
                ax.text(x0 + 2 * w + g, y + h / 2, "not applicable: no weights for values above 50", fontsize=6.4, ha="center", va="center", color=INK2)
                continue
            for c, v in enumerate(row):
                x = x0 + c * (w + g) + (0.08 if c == 3 else 0)
                ax.add_patch(Rectangle((x, y), w, h, fc=cmap(v / 100), ec=LIGHT, lw=0.5))
                ax.text(x + w / 2, y + h / 2, f"{v:g}", fontsize=8.5, ha="center", va="center", color="white" if v > 70 else INK, fontweight="bold" if v == 100 else "normal")
    for r, name in enumerate(names):
        ax.text(1.33, 1.43 - (r + 1) * (h + g) + h / 2, name, fontsize=8, ha="right", va="center", linespacing=1.15)
    save(fig, "value_tiles")


FIGURES = {n[4:]: f for n, f in list(globals().items()) if n.startswith("fig_")}


def main():
    names = sys.argv[1:] or list(FIGURES)
    unknown = [n for n in names if n not in FIGURES]
    if unknown:
        sys.exit(f"unknown figure(s) {unknown}; choose from {list(FIGURES)}")
    for name in names:
        print(name)
        FIGURES[name]()


if __name__ == "__main__":
    main()
