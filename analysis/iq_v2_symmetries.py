#!/usr/bin/env python3
"""Which transformations turn a puzzle of I-RAVEN-IQ v2.1 (I-RAVEN-Weave) into another puzzle that the rules of the dataset
solve, with the transformed answer? Nothing is trained: every transformation is applied to the nine panels (context and
answer), and the dataset's own solver (`completions`) is asked for the answer of the transformed context.

  matrix    the panels change places; where the missing place moves, another panel becomes the question
  panels    every panel is changed in the same way (reflected, recoloured, turned, ...)

A symmetry with 100% can be built into a model, or used to make more training puzzles, without teaching it anything wrong.

    python3 analysis/iq_v2_symmetries.py --per-type 200 --workers 16
"""
import argparse
import collections
import json
import multiprocessing
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "data_prep"))
import generate_iraven_iq_v2_1 as G

DATA = os.path.join(ROOT, "experiments/baselines/data/iraven_iq_v2_1.npz")
rc = lambda f: [3 * f(r, c)[0] + f(r, c)[1] for r in range(3) for c in range(3)]
MATRIX = {
    "transpose": rc(lambda r, c: (c, r)),
    "swap rows 1, 2": rc(lambda r, c: ((1, 0, 2)[r], c)),
    "swap columns 1, 2": rc(lambda r, c: (r, (1, 0, 2)[c])),
    "reverse the columns": rc(lambda r, c: (r, 2 - c)),
    "reverse rows and columns": rc(lambda r, c: (2 - r, 2 - c)),
    "shift the rows by one": rc(lambda r, c: ((r + 1) % 3, c)),
    "shift rows and columns by one": rc(lambda r, c: ((r + 1) % 3, (c + 1) % 3)),
    "shift rows and columns by two": rc(lambda r, c: ((r + 2) % 3, (c + 2) % 3)),
}
FIELD = {"type": 1, "size": 2, "colour": 3, "angle": 4, "mirror": 5}


def change(field, f):
    i = FIELD[field]
    return lambda p, cfg: tuple(o[:i] + (f(o[i]),) + o[i + 1:] for o in p)


def swap_components(p, cfg):
    pairs = {14: 15, 15: 14, 16: 17, 17: 16}
    return tuple(sorted((pairs[o[0]],) + o[1:] for o in p))


PANELS = {
    "reflect left-right": lambda p, cfg: G.panel_isometry(p, cfg, "flip_h"),
    "half turn": lambda p, cfg: G.panel_isometry(p, cfg, "rot180"),
    "quarter turn": lambda p, cfg: G.panel_isometry(p, cfg, "rot90_cw"),
    "exchange the two components": swap_components,
    "permute the types": change("type", lambda v: (2, 0, 4, 1, 3)[v]),
    "turn every shape by 45 degrees": change("angle", lambda v: (v + 1) % 8),
    "mirror every shape": change("mirror", lambda v: 1 - v),
    "reverse the sizes": change("size", lambda v: 5 - v),
    "reverse the colours": change("colour", lambda v: 9 - v),
    "shift the sizes, cyclic": change("size", lambda v: (v + 1) % 6),
    "shift the colours, cyclic": change("colour", lambda v: (v + 1) % 10),
}
TWO = ("left_center_single_right_center_single", "up_center_single_down_center_single")


def applies(name, cfg):
    if name == "quarter turn":
        return cfg not in TWO
    if name == "exchange the two components":
        return cfg in TWO
    if name in ("permute the types", "turn every shape by 45 degrees", "mirror every shape"):
        return cfg != "stroke_overlay"
    return True


def one(args):
    regime, cfg, grid = args
    out = {}
    for name, perm in MATRIX.items():
        g = [grid[i] for i in perm]
        out[name] = G.completions(g[:8], cfg) == {g[8]}
    for name, f in PANELS.items():
        if applies(name, cfg):
            g = [f(p, cfg) for p in grid]
            out[name] = G.completions(g[:8], cfg) == {g[8]}
    return regime, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-type", type=int, default=200)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    z = np.load(DATA, allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    vals, y, cfgs, reg = (z["unseen_" + k] for k in ("vals", "y", "cfg", "regime"))
    rng, jobs = np.random.RandomState(0), []
    for r, name in enumerate(meta["regimes"]):
        for i in rng.permutation(np.flatnonzero(reg == r))[: a.per_type]:
            p = [tuple(tuple(int(x) for x in o) for o in q if o[0] >= 0) for q in vals[i]]
            grid = p[:8] + [p[8 + int(y[i])]]
            assert G.completions(grid[:8], meta["constellations"][cfgs[i]]) == {grid[8]}
            jobs.append((name, meta["constellations"][cfgs[i]], grid))
    hit, n = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
    with multiprocessing.Pool(a.workers) as pool:
        for regime, out in pool.imap_unordered(one, jobs, chunksize=8):
            for name, ok in out.items():
                hit[name][regime] += ok
                n[name][regime] += 1
    short = {"Single_Axis_2D": "single", "Row_Col_2D_Split": "row+col", "Row_Col_2D_Joint": "joint", "Global_Symmetry": "whole",
             "Multi_Actor_Tracking": "moving", "Coupled_Conditional": "coupled", "Stroke_Boolean_Overlay": "sets"}
    print("%-34s %6s | " % ("still solved, with the answer moved", "all") + " ".join("%8s" % short[r] for r in meta["regimes"]))
    for name in list(MATRIX) + list(PANELS):
        tot = 100.0 * sum(hit[name].values()) / sum(n[name].values())
        print("%-34s %6.1f | " % (name, tot) + " ".join("%8s" % ("%.0f" % (100.0 * hit[name][r] / n[name][r]) if n[name][r] else "-") for r in meta["regimes"]))


if __name__ == "__main__":
    main()
