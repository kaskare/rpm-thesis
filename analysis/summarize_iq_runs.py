#!/usr/bin/env python3
"""Summarize all I-RAVEN-IQ runs (both PyTorch baselines / self-attention in experiments/iq_runs/
and PyNeuraLogic Facet runs in experiments/iq_facet_*) across overall accuracy, data regimes
(300 vs 3,000 puzzles/constellation), rule directions (row, col, diag, antidiag), 2D geometric
spatial rules, and symmetry transforms (rows12 vs outer matrix transpose).
"""
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_all_runs():
    runs = []
    for p in sorted(glob.glob(os.path.join(ROOT, "experiments", "iq_runs", "*", "best.json"))):
        d = json.load(open(p))
        a = d["args"]
        runs.append({
            "name": os.path.basename(os.path.dirname(p)),
            "data": a.get("data", "iraven_iq"),
            "arch": a["arch"] + (f"_x{a.get('scale', 1):g}" if a.get("scale", 1) != 1 else ""),
            "filter": (f"only:{a['train_dirs']}" if a.get("train_dirs") else
                       (f"hold:{a['hold_dir']}" if a.get("hold_dir") else "all")),
            "n_train": a.get("n_train") or (6000 if a.get("data") == "iraven" else 3000),
            "seed": a.get("seed", 0),
            "weights": d.get("weights", 0),
            "epoch": d["best"]["epoch"],
            "unseen": d["best"]["unseen"],
            "test": d.get("test"),
            "transforms": d.get("transforms", {}),
            "sym64": d.get("symmetries_random_weights", {}),
        })
    for p in sorted(glob.glob(os.path.join(ROOT, "experiments", "iq_facet_*", "best.json"))):
        d = json.load(open(p))
        a = d["args"]
        arch = "facet-pynl-norows" if a.get("no_rows") else "facet-pynl"
        runs.append({
            "name": os.path.basename(os.path.dirname(p)),
            "data": a.get("data", "iraven_iq"),
            "arch": arch,
            "filter": "all",
            "n_train": a.get("n", 1000),
            "seed": a.get("seed", 0),
            "weights": 266528,
            "epoch": d["epoch"],
            "unseen": d["unseen"],
            "test": d.get("test"),
            "transforms": d.get("transforms", {}),
            "sym64": {},
        })
    return runs


def main():
    runs = load_all_runs()
    if not runs:
        print("No completed runs found yet.")
        return

    order = [
        "facet-pynl", "facet-pynl-norows", "mlp", "gnn", "gnn_x4", "attr-rel", "attr-abs",
        "obj-tf", "obj-tf_x4", "facet-tf-pure", "facet-tf-abs", "facet-tf-abs_x4",
        "facet-tf-sym", "facet-tf-sym_x4", "facet-tf-grid", "facet-tf-grid_x4",
    ]
    runs.sort(key=lambda r: (r["data"], r["filter"], r["n_train"], order.index(r["arch"]) if r["arch"] in order else 99, r["seed"]))

    print("=== 1. Overall Accuracy & Transform Tests ===")
    hdr = f"{'data':<9} {'flt':<8} {'n/cfg':>5}  {'arch':<18} {'s':>1} {'weights':>7} {'ep':>3} | {'unseen M':>8} {'unseen E':>8} | {'test M':>7} {'test E':>7} | {'rows12 M':>8} {'transp M':>8}"
    print(hdr)
    print("-" * len(hdr))
    for r in runs:
        u = r["unseen"]
        t = r["test"]
        tr = r["transforms"]
        tm = f"{100*t['matched']:6.1f}%" if t else "    -  "
        te = f"{100*t['exact']:6.1f}%" if t else "    -  "
        r12 = f"{100*tr['rows12']['matched']:7.1f}%" if "rows12" in tr else "     -  "
        tp = f"{100*tr['transpose']['matched']:7.1f}%" if "transpose" in tr else "     -  "
        print(f"{r['data']:<9} {r['filter']:<8} {r['n_train']:5d}  {r['arch']:<18} {r['seed']:1d} {r['weights']:7d} {r['epoch']:3d} | "
              f"{100*u['matched']:7.1f}% {100*u['exact']:7.1f}% | {tm} {te} | {r12} {tp}")

    print("\n=== 2. Unseen Matched Accuracy by Puzzle Rule Axis ===")
    dirs = ["row", "col", "diag", "antidiag"]
    hdr2 = f"{'flt':<8} {'n/cfg':>5}  {'arch':<18} {'s':>1} | " + "  ".join(f"{d:>9}" for d in dirs)
    print(hdr2)
    print("-" * len(hdr2))
    for r in runs:
        if r["data"] != "iraven_iq":
            continue
        bd = r["unseen"].get("by_direction", {})
        vals = "  ".join(f"{100*bd[d]['matched']:8.1f}%" if d in bd else "       - " for d in dirs)
        print(f"{r['filter']:<8} {r['n_train']:5d}  {r['arch']:<18} {r['seed']:1d} | {vals}")

    print("\n=== 3. Unseen Matched Accuracy by 2D Spatial / Geometric Rule ===")
    prules = [
        "Rotate_90", "Rotate_180", "Slow_CW", "Slow_CCW",
        "Flip_H", "Flip_V", "Rot90_FlipH", "Rot90_FlipV",
        "Distribute_Three", "Set_XOR",
    ]
    short = ["Rot90", "Rot180", "SlowCW", "SlowCCW", "FlipH", "FlipV", "R90FlH", "R90FlV", "Dist3", "XOR"]
    hdr3 = f"{'flt':<8} {'n/cfg':>5}  {'arch':<18} {'s':>1} | " + " ".join(f"{s:>7}" for s in short)
    print(hdr3)
    print("-" * len(hdr3))
    for r in runs:
        if r["data"] != "iraven_iq":
            continue
        bp = r["unseen"].get("by_pos_rule", {})
        vals = " ".join(f"{100*bp[k]['matched']:6.1f}%" if k in bp else "     - " for k in prules)
        print(f"{r['filter']:<8} {r['n_train']:5d}  {r['arch']:<18} {r['seed']:1d} | {vals}")


if __name__ == "__main__":
    main()
