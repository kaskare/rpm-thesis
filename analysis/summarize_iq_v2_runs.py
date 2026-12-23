#!/usr/bin/env python3
"""Summarize all I-RAVEN-IQ-v2 runs across Tracks 1, 2, and 3 (`experiments/iq_v2_runs/*/best.json`).
Pure Python 3.6+ stdlib (runs anywhere, including sandbox).
"""
import argparse
import glob
import json
import os

REG_SHORT = [
    ("Single_Axis_2D", "1D_2D"),
    ("Row_Col_2D_Split", "2DSplit"),
    ("Row_Col_2D_Joint", "2DJoint"),
    ("Global_Symmetry", "GlobSym"),
    ("Multi_Actor_Tracking", "Actors"),
    ("Coupled_Conditional", "Coupled"),
    ("Stroke_Boolean_Overlay", "Strokes"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=("iraven_iq_v2", "iraven_iq_v2_1"), default="iraven_iq_v2")
    data = ap.parse_args().data
    # run directories start with the dataset's name; v2's recognizers have no prefix
    mine = lambda p: ("iraven_iq_v2_1_" in p) == (data == "iraven_iq_v2_1")
    paths = [p for p in sorted(glob.glob("experiments/iq_v2_runs/*/best.json")) if mine(p)]
    if not paths:
        print(f"No completed/in-progress {data} runs in experiments/iq_v2_runs yet.")
        return

    rows = []
    for p in paths:
        try:
            d = json.load(open(p))
        except Exception:
            continue
        rows.append((d.get("n_train", 3000), d.get("arch", "?") + (" x4" if "_x4_" in p else ""), d.get("seed", 0), os.path.basename(os.path.dirname(p)), d))

    rows.sort(key=lambda x: (x[0], x[1], x[2]))
    hdr = f"{'n_tr':>4s}  {'arch':26s} {'s':>1s} {'ep':>3s} | {'unseen':>6s} {'test':>6s} {'testTP':>6s} {'exact':>5s} | " + " ".join(f"{sh:>7s}" for _, sh in REG_SHORT)
    print(hdr)
    print("-" * len(hdr))
    for nt, arch, seed, name, d in rows:
        ep = d.get("epoch", "-")
        uns = 100.0 * d["unseen_matched"] if "unseen_matched" in d else float("nan")
        tst = 100.0 * d["test_matched"] if "test_matched" in d else float("nan")
        ttp = 100.0 * d["test_transposed_matched"] if "test_transposed_matched" in d else (
            100.0 * d["unseen_transposed_matched"] if "unseen_transposed_matched" in d else float("nan")
        )
        ex = 100.0 * d.get("test_exact", d.get("unseen_exact", 0.0))
        by_reg = d.get("test_by_regime") or d.get("unseen_by_regime") or {}

        def fmt(v, w=6):
            return f"{v:{w - 1}.1f}%" if v == v else f"{'...':>{w}s}"

        reg_str = " ".join(
            f"{by_reg[rk]:6.1f}%" if rk in by_reg else "   ... "
            for rk, _ in REG_SHORT
        )
        ep_s = f"{ep:3d}" if isinstance(ep, int) else f"{str(ep):>3s}"
        print(f"{nt:4d}  {arch:26s} {seed:1d} {ep_s} | {fmt(uns)} {fmt(tst)} {fmt(ttp)} {ex:4.1f}% | {reg_str}")

    rec_paths = [p for p in sorted(glob.glob("experiments/iq_v2_rec/*/best.json")) if mine(p)]
    if rec_paths:
        print("\n[SlotViT-v2 Per-Panel Recognizers]")
        for p in rec_paths:
            d = json.load(open(p))
            pr_u = 100.0 * d.get("unseen_panel_right", 0.0)
            pr_t = 100.0 * d["test_panel_right"] if "test_panel_right" in d else float("nan")
            t_s = f"{pr_t:5.2f}%" if pr_t == pr_t else "  ... "
            print(
                f"  n={d.get('n_train', 3000):4d} {d.get('arch', '?'):18s} ep={d.get('epoch', 0):2d} | "
                f"unseen_panel_right={pr_u:5.2f}% | test_panel_right={t_s} | attrs={d.get('test_attr_acc', d.get('unseen_attr_acc'))}"
            )


if __name__ == "__main__":
    main()
