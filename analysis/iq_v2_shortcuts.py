#!/usr/bin/env python3
"""Learned shortcut probes for I-RAVEN-IQ v2 and v2.1 (env `nvsa`, for scikit-learn).

Gradient-boosted trees, trained on the train split and scored on unseen, that know no rule:
  A  the eight candidates alone: summary features of each candidate relative to the other seven, all regimes.
     Chance is 12.5%; anything above it is a leak in how the wrong candidates are drawn.
  B  one attribute at a time, its two values and how many context panels hold each (no positions).
  C  B plus which panel holds which value.
A puzzle counts for B and C when all its attributes are right (chance 12.5%), on puzzles with uniform components and
whole-panel attributes (no multi-actor and no stroke puzzles). B and C also pick up legitimate evidence, since a rule does
fix how often a value occurs, so they show how far shallow evidence goes and are not expected at chance.

    python analysis/iq_v2_shortcuts.py --name iraven_iq_v2_1
"""
import argparse
import collections
import json
import os
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "data_prep"))
import generate_iraven_iq_v2 as G

CH = ["Pos", "Type", "Size", "Color", "Angle", "Chir"]


def candidate_features(vals, cfg):
    """[N, 8, F]: histograms of every attribute and occupied slots per candidate, minus the mean over the eight."""
    v = vals[:, 8:].astype(np.int64)
    on = v[..., 0] >= 0
    hists = [(on[..., None] & (v[..., c][..., None] == np.arange(m))).sum(2) for c, m in enumerate((34, 5, 6, 10, 8, 2))]
    f = np.concatenate(hists + [on.sum(2)[..., None]], -1).astype(np.float32)
    rel = f - f.mean(1, keepdims=True)
    own = np.repeat(cfg[:, None, None], 8, 1).astype(np.float32)
    return np.concatenate([f, rel, own], -1)


def probe_a(tr, ev, reg_names):
    X, Xe = candidate_features(tr["vals"], tr["cfg"]), candidate_features(ev["vals"], ev["cfg"])
    T = (np.arange(8)[None] == tr["y"][:, None])
    m = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, random_state=0).fit(X.reshape(-1, X.shape[-1]), T.ravel())
    p = m.predict_proba(Xe.reshape(-1, Xe.shape[-1]))[:, 1].reshape(-1, 8)
    top = p >= p.max(1, keepdims=True) - 1e-12
    hit = top[np.arange(len(p)), ev["y"]] / top.sum(1)
    print(f"A candidates alone          : {100 * hit.mean():.1f}% of {len(hit)} |",
          {reg_names[r]: round(100 * hit[ev["regime"] == r].mean(), 1) for r in np.unique(ev["regime"])}, flush=True)


def axis_rows(d, reg_names, cfg_names):
    rng = np.random.RandomState(0)
    B, C, T, PZ, CC = [], [], [], [], []
    for i in range(len(d["y"])):
        cfg = cfg_names[d["cfg"][i]]
        if reg_names[d["regime"][i]] == "Multi_Actor_Tracking" or cfg == "stroke_overlay":
            continue
        P = [tuple(tuple(int(x) for x in o) for o in d["vals"][i, p] if o[0] >= 0) for p in range(16)]
        for ci, (_, slots, _) in enumerate(G.COMP_SPECS[cfg]):
            st = [G.comp_to_uniform_state(G.extract_comp_objs(p, slots), slots[0]) for p in P]
            for ch in range(6):
                key = (lambda v: sum(1 << k for k in v)) if ch == 0 else int
                vals = sorted({s[ch] for s in st[8:]}, key=key)
                if len(vals) < 2:
                    continue
                true = st[8 + int(d["y"][i])][ch]
                a = true
                b = vals[rng.randint(len(vals))]
                while b == a:
                    b = vals[rng.randint(len(vals))]
                # more than two values occur only for the eight dihedral images: one random wrong value stands in
                if rng.rand() < 0.5:
                    a, b = b, a
                ctx = [s[ch] if s is not None else None for s in st[:8]]
                na, nb = sum(v == a for v in ctx), sum(v == b for v in ctx)
                row = [ch, key(a), key(b), d["cfg"][i], ci, na, nb, na - nb, len(set(ctx))]
                B.append(row)
                C.append(row + [int(v == a) - int(v == b) for v in ctx])
                T.append(a == true)
                PZ.append(i)
                CC.append(ch)
    return np.array(B, float), np.array(C, float), np.array(T), np.array(PZ), np.array(CC)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", default="experiments/baselines/data")
    ap.add_argument("--name", default="iraven_iq_v2_1")
    ap.add_argument("--probe", choices=["A", "BC", "all"], default="all")
    args = ap.parse_args()
    z = np.load(os.path.join(args.data_dir, args.name + ".npz"))
    meta = json.loads(str(z["meta"]))
    regs, cfgs = meta["regimes"], meta["constellations"]
    tr, ev = ({k: z[f"{s}_{k}"].astype(np.int64) for k in ("vals", "y", "cfg", "regime")} for s in ("train", "unseen"))
    print(f"== {args.name}")
    if args.probe in ("A", "all"):
        probe_a(tr, ev, regs)
    if args.probe in ("BC", "all"):
        rt, re = axis_rows(tr, regs, cfgs), axis_rows(ev, regs, cfgs)
        for k, name in ((0, "B + counts in the context   "), (1, "C + which panel holds it    ")):
            m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=0).fit(rt[k], rt[2])
            ok = m.predict(re[k]) == re[2]
            right = collections.defaultdict(lambda: True)
            for i, o in zip(re[3], ok):
                right[i] = right[i] and bool(o)
            ids = np.array(sorted(right))
            hit = np.array([right[i] for i in ids])
            print(f"{name}: {100 * hit.mean():.1f}% of {len(hit)} |",
                  {regs[r]: round(100 * hit[ev["regime"][ids] == r].mean(), 1) for r in np.unique(ev["regime"][ids])},
                  "| per attribute (chance 50):", {CH[c]: round(100 * ok[re[4] == c].mean(), 1) for c in np.unique(re[4])}, flush=True)


if __name__ == "__main__":
    main()
