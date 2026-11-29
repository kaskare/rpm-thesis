"""Random weights: the facet model with values as constants (core/pynl/facet_axis.py) on a puzzle with values 0-100
and on the same puzzle with every gap of more than 4 between an attribute's values squeezed to 5
(analysis/value_range_counts.py: compressed_size). Windows of +-2 around values more than 4 apart share no value, so
without plus the output should be the same, moved with the values. With plus it should not.

    python3 analysis/stretch_check.py [--n 40]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core", "pynl"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from value_range_counts import REACH, PATH, TRAIN_MAX, compressed_size

MAXVAL = 100


def squeeze(values):
    """{value: new value} for an attribute's context values: clusters (gaps up to REACH) are moved as they are, larger
    gaps become REACH + 1, and the lowest value keeps its window cut-off at 0."""
    vs = sorted(set(values))
    new = {vs[0]: min(vs[0], 2)}
    for a, b in zip(vs, vs[1:]):
        new[b] = new[a] + min(b - a, REACH + 1)
    return new


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=40, help="puzzles taken from 6300 on")
    ap.add_argument("--jvm-gb", type=int, default=24)
    args = ap.parse_args()

    import neuralogic
    neuralogic.set_max_memory_size(args.jvm_gb)
    neuralogic.manual_seed(0)
    from neuralogic.logging import clear_handlers
    clear_handlers()
    import bench_hub_grounding as B
    import facet_axis as F
    from neuralogic.core import R, Settings
    from neuralogic.dataset import Dataset, Sample
    from neuralogic.nn import Adam, MSE

    path = PATH.format(MAXVAL)
    B.configure(n_cols=10, maxval=MAXVAL)
    puzzles, squeezed, maps = [], [], []
    for pz, y, c in B.load_iravenx(path, 6300, args.n):
        context = {a: [o[a] for p in pz[:B.N_CTX] for o in p] for a in F.ATTRS}
        # puzzles whose three attributes all fit into 0..50, with the windows at the top end of the range uncut
        if any(compressed_size(v, MAXVAL) > TRAIN_MAX or max(v) > MAXVAL - 2 for v in context.values()):
            continue
        new = {a: squeeze(context[a]) for a in F.ATTRS}
        puzzles.append((pz, y, c))
        squeezed.append(([[{**o, **{a: new[a].get(o[a], 0) for a in F.ATTRS}} for o in p] for p in pz], y, c))
        maps.append(new)

    for plus in (False, True):
        model = F.build_axis_template([32, 64, 128], MAXVAL, plus=plus)
        model.build(Settings(optimizer=Adam(lr=3e-4), error_function=MSE(), iso_value_compression=False,
                             chain_pruning=False))

        def outputs(data, tag):
            samples = [Sample(R.out(f"{tag}{i}")[F.VA.value_target([pz[B.N_CTX + y][0]], MAXVAL).tolist()],
                              F.axis_facts(pz, f"{tag}{i}")) for i, (pz, y, _) in enumerate(data)]
            return [np.asarray(o, dtype=float).reshape(len(F.ATTRS), MAXVAL + 1)
                    for o in model.test(list(model.build_dataset(Dataset(samples))))]

        before, after = outputs(puzzles, "a"), outputs(squeezed, "b")
        diff, ctrl, moved = [], [], []
        for p0, p1, new in zip(before, after, maps):
            for i, a in enumerate(F.ATTRS):
                window = {v + k: new[a][v] + k for v in new[a] for k in range(-2, 3) if 0 <= v + k <= MAXVAL}
                old = np.array(sorted(window))
                diff.append(np.abs(p0[i][old] - p1[i][[window[v] for v in old]]).max())
                ctrl.append(np.abs(p0[i][old] - p1[i][old]).max())
                moved.append(any(window[v] != v for v in window))
        diff, ctrl, moved = np.array(diff), np.array(ctrl), np.array(moved)
        print(f"{'with' if plus else 'without'} plus: {len(puzzles)} puzzles, {len(diff)} attributes ({moved.sum()} "
              f"with a value moved); max |difference| {diff.max():.1e}, exact (< 1e-12) in {(diff < 1e-12).sum()}; "
              f"values not followed (control): mean {ctrl[moved].mean():.1e}", flush=True)


if __name__ == "__main__":
    main()
