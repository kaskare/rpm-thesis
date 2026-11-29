"""What is new in I-RAVEN-X 3x10 puzzles with larger values, counted on the data alone (no model, no weights), for the
transfer of the facet model with values as constants (core/pynl/facet_axis.py; plan §4d, item 2).

Per value range (0-50, 0-100, 0-1000), per rule, on puzzles 6300-7299:
  - Progression steps, and how far Arithmetic's row sums and answers go;
  - whether an attribute's values fit into 0..50 keeping every difference of up to 4 between them and the cut-off
    of their windows at the ends of the range. Values more than 4 apart have no window value in common, so the model
    without plus cannot tell how far apart they are: such an attribute is a renaming of one on 0..50;
  - whether the answer lies within 2 of a context value (only there can the model without plus name it);
  - for the model with plus: how many values the walk along the question row reaches, whether the answer is among
    them, and how often a complete row's last value is reached (the atom ck).

    python3 analysis/value_range_counts.py
"""
import argparse
import ast
import collections
import json

ATTRS = ("Type", "Size", "Color")
RULES = ("Constant", "Progression", "Distribute_Three", "Arithmetic")
N = 10                      # panels per row
TRAIN_MAX = 50              # the range the models were trained on
REACH = 4                   # two windows of +-2 share a value only if the values differ by at most this
PATH = "data/iravenx/center_single_shuffle_n_10_maxval_{}.json"


def rows_of(sample, attr):
    """The two complete rows, the question row's nine values and the answer."""
    rpm = sample["rpm"]
    values = [int(panel[0][attr]) for panel in rpm[(N - 3) * N: N * N - 1] + rpm[N * N - 1:]]
    context, candidates = values[:3 * N - 1], values[3 * N - 1:]
    return context[:N], context[N:2 * N], context[2 * N:], candidates[int(sample["target"])]


def compressed_size(values, maxval):
    """The smallest top value of a range 0..top that holds a copy of `values` with every difference of up to REACH
    kept, every larger one still larger, and the same window cut-off at both ends."""
    vs = sorted(set(values))
    clusters = [[vs[0]]]
    for v in vs[1:]:
        if v - clusters[-1][-1] <= REACH:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    spans = sum(c[-1] - c[0] for c in clusters) + (REACH + 1) * (len(clusters) - 1)
    return min(vs[0], 2) + spans + min(maxval - vs[-1], 2)


def walk(values, maxval):
    """The values the state reaches after walking along `values`, adding or taking away each next one, inside
    0..maxval (the grounding of st)."""
    reached = {values[0]}
    for x in values[1:]:
        reached = {u + x for u in reached if u + x <= maxval} | {u - x for u in reached if u - x >= 0}
    return reached


def count(maxval, start, n):
    with open(PATH.format(maxval)) as f:
        data = json.load(f)
    c = collections.defaultdict(lambda: collections.defaultdict(list))
    for i in range(start, start + n):
        s = data[str(i)]
        rules = s["rules"]
        rules = (ast.literal_eval(rules) if isinstance(rules, str) else rules)[0]
        for attr in ATTRS:
            r1, r2, q, ans = rows_of(s, attr)
            d = c[rules[attr]]
            context = r1 + r2 + q
            d["fits"].append(compressed_size(context, maxval) <= TRAIN_MAX)
            d["ans_near"].append(any(abs(ans - v) <= 2 for v in context))
            d["ans_in_context"].append(ans in context)
            d["ans_beyond"].append(ans > TRAIN_MAX)
            d["max_context"].append(max(context))
            reached = walk(q, maxval)
            d["reached"].append(len(reached))
            d["ans_reached"].append(ans in reached)
            for row in (r1, r2):
                d["ck"].append(row[-1] in walk(row[:-1], maxval))
            if rules[attr] == "Progression":
                d["steps"] += [b - a for row in (r1, r2, q) for a, b in zip(row, row[1:])]
            if rules[attr] == "Arithmetic":
                for row in (r1, r2):
                    total = max(row[0], row[-1])
                    operands = row[:-1] if row[-1] == total else row[1:]
                    d["sums"].append(total)
                    d["zero_operands"] += [x == 0 for x in operands]
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ranges", default="50,100,1000")
    ap.add_argument("--start", type=int, default=6300)
    ap.add_argument("--n", type=int, default=1000)
    args = ap.parse_args()
    pct = lambda x: 100 * sum(x) / len(x)
    for maxval in (int(m) for m in args.ranges.split(",")):
        c = count(maxval, args.start, args.n)
        print(f"\nvalues 0-{maxval}, puzzles {args.start}-{args.start + args.n - 1}")
        print(f"  {'rule':17s} {'n':>5s} | {'fits 0-50':>9s} {'ans near':>8s} {'ans in ctx':>10s} {'ans > 50':>8s} |"
              f" {'reached':>7s} {'ans reached':>11s} {'ck':>6s}")
        for rule in RULES:
            d = c[rule]
            print(f"  {rule:17s} {len(d['fits']):5d} | {pct(d['fits']):9.1f} {pct(d['ans_near']):8.1f} "
                  f"{pct(d['ans_in_context']):10.1f} {pct(d['ans_beyond']):8.1f} | "
                  f"{sum(d['reached']) / len(d['reached']):7.1f} {pct(d['ans_reached']):11.1f} {pct(d['ck']):6.1f}")
        print(f"  Progression steps: {dict(sorted(collections.Counter(c['Progression']['steps']).items()))}")
        sums = c["Arithmetic"]["sums"]
        print(f"  Arithmetic row sums {min(sums)}-{max(sums)}, beyond 50: {pct([x > 50 for x in sums]):.1f}%; "
              f"operands equal to 0: {pct(c['Arithmetic']['zero_operands']):.1f}%")


if __name__ == "__main__":
    main()
