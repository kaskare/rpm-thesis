"""The accuracy ceilings of the folded-value control (`--fold-values`, thesis Section 6.7), computed exactly.

The control replaces every context value v by |v - 5|. The best possible predictor then answers, for each folded
context, the most probable answer among the puzzles that share it. Nothing is trained or sampled here:
  Constant          each row one value, uniform on 0-9
  Progression       one step per puzzle from {-2, -1, 1, 2}, the start uniform where the row stays in 0-9
  Distribute Three  three different values from 0-10, each row a different ordering
  Arithmetic        one operator per puzzle, rows independent; the row frequencies are read from the data
The data are read to check these four descriptions and to weight the rules per attribute.
    python3 analysis/fold_ceilings.py
"""
import collections
import itertools
import json

X = "data/iravenx/center_single_shuffle_n_3_maxval_10.json"
fold = lambda v: abs(v - 5)


def data_rows():
    d = json.load(open(X)); out = collections.defaultdict(list); per = collections.defaultdict(collections.Counter)
    for i in range(len(d)):
        p = d[str(i)]; r = p["rules"][0]
        for a in ("Type", "Size", "Color"):
            v = [int(x[0][a]) for x in p["rpm"][:8]] + [int(p["rpm"][8 + int(p["target"])][0][a])]
            out[r[a]].append(tuple(tuple(v[j:j + 3]) for j in (0, 3, 6))); per[a][r[a]] += 1
    return out, per


def independent(params):
    """params: {name: (probability, {row: probability})}. Joint table {(folded context, answer): probability}."""
    joint = collections.Counter()
    for pr, rows in params.values():
        full, ques = collections.Counter(), collections.Counter()
        for r, q in rows.items():
            full[tuple(map(fold, r))] += q; ques[(tuple(map(fold, r[:2])), r[2])] += q
        for (a, x), (b, y) in itertools.product(full.items(), repeat=2):
            for (c, v), z in ques.items():
                joint[((a, b, c), v)] += pr * x * y * z
    return joint


def tables(data):
    const = {"c": (1.0, {(v, v, v): 0.1 for v in range(10)})}
    prog = {}
    for s in (-2, -1, 1, 2):
        st = [v for v in range(10) if 0 <= v + 2 * s <= 9]
        prog[s] = (0.25, {(v, v + s, v + 2 * s): 1 / len(st) for v in st})
    dist = collections.Counter()
    orders = list(itertools.permutations(range(3)))
    trip = list(itertools.permutations(orders, 3)) if ORD is None else ORD
    for S in itertools.combinations(range(11), 3):
        for t in trip:
            g = [tuple(S[i] for i in o) for o in t]
            dist[((tuple(map(fold, g[0])), tuple(map(fold, g[1])), tuple(map(fold, g[2][:2]))), g[2][2])] += 1 / 165 / len(trip)
    ops = {"+": collections.Counter(), "-": collections.Counter()}; n = collections.Counter()
    for g in data["Arithmetic"]:                    # the last operand is never 0, so a row (a, 0, a) is always a - 0
        o = "+" if all(a + b == c and b > 0 for a, b, c in g) else "-"
        assert o == "+" or all(a - b == c and c > 0 for a, b, c in g), g
        n[o] += 1
        for r in g: ops[o][r] += 1
    ar = {o: (n[o] / sum(n.values()), {r: q / sum(c.values()) for r, q in c.items()}) for o, c in ops.items()}
    return {"Constant": independent(const), "Progression": independent(prog), "Distribute_Three": dist, "Arithmetic": independent(ar)}


def ceiling(joint):
    best = collections.defaultdict(float)
    for (ctx, v), q in joint.items(): best[ctx] = max(best[ctx], q)
    return sum(best.values())


ORD = None
if __name__ == "__main__":
    data, per = data_rows()
    # how the three rows of Distribute Three are ordered: columns all different (Latin square) or only rows different
    latin = sum(all(len({r[c] for r in g}) == 3 for c in range(3)) for g in data["Distribute_Three"]) / len(data["Distribute_Three"])
    print(f"Distribute Three: {100 * latin:.1f}% Latin squares")
    if latin == 1:
        ORD = [t for t in itertools.permutations(itertools.permutations(range(3)), 3) if all(len({o[c] for o in t}) == 3 for c in range(3))]
    T = tables(data)
    for r, j in T.items(): print(f"  {r:17s} total {sum(j.values()):.6f}  ceiling, rule known {100 * ceiling(j):.1f}")
    for a in per:
        n = sum(per[a].values()); known = sum(per[a][r] / n * ceiling(T[r]) for r in per[a])
        mix = collections.Counter()
        for r in per[a]:
            for k, q in T[r].items(): mix[k] += per[a][r] / n * q
        print(f"  {a:5s} rules {dict(per[a])}  rule known {100 * known:.1f}  rule inferred {100 * ceiling(mix):.1f}")
