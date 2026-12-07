#!/usr/bin/env python3
"""Small to large by recursion (meeting of 2026-12-03, plan §4d, item 5): train on I-RAVEN-X rows of 3, score on rows of
4, 5, 10 and 20 with no further training.

The template names no column and no row length. Every row-level computation is one rule applied along next, so its
grounding unrolls once per panel, and the same learned weights are applied at every step, whatever the row's length
(the recursive XOR example of PyNeuraLogic, on rows of a matrix). Values are constants, as in the value axis; the
attribute A and the value are variables, so one set of weights serves all attributes and values.

Facts per puzzle (I-RAVEN-X center_single, the last three rows shown, n panels a row):
  x(P, A, v17)                  panel P has value 17 for attribute A
  next(P, Q), first(P), inrow(P, Rw), full(r1), full(r2)
  last(L)                       a complete row's last panel
The question row's last context panel is always called q, so no fact or rule depends on n.
Background facts: val(V), one, off(U, V, k) for V = U + k, k in -2..2, plus(U, W, V) for U + W = V.

Template (all weights 1 x 1; tanh atoms unless said otherwise):
  steps (Constant, k = 0; Progression, k = +-1, +-2)
    e(Q, A, K)     :- next(P, Q), x(P, A, U), x(Q, A, V), off(U, V, K)            no weights: the step at Q
    g(Q, A, K)     :- next(P, Q), first(P), e(Q, A, K)                            the row's first step
    g(Q, A, K)     :- next(P, Q), g(P, A, K), e(Q, A, K)                          every further step: the recursion
    stp(A, K)      :- full(Rw), inrow(L, Rw), last(L), g(L, A, K)                 complete rows that keep step K
    ans(A, V)      :- g(q, A, K), stp(A, K), x(q, A, U), off(U, V, K)             one more step from q
  sums (Arithmetic: the last value is the sum of the others, or the first is)
    sp(P, A, V)    :- first(P), x(P, A, V);   sp(Q, A, V) :- next(P, Q), sp(P, A, U), x(Q, A, W), plus(U, W, V)
    sm(P, A, V)    :- first(P), x(P, A, V);   sm(Q, A, V) :- next(P, Q), sm(P, A, U), x(Q, A, W), plus(V, W, U)
    pchk(Rw, A)    :- a complete row's state before its last panel, at the last panel's value (sp); mchk for sm
    ans(A, V)      :- sp(q, A, V), pctx(A);   ans(A, V) :- sm(q, A, V), mctx(A)
  sets (Distribute: every row a permutation of the same values)
    pres(Rw, A, V) :- inrow(P, Rw), x(P, A, V)                                    max over the row: no weights
    hit(P, A)      :- x(P, A, V), pres(r1, A, V)                                  1 if row 1 has P's value, else 0
    dsh(Rw, A)     :- inrow(P, Rw), hit(P, A)                                     average: the share of the row's
                                                                                 values that row 1 has
    ans(A, V)      :- pres(r1, A, V), dctx(A);   ans(A, V) :- pres(r3, A, V), dctx(A)
  ans(A, V) sums its rules; s(A, V) = w ans(A, V); dist(A) is a softmax over the values.
Each rule of ans is a tanh of its body, so it can act as a conjunction (the source at V and the evidence that the rule
holds) and can also push a value down (Distribute: the values the question row already has). A walk only goes where its relation allows (an e, an off, a plus fact), so which atoms exist follows the
data; how much each counts, and how the steps carry it, is learned. Nothing averages over a row's panels except dsh,
which is a share and so does not grow with the row; the row counts (two complete rows, one question row) never
change.

    python3 core/pynl/row_recursion.py --train data/iravenx/center_single_shuffle_n_3_maxval_50.json \\
        --save-dir experiments/row_recursion_n3_s0 --seed 0
    python3 core/pynl/row_recursion.py --eval experiments/row_recursion_n3_s0 --trace 6300
Transfer: after training, the checkpoint picked on rows of 3 is scored on puzzles 6300-7299 of every --transfer file.
"""
import argparse, json, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_hub_grounding as B
import value_axis as VA

ATTRS = VA.ATTRS
RULES = VA.RULES
OFFSETS = (-2, -1, 0, 1, 2)
oname = VA.oname
TRANSFER = [f"data/iravenx/center_single_shuffle_n_{n}_maxval_50.json" for n in (3, 4, 5, 10, 20)]


def build_template(maxval):
    from neuralogic.core import Model, R, V, Transformation, Aggregation, Metadata, Combination
    m = Model()
    tanh = Metadata(transformation=Transformation.TANH)
    ident = Metadata(transformation=Transformation.IDENTITY)
    w = (1, 1)
    vals = [f"v{i}" for i in range(maxval + 1)]
    m += [R.val(v) for v in vals] + [R.one]
    m += [R.off(vals[i], vals[i + k], oname(k)) for i in range(maxval + 1) for k in OFFSETS if 0 <= i + k <= maxval]
    m += [R.plus(vals[u], vals[v], vals[u + v]) for u in range(maxval + 1) for v in range(maxval + 1 - u)]

    # steps
    m += (R.e(V.Q, V.A, V.K) <= (R.next(V.P, V.Q), R.x(V.P, V.A, V.U), R.x(V.Q, V.A, V.W), R.off(V.U, V.W, V.K))) | ident
    m += (R.e / 3) | ident
    m += (R.g(V.Q, V.A, V.K) <= (R.next(V.P, V.Q), R.first(V.P), R.e(V.Q, V.A, V.K)[w], R.one[w])) | tanh
    m += (R.g(V.Q, V.A, V.K) <= (R.next(V.P, V.Q), R.g(V.P, V.A, V.K)[w], R.e(V.Q, V.A, V.K)[w], R.one[w])) | tanh
    m += (R.g / 3) | tanh
    m += (R.stp(V.A, V.K) <= (R.full(V.Rw), R.inrow(V.L, V.Rw), R.last(V.L), R.g(V.L, V.A, V.K)[w])) | ident
    m += (R.stp / 2) | tanh
    m += (R.ans(V.A, V.V) <= (R.g("q", V.A, V.K)[w], R.stp(V.A, V.K)[w], R.x("q", V.A, V.U), R.off(V.U, V.V, V.K),
                              R.one[w])) | tanh

    # sums, both directions
    for st, op in (("sp", lambda U, W, Vv: R.plus(U, W, Vv)), ("sm", lambda U, W, Vv: R.plus(Vv, W, U))):
        s = R.get(st)
        m += (s(V.P, V.A, V.V) <= (R.first(V.P), R.x(V.P, V.A, V.V)[w], R.one[w])) | tanh
        m += (s(V.Q, V.A, V.V) <= (R.next(V.P, V.Q), s(V.P, V.A, V.U)[w], R.x(V.Q, V.A, V.W), op(V.U, V.W, V.V),
                                   R.one[w])) | tanh
        m += (s / 3) | tanh
        chk, ctx = R.get(st + "chk"), R.get(st + "ctx")
        m += (chk(V.Rw, V.A) <= (R.full(V.Rw), R.inrow(V.L, V.Rw), R.last(V.L), R.next(V.P, V.L), s(V.P, V.A, V.V)[w],
                                 R.x(V.L, V.A, V.V))) | ident
        m += (chk / 2) | tanh
        m += (ctx(V.A) <= (R.full(V.Rw), chk(V.Rw, V.A)[w])) | ident
        m += (ctx / 1) | tanh
        m += (R.ans(V.A, V.V) <= (s("q", V.A, V.V)[w], ctx(V.A)[w], R.one[w])) | tanh

    # sets
    m += (R.pres(V.Rw, V.A, V.V) <= (R.inrow(V.P, V.Rw), R.x(V.P, V.A, V.V))) | Metadata(
        transformation=Transformation.IDENTITY, aggregation=Aggregation.MAX)
    m += (R.pres / 3) | ident
    # hit(P, A): 1 if row 1 has panel P's value, else 0 (the second rule only makes the atom exist)
    m += (R.hit(V.P, V.A) <= (R.x(V.P, V.A, V.V), R.pres("r1", V.A, V.V))) | ident
    m += (R.hit(V.P, V.A) <= (R.x(V.P, V.A, V.V)[0.0].fixed(),)) | ident
    m += (R.hit / 2) | ident
    for rw in ("r2", "r3"):
        m += (R.dsh(rw, V.A) <= (R.inrow(V.P, rw), R.hit(V.P, V.A))) | Metadata(
            transformation=Transformation.IDENTITY, aggregation=Aggregation.AVG)
    m += (R.dsh / 2) | ident
    m += (R.dctx(V.A) <= (R.dsh("r2", V.A)[w], R.dsh("r3", V.A)[w], R.one[w])) | ident
    m += (R.dctx / 1) | tanh
    for rw in ("r1", "r3"):
        m += (R.ans(V.A, V.V) <= (R.pres(rw, V.A, V.V)[w], R.dctx(V.A)[w], R.one[w])) | tanh

    # every value gets a score; a softmax over the values
    m += (R.ans(V.A, V.V) <= (R.val(V.V), R.xa(V.A))) | ident
    m += (R.ans / 2) | ident
    m += (R.s(V.A, V.V) <= R.ans(V.A, V.V)[w]) | ident
    m += (R.s / 2) | ident
    for a in ATTRS:
        m += (R.dist(a) <= tuple(R.s(a, v) for v in vals)) | Metadata(combination=Combination.CONCAT,
                                                                      transformation=Transformation.SOFTMAX)
    m += (R.dist / 1) | ident
    m += (R.out(V.G) <= (R.hidden.puzzle(V.G),) + tuple(R.dist(a) for a in ATTRS)) | Metadata(
        combination=Combination.CONCAT, transformation=Transformation.IDENTITY)
    m += (R.out / 1) | ident
    return m


def panel_names(n):
    """Rows r1, r2 of n panels and the question row of n - 1; its last one is q."""
    names = [f"r{r}c{j}" for r in (1, 2) for j in range(n)] + [f"r3c{j}" for j in range(n - 2)] + ["q"]
    rows = {"r1": names[:n], "r2": names[n:2 * n], "r3": names[2 * n:]}
    return names, rows


def facts_of(panels, gid):
    from neuralogic.core import R
    n = B.row_length(panels)
    names, rows = panel_names(n)
    f = [R.puzzle(gid), R.full("r1"), R.full("r2")] + [R.xa(a) for a in ATTRS]
    for rw, ps in rows.items():
        f += [R.inrow(p, rw) for p in ps] + [R.first(ps[0])]
        f += [R.next(a, b) for a, b in zip(ps, ps[1:])]
        if rw != "r3":
            f.append(R.last(ps[-1]))
    for i, p in enumerate(names):
        f += [R.x(p, a, f"v{panels[i][0][a]}") for a in ATTRS]
    return f


def samples_of(data, tag, maxval):
    from neuralogic.core import R
    from neuralogic.dataset import Sample
    return [Sample(R.out(f"{tag}{i}")[VA.value_target([pz[B.N_CTX + y][0]], maxval).tolist()], facts_of(pz, f"{tag}{i}"))
            for i, (pz, y, _) in enumerate(data)]


def scored(model, path, start, n, maxval, tag):
    """Matched, exact and exact per rule on puzzles start.. of path (any row length)."""
    from neuralogic.dataset import Dataset
    data = B.load_iravenx(path, start, n)
    B.configure(n_cols=B.row_length(data[0][0]), maxval=maxval)
    rules = VA.rules_of(path, start, n)
    outs = model.test(list(model.build_dataset(Dataset(samples_of(data, tag, maxval)))))
    matched, exact, ties, allv, hits = VA.score(outs, data, rules, maxval)
    return {"n_cols": len(B.COLS), "puzzles": n, "matched": 100 * matched / n, "exact": 100 * exact["all"] / n,
            "all_values": 100 * allv / n, "per_rule": {r: 100 * hits[r][0] / max(1, hits[r][1]) for r in RULES}}


def line(r):
    return (f"rows of {r['n_cols']:>2}: matched {r['matched']:5.1f}  exact {r['exact']:5.1f}  per rule "
            + " / ".join(f"{r['per_rule'][x]:.1f}" for x in RULES))


def trace(model, path, i, maxval):
    """The recursive atoms of one puzzle's question row, panel by panel, after model.test (what the recursion carries)."""
    from neuralogic.dataset import Dataset
    from neuralogic.core.constructs.java_objects import ValueFactory
    data = B.load_iravenx(path, i, 1)
    pz, y, _ = data[0]
    B.configure(n_cols=B.row_length(pz), maxval=maxval)
    names, rows = panel_names(len(B.COLS))
    built = list(model.build_dataset(Dataset(samples_of(data, "t", maxval))))
    out = np.asarray(model.test(built)[0], dtype=float).reshape(len(ATTRS), maxval + 1)
    neurons = built[0].neurons["AtomNeuron"]
    rules = VA.rules_of(path, i, 1)[0]
    print(f"puzzle {i} of {os.path.basename(path)}, rows of {len(B.COLS)}")
    for ai, a in enumerate(ATTRS):
        vals = [pz[B.ROWS["r3"][j]][0][a] for j in range(len(rows["r3"]))]
        print(f"  {a}: rule {rules[a.capitalize()]}, question row {vals}, answer {pz[B.N_CTX + y][0][a]}, "
              f"predicted {int(out[ai].argmax())} (p {out[ai].max():.2f})")
        for pred in ("g", "sp", "sm"):
            got = []
            for p in rows["r3"]:
                cells = [(k[2], float(np.mean(ValueFactory.from_java(n.getRawState().getValue()))))
                         for k, n in neurons.get(pred, {}).items() if k[0] == p and k[1] == a]
                got.append(" ".join(f"{c}:{v:+.3f}" for c, v in cells) or "-")
            print(f"    {pred:>2} along the row: " + " | ".join(got))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default=TRANSFER[0])
    ap.add_argument("--transfer", nargs="*", default=TRANSFER)
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--n-sel", type=int, default=300)
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--train-epochs", type=int, default=30)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--save-dir", default=None)
    ap.add_argument("--eval", default=None, help="score this run on the --transfer files (no training)")
    ap.add_argument("--trace", type=int, nargs="*", default=None, help="with --eval: print the recursion for these puzzles")
    ap.add_argument("--jvm-gb", type=int, default=16)
    args = ap.parse_args()

    import neuralogic
    neuralogic.set_max_memory_size(args.jvm_gb)
    if args.seed is not None:
        neuralogic.manual_seed(args.seed)
    from neuralogic.logging import clear_handlers
    clear_handlers()
    from neuralogic.core import Settings
    from neuralogic.dataset import Dataset
    from neuralogic.nn import Adam, MSE

    maxval = VA.maxval_of(args.train)
    assert all(VA.maxval_of(p) == maxval for p in args.transfer), "one value range for training and transfer"
    model = build_template(maxval)
    model.build(Settings(optimizer=Adam(lr=args.lr), error_function=MSE(), iso_value_compression=False,
                         chain_pruning=False))
    n_w = sum(np.asarray(v).size for v in model.state_dict()["weights"].values())

    if args.eval:
        model.load(os.path.join(args.eval, "template_best.bin"))
        if args.trace is not None:
            for path in args.transfer:
                for i in args.trace:
                    trace(model, path, i, maxval)
            return
        res = [scored(model, p, 6300, args.n_val, maxval, "u") for p in args.transfer]
        for r in res:
            print(line(r), flush=True)
        return

    t = time.time()
    B.load_iravenx(args.train, 0, 1)
    B.configure(n_cols=B.row_length(B.load_iravenx(args.train, 0, 1)[0][0]), maxval=maxval)
    sets = {"train": B.load_iravenx(args.train, 0, args.n), "sel": B.load_iravenx(args.train, 6000, args.n_sel)}
    rules_sel = VA.rules_of(args.train, 6000, args.n_sel)
    built = {k: list(model.build_dataset(Dataset(samples_of(s, k, maxval)))) for k, s in sets.items()}
    print(f"row recursion: {n_w} weights, values 0..{maxval}, trained on rows of {len(B.COLS)}, {args.n} puzzles, "
          f"lr {args.lr}, seed {args.seed}; grounded in {time.time() - t:.0f}s", flush=True)
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
    best, hist = (-1, 0), []
    t = time.time()
    for ep in range(args.eval_every, args.train_epochs + 1, args.eval_every):
        model.train(built["train"], epochs=args.eval_every)
        matched, exact, ties, allv, hits = VA.score(model.test(built["sel"]), sets["sel"], rules_sel, maxval)
        sel = {"matched": matched / args.n_sel, "exact": exact["all"] / args.n_sel,
               "per_rule": {r: hits[r][0] / max(1, hits[r][1]) for r in RULES}}
        hist.append({"epoch": ep, "sel": sel})
        if sel["matched"] > best[0]:
            best = (sel["matched"], ep)
            if args.save_dir:
                model.save(os.path.join(args.save_dir, "template_best.bin"))
                json.dump({"epoch": ep, "args": vars(args), "weights": n_w, "sel": sel},
                          open(os.path.join(args.save_dir, "best.json"), "w"), indent=1)
        print(f"epoch {ep:>3}  selection matched {100 * sel['matched']:5.1f}  exact {100 * sel['exact']:5.1f}  per rule "
              + " / ".join(f"{100 * sel['per_rule'][r]:.1f}" for r in RULES) + f"  ({time.time() - t:.0f}s)", flush=True)
        if args.save_dir:
            json.dump(hist, open(os.path.join(args.save_dir, "history.json"), "w"), indent=1)

    # the picked checkpoint on unseen puzzles of every row length
    if args.save_dir:
        model.load(os.path.join(args.save_dir, "template_best.bin"))
    del built
    res = []
    for p in args.transfer:
        r = scored(model, p, 6300, args.n_val, maxval, "u")
        res.append(r)
        print(line(r), flush=True)
    if args.save_dir:
        b = json.load(open(os.path.join(args.save_dir, "best.json")))
        b["transfer"] = res
        json.dump(b, open(os.path.join(args.save_dir, "best.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
