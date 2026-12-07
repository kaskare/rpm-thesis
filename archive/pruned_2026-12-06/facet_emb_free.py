#!/usr/bin/env python3
"""The no-average facet model (facet_axis_free.py) with the values as learned vectors instead of constants: embeddings
only (plan §4d, item 5; notes docs/NOTES_2026-12-06.md). The control for the question: on longer rows, with the same
value range, does it matter whether a value is a constant of the template or a learned vector?

Every value v has a learned vector emb(v) of width d, a weighted fact of the template. There is no value axis (no atom
carries a value as an argument, so there is no kernel along the values, no window and no offsets) and no background
relation on values (no plus, no off). Everything is per panel:
  h0(P, A)      :- x(P, A, U), emb(U)                          the panel's value, as its vector
  h_k(P, A)     :- self, left and right neighbour along next, and the whole row through a MAX     (as facet_axis_free)
  vF(P, A)      :- h0 and the last layer
  relv(Rw, A)   :- a complete row's first panel, its last panel, the MAX over its panels
  rel, ctx      :- as in facet_axis_free (ctx averages over the two complete rows)
  st(P, A)      :- a learned walk along next: st(Q) = tanh(W st(P) + U h0(Q)), from the first panel   (in place of plus)
  ck(Rw, A)     :- the walk before a complete row's last panel, with the last panel's h0
  ans(A)        :- the question row's first panel, q, the MAX over it; relv over the complete rows; ctx; st(q)
  s(A, v)       :- one output weight vector per value (also weights per value), a softmax over the values
Nothing names a column or the row length (the facts are row_recursion.py's).

    python3 core/pynl/facet_emb_free.py --seed 0 --save-dir experiments/facet_emb_free_n3_m50_s0
"""
import argparse, json, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_hub_grounding as B
import value_axis as VA
import row_recursion as RR

ATTRS, RULES = VA.ATTRS, VA.RULES


def build_emb_template(widths, maxval, d=16):
    from neuralogic.core import Model, R, V, Transformation, Aggregation, Metadata, Combination
    w = list(widths)
    L, W = len(w) - 1, w[-1]
    m = Model()
    S = R.hidden
    avg = Metadata(aggregation=Aggregation.AVG)
    mx = Metadata(aggregation=Aggregation.MAX)
    tanh = Metadata(transformation=Transformation.TANH)
    ident = Metadata(transformation=Transformation.IDENTITY)
    vals = [f"v{i}" for i in range(maxval + 1)]
    m += [R.emb(v)[d, ] for v in vals]
    m += R.h0(V.P, V.A) <= (S.x(V.P, V.A, V.U), R.emb(V.U)[w[0], d])
    m += (R.h0 / 2) | tanh
    for k in range(1, L + 1):
        prev, f = R.get(f"h{k - 1}"), R.get(f"h{k}")
        m += f(V.P, V.A) <= prev(V.P, V.A)[w[k], w[k - 1]]
        m += f(V.P, V.A) <= (S.next(V.Q, V.P), prev(V.Q, V.A)[w[k], w[k - 1]])
        m += f(V.P, V.A) <= (S.next(V.P, V.Q), prev(V.Q, V.A)[w[k], w[k - 1]])
        m += (f(V.P, V.A) <= (S.inrow(V.P, V.Rw), S.inrow(V.Q, V.Rw), prev(V.Q, V.A)[w[k], w[k - 1]])) | mx
        m += (f / 2) | Metadata(transformation=Transformation.NORM)
    m += R.vF(V.P, V.A) <= R.h0(V.P, V.A)[W, w[0]]
    m += R.vF(V.P, V.A) <= R.get(f"h{L}")(V.P, V.A)[W, W]
    m += (R.vF / 2) | tanh

    m += R.relv(V.Rw, V.A) <= (S.full(V.Rw), S.inrow(V.P, V.Rw), S.first(V.P), R.vF(V.P, V.A)[W, W])
    m += R.relv(V.Rw, V.A) <= (S.full(V.Rw), S.inrow(V.P, V.Rw), S.last(V.P), R.vF(V.P, V.A)[W, W])
    m += (R.relv(V.Rw, V.A) <= (S.full(V.Rw), S.inrow(V.P, V.Rw), R.vF(V.P, V.A)[W, W])) | mx
    m += (R.relv / 2) | tanh
    m += R.rel(V.Rw, V.A) <= R.relv(V.Rw, V.A)[W, W]
    m += (R.rel / 2) | tanh
    m += (R.ctx(V.A) <= (S.full(V.Rw), R.rel(V.Rw, V.A)[W, W])) | avg

    # the learned walk along next, in place of plus
    m += R.st(V.P, V.A) <= (S.first(V.P), R.h0(V.P, V.A)[W, w[0]])
    m += R.st(V.Q, V.A) <= (S.next(V.P, V.Q), R.st(V.P, V.A)[W, W], R.h0(V.Q, V.A)[W, w[0]])
    m += (R.st / 2) | tanh
    m += R.ck(V.Rw, V.A) <= (S.full(V.Rw), S.inrow(V.L, V.Rw), S.last(V.L), S.next(V.P, V.L), R.st(V.P, V.A)[W, W],
                             R.h0(V.L, V.A)[W, w[0]])
    m += (R.ck / 2) | tanh
    m += (R.ctx(V.A) <= (S.full(V.Rw), R.ck(V.Rw, V.A)[W, W])) | avg
    m += (R.ctx / 1) | tanh

    m += R.ans(V.A) <= (S.inrow(V.P, "r3"), S.first(V.P), R.vF(V.P, V.A)[W, W])
    m += R.ans(V.A) <= R.vF("q", V.A)[W, W]
    m += (R.ans(V.A) <= (S.inrow(V.P, "r3"), R.vF(V.P, V.A)[W, W])) | mx
    m += (R.ans(V.A) <= (S.full(V.Rw), R.relv(V.Rw, V.A)[W, W])) | avg
    m += R.ans(V.A) <= R.ctx(V.A)[W, W]
    m += R.ans(V.A) <= R.st("q", V.A)[W, W]
    m += (R.ans / 1) | tanh
    for v in vals:
        m += R.s(V.A, v) <= R.ans(V.A)[1, W]
    m += (R.s / 2) | ident
    for a in ATTRS:
        m += (R.dist(a) <= tuple(R.s(a, v) for v in vals)) | Metadata(combination=Combination.CONCAT,
                                                                      transformation=Transformation.SOFTMAX)
    m += (R.dist / 1) | ident
    m += (R.out(V.G) <= (S.puzzle(V.G),) + tuple(R.dist(a) for a in ATTRS)) | Metadata(
        combination=Combination.CONCAT, transformation=Transformation.IDENTITY)
    m += (R.out / 1) | ident
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default=RR.TRANSFER[0])
    ap.add_argument("--transfer", nargs="*", default=RR.TRANSFER)
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--n-sel", type=int, default=300)
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--widths", default="32,64,128")
    ap.add_argument("--emb", type=int, default=16, help="width of a value's learned vector")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--train-epochs", type=int, default=60)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--save-dir", default=None)
    ap.add_argument("--eval", default=None, help="score this run on the --transfer files (no training)")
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
    if args.eval:
        a = json.load(open(os.path.join(args.eval, "best.json")))["args"]
        args.widths, args.emb = a["widths"], a["emb"]
    model = build_emb_template([int(x) for x in args.widths.split(",")], maxval, args.emb)
    model.build(Settings(optimizer=Adam(lr=args.lr), error_function=MSE(), iso_value_compression=False,
                         chain_pruning=False))
    n_w = sum(np.asarray(v).size for v in model.state_dict()["weights"].values())
    if args.eval:
        model.load(os.path.join(args.eval, "template_best.bin"))
        for p in args.transfer:
            print(RR.line(RR.scored(model, p, 6300, args.n_val, maxval, "u")), flush=True)
        return

    t = time.time()
    B.configure(n_cols=B.row_length(B.load_iravenx(args.train, 0, 1)[0][0]), maxval=maxval)
    sets = {"train": B.load_iravenx(args.train, 0, args.n), "sel": B.load_iravenx(args.train, 6000, args.n_sel)}
    rules_sel = VA.rules_of(args.train, 6000, args.n_sel)
    built = {k: list(model.build_dataset(Dataset(RR.samples_of(s, k, maxval)))) for k, s in sets.items()}
    print(f"facet, embeddings only, no column averages: widths {args.widths}, value vectors {args.emb}, {n_w} weights, "
          f"values 0..{maxval}, trained on rows of {len(B.COLS)}, {args.n} puzzles, lr {args.lr}, seed {args.seed}; "
          f"grounded in {time.time() - t:.0f}s", flush=True)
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
    if args.save_dir:
        model.load(os.path.join(args.save_dir, "template_best.bin"))
    del built
    res = []
    for p in args.transfer:
        r = RR.scored(model, p, 6300, args.n_val, maxval, "u")
        res.append(r)
        print(RR.line(r), flush=True)
    if args.save_dir:
        b = json.load(open(os.path.join(args.save_dir, "best.json")))
        b["transfer"] = res
        json.dump(b, open(os.path.join(args.save_dir, "best.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
