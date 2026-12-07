#!/usr/bin/env python3
"""The facet model with values as constants and plus (facet_axis.py), with no average over any group of columns, so that
it can be trained on short rows and scored on long ones (plan §4d, item 5; notes docs/NOTES_2026-12-06.md).

facet_axis.py averages over the columns that share a role in three places: the role-pair messages of the facet layers,
the row relation relv (one rule per role) and the answer's reading of the question row (by role). With one first and
one last column, those are averages over the middle columns, whose scale changes with the row length (a value in one
middle panel counts 1 on rows of 3 and 1/8 on rows of 10), and on rows of 3 the pair of two middle columns does not
exist at all. Here every such average is replaced by something that does not depend on the row length:
  - the facet layers' messages come from the left neighbour and the right neighbour along next, one weight set each,
    and from the whole row through a MAX (elementwise), one weight set;
  - relv reads a complete row's first panel, its last panel, and the MAX over its panels;
  - ans reads the question row's first panel, its last context panel (called q at every length) and the MAX over it.
What stays as in facet_axis.py: the kernel along the values (f0), the window sup, the panel summaries, rel (averaged over
the values), ctx (averaged over the two complete rows; the number of rows never changes), the plus walk st and the
check ck along next, the decoder and the softmax over the values. One object per panel (I-RAVEN-X center_single), so
the objects are the panels and the per-panel summary pv of facet_axis.py becomes the self term of each layer.
The facts are row_recursion.py's: no fact or rule names a column or the row length.

    python3 core/pynl/facet_axis_free.py --seed 0 --save-dir experiments/facet_axis_free_n3_m50_s0
    python3 core/pynl/facet_axis_free.py --eval experiments/facet_axis_free_n3_m50_s0 --transfer <files> --chunk 250
        (any row length and value range; results in <run>/transfer_eval.json)
"""
import argparse, json, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_hub_grounding as B
import value_axis as VA
import row_recursion as RR

ATTRS, RULES, OFFSETS, oname = VA.ATTRS, VA.RULES, VA.OFFSETS, VA.oname


def build_free_template(widths, maxval, plus=True, offsets=OFFSETS):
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
    m += [R.val(v) for v in vals]
    m += [R.off(vals[i], vals[i + k], oname(k)) for i in range(maxval + 1) for k in offsets if 0 <= i + k <= maxval]
    if plus:
        m += [R.plus(vals[u], vals[v], vals[u + v]) for u in range(maxval + 1) for v in range(maxval + 1 - u)]
    m += R.sup(V.P, V.A, V.V) <= (R.x(V.P, V.A, V.U), S.off(V.U, V.V, V.K))
    m += (R.sup / 3) | ident

    # the kernel along the values
    for k in offsets:
        m += R.f0(V.P, V.A, V.V) <= (R.x(V.P, V.A, V.U)[w[0], 1], S.off(V.U, V.V, oname(k)))
    m += (R.f0 / 3) | tanh
    # facet layers: self, left and right neighbour, and the whole row through a max; never an average over columns
    for k in range(1, L + 1):
        prev, f = R.get(f"f{k - 1}"), R.get(f"f{k}")
        m += f(V.P, V.A, V.V) <= prev(V.P, V.A, V.V)[w[k], w[k - 1]]
        m += f(V.P, V.A, V.V) <= (S.sup(V.P, V.A, V.V), S.next(V.Q, V.P), prev(V.Q, V.A, V.V)[w[k], w[k - 1]])
        m += f(V.P, V.A, V.V) <= (S.sup(V.P, V.A, V.V), S.next(V.P, V.Q), prev(V.Q, V.A, V.V)[w[k], w[k - 1]])
        m += (f(V.P, V.A, V.V) <= (S.sup(V.P, V.A, V.V), S.inrow(V.P, V.Rw), S.inrow(V.Q, V.Rw),
                                    prev(V.Q, V.A, V.V)[w[k], w[k - 1]])) | mx
        m += (f / 3) | Metadata(transformation=Transformation.NORM)

    # the panel summaries
    m += R.vF(V.P, V.A, V.V) <= R.x(V.P, V.A, V.V)[W, 1]
    m += R.vF(V.P, V.A, V.V) <= R.get(f"f{L}")(V.P, V.A, V.V)[W, W]
    m += (R.vF / 3) | tanh

    # the row relation at every value: first panel, last panel, max over the row
    m += R.relv(V.Rw, V.A, V.V) <= (S.full(V.Rw), S.inrow(V.P, V.Rw), S.first(V.P), R.vF(V.P, V.A, V.V)[W, W])
    m += R.relv(V.Rw, V.A, V.V) <= (S.full(V.Rw), S.inrow(V.P, V.Rw), S.last(V.P), R.vF(V.P, V.A, V.V)[W, W])
    m += (R.relv(V.Rw, V.A, V.V) <= (S.full(V.Rw), S.inrow(V.P, V.Rw), R.vF(V.P, V.A, V.V)[W, W])) | mx
    m += (R.relv / 3) | tanh
    m += (R.rel(V.Rw, V.A) <= R.relv(V.Rw, V.A, V.V)[W, W]) | avg
    m += (R.rel / 2) | tanh
    m += (R.ctx(V.A) <= (S.full(V.Rw), R.rel(V.Rw, V.A)[W, W])) | avg

    if plus:
        m += R.st(V.P, V.A, V.V) <= (S.first(V.P), R.x(V.P, V.A, V.V)[W, 1])
        m += R.st(V.Q, V.A, V.V) <= (S.next(V.P, V.Q), R.st(V.P, V.A, V.U)[W, W], S.x(V.Q, V.A, V.X), S.plus(V.U, V.X, V.V))
        m += R.st(V.Q, V.A, V.V) <= (S.next(V.P, V.Q), R.st(V.P, V.A, V.U)[W, W], S.x(V.Q, V.A, V.X), S.plus(V.V, V.X, V.U))
        m += (R.st / 3) | tanh
        m += R.ck(V.Rw, V.A) <= (S.full(V.Rw), S.inrow(V.L, V.Rw), S.last(V.L), S.next(V.P, V.L),
                                 R.st(V.P, V.A, V.V)[W, W], S.x(V.L, V.A, V.V))
        m += (R.ck / 2) | tanh
        m += (R.ctx(V.A) <= (S.full(V.Rw), R.ck(V.Rw, V.A)[W, W])) | avg
    m += (R.ctx / 1) | tanh

    # the answer at every value: the question row's first panel, q, the max over the row; the complete rows; ctx; st
    m += R.ans(V.A, V.V) <= (S.inrow(V.P, "r3"), S.first(V.P), R.vF(V.P, V.A, V.V)[W, W])
    m += R.ans(V.A, V.V) <= R.vF("q", V.A, V.V)[W, W]
    m += (R.ans(V.A, V.V) <= (S.inrow(V.P, "r3"), R.vF(V.P, V.A, V.V)[W, W])) | mx
    m += (R.ans(V.A, V.V) <= (S.full(V.Rw), R.relv(V.Rw, V.A, V.V)[W, W])) | avg
    m += R.ans(V.A, V.V) <= (S.val(V.V), R.ctx(V.A)[W, W])
    if plus:
        m += R.ans(V.A, V.V) <= R.st("q", V.A, V.V)[W, W]
    m += (R.ans / 2) | tanh
    m += R.s(V.A, V.V) <= R.ans(V.A, V.V)[1, W]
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
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--train-epochs", type=int, default=60)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--no-plus", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--save-dir", default=None)
    ap.add_argument("--eval", default=None, help="score this run on the --transfer files (no training)")
    ap.add_argument("--jvm-gb", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=1000, help="with --eval: puzzles grounded at a time")
    ap.add_argument("--eval-out", default="transfer_eval.json", help="with --eval: results file in the run directory")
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
        args.widths, args.no_plus = a["widths"], a["no_plus"]
    model = build_free_template([int(x) for x in args.widths.split(",")], maxval, plus=not args.no_plus)
    model.build(Settings(optimizer=Adam(lr=args.lr), error_function=MSE(), iso_value_compression=False,
                         chain_pruning=False))
    n_w = sum(np.asarray(v).size for v in model.state_dict()["weights"].values())
    if args.eval:
        # any row length and any value range: no weight depends on either, so the template is rebuilt for each file's
        # range and the trained weights are loaded into it; the puzzles are grounded --chunk at a time
        out_path = os.path.join(args.eval, args.eval_out)
        done = json.load(open(out_path)) if os.path.exists(out_path) else {}
        for p in args.transfer:
            if p in done:
                print(RR.line(done[p]), "(already scored)", flush=True)
                continue
            mv = VA.maxval_of(p)
            em = build_free_template([int(x) for x in args.widths.split(",")], mv, plus=not args.no_plus)
            em.build(Settings(optimizer=Adam(lr=args.lr), error_function=MSE(), iso_value_compression=False,
                              chain_pruning=False))
            em.load(os.path.join(args.eval, "template_best.bin"))
            tot = None
            for st in range(6300, 6300 + args.n_val, args.chunk):
                r = RR.scored(em, p, st, min(args.chunk, 6300 + args.n_val - st), mv, f"u{st}_")
                k = r["puzzles"]
                part = {"matched": r["matched"] * k, "exact": r["exact"] * k, "per_rule": r["per_rule"]}
                rules = VA.rules_of(p, st, k)
                cnt = {x: sum(1 for q in rules for a in ATTRS if q[a.capitalize()] == x) for x in RULES}
                if tot is None:
                    tot = {"n_cols": r["n_cols"], "maxval": mv, "puzzles": 0, "matched": 0, "exact": 0,
                           "hits": {x: 0.0 for x in RULES}, "count": {x: 0 for x in RULES}}
                tot["puzzles"] += k
                tot["matched"] += part["matched"]
                tot["exact"] += part["exact"]
                for x in RULES:
                    tot["hits"][x] += r["per_rule"][x] * cnt[x] / 100
                    tot["count"][x] += cnt[x]
            n = tot["puzzles"]
            res = {"file": p, "n_cols": tot["n_cols"], "maxval": mv, "puzzles": n, "matched": tot["matched"] / n,
                   "exact": tot["exact"] / n,
                   "per_rule": {x: 100 * tot["hits"][x] / max(1, tot["count"][x]) for x in RULES}}
            print(RR.line(res), f"values 0..{mv}", flush=True)
            done[p] = res
            json.dump(done, open(out_path, "w"), indent=1)
            del em
        return

    t = time.time()
    B.configure(n_cols=B.row_length(B.load_iravenx(args.train, 0, 1)[0][0]), maxval=maxval)
    sets = {"train": B.load_iravenx(args.train, 0, args.n), "sel": B.load_iravenx(args.train, 6000, args.n_sel)}
    rules_sel = VA.rules_of(args.train, 6000, args.n_sel)
    built = {k: list(model.build_dataset(Dataset(RR.samples_of(s, k, maxval)))) for k, s in sets.items()}
    print(f"facet axis, no column averages{'' if args.no_plus else ', plus'}: widths {args.widths}, {n_w} weights, "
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
