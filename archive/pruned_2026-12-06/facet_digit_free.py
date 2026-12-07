#!/usr/bin/env python3
"""The no-average facet model with every value built from learned DIGIT vectors by a recursion along the digits
(plan §4d, item 5; notes docs/NOTES_2026-12-06.md, "Digits"). One model meant to generalize both to longer rows and to
larger values: larger values only add digit steps, as longer rows only add panel steps.

There is one learned vector per digit 0..9 (emb(d3)) and no weight for any value. A value's code is computed from its
digits, most significant first, with the same learned step at every digit (Horner's rule, h = 10 h + d, is one such
step):
  cd(V, i0)   :- vd(V, i0, D), emb(D)                         the first digit
  cd(V, J)    :- nxd(I, J), cd(V, I), vd(V, J, D), emb(D)     every further digit: the recursion
  code(V)     :- vlast(V, I), cd(V, I)                        the value's code after its last digit
Background facts per value range: vd(v734, i0, d7), vd(v734, i1, d3), vd(v734, i2, d4), vlast(v734, i2), and
nxd(i0, i1), nxd(i1, i2), ... So 734 uses only digit vectors seen in training (on values 0-50 every digit occurs as the
last one), with one more step than 50 needs.

Everything above the codes is facet_emb_free.py's: h0(P, A) is the code of panel P's value; the facet layers take the
left and right neighbour along next and the MAX over the row; relv reads a complete row's first and last panel and the
MAX; ctx averages the two complete rows; the walk st along next is learned (no plus); ans reads the question row's
first panel, q and the MAX. The decoder scores every value V of the range from ans(A) and code(V) with the same
weights (sc), so it has no weight per value either: a softmax over the values.

    python3 core/pynl/facet_digit_free.py --seed 0 --save-dir experiments/facet_digit_free_n3_m50_s0
    python3 core/pynl/facet_digit_free.py --eval experiments/facet_digit_free_n3_m50_s0 --transfer <files> --chunk 100
"""
import argparse, json, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_hub_grounding as B
import value_axis as VA
import row_recursion as RR

ATTRS, RULES = VA.ATTRS, VA.RULES


def build_digit_template(widths, maxval, d=16):
    from neuralogic.core import Model, R, V, Transformation, Aggregation, Metadata, Combination
    w = list(widths)
    L, W, w0 = len(w) - 1, w[-1], w[0]
    m = Model()
    S = R.hidden
    avg = Metadata(aggregation=Aggregation.AVG)
    mx = Metadata(aggregation=Aggregation.MAX)
    tanh = Metadata(transformation=Transformation.TANH)
    ident = Metadata(transformation=Transformation.IDENTITY)
    vals = [f"v{i}" for i in range(maxval + 1)]
    places = len(str(maxval))
    # background: the digits of every value of the range, and the order of the digit places
    m += [R.emb(f"d{k}")[d, ] for k in range(10)]
    m += [R.nxd(f"i{j}", f"i{j + 1}") for j in range(places - 1)]
    for i in range(maxval + 1):
        ds = str(i)
        m += [R.vd(vals[i], f"i{j}", f"d{c}") for j, c in enumerate(ds)] + [R.vlast(vals[i], f"i{len(ds) - 1}")]
    # the digit recursion: one learned step, the same at every digit
    m += R.cd(V.V, "i0") <= (S.vd(V.V, "i0", V.D), R.emb(V.D)[w0, d])
    m += R.cd(V.V, V.J) <= (S.nxd(V.I, V.J), R.cd(V.V, V.I)[w0, w0], S.vd(V.V, V.J, V.D), R.emb(V.D)[w0, d])
    m += (R.cd / 2) | tanh
    m += R.code(V.V) <= (S.vlast(V.V, V.I), R.cd(V.V, V.I)[w0, w0])
    m += (R.code / 1) | tanh

    m += R.h0(V.P, V.A) <= (S.x(V.P, V.A, V.U), R.code(V.U)[w0, w0])
    m += (R.h0 / 2) | tanh
    for k in range(1, L + 1):
        prev, f = R.get(f"h{k - 1}"), R.get(f"h{k}")
        m += f(V.P, V.A) <= prev(V.P, V.A)[w[k], w[k - 1]]
        m += f(V.P, V.A) <= (S.next(V.Q, V.P), prev(V.Q, V.A)[w[k], w[k - 1]])
        m += f(V.P, V.A) <= (S.next(V.P, V.Q), prev(V.Q, V.A)[w[k], w[k - 1]])
        m += (f(V.P, V.A) <= (S.inrow(V.P, V.Rw), S.inrow(V.Q, V.Rw), prev(V.Q, V.A)[w[k], w[k - 1]])) | mx
        m += (f / 2) | Metadata(transformation=Transformation.NORM)
    m += R.vF(V.P, V.A) <= R.h0(V.P, V.A)[W, w0]
    m += R.vF(V.P, V.A) <= R.get(f"h{L}")(V.P, V.A)[W, W]
    m += (R.vF / 2) | tanh

    m += R.relv(V.Rw, V.A) <= (S.full(V.Rw), S.inrow(V.P, V.Rw), S.first(V.P), R.vF(V.P, V.A)[W, W])
    m += R.relv(V.Rw, V.A) <= (S.full(V.Rw), S.inrow(V.P, V.Rw), S.last(V.P), R.vF(V.P, V.A)[W, W])
    m += (R.relv(V.Rw, V.A) <= (S.full(V.Rw), S.inrow(V.P, V.Rw), R.vF(V.P, V.A)[W, W])) | mx
    m += (R.relv / 2) | tanh
    m += R.rel(V.Rw, V.A) <= R.relv(V.Rw, V.A)[W, W]
    m += (R.rel / 2) | tanh
    m += (R.ctx(V.A) <= (S.full(V.Rw), R.rel(V.Rw, V.A)[W, W])) | avg

    m += R.st(V.P, V.A) <= (S.first(V.P), R.h0(V.P, V.A)[W, w0])
    m += R.st(V.Q, V.A) <= (S.next(V.P, V.Q), R.st(V.P, V.A)[W, W], R.h0(V.Q, V.A)[W, w0])
    m += (R.st / 2) | tanh
    m += R.ck(V.Rw, V.A) <= (S.full(V.Rw), S.inrow(V.L, V.Rw), S.last(V.L), S.next(V.P, V.L), R.st(V.P, V.A)[W, W],
                             R.h0(V.L, V.A)[W, w0])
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
    # the decoder: every value of the range scored from ans and its code, the same weights at every value
    m += R.sc(V.A, V.V) <= (R.ans(V.A)[W, W], R.code(V.V)[W, w0])
    m += (R.sc / 2) | tanh
    m += R.s(V.A, V.V) <= R.sc(V.A, V.V)[1, W]
    m += (R.s / 2) | ident
    for a in ATTRS:
        m += (R.dist(a) <= tuple(R.s(a, v) for v in vals)) | Metadata(combination=Combination.CONCAT,
                                                                      transformation=Transformation.SOFTMAX)
    m += (R.dist / 1) | ident
    m += (R.out(V.G) <= (S.puzzle(V.G),) + tuple(R.dist(a) for a in ATTRS)) | Metadata(
        combination=Combination.CONCAT, transformation=Transformation.IDENTITY)
    m += (R.out / 1) | ident
    return m


def score_file(model_for, ckpt, p, n_val, chunk):
    """One --transfer file in chunks: the template rebuilt for its value range, the trained weights loaded."""
    mv = VA.maxval_of(p)
    em = model_for(mv)
    em.load(os.path.join(ckpt, "template_best.bin"))
    tot = {"puzzles": 0, "matched": 0.0, "exact": 0.0, "hits": {x: 0.0 for x in RULES}, "count": {x: 0 for x in RULES}}
    for st in range(6300, 6300 + n_val, chunk):
        r = RR.scored(em, p, st, min(chunk, 6300 + n_val - st), mv, f"u{st}_")
        k = r["puzzles"]
        rules = VA.rules_of(p, st, k)
        tot["puzzles"] += k
        tot["matched"] += r["matched"] * k
        tot["exact"] += r["exact"] * k
        for x in RULES:
            c = sum(1 for q in rules for a in ATTRS if q[a.capitalize()] == x)
            tot["hits"][x] += r["per_rule"][x] * c / 100
            tot["count"][x] += c
        n_cols = r["n_cols"]
    n = tot["puzzles"]
    return {"file": p, "n_cols": n_cols, "maxval": mv, "puzzles": n, "matched": tot["matched"] / n,
            "exact": tot["exact"] / n, "per_rule": {x: 100 * tot["hits"][x] / max(1, tot["count"][x]) for x in RULES}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default=RR.TRANSFER[0])
    ap.add_argument("--transfer", nargs="*", default=RR.TRANSFER)
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--n-sel", type=int, default=300)
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--widths", default="32,64,128")
    ap.add_argument("--emb", type=int, default=16, help="width of a digit's learned vector")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--train-epochs", type=int, default=60)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--save-dir", default=None)
    ap.add_argument("--eval", default=None, help="score this run on the --transfer files (any rows, any values)")
    ap.add_argument("--chunk", type=int, default=1000, help="puzzles grounded at a time when scoring")
    ap.add_argument("--eval-out", default="transfer_eval.json")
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

    if args.eval:
        a = json.load(open(os.path.join(args.eval, "best.json")))["args"]
        args.widths, args.emb = a["widths"], a["emb"]
    widths = [int(x) for x in args.widths.split(",")]

    def model_for(mv):
        mm = build_digit_template(widths, mv, args.emb)
        mm.build(Settings(optimizer=Adam(lr=args.lr), error_function=MSE(), iso_value_compression=False,
                          chain_pruning=False))
        return mm

    def score_all(ckpt):
        out_path = os.path.join(ckpt, args.eval_out)
        done = json.load(open(out_path)) if os.path.exists(out_path) else {}
        for p in args.transfer:
            if p in done:
                print(RR.line(done[p]), f"values 0..{done[p]['maxval']} (already scored)", flush=True)
                continue
            done[p] = score_file(model_for, ckpt, p, args.n_val, args.chunk)
            print(RR.line(done[p]), f"values 0..{done[p]['maxval']}", flush=True)
            json.dump(done, open(out_path, "w"), indent=1)

    if args.eval:
        score_all(args.eval)
        return

    maxval = VA.maxval_of(args.train)
    model = model_for(maxval)
    n_w = sum(np.asarray(v).size for v in model.state_dict()["weights"].values())
    t = time.time()
    B.configure(n_cols=B.row_length(B.load_iravenx(args.train, 0, 1)[0][0]), maxval=maxval)
    sets = {"train": B.load_iravenx(args.train, 0, args.n), "sel": B.load_iravenx(args.train, 6000, args.n_sel)}
    rules_sel = VA.rules_of(args.train, 6000, args.n_sel)
    built = {k: list(model.build_dataset(Dataset(RR.samples_of(s, k, maxval)))) for k, s in sets.items()}
    print(f"facet, digit codes, no column averages: widths {args.widths}, digit vectors {args.emb}, {n_w} weights, "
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
    del built, model
    if args.save_dir:
        score_all(args.save_dir)


if __name__ == "__main__":
    main()
