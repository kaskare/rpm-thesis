#!/usr/bin/env python3
"""Row recursion v2: row recursion v1 (row_recursion.py) with no average and no pooling of any kind (notes
docs/NOTES_2026-12-06.md, "Decision: no averages and no pooling of any kind").

Every rule has at most one grounding per head atom, so no neuron's number of inputs depends on the row length, the
number of rows or the value range. What a row contributes travels along next; where both complete rows are used they
are named (r1, r2), one input each. The facts are v1's (row_recursion.facts_of).

What changed from v1:
  stp(A, K)      :- g at r1's last panel and g at r2's last panel (both rows keep step K)     was: pooled over the rows
  pctx, mctx     :- the sum check of r1 and of r2, one input each                              was: pooled over the rows
  seen(P, A, V)  :- x(P, A, V);   seen(Q, A, V) :- next(P, Q), seen(P, A, V)                   the values up to P: a walk
                                                                                               (was: pres, a MAX over the row)
  in1(P, A)      :- 1 if P's value is seen at r1's last panel, else 0
  rep(Q, A)      :- 1 if Q's value is seen at the panel before Q, else 0
  dall(P, A)     :- at the first panel in1;  dall(Q) = relu(dall(P) + in1(Q) - rep(Q) - 1)     all or nothing, a walk
                    (1 while every value so far is in row 1 and none repeats)                  (was: dsh, an AVG share)
  dctx(A)        :- dall at r2's last panel and at q
  ans(A, V)      :- seen(r1's last, A, V), dctx(A);   ans(A, V) :- seen(q, A, V), dctx(A)
The atoms seen, in1, rep and dall carry fixed weights only (no learning): seen is used only by whether it exists, in1
and rep are exactly 0 or 1, and dall is a ReLU AND, exact on 0/1 inputs. In PyNeuraLogic an unweighted body fact adds
its value to the rule's sum, so the logic literals of these rules carry a fixed weight 0.

The output softmax over the values is the only operation across values.

    python3 core/pynl/row_recursion_v2.py --seed 0 --save-dir experiments/row_recursion_v2_n3_m50_s0
    python3 core/pynl/row_recursion_v2.py --eval experiments/row_recursion_v2_n3_m50_s0 --transfer <files>
"""
import argparse, json, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_hub_grounding as B
import value_axis as VA
import row_recursion as RR

ATTRS, RULES, OFFSETS, oname = RR.ATTRS, RR.RULES, RR.OFFSETS, RR.oname
D = "data/iravenx/center_single_shuffle_n_{}_maxval_{}.json"
TRANSFER = [D.format(n, 50) for n in (3, 4, 5, 7, 10, 15, 20)]
VALUES = [D.format(n, 100) for n in (3, 10, 20)] + [D.format(n, 1000) for n in (3, 10)]


def build_template(maxval):
    from neuralogic.core import Model, R, V, Transformation, Metadata, Combination
    m = Model()
    tanh = Metadata(transformation=Transformation.TANH)
    ident = Metadata(transformation=Transformation.IDENTITY)
    relu = Metadata(transformation=Transformation.RELU)
    w = (1, 1)
    z = lambda a: a[0.0].fixed()      # a logic literal: it must exist, it adds nothing
    c = lambda a, k: a[float(k)].fixed()
    vals = [f"v{i}" for i in range(maxval + 1)]
    m += [R.val(v) for v in vals] + [R.one]
    m += [R.off(vals[i], vals[i + k], oname(k)) for i in range(maxval + 1) for k in OFFSETS if 0 <= i + k <= maxval]
    m += [R.plus(vals[u], vals[v], vals[u + v]) for u in range(maxval + 1) for v in range(maxval + 1 - u)]

    def last_of(rw, L):
        return (z(R.inrow(L, rw)), z(R.last(L)))

    # steps (as v1)
    m += (R.e(V.Q, V.A, V.K) <= (R.next(V.P, V.Q), R.x(V.P, V.A, V.U), R.x(V.Q, V.A, V.W), R.off(V.U, V.W, V.K))) | ident
    m += (R.e / 3) | ident
    m += (R.g(V.Q, V.A, V.K) <= (R.next(V.P, V.Q), R.first(V.P), R.e(V.Q, V.A, V.K)[w], R.one[w])) | tanh
    m += (R.g(V.Q, V.A, V.K) <= (R.next(V.P, V.Q), R.g(V.P, V.A, V.K)[w], R.e(V.Q, V.A, V.K)[w], R.one[w])) | tanh
    m += (R.g / 3) | tanh
    # both complete rows keep step K: r1 and r2 named, one input each
    m += (R.stp(V.A, V.K) <= last_of("r1", V.L) + last_of("r2", V.M)
          + (R.g(V.L, V.A, V.K)[w], R.g(V.M, V.A, V.K)[w], R.one[w])) | ident
    m += (R.stp / 2) | tanh
    m += (R.ans(V.A, V.V) <= (R.g("q", V.A, V.K)[w], R.stp(V.A, V.K)[w], R.x("q", V.A, V.U), R.off(V.U, V.V, V.K),
                              R.one[w])) | tanh

    # sums, both directions (as v1); the row contexts name r1 and r2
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
        m += (ctx(V.A) <= (chk("r1", V.A)[w], chk("r2", V.A)[w], R.one[w])) | ident
        m += (ctx / 1) | tanh
        m += (R.ans(V.A, V.V) <= (s("q", V.A, V.V)[w], ctx(V.A)[w], R.one[w])) | tanh

    # sets, as walks along next (fixed weights only)
    m += (R.seen(V.P, V.A, V.V) <= (z(R.x(V.P, V.A, V.V)),)) | ident
    m += (R.seen(V.Q, V.A, V.V) <= (z(R.next(V.P, V.Q)), z(R.seen(V.P, V.A, V.V)))) | ident
    m += (R.seen / 3) | ident
    m += (R.in1(V.P, V.A) <= (z(R.x(V.P, V.A, V.V)),) + last_of("r1", V.L) + (z(R.seen(V.L, V.A, V.V)),
                                                                             c(R.one, 1))) | ident
    m += (R.in1(V.P, V.A) <= (z(R.x(V.P, V.A, V.V)),)) | ident
    m += (R.in1 / 2) | ident
    m += (R.rep(V.Q, V.A) <= (z(R.next(V.P, V.Q)), z(R.x(V.Q, V.A, V.V)), z(R.seen(V.P, V.A, V.V)), c(R.one, 1))) | ident
    m += (R.rep(V.Q, V.A) <= (z(R.x(V.Q, V.A, V.V)),)) | ident
    m += (R.rep / 2) | ident
    m += (R.dall(V.P, V.A) <= (z(R.first(V.P)), c(R.in1(V.P, V.A), 1))) | ident
    m += (R.dall(V.Q, V.A) <= (z(R.next(V.P, V.Q)), c(R.dall(V.P, V.A), 1), c(R.in1(V.Q, V.A), 1),
                               c(R.rep(V.Q, V.A), -1), c(R.one, -1))) | ident
    m += (R.dall / 2) | relu
    m += (R.dctx(V.A) <= last_of("r2", V.L) + (R.dall(V.L, V.A)[w], R.dall("q", V.A)[w], R.one[w])) | ident
    m += (R.dctx / 1) | tanh
    m += (R.ans(V.A, V.V) <= last_of("r1", V.L) + (z(R.seen(V.L, V.A, V.V)), R.dctx(V.A)[w], R.one[w])) | tanh
    m += (R.ans(V.A, V.V) <= (z(R.seen("q", V.A, V.V)), R.dctx(V.A)[w], R.one[w])) | tanh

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


def new_model(maxval, lr):
    from neuralogic.core import Settings
    from neuralogic.nn import Adam, MSE
    model = build_template(maxval)
    model.build(Settings(optimizer=Adam(lr=lr), error_function=MSE(), iso_value_compression=False, chain_pruning=False))
    return model


def scored(model, path, start, n, maxval, chunk):
    """As row_recursion.scored, in chunks of puzzles (the plus table of 0..1000 is large)."""
    from neuralogic.dataset import Dataset
    tot = {"m": 0, "e": 0, "a": 0, "hits": {r: [0, 0] for r in RULES}}
    for s in range(start, start + n, chunk):
        k = min(chunk, start + n - s)
        data = B.load_iravenx(path, s, k)
        B.configure(n_cols=B.row_length(data[0][0]), maxval=maxval)
        rules = VA.rules_of(path, s, k)
        outs = model.test(list(model.build_dataset(Dataset(RR.samples_of(data, f"u{s}_", maxval)))))
        matched, exact, ties, allv, hits = VA.score(outs, data, rules, maxval)
        tot["m"] += matched; tot["e"] += exact["all"]; tot["a"] += allv
        for r in RULES:
            tot["hits"][r][0] += hits[r][0]; tot["hits"][r][1] += hits[r][1]
    return {"file": os.path.basename(path), "n_cols": len(B.COLS), "maxval": maxval, "puzzles": n,
            "matched": 100 * tot["m"] / n, "exact": 100 * tot["e"] / n, "all_values": 100 * tot["a"] / n,
            "per_rule": {r: 100 * tot["hits"][r][0] / max(1, tot["hits"][r][1]) for r in RULES}}


def line(r):
    return f"values 0-{r['maxval']:<4} " + RR.line(r)


def score_all(run, files, n_val, chunk, lr):
    """Score a run's checkpoint on every file, the template rebuilt for each file's value range; results are appended to
    <run>/transfer_eval.json (files already there are skipped)."""
    out = os.path.join(run, "transfer_eval.json")
    done = json.load(open(out)) if os.path.exists(out) else []
    have = {r["file"] for r in done}
    ref, models = None, {}
    for p in files:
        if os.path.basename(p) in have:
            continue
        mv = VA.maxval_of(p)
        if mv not in models:
            models.clear()
            models[mv] = new_model(mv, lr)
            models[mv].load(os.path.join(run, "template_best.bin"))
            wts = {k: np.asarray(v).tolist() for k, v in models[mv].state_dict()["weights"].items()}
            ref = ref or wts
            assert wts == ref, "the loaded weights differ between value ranges"
        r = scored(models[mv], p, 6300, n_val, mv, chunk)
        print(line(r), flush=True)
        done.append(r)
        json.dump(done, open(out, "w"), indent=1)
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default=TRANSFER[0])
    ap.add_argument("--transfer", nargs="*", default=TRANSFER + VALUES)
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--n-sel", type=int, default=300)
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--chunk", type=int, default=250)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--train-epochs", type=int, default=30)
    ap.add_argument("--eval-every", type=int, default=2)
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
    from neuralogic.dataset import Dataset

    if args.eval:
        score_all(args.eval, args.transfer, args.n_val, args.chunk, args.lr)
        return

    maxval = VA.maxval_of(args.train)
    model = new_model(maxval, args.lr)
    n_w = sum(np.asarray(v).size for v in model.state_dict()["weights"].values())
    t = time.time()
    B.configure(n_cols=B.row_length(B.load_iravenx(args.train, 0, 1)[0][0]), maxval=maxval)
    sets = {"train": B.load_iravenx(args.train, 0, args.n), "sel": B.load_iravenx(args.train, 6000, args.n_sel)}
    rules_sel = VA.rules_of(args.train, 6000, args.n_sel)
    built = {k: list(model.build_dataset(Dataset(RR.samples_of(s, k, maxval)))) for k, s in sets.items()}
    print(f"row recursion v2 (no pooling): {n_w} weights (fixed ones included), values 0..{maxval}, trained on rows of "
          f"{len(B.COLS)}, {args.n} puzzles, lr {args.lr}, seed {args.seed}; grounded in {time.time() - t:.0f}s",
          flush=True)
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
    del built
    if args.save_dir:
        score_all(args.save_dir, args.transfer, args.n_val, args.chunk, args.lr)


if __name__ == "__main__":
    main()
