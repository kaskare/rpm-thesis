#!/usr/bin/env python3
"""Row recursion v3 on the facet model with values as constants: learned checks between neighbouring panels, joined
along next by an exact AND, with no average and no pooling of any kind (notes docs/NOTES_2026-12-06.md).

What is learned and what is written in:
  - learned: a check c(Q, A, V) in [0, 1], C channels, of "panel Q holds value V". It reads only local features of Q and
    its predecessor P, each a learned vector: the step from P's value to V as one of the offsets -2..2 (the facet model's
    kernel along the values, one vector per offset), P's own step (the same kind of kernel, through a matrix), whether
    V is in row 1, whether V was already seen in this row, whether V equals the running sum or the running difference
    of the row so far, and whether Q is the first or the last panel. Two tanh layers, then a sigmoid with a fixed
    offset of --open, so every check starts near 1 (open) and training learns where to close it.
  - written in: how the checks combine along the row, and the walks that carry what a check reads from further back.
      ok(first) = c at the first panel;  ok(Q) = relu(ok(P) + c(Q) - 1)            exact AND along next, per channel
      seen, sp, sm                                                                 the values so far, the running sum
                                                                                   and difference: existence only
      ctx(A) = relu(ok(r1's last) + ok(r2's last) - 1)                             the channels both rows keep
      g(A, V) = relu(ctx(A) + ok(q) + c(m, A, V) - 2)                              the question row keeps them, and
                                                                                   so does V at the missing panel m
      ans(A, V) = u . g(A, V), softmax over the values
The missing panel is a constant m after q (next(q, m), last(m)); its value is not given, so its check is read at every
value. The same check is applied to the complete rows' panels and to the candidates, so a channel that holds on both
complete rows is the rule the answer must keep.

Kept from the facet model with values as constants (facet_axis.py): values as constants, the off and plus facts, the
kernel of one learned vector per offset, an answer score at every value and the softmax over them. Dropped: the facet
layers, every MAX and every average. Every rule has at most one grounding per head atom, so no neuron's number of
inputs depends on the row length, the number of rows or the value range. The facts are row_recursion.py's plus m.

    python3 core/pynl/facet_recursion.py --seed 0 --save-dir experiments/facet_recursion_n3_m50_s0
    python3 core/pynl/facet_recursion.py --eval experiments/facet_recursion_n3_m50_s0 --transfer <files>
"""
import argparse, json, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_hub_grounding as B
import value_axis as VA
import row_recursion as RR
import row_recursion_v2 as R2

ATTRS, RULES, OFFSETS, oname = RR.ATTRS, RR.RULES, RR.OFFSETS, RR.oname
TRANSFER, VALUES = R2.TRANSFER, R2.VALUES


def facts_of(panels, gid):
    from neuralogic.core import R
    return RR.facts_of(panels, gid) + [R.next("q", "m"), R.last("m"), R.hyp("m")]


def samples_of(data, tag, maxval):
    from neuralogic.core import R
    from neuralogic.dataset import Sample
    return [Sample(R.out(f"{tag}{i}")[VA.value_target([pz[B.N_CTX + y][0]], maxval).tolist()], facts_of(pz, f"{tag}{i}"))
            for i, (pz, y, _) in enumerate(data)]


def build_template(maxval, d=16, C=8, open_=4.0):
    from neuralogic.core import Model, R, V, Transformation, Metadata, Combination
    m = Model()
    tanh = Metadata(transformation=Transformation.TANH)
    ident = Metadata(transformation=Transformation.IDENTITY)
    relu = Metadata(transformation=Transformation.RELU)
    sig = Metadata(transformation=Transformation.SIGMOID)
    z = lambda a: a[0.0].fixed()                      # a logic literal: it must exist, it adds nothing
    # the same in a rule whose value is a vector: the zero must have the rule's width, or the backward pass fails
    zD, zC, z1 = (lambda a: a[[0.0] * d].fixed()), (lambda a: a[[0.0] * C].fixed()), (lambda a: a[[0.0]].fixed())
    eye = lambda a: a[np.eye(C).tolist()].fixed()     # a channel vector passed on unchanged
    const = lambda k: R.one[[float(k)] * C].fixed()   # a fixed vector, k in every channel
    vec = lambda: R.one[d, 1]                         # a learned vector, added when the body holds
    vals = [f"v{i}" for i in range(maxval + 1)]
    m += [R.val(v) for v in vals] + [R.one]
    m += [R.off(vals[i], vals[i + k], oname(k)) for i in range(maxval + 1) for k in OFFSETS if 0 <= i + k <= maxval]
    m += [R.plus(vals[u], vals[v], vals[u + v]) for u in range(maxval + 1) for v in range(maxval + 1 - u)]

    def last_of(rw, L, zz=z):
        return (zz(R.inrow(L, rw)), zz(R.last(L)))

    # walks along next, existence only (fixed): the values so far, the running sum and the running difference
    m += (R.seen(V.P, V.A, V.V) <= (z(R.x(V.P, V.A, V.V)),)) | ident
    m += (R.seen(V.Q, V.A, V.V) <= (z(R.next(V.P, V.Q)), z(R.seen(V.P, V.A, V.V)))) | ident
    m += (R.seen / 3) | ident
    for s, op in (("sp", lambda U, W, Vv: R.plus(U, W, Vv)), ("sm", lambda U, W, Vv: R.plus(Vv, W, U))):
        m += (R.get(s)(V.P, V.A, V.V) <= (z(R.first(V.P)), z(R.x(V.P, V.A, V.V)))) | ident
        m += (R.get(s)(V.Q, V.A, V.V) <= (z(R.next(V.P, V.Q)), z(R.get(s)(V.P, V.A, V.U)), z(R.x(V.Q, V.A, V.W)),
                                          z(op(V.U, V.W, V.V)))) | ident
        m += (R.get(s) / 3) | ident

    # the panels a check is read at: a real panel at its own value, the missing panel m at every value
    m += (R.cand(V.Q, V.A, V.V) <= (z(R.x(V.Q, V.A, V.V)),)) | ident
    m += (R.cand(V.Q, V.A, V.V) <= (z(R.hyp(V.Q)), z(R.xa(V.A)), z(R.val(V.V)))) | ident
    m += (R.cand / 3) | ident

    # P's own step, through the kernel (one vector per offset), and a bias so it always exists
    for k in OFFSETS:
        m += (R.sP(V.P, V.A) <= (zD(R.next(V.O, V.P)), zD(R.x(V.O, V.A, V.U)), zD(R.x(V.P, V.A, V.W)),
                                 zD(R.off(V.U, V.W, oname(k))), vec())) | ident
    m += (R.sP(V.P, V.A) <= (zD(R.x(V.P, V.A, V.W)), vec())) | ident
    m += (R.sP / 2) | tanh

    # the local features of "Q holds V"
    H = lambda *body: (R.h(V.Q, V.A, V.V) <= (zD(R.cand(V.Q, V.A, V.V)),) + body) | ident
    m += H(vec())
    for k in OFFSETS:                                                       # the step from P's value to V
        m += H(zD(R.next(V.P, V.Q)), zD(R.x(V.P, V.A, V.U)), zD(R.off(V.U, V.V, oname(k))), vec())
    m += H(zD(R.next(V.P, V.Q)), R.sP(V.P, V.A)[d, d])                       # P's own step
    m += H(*last_of("r1", V.L, zD), zD(R.seen(V.L, V.A, V.V)), vec())            # V is in row 1
    m += H(zD(R.next(V.P, V.Q)), zD(R.seen(V.P, V.A, V.V)), vec())            # V was seen earlier in this row
    m += H(zD(R.next(V.P, V.Q)), zD(R.sp(V.P, V.A, V.V)), vec())              # V is the running sum
    m += H(zD(R.next(V.P, V.Q)), zD(R.sm(V.P, V.A, V.V)), vec())              # V is the running difference
    m += H(zD(R.first(V.Q)), vec())
    m += H(zD(R.last(V.Q)), vec())
    m += (R.h / 3) | tanh
    m += (R.h2(V.Q, V.A, V.V) <= (R.h(V.Q, V.A, V.V)[d, d], vec())) | ident
    m += (R.h2 / 3) | tanh
    m += (R.c(V.Q, V.A, V.V) <= (R.h2(V.Q, V.A, V.V)[C, d], const(open_))) | ident
    m += (R.c / 3) | sig

    # the checks joined along next by an exact AND, per channel
    m += (R.cr(V.Q, V.A) <= (eye(R.c(V.Q, V.A, V.V)), zC(R.x(V.Q, V.A, V.V)))) | ident
    m += (R.cr / 2) | ident
    m += (R.ok(V.P, V.A) <= (zC(R.first(V.P)), eye(R.cr(V.P, V.A)))) | ident
    m += (R.ok(V.Q, V.A) <= (zC(R.next(V.P, V.Q)), eye(R.ok(V.P, V.A)), eye(R.cr(V.Q, V.A)), const(-1))) | ident
    m += (R.ok / 2) | relu
    m += (R.ctx(V.A) <= last_of("r1", V.L, zC) + last_of("r2", V.M, zC) + (eye(R.ok(V.L, V.A)), eye(R.ok(V.M, V.A)),
                                                                   const(-1))) | ident
    m += (R.ctx / 1) | relu
    m += (R.g(V.A, V.V) <= (eye(R.ctx(V.A)), eye(R.ok("q", V.A)), eye(R.c("m", V.A, V.V)), const(-2))) | ident
    m += (R.g / 2) | relu

    # every value gets a score; a softmax over the values
    m += (R.ans(V.A, V.V) <= R.g(V.A, V.V)[1, C]) | ident
    m += (R.ans(V.A, V.V) <= (z1(R.val(V.V)), z1(R.xa(V.A)), R.one[1, 1])) | ident
    m += (R.ans / 2) | ident
    for a in ATTRS:
        m += (R.dist(a) <= tuple(R.ans(a, v) for v in vals)) | Metadata(combination=Combination.CONCAT,
                                                                        transformation=Transformation.SOFTMAX)
    m += (R.dist / 1) | ident
    m += (R.out(V.G) <= (R.hidden.puzzle(V.G),) + tuple(R.dist(a) for a in ATTRS)) | Metadata(
        combination=Combination.CONCAT, transformation=Transformation.IDENTITY)
    m += (R.out / 1) | ident
    return m


def new_model(maxval, a):
    from neuralogic.core import Settings
    from neuralogic.nn import Adam, MSE
    model = build_template(maxval, a.d, a.channels, a.open)
    model.build(Settings(optimizer=Adam(lr=a.lr), error_function=MSE(), iso_value_compression=False, chain_pruning=False))
    return model


def scored(model, path, start, n, maxval, chunk):
    from neuralogic.dataset import Dataset
    tot = {"m": 0, "e": 0, "a": 0, "hits": {r: [0, 0] for r in RULES}}
    for s in range(start, start + n, chunk):
        k = min(chunk, start + n - s)
        data = B.load_iravenx(path, s, k)
        B.configure(n_cols=B.row_length(data[0][0]), maxval=maxval)
        rules = VA.rules_of(path, s, k)
        outs = model.test(list(model.build_dataset(Dataset(samples_of(data, f"u{s}_", maxval)))))
        matched, exact, ties, allv, hits = VA.score(outs, data, rules, maxval)
        tot["m"] += matched; tot["e"] += exact["all"]; tot["a"] += allv
        for r in RULES:
            tot["hits"][r][0] += hits[r][0]; tot["hits"][r][1] += hits[r][1]
    return {"file": os.path.basename(path), "n_cols": len(B.COLS), "maxval": maxval, "puzzles": n,
            "matched": 100 * tot["m"] / n, "exact": 100 * tot["e"] / n, "all_values": 100 * tot["a"] / n,
            "per_rule": {r: 100 * tot["hits"][r][0] / max(1, tot["hits"][r][1]) for r in RULES}}


def score_all(run, files, a, new=None):
    """Score a run's checkpoint on every file, the template rebuilt for each value range and the loaded weights checked
    identical; appended to <run>/transfer_eval.json (files already there are skipped)."""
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
            models[mv] = (new or new_model)(mv, a)
            models[mv].load(os.path.join(run, "template_best.bin"))
            wts = {k: np.asarray(v).tolist() for k, v in models[mv].state_dict()["weights"].items()}
            ref = ref or wts
            assert wts == ref, "the loaded weights differ between value ranges"
        r = scored(models[mv], p, 6300, a.n_val, mv, a.chunk)
        print(R2.line(r), f"all values {r['all_values']:.1f}", flush=True)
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
    ap.add_argument("--d", type=int, default=16, help="width of the check's hidden layers")
    ap.add_argument("--channels", type=int, default=8, help="number of checks C")
    ap.add_argument("--open", type=float, default=4.0, help="fixed offset inside every check's sigmoid")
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
        a = json.load(open(os.path.join(args.eval, "best.json")))["args"]
        for k in ("d", "channels", "open", "lr"):
            setattr(args, k, a[k])
        score_all(args.eval, args.transfer, args)
        return

    maxval = VA.maxval_of(args.train)
    model = new_model(maxval, args)
    n_w = sum(np.asarray(v).size for v in model.state_dict()["weights"].values())
    t = time.time()
    B.configure(n_cols=B.row_length(B.load_iravenx(args.train, 0, 1)[0][0]), maxval=maxval)
    sets = {"train": B.load_iravenx(args.train, 0, args.n), "sel": B.load_iravenx(args.train, 6000, args.n_sel)}
    rules_sel = VA.rules_of(args.train, 6000, args.n_sel)
    built = {k: list(model.build_dataset(Dataset(samples_of(s, k, maxval)))) for k, s in sets.items()}
    print(f"row recursion v3 on the facet kernel (no pooling): {n_w} learned weights, d {args.d}, {args.channels} checks, "
          f"open {args.open}, values 0..{maxval}, trained on rows of {len(B.COLS)}, {args.n} puzzles, lr {args.lr}, "
          f"seed {args.seed}; grounded in {time.time() - t:.0f}s", flush=True)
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
        score_all(args.save_dir, args.transfer, args)


if __name__ == "__main__":
    main()
