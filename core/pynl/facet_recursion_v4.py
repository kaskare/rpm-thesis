#!/usr/bin/env python3
"""Row recursion v4 on the facet kernel: v3 (facet_recursion.py) with three changes made after tracing v3's checks on
long rows (notes docs/NOTES_2026-12-06.md, "Trace of row recursion v3's checks"). No average and no pooling of any kind.

  1. The check between neighbours n(Q, A, V) has no first and no last flag and no running sum: the same check at every
     position along next (a translation symmetry v3 broke). It reads the step from the predecessor P's value to V (one
     learned vector per offset -2..2), P's own step, whether V is in row 1, and whether V was seen earlier in this row.
  2. An end check e(Q, A, V), read only at the last panels and at the missing panel m: the same features plus whether V
     equals the running sum or the running difference. It is the only place the running sum enters.
  3. Checks that can be exactly 1: c = min(1, (1 + eps) sigmoid(x)) = 1 - relu(1 - (1 + eps) sigmoid(x)). A check past
     sigmoid 1 / (1 + eps) costs nothing in the AND, however long the row; below that it has the sigmoid's gradient.

Written in, as in v3:
      ok(first) = n at the first panel;  ok(Q) = relu(ok(P) + n(Q) - 1)             exact AND along next, per channel
      end(L) = relu(ok(L) + e(L) - 1)                                               L the last panel of r1 and of r2
      ctx(A) = relu(end(r1's last) + end(r2's last) - 1)
      g(A, V) = relu(ctx(A) + ok(q) + n(m, A, V) + e(m, A, V) - 3)
      ans(A, V) = u . g(A, V), softmax over the values
Every rule has at most one grounding per head atom, so no neuron's number of inputs depends on the row length, the
number of rows or the value range. The facts are facet_recursion.py's.

    python3 core/pynl/facet_recursion_v4.py --seed 0 --save-dir experiments/facet_recursion_v4_n3_m50_s0
    python3 core/pynl/facet_recursion_v4.py --eval experiments/facet_recursion_v4_n3_m50_s0 --transfer <files>
"""
import argparse, json, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_hub_grounding as B
import value_axis as VA
import facet_recursion as F

ATTRS, RULES, OFFSETS, oname = F.ATTRS, F.RULES, F.OFFSETS, F.oname
TRANSFER, VALUES = F.TRANSFER, F.VALUES
samples_of = F.samples_of


def build_template(maxval, d=16, C=8, open_=2.0, eps=0.1):
    from neuralogic.core import Model, R, V, Transformation, Metadata, Combination
    m = Model()
    tanh = Metadata(transformation=Transformation.TANH)
    ident = Metadata(transformation=Transformation.IDENTITY)
    relu = Metadata(transformation=Transformation.RELU)
    sig = Metadata(transformation=Transformation.SIGMOID)
    z = lambda a: a[0.0].fixed()                      # a logic literal: it must exist, it adds nothing
    # the same in a rule whose value is a vector: the zero must have the rule's width, or the backward pass fails
    zD, zC, z1 = (lambda a: a[[0.0] * d].fixed()), (lambda a: a[[0.0] * C].fixed()), (lambda a: a[[0.0]].fixed())
    eye = lambda a, k=1.0: a[(k * np.eye(C)).tolist()].fixed()   # a channel vector times k, fixed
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

    def check(name, guard, end):
        """features of "Q holds V" -> two tanh layers -> C channels -> min(1, (1 + eps) sigmoid)"""
        h, h2, s, t = (R.get(f"{name}{x}") for x in ("h", "h2", "s", "t"))
        H = lambda *body: (h(V.Q, V.A, V.V) <= (zD(R.cand(V.Q, V.A, V.V)),) + guard + body) | ident
        m.add_rules([H(vec())])
        for k in OFFSETS:                                                   # the step from P's value to V
            m.add_rules([H(zD(R.next(V.P, V.Q)), zD(R.x(V.P, V.A, V.U)), zD(R.off(V.U, V.V, oname(k))), vec())])
        m.add_rules([H(zD(R.next(V.P, V.Q)), R.sP(V.P, V.A)[d, d]),                     # P's own step
                     H(*last_of("r1", V.L, zD), zD(R.seen(V.L, V.A, V.V)), vec()),        # V is in row 1
                     H(zD(R.next(V.P, V.Q)), zD(R.seen(V.P, V.A, V.V)), vec())])          # V was seen earlier in this row
        if end:
            m.add_rules([H(zD(R.next(V.P, V.Q)), zD(R.sp(V.P, V.A, V.V)), vec()),         # V is the running sum
                         H(zD(R.next(V.P, V.Q)), zD(R.sm(V.P, V.A, V.V)), vec())])        # V is the running difference
        m.add_rules([(h / 3) | tanh,
                     (h2(V.Q, V.A, V.V) <= (h(V.Q, V.A, V.V)[d, d], vec())) | ident, (h2 / 3) | tanh,
                     (s(V.Q, V.A, V.V) <= (h2(V.Q, V.A, V.V)[C, d], const(open_))) | ident, (s / 3) | sig,
                     (t(V.Q, V.A, V.V) <= (eye(s(V.Q, V.A, V.V), -(1 + eps)), const(1))) | ident, (t / 3) | relu,
                     (R.get(name)(V.Q, V.A, V.V) <= (eye(t(V.Q, V.A, V.V), -1.0), const(1))) | ident,
                     (R.get(name) / 3) | ident])

    check("n", (), end=False)                                   # between neighbours, at every panel
    check("e", (zD(R.last(V.Q)),), end=True)                    # at the end only: the last panels and m

    # the checks at each real panel's own value
    for c in ("n", "e"):
        m += (R.get(f"{c}r")(V.Q, V.A) <= (eye(R.get(c)(V.Q, V.A, V.V)), zC(R.x(V.Q, V.A, V.V)))) | ident
        m += (R.get(f"{c}r") / 2) | ident
    # the neighbour checks joined along next by an exact AND, the end check added once at the end
    m += (R.ok(V.P, V.A) <= (zC(R.first(V.P)), eye(R.nr(V.P, V.A)))) | ident
    m += (R.ok(V.Q, V.A) <= (zC(R.next(V.P, V.Q)), eye(R.ok(V.P, V.A)), eye(R.nr(V.Q, V.A)), const(-1))) | ident
    m += (R.ok / 2) | relu
    m += (R.end(V.L, V.A) <= (zC(R.last(V.L)), eye(R.ok(V.L, V.A)), eye(R.er(V.L, V.A)), const(-1))) | ident
    m += (R.end / 2) | relu
    m += (R.ctx(V.A) <= last_of("r1", V.L, zC) + last_of("r2", V.M, zC) + (eye(R.end(V.L, V.A)), eye(R.end(V.M, V.A)),
                                                                   const(-1))) | ident
    m += (R.ctx / 1) | relu
    m += (R.g(V.A, V.V) <= (eye(R.ctx(V.A)), eye(R.ok("q", V.A)), eye(R.n("m", V.A, V.V)), eye(R.e("m", V.A, V.V)),
                            const(-3))) | ident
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
    model = build_template(maxval, a.d, a.channels, a.open, a.eps)
    model.build(Settings(optimizer=Adam(lr=a.lr), error_function=MSE(), iso_value_compression=False, chain_pruning=False))
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default=TRANSFER[0])
    ap.add_argument("--transfer", nargs="*", default=TRANSFER + VALUES)
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--n-sel", type=int, default=300)
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--chunk", type=int, default=250)
    ap.add_argument("--d", type=int, default=16, help="width of the checks' hidden layers")
    ap.add_argument("--channels", type=int, default=8, help="number of checks C")
    ap.add_argument("--open", type=float, default=2.0, help="fixed offset inside every check's sigmoid")
    ap.add_argument("--eps", type=float, default=0.1, help="check = min(1, (1 + eps) sigmoid)")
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
        for k in ("d", "channels", "open", "eps", "lr"):
            setattr(args, k, a[k])
        F.score_all(args.eval, args.transfer, args, new=new_model)
        return

    maxval = VA.maxval_of(args.train)
    model = new_model(maxval, args)
    n_w = sum(np.asarray(v).size for v in model.state_dict()["weights"].values())
    t = time.time()
    B.configure(n_cols=B.row_length(B.load_iravenx(args.train, 0, 1)[0][0]), maxval=maxval)
    sets = {"train": B.load_iravenx(args.train, 0, args.n), "sel": B.load_iravenx(args.train, 6000, args.n_sel)}
    rules_sel = VA.rules_of(args.train, 6000, args.n_sel)
    built = {k: list(model.build_dataset(Dataset(samples_of(s, k, maxval)))) for k, s in sets.items()}
    print(f"row recursion v4 on the facet kernel (no pooling): {n_w} learned weights, d {args.d}, {args.channels} checks, "
          f"open {args.open}, eps {args.eps}, values 0..{maxval}, trained on rows of {len(B.COLS)}, {args.n} puzzles, "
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
    del built
    if args.save_dir:
        F.score_all(args.save_dir, args.transfer, args, new=new_model)


if __name__ == "__main__":
    main()
