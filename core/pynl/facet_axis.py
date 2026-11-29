#!/usr/bin/env python3
"""The facet model with the values left unnamed, and plus (plan §4d, item 1).

The facet model with column roles (bench_hub_grounding.build_facet_template, cols="roles") reads every value as a
thermometer code, with a weight per code bit, so every value is named and nothing it learns at one value carries to
another. Here the same structure reads values as constants of the template, as the value axis does (value_axis.py,
notes §27), and the rows can use addition as a background relation. Nothing else changes: the facets, the role-pair
messages along a row, the panel summaries, the row relation, the context and the answer are the facet model's, each
written with the value V as one more variable. What the value axis also has and this model does not: the counts per
value, the distinct values and the overlap of a row with the question row (pr, nd, ov), the pair descriptors along
next, and the two scoring layers.

I-RAVEN-X center_single (one object per panel, one component k0). Facts per puzzle:
  x(O, A, v17)        object O has value 17 for attribute A
  obj, ocomp, samepos, col(P, first|mid|last), inrow, full, next, qlast, qcomp   as in the facet model
Background facts: val(V); off(U, V, k), V = U + k for k in -K..K; plus(U, W, V), U + W = V (with plus).

Template (one weight set for all attributes, all values and the one component):
  f0(O, A, V)     :- x(O, A, U), off(U, V, k)              one weight vector per offset k: the input code becomes
                                                            a kernel along the values, around the object's value
  f_k(O, A, V)    :- the panel-component summary pv_k(P, C, A, V); the same-position objects of the row's other
                     columns at the same V, one weight set per role pair; the residual; NORM. A message is taken
                     only at the values of O's own window, sup(O, A, V) (the kernel's reach around its value)
  vF(P, C, A, V)  :- the component's value pt(P, C, A, V), and the mean of its final facets
  relv(Rw, C, A, V) :- a complete row's panels at V, one rule per role                   (the row relation at V)
  rel(Rw, C, A)   :- relv averaged over the values                                         (value-free)
  ctx(C, A)       :- the complete rows' rel                                                (value-free)
  ans(C, A, V)    :- the question row's panels at V by role, the complete rows' relv at V, and ctx at every V
  dist(A)         :- one score per value from ans, a softmax over the values
The facet model's ctx is a function of the rows' values. Written with V, it splits into the part at each value
(relv, read by ans at the same V) and the part pooled over the values (rel, ctx): that is the only way for it to
move with the values.

With plus (the value axis's --learned-plus): a row's state walks along the row on the value nodes,
  st(P, C, A, V)  :- col(P, first), pt(P, C, A, V)                                        start at the first value
  st(Q, C, A, V)  :- next(P, Q), st(P, C, A, U), x(Q's object, A, W), plus(U, W, V)        add W
  st(Q, C, A, V)  :- next(P, Q), st(P, C, A, U), x(Q's object, A, W), plus(V, W, U)        take W away
  ck(Rw, C, A)    :- the state before a complete row's last panel, at that panel's value  (read by ctx)
  ans(C, A, V)    :- the question row's state at V
one weight matrix per direction, the same at every value and every step. Without plus (--no-plus) the model is
exactly shift-equivariant (--check-shift).

    python3 core/pynl/facet_axis.py --n 6000 --train-epochs 60 --save-dir experiments/facet_axis_n10_m50_s0 --seed 0
    python3 core/pynl/facet_axis.py --n 6000 --train-epochs 60 --no-plus --save-dir experiments/facet_axis_n10_m50_noplus_s0 --seed 0
    python3 core/pynl/facet_axis.py --check-shift --no-plus          # random weights: exact shift equivariance
    python3 core/pynl/facet_axis.py --bench 100                      # grounding time and heap per puzzle
    python3 core/pynl/facet_axis.py --eval <run> --iravenx <file>    # score a run on any value range
Evaluation as for the value axis: matched and exact through bench_hub_grounding.evaluate (the value distributions
turned into thermometer codes), and the exact value per rule by argmax.
"""
import argparse, json, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_hub_grounding as B
import value_axis as VA

ATTRS = VA.ATTRS
OFFSETS = VA.OFFSETS
RULES = VA.RULES
ROLES = B.ROLES
oname = VA.oname


def build_axis_template(widths, maxval, plus=True, offsets=OFFSETS):
    """widths = [w0, w1, ..., wL] as in the facet model: f0 has width w0, facet layer k width wk, everything above
    the facets wL. The role pairs are the facet model's with column roles."""
    from neuralogic.core import Model, R, V, Transformation, Aggregation, Metadata, Combination
    w = list(widths)
    L, W = len(w) - 1, w[-1]
    m = Model()
    S = R.hidden
    avg = Metadata(aggregation=Aggregation.AVG)
    tanh = Metadata(transformation=Transformation.TANH)
    ident = Metadata(transformation=Transformation.IDENTITY)
    vals = [f"v{i}" for i in range(maxval + 1)]
    names = B.col_names(True)
    pairs = [(a, b) for a in ROLES for b in ROLES if a != b or (a == "mid" and names.count("mid") > 1)]
    ql = f"p{B.ROWS['r3'][-1]}"                 # the question row's last context panel, named (value_axis.py: the
    #                                            grounder is far slower when the state is joined with qlast(P))
    # background knowledge: the values, the offsets along them, and addition as a relation
    m += [R.val(v) for v in vals]
    m += [R.off(vals[i], vals[i + k], oname(k)) for i in range(maxval + 1) for k in offsets if 0 <= i + k <= maxval]
    if plus:
        m += [R.plus(vals[u], vals[v], vals[u + v]) for u in range(maxval + 1) for v in range(maxval + 1 - u)]
    # an object's window: the values the kernel reaches from its own value (no weights)
    m += R.sup(V.O, V.A, V.V) <= (R.x(V.O, V.A, V.U), S.off(V.U, V.V, V.K))
    m += (R.sup / 3) | ident

    # the facets: f0 is the kernel (one weight vector per offset), then the facet model's layers at every value
    for k in offsets:
        m += R.f0(V.O, V.A, V.V) <= (R.x(V.O, V.A, V.U)[w[0], 1], S.off(V.U, V.V, oname(k)))
    m += (R.f0 / 3) | tanh
    mine = (S.obj(V.P, V.O), S.ocomp(V.O, V.C))
    for k in range(1, L + 1):
        prev, f, pv = R.get(f"f{k - 1}"), R.get(f"f{k}"), R.get(f"pv{k}")
        m += (pv(V.P, V.C, V.A, V.V) <= mine + (prev(V.O, V.A, V.V)[w[k], w[k - 1]],)) | avg
        m += f(V.O, V.A, V.V) <= mine + (pv(V.P, V.C, V.A, V.V)[w[k], w[k]],)
        for a, b in pairs:
            m += (f(V.O, V.A, V.V) <= (S.sup(V.O, V.A, V.V), S.samepos(V.O1, V.O), S.obj(V.P, V.O), S.col(V.P, a),
                                        S.obj(V.Q, V.O1), S.col(V.Q, b), prev(V.O1, V.A, V.V)[w[k], w[k - 1]])) | avg
        m += (pv / 4) | tanh
        if w[k] == w[k - 1]:
            m += f(V.O, V.A, V.V) <= prev(V.O, V.A, V.V)
        else:
            m += f(V.O, V.A, V.V) <= prev(V.O, V.A, V.V)[w[k], w[k - 1]]
        m += (f / 3) | Metadata(transformation=Transformation.NORM)

    # the panel-component summaries
    m += (R.pt(V.P, V.C, V.A, V.V) <= mine + (R.x(V.O, V.A, V.V),)) | Metadata(aggregation=Aggregation.AVG,
                                                                              transformation=Transformation.IDENTITY)
    m += (R.pt / 4) | ident
    m += R.vF(V.P, V.C, V.A, V.V) <= R.pt(V.P, V.C, V.A, V.V)[W, 1]
    m += (R.vF(V.P, V.C, V.A, V.V) <= mine + (R.get(f"f{L}")(V.O, V.A, V.V)[W, W],)) | avg
    m += (R.vF / 4) | tanh

    # the row relation at every value, and pooled over the values
    for role in ROLES:
        m += (R.relv(V.Rw, V.C, V.A, V.V) <= (S.full(V.Rw), S.inrow(V.P, V.Rw), S.col(V.P, role),
                                               R.vF(V.P, V.C, V.A, V.V)[W, W])) | avg
    m += (R.relv / 4) | tanh
    m += (R.rel(V.Rw, V.C, V.A) <= R.relv(V.Rw, V.C, V.A, V.V)[W, W]) | avg
    m += (R.rel / 3) | tanh
    m += (R.ctx(V.C, V.A) <= (S.full(V.Rw), R.rel(V.Rw, V.C, V.A)[W, W])) | avg

    if plus:
        # the row's state on the value nodes: from the first panel's value, through plus, adding the next panel's
        # value W or taking it away; one weight matrix per direction
        m += R.st(V.P, V.C, V.A, V.V) <= (S.col(V.P, "first"), R.pt(V.P, V.C, V.A, V.V)[W, 1])
        step = (S.obj(V.Q, V.O), S.ocomp(V.O, V.C), S.x(V.O, V.A, V.X))
        m += R.st(V.Q, V.C, V.A, V.V) <= (S.next(V.P, V.Q), R.st(V.P, V.C, V.A, V.U)[W, W]) + step + (
            S.plus(V.U, V.X, V.V),)
        m += R.st(V.Q, V.C, V.A, V.V) <= (S.next(V.P, V.Q), R.st(V.P, V.C, V.A, V.U)[W, W]) + step + (
            S.plus(V.V, V.X, V.U),)
        m += (R.st / 4) | tanh
        # back to a panel: the state before a complete row's last panel, at that panel's value
        m += R.ck(V.Rw, V.C, V.A) <= (S.full(V.Rw), S.inrow(V.L, V.Rw), S.col(V.L, "last"), S.next(V.P, V.L),
                                      R.st(V.P, V.C, V.A, V.V)[W, W], S.obj(V.L, V.O), S.ocomp(V.O, V.C),
                                      S.x(V.O, V.A, V.V))
        m += (R.ck / 3) | tanh
        m += (R.ctx(V.C, V.A) <= (S.full(V.Rw), R.ck(V.Rw, V.C, V.A)[W, W])) | avg
    m += (R.ctx / 2) | tanh

    # the answer at every value
    for role in ROLES[:2]:
        m += (R.ans(V.C, V.A, V.V) <= (S.inrow(V.P, "r3"), S.col(V.P, role), R.vF(V.P, V.C, V.A, V.V)[W, W])) | avg
    m += (R.ans(V.C, V.A, V.V) <= (S.full(V.Rw), R.relv(V.Rw, V.C, V.A, V.V)[W, W])) | avg
    m += R.ans(V.C, V.A, V.V) <= (S.val(V.V), R.ctx(V.C, V.A)[W, W])
    if plus:
        m += R.ans(V.C, V.A, V.V) <= R.st(ql, V.C, V.A, V.V)[W, W]
    m += (R.ans / 3) | tanh
    # the decoder: one score per value (the same weights at every value), a softmax over the values
    m += R.s(V.A, V.V) <= (S.qcomp(V.G, V.C), R.ans(V.C, V.A, V.V)[1, W])
    m += (R.s / 2) | ident
    for a in ATTRS:
        m += (R.dist(a) <= tuple(R.s(a, v) for v in vals)) | Metadata(combination=Combination.CONCAT,
                                                                      transformation=Transformation.SOFTMAX)
    m += (R.dist / 1) | ident
    m += (R.out(V.G) <= (S.puzzle(V.G),) + tuple(R.dist(a) for a in ATTRS)) | Metadata(
        combination=Combination.CONCAT, transformation=Transformation.IDENTITY)
    m += (R.out / 1) | ident
    return m


def axis_facts(panels, gid):
    """The facet model's structure facts with column roles and next (B.puzzle_facts), and every object's values."""
    from neuralogic.core import R
    facts = B.puzzle_facts(panels, gid, col_roles=True, fold=True) + [R.qcomp(gid, "k0")]
    for p in range(B.N_CTX):
        for i, o in enumerate(panels[p]):
            oid = f"p{p}o{i}"
            facts.append(R.ocomp(oid, "k0"))
            facts += [R.x(oid, a, f"v{o[a]}") for a in ATTRS]
    return facts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iravenx", default="data/iravenx/center_single_shuffle_n_10_maxval_50.json")
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--n-sel", type=int, default=300)
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--widths", default="32,64,128", help="as the facet model's --widths")
    ap.add_argument("--kernel", type=int, default=max(OFFSETS), help="the offsets of f0: -K..K")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--train-epochs", type=int, default=60)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--no-plus", action="store_true", help="without the plus relation (exactly shift-equivariant)")
    ap.add_argument("--save-dir", default=None)
    ap.add_argument("--seed", type=int, default=None, help="seed of the backend's random generator")
    ap.add_argument("--select", choices=("matched", "exact"), default="matched")
    ap.add_argument("--jvm-gb", type=int, default=16)
    ap.add_argument("--check-shift", action="store_true", help="random weights: outputs of shifted puzzles")
    ap.add_argument("--bench", type=int, default=0, help="ground this many training puzzles, report time and heap")
    ap.add_argument("--eval", default=None, help="score this run directory on --iravenx (any value range)")
    ap.add_argument("--eval-start", type=int, default=6300, help="with --eval: the first puzzle scored (8000: the "
                    "test range, once per final checkpoint; the summary goes to <run>/test.json)")
    ap.add_argument("--dump", help="with --eval: write the generated value per attribute and puzzle to this .json")
    args = ap.parse_args()

    import neuralogic
    neuralogic.set_max_memory_size(args.jvm_gb)
    if args.seed is not None:
        neuralogic.manual_seed(args.seed)
    from neuralogic.logging import clear_handlers
    clear_handlers()
    from neuralogic.core import R, Settings
    from neuralogic.dataset import Dataset, Sample
    from neuralogic.nn import Adam, MSE

    first = B.load_iravenx(args.iravenx, 0, 1)[0][0]
    maxval = VA.maxval_of(args.iravenx)
    B.configure(n_cols=B.row_length(first), maxval=maxval)
    if args.eval:
        a = json.load(open(os.path.join(args.eval, "best.json")))["args"]
        args.widths, args.kernel, args.no_plus = a["widths"], a["kernel"], a["no_plus"]
        if args.eval_start >= 8000 and os.path.exists(os.path.join(args.eval, "test.json")):
            raise SystemExit(f"{args.eval}: already scored on the test range (test.json)")
    widths = [int(x) for x in args.widths.split(",")]
    model = build_axis_template(widths, maxval, plus=not args.no_plus,
                                offsets=tuple(range(-args.kernel, args.kernel + 1)))
    model.build(Settings(optimizer=Adam(lr=args.lr), error_function=MSE(), iso_value_compression=False,
                         chain_pruning=False))
    n_w = sum(np.asarray(v).size for v in model.state_dict()["weights"].values())

    def samples_of(data, tag):
        return [Sample(R.out(f"{tag}{i}")[VA.value_target([pz[B.N_CTX + y][0]], maxval).tolist()],
                       axis_facts(pz, f"{tag}{i}")) for i, (pz, y, _) in enumerate(data)]

    what = f"facet model, values as constants{'' if args.no_plus else ', plus'}"
    if args.check_shift:
        VA.check_shift(model, samples_of, maxval, args.iravenx, what, min(args.n_val, 100))
        return
    if args.bench:
        data = B.load_iravenx(args.iravenx, 0, args.bench)
        heap0 = B.jvm_used_mb()
        t = time.time()
        built = list(model.build_dataset(Dataset(samples_of(data, "t"))))
        t_ground = time.time() - t
        heap1 = B.jvm_used_mb()
        t = time.time()
        model.train(built, epochs=1)
        t_train = time.time() - t
        t = time.time()
        model.test(built)
        t_test = time.time() - t
        n = len(built)
        print(f"{what}: widths {args.widths}, {n_w} weights; {n} puzzles: grounding {1000 * t_ground / n:.0f} ms, "
              f"one training pass {1000 * t_train / n:.0f} ms, a forward pass {1000 * t_test / n:.0f} ms per puzzle; "
              f"heap {(heap1 - heap0) / n:.1f} MB per puzzle, so {(heap1 - heap0) / n * (6000 + 300 + 1000) / 1024:.0f} GB "
              f"for 6000 + 300 + 1000 puzzles", flush=True)
        return
    if args.eval:
        model.load(os.path.join(args.eval, "template_best.bin"))
        data = B.load_iravenx(args.iravenx, args.eval_start, args.n_val)
        outs = model.test(list(model.build_dataset(Dataset(samples_of(data, "u")))))
        if args.dump:
            json.dump([np.asarray(o, dtype=float).reshape(len(ATTRS), maxval + 1).argmax(1).tolist() for o in outs],
                      open(args.dump, "w"))
        rules = VA.rules_of(args.iravenx, args.eval_start, args.n_val)
        VA.report(f"{args.eval} on {os.path.basename(args.iravenx)}, puzzles {args.eval_start}..", outs, data, rules,
                  maxval)
        if args.eval_start >= 8000:
            matched, exact, ties, allv, hits = VA.score(outs, data, rules, maxval)
            n = len(data)
            best = json.load(open(os.path.join(args.eval, "best.json")))
            json.dump({"ckpt": args.eval, "epoch": best.get("epoch"), "data": args.iravenx, "start": args.eval_start,
                       "puzzles": n, "matched": 100 * matched / n, "exact": 100 * exact["all"] / n,
                       "all_values": 100 * allv / n, "exact_value_per_rule": {r: list(hits[r]) for r in RULES}},
                      open(os.path.join(args.eval, "test.json"), "w"), indent=1)
        return

    t = time.time()
    sets = {"train": B.load_iravenx(args.iravenx, 0, args.n), "sel": B.load_iravenx(args.iravenx, 6000, args.n_sel),
            "unseen": B.load_iravenx(args.iravenx, 6300, args.n_val)}
    rules = {"train": VA.rules_of(args.iravenx, 0, args.n), "sel": VA.rules_of(args.iravenx, 6000, args.n_sel),
             "unseen": VA.rules_of(args.iravenx, 6300, args.n_val)}
    built = {k: list(model.build_dataset(Dataset(samples_of(s, k)))) for k, s in sets.items()}
    print(f"{what}: widths {args.widths}, kernel -{args.kernel}..{args.kernel}, {n_w} weights, values 0..{maxval}, "
          f"rows of {len(B.COLS)}; {args.n} training puzzles, lr {args.lr}, seed {args.seed}; "
          f"grounded in {time.time() - t:.0f}s", flush=True)

    best, hist = (-1, 0), []
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
    t = time.time()
    for ep in range(args.eval_every, args.train_epochs + 1, args.eval_every):
        model.train(built["train"], epochs=args.eval_every)
        res = {}
        for k in ("sel", "unseen"):
            matched, exact, ties, allv, hits = VA.score(model.test(built[k]), sets[k], rules[k], maxval)
            res[k] = {"matched": matched / len(sets[k]), "exact": exact["all"] / len(sets[k]),
                      "per_rule": {r: hits[r][0] / max(1, hits[r][1]) for r in RULES}}
        hist.append({"epoch": ep, **res})
        if res["sel"][args.select] > best[0]:
            best = (res["sel"][args.select], ep)
            if args.save_dir:
                model.save(os.path.join(args.save_dir, "template_best.bin"))
                json.dump({"epoch": ep, "args": vars(args), "weights": n_w, **hist[-1]},
                          open(os.path.join(args.save_dir, "best.json"), "w"), indent=1)
        if args.save_dir:
            json.dump(hist, open(os.path.join(args.save_dir, "history.json"), "w"), indent=1)
        u = res["unseen"]
        print(f"epoch {ep:>4}  sel matched {100 * res['sel']['matched']:5.1f}  |  unseen matched {100 * u['matched']:5.1f}"
              f"  exact {100 * u['exact']:5.1f}  per rule " + " / ".join(f"{100 * u['per_rule'][r]:.1f}" for r in RULES)
              + f"  ({time.time() - t:.0f}s)", flush=True)
    h = next(x for x in hist if x["epoch"] == best[1])["unseen"]
    print(f"best on selection (epoch {best[1]}): unseen matched {100 * h['matched']:.1f}%, exact {100 * h['exact']:.1f}%, "
          f"exact value per rule " + " / ".join(f"{r} {100 * h['per_rule'][r]:.1f}" for r in RULES), flush=True)


if __name__ == "__main__":
    main()
