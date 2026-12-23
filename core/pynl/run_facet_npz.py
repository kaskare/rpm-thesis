#!/usr/bin/env python3
"""Train and evaluate the flagship PyNeuraLogic Facet model (core/pynl/bench_hub_grounding.py)
directly from a prepared .npz dataset (such as experiments/baselines/data/iraven_iq.npz),
with full breakdown by puzzle direction (row, col, diag, antidiag), spatial rule, constellation,
and symmetry transforms (rows12 vs outer 3x3 matrix transpose).

Run in the pynl conda environment:
    python3 core/pynl/run_facet_npz.py --data iraven_iq --n 1000 --train-epochs 80 --save-dir experiments/iq_facet_n1000_s0 --seed 0 --jvm-gb 140
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_hub_grounding as B


def load_split_from_npz(z, split, meta, n_per_cfg=None):
    cfgs = meta["constellations"]
    vals = z[f"{split}_vals"]
    y_arr = z[f"{split}_y"]
    cfg_arr = z[f"{split}_cfg"]
    dir_arr = z[f"{split}_dir"] if f"{split}_dir" in z else None
    pos_r = z[f"{split}_pos_rules"] if f"{split}_pos_rules" in z else None

    seen_per_cfg = {}
    data = []
    keep_idx = []
    for i in range(len(y_arr)):
        c_idx = int(cfg_arr[i])
        cnt = seen_per_cfg.get(c_idx, 0)
        if n_per_cfg is not None and cnt >= n_per_cfg:
            continue
        seen_per_cfg[c_idx] = cnt + 1
        keep_idx.append(i)
        panels = []
        for p in range(vals.shape[1]):
            objs = []
            for j in range(vals.shape[2]):
                pos, t, sz, col = [int(x) for x in vals[i, p, j]]
                if pos >= 0:
                    objs.append({"pos": pos, "type": t, "size": sz, "color": col})
            panels.append(objs)
        data.append((panels, int(y_arr[i]), cfgs[c_idx]))
    keep_idx = np.array(keep_idx, dtype=np.int64)
    extra = {
        "dir": dir_arr[keep_idx] if dir_arr is not None else None,
        "pos_rules": pos_r[keep_idx] if pos_r is not None else None,
    }
    return data, extra


def transform_puzzles(data, kind):
    if kind == "rows12":
        perm = [3, 4, 5, 0, 1, 2, 6, 7]
    elif kind == "transpose":
        perm = [0, 3, 6, 1, 4, 7, 2, 5]
    else:
        raise ValueError(kind)
    out = []
    for panels, y, cfg in data:
        out.append(([panels[perm[i]] for i in range(8)] + list(panels[8:]), y, cfg))
    return out


def detailed_breakdown(per_puzzle, data, extra, meta, values="therm"):
    res = B.evaluate(per_puzzle, data, values)
    n = len(data)
    # Per-puzzle hit & exact arrays for fine-grained breakdowns
    p_matched = np.zeros(n, dtype=bool)
    p_exact = np.zeros(n, dtype=bool)
    for i, (comp_out, (panels, y, cfg)) in enumerate(zip(per_puzzle, data)):
        dist = np.zeros(8)
        ok_all = True
        for k, out in comp_out.items():
            out = np.asarray(out, dtype=float).flatten()
            ans = B.comp_objs(B.candidate(panels, y), cfg, k)
            got = B.facet_decode(out, values)
            want = B.facet_decode(B.facet_target(ans, values), values)
            for part in B.PARTS:
                ok_all = ok_all and (got[part] == want[part])
            dist += [np.sum((out - B.facet_target(B.comp_objs(B.candidate(panels, c), cfg, k), values)) ** 2) for c in range(8)]
        best = np.flatnonzero(dist <= dist.min() + 1e-9)
        p_matched[i] = (y in best and len(best) == 1)
        p_exact[i] = ok_all

    by_dir = {}
    if extra["dir"] is not None and "directions" in meta:
        for di, dname in enumerate(meta["directions"]):
            sel = extra["dir"] == di
            if sel.any():
                by_dir[dname] = {
                    "n": int(sel.sum()),
                    "matched": float(p_matched[sel].mean()),
                    "exact": float(p_exact[sel].mean()),
                }

    by_pos_rule = {}
    if extra["pos_rules"] is not None and "pos_rules" in meta:
        pr = extra["pos_rules"]
        for ri, rname in enumerate(meta["pos_rules"]):
            if rname == "Constant":
                continue
            sel = (pr == ri).any(axis=1)
            if sel.any():
                by_pos_rule[rname] = {
                    "n": int(sel.sum()),
                    "matched": float(p_matched[sel].mean()),
                    "exact": float(p_exact[sel].mean()),
                }

    return {
        "mse": res[0],
        "matched": res[2] / n,
        "exact": res[1]["all"] / n,
        "exact_parts": {k: res[1][k] / n for k in B.PARTS},
        "ties": res[3],
        "per_constellation": {k: [v[0], v[1]] for k, v in res[4].items()},
        "by_direction": by_dir,
        "by_pos_rule": by_pos_rule,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="iraven_iq")
    ap.add_argument("--data-dir", default="experiments/baselines/data")
    ap.add_argument("--n", type=int, default=1000, help="train puzzles per constellation")
    ap.add_argument("--n-sel", type=int, default=300)
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--widths", default="32,64,128")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--train-epochs", type=int, default=80)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--no-rows", action="store_true", help="level-1 facet ablation without row relation")
    ap.add_argument("--copy-links", action="store_true")
    ap.add_argument("--copy-gates", choices=["panel", "content"], default="content")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jvm-gb", type=int, default=140)
    ap.add_argument("--save-dir", required=True)
    args = ap.parse_args()

    z = np.load(os.path.join(args.data_dir, f"{args.data}.npz"))
    meta = json.loads(str(z["meta"]))

    import neuralogic
    neuralogic.set_max_memory_size(args.jvm_gb)
    if args.seed is not None:
        neuralogic.manual_seed(args.seed)
    from neuralogic.logging import clear_handlers
    clear_handlers()
    from neuralogic.core import R, Settings
    from neuralogic.dataset import Dataset, Sample
    from neuralogic.nn import Adam, MSE

    sets, extras = {}, {}
    sets["train"], extras["train"] = load_split_from_npz(z, "train", meta, args.n)
    sets["sel"], extras["sel"] = load_split_from_npz(z, "sel", meta, args.n_sel)
    sets["unseen"], extras["unseen"] = load_split_from_npz(z, "unseen", meta, args.n_val)

    widths = [int(x) for x in args.widths.split(",")]
    model = B.build_facet_template(
        32, len(widths) - 1, shared=True, rows=not args.no_rows, widths=widths,
        hidden=True, copy=args.copy_links, gates=args.copy_gates,
    )
    model.build(Settings(optimizer=Adam(lr=args.lr), error_function=MSE(), iso_value_compression=False))

    def build_group(split_name, puzzles):
        u_list, s_list = [], []
        for i, (panels, y, cfg) in enumerate(puzzles):
            for k in B.comps(cfg):
                gid = f"{split_name}{i}{k}"
                facts = B.puzzle_facts(panels, gid)
                target = B.facet_target(B.comp_objs(B.candidate(panels, y), cfg, k), "therm")
                facts += B.facet_facts(panels, "therm", cfg, args.copy_links) + [R.qcomp(gid, k)]
                u_list.append((split_name, i, k))
                s_list.append(Sample(R.out(gid)[target.tolist()], facts))
        built_s = list(model.build_dataset(Dataset(s_list)))
        return list(zip(u_list, built_s))

    t0 = time.time()
    groups = {name: build_group(name, sets[name]) for name in ("train", "sel", "unseen")}
    t_ground = time.time() - t0
    b_tr = [b for _, b in groups["train"]]
    print(f"Facet PyNeuraLogic on {args.data}: train={len(sets['train'])} ({len(b_tr)} samples), "
          f"sel={len(sets['sel'])}, unseen={len(sets['unseen'])}, no_rows={args.no_rows}, "
          f"grounded in {t_ground:.0f}s", flush=True)

    def predict_group(grp, n_puzzles):
        outs = model.test([b for _, b in grp])
        per_puzzle = [dict() for _ in range(n_puzzles)]
        for ((_, i, k), _), o in zip(grp, outs):
            per_puzzle[i][k] = o
        return per_puzzle

    os.makedirs(args.save_dir, exist_ok=True)
    best = (-1.0, 0, None)
    hist = []
    t_train0 = time.time()

    for ep in range(args.eval_every, args.train_epochs + 1, args.eval_every):
        model.train(b_tr, epochs=args.eval_every)
        sel_pp = predict_group(groups["sel"], len(sets["sel"]))
        un_pp = predict_group(groups["unseen"], len(sets["unseen"]))
        sel_res = detailed_breakdown(sel_pp, sets["sel"], extras["sel"], meta)
        un_res = detailed_breakdown(un_pp, sets["unseen"], extras["unseen"], meta)
        rec = {"epoch": ep, "sel": sel_res, "unseen": un_res}
        hist.append(rec)
        if sel_res["matched"] > best[0]:
            best = (sel_res["matched"], ep, rec)
            model.save(os.path.join(args.save_dir, "template_best.bin"))
            json.dump({"epoch": ep, "args": vars(args), **rec},
                      open(os.path.join(args.save_dir, "best.json"), "w"), indent=1)
        json.dump(hist, open(os.path.join(args.save_dir, "history.json"), "w"), indent=1)
        dirs_str = " ".join(f"{d}:{100*v['matched']:.1f}" for d, v in un_res["by_direction"].items())
        print(f"epoch {ep:4d} | sel matched {100*sel_res['matched']:5.1f}% | "
              f"unseen matched {100*un_res['matched']:5.1f}% exact {100*un_res['exact']:5.1f}% | "
              f"[{dirs_str}] ({time.time() - t_train0:.0f}s)", flush=True)

    # Reload best checkpoint and run transform symmetry checks (rows12 and transpose)
    model.load(os.path.join(args.save_dir, "template_best.bin"))
    best_rec = best[2]
    transforms = {}
    for tname in ("rows12", "transpose"):
        tp_data = transform_puzzles(sets["unseen"], tname)
        tp_grp = build_group(f"tp_{tname}", tp_data)
        tp_pp = predict_group(tp_grp, len(tp_data))
        transforms[tname] = detailed_breakdown(tp_pp, tp_data, extras["unseen"], meta)
        print(f"  transform {tname:10s}: unseen matched {100*transforms[tname]['matched']:5.1f}% "
              f"exact {100*transforms[tname]['exact']:5.1f}%", flush=True)

    out_json = {"epoch": best[1], "args": vars(args), **best_rec, "transforms": transforms}
    test_path = os.path.join(args.data_dir, f"{args.data}_test.npz")
    if os.path.isfile(test_path):
        zt = np.load(test_path)
        test_data, test_extra = load_split_from_npz(zt, "test", meta, None)
        test_grp = build_group("test_sp", test_data)
        test_pp = predict_group(test_grp, len(test_data))
        out_json["test"] = detailed_breakdown(test_pp, test_data, test_extra, meta)
        print(f"  test split          : matched {100*out_json['test']['matched']:5.1f}% "
              f"exact {100*out_json['test']['exact']:5.1f}%", flush=True)
    json.dump(out_json, open(os.path.join(args.save_dir, "best.json"), "w"), indent=1)
    print(f"Done. Best epoch {best[1]}: unseen matched {100*best_rec['unseen']['matched']:.1f}%, "
          f"exact {100*best_rec['unseen']['exact']:.1f}%", flush=True)


if __name__ == "__main__":
    main()
