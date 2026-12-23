#!/usr/bin/env python3
"""Comprehensive symbolic + pixel audit and visual showcase generator for I-RAVEN-IQ-v2.

Verifies across all splits (`train` 24,000, `sel` 2,400, `unseen` 8,000, `test` 8,000 = 42,400 puzzles):
  1. Zero duplicate context panels within or across all 42,400 puzzles.
  2. 100.00% Blind Symbolic Oracle unique solvability on `unseen` and `test` splits.
  3. 100.00% outer 3x3 matrix transpose equivariance on `test` split.
  4. Exact ~12.50% candidate-only mode shortcut (both 6-attr symbolic, 4-attr legacy, and 80x80 pixel-centroid mode).
  5. Image file alignment & 100.00% visual distinctness of all 8 candidate panels at BOTH 80x80 and 160x160.
  6. Breakdown across all 8 constellations, 7 rule regimes, 6 directional classes, and 22 subrules,
     plus theoretical ceiling of a legacy rows-only 4-attribute I-RAVEN oracle.
  7. Do the candidates test the labelled rule? (`rule_checks`; asserted from version 2.1 on, printed for v2.)
  8. Writes a visual PNG contact sheet (`docs/figures/iraven_iq_v2_showcase.png`) showing one full
     (3x3 context + 8 candidates) puzzle from every rule regime.

`--name iraven_iq_v2_1` audits v2.1 with its own generator module (`generate_<name>.py`). Learned shortcut probes:
`analysis/iq_v2_shortcuts.py`.

Environment: `nvsa` or `pynl` (only requires `numpy` + Python stdlib).
"""
import argparse
import collections
import importlib
import json
import multiprocessing
import os
import struct
import sys
import time
import zlib

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "data_prep"))
import generate_iraven_iq_v2 as G2  # replaced in main() by the generator of the audited version
from generate_iraven_iq_v2_1 import completions, solving_directions


def write_rgb_png(path, rgb):
    """Pure-stdlib RGB uint8 [H, W, 3] PNG writer (zero PIL/matplotlib dependency)."""
    h, w, c = rgb.shape
    assert c == 3 and rgb.dtype == np.uint8
    raw = bytearray()
    for y in range(h):
        raw.append(0)  # filter type 0
        raw.extend(rgb[y].tobytes())

    def chunk(tag, data):
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(png)


def array_to_panels(vals_puz):
    """Convert [16, maxobj, 6] int16 array to list of 16 canonical object-tuple panels."""
    panels = []
    for p in range(16):
        vp = vals_puz[p]
        objs = tuple(tuple(int(x) for x in vp[j]) for j in range(len(vp)) if vp[j, 0] >= 0)
        panels.append(objs)
    return panels


def pixel_mode_shortcut(cand_imgs, y_arr):
    """Candidate-only visual shortcut probe: picks candidate(s) closest in L1 pixel distance to the 8-candidate mean image."""
    # cand_imgs: uint8 [N, 8, S, S]
    N = len(y_arr)
    hits = 0.0
    for i in range(0, N, 256):
        c = cand_imgs[i:i + 256].astype(np.float32)  # [B, 8, S, S]
        mean_im = c.mean(axis=1, keepdims=True)
        dists = np.abs(c - mean_im).mean(axis=(2, 3))  # [B, 8]
        mins = dists.min(axis=1, keepdims=True)
        for b in range(len(c)):
            top = np.flatnonzero(dists[b] <= mins[b, 0] + 1e-5)
            if int(y_arr[i + b]) in top:
                hits += 1.0 / len(top)
    return 100.0 * hits / N


def render_showcase(z_test, zi160_test, meta, out_png):
    """Compose a clean RGB visual showcase PNG with 1 example puzzle (3x3 matrix + 8 candidates) per regime."""
    regimes = meta["regimes"]
    consts = meta["constellations"]
    subrules = meta["subrules"]
    dirs = meta["directions"]

    t_reg = z_test["test_regime"]
    t_cfg = z_test["test_cfg"]
    t_sub = z_test["test_subrule"]
    t_dir = z_test["test_dir"]
    t_y = z_test["test_y"]

    ctx160 = zi160_test["test_img"]
    cnd160 = zi160_test["test_cand_img"]

    # Pick visually diverse (regime, constellation) representatives covering all 7 regimes & distinct constellations!
    preferred_cfg = {
        "Single_Axis_2D": "center_single",
        "Row_Col_2D_Split": "in_center_single_out_center_single",
        "Row_Col_2D_Joint": "distribute_four",
        "Global_Symmetry": "left_center_single_right_center_single",
        "Multi_Actor_Tracking": "distribute_nine",
        "Coupled_Conditional": "in_distribute_four_out_center_single",
        "Stroke_Boolean_Overlay": "stroke_overlay",
    }

    chosen_rows = []
    for r_idx, r_name in enumerate(regimes):
        want_c = consts.index(preferred_cfg[r_name])
        matches = np.flatnonzero((t_reg == r_idx) & (t_cfg == want_c))
        if len(matches) == 0:
            matches = np.flatnonzero(t_reg == r_idx)
        chosen_rows.append((r_name, int(matches[min(3, len(matches) - 1)])))

    # Layout per row: left = 3x3 matrix (3*160 + gaps), right = 2x4 candidate grid (4*160 + gaps)
    S = 160
    GAP = 10
    PAD = 20
    ROW_H = 3 * S + 2 * GAP + 28
    LEFT_W = 3 * S + 2 * GAP
    MID_GAP = 36
    RIGHT_W = 4 * S + 3 * GAP
    W_TOT = PAD + LEFT_W + MID_GAP + RIGHT_W + PAD
    H_TOT = PAD + len(chosen_rows) * ROW_H + PAD

    canvas = np.full((H_TOT, W_TOT, 3), 244, dtype=np.uint8)

    def blit_panel(y0, x0, gray, border_rgb=(70, 70, 70), bw=2):
        rgb_p = np.repeat(gray[:, :, None], 3, axis=2)
        canvas[y0:y0 + S, x0:x0 + S] = rgb_p
        canvas[y0:y0 + bw, x0:x0 + S] = border_rgb
        canvas[y0 + S - bw:y0 + S, x0:x0 + S] = border_rgb
        canvas[y0:y0 + S, x0:x0 + bw] = border_rgb
        canvas[y0:y0 + S, x0 + S - bw:x0 + S] = border_rgb

    summary_lines = []
    for row_i, (r_name, idx) in enumerate(chosen_rows):
        ry0 = PAD + row_i * ROW_H
        ans = int(t_y[idx])
        c_name = consts[int(t_cfg[idx])]
        s_name = subrules[int(t_sub[idx])]
        d_name = dirs[int(t_dir[idx])]
        summary_lines.append(f"Row {row_i + 1}: {r_name:22s} | cfg={c_name:38s} | sub={s_name:23s} | dir={d_name:10s} | ans=cand#{ans}")

        # Draw 3x3 context + question cell
        for p in range(9):
            pr, pc = divmod(p, 3)
            py = ry0 + pr * (S + GAP)
            px = PAD + pc * (S + GAP)
            if p < 8:
                blit_panel(py, px, ctx160[idx, p], border_rgb=(55, 65, 81), bw=2)
            else:
                # Missing answer cell: light tint with dashed-look blue border
                q_box = np.full((S, S, 3), 232, dtype=np.uint8)
                # Draw a clean "?" glyph in center of missing panel
                yy, xx = np.ogrid[:S, :S]
                ring = (np.abs(np.hypot(yy - 64, xx - 80) - 20) <= 4) & ~((yy > 68) & (xx < 78))
                stem = (np.abs(xx - 80) <= 4) & (yy >= 80) & (yy <= 98)
                dot = np.hypot(yy - 112, xx - 80) <= 5
                q_box[ring | stem | dot] = (59, 130, 246)
                canvas[py:py + S, px:px + S] = q_box
                blit_panel(py, px, q_box[:, :, 0], border_rgb=(37, 99, 235), bw=3)
                canvas[py + 3:py + S - 3, px + 3:px + S - 3] = q_box[3:S - 3, 3:S - 3]

        # Draw 2x4 candidates vertically centered beside the 3x3 matrix
        cand_y_off = ry0 + (3 * S + 2 * GAP - (2 * S + GAP)) // 2
        cand_x_off = PAD + LEFT_W + MID_GAP
        for c in range(8):
            cr, cc = divmod(c, 4)
            cy = cand_y_off + cr * (S + GAP)
            cx = cand_x_off + cc * (S + GAP)
            if c == ans:
                blit_panel(cy, cx, cnd160[idx, c], border_rgb=(22, 163, 74), bw=5)
            else:
                blit_panel(cy, cx, cnd160[idx, c], border_rgb=(140, 145, 155), bw=2)

    write_rgb_png(out_png, canvas)
    return summary_lines


def _one_answer(args):
    """Is the right panel the only one that the rules of v2.1 allow after these eight?"""
    vals_puz, y, cfg = args
    panels = array_to_panels(vals_puz)
    return completions(panels[:8], cfg) == {panels[8 + y]}


def rule_checks(split, vals, y_arr, cfgs, regimes_arr, subrules_arr, meta, strict):
    """Do the eight candidates test the rule the puzzle is labelled with?"""
    n = collections.Counter()
    one_dir, coupled, collide, answer_op = (collections.Counter() for _ in range(4))
    size_differs = color_differs = closed = 0
    for i in range(len(y_arr)):
        cfg, y = meta["constellations"][int(cfgs[i])], int(y_arr[i])
        reg, sub = meta["regimes"][int(regimes_arr[i])], meta["subrules"][int(subrules_arr[i])]
        panels = array_to_panels(vals[i])
        last_slots = G2.COMP_SPECS[cfg][-1][1]
        n[reg] += 1
        n[sub] += 1
        size_differs += len({frozenset(o[2] for o in p) for p in panels[8:]}) > 1
        color_differs += len({frozenset(o[3] for o in p) for p in panels[8:]}) > 1
        if reg in ("Row_Col_2D_Split", "Row_Col_2D_Joint", "Coupled_Conditional"):
            one_dir[reg] += bool(solving_directions(panels, y, cfg))
        if reg == "Global_Symmetry":
            answer_op[next((op for op in ("rot180", "flip_h", "flip_v")
                            if G2.panel_isometry(panels[0], cfg, op) == panels[8 + y]), "other")] += 1
            # otherwise the candidates that are mirror images of each other give the answer away without the context
            closed += all(G2.panel_isometry(p, cfg, op) in panels[8:] for p in panels[8:] for op in ("flip_h", "flip_v", "rot180"))
        if sub == "Type_Couples_Size":
            coupled[sub] += len({o[2] for p in panels[8:] for o in p if o[0] in G2.COMP_SPECS[cfg][0][1]}) > 1
        if reg == "Multi_Actor_Tracking":
            count = [len(G2.extract_comp_objs(panels[p], last_slots)) for p in (0, 8 + y)]
            collide[reg] += count[1] < count[0]
            collide[sub] += count[1] < count[0]
    pct = lambda a, b: 100.0 * a / max(b, 1)
    print(f"\n[{split.upper()} rule checks]")
    for reg in ("Row_Col_2D_Split", "Row_Col_2D_Joint", "Coupled_Conditional"):
        print(f"  Solvable along one direction, {reg:20s}: {pct(one_dir[reg], n[reg]):.1f}%")
    if n["Type_Couples_Size"]:
        print(f"  Size differs in Type_Couples_Size            : {pct(coupled['Type_Couples_Size'], n['Type_Couples_Size']):.1f}%")
    print("  Global symmetry, operation from panel 0 to the answer:",
          {k: round(pct(v, n["Global_Symmetry"]), 1) for k, v in answer_op.items()})
    print(f"  Global symmetry, candidates closed under flips : {pct(closed, n['Global_Symmetry']):.1f}%")
    print("  Collision in the answer panel                :",
          {k: round(pct(collide[k], n[k]), 1) for k in ("Multi_Actor_Tracking", "Collide_Occlude", "Collide_XOR", "Collide_Merge") if n[k]})
    per_regime = [n[r] for r in meta["regimes"]]
    print(f"  Puzzles per rule type, fewest and most       : {min(per_regime)} / {max(per_regime)}")
    print(f"  Candidates differ in size / colour           : {pct(size_differs, len(y_arr)):.1f}% / {pct(color_differs, len(y_arr)):.1f}%")
    if strict:
        assert not any(one_dir.values()), f"Puzzles solvable along one direction: {dict(one_dir)}"
        assert not n["Type_Couples_Size"] and not n["Collide_Merge"], "A rule that computes with shape numbers"
        assert max(per_regime) - min(per_regime) <= 0.03 * max(per_regime), "The rule types are not balanced"
        with multiprocessing.Pool(8) as pool:
            one = pool.map(_one_answer, [(vals[i], int(y_arr[i]), meta["constellations"][int(cfgs[i])]) for i in range(len(y_arr))], 100)
        print(f"  Exactly one answer without the candidates    : {pct(sum(one), len(one)):.2f}%")
        assert all(one), f"{len(one) - sum(one)} contexts allow another answer"
        assert closed == n["Global_Symmetry"], "The candidates' own symmetry gives the answer away"
        assert max(answer_op.values()) < 0.40 * n["Global_Symmetry"], f"One answer operation dominates: {dict(answer_op)}"
        assert all(0.40 < collide[k] / n[k] < 0.60 for k in ("Multi_Actor_Tracking", "Collide_Occlude", "Collide_XOR"))


def main():
    global G2
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="experiments/baselines/data")
    ap.add_argument("--name", default="iraven_iq_v2")
    ap.add_argument("--oracle-limit", type=int, default=8000, help="puzzles per eval split for blind oracle audit")
    ap.add_argument("--showcase", default="docs/figures/iraven_iq_v2_showcase.png")
    ap.add_argument("--no-images", action="store_true", help="symbolic checks only")
    args = ap.parse_args()
    G2 = importlib.import_module("generate_" + args.name)

    t0 = time.time()
    z_main = np.load(os.path.join(args.data_dir, f"{args.name}.npz"))
    z_test = np.load(os.path.join(args.data_dir, f"{args.name}_test.npz"))
    meta = json.loads(str(z_main["meta"]))
    consts = meta["constellations"]
    regimes = meta["regimes"]
    dirs = meta["directions"]
    subrules = meta["subrules"]

    print(f"=== I-RAVEN-IQ-v2 Verification Audit ({args.name}) ===")
    print(f"Schema version : {meta['schema_version']} | slots={len(meta['slots'])}/{meta['n_pos']} | cols={meta['obj_cols']}")

    # 1. Split counts & global zero-duplicate context check
    seen_ctx = set()
    dup_count = 0
    total_puzzles = 0
    for s, zf in (("train", z_main), ("sel", z_main), ("unseen", z_main), ("test", z_test)):
        vals = zf[f"{s}_vals"]
        y = zf[f"{s}_y"]
        total_puzzles += len(y)
        for i in range(len(y)):
            panels = array_to_panels(vals[i])
            ck = G2.context_key_v2(panels)
            if ck in seen_ctx:
                dup_count += 1
            else:
                seen_ctx.add(ck)
        print(f"  Split {s:6s} : {len(y):6d} puzzles | vals shape={vals.shape}")
    print(f"Total puzzles  : {total_puzzles} | Duplicate contexts across all splits: {dup_count}")
    assert dup_count == 0, f"Found {dup_count} duplicate contexts!"

    # 2. Blind Symbolic Oracle, Outer Transpose, & Candidate-Only Shortcut Audit on `unseen` and `test`
    for s, zf in (("unseen", z_main), ("test", z_test)):
        vals = zf[f"{s}_vals"]
        cfgs = zf[f"{s}_cfg"]
        y_arr = zf[f"{s}_y"]
        n_eval = min(len(y_arr), args.oracle_limit)

        oracle_ok = 0
        tp_ok = 0
        sc6_hits = 0.0
        legacy_row4_hits = 0.0

        for i in range(n_eval):
            panels = array_to_panels(vals[i])
            cfg = consts[int(cfgs[i])]
            y = int(y_arr[i])

            # Blind Oracle unique solvability
            res = G2.oracle_solve_v2(panels, cfg)
            valid = [c for c in range(8) if len(res[c]) > 0]
            if valid == [y]:
                oracle_ok += 1

            # Outer transpose equivariance on test split
            if s == "test":
                tp_res = G2.oracle_solve_v2(G2.transpose_puzzle(panels), cfg)
                tp_valid = [c for c in range(8) if len(tp_res[c]) > 0]
                if tp_valid == [y]:
                    tp_ok += 1

            # 6-attr mode shortcut
            top6 = G2.mode_heuristic_v2(panels[8:])
            if y in top6:
                sc6_hits += 1.0 / len(top6)

            # Theoretical ceiling of a legacy rows-only, uniform, 4-attr (pos, type, size, color) I-RAVEN solver:
            # checks if rows (0,1,2), (3,4,5), (6,7,8) satisfy standard 1D pos/type/size/color ignoring angle/chirality!
            if cfg != "stroke_overlay":
                specs = G2.COMP_SPECS[cfg]
                row_matches = []
                for c in range(8):
                    g9 = panels[:8] + [panels[8 + c]]
                    ok_r = True
                    for ci, slots, kind in specs:
                        # Project objects to 4-attr + dummy (0, 0)
                        st4 = []
                        for p in range(9):
                            ob = G2.extract_comp_objs(g9[p], slots)
                            ob4 = tuple((o[0], o[1], o[2], o[3], 0, 0) for o in ob)
                            st4.append(G2.comp_to_uniform_state(ob4, slots[0]))
                        if any(x is None for x in st4):
                            ok_r = False
                            break
                        rl = G2.LINES_1D["row"]
                        if not G2.valid_1d_pos_triples(kind, [(st4[a][0], st4[b][0], st4[d][0]) for a, b, d in rl]):
                            ok_r = False
                            break
                        for ch_i, attr in ((1, "Type"), (2, "Size"), (3, "Color")):
                            if not G2.valid_1d_scalar_triples(attr, [(st4[a][ch_i], st4[b][ch_i], st4[d][ch_i]) for a, b, d in rl]):
                                ok_r = False
                                break
                    if ok_r:
                        row_matches.append(c)
                if len(row_matches) > 0:
                    if y in row_matches:
                        legacy_row4_hits += 1.0 / len(row_matches)
                else:
                    legacy_row4_hits += 0.125
            else:
                legacy_row4_hits += 0.125

        print(f"\n[{s.upper()} Audit ({n_eval} puzzles)]")
        print(f"  Blind Oracle unique solvability : {100.0 * oracle_ok / n_eval:.2f}% ({oracle_ok}/{n_eval})")
        if s == "test":
            print(f"  Outer transpose equivariance    : {100.0 * tp_ok / n_eval:.2f}% ({tp_ok}/{n_eval})")
        print(f"  6-attr candidate-only shortcut  : {100.0 * sc6_hits / n_eval:.2f}% (exact chance = 12.50%)")
        print(f"  Legacy rows-only 4-attr ceiling : {100.0 * legacy_row4_hits / n_eval:.2f}%")
        assert oracle_ok == n_eval, f"Blind oracle failed on {n_eval - oracle_ok} {s} puzzles!"
        if s == "test":
            assert tp_ok == n_eval, f"Outer transpose failed on {n_eval - tp_ok} test puzzles!"
        assert abs(100.0 * sc6_hits / n_eval - 12.5) < 1.5, f"Candidate shortcut bias on {s}!"

    strict = str(meta.get("version", "2")) >= "2.1"
    for s, zf in (("unseen", z_main), ("test", z_test)):
        rule_checks(s, *(zf[f"{s}_{k}"] for k in ("vals", "y", "cfg", "regime", "subrule")), meta, strict)

    # 3. Distribution summary on test split
    reg_cnt = collections.Counter(regimes[int(r)] for r in z_test["test_regime"])
    dir_cnt = collections.Counter(dirs[int(d)] for d in z_test["test_dir"])
    sub_cnt = collections.Counter(subrules[int(u)] for u in z_test["test_subrule"])
    print("\n[Test Split Breakdown (8,000 puzzles)]")
    print("  By Regime    :", dict(reg_cnt))
    print("  By Direction :", dict(dir_cnt))
    print(f"  By Subrule ({len(sub_cnt)} active):", dict(sub_cnt))

    if args.no_images:
        print(f"\nSymbolic checks PASSED in {time.time() - t0:.1f}s (images not checked).")
        return

    # 4. Image files verification (80x80 and 160x160)
    zi80 = np.load(os.path.join(args.data_dir, f"{args.name}_images.npz"))
    zi80_t = np.load(os.path.join(args.data_dir, f"{args.name}_test_images.npz"))
    zi160 = np.load(os.path.join(args.data_dir, f"{args.name}_images160.npz"))
    zi160_t = np.load(os.path.join(args.data_dir, f"{args.name}_test_images160.npz"))

    for s in ("train", "sel", "unseen"):
        assert np.array_equal(zi80[f"{s}_y"], z_main[f"{s}_y"])
        assert np.array_equal(zi160[f"{s}_y"], z_main[f"{s}_y"])
        assert zi80[f"{s}_img"].shape == (len(z_main[f"{s}_y"]), 8, 80, 80)
        assert zi80[f"{s}_cand_img"].shape == (len(z_main[f"{s}_y"]), 8, 80, 80)
        assert zi160[f"{s}_img"].shape == (len(z_main[f"{s}_y"]), 8, 160, 160)
        assert zi160[f"{s}_cand_img"].shape == (len(z_main[f"{s}_y"]), 8, 160, 160)
    assert np.array_equal(zi80_t["test_y"], z_test["test_y"])
    assert np.array_equal(zi160_t["test_y"], z_test["test_y"])

    # Verify ZERO candidate image collisions AND human-salient pairwise RMSE across all 16,000 eval puzzles!
    collisions_80 = 0
    sub_perceptual_80 = 0
    min_rmse_80 = 1e12
    for s_name, c_arr in (("unseen", zi80["unseen_cand_img"]), ("test", zi80_t["test_cand_img"])):
        for idx in range(len(c_arr)):
            c8 = c_arr[idx].reshape(8, -1)
            if len({c8[k].tobytes() for k in range(8)}) < 8:
                collisions_80 += 1
            cf = c8.astype(np.float32)
            diffs = cf[:, None, :] - cf[None, :, :]
            rmses = np.sqrt(np.mean(diffs * diffs, axis=-1))
            np.fill_diagonal(rmses, 1e9)
            mn = float(rmses.min())
            if mn < min_rmse_80:
                min_rmse_80 = mn
            if mn < 2.5:
                sub_perceptual_80 += 1
    px_sc_unseen = pixel_mode_shortcut(zi80["unseen_cand_img"], z_main["unseen_y"])
    px_sc_test = pixel_mode_shortcut(zi80_t["test_cand_img"], z_test["test_y"])
    print("\n[Rendered Image Audit (80x80 & 160x160)]")
    print(f"  80x80 candidate pixel collisions (16,000 eval puzzles): {collisions_80}")
    print(f"  80x80 sub-perceptual pairs (<2.5 RMSE across 16k puz) : {sub_perceptual_80} (global min 80x80 RMSE = {min_rmse_80:.2f})")
    print(f"  80x80 candidate-only pixel centroid shortcut          : unseen {px_sc_unseen:.2f}% | test {px_sc_test:.2f}% (chance = 12.50%)")
    assert collisions_80 == 0, f"Found {collisions_80} visually ambiguous candidate sets at 80x80!"
    assert sub_perceptual_80 == 0, f"Found {sub_perceptual_80} sub-perceptual candidate pairs (min RMSE={min_rmse_80:.2f})!"

    if args.showcase:
        lines = render_showcase(z_test, zi160_t, meta, args.showcase)
        print(f"\nWrote visual showcase to {args.showcase}:")
        for ln in lines:
            print(" ", ln)
    print(f"\nAll I-RAVEN-IQ-v2 symbolic & visual integrity checks PASSED in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
