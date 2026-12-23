#!/usr/bin/env python3
"""Generate I-RAVEN-IQ-v2 (iraven_iq_v2): a human-style 2D visual IQ benchmark
with chiral in-place orientations, simultaneous Row x Column 2D rules, global
mandala/point symmetries, heterogeneous multi-actor tracking & collisions,
cross-attribute/component conditional & role-swap rules, wireframe line-stroke
boolean overlays, and cognitive near-miss 2^3 hypercube distractors.

Schema (schema_version = 2):
  - 8 constellations (7 I-RAVEN spatial layouts + `stroke_overlay` 12-segment wireframe)
  - 34 universal slots (0..21 standard I-RAVEN slots + 22..33 wireframe stroke slots)
  - 6 integer columns per object in `vals` [N, 16, maxobj, 6]:
      col 0: pos       in 0..33 (-1 = padding)
      col 1: type      in 0..4  (5 strictly chiral geometric glyphs; 0 on stroke_overlay)
      col 2: size      in 0..5  (6 radii / stroke widths)
      col 3: color     in 0..9  (10 grey shades, 0 lightest .. 9 darkest)
      col 4: angle     in 0..7  (8 clockwise 45-deg steps; 0 on stroke_overlay)
      col 5: chirality in 0..1  (0 right-handed, 1 mirrored in local frame; 0 on stroke_overlay)

Seven rule regimes (all closed & measure-preserving under outer matrix transpose):
  0. Single_Axis_2D         Single axis (row, col, diag, antidiag) with 2D spatial,
                            rigid 2D panel isometries, and chiral in-place orientation rules
  1. Row_Col_2D_Split       Simultaneous orthogonal Row x Column attribute decomposition
  2. Row_Col_2D_Joint       True 2D analogical parallelogram / flat-connection laws
                            P(r, c) = Row_r (*) Col_c (unsolvable from any 1D axis alone)
  3. Global_Symmetry        3x3 Gestalt figure completion (Point_Sym 180 deg, Mandala_HV/VH)
  4. Multi_Actor_Tracking   2-3 heterogeneous actors moving on independent tracks with
                            context-observed collision laws (Occlude, XOR, Merge)
  5. Coupled_Conditional    Non-factorizable cross-attribute & cross-component rules
                            (Color_Steers_Angle, Chirality_Steers_Motion, Type_Couples_Size,
                            Comp0_Switches_Comp1, Twist_Swap)
  6. Stroke_Boolean_Overlay Part-whole boolean superposition (OR, AND, XOR) on wireframe
                            line primitives & 2D grids

Every generated puzzle is verified by a Blind Symbolic Oracle (`oracle_solve_v2`)
that receives ONLY the 16 panels and constellation name (no regime/axis/rule hints),
requiring:
  1. Unique valid completion y across the union of ALL 7 regimes (`valid == {y}`),
  2. Exact outer 3x3 matrix transpose equivariance (`oracle_solve_v2(transpose(p)) == {y}`),
  3. Zero duplicate contexts within or across train / sel / unseen / test splits,
  4. Exact 2^3 = 8 Cartesian near-miss distractor hypercube (~12.5% candidate-only chance).

Usage:
    python3 data_prep/generate_iraven_iq_v2.py --self-test      # pure-Python stdlib verification
    python3 data_prep/generate_iraven_iq_v2.py --write          # writes iraven_iq_v2.npz + iraven_iq_v2_test.npz
"""
import argparse
import collections
import json
import os
import random
import sys
import time

CONSTELLATIONS = [
    "center_single",
    "distribute_four",
    "distribute_nine",
    "left_center_single_right_center_single",
    "up_center_single_down_center_single",
    "in_center_single_out_center_single",
    "in_distribute_four_out_center_single",
    "stroke_overlay",
]

POS_MAP = {
    "center_single": [0],
    "distribute_four": [1, 2, 3, 4],
    "distribute_nine": [5, 6, 7, 8, 9, 10, 11, 12, 13],
    "left_center_single_right_center_single": [14, 15],
    "up_center_single_down_center_single": [16, 17],
    "in_center_single_out_center_single": [0, 9],
    "in_distribute_four_out_center_single": [0, 18, 19, 20, 21],
    "stroke_overlay": [22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33],
}

# Per constellation: list of (comp_idx, universal_slots_tuple, kind)
# kind in {"single", "grid2", "grid3", "stroke12"}
COMP_SPECS = {
    "center_single": [(0, (0,), "single")],
    "distribute_four": [(0, (1, 2, 3, 4), "grid2")],
    "distribute_nine": [(0, (5, 6, 7, 8, 9, 10, 11, 12, 13), "grid3")],
    "left_center_single_right_center_single": [(0, (14,), "single"), (1, (15,), "single")],
    "up_center_single_down_center_single": [(0, (16,), "single"), (1, (17,), "single")],
    "in_center_single_out_center_single": [(0, (0,), "single"), (1, (9,), "single")],
    "in_distribute_four_out_center_single": [(0, (0,), "single"), (1, (18, 19, 20, 21), "grid2")],
    "stroke_overlay": [(0, (22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33), "stroke12")],
}

N_POS = 34
NVALS = {"Type": 5, "Size": 6, "Color": 10, "Angle": 8, "Chirality": 2}
ATTRS_V2 = ("Type", "Size", "Color", "Angle", "Chirality")

REGIMES = [
    "Single_Axis_2D",
    "Row_Col_2D_Split",
    "Row_Col_2D_Joint",
    "Global_Symmetry",
    "Multi_Actor_Tracking",
    "Coupled_Conditional",
    "Stroke_Boolean_Overlay",
]

DIR_NAMES = ["row", "col", "diag", "antidiag", "2d_row_col", "global"]
DIR_SUB_NAMES = ["row", "col", "diag", "antidiag_dl", "antidiag_ur", "2d_row_col", "global_point", "global_hv", "global_vh"]

LINES_1D = {
    "row": ((0, 1, 2), (3, 4, 5), (6, 7, 8)),
    "col": ((0, 3, 6), (1, 4, 7), (2, 5, 8)),
    "diag": ((1, 5, 6), (3, 7, 2), (0, 4, 8)),
    "antidiag_dl": ((0, 5, 7), (2, 4, 6), (1, 3, 8)),
    "antidiag_ur": ((0, 7, 5), (6, 4, 2), (3, 1, 8)),
}
DIR_1D_SUBS = ["row", "col", "diag", "antidiag_dl", "antidiag_ur"]
SUB_TO_MAIN = {
    "row": "row",
    "col": "col",
    "diag": "diag",
    "antidiag_dl": "antidiag",
    "antidiag_ur": "antidiag",
    "2d_row_col": "2d_row_col",
    "global_point": "global",
    "global_hv": "global",
    "global_vh": "global",
}

SUBRULES = [
    "Standard_1D",
    "Rigid_Rot90",
    "Rigid_Rot180",
    "Rigid_FlipH",
    "Rigid_FlipV",
    "Split_RowCol",
    "Joint_2D_XOR",
    "Joint_2D_Modular",
    "Point_Sym_180",
    "Mandala_HV",
    "Mandala_VH",
    "Collide_Occlude",
    "Collide_XOR",
    "Collide_Merge",
    "Color_Steers_Angle",
    "Chirality_Steers_Motion",
    "Type_Couples_Size",
    "Comp0_Switches_Comp1",
    "Twist_Swap",
    "Stroke_OR",
    "Stroke_AND",
    "Stroke_XOR",
]


# ── Dihedral group D8 on (angle, chirality) and D4 on grids & 12-stroke frame ──
def orient_op(ang, chir, op):
    """Transform (angle in 0..7, chirality in 0..1) under screen 2D isometry `op`.
    Screen convention (y down, x right): apply horizontal mirror x -> (1 - 2*chir)*x first,
    then clockwise rotation by ang * 45 deg.
    """
    if op == "id":
        return (ang, chir)
    if op == "rot45_cw":
        return ((ang + 1) % 8, chir)
    if op == "rot45_ccw":
        return ((ang - 1) % 8, chir)
    if op == "rot90_cw":
        return ((ang + 2) % 8, chir)
    if op == "rot90_ccw":
        return ((ang - 2) % 8, chir)
    if op == "rot180":
        return ((ang + 4) % 8, chir)
    if op == "flip_h":
        return ((-ang) % 8, 1 - chir)
    if op == "flip_v":
        return ((4 - ang) % 8, 1 - chir)
    raise ValueError(op)


RING_3 = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)]
RING_2 = [(0, 0), (0, 1), (1, 1), (1, 0)]


def grid_cell_op(idx, G, op):
    if op == "id":
        return idx
    y, x = divmod(idx, G)
    if op == "rot90_cw":
        ny, nx = x, G - 1 - y
    elif op == "rot90_ccw":
        ny, nx = G - 1 - x, y
    elif op == "rot180":
        ny, nx = G - 1 - y, G - 1 - x
    elif op == "flip_h":
        ny, nx = y, G - 1 - x
    elif op == "flip_v":
        ny, nx = G - 1 - y, x
    elif op in ("ring_cw", "ring_ccw", "ring_cw2"):
        ring = RING_3 if G == 3 else RING_2
        p2i = {ry * G + rx: i for i, (ry, rx) in enumerate(ring)}
        if idx not in p2i:
            return idx
        step = 1 if op == "ring_cw" else (-1 if op == "ring_ccw" else 2)
        ny, nx = ring[(p2i[idx] + step) % len(ring)]
    elif op == "shift_r":
        ny, nx = y, (x + 1) % G
    elif op == "shift_d":
        ny, nx = (y + 1) % G, x
    elif op == "shift_dr":
        ny, nx = (y + 1) % G, (x + 1) % G
    else:
        raise ValueError(op)
    return ny * G + nx


def grid_set_op(S, G, op):
    return frozenset(grid_cell_op(i, G, op) for i in S)


# 12-stroke local indices 0..11 (universal slots 22..33):
# 0..3: Top, Right, Bottom, Left outer box edges
# 4..7: N, E, S, W cardinal spokes from center
# 8..11: NE, SE, SW, NW diagonal spokes from center
STROKE_PERMS = {
    "id": (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
    "rot90_cw": (3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10),   # Wait: Top(0) moves to Right(1)! Let's map old->new!
}
# Careful! Let's define STROKE_MAP_OLD_TO_NEW[op][old_idx] = new_idx:
# Under 90 deg CW: Top(0)->Right(1), Right(1)->Bottom(2), Bottom(2)->Left(3), Left(3)->Top(0)
#                  N(4)->E(5), E(5)->S(6), S(6)->W(7), W(7)->N(4)
#                  NE(8)->SE(9), SE(9)->SW(10), SW(10)->NW(11), NW(11)->NE(8)
STROKE_OLD_TO_NEW = {
    "id": (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
    "rot90_cw": (1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8),
    "rot90_ccw": (3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10),
    "rot180": (2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9),
    "flip_h": (0, 3, 2, 1, 4, 7, 6, 5, 11, 10, 9, 8),
    "flip_v": (2, 1, 0, 3, 6, 5, 4, 7, 9, 8, 11, 10),
}


def stroke_set_op(S, op):
    mp = STROKE_OLD_TO_NEW[op]
    return frozenset(mp[i] for i in S)


def panel_isometry(panel, cfg, op):
    """Apply exact physical 2D screen isometry `op` in {id, rot90_cw, rot90_ccw, rot180, flip_h, flip_v} to a full panel."""
    if op == "id":
        return panel
    out = []
    for (pos, typ, siz, col, ang, chir) in panel:
        if cfg == "stroke_overlay":
            npos = 22 + STROKE_OLD_TO_NEW[op][pos - 22]
            out.append((npos, 0, siz, col, 0, 0))
            continue
        nang, nchir = orient_op(ang, chir, op)
        if pos in (0, 9):
            npos = pos
        elif 1 <= pos <= 4:
            npos = 1 + grid_cell_op(pos - 1, 2, op)
        elif 18 <= pos <= 21:
            npos = 18 + grid_cell_op(pos - 18, 2, op)
        elif 5 <= pos <= 13:
            npos = 5 + grid_cell_op(pos - 5, 3, op)
        elif pos in (14, 15):
            npos = (29 - pos) if op in ("flip_h", "rot180") else pos
        elif pos in (16, 17):
            npos = (33 - pos) if op in ("flip_v", "rot180") else pos
        else:
            raise ValueError((cfg, pos))
        out.append((npos, typ, siz, col, nang, nchir))
    out.sort(key=lambda o: o[0])
    return tuple(out)


def _verify_group_axioms():
    """Verify D4/D8 group consistency across all 8 constellations at import time."""
    for s in range(12):
        fs = frozenset([s])
        assert stroke_set_op(stroke_set_op(fs, "rot90_cw"), "rot90_cw") == stroke_set_op(fs, "rot180")
        assert stroke_set_op(stroke_set_op(fs, "flip_h"), "flip_v") == stroke_set_op(fs, "rot180")
        assert stroke_set_op(stroke_set_op(fs, "flip_v"), "flip_h") == stroke_set_op(fs, "rot180")
    for cfg in CONSTELLATIONS:
        sample = []
        for idx, (_, slots, kind) in enumerate(COMP_SPECS[cfg]):
            if kind == "stroke12":
                sample.append((slots[0], 0, 2, 5, 0, 0))
                sample.append((slots[8], 0, 2, 5, 0, 0))
            else:
                sample.append((slots[0], idx % 5, 2, 3 + idx, 1, idx % 2))
        p = tuple(sorted(sample, key=lambda o: o[0]))
        p_hv = panel_isometry(panel_isometry(p, cfg, "flip_h"), cfg, "flip_v")
        p_vh = panel_isometry(panel_isometry(p, cfg, "flip_v"), cfg, "flip_h")
        p_180 = panel_isometry(p, cfg, "rot180")
        assert p_hv == p_180 and p_vh == p_180, f"D4 axiom failed on {cfg}"


_verify_group_axioms()


# ── Precomputed Spatial & Stroke Catalogs ────────────────────────────────────
def _build_spatial_catalogs():
    cat = {}
    for G in (2, 3):
        n = G * G
        kind = f"grid{G}"
        proper = [
            frozenset(i for i in range(n) if (mask >> i) & 1)
            for mask in range(1, (1 << n) - 1)
        ]
        all_ne = proper + [frozenset(range(n))]
        cat[(kind, "All")] = all_ne
        cat[(kind, "Proper")] = proper
        cat[(kind, "Constant")] = proper
        cat[(kind, "Rotate_90")] = [
            s for s in proper
            if len({s, grid_set_op(s, G, "rot90_cw"), grid_set_op(s, G, "rot180")}) == 3
        ]
        cat[(kind, "Rotate_180")] = [
            s for s in proper
            if grid_set_op(s, G, "rot180") != s
            and grid_set_op(s, G, "rot180") != grid_set_op(s, G, "flip_h")
            and grid_set_op(s, G, "rot180") != grid_set_op(s, G, "flip_v")
        ]
        if G == 3:
            cat[(kind, "Slow_CW")] = [
                s for s in proper
                if len({s, grid_set_op(s, G, "ring_cw"), grid_set_op(s, G, "ring_cw2")}) == 3
                and grid_set_op(s, G, "ring_cw") != grid_set_op(s, G, "rot90_cw")
            ]
            cat[(kind, "Slow_CCW")] = [
                s for s in proper
                if len({s, grid_set_op(s, G, "ring_ccw"), grid_set_op(grid_set_op(s, G, "ring_ccw"), G, "ring_ccw")}) == 3
                and grid_set_op(s, G, "ring_ccw") != grid_set_op(s, G, "rot90_ccw")
            ]
        else:
            cat[(kind, "Slow_CW")] = cat[(kind, "Rotate_90")]
            cat[(kind, "Slow_CCW")] = [
                s for s in proper
                if len({s, grid_set_op(s, G, "rot90_ccw"), grid_set_op(s, G, "rot180")}) == 3
            ]
        cat[(kind, "Flip_H")] = [
            s for s in proper
            if grid_set_op(s, G, "flip_h") != s
            and grid_set_op(s, G, "flip_h") != grid_set_op(s, G, "rot180")
            and grid_set_op(s, G, "flip_h") != grid_set_op(s, G, "flip_v")
        ]
        cat[(kind, "Flip_V")] = [
            s for s in proper
            if grid_set_op(s, G, "flip_v") != s
            and grid_set_op(s, G, "flip_v") != grid_set_op(s, G, "rot180")
            and grid_set_op(s, G, "flip_v") != grid_set_op(s, G, "flip_h")
        ]
        cat[(kind, "Rot90_FlipH")] = [
            s for s in proper
            if len({s, grid_set_op(s, G, "rot90_cw"), grid_set_op(grid_set_op(s, G, "rot90_cw"), G, "flip_h")}) == 3
        ]
        cat[(kind, "Rot90_FlipV")] = [
            s for s in proper
            if len({s, grid_set_op(s, G, "rot90_cw"), grid_set_op(grid_set_op(s, G, "rot90_cw"), G, "flip_v")}) == 3
        ]

    # Rich curated + combinatorial stroke subsets of size 2..8 out of 12
    rng_s = random.Random(1337)
    stroke_pool = []
    # Named geometric motifs (triangles, arrows, sub-boxes, hourglasses, flags, kites, corners)
    motifs = [
        (0, 1, 4, 5), (1, 2, 5, 6), (2, 3, 6, 7), (3, 0, 7, 4),
        (0, 8, 11), (1, 8, 9), (2, 9, 10), (3, 10, 11),
        (0, 1, 9, 11), (1, 2, 8, 10), (2, 3, 9, 11), (3, 0, 8, 10),
        (0, 2, 8, 9, 10, 11), (1, 3, 8, 9, 10, 11),
        (4, 9, 10), (5, 10, 11), (6, 11, 8), (7, 8, 9),
        (0, 4, 5, 9), (1, 5, 6, 10), (2, 6, 7, 11), (3, 7, 4, 8),
        (0, 1, 6, 10), (0, 3, 5, 9), (2, 1, 4, 11), (2, 3, 4, 8),
    ]
    seen_s = set()
    for m in motifs:
        fs = frozenset(m)
        for op in ("id", "rot90_cw", "rot90_ccw", "rot180", "flip_h", "flip_v"):
            t = stroke_set_op(fs, op)
            if t not in seen_s:
                seen_s.add(t)
                stroke_pool.append(t)
    while len(stroke_pool) < 400:
        k = rng_s.randint(2, 7)
        fs = frozenset(rng_s.sample(range(12), k))
        if fs not in seen_s:
            seen_s.add(fs)
            stroke_pool.append(fs)
    cat[("stroke12", "Proper")] = stroke_pool
    cat[("stroke12", "Constant")] = stroke_pool
    cat[("stroke12", "Rotate_90")] = [
        s for s in stroke_pool
        if len({s, stroke_set_op(s, "rot90_cw"), stroke_set_op(s, "rot180")}) == 3
    ]
    cat[("stroke12", "Rotate_180")] = [
        s for s in stroke_pool
        if stroke_set_op(s, "rot180") != s
        and stroke_set_op(s, "rot180") != stroke_set_op(s, "flip_h")
        and stroke_set_op(s, "rot180") != stroke_set_op(s, "flip_v")
    ]
    cat[("stroke12", "Flip_H")] = [
        s for s in stroke_pool
        if stroke_set_op(s, "flip_h") != s
        and stroke_set_op(s, "flip_h") != stroke_set_op(s, "rot180")
        and stroke_set_op(s, "flip_h") != stroke_set_op(s, "flip_v")
    ]
    cat[("stroke12", "Flip_V")] = [
        s for s in stroke_pool
        if stroke_set_op(s, "flip_v") != s
        and stroke_set_op(s, "flip_v") != stroke_set_op(s, "rot180")
        and stroke_set_op(s, "flip_v") != stroke_set_op(s, "flip_h")
    ]
    cat[("stroke12", "Rot90_FlipH")] = [
        s for s in stroke_pool
        if len({s, stroke_set_op(s, "rot90_cw"), stroke_set_op(stroke_set_op(s, "rot90_cw"), "flip_h")}) == 3
    ]
    cat[("stroke12", "Rot90_FlipV")] = [
        s for s in stroke_pool
        if len({s, stroke_set_op(s, "rot90_cw"), stroke_set_op(stroke_set_op(s, "rot90_cw"), "flip_v")}) == 3
    ]
    return cat


SPATIAL_CAT = _build_spatial_catalogs()


# ── Component State Helpers & 1D Line Law Checkers / Samplers ─────────────────
def extract_comp_objs(panel, slots):
    ss = set(slots)
    return tuple(o for o in panel if o[0] in ss)


def comp_to_uniform_state(objs, base_slot):
    """Return (local_frozenset, typ, siz, col, ang, chir) if uniform & non-empty, else None."""
    if not objs:
        return None
    _, t0, s0, c0, a0, ch0 = objs[0]
    locs = []
    for (p, t, s, c, a, ch) in objs:
        if (t, s, c, a, ch) != (t0, s0, c0, a0, ch0):
            return None
        locs.append(p - base_slot)
    return (frozenset(locs), t0, s0, c0, a0, ch0)


def uniform_state_to_objs(state, base_slot):
    locs, t, s, c, a, ch = state
    return tuple((base_slot + i, t, s, c, a, ch) for i in sorted(locs))


def assemble_panel(comp_obj_lists):
    objs = []
    for lst in comp_obj_lists:
        objs.extend(lst)
    objs.sort(key=lambda o: o[0])
    return tuple(objs)


def apply_1d_pos_rule(kind, rule, s0):
    if rule == "Constant":
        return (s0, s0, s0)
    if kind in ("grid2", "grid3"):
        G = 2 if kind == "grid2" else 3
        if rule == "Rotate_90":
            s1 = grid_set_op(s0, G, "rot90_cw")
            return (s0, s1, grid_set_op(s1, G, "rot90_cw"))
        if rule == "Rotate_180":
            return (s0, grid_set_op(s0, G, "rot180"), s0)
        if rule == "Slow_CW":
            s1 = grid_set_op(s0, G, "ring_cw")
            return (s0, s1, grid_set_op(s1, G, "ring_cw"))
        if rule == "Slow_CCW":
            s1 = grid_set_op(s0, G, "ring_ccw")
            return (s0, s1, grid_set_op(s1, G, "ring_ccw"))
        if rule == "Flip_H":
            return (s0, grid_set_op(s0, G, "flip_h"), s0)
        if rule == "Flip_V":
            return (s0, grid_set_op(s0, G, "flip_v"), s0)
        if rule == "Rot90_FlipH":
            s1 = grid_set_op(s0, G, "rot90_cw")
            return (s0, s1, grid_set_op(s1, G, "flip_h"))
        if rule == "Rot90_FlipV":
            s1 = grid_set_op(s0, G, "rot90_cw")
            return (s0, s1, grid_set_op(s1, G, "flip_v"))
    elif kind == "stroke12":
        if rule == "Rotate_90":
            s1 = stroke_set_op(s0, "rot90_cw")
            return (s0, s1, stroke_set_op(s1, "rot90_cw"))
        if rule == "Rotate_180":
            return (s0, stroke_set_op(s0, "rot180"), s0)
        if rule == "Flip_H":
            return (s0, stroke_set_op(s0, "flip_h"), s0)
        if rule == "Flip_V":
            return (s0, stroke_set_op(s0, "flip_v"), s0)
        if rule == "Rot90_FlipH":
            s1 = stroke_set_op(s0, "rot90_cw")
            return (s0, s1, stroke_set_op(s1, "flip_h"))
        if rule == "Rot90_FlipV":
            s1 = stroke_set_op(s0, "rot90_cw")
            return (s0, s1, stroke_set_op(s1, "flip_v"))
    raise ValueError((kind, rule))


def sample_1d_pos_triples(rng, kind, rule):
    if kind == "single":
        only = frozenset([0])
        return [(only, only, only)] * 3
    if rule == "Distribute_Three":
        a, b, c = rng.sample(SPATIAL_CAT[(kind, "Proper")], 3)
        return [(a, b, c), (b, c, a), (c, a, b)] if rng.random() < 0.5 else [(a, b, c), (c, a, b), (b, c, a)]
    if rule in ("Set_XOR", "Stroke_XOR"):
        pool = SPATIAL_CAT[(kind, "Proper")]
        out = []
        while len(out) < 3:
            a, b = rng.sample(pool, 2)
            c = a ^ b
            # Require genuine overlap (a & b) so XOR != OR, and non-empty result
            if c and (a & b) and c != a and c != b:
                out.append((a, b, c))
        return out
    if rule in ("Set_OR", "Stroke_OR"):
        pool = SPATIAL_CAT[(kind, "Proper")]
        max_len = 4 if kind == "grid2" else (9 if kind == "grid3" else 11)
        out = []
        while len(out) < 3:
            a, b = rng.sample(pool, 2)
            c = a | b
            # Require partial overlap so OR != XOR, and neither input equals c
            if (a & b) and c != a and c != b and len(c) <= max_len:
                out.append((a, b, c))
        return out
    if rule in ("Set_AND", "Stroke_AND"):
        pool = SPATIAL_CAT[(kind, "Proper")]
        out = []
        while len(out) < 3:
            a, b = rng.sample(pool, 2)
            c = a & b
            if c and c != a and c != b:
                out.append((a, b, c))
        return out
    pool = SPATIAL_CAT[(kind, rule)]
    picks = rng.sample(pool, 3) if len(pool) >= 3 else [rng.choice(pool) for _ in range(3)]
    return [apply_1d_pos_rule(kind, rule, s0) for s0 in picks]


def valid_1d_pos_triples(kind, triples):
    """Return True iff 3 spatial/stroke triples [(S0,S1,S2)*3] obey ANY valid 1D spatial/boolean law."""
    if any(not s for tr in triples for s in tr):
        return False
    if kind == "single":
        return all(s0 == s1 == s2 == frozenset([0]) for s0, s1, s2 in triples)
    if all(s0 == s1 == s2 for s0, s1, s2 in triples):
        return True
    if len(triples[0]) == 3 and len(set(triples[0])) == 3:
        target = set(triples[0])
        if all(set(tr) == target for tr in triples):
            return True
    if all((s0 ^ s1) == s2 for s0, s1, s2 in triples):
        return True
    if all((s0 | s1) == s2 for s0, s1, s2 in triples):
        return True
    if all((s0 & s1) == s2 for s0, s1, s2 in triples):
        return True
    if kind in ("grid2", "grid3"):
        G = 2 if kind == "grid2" else 3
        if all(s1 == grid_set_op(s0, G, "rot90_cw") and s2 == grid_set_op(s1, G, "rot90_cw") for s0, s1, s2 in triples):
            return True
        if all(s1 == grid_set_op(s0, G, "rot90_ccw") and s2 == grid_set_op(s1, G, "rot90_ccw") for s0, s1, s2 in triples):
            return True
        if all(s1 == grid_set_op(s0, G, "rot180") and s2 == s0 for s0, s1, s2 in triples):
            return True
        if all(s1 == grid_set_op(s0, G, "ring_cw") and s2 == grid_set_op(s1, G, "ring_cw") for s0, s1, s2 in triples):
            return True
        if all(s1 == grid_set_op(s0, G, "ring_ccw") and s2 == grid_set_op(s1, G, "ring_ccw") for s0, s1, s2 in triples):
            return True
        if all(s1 == grid_set_op(s0, G, "flip_h") and s2 == s0 for s0, s1, s2 in triples):
            return True
        if all(s1 == grid_set_op(s0, G, "flip_v") and s2 == s0 for s0, s1, s2 in triples):
            return True
        if all(s1 == grid_set_op(s0, G, "rot90_cw") and s2 == grid_set_op(s1, G, "flip_h") for s0, s1, s2 in triples):
            return True
        if all(s1 == grid_set_op(s0, G, "rot90_cw") and s2 == grid_set_op(s1, G, "flip_v") for s0, s1, s2 in triples):
            return True
    elif kind == "stroke12":
        if all(s1 == stroke_set_op(s0, "rot90_cw") and s2 == stroke_set_op(s1, "rot90_cw") for s0, s1, s2 in triples):
            return True
        if all(s1 == stroke_set_op(s0, "rot90_ccw") and s2 == stroke_set_op(s1, "rot90_ccw") for s0, s1, s2 in triples):
            return True
        if all(s1 == stroke_set_op(s0, "rot180") and s2 == s0 for s0, s1, s2 in triples):
            return True
        if all(s1 == stroke_set_op(s0, "flip_h") and s2 == s0 for s0, s1, s2 in triples):
            return True
        if all(s1 == stroke_set_op(s0, "flip_v") and s2 == s0 for s0, s1, s2 in triples):
            return True
        if all(s1 == stroke_set_op(s0, "rot90_cw") and s2 == stroke_set_op(s1, "flip_h") for s0, s1, s2 in triples):
            return True
        if all(s1 == stroke_set_op(s0, "rot90_cw") and s2 == stroke_set_op(s1, "flip_v") for s0, s1, s2 in triples):
            return True
    return False


def sample_1d_scalar_triples(rng, attr, rule):
    m = NVALS[attr]
    if attr == "Chirality":
        if rule == "Constant":
            vals = [rng.randint(0, 1) for _ in range(3)]
            if len(set(vals)) == 1:
                vals[rng.randint(0, 2)] = 1 - vals[0]
            return [(v, v, v) for v in vals]
        if rule == "Flip_Step":
            vals = [0, 1, rng.randint(0, 1)]
            rng.shuffle(vals)
            return [(v, 1 - v, v) for v in vals]
        if rule == "Rot90_Flip":
            vals = [0, 1, rng.randint(0, 1)]
            rng.shuffle(vals)
            return [(v, v, 1 - v) for v in vals]
        if rule == "Chirality_XOR":
            pool = [(0, 1, 1), (1, 1, 0), (1, 0, 1)]
            picks = [pool[0], pool[1], rng.choice(pool)]
            rng.shuffle(picks)
            return picks
        raise ValueError((attr, rule))

    if attr == "Angle":
        if rule == "Constant":
            vals = rng.sample(range(8), 3)
            return [(v, v, v) for v in vals]
        if rule == "Angle_Step":
            step = rng.choice([1, 2, 3, 4, 6, 7])
            starts = rng.sample(range(8), 3)
            return [(s, (s + step) % 8, (s + 2 * step) % 8) for s in starts]
        if rule == "Angle_Mirror_H":
            # Avoid fixed points 0, 4 so reflection is non-constant
            starts = rng.sample([1, 2, 3, 5, 6, 7], 3)
            return [(s, (-s) % 8, s) for s in starts]
        if rule == "Angle_Mirror_V":
            # Avoid fixed points 2, 6
            starts = rng.sample([0, 1, 3, 4, 5, 7], 3)
            return [(s, (4 - s) % 8, s) for s in starts]
        if rule == "Distribute_Three":
            a, b, c = rng.sample(range(8), 3)
            return [(a, b, c), (b, c, a), (c, a, b)] if rng.random() < 0.5 else [(a, b, c), (c, a, b), (b, c, a)]
        if rule == "Angle_Add":
            out = []
            while len(out) < 3:
                a = rng.randint(1, 7)
                b = rng.randint(1, 7)
                c = (a + b) % 8
                if len({a, b, c}) >= 2:
                    out.append((a, b, c))
            return out
        raise ValueError((attr, rule))

    # Type (5), Size (6), Color (10)
    if rule == "Constant":
        vals = rng.sample(range(m), 3)
        return [(v, v, v) for v in vals]
    if rule == "Progression":
        step = rng.choice([-2, -1, 1, 2] if m >= 6 else [-1, 1])
        lo, hi = max(0, -2 * step), min(m - 1, m - 1 - 2 * step)
        starts = [rng.randint(lo, hi) for _ in range(3)]
        return [(s, s + step, s + 2 * step) for s in starts]
    if rule == "Cyclic_Step":
        step = rng.choice([-2, -1, 1, 2])
        while True:
            starts = rng.sample(range(m), 3)
            lines = [(s, (s + step) % m, (s + 2 * step) % m) for s in starts]
            # Require at least one wrap-around so Cyclic_Step differs from plain Progression
            if any((b - a) != step or (c - b) != step for a, b, c in lines):
                return lines
    if rule == "Mirror_Val":
        valid = [v for v in range(m) if (m - 1 - v) != v]
        starts = rng.sample(valid, 3)
        return [(v, m - 1 - v, v) for v in starts]
    if rule == "Distribute_Three":
        a, b, c = rng.sample(range(m), 3)
        return [(a, b, c), (b, c, a), (c, a, b)] if rng.random() < 0.5 else [(a, b, c), (c, a, b), (b, c, a)]
    if rule == "Arithmetic":
        is_add = rng.random() < 0.5
        out = []
        while len(out) < 3:
            if is_add:
                a = rng.randint(1, m - 2)
                b = rng.randint(1, m - 1 - a)
                out.append((a, b, a + b))
            else:
                c = rng.randint(1, m - 2)
                b = rng.randint(1, m - 1 - c)
                out.append((b + c, b, c))
        return out
    raise ValueError((attr, rule))


def valid_1d_scalar_triples(attr, triples):
    m = NVALS[attr]
    if any(not (0 <= x < m) for tr in triples for x in tr):
        return False
    if all(a == b == c for a, b, c in triples):
        return True
    if attr == "Chirality":
        if all(b == 1 - a and c == a for a, b, c in triples):
            return True
        if all(b == a and c == 1 - b for a, b, c in triples):
            return True
        if all((a ^ b) == c for a, b, c in triples):
            return True
        return False
    if attr == "Angle":
        d0 = (triples[0][1] - triples[0][0]) % 8
        if d0 != 0 and all((b - a) % 8 == d0 and (c - b) % 8 == d0 for a, b, c in triples):
            return True
        if all(b == (-a) % 8 and c == a for a, b, c in triples):
            return True
        if all(b == (4 - a) % 8 and c == a for a, b, c in triples):
            return True
        if all(b == (a + 2) % 8 and c == (-b) % 8 for a, b, c in triples):
            return True
        if all(b == (a + 2) % 8 and c == (4 - b) % 8 for a, b, c in triples):
            return True
        if len(set(triples[0])) == 3:
            s0 = set(triples[0])
            if all(set(tr) == s0 for tr in triples):
                return True
        if all((a + b) % 8 == c for a, b, c in triples):
            return True
        return False

    # Type, Size, Color
    d = triples[0][1] - triples[0][0]
    if d in (-2, -1, 1, 2) and all((b - a) == d and (c - b) == d for a, b, c in triples):
        return True
    dm = (triples[0][1] - triples[0][0]) % m
    if dm in (1, 2, m - 1, m - 2) and all((b - a) % m == dm and (c - b) % m == dm for a, b, c in triples):
        return True
    if all(b == m - 1 - a and c == a for a, b, c in triples):
        return True
    if len(set(triples[0])) == 3:
        s0 = set(triples[0])
        if all(set(tr) == s0 for tr in triples):
            return True
    if attr in ("Size", "Color"):
        if all(a + b == c for a, b, c in triples):
            return True
        if all(a - b == c for a, b, c in triples):
            return True
    return False


# ── Multi-Actor Tracking & Collision Kinematics ──────────────────────────────
ACTOR_MOTIONS = {
    2: ["id", "rot90_cw", "rot90_ccw", "flip_h", "flip_v"],
    3: ["id", "ring_cw", "ring_ccw", "shift_r", "shift_d", "rot90_cw", "flip_h"],
}
ACTOR_ANG_STEPS = [0, 1, 2, -1, -2, 4]


def resolve_actor_collision(actors_at_pos, law):
    """actors_at_pos: list of (local_pos, typ, siz, col, ang, chir) at the SAME local_pos,
    sorted descending by priority (col, siz, typ).
    Returns a tuple of 0 or 1 object tuples (local_pos, typ, siz, col, ang, chir).
    """
    if len(actors_at_pos) == 1:
        return (actors_at_pos[0],)
    if law == "Collide_Occlude":
        return (actors_at_pos[0],)
    if law == "Collide_XOR":
        if len(actors_at_pos) % 2 == 0:
            return ()
        return (actors_at_pos[0],)
    if law == "Collide_Merge":
        cur = actors_at_pos[0]
        for nxt in actors_at_pos[1:]:
            cur = (
                cur[0],
                (cur[1] + nxt[1]) % 5,
                max(cur[2], nxt[2]),
                (cur[3] + nxt[3]) // 2,
                (cur[4] + nxt[4]) % 8,
                cur[5] ^ nxt[5],
            )
        return (cur,)
    raise ValueError(law)


def render_actors_step(actors, base_slot, law):
    """Convert list of K actor states [(local_pos, typ, siz, col, ang, chir), ...] to visible panel objects."""
    by_pos = {}
    for a in actors:
        by_pos.setdefault(a[0], []).append(a)
    vis = []
    for lp in sorted(by_pos):
        grp = sorted(by_pos[lp], key=lambda x: (x[3], x[2], x[1]), reverse=True)
        for o in resolve_actor_collision(grp, law):
            vis.append((base_slot + o[0], o[1], o[2], o[3], o[4], o[5]))
    return tuple(vis)


def step_actor(actor, G, motion, ang_step):
    lp, typ, siz, col, ang, chir = actor
    nlp = grid_cell_op(lp, G, motion)
    if motion == "flip_h" and ang_step == 99:
        nang, nchir = orient_op(ang, chir, "flip_h")
    elif motion == "flip_v" and ang_step == 99:
        nang, nchir = orient_op(ang, chir, "flip_v")
    else:
        nang, nchir = (ang + ang_step) % 8, chir
    return (nlp, typ, siz, col, nang, nchir)


def check_multi_actor_grid(grid9_comp, G, base_slot, d_sub):
    """Check if 9 component object tuples satisfy a consistent K-actor (K in {2,3}) kinematic + collision law
    along direction `d_sub`. Requires every line to have K distinct visible actors at t=0 (so actor identities
    and initial states are observable per line) and a common (motions, ang_steps, law) across all 3 lines.
    """
    lines = LINES_1D[d_sub]
    line_t0 = []
    K = None
    for (i0, i1, i2) in lines:
        objs0 = grid9_comp[i0]
        if len(objs0) not in (2, 3):
            return False
        if K is None:
            K = len(objs0)
        elif len(objs0) != K:
            return False
        # Strict priority order (col, siz, typ) must be strictly decreasing so actor roles 0..K-1 are unambiguous
        acts0 = sorted(
            [(o[0] - base_slot, o[1], o[2], o[3], o[4], o[5]) for o in objs0],
            key=lambda x: (x[3], x[2], x[1]),
            reverse=True,
        )
        keys = [(a[3], a[2], a[1]) for a in acts0]
        if len(set(keys)) != K:
            return False
        line_t0.append((acts0, grid9_comp[i1], grid9_comp[i2]))

    # Precompute 1-step & 2-step evolutions per actor role k for each (m, da), plus necessary context pruning!
    motions = ACTOR_MOTIONS[G]
    ang_opts = ACTOR_ANG_STEPS
    acts_L0, obs_L0_1, obs_L0_2 = line_t0[0]
    acts_L1, obs_L1_1, obs_L1_2 = line_t0[1]
    acts_L2, obs_L2_1, obs_L2_2 = line_t0[2]

    ctx_obs = (obs_L0_1, obs_L0_2, obs_L1_1, obs_L1_2, obs_L2_1)
    ctx_pos = tuple({o[0] - base_slot for o in ob} for ob in ctx_obs)
    ctx_set = tuple(set(ob) for ob in ctx_obs)

    occ_merge_opts = [[] for _ in range(K)]
    xor_opts = [[] for _ in range(K)]

    for k in range(K):
        a0_0, a1_0, a2_0 = acts_L0[k], acts_L1[k], acts_L2[k]
        for m in motions:
            for da in ang_opts:
                s0_1 = step_actor(a0_0, G, m, da)
                s0_2 = step_actor(s0_1, G, m, da)
                s1_1 = step_actor(a1_0, G, m, da)
                s1_2 = step_actor(s1_1, G, m, da)
                s2_1 = step_actor(a2_0, G, m, da)
                ctx_states = (s0_1, s0_2, s1_1, s1_2, s2_1)

                # Under Occlude or Merge, an actor's cell is NEVER empty!
                if all(ctx_states[j][0] in ctx_pos[j] for j in range(5)):
                    s2_2 = step_actor(s2_1, G, m, da)
                    occ_merge_opts[k].append(((s0_1, s0_2), (s1_1, s1_2), (s2_1, s2_2)))

                # Under XOR, if len(obs) == K (no collision), every actor appears verbatim;
                # if len(obs) < K, either actor appears verbatim, or its cell is empty (2-way XOR), or K==3 & len(obs)==1 (3-way XOR).
                ok_xor = True
                for j, st in enumerate(ctx_states):
                    u_obj = (base_slot + st[0], st[1], st[2], st[3], st[4], st[5])
                    if u_obj in ctx_set[j]:
                        continue
                    if len(ctx_obs[j]) == K:
                        ok_xor = False
                        break
                    if st[0] in ctx_pos[j] and not (K == 3 and len(ctx_obs[j]) == 1):
                        ok_xor = False
                        break
                if ok_xor:
                    s2_2 = step_actor(s2_1, G, m, da)
                    xor_opts[k].append(((s0_1, s0_2), (s1_1, s1_2), (s2_1, s2_2)))

    def _test_combo(opts_by_role, laws_to_test):
        if any(not opts_by_role[k] for k in range(K)):
            return False
        if K == 2:
            for o0 in opts_by_role[0]:
                for o1 in opts_by_role[1]:
                    for law in laws_to_test:
                        if render_actors_step([o0[0][0], o1[0][0]], base_slot, law) != obs_L0_1:
                            continue
                        if render_actors_step([o0[0][1], o1[0][1]], base_slot, law) != obs_L0_2:
                            continue
                        if render_actors_step([o0[1][0], o1[1][0]], base_slot, law) != obs_L1_1:
                            continue
                        if render_actors_step([o0[1][1], o1[1][1]], base_slot, law) != obs_L1_2:
                            continue
                        if render_actors_step([o0[2][0], o1[2][0]], base_slot, law) != obs_L2_1:
                            continue
                        if render_actors_step([o0[2][1], o1[2][1]], base_slot, law) == obs_L2_2:
                            return True
        else:
            for o0 in opts_by_role[0]:
                for o1 in opts_by_role[1]:
                    for o2 in opts_by_role[2]:
                        for law in laws_to_test:
                            if render_actors_step([o0[0][0], o1[0][0], o2[0][0]], base_slot, law) != obs_L0_1:
                                continue
                            if render_actors_step([o0[1][0], o1[1][0], o2[1][0]], base_slot, law) != obs_L1_1:
                                continue
                            if render_actors_step([o0[0][1], o1[0][1], o2[0][1]], base_slot, law) != obs_L0_2:
                                continue
                            if render_actors_step([o0[1][1], o1[1][1], o2[1][1]], base_slot, law) != obs_L1_2:
                                continue
                            if render_actors_step([o0[2][0], o1[2][0], o2[2][0]], base_slot, law) != obs_L2_1:
                                continue
                            if render_actors_step([o0[2][1], o1[2][1], o2[2][1]], base_slot, law) == obs_L2_2:
                                return True
        return False

    if _test_combo(occ_merge_opts, ("Collide_Occlude", "Collide_Merge")):
        return True
    if _test_combo(xor_opts, ("Collide_XOR",)):
        return True
    return False


# ── Blind Symbolic Oracle across ALL 7 Regimes ───────────────────────────────
def _color_band_step(col):
    if col <= 2:
        return 2    # +90 deg CW
    if col <= 6:
        return 4    # 180 deg
    return -2       # -90 deg CCW


def check_coupled_1d(grid9_states, specs, d_sub):
    """Check if uniform component states satisfy any Coupled_Conditional law along `d_sub`."""
    lines = LINES_1D[d_sub]
    n_comp = len(specs)

    # 1. Single-component (or per-component) cross-attribute laws
    # Check if every component satisfies standard 1D EXCEPT one coupled target channel controlled by another channel!
    for ci, (_, _, kind) in enumerate(specs):
        if kind == "stroke12":
            continue
        st = [grid9_states[ci][p] for p in range(9)]
        if any(x is None for x in st):
            return False

    # Other-component baseline check helper
    def comp_standard_1d(ci, skip_ch=None):
        _, _, kind = specs[ci]
        st = [grid9_states[ci][p] for p in range(9)]
        pos_tr = [(st[a][0], st[b][0], st[c][0]) for a, b, c in lines]
        if skip_ch != 0 and not valid_1d_pos_triples(kind, pos_tr):
            return False
        for idx, attr in enumerate(ATTRS_V2, start=1):
            if skip_ch == idx:
                continue
            tr = [(st[a][idx], st[b][idx], st[c][idx]) for a, b, c in lines]
            if not valid_1d_scalar_triples(attr, tr):
                return False
        return True

    # Law A: Color_Steers_Angle on component 0 (and standard 1D on comp 1 if present)
    if specs[0][2] != "stroke12" and (n_comp == 1 or comp_standard_1d(1)):
        st0 = grid9_states[0]
        if comp_standard_1d(0, skip_ch=4):
            if all(
                st0[b][4] == (st0[a][4] + _color_band_step(st0[a][3])) % 8
                and st0[c][4] == (st0[b][4] + _color_band_step(st0[b][3])) % 8
                for a, b, c in lines
            ):
                return True

        # Law B: Type_Couples_Size (Size_{t+1} = (Size_t + Type_t + 1) % 6)
        if comp_standard_1d(0, skip_ch=2):
            if all(
                st0[b][2] == (st0[a][2] + st0[a][1] + 1) % 6
                and st0[c][2] == (st0[b][2] + st0[b][1] + 1) % 6
                for a, b, c in lines
            ):
                return True

    # Law C: Chirality_Steers_Motion on grid component (ci=0 for grid2/grid3, or ci=1 for in_distribute_four)
    grid_ci = 1 if (n_comp == 2 and specs[1][2] in ("grid2", "grid3")) else (0 if specs[0][2] in ("grid2", "grid3") else -1)
    if grid_ci >= 0 and (n_comp == 1 or comp_standard_1d(1 - grid_ci)):
        G = 2 if specs[grid_ci][2] == "grid2" else 3
        stg = grid9_states[grid_ci]
        if comp_standard_1d(grid_ci, skip_ch=0):
            cw_op = "rot90_cw" if G == 2 else "ring_cw"
            ccw_op = "rot90_ccw" if G == 2 else "ring_ccw"
            if all(
                stg[b][0] == grid_set_op(stg[a][0], G, cw_op if stg[a][5] == 0 else ccw_op)
                and stg[c][0] == grid_set_op(stg[b][0], G, cw_op if stg[b][5] == 0 else ccw_op)
                for a, b, c in lines
            ):
                return True

    # 2. Cross-component laws on 2-component constellations
    if n_comp == 2:
        st0, st1 = grid9_states[0], grid9_states[1]
        kind1 = specs[1][2]
        # Law D: Comp0_Switches_Comp1
        # Comp 0 follows standard 1D; Comp 0's Color (<5 vs >=5) steers Comp 1!
        if comp_standard_1d(0):
            if kind1 == "grid2" and comp_standard_1d(1, skip_ch=0):
                # Light outer (<5) -> inner 2x2 rotates 90 CW; dark outer (>=5) -> inner 2x2 flips H
                if all(
                    st1[b][0] == grid_set_op(st1[a][0], 2, "rot90_cw" if st0[a][3] < 5 else "flip_h")
                    and st1[c][0] == grid_set_op(st1[b][0], 2, "rot90_cw" if st0[b][3] < 5 else "flip_h")
                    for a, b, c in lines
                ):
                    return True
            elif kind1 == "single" and comp_standard_1d(1, skip_ch=4):
                # Light comp0 (<5) -> comp1 angle +2 (+90 CW); dark comp0 (>=5) -> comp1 angle -2 (-90 CCW)
                if all(
                    st1[b][4] == (st1[a][4] + (2 if st0[a][3] < 5 else -2)) % 8
                    and st1[c][4] == (st1[b][4] + (2 if st0[b][3] < 5 else -2)) % 8
                    for a, b, c in lines
                ):
                    return True

        # Law E: Twist_Swap on two single-object components (left/right, up/down, in/out)
        # At each step: comp0_{t+1} = rot90_cw(comp1_t), comp1_{t+1} = flip_h(comp0_t) on (type, size, color, angle, chirality)!
        if specs[0][2] == "single" and specs[1][2] == "single":
            def _twist_step(u0, u1):
                # u = (S, typ, siz, col, ang, chir)
                na0, nch0 = orient_op(u1[4], u1[5], "rot90_cw")
                na1, nch1 = orient_op(u0[4], u0[5], "flip_h")
                nxt0 = (u0[0], u1[1], u1[2], u1[3], na0, nch0)
                nxt1 = (u1[0], u0[1], u0[2], u0[3], na1, nch1)
                return nxt0, nxt1

            ok_ts = True
            for a, b, c in lines:
                w0_b, w1_b = _twist_step(st0[a], st1[a])
                if st0[b] != w0_b or st1[b] != w1_b:
                    ok_ts = False
                    break
                w0_c, w1_c = _twist_step(st0[b], st1[b])
                if st0[c] != w0_c or st1[c] != w1_c:
                    ok_ts = False
                    break
            if ok_ts:
                return True
    return False


def check_2d_parallelogram_channel(kind_or_attr, grid9_ch):
    """Check 2D analogical flat-connection law P(r, c) = Row_r (*) Col_c across all four 2x2 sub-rectangles."""
    rects = ((0, 1, 3, 4), (1, 2, 4, 5), (3, 4, 6, 7), (4, 5, 7, 8))
    if kind_or_attr in ("grid2", "grid3", "stroke12"):
        if any(not grid9_ch[p] for p in range(9)):
            return False
        # Set symmetric difference flat connection: A ^ B ^ C ^ D == empty
        return all((grid9_ch[a] ^ grid9_ch[b] ^ grid9_ch[c] ^ grid9_ch[d]) == frozenset() for a, b, c, d in rects)
    if kind_or_attr == "single":
        return all(grid9_ch[p] == frozenset([0]) for p in range(9))
    m = NVALS[kind_or_attr]
    # Modular additive flat connection: (A + D - B - C) % m == 0
    return all((grid9_ch[a] + grid9_ch[d] - grid9_ch[b] - grid9_ch[c]) % m == 0 for a, b, c, d in rects)


def oracle_valid_grid9(grid9, cfg):
    """Return set of regime tags satisfied by a complete 9-panel 3x3 matrix `grid9` (blind to generator metadata)."""
    matched_regimes = set()
    specs = COMP_SPECS[cfg]
    n_comp = len(specs)

    # 1. Global_Symmetry checks (work on ANY panels, uniform or heterogeneous)
    if (
        grid9[8] == panel_isometry(grid9[0], cfg, "rot180")
        and grid9[7] == panel_isometry(grid9[1], cfg, "rot180")
        and grid9[6] == panel_isometry(grid9[2], cfg, "rot180")
        and grid9[5] == panel_isometry(grid9[3], cfg, "rot180")
        and grid9[4] == panel_isometry(grid9[4], cfg, "rot180")
    ):
        matched_regimes.add("Global_Symmetry")

    # Mandala_HV: col 2 = flip_h(col 0) on all 3 rows AND row 2 = flip_v(row 0) on all 3 cols
    if (
        grid9[2] == panel_isometry(grid9[0], cfg, "flip_h")
        and grid9[5] == panel_isometry(grid9[3], cfg, "flip_h")
        and grid9[8] == panel_isometry(grid9[6], cfg, "flip_h")
        and grid9[6] == panel_isometry(grid9[0], cfg, "flip_v")
        and grid9[7] == panel_isometry(grid9[1], cfg, "flip_v")
        and grid9[8] == panel_isometry(grid9[2], cfg, "flip_v")
    ):
        matched_regimes.add("Global_Symmetry")

    # Mandala_VH: outer transpose twin (col 2 = flip_v(col 0), row 2 = flip_h(row 0))
    if (
        grid9[2] == panel_isometry(grid9[0], cfg, "flip_v")
        and grid9[5] == panel_isometry(grid9[3], cfg, "flip_v")
        and grid9[8] == panel_isometry(grid9[6], cfg, "flip_v")
        and grid9[6] == panel_isometry(grid9[0], cfg, "flip_h")
        and grid9[7] == panel_isometry(grid9[1], cfg, "flip_h")
        and grid9[8] == panel_isometry(grid9[2], cfg, "flip_h")
    ):
        matched_regimes.add("Global_Symmetry")

    # Extract per-component object tuples & uniform states
    comp_objs = [[extract_comp_objs(grid9[p], slots) for p in range(9)] for _, slots, _ in specs]
    if any(len(comp_objs[ci][p]) == 0 for ci in range(n_comp) for p in range(9)):
        # Note: in Multi_Actor Collide_XOR with K=2, a single panel CAN become empty when 2 actors annihilate!
        # Let's check Multi_Actor before rejecting empty grid panels!
        pass

    # 2. Multi_Actor_Tracking check on grid constellations
    grid_ci = -1
    if n_comp == 1 and specs[0][2] in ("grid2", "grid3"):
        grid_ci = 0
    elif n_comp == 2 and specs[1][2] == "grid2":
        grid_ci = 1

    if grid_ci >= 0:
        G = 2 if specs[grid_ci][2] == "grid2" else 3
        base_slot = specs[grid_ci][1][0]
        # Other component (if n_comp == 2) must be uniform non-empty and satisfy 1D along the same d_sub
        other_states = None
        other_ok = True
        if n_comp == 2:
            other_states = [comp_to_uniform_state(comp_objs[0][p], specs[0][1][0]) for p in range(9)]
            if any(s is None for s in other_states):
                other_ok = False
        if other_ok:
            for d_sub in DIR_1D_SUBS:
                if n_comp == 2:
                    lines = LINES_1D[d_sub]
                    ok0 = True
                    for idx, attr in enumerate(ATTRS_V2, start=1):
                        tr = [(other_states[a][idx], other_states[b][idx], other_states[c][idx]) for a, b, c in lines]
                        if not valid_1d_scalar_triples(attr, tr):
                            ok0 = False
                            break
                    if not ok0:
                        continue
                if check_multi_actor_grid(comp_objs[grid_ci], G, base_slot, d_sub):
                    matched_regimes.add("Multi_Actor_Tracking")
                    break

    # Remaining regimes require every component in every panel to be non-empty & uniform
    states = [[comp_to_uniform_state(comp_objs[ci][p], specs[ci][1][0]) for p in range(9)] for ci in range(n_comp)]
    if any(states[ci][p] is None for ci in range(n_comp) for p in range(9)):
        return matched_regimes

    # On stroke_overlay, fixed channels (type=0, angle=0, chirality=0) must hold
    if cfg == "stroke_overlay":
        if any(states[0][p][1] != 0 or states[0][p][4] != 0 or states[0][p][5] != 0 for p in range(9)):
            return matched_regimes

    # Precompute 1D channel validity per (ci, ch_idx in 0..5, d_sub)
    ch_valid_1d = {}
    for ci, (_, _, kind) in enumerate(specs):
        st = states[ci]
        for d_sub, lines in LINES_1D.items():
            pos_tr = [(st[a][0], st[b][0], st[c][0]) for a, b, c in lines]
            ch_valid_1d[(ci, 0, d_sub)] = valid_1d_pos_triples(kind, pos_tr)
            for idx, attr in enumerate(ATTRS_V2, start=1):
                tr = [(st[a][idx], st[b][idx], st[c][idx]) for a, b, c in lines]
                ch_valid_1d[(ci, idx, d_sub)] = valid_1d_scalar_triples(attr, tr)

    # 3. Single_Axis_2D / Stroke_Boolean_Overlay (all channels valid along a single 1D direction d_sub)
    for d_sub in DIR_1D_SUBS:
        if all(ch_valid_1d[(ci, ch, d_sub)] for ci in range(n_comp) for ch in range(6)):
            matched_regimes.add("Single_Axis_2D")
            break

    # 4. Row_Col_2D_Split: every channel valid along `row` OR `col`
    if all(ch_valid_1d[(ci, ch, "row")] or ch_valid_1d[(ci, ch, "col")] for ci in range(n_comp) for ch in range(6)):
        matched_regimes.add("Row_Col_2D_Split")

    # 5. Row_Col_2D_Joint: every channel valid along `row`, `col`, OR 2D parallelogram flat-connection
    ok_joint = True
    for ci, (_, _, kind) in enumerate(specs):
        for ch in range(6):
            if ch_valid_1d[(ci, ch, "row")] or ch_valid_1d[(ci, ch, "col")]:
                continue
            ka = kind if ch == 0 else ATTRS_V2[ch - 1]
            if not check_2d_parallelogram_channel(ka, [states[ci][p][ch] for p in range(9)]):
                ok_joint = False
                break
        if not ok_joint:
            break
    if ok_joint:
        matched_regimes.add("Row_Col_2D_Joint")

    # 6. Coupled_Conditional across all 5 1D directions
    for d_sub in DIR_1D_SUBS:
        if check_coupled_1d(states, specs, d_sub):
            matched_regimes.add("Coupled_Conditional")
            break

    return matched_regimes


def oracle_solve_v2(panels, cfg):
    """Blind Symbolic Oracle: returns list of 8 sets (matched regimes per candidate c in 0..7)."""
    ctx = list(panels[:8])
    return [oracle_valid_grid9(ctx + [panels[8 + c]], cfg) for c in range(8)]


# ── Exact 2^3 = 8 Near-Miss Hypercube Distractor Construction ────────────────
def _near_miss_pos_set(rng, kind, s_true, hint_sets=()):
    """Return a non-empty near-miss local slot frozenset != s_true (preferring same cardinality / geometric traps)."""
    cands = []
    if kind in ("grid2", "grid3"):
        G = 2 if kind == "grid2" else 3
        for op in ("rot90_cw", "rot90_ccw", "rot180", "flip_h", "flip_v", "ring_cw", "ring_ccw"):
            t = grid_set_op(s_true, G, op)
            if t and t != s_true:
                cands.append(t)
    elif kind == "stroke12":
        for op in ("rot90_cw", "rot90_ccw", "rot180", "flip_h", "flip_v"):
            t = stroke_set_op(s_true, op)
            if t and t != s_true:
                cands.append(t)
    for h in hint_sets:
        if h and h != s_true:
            cands.append(h)
    same_card = [c for c in cands if len(c) == len(s_true)]
    pool = same_card if same_card else cands
    if pool:
        uniq = sorted(set(pool), key=lambda s: tuple(sorted(s)))
        return rng.choice(uniq)
    all_p = [s for s in SPATIAL_CAT[(kind, "Proper")] if s != s_true]
    same_p = [s for s in all_p if len(s) == len(s_true)]
    return rng.choice(same_p if same_p else all_p)


def _near_miss_scalar(rng, attr, v_true, hints=()):
    """Human-salient near-miss scalar value:
      - Chirality (2): mirror flip 1 - v_true
      - Type (5)     : distinct macro-silhouette != v_true
      - Angle (8)    : prefer +-90 deg (+-2), 180 deg (+4), or mirror angle; always >= 45 deg
      - Size (6)     : STRICTLY |cand - v_true| >= 2 (bold macroscopic size jump, never +-1!)
      - Color (10)   : STRICTLY |cand - v_true| >= 4 (stark light-vs-dark contrast >= 40%, never +-1..3!)
    """
    m = NVALS[attr]
    if m == 2:
        return 1 - v_true
    min_gap = 4 if attr == "Color" else (2 if attr == "Size" else 1)

    traps = []
    for h in hints:
        if 0 <= h < m and abs(h - v_true) >= min_gap and h != v_true:
            traps.append(h)

    if attr == "Angle":
        for cand in ((v_true + 2) % 8, (v_true - 2) % 8, (v_true + 4) % 8, (-v_true) % 8, (4 - v_true) % 8):
            if cand != v_true:
                traps.append(cand)
        if not traps:
            traps = [(v_true + 1) % 8, (v_true - 1) % 8]
    else:
        for cand in range(m):
            if abs(cand - v_true) >= min_gap and cand != v_true:
                traps.append(cand)

    uniq = sorted(set(traps))
    return rng.choice(uniq)


def _stroke_sub_alt(rng, sub_true, domain_set, hint_sets=(), forbid_empty=False):
    """Pick a distinct stroke subset `alt != sub_true` inside `domain_set`."""
    dom = sorted(domain_set)
    cands = []
    for h in hint_sets:
        sub_h = frozenset(h & domain_set)
        if sub_h != sub_true and (not forbid_empty or len(sub_h) > 0):
            cands.append(sub_h)
    for op in ("rot90_cw", "rot90_ccw", "rot180", "flip_h", "flip_v"):
        t = frozenset(stroke_set_op(sub_true, op) & domain_set)
        if t != sub_true and (not forbid_empty or len(t) > 0):
            cands.append(t)
    # Single-stroke or two-stroke toggles within domain_set
    for d in dom:
        t = sub_true ^ frozenset([d])
        if t != sub_true and (not forbid_empty or len(t) > 0):
            cands.append(t)
    if len(sub_true) >= 1:
        for d1 in dom:
            for d2 in dom:
                if d1 < d2 and ((d1 in sub_true) != (d2 in sub_true)):
                    t = sub_true ^ frozenset([d1, d2])  # swaps d1 <-> d2 preserving exact stroke count!
                    if t != sub_true and (not forbid_empty or len(t) > 0):
                        cands.append(t)
    same_card = [c for c in cands if len(c) == len(sub_true)]
    pool = same_card if same_card else cands
    uniq = sorted(set(pool), key=lambda s: tuple(sorted(s)))
    return rng.choice(uniq)


def build_uniform_hypercube(rng, cfg, ans_states, hints_by_comp=None):
    """Build 8 exact 2^3 Cartesian candidates around uniform answer component states `ans_states`,
    guaranteeing bold human-visible macroscopic differences across ALL 3 hypercube axes!"""
    specs = COMP_SPECS[cfg]
    if cfg == "stroke_overlay":
        # Partition the 12 strokes into 3 disjoint geometric groups:
        #   Group A: Outer Box {0, 1, 2, 3}
        #   Group B: Cardinal Spokes {4, 5, 6, 7}
        #   Group C: Diagonal Spokes {8, 9, 10, 11}
        # Pin `forbid_empty=True` on at least one non-empty group of `s_true` so ALL 2^3 = 8 combinations
        # are guaranteed non-empty AND produce 8 COMPLETELY DISTINCT WIREFRAME LINE-ART DRAWINGS!
        s_true, _, sz_true, col_true, _, _ = ans_states[0]
        h_sets = hints_by_comp[0].get(0, ()) if hints_by_comp else ()

        doms = [
            frozenset([0, 1, 2, 3]),
            frozenset([4, 5, 6, 7]),
            frozenset([8, 9, 10, 11]),
        ]
        subs_true = [frozenset(s_true & d) for d in doms]
        nonempty_groups = [g for g in range(3) if len(subs_true[g]) > 0]
        anchor_g = rng.choice(nonempty_groups)
        subs_alt = [
            _stroke_sub_alt(rng, subs_true[g], doms[g], h_sets, forbid_empty=(g == anchor_g))
            for g in range(3)
        ]

        bits_list = [(b0, b1, b2) for b0 in (0, 1) for b1 in (0, 1) for b2 in (0, 1)]
        rng.shuffle(bits_list)
        y = bits_list.index((0, 0, 0))
        cands = []
        for bits in bits_list:
            s_cur = frozenset()
            for g in range(3):
                s_cur = s_cur | (subs_alt[g] if bits[g] == 1 else subs_true[g])
            st = (s_cur, 0, sz_true, col_true, 0, 0)
            cands.append(assemble_panel([uniform_state_to_objs(st, 22)]))
        return cands, y

    # Chiral glyph constellations: strongly prioritize structural channels (Pos, Type, Angle, Chirality)!
    # Allow at most ONE metric channel (Size with |d|>=2 or Color with |d|>=4), and ONLY if hinted;
    # so at least 2 (usually all 3) hypercube axes are bold geometric/silhouette differences!
    STRUCT_CHS = {0, 1, 4, 5}
    struct_pref, struct_rest, metric_pref = [], [], []
    for ci, (_, _, kind) in enumerate(specs):
        chs = ([0] if kind in ("grid2", "grid3") else []) + [1, 4, 5, 2, 3]
        for ch_idx in chs:
            has_hint = bool(hints_by_comp and ci in hints_by_comp and ch_idx in hints_by_comp[ci])
            if ch_idx in STRUCT_CHS:
                if has_hint:
                    struct_pref.append((ci, ch_idx))
                else:
                    struct_rest.append((ci, ch_idx))
            elif has_hint and ans_states[ci][2] >= 2:
                metric_pref.append((ci, ch_idx))

    rng.shuffle(struct_pref)
    rng.shuffle(struct_rest)
    rng.shuffle(metric_pref)

    # Pick 3 axes: up to 1 hinted metric axis (30% of the time when hinted), otherwise all 3 structural!
    if metric_pref and rng.random() < 0.35:
        picked = (struct_pref + struct_rest)[:2] + [metric_pref[0]]
    else:
        picked = (struct_pref + struct_rest)[:3]

    axes = []
    for ci, ch_idx in picked:
        kind = specs[ci][2]
        h = hints_by_comp[ci].get(ch_idx, ()) if (hints_by_comp and ci in hints_by_comp) else ()
        if ch_idx == 0:
            alt = _near_miss_pos_set(rng, kind, ans_states[ci][0], h)
        else:
            alt = _near_miss_scalar(rng, ATTRS_V2[ch_idx - 1], ans_states[ci][ch_idx], h)
        axes.append((ci, ch_idx, alt))

    bits_list = [(b0, b1, b2) for b0 in (0, 1) for b1 in (0, 1) for b2 in (0, 1)]
    rng.shuffle(bits_list)
    y = bits_list.index((0, 0, 0))
    cands = []
    for bits in bits_list:
        cur = [list(st) for st in ans_states]
        for j in range(3):
            if bits[j] == 1:
                ci, ch_idx, alt = axes[j]
                cur[ci][ch_idx] = alt
        panel = assemble_panel([uniform_state_to_objs(tuple(cur[ci]), specs[ci][1][0]) for ci in range(len(specs))])
        cands.append(panel)
    return cands, y


# ── Regime Puzzle Generators ─────────────────────────────────────────────────
def _sample_single_axis_puzzle(rng, cfg, d_sub):
    specs = COMP_SPECS[cfg]
    lines = LINES_1D[d_sub]

    # 30% of Single_Axis_2D use a full physical 2D rigid panel isometry across the line!
    rigid_ops = ["Rigid_Rot90", "Rigid_Rot180", "Rigid_FlipH", "Rigid_FlipV"]
    if cfg in ("left_center_single_right_center_single", "up_center_single_down_center_single"):
        rigid_ops = ["Rigid_Rot180", "Rigid_FlipH", "Rigid_FlipV"]

    if rng.random() < 0.30:
        sub = rng.choice(rigid_ops)
        op1 = {
            "Rigid_Rot90": "rot90_cw",
            "Rigid_Rot180": "rot180",
            "Rigid_FlipH": "flip_h",
            "Rigid_FlipV": "flip_v",
        }[sub]
        grid9_states = [[None] * 9 for _ in specs]
        for li in range(3):
            p0_comps = []
            for ci, (_, slots, kind) in enumerate(specs):
                if kind == "stroke12":
                    pool_key = {
                        "rot90_cw": "Rotate_90",
                        "rot180": "Rotate_180",
                        "flip_h": "Flip_H",
                        "flip_v": "Flip_V",
                    }[op1]
                    s0 = rng.choice(SPATIAL_CAT[("stroke12", pool_key)])
                    st0 = (s0, 0, rng.randint(0, 5), rng.randint(0, 9), 0, 0)
                else:
                    if kind in ("grid2", "grid3"):
                        pool_key = {
                            "rot90_cw": "Rotate_90",
                            "rot180": "Rotate_180",
                            "flip_h": "Flip_H",
                            "flip_v": "Flip_V",
                        }[op1]
                        s0 = rng.choice(SPATIAL_CAT[(kind, pool_key)])
                    else:
                        s0 = frozenset([0])
                    ang_pool = [1, 3, 5, 7] if op1 in ("flip_h", "flip_v") else list(range(8))
                    st0 = (s0, rng.randint(0, 4), rng.randint(0, 5), rng.randint(0, 9), rng.choice(ang_pool), rng.randint(0, 1))
                p0_comps.append(uniform_state_to_objs(st0, slots[0]))
            pan0 = assemble_panel(p0_comps)
            pan1 = panel_isometry(pan0, cfg, op1)
            pan2 = panel_isometry(pan1, cfg, op1)
            for step_i, pan in enumerate((pan0, pan1, pan2)):
                p_idx = lines[li][step_i]
                for ci, (_, slots, _) in enumerate(specs):
                    grid9_states[ci][p_idx] = comp_to_uniform_state(extract_comp_objs(pan, slots), slots[0])
        hints = {0: {}}
        # Cognitive near-miss: opposite rotation or wrong mirror on panel 8!
        wrong_op = {"rot90_cw": "rot90_ccw", "rot180": "flip_h", "flip_h": "flip_v", "flip_v": "flip_h"}[op1]
        pan_prev = assemble_panel([uniform_state_to_objs(grid9_states[ci][lines[2][1]], specs[ci][1][0]) for ci in range(len(specs))])
        pan_trap = panel_isometry(pan_prev, cfg, wrong_op)
        for ci, (_, slots, _) in enumerate(specs):
            st_trap = comp_to_uniform_state(extract_comp_objs(pan_trap, slots), slots[0])
            hints[ci] = {ch: (st_trap[ch],) for ch in range(6) if st_trap[ch] != grid9_states[ci][8][ch]}
        return grid9_states, hints, sub

    # Standard 1D multi-channel sampling
    grid9_states = [[None] * 9 for _ in specs]
    hints = {}
    has_nonconst = False
    for ci, (_, _, kind) in enumerate(specs):
        hints[ci] = {}
        if kind == "stroke12":
            pos_rule = rng.choice(["Rotate_90", "Rotate_180", "Flip_H", "Flip_V", "Rot90_FlipH", "Rot90_FlipV", "Distribute_Three"])
            sz_rule = rng.choice(["Constant", "Progression", "Distribute_Three", "Mirror_Val"])
            col_rule = rng.choice(["Constant", "Progression", "Distribute_Three", "Arithmetic", "Cyclic_Step", "Mirror_Val"])
            has_nonconst = True
            pos_tr = sample_1d_pos_triples(rng, kind, pos_rule)
            sz_tr = sample_1d_scalar_triples(rng, "Size", sz_rule)
            col_tr = sample_1d_scalar_triples(rng, "Color", col_rule)
            for li, (a, b, c) in enumerate(lines):
                for si, p in enumerate((a, b, c)):
                    grid9_states[ci][p] = (pos_tr[li][si], 0, sz_tr[li][si], col_tr[li][si], 0, 0)
            hints[ci][0] = (pos_tr[2][0], pos_tr[2][1])
            hints[ci][2] = (sz_tr[2][1],)
            hints[ci][3] = (col_tr[2][1],)
        else:
            if kind == "single":
                pos_rule = "Constant"
            else:
                pos_rule = rng.choice([
                    "Constant", "Rotate_90", "Rotate_180", "Slow_CW", "Slow_CCW",
                    "Flip_H", "Flip_V", "Rot90_FlipH", "Rot90_FlipV", "Distribute_Three", "Set_XOR",
                ])
            t_rule = rng.choice(["Constant", "Progression", "Distribute_Three", "Cyclic_Step", "Mirror_Val"])
            s_rule = rng.choice(["Constant", "Progression", "Distribute_Three", "Arithmetic", "Mirror_Val"])
            c_rule = rng.choice(["Constant", "Progression", "Distribute_Three", "Arithmetic", "Cyclic_Step", "Mirror_Val"])
            a_rule = rng.choice(["Constant", "Angle_Step", "Angle_Mirror_H", "Angle_Mirror_V", "Distribute_Three", "Angle_Add"])
            ch_rule = rng.choice(["Constant", "Flip_Step", "Rot90_Flip", "Chirality_XOR"])
            if all(r == "Constant" for r in (pos_rule, t_rule, s_rule, c_rule, a_rule, ch_rule)):
                a_rule = "Angle_Step"
            has_nonconst = True
            pos_tr = sample_1d_pos_triples(rng, kind, pos_rule)
            t_tr = sample_1d_scalar_triples(rng, "Type", t_rule)
            s_tr = sample_1d_scalar_triples(rng, "Size", s_rule)
            c_tr = sample_1d_scalar_triples(rng, "Color", c_rule)
            a_tr = sample_1d_scalar_triples(rng, "Angle", a_rule)
            ch_tr = sample_1d_scalar_triples(rng, "Chirality", ch_rule)
            for li, (pa, pb, pc) in enumerate(lines):
                for si, p in enumerate((pa, pb, pc)):
                    grid9_states[ci][p] = (
                        pos_tr[li][si], t_tr[li][si], s_tr[li][si],
                        c_tr[li][si], a_tr[li][si], ch_tr[li][si],
                    )
            hints[ci][0] = (pos_tr[2][1], pos_tr[2][0])
            hints[ci][4] = ((2 * a_tr[2][0] - a_tr[2][1]) % 8, a_tr[2][1])
            hints[ci][5] = (1 - ch_tr[2][2],)
            hints[ci][1] = (t_tr[2][1],)
            hints[ci][3] = (c_tr[2][1],)
    assert has_nonconst
    return grid9_states, hints, "Standard_1D"


def _sample_2d_split_puzzle(rng, cfg):
    """Simultaneous Row x Column orthogonal attribute split: non-constant row channels have NO column rule
    and non-constant col channels have NO row rule."""
    specs = COMP_SPECS[cfg]
    row_lines = LINES_1D["row"]
    col_lines = LINES_1D["col"]

    while True:
        grid9_states = [[[None] * 6 for _ in range(9)] for _ in specs]
        hints = {ci: {} for ci in range(len(specs))}
        active = []
        for ci, (_, _, kind) in enumerate(specs):
            if kind == "stroke12":
                active.extend([(ci, 0), (ci, 2), (ci, 3)])
                for p in range(9):
                    grid9_states[ci][p][1] = 0
                    grid9_states[ci][p][4] = 0
                    grid9_states[ci][p][5] = 0
            else:
                if kind in ("grid2", "grid3"):
                    active.append((ci, 0))
                else:
                    for p in range(9):
                        grid9_states[ci][p][0] = frozenset([0])
                for ch in (1, 2, 3, 4, 5):
                    active.append((ci, ch))

        # Partition active channels into row-governed and col-governed (50/50 transpose-balanced)
        rng.shuffle(active)
        k_split = rng.randint(1, len(active) - 1)
        row_set = set(active[:k_split])
        col_set = set(active[k_split:])

        for (ci, ch) in active:
            kind = specs[ci][2]
            is_row = (ci, ch) in row_set
            lines = row_lines if is_row else col_lines
            if ch == 0:
                if kind == "stroke12":
                    rule = rng.choice(["Stroke_OR", "Stroke_XOR", "Stroke_AND", "Rotate_90", "Flip_H", "Flip_V"])
                else:
                    rule = rng.choice(["Rotate_90", "Slow_CW", "Slow_CCW", "Flip_H", "Flip_V", "Set_XOR"])
                tr = sample_1d_pos_triples(rng, kind, rule)
            else:
                attr = ATTRS_V2[ch - 1]
                if attr == "Chirality":
                    rule = rng.choice(["Constant", "Flip_Step", "Chirality_XOR"])
                elif attr == "Angle":
                    rule = rng.choice(["Angle_Step", "Angle_Mirror_H", "Angle_Mirror_V", "Distribute_Three"])
                elif attr == "Type":
                    rule = rng.choice(["Progression", "Distribute_Three", "Cyclic_Step", "Mirror_Val"])
                else:
                    rule = rng.choice(["Progression", "Distribute_Three", "Arithmetic", "Cyclic_Step", "Mirror_Val"])
                tr = sample_1d_scalar_triples(rng, attr, rule)

            for li, (a, b, c) in enumerate(lines):
                grid9_states[ci][a][ch] = tr[li][0]
                grid9_states[ci][b][ch] = tr[li][1]
                grid9_states[ci][c][ch] = tr[li][2]
            # Trap value: what the OTHER axis's neighbor had!
            other_neighbor = grid9_states[ci][5][ch] if is_row else grid9_states[ci][7][ch]
            hints[ci][ch] = (other_neighbor,)

        final_states = [[tuple(grid9_states[ci][p]) for p in range(9)] for ci in range(len(specs))]

        # Verify genuinely 2D: NOT solvable along row-only AND NOT solvable along col-only!
        all_row = True
        all_col = True
        for ci, (_, _, kind) in enumerate(specs):
            st = final_states[ci]
            if not valid_1d_pos_triples(kind, [(st[a][0], st[b][0], st[c][0]) for a, b, c in row_lines]):
                all_row = False
            if not valid_1d_pos_triples(kind, [(st[a][0], st[b][0], st[c][0]) for a, b, c in col_lines]):
                all_col = False
            for ch, attr in enumerate(ATTRS_V2, start=1):
                if not valid_1d_scalar_triples(attr, [(st[a][ch], st[b][ch], st[c][ch]) for a, b, c in row_lines]):
                    all_row = False
                if not valid_1d_scalar_triples(attr, [(st[a][ch], st[b][ch], st[c][ch]) for a, b, c in col_lines]):
                    all_col = False
        if not all_row and not all_col:
            return final_states, hints, "Split_RowCol"


def _sample_2d_joint_puzzle(rng, cfg):
    """True 2D analogical parallelogram law P(r, c) = Row_r (*) Col_c (neither a 1D row rule nor a 1D col rule)."""
    specs = COMP_SPECS[cfg]
    row_lines = LINES_1D["row"]
    col_lines = LINES_1D["col"]

    while True:
        grid9_states = [[[None] * 6 for _ in range(9)] for _ in specs]
        hints = {ci: {} for ci in range(len(specs))}
        used_xor = False

        for ci, (_, _, kind) in enumerate(specs):
            if kind == "stroke12":
                # 2D Stroke XOR parallelogram: S(r, c) = R_r ^ C_c (non-empty, non-1D!)
                pool = SPATIAL_CAT[("stroke12", "Proper")]
                while True:
                    R = rng.sample(pool, 3)
                    C = rng.sample(pool, 3)
                    cells = [R[r] ^ C[c] for r in range(3) for c in range(3)]
                    if all(len(s) >= 1 for s in cells):
                        if not valid_1d_pos_triples("stroke12", [(cells[a], cells[b], cells[c]) for a, b, c in row_lines]):
                            if not valid_1d_pos_triples("stroke12", [(cells[a], cells[b], cells[c]) for a, b, c in col_lines]):
                                break
                used_xor = True
                sz_v = rng.randint(1, 4)
                col_r = rng.sample(range(10), 3)
                col_c = rng.sample(range(10), 3)
                for p in range(9):
                    r, c = divmod(p, 3)
                    grid9_states[ci][p] = [cells[p], 0, sz_v, (col_r[r] + col_c[c]) % 10, 0, 0]
                hints[ci][0] = (cells[6] ^ cells[7], cells[2] ^ cells[5])  # 1D row-XOR / col-XOR traps!
                hints[ci][3] = ((grid9_states[ci][7][3] + (grid9_states[ci][7][3] - grid9_states[ci][6][3])) % 10,)
            else:
                # Spatial channel
                if kind in ("grid2", "grid3") and rng.random() < 0.6:
                    pool = SPATIAL_CAT[(kind, "Proper")]
                    for _ in range(80):
                        R = [rng.choice(pool) for _ in range(3)]
                        C = [rng.choice(pool) for _ in range(3)]
                        cells = [R[r] ^ C[c] for r in range(3) for c in range(3)]
                        if all(len(s) >= 1 for s in cells):
                            if not valid_1d_pos_triples(kind, [(cells[a], cells[b], cells[c]) for a, b, c in row_lines]):
                                if not valid_1d_pos_triples(kind, [(cells[a], cells[b], cells[c]) for a, b, c in col_lines]):
                                    for p in range(9):
                                        grid9_states[ci][p][0] = cells[p]
                                    hints[ci][0] = (cells[6] ^ cells[7], cells[2] ^ cells[5])
                                    used_xor = True
                                    break
                if grid9_states[ci][0][0] is None:
                    s_const = frozenset([0]) if kind == "single" else rng.choice(SPATIAL_CAT[(kind, "Proper")])
                    for p in range(9):
                        grid9_states[ci][p][0] = s_const

                # Pick 1 or 2 scalar channels (prefer Angle & Color) to obey non-1D 2D modular parallelogram!
                joint_chs = rng.sample([3, 4, 1, 2], 2)
                for ch in (1, 2, 3, 4, 5):
                    attr = ATTRS_V2[ch - 1]
                    m = NVALS[attr]
                    if ch in joint_chs and m >= 5:
                        while True:
                            ra = rng.sample(range(m), 3)
                            ca = rng.sample(range(m), 3)
                            vals = [(ra[r] + ca[c]) % m for r in range(3) for c in range(3)]
                            if not valid_1d_scalar_triples(attr, [(vals[a], vals[b], vals[c]) for a, b, c in row_lines]):
                                if not valid_1d_scalar_triples(attr, [(vals[a], vals[b], vals[c]) for a, b, c in col_lines]):
                                    break
                        for p in range(9):
                            grid9_states[ci][p][ch] = vals[p]
                        # 1D extrapolation trap (assuming constant step from row 2 alone)
                        trap1 = (2 * vals[7] - vals[6]) % m
                        trap2 = (2 * vals[5] - vals[2]) % m
                        hints[ci][ch] = (trap1, trap2)
                    else:
                        v0 = rng.randint(0, m - 1)
                        for p in range(9):
                            grid9_states[ci][p][ch] = v0

        final_states = [[tuple(grid9_states[ci][p]) for p in range(9)] for ci in range(len(specs))]
        # Confirm not 2D_Split (at least one channel needs true 2D parallelogram!)
        is_split = True
        for ci, (_, _, kind) in enumerate(specs):
            st = final_states[ci]
            if not (
                valid_1d_pos_triples(kind, [(st[a][0], st[b][0], st[c][0]) for a, b, c in row_lines])
                or valid_1d_pos_triples(kind, [(st[a][0], st[b][0], st[c][0]) for a, b, c in col_lines])
            ):
                is_split = False
            for ch, attr in enumerate(ATTRS_V2, start=1):
                if not (
                    valid_1d_scalar_triples(attr, [(st[a][ch], st[b][ch], st[c][ch]) for a, b, c in row_lines])
                    or valid_1d_scalar_triples(attr, [(st[a][ch], st[b][ch], st[c][ch]) for a, b, c in col_lines])
                ):
                    is_split = False
        if not is_split:
            return final_states, hints, ("Joint_2D_XOR" if used_xor else "Joint_2D_Modular")


def _sample_random_uniform_panel(rng, cfg, self_rot180=False):
    """Sample a random non-empty uniform-per-component panel; if self_rot180, ensure P == panel_isometry(P, cfg, 'rot180')."""
    specs = COMP_SPECS[cfg]
    if not self_rot180:
        comp_objs = []
        for _, slots, kind in specs:
            if kind == "stroke12":
                s = rng.choice(SPATIAL_CAT[("stroke12", "Rotate_90")])
                st = (s, 0, rng.randint(0, 5), rng.randint(0, 9), 0, 0)
            elif kind in ("grid2", "grid3"):
                s = rng.choice(SPATIAL_CAT[(kind, "Rotate_90")])
                st = (s, rng.randint(0, 4), rng.randint(0, 5), rng.randint(0, 9), rng.choice([1, 2, 3, 5, 6, 7]), rng.randint(0, 1))
            else:
                st = (frozenset([0]), rng.randint(0, 4), rng.randint(0, 5), rng.randint(0, 9), rng.choice([1, 2, 3, 5, 6, 7]), rng.randint(0, 1))
            comp_objs.append(uniform_state_to_objs(st, slots[0]))
        return assemble_panel(comp_objs)

    # Self-symmetric center panel under 180 deg rotation: P(1, 1) == R_180(P(1, 1))!
    # Note: for a chiral single glyph, (ang + 4) % 8 != ang!
    # Wait: how can P(1, 1) == R_180(P(1, 1)) on `center_single` if every glyph is chiral?!
    # AHA!! Let's check that! On `stroke_overlay`, `s | rot180(s)` is 180-symmetric!
    # On `left_right` (slots 14, 15), `up_down` (slots 16, 17), `grid2`, `grid3`, TWO mirror/180-twin objects `(pos, a, ch)` and `(rot180(pos), (a+4)%8, ch)` make P(1,1) == R_180(P(1,1))!
    # What about `center_single` or `in_center_out_center` where slot 0 only holds 1 object?
    # A single chiral object at slot 0 CANNOT satisfy (ang + 4) % 8 == ang!
    raise ValueError("Use Mandala on single-center or pair-180 on multi-slot")


def _sample_self_rot180_panel(rng, cfg):
    """Build a panel P satisfying panel_isometry(P, cfg, 'rot180') == P (for constellations supporting >=2 symmetric slots or stroke12)."""
    if cfg == "stroke_overlay":
        base = rng.choice(SPATIAL_CAT[("stroke12", "Proper")])
        sym_s = base | stroke_set_op(base, "rot180")
        return assemble_panel([uniform_state_to_objs((sym_s, 0, rng.randint(0, 5), rng.randint(0, 9), 0, 0), 22)])
    if cfg in ("distribute_four", "distribute_nine"):
        G = 2 if cfg == "distribute_four" else 3
        base_slot = 1 if G == 2 else 5
        # Pick 1 or 2 non-center cells and pair each with its 180-opposite cell having (ang+4)%8!
        non_center = [i for i in range(G * G) if grid_cell_op(i, G, "rot180") != i]
        c0 = rng.choice(non_center)
        c1 = grid_cell_op(c0, G, "rot180")
        t, s, col, a, ch = rng.randint(0, 4), rng.randint(0, 5), rng.randint(0, 9), rng.randint(0, 7), rng.randint(0, 1)
        o0 = (base_slot + c0, t, s, col, a, ch)
        o1 = (base_slot + c1, t, s, col, (a + 4) % 8, ch)
        return tuple(sorted([o0, o1], key=lambda x: x[0]))
    if cfg in ("left_center_single_right_center_single", "up_center_single_down_center_single"):
        s0 = 14 if cfg.startswith("left") else 16
        s1 = s0 + 1
        t, s, col, a, ch = rng.randint(0, 4), rng.randint(0, 5), rng.randint(0, 9), rng.randint(0, 7), rng.randint(0, 1)
        return ((s0, t, s, col, a, ch), (s1, t, s, col, (a + 4) % 8, ch))
    return None


def _sample_global_symmetry_puzzle(rng, cfg, forced_kind=None):
    """Global 3x3 Gestalt symmetry: Point_Sym_180 (where center supports R180) or Mandala_HV / Mandala_VH (all 8 constellations)."""
    can_point = cfg in (
        "distribute_four", "distribute_nine",
        "left_center_single_right_center_single", "up_center_single_down_center_single",
        "stroke_overlay",
    )
    if forced_kind is not None:
        sub = forced_kind
        if sub == "Point_Sym_180" and not can_point:
            sub = rng.choice(["Mandala_HV", "Mandala_VH"])
    else:
        if can_point and rng.random() < 0.5:
            sub = "Point_Sym_180"
        else:
            sub = "Mandala_HV" if rng.random() < 0.5 else "Mandala_VH"

    specs = COMP_SPECS[cfg]
    if sub == "Point_Sym_180":
        p0 = _sample_random_uniform_panel(rng, cfg)
        p1 = _sample_random_uniform_panel(rng, cfg)
        p2 = _sample_random_uniform_panel(rng, cfg)
        p3 = _sample_random_uniform_panel(rng, cfg)
        p4 = _sample_self_rot180_panel(rng, cfg)
        grid9 = [
            p0, p1, p2,
            p3, p4, panel_isometry(p3, cfg, "rot180"),
            panel_isometry(p2, cfg, "rot180"), panel_isometry(p1, cfg, "rot180"), panel_isometry(p0, cfg, "rot180"),
        ]
        # Trap: unrotated copy of p0 or flip_h(p0) instead of rot180(p0)!
        trap_pan = panel_isometry(p0, cfg, "flip_h")
    else:
        col_op = "flip_h" if sub == "Mandala_HV" else "flip_v"
        row_op = "flip_v" if sub == "Mandala_HV" else "flip_h"
        p00 = _sample_random_uniform_panel(rng, cfg)
        p01 = _sample_random_uniform_panel(rng, cfg)
        p10 = _sample_random_uniform_panel(rng, cfg)
        p11 = _sample_random_uniform_panel(rng, cfg)
        p02 = panel_isometry(p00, cfg, col_op)
        p12 = panel_isometry(p10, cfg, col_op)
        p20 = panel_isometry(p00, cfg, row_op)
        p21 = panel_isometry(p01, cfg, row_op)
        p22 = panel_isometry(p20, cfg, col_op)  # == panel_isometry(p02, cfg, row_op) == rot180(p00)
        grid9 = [p00, p01, p02, p10, p11, p12, p20, p21, p22]
        # Trap: forgetting one mirror (e.g. p20 or p02 or rot90_cw(p00))
        trap_pan = p20

    ans_states = [comp_to_uniform_state(extract_comp_objs(grid9[8], s[1]), s[1][0]) for s in specs]
    hints = {}
    for ci, (_, slots, _) in enumerate(specs):
        st_t = comp_to_uniform_state(extract_comp_objs(trap_pan, slots), slots[0])
        hints[ci] = {ch: (st_t[ch],) for ch in range(6) if st_t and st_t[ch] != ans_states[ci][ch]}
    return grid9, ans_states, hints, sub


def _sample_multi_actor_puzzle(rng, cfg, d_sub):
    """2-3 heterogeneous moving actors with context-demonstrated collision law (Collide_Occlude, Collide_XOR, Collide_Merge)."""
    specs = COMP_SPECS[cfg]
    n_comp = len(specs)
    grid_ci = 1 if n_comp == 2 else 0
    G = 2 if specs[grid_ci][2] == "grid2" else 3
    base_slot = specs[grid_ci][1][0]
    K = 2 if G == 2 else rng.choice([2, 3])
    law = rng.choice(["Collide_Occlude", "Collide_XOR", "Collide_Merge"])
    lines = LINES_1D[d_sub]
    motions_pool = ACTOR_MOTIONS[G]

    for _ in range(200):
        # Pick distinct kinematic rule per actor role (at least 2 actors moving differently so collisions happen & separate!)
        m_chosen = [rng.choice(motions_pool) for _ in range(K)]
        if len(set(m_chosen)) < 2:
            continue
        da_chosen = [rng.choice([0, 1, 2, -1, -2]) for _ in range(K)]

        # Sample 3 lines of K actors each:
        # - Strict priority order: well-separated colors (e.g. dark 7..9, mid 3..5, light 0..2), distinct types!
        # - At t=0 of EVERY line, all K actors occupy DISTINCT cells (observable identities & initial positions!)
        # - Across L0 and L1 (context lines), at least ONE collision occurs where Occlude, XOR, and Merge ALL produce
        #   PAIRWISE DISTINCT panels (so the context unambiguously identifies `law`!)
        line_panels = []
        disambiguated_in_ctx = False
        ans_actors_t2 = None
        ans_actors_t1 = None
        ok_lines = True

        for li in range(3):
            types = rng.sample(range(5), K)
            sizes = [rng.randint(1, 5) for _ in range(K)]
            if K == 2:
                cols = [rng.randint(6, 9), rng.randint(0, 3)]
            else:
                cols = [rng.randint(7, 9), rng.randint(3, 5), rng.randint(0, 2)]

            # Search initial positions at t=0 for this line
            found_line = False
            all_cells = list(range(G * G))
            for _ in range(40):
                pos0 = rng.sample(all_cells, K)
                acts0 = [
                    (pos0[k], types[k], sizes[k], cols[k], rng.randint(0, 7), rng.randint(0, 1))
                    for k in range(K)
                ]
                acts1 = [step_actor(acts0[k], G, m_chosen[k], da_chosen[k]) for k in range(K)]
                acts2 = [step_actor(acts1[k], G, m_chosen[k], da_chosen[k]) for k in range(K)]

                # For li in (0, 1), try to get a disambiguating collision on at least one context line
                coll1 = len({a[0] for a in acts1}) < K
                coll2 = len({a[0] for a in acts2}) < K
                if li == 0 and not (coll1 or coll2):
                    continue
                p0 = render_actors_step(acts0, base_slot, law)
                p1 = render_actors_step(acts1, base_slot, law)
                p2 = render_actors_step(acts2, base_slot, law)
                # Keep answer panel (li == 2, step 2) non-empty so all 8 hypercube candidates are non-empty & crisp!
                if li == 2 and len(p2) == 0:
                    continue
                if li < 2:
                    # Check if this context line disambiguates `law` from the other two collision laws
                    outs_by_law = set()
                    for lw in ("Collide_Occlude", "Collide_XOR", "Collide_Merge"):
                        outs_by_law.add((
                            render_actors_step(acts1, base_slot, lw),
                            render_actors_step(acts2, base_slot, lw),
                        ))
                    if len(outs_by_law) == 3:
                        disambiguated_in_ctx = True
                line_panels.append((p0, p1, p2))
                if li == 2:
                    ans_actors_t1 = acts1
                    ans_actors_t2 = acts2
                found_line = True
                break
            if not found_line:
                ok_lines = False
                break

        if not ok_lines or not disambiguated_in_ctx:
            continue

        # If n_comp == 2 (in_distribute_four_out_center_single), give comp 0 (outer frame) a clean 1D rule along d_sub
        comp0_objs = [() for _ in range(9)]
        if n_comp == 2:
            t_tr = sample_1d_scalar_triples(rng, "Type", rng.choice(["Constant", "Distribute_Three"]))
            s_tr = sample_1d_scalar_triples(rng, "Size", "Constant")
            c_tr = sample_1d_scalar_triples(rng, "Color", rng.choice(["Constant", "Progression"]))
            a_tr = sample_1d_scalar_triples(rng, "Angle", rng.choice(["Constant", "Angle_Step"]))
            ch_tr = sample_1d_scalar_triples(rng, "Chirality", "Constant")
            for li, (pa, pb, pc) in enumerate(lines):
                for si, p in enumerate((pa, pb, pc)):
                    st0 = (frozenset([0]), t_tr[li][si], s_tr[li][si], c_tr[li][si], a_tr[li][si], ch_tr[li][si])
                    comp0_objs[p] = uniform_state_to_objs(st0, specs[0][1][0])

        grid9 = [None] * 9
        for li, (pa, pb, pc) in enumerate(lines):
            for si, p in enumerate((pa, pb, pc)):
                if n_comp == 2:
                    grid9[p] = assemble_panel([comp0_objs[p], line_panels[li][si]])
                else:
                    grid9[p] = line_panels[li][si]

        # Build exact 2^3 = 8 near-miss hypercube on the answer panel grid9[8]!
        # Axis 0: Spatial / collision near-miss on grid_ci (wrong collision law or wrong motion direction for actor 0, non-empty & != true!)
        ans_grid_true = line_panels[2][2]
        trap_grids = []
        for lw in ("Collide_Occlude", "Collide_XOR", "Collide_Merge"):
            if lw != law:
                cand_g = render_actors_step(ans_actors_t2, base_slot, lw)
                if len(cand_g) > 0 and cand_g != ans_grid_true:
                    trap_grids.append(cand_g)
        for wrong_m in motions_pool:
            if wrong_m != m_chosen[0]:
                alt_a2 = [step_actor(ans_actors_t1[0], G, wrong_m, da_chosen[0])] + list(ans_actors_t2[1:])
                cand_g = render_actors_step(alt_a2, base_slot, law)
                if len(cand_g) > 0 and cand_g != ans_grid_true:
                    trap_grids.append(cand_g)
        if not trap_grids:
            continue
        same_len_traps = [g for g in trap_grids if len(g) == len(ans_grid_true)]
        ans_grid_alt = rng.choice(same_len_traps if same_len_traps else trap_grids)

        # Axis 1: Bijective orientation near-miss on grid_ci objects (flip chirality or +180 deg angle)
        ori_mode = rng.choice(["flip_chir", "rot180", "rot90_ccw"])

        def _mod_ori(objs):
            res = []
            for (p, t, s, c, a, ch) in objs:
                if ori_mode == "flip_chir":
                    res.append((p, t, s, c, a, 1 - ch))
                elif ori_mode == "rot180":
                    res.append((p, t, s, c, (a + 4) % 8, ch))
                else:
                    res.append((p, t, s, c, (a - 2) % 8, ch))
            return tuple(res)

        # Axis 2: Bijective Type swap/shift on grid_ci objects (swap actor0 & actor1 types, shift others)
        t_a0, t_a1 = ans_actors_t2[0][1], ans_actors_t2[1][1]

        def _mod_type(objs):
            res = []
            for (p, t, s, c, a, ch) in objs:
                if t == t_a0 and t_a0 != t_a1:
                    nt = t_a1
                elif t == t_a1 and t_a0 != t_a1:
                    nt = t_a0
                else:
                    nt = (t + 1) % 5
                res.append((p, nt, s, c, a, ch))
            return tuple(res)

        bits_list = [(b0, b1, b2) for b0 in (0, 1) for b1 in (0, 1) for b2 in (0, 1)]
        rng.shuffle(bits_list)
        y = bits_list.index((0, 0, 0))
        cands = []
        for (b0, b1, b2) in bits_list:
            g_objs = ans_grid_alt if b0 == 1 else ans_grid_true
            if b1 == 1:
                g_objs = _mod_ori(g_objs)
            if b2 == 1:
                g_objs = _mod_type(g_objs)
            if n_comp == 2:
                cands.append(assemble_panel([comp0_objs[8], g_objs]))
            else:
                cands.append(g_objs)
        if len(set(cands)) == 8:
            return grid9[:8] + cands, y, law
    return None


def _sample_coupled_puzzle(rng, cfg, d_sub):
    """Non-factorizable cross-attribute or cross-component conditional / twist-swap puzzle along `d_sub`."""
    specs = COMP_SPECS[cfg]
    n_comp = len(specs)
    lines = LINES_1D[d_sub]

    applicable = ["Color_Steers_Angle", "Type_Couples_Size"]
    if cfg in ("distribute_four", "distribute_nine", "in_distribute_four_out_center_single"):
        applicable.append("Chirality_Steers_Motion")
    if n_comp == 2:
        applicable.append("Comp0_Switches_Comp1")
    if cfg in (
        "left_center_single_right_center_single",
        "up_center_single_down_center_single",
        "in_center_single_out_center_single",
    ):
        applicable.append("Twist_Swap")

    sub = rng.choice(applicable)
    grid9_states = [[None] * 9 for _ in specs]
    hints = {ci: {} for ci in range(n_comp)}

    if sub == "Twist_Swap":
        # Non-commuting cross-component exchange: comp0_{t+1} = rot90_cw(comp1_t), comp1_{t+1} = flip_h(comp0_t)
        for li, (pa, pb, pc) in enumerate(lines):
            t0, t1 = rng.sample(range(5), 2)
            s0, s1 = rng.sample(range(6), 2)
            c0, c1 = rng.sample(range(10), 2)
            a0, a1 = rng.sample([1, 2, 3, 5, 6, 7], 2)
            ch0, ch1 = rng.randint(0, 1), rng.randint(0, 1)
            u0_a = (frozenset([0]), t0, s0, c0, a0, ch0)
            u1_a = (frozenset([0]), t1, s1, c1, a1, ch1)
            na0_b, nch0_b = orient_op(u1_a[4], u1_a[5], "rot90_cw")
            na1_b, nch1_b = orient_op(u0_a[4], u0_a[5], "flip_h")
            u0_b = (frozenset([0]), u1_a[1], u1_a[2], u1_a[3], na0_b, nch0_b)
            u1_b = (frozenset([0]), u0_a[1], u0_a[2], u0_a[3], na1_b, nch1_b)
            na0_c, nch0_c = orient_op(u1_b[4], u1_b[5], "rot90_cw")
            na1_c, nch1_c = orient_op(u0_b[4], u0_b[5], "flip_h")
            u0_c = (frozenset([0]), u1_b[1], u1_b[2], u1_b[3], na0_c, nch0_c)
            u1_c = (frozenset([0]), u0_b[1], u0_b[2], u0_b[3], na1_c, nch1_c)
            grid9_states[0][pa], grid9_states[0][pb], grid9_states[0][pc] = u0_a, u0_b, u0_c
            grid9_states[1][pa], grid9_states[1][pb], grid9_states[1][pc] = u1_a, u1_b, u1_c
            if li == 2:
                # Near-miss traps: commuting order flip_h(rot90_cw(u0_a)) instead of rot90_cw(flip_h(u0_a)), or un-swapped!
                wrong_a0, wrong_ch0 = orient_op(na0_b, nch0_b, "rot90_cw")
                hints[0][4] = (wrong_a0, (u0_c[4] + 4) % 8)
                hints[0][5] = (1 - u0_c[5],)
                hints[1][1] = (u0_c[1],)
        return grid9_states, hints, sub

    # Initialize standard 1D baseline on all components first, then overwrite coupled channel!
    for ci, (_, _, kind) in enumerate(specs):
        pos_rule = "Constant" if kind == "single" else rng.choice(["Constant", "Rotate_90", "Flip_H"])
        pos_tr = sample_1d_pos_triples(rng, kind, pos_rule)
        t_tr = sample_1d_scalar_triples(rng, "Type", rng.choice(["Constant", "Distribute_Three", "Progression"]))
        s_tr = sample_1d_scalar_triples(rng, "Size", rng.choice(["Constant", "Progression"]))
        c_tr = sample_1d_scalar_triples(rng, "Color", rng.choice(["Constant", "Progression", "Distribute_Three"]))
        a_tr = sample_1d_scalar_triples(rng, "Angle", rng.choice(["Constant", "Angle_Step"]))
        ch_tr = sample_1d_scalar_triples(rng, "Chirality", rng.choice(["Constant", "Flip_Step", "Chirality_XOR"]))
        for li, (pa, pb, pc) in enumerate(lines):
            for si, p in enumerate((pa, pb, pc)):
                grid9_states[ci][p] = [
                    pos_tr[li][si], t_tr[li][si], s_tr[li][si],
                    c_tr[li][si], a_tr[li][si], ch_tr[li][si],
                ]

    if sub == "Color_Steers_Angle":
        # Distribute_Three across Light (0..2), Mid (4..5), Dark (7..9) so step changes between t=0->1 and t=1->2!
        c_vals = [rng.choice([0, 1, 2]), rng.choice([4, 5]), rng.choice([7, 8, 9])]
        perms = [(0, 1, 2), (1, 2, 0), (2, 0, 1)] if rng.random() < 0.5 else [(0, 2, 1), (2, 1, 0), (1, 0, 2)]
        for li, (pa, pb, pc) in enumerate(lines):
            c0, c1, c2 = [c_vals[j] for j in perms[li]]
            a0 = rng.randint(0, 7)
            a1 = (a0 + _color_band_step(c0)) % 8
            a2 = (a1 + _color_band_step(c1)) % 8
            grid9_states[0][pa][3], grid9_states[0][pb][3], grid9_states[0][pc][3] = c0, c1, c2
            grid9_states[0][pa][4], grid9_states[0][pb][4], grid9_states[0][pc][4] = a0, a1, a2
            if li == 2:
                # Trap: naive 1D extrapolation (2*a1 - a0) % 8 ignoring Color!
                hints[0][4] = ((2 * a1 - a0) % 8,)
                hints[0][3] = (c1,)

    elif sub == "Type_Couples_Size":
        t_tr = sample_1d_scalar_triples(rng, "Type", "Distribute_Three")
        for li, (pa, pb, pc) in enumerate(lines):
            t0, t1, t2 = t_tr[li]
            s0 = rng.randint(0, 5)
            s1 = (s0 + t0 + 1) % 6
            s2 = (s1 + t1 + 1) % 6
            grid9_states[0][pa][1], grid9_states[0][pb][1], grid9_states[0][pc][1] = t0, t1, t2
            grid9_states[0][pa][2], grid9_states[0][pb][2], grid9_states[0][pc][2] = s0, s1, s2
            if li == 2:
                hints[0][2] = ((2 * s1 - s0) % 6,)
                hints[0][1] = (t1,)

    elif sub == "Chirality_Steers_Motion":
        grid_ci = 1 if (n_comp == 2 and specs[1][2] in ("grid2", "grid3")) else 0
        kind = specs[grid_ci][2]
        G = 2 if kind == "grid2" else 3
        cw_op = "rot90_cw" if G == 2 else "ring_cw"
        ccw_op = "rot90_ccw" if G == 2 else "ring_ccw"
        ch_tr = sample_1d_scalar_triples(rng, "Chirality", "Chirality_XOR")
        pool_key = "Rotate_90" if G == 2 else "Slow_CW"
        s0_picks = rng.sample(SPATIAL_CAT[(kind, pool_key)], 3)
        for li, (pa, pb, pc) in enumerate(lines):
            ch0, ch1, ch2 = ch_tr[li]
            s0 = s0_picks[li]
            s1 = grid_set_op(s0, G, cw_op if ch0 == 0 else ccw_op)
            s2 = grid_set_op(s1, G, cw_op if ch1 == 0 else ccw_op)
            grid9_states[grid_ci][pa][5], grid9_states[grid_ci][pb][5], grid9_states[grid_ci][pc][5] = ch0, ch1, ch2
            grid9_states[grid_ci][pa][0], grid9_states[grid_ci][pb][0], grid9_states[grid_ci][pc][0] = s0, s1, s2
            if li == 2:
                # Trap: continuing ch0's motion direction instead of reading ch1!
                wrong_s2 = grid_set_op(s1, G, cw_op if ch1 == 1 else ccw_op)
                hints[grid_ci][0] = (wrong_s2,)
                hints[grid_ci][5] = (1 - ch2,)

    elif sub == "Comp0_Switches_Comp1":
        # Comp 0 Color alternates/distributes across <5 (light) and >=5 (dark) so step 0->1 and step 1->2 differ!
        c_vals = [rng.randint(0, 3), rng.randint(6, 9), rng.choice([1, 2, 7, 8])]
        if (c_vals[0] < 5) == (c_vals[1] < 5) == (c_vals[2] < 5):
            c_vals[2] = 8 if c_vals[0] < 5 else 1
        while len(set(c_vals)) < 3:
            c_vals = [rng.randint(0, 3), rng.randint(6, 9), rng.choice([0, 1, 2, 3, 6, 7, 8, 9])]
        perms = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
        kind1 = specs[1][2]
        for li, (pa, pb, pc) in enumerate(lines):
            c0, c1, c2 = [c_vals[j] for j in perms[li]]
            grid9_states[0][pa][3], grid9_states[0][pb][3], grid9_states[0][pc][3] = c0, c1, c2
            if kind1 == "grid2":
                s0 = rng.choice(SPATIAL_CAT[("grid2", "Rot90_FlipH")])
                s1 = grid_set_op(s0, 2, "rot90_cw" if c0 < 5 else "flip_h")
                s2 = grid_set_op(s1, 2, "rot90_cw" if c1 < 5 else "flip_h")
                grid9_states[1][pa][0], grid9_states[1][pb][0], grid9_states[1][pc][0] = s0, s1, s2
                if li == 2:
                    wrong_s2 = grid_set_op(s1, 2, "flip_h" if c1 < 5 else "rot90_cw")
                    hints[1][0] = (wrong_s2,)
            else:
                a0 = rng.randint(0, 7)
                a1 = (a0 + (2 if c0 < 5 else -2)) % 8
                a2 = (a1 + (2 if c1 < 5 else -2)) % 8
                grid9_states[1][pa][4], grid9_states[1][pb][4], grid9_states[1][pc][4] = a0, a1, a2
                if li == 2:
                    hints[1][4] = ((a1 + (-2 if c1 < 5 else 2)) % 8,)

    final_states = [[tuple(grid9_states[ci][p]) for p in range(9)] for ci in range(n_comp)]
    return final_states, hints, sub


def _sample_boolean_overlay_puzzle(rng, cfg, d_sub):
    """Part-whole boolean superposition (OR, AND, XOR) on `stroke_overlay` or 2D spatial grids."""
    specs = COMP_SPECS[cfg]
    lines = LINES_1D[d_sub]
    sub = rng.choice(["Stroke_OR", "Stroke_AND", "Stroke_XOR"])
    grid9_states = [[None] * 9 for _ in specs]
    hints = {ci: {} for ci in range(len(specs))}

    for ci, (_, _, kind) in enumerate(specs):
        if kind == "stroke12":
            pos_tr = sample_1d_pos_triples(rng, "stroke12", sub)
            sz_tr = sample_1d_scalar_triples(rng, "Size", rng.choice(["Constant", "Progression", "Distribute_Three"]))
            col_tr = sample_1d_scalar_triples(rng, "Color", rng.choice(["Constant", "Progression", "Distribute_Three"]))
            for li, (pa, pb, pc) in enumerate(lines):
                for si, p in enumerate((pa, pb, pc)):
                    grid9_states[ci][p] = (pos_tr[li][si], 0, sz_tr[li][si], col_tr[li][si], 0, 0)
            s0, s1, _ = pos_tr[2]
            # Trap: the OTHER boolean operators on (s0, s1)!
            hints[ci][0] = (s0 | s1, s0 ^ s1, s0 & s1)
            hints[ci][2] = (sz_tr[2][1],)
            hints[ci][3] = (col_tr[2][1],)
        elif kind in ("grid2", "grid3"):
            rule_map = {"Stroke_OR": "Set_OR", "Stroke_AND": "Set_AND", "Stroke_XOR": "Set_XOR"}[sub]
            pos_tr = sample_1d_pos_triples(rng, kind, rule_map)
            t_tr = sample_1d_scalar_triples(rng, "Type", rng.choice(["Constant", "Distribute_Three"]))
            s_tr = sample_1d_scalar_triples(rng, "Size", "Constant")
            c_tr = sample_1d_scalar_triples(rng, "Color", rng.choice(["Constant", "Progression"]))
            a_tr = sample_1d_scalar_triples(rng, "Angle", rng.choice(["Constant", "Angle_Step"]))
            ch_tr = sample_1d_scalar_triples(rng, "Chirality", "Constant")
            for li, (pa, pb, pc) in enumerate(lines):
                for si, p in enumerate((pa, pb, pc)):
                    grid9_states[ci][p] = (
                        pos_tr[li][si], t_tr[li][si], s_tr[li][si],
                        c_tr[li][si], a_tr[li][si], ch_tr[li][si],
                    )
            s0, s1, _ = pos_tr[2]
            hints[ci][0] = (s0 | s1, s0 ^ s1, s0 & s1)
        else:
            t_tr = sample_1d_scalar_triples(rng, "Type", rng.choice(["Constant", "Distribute_Three"]))
            s_tr = sample_1d_scalar_triples(rng, "Size", "Constant")
            c_tr = sample_1d_scalar_triples(rng, "Color", rng.choice(["Constant", "Progression"]))
            a_tr = sample_1d_scalar_triples(rng, "Angle", rng.choice(["Constant", "Angle_Step"]))
            ch_tr = sample_1d_scalar_triples(rng, "Chirality", "Constant")
            for li, (pa, pb, pc) in enumerate(lines):
                for si, p in enumerate((pa, pb, pc)):
                    grid9_states[ci][p] = (
                        frozenset([0]), t_tr[li][si], s_tr[li][si],
                        c_tr[li][si], a_tr[li][si], ch_tr[li][si],
                    )
    return grid9_states, hints, sub


def transpose_puzzle(panels):
    """Outer 3x3 matrix transpose on the 8 context panels: cell (r, c) <-> (c, r); candidates unchanged."""
    tp_map = (0, 3, 6, 1, 4, 7, 2, 5)
    return [panels[tp_map[i]] for i in range(8)] + list(panels[8:])


def applicable_regimes_for_cfg(cfg):
    if cfg == "stroke_overlay":
        return [
            "Stroke_Boolean_Overlay",
            "Stroke_Boolean_Overlay",
            "Single_Axis_2D",
            "Row_Col_2D_Split",
            "Row_Col_2D_Joint",
            "Global_Symmetry",
        ]
    if cfg in ("distribute_four", "distribute_nine", "in_distribute_four_out_center_single"):
        return [
            "Single_Axis_2D",
            "Row_Col_2D_Split",
            "Row_Col_2D_Joint",
            "Global_Symmetry",
            "Multi_Actor_Tracking",
            "Coupled_Conditional",
            "Stroke_Boolean_Overlay",
        ]
    return [
        "Single_Axis_2D",
        "Row_Col_2D_Split",
        "Row_Col_2D_Joint",
        "Global_Symmetry",
        "Coupled_Conditional",
    ]


def generate_one_puzzle_v2(rng, cfg, forced_regime=None, forced_dir_sub=None):
    """Generate and blind-oracle verify one I-RAVEN-IQ-v2 puzzle (unique answer y + outer transpose equivariant)."""
    specs = COMP_SPECS[cfg]
    reg_pool = applicable_regimes_for_cfg(cfg)
    regime = forced_regime if (forced_regime in reg_pool) else rng.choice(reg_pool)

    while True:
        if regime in ("Single_Axis_2D", "Multi_Actor_Tracking", "Coupled_Conditional", "Stroke_Boolean_Overlay"):
            if forced_dir_sub in DIR_1D_SUBS:
                d_sub = forced_dir_sub
            else:
                d_sub = rng.choice(["row", "row", "col", "col", "diag", "diag", "antidiag_dl", "antidiag_ur"])
        elif regime in ("Row_Col_2D_Split", "Row_Col_2D_Joint"):
            d_sub = "2d_row_col"
        else:
            d_sub = "global_point"

        if regime == "Multi_Actor_Tracking":
            res = _sample_multi_actor_puzzle(rng, cfg, d_sub)
            if res is None:
                continue
            panels, y, sub = res
        else:
            if regime == "Global_Symmetry":
                forced_g = None
                if forced_dir_sub == "global_hv":
                    forced_g = "Mandala_HV"
                elif forced_dir_sub == "global_vh":
                    forced_g = "Mandala_VH"
                elif forced_dir_sub == "global_point":
                    forced_g = "Point_Sym_180"
                grid9, ans_states, hints, sub = _sample_global_symmetry_puzzle(rng, cfg, forced_kind=forced_g)
                d_sub = {
                    "Point_Sym_180": "global_point",
                    "Mandala_HV": "global_hv",
                    "Mandala_VH": "global_vh",
                }[sub]
                ctx_panels = grid9[:8]
            else:
                if regime == "Single_Axis_2D":
                    grid9_states, hints, sub = _sample_single_axis_puzzle(rng, cfg, d_sub)
                elif regime == "Row_Col_2D_Split":
                    grid9_states, hints, sub = _sample_2d_split_puzzle(rng, cfg)
                elif regime == "Row_Col_2D_Joint":
                    grid9_states, hints, sub = _sample_2d_joint_puzzle(rng, cfg)
                elif regime == "Coupled_Conditional":
                    grid9_states, hints, sub = _sample_coupled_puzzle(rng, cfg, d_sub)
                elif regime == "Stroke_Boolean_Overlay":
                    grid9_states, hints, sub = _sample_boolean_overlay_puzzle(rng, cfg, d_sub)
                else:
                    raise ValueError(regime)
                ctx_panels = [
                    assemble_panel([uniform_state_to_objs(grid9_states[ci][p], specs[ci][1][0]) for ci in range(len(specs))])
                    for p in range(8)
                ]
                ans_states = [grid9_states[ci][8] for ci in range(len(specs))]

            cands, y = build_uniform_hypercube(rng, cfg, ans_states, hints)
            if len(set(cands)) != 8:
                continue
            panels = ctx_panels + cands

        # 1. Blind Oracle verification: ONLY candidate y may satisfy ANY valid regime across the entire rule universe!
        cand_regimes = oracle_solve_v2(panels, cfg)
        valid_cands = [c for c in range(8) if len(cand_regimes[c]) > 0]
        if valid_cands != [y]:
            continue
        # Ensure intended regime did not accidentally degenerate into a simpler regime (except Stroke_Boolean_Overlay which is 1D boolean)
        if regime in ("Row_Col_2D_Split", "Row_Col_2D_Joint", "Global_Symmetry", "Multi_Actor_Tracking", "Coupled_Conditional"):
            if regime not in cand_regimes[y]:
                continue
            if "Single_Axis_2D" in cand_regimes[y]:
                continue

        # 2. Outer 3x3 matrix transpose verification: transposed puzzle must STILL solve uniquely to y!
        tp_regimes = oracle_solve_v2(transpose_puzzle(panels), cfg)
        tp_valid = [c for c in range(8) if len(tp_regimes[c]) > 0]
        if tp_valid != [y]:
            continue

        d_main = SUB_TO_MAIN[d_sub]
        meta_rec = {
            "regime": REGIMES.index(regime),
            "subrule": SUBRULES.index(sub),
            "dir": DIR_NAMES.index(d_main),
            "dir_sub": DIR_SUB_NAMES.index(d_sub),
        }
        return panels, y, cfg, meta_rec


def context_key_v2(panels):
    return tuple(panels[:8])


def mode_heuristic_v2(cands):
    """Extended 6-attribute candidate-only mode shortcut check (pos, type, size, color, angle, chirality, count)."""
    def views(p):
        return (
            tuple(o[0] for o in p),
            tuple(sorted(o[1] for o in p)),
            tuple(sorted(o[2] for o in p)),
            tuple(sorted(o[3] for o in p)),
            tuple(sorted(o[4] for o in p)),
            tuple(sorted(o[5] for o in p)),
            len(p),
        )
    V = [views(c) for c in cands]
    score = [sum(V[i][a] == V[j][a] for j in range(8) if j != i for a in range(7)) for i in range(8)]
    mx = max(score)
    return [i for i in range(8) if score[i] == mx]


def run_self_test(n_per_cfg=48, seed=20261223):
    t0 = time.time()
    rng = random.Random(seed)
    seen_ctx = set()
    reg_counts = collections.Counter()
    sub_counts = collections.Counter()
    dir_counts = collections.Counter()
    shortcut_hits = 0.0
    legacy4_hits = 0.0
    transpose_ok = 0
    total = 0

    for cfg in CONSTELLATIONS:
        reg_pool = sorted(set(applicable_regimes_for_cfg(cfg)), key=REGIMES.index)
        for i in range(n_per_cfg):
            reg = reg_pool[i % len(reg_pool)]
            d_sub = ["row", "row", "col", "col", "diag", "diag", "antidiag_dl", "antidiag_ur"][i % 8]
            if reg == "Global_Symmetry":
                d_sub = ["global_point", "global_point", "global_hv", "global_vh"][i % 4]
            panels, y, _, m = generate_one_puzzle_v2(rng, cfg, forced_regime=reg, forced_dir_sub=d_sub)
            ck = context_key_v2(panels)
            if ck in seen_ctx:
                continue
            seen_ctx.add(ck)
            total += 1
            reg_counts[REGIMES[m["regime"]]] += 1
            sub_counts[SUBRULES[m["subrule"]]] += 1
            dir_counts[DIR_NAMES[m["dir"]]] += 1

            # 1. Full 6-attribute candidate-only mode shortcut check
            top = mode_heuristic_v2(panels[8:])
            shortcut_hits += (1.0 / len(top)) if y in top else 0.0

            # 2. Legacy 4-column (pos, type, size, color) mode shortcut check
            def views4(p):
                return (
                    tuple(o[0] for o in p),
                    tuple(sorted(o[1] for o in p)),
                    tuple(sorted(o[2] for o in p)),
                    tuple(sorted(o[3] for o in p)),
                    len(p),
                )
            V4 = [views4(c) for c in panels[8:]]
            sc4 = [sum(V4[i][a] == V4[j][a] for j in range(8) if j != i for a in range(5)) for i in range(8)]
            mx4 = max(sc4)
            top4 = [i for i in range(8) if sc4[i] == mx4]
            legacy4_hits += (1.0 / len(top4)) if y in top4 else 0.0

            # 3. Blind oracle on outer-transposed puzzle
            tp_res = oracle_solve_v2(transpose_puzzle(panels), cfg)
            tp_valid = [c for c in range(8) if len(tp_res[c]) > 0]
            if tp_valid == [y]:
                transpose_ok += 1

    dt = time.time() - t0
    print(f"I-RAVEN-IQ-v2 self-test generated & verified {total} puzzles across {len(CONSTELLATIONS)} constellations in {dt:.2f}s")
    print(f"  Blind Oracle unique solvability : 100.0% ({total}/{total})")
    print(f"  Outer transpose equivariance    : {100.0 * transpose_ok / total:.1f}% ({transpose_ok}/{total})")
    print(f"  Candidate-only shortcut (6-attr): {100.0 * shortcut_hits / total:.2f}% (chance = 12.50%)")
    print(f"  Candidate-only shortcut (4-attr): {100.0 * legacy4_hits / total:.2f}% (chance = 12.50%)")
    print(f"  Regimes                         : {dict(reg_counts)}")
    print(f"  Directions                      : {dict(dir_counts)}")
    print(f"  Subrules ({len(sub_counts):2d} active)            : {dict(sub_counts)}")
    assert transpose_ok == total, "Outer transpose equivariance failed!"
    assert abs(100.0 * shortcut_hits / total - 12.5) < 3.0, "6-attr candidate shortcut bias!"
    assert abs(100.0 * legacy4_hits / total - 12.5) < 3.0, "4-attr candidate shortcut bias!"


def _comp_of_v2(cfg, pos):
    for ci, slots, _ in COMP_SPECS[cfg]:
        if pos in slots:
            return ci
    return 0


def _facet_target_v2(objs, therm=10, n_pos=N_POS):
    """Extended 6-attribute facet target vector [6*therm + n_pos] = [type, size, color, angle, chirality, count, occ]."""
    import numpy as np
    out = np.zeros(6 * therm + n_pos, dtype=np.float64)
    if not objs:
        return out
    cnt = len(objs)
    for col_i, blk in ((1, 0), (2, 1), (3, 2), (4, 3), (5, 4)):
        acc = np.zeros(therm, dtype=np.float64)
        for o in objs:
            v = int(o[col_i])
            if v > 0:
                acc[:min(v, therm)] += 1.0
        out[blk * therm:(blk + 1) * therm] = acc / float(cnt)
    out[5 * therm:5 * therm + min(cnt, therm)] = 1.0
    for o in objs:
        out[6 * therm + int(o[0])] = 1.0
    return out


def _gen_cfg_batch(args):
    cfg, n_need, seed_i = args
    rng_local = random.Random(seed_i)
    reg_pool = applicable_regimes_for_cfg(cfg)
    out = []
    local_seen = set()
    got = 0
    while got < n_need:
        reg = reg_pool[got % len(reg_pool)]
        cycle = (got // len(reg_pool))
        if reg == "Global_Symmetry":
            d_sub = ["global_point", "global_point", "global_hv", "global_vh"][cycle % 4]
        else:
            d_sub = ["row", "row", "col", "col", "diag", "diag", "antidiag_dl", "antidiag_ur"][cycle % 8]
        panels, y, _, m = generate_one_puzzle_v2(rng_local, cfg, forced_regime=reg, forced_dir_sub=d_sub)
        ck = context_key_v2(panels)
        if ck in local_seen:
            continue
        local_seen.add(ck)
        out.append((panels, y, cfg, m))
        got += 1
    return out


def write_dataset(out_dir, n_train=3000, n_sel=300, n_unseen=1000, n_test=1000, seed=20261223, workers=8):
    """Generate full I-RAVEN-IQ-v2 splits across all 8 constellations and write iraven_iq_v2.npz + iraven_iq_v2_test.npz."""
    import numpy as np
    from multiprocessing import Pool

    os.makedirs(out_dir, exist_ok=True)
    seen_ctx = set()
    counts = {"train": n_train, "sel": n_sel, "unseen": n_unseen, "test": n_test}
    splits = {s: [] for s in counts}
    metas = {s: [] for s in counts}

    t0 = time.time()
    # Generate ~2% extra buffer per (split, cfg) in parallel workers, then deduplicate globally across all splits!
    tasks = []
    split_order = ("train", "sel", "unseen", "test")
    task_idx = 0
    for s in split_order:
        n_per = counts[s]
        n_buf = n_per + max(16, n_per // 40)
        for cfg in CONSTELLATIONS:
            tasks.append((s, cfg, n_per, (cfg, n_buf, seed + 10007 * task_idx)))
            task_idx += 1

    with Pool(workers) as pool:
        raw_batches = pool.map(_gen_cfg_batch, [t[3] for t in tasks])

    for (s, cfg, n_per, _), batch in zip(tasks, raw_batches):
        got = 0
        for (panels, y, c_name, m) in batch:
            ck = context_key_v2(panels)
            if ck in seen_ctx:
                continue
            seen_ctx.add(ck)
            splits[s].append((panels, y, c_name))
            metas[s].append(m)
            got += 1
            if got == n_per:
                break
        if got < n_per:
            rng_extra = random.Random(seed + 999983 + len(seen_ctx))
            reg_pool = applicable_regimes_for_cfg(cfg)
            while got < n_per:
                reg = reg_pool[got % len(reg_pool)]
                d_sub = "global_point" if reg == "Global_Symmetry" else DIR_1D_SUBS[got % 5]
                panels, y, _, m = generate_one_puzzle_v2(rng_extra, cfg, forced_regime=reg, forced_dir_sub=d_sub)
                ck = context_key_v2(panels)
                if ck in seen_ctx:
                    continue
                seen_ctx.add(ck)
                splits[s].append((panels, y, cfg))
                metas[s].append(m)
                got += 1

    for s in split_order:
        print(
            f"Generated split {s:6s}: {len(splits[s]):6d} puzzles ({counts[s]}/constellation) in {time.time() - t0:.1f}s",
            flush=True,
        )

    N_CHECK = 24
    THERM = 10

    def to_arrays(data, m_list):
        maxobj = max(len(p) for panels, _, _ in data for p in panels)
        n, P = len(data), 16
        vals = np.full((n, P, maxobj, 6), -1, dtype=np.int16)
        comp = np.full((n, P, maxobj), -1, dtype=np.int8)
        for i, (panels, _, cfg) in enumerate(data):
            for p, panel in enumerate(panels):
                for j, o in enumerate(panel):
                    vals[i, p, j] = o
                    comp[i, p, j] = _comp_of_v2(cfg, o[0])
        ct = np.zeros((N_CHECK, 2, 6 * THERM + N_POS), dtype=np.float64)
        for i, (panels, y, cfg) in enumerate(data[:min(N_CHECK, n)]):
            ans_p = panels[8 + y]
            for ci, slots, _ in COMP_SPECS[cfg]:
                objs = extract_comp_objs(ans_p, slots)
                ct[i, ci] = _facet_target_v2(objs, therm=THERM, n_pos=N_POS)
        return {
            "vals": vals,
            "comp": comp,
            "y": np.array([y for _, y, _ in data], dtype=np.int16),
            "ncomp": np.array([len(COMP_SPECS[cfg]) for _, _, cfg in data], dtype=np.int8),
            "cfg": np.array([CONSTELLATIONS.index(cfg) for _, _, cfg in data], dtype=np.int8),
            "regime": np.array([m["regime"] for m in m_list], dtype=np.int8),
            "subrule": np.array([m["subrule"] for m in m_list], dtype=np.int8),
            "dir": np.array([m["dir"] for m in m_list], dtype=np.int8),
            "dir_sub": np.array([m["dir_sub"] for m in m_list], dtype=np.int8),
            "check_target_v2": ct,
        }

    weights = {"plain": 266528, "copy": 272768}
    meta = {
        "name": "iraven_iq_v2",
        "schema_version": 2,
        "source": "data_prep/generate_iraven_iq_v2.py",
        "therm": THERM,
        "n_cols": 3,
        "n_ctx": 8,
        "n_pos": N_POS,
        "n_obj_cols": 6,
        "obj_cols": ["pos", "type", "size", "color", "angle", "chirality"],
        "attrs_v2": list(ATTRS_V2),
        "nvals": [5, 6, 10],
        "nvals_v2": [NVALS[a] for a in ATTRS_V2],
        "constellations": CONSTELLATIONS,
        "regimes": REGIMES,
        "subrules": SUBRULES,
        "directions": DIR_NAMES,
        "dir_subs": DIR_SUB_NAMES,
        "facet_weights": weights,
        "budget": weights["plain"],
        "budget_from": "facet model, without copy links",
        "slots": sorted({o[0] for panels, _, _ in splits["train"] for p in panels for o in p}),
    }

    main_npz = os.path.join(out_dir, "iraven_iq_v2.npz")
    np.savez_compressed(
        main_npz,
        meta=json.dumps(meta),
        **{f"{s}_{k}": v for s in ("train", "sel", "unseen") for k, v in to_arrays(splits[s], metas[s]).items()},
    )
    test_npz = os.path.join(out_dir, "iraven_iq_v2_test.npz")
    np.savez_compressed(
        test_npz,
        meta=json.dumps(meta),
        **{f"test_{k}": v for k, v in to_arrays(splits["test"], metas["test"]).items()},
    )

    for s in ("unseen", "test"):
        hits = 0.0
        for panels, y, _ in splits[s]:
            top = mode_heuristic_v2(panels[8:])
            hits += (1.0 / len(top)) if y in top else 0.0
        print(f"Split {s:6s} candidate-only mode shortcut: {100.0 * hits / len(splits[s]):.2f}% (chance = 12.50%)", flush=True)
    print(f"Wrote {main_npz} and {test_npz} (budget={meta['budget']}, slots={len(meta['slots'])})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--out", default="experiments/baselines/data")
    ap.add_argument("--n-train", type=int, default=3000, help="train puzzles per constellation")
    ap.add_argument("--n-sel", type=int, default=300, help="selection puzzles per constellation")
    ap.add_argument("--n-unseen", type=int, default=1000, help="unseen val puzzles per constellation")
    ap.add_argument("--n-test", type=int, default=1000, help="held-out test puzzles per constellation")
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.self_test or not args.write:
        run_self_test(seed=args.seed)
    if args.write:
        write_dataset(args.out, args.n_train, args.n_sel, args.n_unseen, args.n_test, args.seed, workers=args.workers)


if __name__ == "__main__":
    main()
