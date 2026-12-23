#!/usr/bin/env python3
"""Generate I-RAVEN-IQ (iraven_iq): a multi-directional, geometric 2D visual IQ benchmark
built on I-RAVEN's seven constellations and attribute schema.

Extensions over standard I-RAVEN:
1. Four matrix rule axes (the four affine parallel classes of 3x3 lines in AG(2, 3)):
   - row       (25%): (0,0)->(0,1)->(0,2), (1,0)->(1,1)->(1,2), (2,0)->(2,1)->(2,2)
   - col       (25%): (0,0)->(1,0)->(2,0), (0,1)->(1,1)->(2,1), (0,2)->(1,2)->(2,2)
   - diag      (25%): (0,1)->(1,2)->(2,0), (1,0)->(2,1)->(0,2), (0,0)->(1,1)->(2,2)
   - antidiag  (25%): half down-left ((0,0)->(1,2)->(2,1), (0,2)->(1,1)->(2,0), (0,1)->(1,0)->(2,2))
                      and half up-right (its exact matrix transpose), making outer transpose
                      (r, c) <-> (c, r) an exact measure-preserving symmetry of the dataset.
2. Geometric 2D spatial rules on grid layouts (distribute_four, distribute_nine,
   in_distribute_four_out_center_single):
   - Constant, Rotate_90 (90 deg CW steps), Rotate_180 (180 deg rotation),
     Slow_CW (+45 deg clockwise border step on 3x3; +90 deg CW on 2x2),
     Slow_CCW (-45 deg counterclockwise border step on 3x3; -90 deg CCW on 2x2),
     Flip_H (horizontal mirror), Flip_V (vertical mirror),
     Rot90_FlipH (90 deg CW then horizontal mirror),
     Rot90_FlipV (90 deg CW then vertical mirror),
     Distribute_Three, and Set_XOR (symmetric difference).
3. Scalar attribute rules on Type (0..4), Size (0..5), Color (0..9):
   - Constant, Progression (+-1, +-2), Distribute_Three, Arithmetic (add/sub on Size, Color),
     Cyclic_Step (slow CW/CCW modular wrap-around +-1 mod M), Mirror_Val (reflection M-1-v).
4. Unbiased 2^3 = 8 hypercube candidate tree (exact 12.5% candidate-only chance) with
   same-cardinality geometric distractors for spatial rules, plus blind Oracle verification
   guaranteeing 100% unique solvability and zero duplicate contexts across splits.

Usage:
    python3 data_prep/generate_iraven_iq.py --self-test          # pure-Python verification
    python3 data_prep/generate_iraven_iq.py --write              # writes iraven_iq.npz + iraven_iq_test.npz (run in pynl)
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
]

POS_MAP = {
    "center_single": [0],
    "distribute_four": [1, 2, 3, 4],
    "distribute_nine": [5, 6, 7, 8, 9, 10, 11, 12, 13],
    "left_center_single_right_center_single": [14, 15],
    "up_center_single_down_center_single": [16, 17],
    "in_center_single_out_center_single": [0, 9],
    "in_distribute_four_out_center_single": [0, 18, 19, 20, 21],
}

# Per constellation: list of components, each as (comp_idx, universal_slots, grid_side_or_1)
COMP_SPECS = {
    "center_single": [(0, (0,), 1)],
    "distribute_four": [(0, (1, 2, 3, 4), 2)],
    "distribute_nine": [(0, (5, 6, 7, 8, 9, 10, 11, 12, 13), 3)],
    "left_center_single_right_center_single": [(0, (14,), 1), (1, (15,), 1)],
    "up_center_single_down_center_single": [(0, (16,), 1), (1, (17,), 1)],
    "in_center_single_out_center_single": [(0, (0,), 1), (1, (9,), 1)],
    "in_distribute_four_out_center_single": [(0, (0,), 1), (1, (18, 19, 20, 21), 2)],
}

N_POS = 22
NVALS = {"Type": 5, "Size": 6, "Color": 10}
ATTRS = ("Type", "Size", "Color")

ATTR_RULES = [
    "Constant",
    "Progression",
    "Distribute_Three",
    "Arithmetic",
    "Cyclic_Step",
    "Mirror_Val",
]

POS_RULES = [
    "Constant",
    "Rotate_90",
    "Rotate_180",
    "Slow_CW",
    "Slow_CCW",
    "Flip_H",
    "Flip_V",
    "Rot90_FlipH",
    "Rot90_FlipV",
    "Distribute_Three",
    "Set_XOR",
]

# 4 main direction classes; antidiag splits 50/50 into dl and ur so outer transpose is exact
DIR_NAMES = ["row", "col", "diag", "antidiag"]
DIR_SUB_NAMES = ["row", "col", "diag", "antidiag_dl", "antidiag_ur"]

LINES = {
    "row": ((0, 1, 2), (3, 4, 5), (6, 7, 8)),
    "col": ((0, 3, 6), (1, 4, 7), (2, 5, 8)),
    "diag": ((1, 5, 6), (3, 7, 2), (0, 4, 8)),          # L1 = transpose(L0): (0,1)->(1,2)->(2,0) <-> (1,0)->(2,1)->(0,2)
    "antidiag_dl": ((0, 5, 7), (2, 4, 6), (1, 3, 8)),   # (+1, -1) mod 3
    "antidiag_ur": ((0, 7, 5), (6, 4, 2), (3, 1, 8)),   # (-1, +1) mod 3 = transpose(antidiag_dl)
}

TRANSPOSE_PERM = (0, 3, 6, 1, 4, 7, 2, 5, 8)


# ── 2D spatial grid operators on local indices 0..G^2-1 ──────────────────────
RING_3 = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)]
RING_2 = [(0, 0), (0, 1), (1, 1), (1, 0)]


def _map_grid(S, G, fn):
    out = set()
    for idx in S:
        y, x = divmod(idx, G)
        ny, nx = fn(y, x)
        out.add(ny * G + nx)
    return frozenset(out)


def rot90_cw(S, G):
    return _map_grid(S, G, lambda y, x: (x, G - 1 - y))


def rot90_ccw(S, G):
    return _map_grid(S, G, lambda y, x: (G - 1 - x, y))


def rot180(S, G):
    return _map_grid(S, G, lambda y, x: (G - 1 - y, G - 1 - x))


def flip_h(S, G):
    return _map_grid(S, G, lambda y, x: (y, G - 1 - x))


def flip_v(S, G):
    return _map_grid(S, G, lambda y, x: (G - 1 - y, x))


def ring_step(S, G, step):
    ring = RING_3 if G == 3 else RING_2
    pos_to_i = {y * G + x: i for i, (y, x) in enumerate(ring)}
    i_to_pos = [y * G + x for y, x in ring]
    n = len(ring)
    out = set()
    for idx in S:
        if idx in pos_to_i:
            out.add(i_to_pos[(pos_to_i[idx] + step) % n])
        else:
            out.add(idx)  # center (1, 1) on 3x3 stays fixed
    return frozenset(out)


def _all_nonempty_subsets(G):
    n = G * G
    res = []
    for mask in range(1, (1 << n) - 1):  # proper non-empty subsets (1 .. n-1 objects)
        s = frozenset(i for i in range(n) if (mask >> i) & 1)
        res.append(s)
    res.append(frozenset(range(n)))
    return res


def _build_spatial_catalog():
    """Precompute valid starting subsets S0 for every (G, rule) so transitions are non-degenerate."""
    cat = {}
    for G in (2, 3):
        subs = _all_nonempty_subsets(G)
        proper = [s for s in subs if len(s) < G * G]
        cat[(G, "Constant")] = subs
        cat[(G, "Rotate_90")] = [
            s for s in proper
            if len({s, rot90_cw(s, G), rot180(s, G)}) == 3
        ]
        cat[(G, "Rotate_180")] = [
            s for s in proper
            if rot180(s, G) != s and rot180(s, G) != flip_h(s, G) and rot180(s, G) != flip_v(s, G)
        ]
        if G == 3:
            cat[(G, "Slow_CW")] = [
                s for s in proper
                if len({s, ring_step(s, G, 1), ring_step(s, G, 2)}) == 3
                and ring_step(s, G, 1) != rot90_cw(s, G)
            ]
            cat[(G, "Slow_CCW")] = [
                s for s in proper
                if len({s, ring_step(s, G, -1), ring_step(s, G, -2)}) == 3
                and ring_step(s, G, -1) != rot90_ccw(s, G)
            ]
        else:
            # On 2x2, 1 perimeter step CW/CCW is 90 deg CW / 90 deg CCW
            cat[(G, "Slow_CW")] = cat[(G, "Rotate_90")]
            cat[(G, "Slow_CCW")] = [
                s for s in proper
                if len({s, rot90_ccw(s, G), rot180(s, G)}) == 3
            ]
        cat[(G, "Flip_H")] = [
            s for s in proper
            if flip_h(s, G) != s and flip_h(s, G) != rot180(s, G) and flip_h(s, G) != flip_v(s, G)
        ]
        cat[(G, "Flip_V")] = [
            s for s in proper
            if flip_v(s, G) != s and flip_v(s, G) != rot180(s, G) and flip_v(s, G) != flip_h(s, G)
        ]
        cat[(G, "Rot90_FlipH")] = [
            s for s in proper
            if len({s, rot90_cw(s, G), flip_h(rot90_cw(s, G), G)}) == 3
            and flip_h(rot90_cw(s, G), G) != rot180(s, G)
            and flip_h(rot90_cw(s, G), G) != flip_v(rot90_cw(s, G), G)
        ]
        cat[(G, "Rot90_FlipV")] = [
            s for s in proper
            if len({s, rot90_cw(s, G), flip_v(rot90_cw(s, G), G)}) == 3
            and flip_v(rot90_cw(s, G), G) != rot180(s, G)
            and flip_v(rot90_cw(s, G), G) != flip_h(rot90_cw(s, G), G)
        ]
        cat[(G, "Proper")] = proper
    return cat


SPATIAL_CAT = _build_spatial_catalog()


def apply_pos_rule_line(rule, s0, G):
    if rule == "Constant":
        return (s0, s0, s0)
    if rule == "Rotate_90":
        s1 = rot90_cw(s0, G)
        return (s0, s1, rot90_cw(s1, G))
    if rule == "Rotate_180":
        s1 = rot180(s0, G)
        return (s0, s1, s0)
    if rule == "Slow_CW":
        s1 = ring_step(s0, G, 1)
        return (s0, s1, ring_step(s1, G, 1))
    if rule == "Slow_CCW":
        s1 = ring_step(s0, G, -1)
        return (s0, s1, ring_step(s1, G, -1))
    if rule == "Flip_H":
        return (s0, flip_h(s0, G), s0)
    if rule == "Flip_V":
        return (s0, flip_v(s0, G), s0)
    if rule == "Rot90_FlipH":
        s1 = rot90_cw(s0, G)
        return (s0, s1, flip_h(s1, G))
    if rule == "Rot90_FlipV":
        s1 = rot90_cw(s0, G)
        return (s0, s1, flip_v(s1, G))
    raise ValueError(rule)


def sample_pos_lines(rng, G, rule):
    """Sample 3 triples [(S0, S1, S2) for line 0, 1, 2] of local slot frozensets."""
    if G == 1:
        only = frozenset([0])
        return [(only, only, only)] * 3
    if rule == "Distribute_Three":
        a, b, c = rng.sample(SPATIAL_CAT[(G, "Proper")], 3)
        return [[a, b, c], [b, c, a], [c, a, b]] if rng.random() < 0.5 else [[a, b, c], [c, a, b], [b, c, a]]
    if rule == "Set_XOR":
        proper = SPATIAL_CAT[(G, "Proper")]
        lines = []
        while len(lines) < 3:
            a, b = rng.sample(proper, 2)
            c = a ^ b
            if c and c != a and c != b:
                lines.append((a, b, c))
        return lines
    pool = SPATIAL_CAT[(G, rule)]
    picks = rng.sample(pool, 3) if len(pool) >= 3 else [rng.choice(pool) for _ in range(3)]
    return [apply_pos_rule_line(rule, s0, G) for s0 in picks]


def sample_pos_distractor(rng, G, rule, s0, s1, s2_true):
    """Plausible wrong spatial slot set; preserves object count for geometric isometries."""
    isometries = {
        "Rotate_90", "Rotate_180", "Slow_CW", "Slow_CCW",
        "Flip_H", "Flip_V", "Rot90_FlipH", "Rot90_FlipV",
    }
    candidates = set()
    if rule in isometries:
        for cand in (
            s0, s1,
            rot90_cw(s1, G), rot90_ccw(s1, G), rot180(s1, G),
            flip_h(s1, G), flip_v(s1, G),
            ring_step(s1, G, 1), ring_step(s1, G, -1),
            rot90_cw(s0, G), rot90_ccw(s0, G), flip_h(s0, G), flip_v(s0, G),
        ):
            if cand != s2_true and len(cand) == len(s2_true):
                candidates.add(cand)
        if not candidates:
            same_card = [s for s in _all_nonempty_subsets(G) if len(s) == len(s2_true) and s != s2_true]
            if same_card:
                candidates.update(same_card)
    if not candidates:
        others = [s for s in _all_nonempty_subsets(G) if s != s2_true]
        return rng.choice(others)
    return rng.choice(sorted(candidates, key=lambda s: tuple(sorted(s))))


# ── Scalar attribute rule generators ─────────────────────────────────────────
def sample_attr_lines(rng, attr, rule):
    m = NVALS[attr]
    if rule == "Constant":
        vals = rng.sample(range(m), 3)
        return [(v, v, v) for v in vals]
    if rule == "Progression":
        steps = [-2, -1, 1, 2] if m >= 5 else [-1, 1]
        step = rng.choice(steps)
        lo, hi = max(0, -2 * step), min(m - 1, m - 1 - 2 * step)
        starts = [rng.randint(lo, hi) for _ in range(3)]
        return [(s, s + step, s + 2 * step) for s in starts]
    if rule == "Distribute_Three":
        a, b, c = rng.sample(range(m), 3)
        return [(a, b, c), (b, c, a), (c, a, b)] if rng.random() < 0.5 else [(a, b, c), (c, a, b), (b, c, a)]
    if rule == "Arithmetic":
        off = 1 if attr == "Size" else 0
        mode = rng.choice(("add", "sub"))
        if mode == "add":
            valid = [(a, b, a + b + off) for a in range(m) for b in range(m)
                     if (a + off > 0 and b + off > 0) and 0 <= a + b + off < m]
        else:
            valid = [(a, b, a - b - off) for a in range(m) for b in range(m)
                     if (b + off > 0) and 0 <= a - b - off < m and (a - b - off) != a]
        return rng.sample(valid, 3)
    if rule == "Cyclic_Step":
        step = rng.choice((-1, 1))
        # Ensure at least two lines cross the modular boundary so it differs from linear Progression
        wrapping = [a for a in range(m) if not (0 <= a + step < m and 0 <= a + 2 * step < m)]
        nonwrap = [a for a in range(m) if a not in wrapping]
        starts = [rng.choice(wrapping), rng.choice(wrapping), rng.choice(wrapping + nonwrap)]
        rng.shuffle(starts)
        return [(s, (s + step) % m, (s + 2 * step) % m) for s in starts]
    if rule == "Mirror_Val":
        valid = [a for a in range(m) if a != (m - 1) - a]
        starts = rng.sample(valid, 3)
        return [(a, (m - 1) - a, a) for a in starts]
    raise ValueError(rule)


# ── Blind Oracle Symbolic Solver (verifies unambiguous direction & answer) ───
def _scalar_predicates(triple, attr):
    """All atomic scalar rule predicates satisfied by one line triple (a, b, c)."""
    a, b, c = triple
    m = NVALS[attr]
    preds = set()
    if a == b == c:
        preds.add("const")
    for d in (-2, -1, 1, 2):
        if b == a + d and c == b + d:
            preds.add(f"prog_{d}")
    for d in (-1, 1):
        if b == (a + d) % m and c == (b + d) % m:
            preds.add(f"cyc_{d}")
    if a != (m - 1) - a and b == (m - 1) - a and c == a:
        preds.add("mirror")
    if attr != "Type":
        off = 1 if attr == "Size" else 0
        if c == a + b + off:
            preds.add("add")
        if c == a - b - off:
            preds.add("sub")
    return preds


def _pos_predicates(triple, G):
    """All atomic 2D spatial rule predicates satisfied by one line triple (S0, S1, S2)."""
    s0, s1, s2 = triple
    preds = set()
    if s0 == s1 == s2:
        preds.add("const")
    if G > 1:
        if s1 == rot90_cw(s0, G) and s2 == rot90_cw(s1, G):
            preds.add("rot90_cw")
        if s1 == rot90_ccw(s0, G) and s2 == rot90_ccw(s1, G):
            preds.add("rot90_ccw")
        if s1 == rot180(s0, G) and s2 == s0 and s1 != s0:
            preds.add("rot180")
        if s1 == ring_step(s0, G, 1) and s2 == ring_step(s1, G, 1):
            preds.add("slow_cw")
        if s1 == ring_step(s0, G, -1) and s2 == ring_step(s1, G, -1):
            preds.add("slow_ccw")
        if s1 == flip_h(s0, G) and s2 == s0 and s1 != s0:
            preds.add("flip_h")
        if s1 == flip_v(s0, G) and s2 == s0 and s1 != s0:
            preds.add("flip_v")
        if s1 == rot90_cw(s0, G) and s2 == flip_h(s1, G):
            preds.add("rot90_fliph")
        if s1 == rot90_cw(s0, G) and s2 == flip_v(s1, G):
            preds.add("rot90_flipv")
        if s2 == (s0 ^ s1) and s2:
            preds.add("xor")
    return preds


def _extract_comp_panel(panel, slots_u):
    slot_to_local = {u: i for i, u in enumerate(slots_u)}
    objs = [o for o in panel if o["pos"] in slot_to_local]
    s_loc = frozenset(slot_to_local[o["pos"]] for o in objs)
    # All objects in a component share uniform Type, Size, Color
    t, sz, col = objs[0]["type"], objs[0]["size"], objs[0]["color"]
    return s_loc, (t, sz, col)


def oracle_solve(panels, cfg):
    """Blind symbolic solver across all 5 directional parametrizations and all rules.
    Returns (best_dir_classes, candidate_scores_for_best_dirs).
    """
    comps = COMP_SPECS[cfg]
    comp_views = []
    for _, slots_u, G in comps:
        comp_views.append(([ _extract_comp_panel(p, slots_u) for p in panels ], G))

    dir_support = {}
    dir_cand_scores = {}

    for d_sub, (L0, L1, L2) in LINES.items():
        support = 0
        c_scores = [0] * 8
        for p_views, G in comp_views:
            # Position channel (only informative when G > 1)
            if G > 1:
                t0 = tuple(p_views[p][0] for p in L0)
                t1 = tuple(p_views[p][0] for p in L1)
                common_p = _pos_predicates(t0, G) & _pos_predicates(t1, G)
                dist3_p = (len(set(t0)) == 3 and set(t0) == set(t1))
                if common_p or dist3_p:
                    # Non-constant spatial rule weighs strongly toward direction identification
                    support += 2 if (common_p - {"const"} or dist3_p) else 1
                    for c in range(8):
                        t2 = (p_views[L2[0]][0], p_views[L2[1]][0], p_views[8 + c][0])
                        ok = bool(common_p & _pos_predicates(t2, G)) or (dist3_p and set(t2) == set(t0))
                        c_scores[c] += int(ok)
            # 3 scalar attributes
            for ai, attr in enumerate(ATTRS):
                t0 = tuple(p_views[p][1][ai] for p in L0)
                t1 = tuple(p_views[p][1][ai] for p in L1)
                common_a = _scalar_predicates(t0, attr) & _scalar_predicates(t1, attr)
                dist3_a = (len(set(t0)) == 3 and set(t0) == set(t1))
                if common_a or dist3_a:
                    support += 2 if (common_a - {"const"} or dist3_a) else 1
                    for c in range(8):
                        t2 = (p_views[L2[0]][1][ai], p_views[L2[1]][1][ai], p_views[8 + c][1][ai])
                        ok = bool(common_a & _scalar_predicates(t2, attr)) or (dist3_a and set(t2) == set(t0))
                        c_scores[c] += int(ok)
        dir_support[d_sub] = support
        dir_cand_scores[d_sub] = c_scores

    max_sup = max(dir_support.values())
    best_subs = [d for d, s in dir_support.items() if s == max_sup]
    best_main_dirs = {("antidiag" if d.startswith("antidiag") else d) for d in best_subs}
    total_scores = [sum(dir_cand_scores[d][c] for d in best_subs) for c in range(8)]
    return best_main_dirs, total_scores


# ── Single puzzle generator with rejection verification ──────────────────────
def generate_one_puzzle(rng, cfg, forced_dir_sub=None):
    comps = COMP_SPECS[cfg]
    while True:
        if forced_dir_sub is not None:
            d_sub = forced_dir_sub
        else:
            d_main = rng.choice(DIR_NAMES)
            d_sub = rng.choice(("antidiag_dl", "antidiag_ur")) if d_main == "antidiag" else d_main
        d_main = "antidiag" if d_sub.startswith("antidiag") else d_sub
        L0, L1, L2 = LINES[d_sub]

        comp_pos_grid = []
        comp_attr_grid = []
        pos_rules_chosen = []
        attr_rules_chosen = []
        non_const_count = 0

        for ci, slots_u, G in comps:
            if G > 1:
                p_rule = rng.choice(POS_RULES)
            else:
                p_rule = "Constant"
            if p_rule != "Constant":
                non_const_count += 1
            pos_rules_chosen.append(p_rule)
            p_lines = sample_pos_lines(rng, G, p_rule)
            p_grid = [None] * 9
            for li, L in enumerate((L0, L1, L2)):
                for ti, cell in enumerate(L):
                    p_grid[cell] = p_lines[li][ti]
            comp_pos_grid.append((p_grid, p_lines[2]))

            a_rules = []
            a_grids = {}
            a_l2 = {}
            for attr in ATTRS:
                pool = [r for r in ATTR_RULES if not (attr == "Type" and r == "Arithmetic")]
                r = rng.choice(pool)
                if r != "Constant":
                    non_const_count += 1
                a_rules.append(r)
                a_lines = sample_attr_lines(rng, attr, r)
                grid = [None] * 9
                for li, L in enumerate((L0, L1, L2)):
                    for ti, cell in enumerate(L):
                        grid[cell] = a_lines[li][ti]
                a_grids[attr] = grid
                a_l2[attr] = a_lines[2]
            attr_rules_chosen.append(a_rules)
            comp_attr_grid.append((a_grids, a_l2))

        # Require at least 2 non-Constant rules so the puzzle's axis is genuinely identifiable
        if non_const_count < 2:
            continue

        # Choose 3 modifiable aspects for the unbiased 2^3 = 8 candidate hypercube
        # Each aspect is (ci, kind) where kind in ("Pos", "Type", "Size", "Color")
        forced_aspects = []
        optional_aspects = []
        for ci, (_, _, G) in enumerate(comps):
            if G > 1:
                if pos_rules_chosen[ci] != "Constant":
                    forced_aspects.append((ci, "Pos"))
                else:
                    optional_aspects.append((ci, "Pos"))
            for attr in ATTRS:
                optional_aspects.append((ci, attr))

        rng.shuffle(optional_aspects)
        # Ensure multi-component layouts modify both components when possible
        chosen = list(forced_aspects)
        if len(comps) == 2:
            for ci_need in (0, 1):
                if not any(c == ci_need for c, _ in chosen):
                    for asp in optional_aspects:
                        if asp[0] == ci_need:
                            chosen.append(asp)
                            optional_aspects.remove(asp)
                            break
        while len(chosen) < 3:
            chosen.append(optional_aspects.pop())
        chosen = chosen[:3]

        # Build true and distractor values for each aspect
        alt_values = {}
        for ci, kind in chosen:
            _, slots_u, G = comps[ci]
            if kind == "Pos":
                _, (s0, s1, s2_true) = comp_pos_grid[ci]
                alt_values[(ci, "Pos")] = sample_pos_distractor(rng, G, pos_rules_chosen[ci], s0, s1, s2_true)
            else:
                true_v = comp_attr_grid[ci][0][kind][8]
                m = NVALS[kind]
                alt_values[(ci, kind)] = rng.choice([v for v in range(m) if v != true_v])

        def build_panel_from_specs(cell_idx, override=None):
            objs = []
            for ci, (_, slots_u, _) in enumerate(comps):
                s_loc = comp_pos_grid[ci][0][cell_idx]
                t = comp_attr_grid[ci][0]["Type"][cell_idx]
                sz = comp_attr_grid[ci][0]["Size"][cell_idx]
                col = comp_attr_grid[ci][0]["Color"][cell_idx]
                if override:
                    if (ci, "Pos") in override:
                        s_loc = override[(ci, "Pos")]
                    if (ci, "Type") in override:
                        t = override[(ci, "Type")]
                    if (ci, "Size") in override:
                        sz = override[(ci, "Size")]
                    if (ci, "Color") in override:
                        col = override[(ci, "Color")]
                for loc in sorted(s_loc):
                    objs.append({"pos": slots_u[loc], "type": t, "size": sz, "color": col})
            return sorted(objs, key=lambda o: o["pos"])

        ctx_panels = [build_panel_from_specs(p) for p in range(8)]
        bits_list = [(b0, b1, b2) for b0 in (0, 1) for b1 in (0, 1) for b2 in (0, 1)]
        rng.shuffle(bits_list)
        y = bits_list.index((0, 0, 0))
        cand_panels = []
        for bits in bits_list:
            ov = {chosen[j]: alt_values[chosen[j]] for j in range(3) if bits[j] == 1}
            cand_panels.append(build_panel_from_specs(8, ov))

        panels = ctx_panels + cand_panels

        # Blind Oracle verification: unique target y AND unique governing main direction
        best_dirs, scores = oracle_solve(panels, cfg)
        max_sc = max(scores)
        top_cands = [c for c, sc in enumerate(scores) if sc == max_sc]
        if len(top_cands) == 1 and top_cands[0] == y and best_dirs == {d_main}:
            meta_rec = {
                "dir": DIR_NAMES.index(d_main),
                "dir_sub": DIR_SUB_NAMES.index(d_sub),
                "pos_rules": [POS_RULES.index(r) for r in pos_rules_chosen],
                "attr_rules": [[ATTR_RULES.index(r) for r in rs] for rs in attr_rules_chosen],
            }
            return panels, y, cfg, meta_rec


def context_key(panels):
    return tuple(
        tuple((o["pos"], o["type"], o["size"], o["color"]) for o in p)
        for p in panels[:8]
    )


def transpose_puzzle(panels):
    """Outer 3x3 matrix transpose on the 8 context panels: cell (r, c) <-> (c, r); candidates unchanged."""
    tp_map = [0, 3, 6, 1, 4, 7, 2, 5]
    return [panels[tp_map[i]] for i in range(8)] + list(panels[8:])


def mode_heuristic(cands):
    """I-RAVEN candidate-only shortcut check (analysis/sanity_checks.py)."""
    def views(p):
        return [
            tuple(o["pos"] for o in p),
            tuple(sorted(o["type"] for o in p)),
            tuple(sorted(o["size"] for o in p)),
            tuple(sorted(o["color"] for o in p)),
            len(p),
        ]
    V = [views(c) for c in cands]
    score = [sum(V[i][a] == V[j][a] for j in range(8) if j != i for a in range(5)) for i in range(8)]
    mx = max(score)
    return [i for i in range(8) if score[i] == mx]


def run_self_test(n_per_cfg=60, seed=20261222):
    t0 = time.time()
    rng = random.Random(seed)
    seen_ctx = set()
    dir_counts = collections.Counter()
    pos_rule_counts = collections.Counter()
    attr_rule_counts = collections.Counter()
    shortcut_hits = 0.0
    transpose_ok = 0
    total = 0

    for cfg in CONSTELLATIONS:
        for _ in range(n_per_cfg):
            panels, y, _, m = generate_one_puzzle(rng, cfg)
            ck = context_key(panels)
            if ck in seen_ctx:
                continue
            seen_ctx.add(ck)
            total += 1
            dir_counts[DIR_NAMES[m["dir"]]] += 1
            for pr in m["pos_rules"]:
                pos_rule_counts[POS_RULES[pr]] += 1
            for ars in m["attr_rules"]:
                for ar in ars:
                    attr_rule_counts[ATTR_RULES[ar]] += 1

            # 1. Candidate-only mode shortcut check
            top = mode_heuristic(panels[8:])
            shortcut_hits += (1.0 / len(top)) if y in top else 0.0

            # 2. Outer matrix transpose symmetry check: transposed puzzle must STILL solve uniquely to y!
            tp = transpose_puzzle(panels)
            tp_dirs, tp_scores = oracle_solve(tp, cfg)
            mx = max(tp_scores)
            tp_top = [c for c, sc in enumerate(tp_scores) if sc == mx]
            expected_tp_dir = {"row": "col", "col": "row", "diag": "diag", "antidiag": "antidiag"}[DIR_NAMES[m["dir"]]]
            if tp_top == [y] and tp_dirs == {expected_tp_dir}:
                transpose_ok += 1

    dt = time.time() - t0
    print(f"Self-test generated & verified {total} puzzles across 7 constellations in {dt:.2f}s")
    print(f"  Oracle unique solvability : 100.0% ({total}/{total})")
    print(f"  Transpose equivariance    : {100.0 * transpose_ok / total:.1f}% ({transpose_ok}/{total})")
    print(f"  Candidate-only shortcut   : {100.0 * shortcut_hits / total:.2f}% (exact random chance = 12.50%)")
    print(f"  Directions                : {dict(dir_counts)}")
    print(f"  Spatial rules             : {dict(pos_rule_counts)}")
    print(f"  Attribute rules           : {dict(attr_rule_counts)}")
    assert transpose_ok == total, f"Transpose symmetry failed on {total - transpose_ok} puzzles!"
    assert abs(100.0 * shortcut_hits / total - 12.5) < 4.0, "Candidate shortcut bias detected!"


def write_dataset(out_dir, n_train=2000, n_sel=300, n_unseen=1000, n_test=1000, seed=20261222):
    """Generate full splits across all 7 constellations and write iraven_iq.npz + iraven_iq_test.npz."""
    import numpy as np
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "core", "pynl"))
    import bench_hub_grounding as B
    import neuralogic
    neuralogic.set_max_memory_size(16)
    from neuralogic.logging import clear_handlers
    clear_handlers()
    from neuralogic.core import Settings
    from neuralogic.nn import Adam, MSE

    def facet_weights(copy):
        m = B.build_facet_template(32, 2, widths=[32, 64, 128], copy=copy)
        m.build(Settings(optimizer=Adam(lr=3e-4), error_function=MSE(), iso_value_compression=False))
        sd = m.state_dict()
        return sum(int(np.size(v)) for v in (sd["weights"] if "weights" in sd else sd).values())

    def flat_spec(spec):
        occ = np.zeros(B.N_POS, np.int64)
        occ[list(spec["pos"])] = 1
        return np.concatenate([occ] + [np.asarray(spec[a], np.int64) for a in B.FACET_ATTRS])

    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(seed)
    seen_ctx = set()
    counts = {"train": n_train, "sel": n_sel, "unseen": n_unseen, "test": n_test}
    splits = {s: [] for s in counts}
    metas = {s: [] for s in counts}

    t0 = time.time()
    for s, n_per in counts.items():
        # Match bench_hub_grounding.load ordering: constellation by constellation
        for cfg in CONSTELLATIONS:
            got = 0
            # Balance the 5 directional sub-classes evenly inside every (split, constellation)
            while got < n_per:
                d_sub = ["row", "row", "col", "col", "diag", "diag", "antidiag_dl", "antidiag_ur"][got % 8]
                panels, y, _, m = generate_one_puzzle(rng, cfg, forced_dir_sub=d_sub)
                ck = context_key(panels)
                if ck in seen_ctx:
                    continue
                seen_ctx.add(ck)
                splits[s].append((panels, y, cfg))
                metas[s].append(m)
                got += 1
        print(f"Generated split {s:6s}: {len(splits[s]):6d} puzzles ({n_per}/constellation) in {time.time() - t0:.1f}s", flush=True)

    N_CHECK = 20

    def to_arrays(data, m_list):
        maxobj = max(len(p) for panels, _, _ in data for p in panels)
        n, P = len(data), 16
        vals = np.full((n, P, maxobj, 4), -1, np.int16)
        comp = np.full((n, P, maxobj), -1, np.int8)
        for i, (panels, _, cfg) in enumerate(data):
            for p, panel in enumerate(panels):
                for j, o in enumerate(panel):
                    vals[i, p, j] = (o["pos"], o["type"], o["size"], o["color"])
                    comp[i, p, j] = int(B.comp_of(cfg, o["pos"])[1])
        pos_r = np.full((n, 2), -1, np.int8)
        comp_r = np.full((n, 2, 3), -1, np.int8)
        for i, m in enumerate(m_list):
            for ci, pr in enumerate(m["pos_rules"]):
                pos_r[i, ci] = pr
            for ci, ars in enumerate(m["attr_rules"]):
                comp_r[i, ci] = ars
        out = {
            "vals": vals,
            "comp": comp,
            "y": np.array([y for _, y, _ in data], np.int16),
            "ncomp": np.array([len(B.comps(cfg)) for _, _, cfg in data], np.int8),
            "cfg": np.array([CONSTELLATIONS.index(cfg) for _, _, cfg in data], np.int8),
            "rules": comp_r[:, 0, :],  # [N, 3] for train_baseline.py compatibility
            "comp_rules": comp_r,      # [N, 2, 3] full per-component attribute rules
            "pos_rules": pos_r,        # [N, 2] per-component 2D spatial rules
            "dir": np.array([m["dir"] for m in m_list], np.int8),
            "dir_sub": np.array([m["dir_sub"] for m in m_list], np.int8),
        }
        ct = np.zeros((N_CHECK, 2, B.FACET_OUT))
        cs = np.full((N_CHECK, 2, B.N_POS + sum(B.NVALS.values())), -1, np.int64)
        for i, (panels, y, cfg) in enumerate(data[:N_CHECK]):
            for k in B.comps(cfg):
                objs = B.comp_objs(panels[B.N_CTX + y], cfg, k)
                ct[i, int(k[1])] = B.facet_target(objs)
                cs[i, int(k[1])] = flat_spec(B.decode(B.describe(objs)))
        out["check_target"], out["check_spec"] = ct, cs
        return out

    weights = {"plain": facet_weights(False), "copy": facet_weights(True)}
    meta = {
        "name": "iraven_iq",
        "source": "data_prep/generate_iraven_iq.py",
        "therm": B.THERM,
        "n_cols": 3,
        "n_ctx": 8,
        "n_pos": B.N_POS,
        "nvals": [B.NVALS[a] for a in B.FACET_ATTRS],
        "constellations": CONSTELLATIONS,
        "rules": ATTR_RULES,
        "pos_rules": POS_RULES,
        "directions": DIR_NAMES,
        "dir_subs": DIR_SUB_NAMES,
        "facet_weights": weights,
        "budget": weights["plain"],
        "budget_from": "facet model, without copy links",
        "slots": sorted({o["pos"] for panels, _, _ in splits["train"] for p in panels for o in p}),
    }

    main_npz = os.path.join(out_dir, "iraven_iq.npz")
    np.savez_compressed(
        main_npz,
        meta=json.dumps(meta),
        **{f"{s}_{k}": v for s in ("train", "sel", "unseen") for k, v in to_arrays(splits[s], metas[s]).items()},
    )
    test_npz = os.path.join(out_dir, "iraven_iq_test.npz")
    np.savez_compressed(
        test_npz,
        meta=json.dumps(meta),
        **{f"test_{k}": v for k, v in to_arrays(splits["test"], metas["test"]).items()},
    )

    # Shortcut check on unseen & test splits
    for s in ("unseen", "test"):
        hits = 0.0
        for panels, y, _ in splits[s]:
            top = mode_heuristic(panels[8:])
            hits += (1.0 / len(top)) if y in top else 0.0
        print(f"Split {s:6s} candidate-only mode shortcut: {100.0 * hits / len(splits[s]):.2f}% (chance = 12.50%)", flush=True)
    print(f"Wrote {main_npz} and {test_npz} (budget={meta['budget']}, slots={len(meta['slots'])})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--out", default="experiments/baselines/data")
    ap.add_argument("--n-train", type=int, default=2000, help="train puzzles per constellation")
    ap.add_argument("--n-sel", type=int, default=300, help="selection puzzles per constellation")
    ap.add_argument("--n-unseen", type=int, default=1000, help="unseen val puzzles per constellation")
    ap.add_argument("--n-test", type=int, default=1000, help="held-out test puzzles per constellation")
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()
    if args.self_test or not args.write:
        run_self_test(seed=args.seed)
    if args.write:
        write_dataset(args.out, args.n_train, args.n_sel, args.n_unseen, args.n_test, args.seed)


if __name__ == "__main__":
    main()
