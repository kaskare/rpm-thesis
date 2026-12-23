#!/usr/bin/env python3
"""Generate I-RAVEN-IQ-v2.1 (`iraven_iq_v2_1`): v2 with candidates that test the labelled rule, and one answer per context.

Same constellations, slots, attributes, regimes, array schema and renderer as v2
(`generate_iraven_iq_v2.py`, imported here and left as it is, so v2 can still be regenerated).
What changed, and why (measured on the v2 test split):

  1. The attributes in which the candidates differ are chosen from the rule.
       Row_Col_2D_Split     one attribute that only the rows explain and one that only the columns explain
                            (v2: 64% of these puzzles were solvable along one direction, all of them on strokes)
       Row_Col_2D_Joint     one attribute that neither the rows nor the columns explain alone
       Coupled_Conditional  the attribute that the coupling controls (v2: size varied in 23% of Type_Couples_Size)
       Stroke_Boolean       one alternative is the result of another boolean operator
     A puzzle in the first three regimes is rejected if one line direction leaves exactly the right candidate.
     Size and colour are drawn as often as the other attributes, also on `stroke_overlay`.
  2. Global_Symmetry: the column and row operations are any two different elements of {flip_h, flip_v, rot180},
     so the answer is the third one applied to panel 0, each a third of the time (v2: always rot180). The eight
     candidates are the eight images of panel 0 under the dihedral group.
  3. Multi_Actor_Tracking: half of the puzzles have a two-actor collision in the answer panel, and there the
     alternative is the same panel under another collision law (v2: 16% with a collision, about 1% for XOR).
  4. Alternatives are drawn symmetrically: the pair (right, wrong) is as likely as (wrong, right), so the
     candidates alone say almost nothing (v2: a size of 0 or 1 was almost never right). An alternative occurs in
     the context if and only if the right value does, except where a rule needs the channel and has no such value,
     where the alternative is what a simpler rule would predict, and for a few sets of cells.
  5. The context alone has exactly one answer: `completions` collects what every rule of the dataset would put into
     the missing panel, and a puzzle is kept only if that is the right panel and nothing else (before: about 19% of
     the single-direction, split and boolean contexts had several answers, mostly in chirality).
  6. No rule needs hidden numbers. The shape stays the same along a line or runs through three shapes that the puzzle
     shows; the merging of colliding shapes (Collide_Merge) and Type_Couples_Size, which computed with shape numbers,
     are gone. Their names stay in SUBRULES, so that v2's indices keep their meaning.
  7. The seven regimes are equally frequent (v2: 5% multi-actor, 10% boolean), as far as the layouts allow within one
     layout; any first N puzzles of a layout are balanced too.
The renderer rounds the corners of the outer frames of this version, so that none is cut off at the edge of its box.

Usage:
    python3 data_prep/generate_iraven_iq_v2_1.py --self-test
    python3 data_prep/generate_iraven_iq_v2_1.py --write --workers 16
"""
import argparse
import collections
import itertools
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generate_iraven_iq_v2 as V2
from generate_iraven_iq_v2 import (  # noqa: F401  (re-exported: the audit script uses this module like v2's)
    ACTOR_MOTIONS, ATTRS_V2, COMP_SPECS, CONSTELLATIONS, DIR_1D_SUBS, DIR_NAMES, LINES_1D, N_POS, NVALS, REGIMES,
    SPATIAL_CAT, applicable_regimes_for_cfg, assemble_panel, comp_to_uniform_state, context_key_v2,
    extract_comp_objs, grid_set_op, mode_heuristic_v2, orient_op, panel_isometry, render_actors_step,
    sample_1d_scalar_triples, step_actor, stroke_set_op, transpose_puzzle, uniform_state_to_objs,
    valid_1d_pos_triples, valid_1d_scalar_triples,
)

NAME = "iraven_iq_v2_1"
VERSION = "2.1"

# ── Global symmetry: column operation, row operation; the answer is the third element of the group ──
KLEIN = ("flip_h", "flip_v", "rot180")
MANDALAS = {  # subrule -> (column operation, row operation, direction name)
    "Mandala_HV": ("flip_h", "flip_v", "global_hv"),
    "Mandala_VH": ("flip_v", "flip_h", "global_vh"),
    "Mandala_HR": ("flip_h", "rot180", "global_hr"),
    "Mandala_RH": ("rot180", "flip_h", "global_rh"),
    "Mandala_VR": ("flip_v", "rot180", "global_vr"),
    "Mandala_RV": ("rot180", "flip_v", "global_rv"),
}
SUBRULES = V2.SUBRULES + [s for s in MANDALAS if s not in V2.SUBRULES]  # v2's indices are unchanged
DIR_SUB_NAMES = V2.DIR_SUB_NAMES + [m[2] for m in MANDALAS.values() if m[2] not in V2.DIR_SUB_NAMES]
SUB_TO_MAIN = dict(V2.SUB_TO_MAIN, **{m[2]: "global" for m in MANDALAS.values()})
LAWS = ("Collide_Occlude", "Collide_XOR")
BOOL_OPS = {"Stroke_OR": frozenset.union, "Stroke_AND": frozenset.intersection,
            "Stroke_XOR": frozenset.symmetric_difference}
STROKE_GROUPS = tuple(frozenset(range(4 * g, 4 * g + 4)) for g in range(3))  # box edges, spokes, diagonals
TYPE, SIZE, COLOR, ANGLE, CHIR = 1, 2, 3, 4, 5


# ── Oracle: v2's rule universe plus the four new mirror pairs ────────────────
def oracle_valid_grid9(grid9, cfg):
    found = set(V2.oracle_valid_grid9(grid9, cfg))
    if "Global_Symmetry" not in found:
        for col_op, row_op, _ in MANDALAS.values():
            if (all(grid9[3 * r + 2] == panel_isometry(grid9[3 * r], cfg, col_op) for r in range(3))
                    and all(grid9[6 + c] == panel_isometry(grid9[c], cfg, row_op) for c in range(3))):
                found.add("Global_Symmetry")
                break
    return found


def oracle_solve_v2(panels, cfg):
    ctx = list(panels[:8])
    return [oracle_valid_grid9(ctx + [panels[8 + c]], cfg) for c in range(8)]


# ── Which rule explains a channel, and do the candidates need the labelled one? ──
def free_channels(cfg):
    if cfg == "stroke_overlay":
        return [(0, 0), (0, SIZE), (0, COLOR)]
    return [(ci, ch) for ci, (_, _, kind) in enumerate(COMP_SPECS[cfg])
            for ch in range(6) if ch > 0 or kind in ("grid2", "grid3")]


def valid_along(kind, ch, vals9, d_sub):
    triples = [tuple(vals9[p] for p in line) for line in LINES_1D[d_sub]]
    return valid_1d_pos_triples(kind, triples) if ch == 0 else valid_1d_scalar_triples(ATTRS_V2[ch - 1], triples)


def channel(states, ci, ch):
    return [states[ci][p][ch] for p in range(9)]


# ── The answers that a context allows, without the candidates ────────────────
def line_values(kind, ch, x, d_sub):
    """Values of the missing panel that a line rule of this dataset allows along `d_sub`; `x`: the eight known values."""
    known, last = [], LINES_1D[d_sub][2]
    for line in LINES_1D[d_sub][:2]:
        known.append(tuple(x[p] for p in line))
    a, b = x[last[0]], x[last[1]]
    if ch == 0:
        if kind == "single":
            return {frozenset([0])}
        move = (lambda s, op: stroke_set_op(s, op)) if kind == "stroke12" else (
            lambda s, op: grid_set_op(s, 2 if kind == "grid2" else 3, op))
        ops = ("rot90_cw", "rot90_ccw", "flip_h", "flip_v") + (() if kind == "stroke12" else ("ring_cw", "ring_ccw"))
        guesses = {a, b, a ^ b, a | b, a & b} | set(known[0]) | {move(b, op) for op in ops}
        return {v for v in guesses if v and valid_1d_pos_triples(kind, known + [(a, b, v)])}
    if ch == TYPE:  # the same shape along the line, or the same three shapes in every line
        if all(len(set(t)) == 1 for t in known) and a == b:
            return {a}
        trio = set(known[0])
        return trio - {a, b} if len(trio) == 3 and set(known[1]) == trio and a != b and {a, b} < trio else set()
    attr = ATTRS_V2[ch - 1]
    return {v for v in range(NVALS[attr]) if valid_1d_scalar_triples(attr, known + [(a, b, v)])}


def joint_values(kind, ch, x):
    """The value that continues P(r, c) = Row_r (*) Col_c, for the channels that may follow it."""
    if ch in (TYPE, CHIR) or kind == "single" and ch == 0:
        return set()
    if ch == 0:
        same = lambda i, j, k, l: not (x[i] ^ x[j] ^ x[k] ^ x[l])
        v = x[5] ^ x[7] ^ x[4]
    else:
        m = NVALS[ATTRS_V2[ch - 1]]
        same = lambda i, j, k, l: (x[i] + x[l] - x[j] - x[k]) % m == 0
        v = (x[5] + x[7] - x[4]) % m
    return {v} if same(0, 1, 3, 4) and same(1, 2, 4, 5) and same(3, 4, 6, 7) and v not in (frozenset(),) else set()


def coupled_steps(cfg):
    """The coupled rules of this dataset, each as a function from the component states of one panel to the channels it
    fixes in the next panel of the line."""
    specs = COMP_SPECS[cfg]
    kinds = [k for _, _, k in specs]
    if kinds[0] == "stroke12":
        return []
    rules = [lambda s: {(0, ANGLE): (s[0][ANGLE] + V2._color_band_step(s[0][COLOR])) % 8}]
    if kinds[-1] in ("grid2", "grid3"):
        g, G = len(kinds) - 1, 2 if kinds[-1] == "grid2" else 3
        ops = ("rot90_cw", "rot90_ccw") if G == 2 else ("ring_cw", "ring_ccw")
        rules.append(lambda s: {(g, 0): grid_set_op(s[g][0], G, ops[s[g][CHIR]])})
    if len(kinds) == 2:
        if kinds[1] == "grid2":
            rules.append(lambda s: {(1, 0): grid_set_op(s[1][0], 2, "rot90_cw" if s[0][COLOR] < 5 else "flip_h")})
        else:
            rules.append(lambda s: {(1, ANGLE): (s[1][ANGLE] + (2 if s[0][COLOR] < 5 else -2)) % 8})
        if kinds == ["single", "single"]:
            def twist(s):
                a0, c0 = orient_op(s[1][ANGLE], s[1][CHIR], "rot90_cw")
                a1, c1 = orient_op(s[0][ANGLE], s[0][CHIR], "flip_h")
                return {**{(0, ch): v for ch, v in zip(range(1, 6), s[1][1:4] + (a0, c0))},
                        **{(1, ch): v for ch, v in zip(range(1, 6), s[0][1:4] + (a1, c1))}}
            rules.append(twist)
    return rules


def multi_actor_completions(objs, G, base_slot, d_sub):
    """What two or three independently moving objects can look like in the missing panel; `objs`: the eight panels'
    objects on the grid. Follows `V2.check_multi_actor_grid`, but collects the outcomes."""
    lines, start = LINES_1D[d_sub], []
    for line in lines:
        acts = sorted([(o[0] - base_slot,) + tuple(o[1:]) for o in objs[line[0]]], key=lambda o: (o[3], o[2], o[1]), reverse=True)
        if len(acts) not in (2, 3) or len({(o[3], o[2], o[1]) for o in acts}) != len(acts):
            return set()
        start.append(acts)
    K = len(start[0])
    if any(len(a) != K for a in start):
        return set()
    seen = [objs[p] for p in (lines[0][1], lines[0][2], lines[1][1], lines[1][2], lines[2][1])]
    cells = [{o[0] - base_slot for o in s} for s in seen]
    out = set()
    for law in LAWS:
        options = []
        for k in range(K):
            mine = []
            for motion in ACTOR_MOTIONS[G]:
                for turn in V2.ACTOR_ANG_STEPS:
                    path = []
                    for a in (start[0][k], start[1][k], start[2][k]):
                        b = step_actor(a, G, motion, turn)
                        path += [b, step_actor(b, G, motion, turn)]
                    for st, objs_j, cells_j in zip(path[:5], seen, cells):
                        shown = (base_slot + st[0],) + st[1:] in objs_j
                        if law == "Collide_Occlude":
                            fits = shown if k == 0 else st[0] in cells_j
                        else:
                            fits = shown or (len(objs_j) < K and (st[0] not in cells_j or (K == 3 and len(objs_j) == 1)))
                        if not fits:
                            break
                    else:
                        mine.append(path)
            options.append(mine)
        for combo in itertools.product(*options):
            if all(render_actors_step([path[j] for path in combo], base_slot, law) == seen[j] for j in range(5)):
                out.add(render_actors_step([path[5] for path in combo], base_slot, law))
    return out


def completions(ctx, cfg):
    """Every panel that some rule set of this dataset puts into the missing place. Where one rule set allows several
    panels, two of them are returned, which is enough to see that the answer is not unique."""
    specs, out = COMP_SPECS[cfg], set()
    iso = lambda p, op: panel_isometry(p, cfg, op)
    if (ctx[7] == iso(ctx[1], "rot180") and ctx[6] == iso(ctx[2], "rot180") and ctx[5] == iso(ctx[3], "rot180")
            and ctx[4] == iso(ctx[4], "rot180")):
        out.add(iso(ctx[0], "rot180"))
    for col_op, row_op, _ in MANDALAS.values():
        if (ctx[2] == iso(ctx[0], col_op) and ctx[5] == iso(ctx[3], col_op)
                and ctx[6] == iso(ctx[0], row_op) and ctx[7] == iso(ctx[1], row_op)):
            out.add(iso(ctx[6], col_op))

    objs = [[extract_comp_objs(p, slots) for p in ctx] for _, slots, _ in specs]
    st = [[comp_to_uniform_state(o, slots[0]) for o in objs[ci]] for ci, (_, slots, _) in enumerate(specs)]
    free, fixed = free_channels(cfg), {}
    ok = {}
    for ci, ch in free:
        if all(s is not None for s in st[ci]):
            x = [s[ch] for s in st[ci]]
            for d in DIR_1D_SUBS:
                ok[(ci, ch), d] = line_values(specs[ci][2], ch, x, d)

    def panels(sets):
        """At most two of the panels whose channels take values from `sets`."""
        found = []
        for combo in itertools.islice(itertools.product(*sets.values()), 2):
            cur = [[frozenset([0]), 0, 0, 0, 0, 0] for _ in specs]
            for (ci, ch), v in zip(sets, combo):
                cur[ci][ch] = v
            found.append(assemble_panel([uniform_state_to_objs(tuple(c), specs[ci][1][0]) for ci, c in enumerate(cur)]))
        return found

    last = len(specs) - 1
    if specs[last][2] in ("grid2", "grid3"):
        G, base = (2 if specs[last][2] == "grid2" else 3), specs[last][1][0]
        for d in DIR_1D_SUBS:
            other = {c: ok.get((c, d), set()) for c in free if c[0] != last}
            if all(other.values()):
                for grid in multi_actor_completions(objs[last], G, base, d):
                    if len(specs) == 1:
                        out.add(grid)
                        continue
                    for combo in itertools.islice(itertools.product(*other.values()), 2):
                        state = (frozenset([0]),) + tuple(combo)
                        out.add(assemble_panel([uniform_state_to_objs(state, specs[0][1][0]), grid]))
    if any(s is None for comp in st for s in comp):
        return out

    for d in DIR_1D_SUBS:
        out.update(panels({c: ok[c, d] for c in free}))
        by_panel = [tuple(comp[p] for comp in st) for p in range(8)]
        for rule in coupled_steps(cfg):
            steps = [(l[i], l[i + 1]) for l in LINES_1D[d] for i in (0, 1)][:5]
            if all(by_panel[q][ci][ch] == v for p, q in steps for (ci, ch), v in rule(by_panel[p]).items()):
                fixed = rule(by_panel[LINES_1D[d][2][1]])
                out.update(panels({c: {fixed[c]} if c in fixed else ok[c, d] for c in free}))
    out.update(panels({c: ok[c, "row"] | ok[c, "col"] | joint_values(specs[c[0]][2], c[1], [s[c[1]] for s in st[c[0]]])
                       for c in free}))
    return out


def shapes_are_plain(states, cfg, dirs):
    """A quick look before `completions`: does every component's shape follow one of the two shape rules?"""
    return cfg == "stroke_overlay" or all(
        any(comp[8][TYPE] in line_values(None, TYPE, [s[TYPE] for s in comp[:8]], d) for d in dirs) for comp in states)


def solving_directions(panels, y, cfg):
    """Directions whose line rules, on the channels in which the candidates differ, leave exactly candidate y.
    None if a panel is not uniform (multi-actor puzzles, point symmetry)."""
    specs = COMP_SPECS[cfg]
    st = [[comp_to_uniform_state(extract_comp_objs(p, slots), slots[0]) for p in panels] for _, slots, _ in specs]
    if any(s is None for comp in st for s in comp):
        return None
    varied = [(ci, ch) for ci in range(len(specs)) for ch in range(6) if len({st[ci][8 + c][ch] for c in range(8)}) > 1]
    out = []
    for d_sub in DIR_1D_SUBS:
        left = [c for c in range(8)
                if all(valid_along(specs[ci][2], ch, [st[ci][p][ch] for p in range(8)] + [st[ci][8 + c][ch]], d_sub)
                       for ci, ch in varied)]
        if left == [y]:
            out.append(d_sub)
    return out


# ── Alternatives, drawn symmetrically ────────────────────────────────────────
def _symmetric_kernel(m, gap):
    """Symmetric doubly stochastic weights on the pairs with |a - b| >= gap (Sinkhorn), so that a uniform right
    value and its alternative are exchangeable."""
    w = [[1.0 if abs(a - b) >= gap else 0.0 for b in range(m)] for a in range(m)]
    for _ in range(400):
        s = [sum(row) ** 0.5 for row in w]
        w = [[w[a][b] / (s[a] * s[b]) for b in range(m)] for a in range(m)]
    return w


KERNELS = {(attr, gap): _symmetric_kernel(NVALS[attr], gap)
           for attr, gap in (("Type", 1), ("Size", 2), ("Size", 3), ("Color", 4))}


def alt_scalar(rng, attr, true, ctx, traps=(), gap=None, needed=False):
    """Another value, or None if no other value matches the right one in occurring in the context or not."""
    m = NVALS[attr]
    if attr == "Chirality":
        return 1 - true
    if attr == "Angle":  # quarter turns away: an eighth is hard to see on small glyphs
        weight = {(true + k) % 8: 1.0 for k in (2, 4, 6)}
    else:
        row = KERNELS[(attr, gap or {"Type": 1, "Size": 2, "Color": 4}[attr])][true]
        weight = {v: row[v] for v in range(m) if row[v] > 0}
    traps = sorted({t for t in traps if t in weight})
    if traps and rng.random() < 0.5:
        return rng.choice(traps)
    same = [v for v in sorted(weight) if (v in ctx) == (true in ctx)]
    pool = same or (sorted(weight) if needed else None)
    return rng.choices(pool, [weight[v] for v in pool])[0] if pool else None


def _pick_set(rng, cands, true, ctx):
    cands = sorted({c for c in cands if c and c != true and len(c) == len(true)}, key=sorted)
    same = [c for c in cands if (c in ctx) == (true in ctx)]
    return rng.choice(same or cands) if cands else None


def alt_cells(rng, kind, true, ctx, traps=()):
    """Another set of grid cells with the same number of objects, or None."""
    G = 2 if kind == "grid2" else 3
    traps = [t for t in traps if t and t != true and len(t) == len(true)]
    if traps and rng.random() < 0.5:
        return rng.choice(sorted(set(traps), key=sorted))
    moved = [grid_set_op(true, G, op)
             for op in ("rot90_cw", "rot90_ccw", "rot180", "flip_h", "flip_v", "ring_cw", "ring_ccw")]
    alt = _pick_set(rng, moved + list(ctx), true, ctx)
    return alt or _pick_set(rng, SPATIAL_CAT[(kind, "Proper")], true, ctx)


def alt_strokes(rng, true_part, group, ctx):
    """Another subset of one stroke group with the same number of strokes. An empty or full group has none."""
    subsets = [frozenset(s) for s in itertools.combinations(sorted(group), len(true_part))]
    return _pick_set(rng, subsets, true_part, {c & group for c in ctx})


# ── The eight candidates: 2 x 2 x 2 around the answer ────────────────────────
def build_candidates(rng, cfg, states, required, traps, bool_op=None, bool_inputs=None):
    """`states[ci][p]` for the nine panels; `required`: channels that must differ between candidates.
    Returns (candidates, y), or None if the answer has no usable alternative there."""
    specs = COMP_SPECS[cfg]
    ans = [states[ci][8] for ci in range(len(specs))]
    ctx = lambda ci, ch: [states[ci][p][ch] for p in range(8)]
    stroke = cfg == "stroke_overlay"

    # (ci, ch) or, on strokes, (0, "g", group index) -> alternative value; (0, "iso") -> flip or turn of all strokes
    axes = {}

    def add(key):
        ci, ch = key[0], key[1]
        if ch == "g":
            part = ans[0][0] & STROKE_GROUPS[key[2]]
            alt = alt_strokes(rng, part, STROKE_GROUPS[key[2]], ctx(0, 0))
        elif ch == 0:
            alt = alt_cells(rng, specs[ci][2], ans[ci][0], ctx(ci, 0), traps.get(key, ()))
        else:
            small = ch == SIZE and specs[ci][1][0] == 18  # the inner 2x2 grid: two size steps are under 2 pixels
            alt = alt_scalar(rng, ATTRS_V2[ch - 1], ans[ci][ch], ctx(ci, ch), traps.get(key, ()), 3 if small else None,
                             key in required)
        if alt is None:
            return False
        axes[key] = alt
        return True

    usable_groups = [g for g in range(3) if 1 <= len(ans[0][0] & STROKE_GROUPS[g]) <= 3] if stroke else []
    if bool_op is not None:
        # One alternative is what another operator gives. It replaces the whole set: if it replaced only a part, the
        # number of strokes in the rest would tell which operator is right.
        axes[(len(specs) - 1, 0)] = BOOL_OPS[rng.choice([op for op in sorted(BOOL_OPS) if op != bool_op])](*bool_inputs)
        usable_groups = []
        if stroke and rng.random() < 2 / 3:
            axes[(0, "iso")] = rng.choice(["rot90_cw", "rot90_ccw", "rot180", "flip_h", "flip_v"])
    for ci, ch in required:
        if stroke and ch == 0:
            if not usable_groups or not add((0, "g", rng.choice(usable_groups))):
                return None
        elif not add((ci, ch)):
            return None

    rest = [c for c in free_channels(cfg) if c not in axes and not (stroke and c[1] == 0)]
    rest += [(0, "g", g) for g in usable_groups if (0, "g", g) not in axes]
    rng.shuffle(rest)
    for key in rest:
        if len(axes) == 3:
            break
        if key[1] in (SIZE, COLOR) and sum(k[1] in (SIZE, COLOR) for k in axes) == 2:
            continue
        add(key)
    if len(axes) != 3:
        return None

    axes = list(axes.items())
    cands, bits_list = [], list(itertools.product((0, 1), repeat=3))
    rng.shuffle(bits_list)
    for bits in bits_list:
        cur = [list(s) for s in ans]
        for on, (key, alt) in zip(bits, axes):
            if on and key[1] == "g":
                cur[0][0] = (cur[0][0] - STROKE_GROUPS[key[2]]) | alt
            elif on and key[1] == "iso":
                cur[0][0] = stroke_set_op(cur[0][0], alt)
            elif on:
                cur[key[0]][key[1]] = alt
        cands.append(assemble_panel([uniform_state_to_objs(tuple(cur[ci]), specs[ci][1][0]) for ci in range(len(specs))]))
    return cands, bits_list.index((0, 0, 0))


def too_small(cands, cfg):
    """Would two candidates look alike at 80x80? Decided from all eight together, so it says nothing about the right one.
    The inner 2x2 grid needs size 1, and size 2 if colour differs there; thin strokes need size 1 if colour differs."""
    if cfg not in ("in_distribute_four_out_center_single", "stroke_overlay"):
        return False
    objs = [[o for o in c if o[0] >= 18] for c in cands]
    recoloured = len({frozenset(o[COLOR] for o in c) for c in objs}) > 1
    return min(o[SIZE] for c in objs for o in c) < (cfg != "stroke_overlay") + recoloured


def required_channels(rng, regime, sub, cfg, states, d_sub):
    """Channels that must differ for the candidates to test the rule; None if this sample has none."""
    specs, free = COMP_SPECS[cfg], free_channels(cfg)
    along = lambda c, d: valid_along(specs[c[0]][2], c[1], channel(states, *c), d)
    if regime == "Single_Axis_2D":
        moving = [c for c in free if any(len({states[c[0]][p][c[1]] for p in line}) > 1 for line in LINES_1D[d_sub])]
        return [rng.choice(moving)] if moving else None
    if regime == "Row_Col_2D_Split":
        rows = [c for c in free if along(c, "row") and not along(c, "col")]
        cols = [c for c in free if along(c, "col") and not along(c, "row")]
        return [rng.choice(rows), rng.choice(cols)] if rows and cols else None
    if regime == "Row_Col_2D_Joint":
        joint = [c for c in free if not along(c, "row") and not along(c, "col")]
        return [rng.choice(joint)] if joint else None
    if regime == "Coupled_Conditional":
        grid_ci = len(specs) - 1
        return {
            "Color_Steers_Angle": [(0, 4)],
            "Chirality_Steers_Motion": [(grid_ci, 0)],
            "Comp0_Switches_Comp1": [(1, 0 if specs[-1][2] == "grid2" else 4)],
            "Twist_Swap": [],  # every channel is exchanged between the components
        }[sub]
    return []


# ── Global symmetry ──────────────────────────────────────────────────────────
def _dihedral_images(panel, cfg):
    """The eight images of a panel: the panel and the panel after a quarter turn, each under the identity, both flips
    and the half turn. Where a quarter turn would leave the layout, the glyphs turn in place. The flips come last, so
    that both halves are closed under them and the candidates do not show which half is the untouched panel's."""
    if cfg in ("left_center_single_right_center_single", "up_center_single_down_center_single"):
        turned = tuple(o[:4] + orient_op(o[4], o[5], "rot90_cw") for o in panel)
    else:
        turned = panel_isometry(panel, cfg, "rot90_cw")
    return [q for p in (panel, turned) for q in [p] + [panel_isometry(p, cfg, op) for op in KLEIN]]


FREE_STROKES = [s for s in SPATIAL_CAT[("stroke12", "Proper")]
                if len(set(_dihedral_images(uniform_state_to_objs((s, 0, 0, 0, 0, 0), 22), "stroke_overlay"))) == 8]


def _random_panel(rng, cfg):
    comps = []
    for _, slots, kind in COMP_SPECS[cfg]:
        if kind == "stroke12":
            # a random image, so that the drawn sets are equally likely in all eight orientations
            s = rng.choice(FREE_STROKES)
            for op in rng.choice(((), ("rot90_cw",), ("rot180",), ("rot90_ccw",))) + rng.choice(((), ("flip_h",))):
                s = stroke_set_op(s, op)
            comps.append(uniform_state_to_objs((s, 0, rng.randrange(6), rng.randrange(10), 0, 0), slots[0]))
        else:
            s = frozenset([0]) if kind == "single" else rng.choice(SPATIAL_CAT[(kind, "Rotate_90")])
            comps.append(uniform_state_to_objs(
                (s, rng.randrange(5), rng.randrange(6), rng.randrange(10), rng.randrange(8), rng.randrange(2)), slots[0]))
    return assemble_panel(comps)


def sample_global(rng, cfg, sub):
    P = [_random_panel(rng, cfg) for _ in range(5)]
    iso = lambda p, op: panel_isometry(p, cfg, op)
    if sub == "Point_Sym_180":
        centre = V2._sample_self_rot180_panel(rng, cfg)
        ctx = [P[0], P[1], P[2], P[3], centre, iso(P[3], "rot180"), iso(P[2], "rot180"), iso(P[1], "rot180")]
        answer_op, d_sub = "rot180", "global_point"
    else:
        col_op, row_op, d_sub = MANDALAS[sub]
        ctx = [P[0], P[1], iso(P[0], col_op), P[2], P[3], iso(P[2], col_op), iso(P[0], row_op), iso(P[1], row_op)]
        answer_op = next(op for op in KLEIN if op not in (col_op, row_op))
    answer = iso(P[0], answer_op)
    cands = _dihedral_images(P[0], cfg)
    rng.shuffle(cands)
    return ctx, cands, cands.index(answer), d_sub


def global_subrule(rng, cfg, turn):
    """The answer is flip_h, flip_v or rot180 of panel 0 in equal shares; half of the rot180 share is point
    symmetry where the layout has room for a centre panel that is symmetric itself."""
    op = KLEIN[turn % 3]
    if op == "rot180" and (turn // 3) % 2 == 0 and V2._sample_self_rot180_panel(rng, cfg) is not None:
        return "Point_Sym_180"
    return rng.choice([s for s, (c, r, _) in MANDALAS.items() if op not in (c, r)])


# ── Multi-actor tracking ─────────────────────────────────────────────────────
TYPE_SWAPS = [dict([(a, b), (b, a), (c, d), (d, c), (e, e)])
              for e in range(5)
              for a, b, c, d in (lambda r: [(r[0], r[1], r[2], r[3]), (r[0], r[2], r[1], r[3]), (r[0], r[3], r[1], r[2])])(
                  [t for t in range(5) if t != e])]


def sample_multi_actor(rng, cfg, d_sub, law, collide):
    """As in v2, with two changes: `collide` fixes whether two actors meet in the answer panel (then there are
    three actors, so that every law leaves at least one object), and the alternatives are symmetric."""
    specs = COMP_SPECS[cfg]
    grid_ci = len(specs) - 1
    G = 2 if specs[grid_ci][2] == "grid2" else 3
    base_slot = specs[grid_ci][1][0]
    K = 3 if collide else (2 if G == 2 else rng.choice([2, 3]))
    lines = LINES_1D[d_sub]
    for _ in range(400):
        motion = [rng.choice(ACTOR_MOTIONS[G]) for _ in range(K)]
        if len(set(motion)) < 2:
            continue
        turn = [rng.choice([0, 1, 2, -1, -2]) for _ in range(K)]
        step = lambda acts: [step_actor(a, G, motion[k], turn[k]) for k, a in enumerate(acts)]
        panels, law_seen = [], False
        for li in range(3):
            types, sizes = rng.sample(range(5), K), [rng.randint(1, 5) for _ in range(K)]
            cols = ([rng.randint(6, 9), rng.randint(0, 3)] if K == 2
                    else [rng.randint(7, 9), rng.randint(3, 5), rng.randint(0, 2)])
            for _ in range(40):
                cells = rng.sample(range(G * G), K)
                a0 = [(cells[k], types[k], sizes[k], cols[k], rng.randrange(8), rng.randrange(2)) for k in range(K)]
                a1 = step(a0)
                a2 = step(a1)
                n1, n2 = len({a[0] for a in a1}), len({a[0] for a in a2})
                if li == 0 and n1 == K and n2 == K:
                    continue
                if li == 2 and n2 != (2 if collide else K):
                    continue
                break
            else:
                break
            panels.append([render_actors_step(a, base_slot, law) for a in (a0, a1, a2)])
            if li < 2 and len({tuple(render_actors_step(a, base_slot, lw) for a in (a1, a2)) for lw in LAWS}) == len(LAWS):
                law_seen = True
        if len(panels) < 3 or not law_seen:
            continue
        true = panels[2][2]

        if collide:
            alt = render_actors_step(a2, base_slot, rng.choice([lw for lw in LAWS if lw != law]))
        else:
            wrong = [render_actors_step([step_actor(a1[0], G, m, turn[0])] + a2[1:], base_slot, law)
                     for m in ACTOR_MOTIONS[G] if m != motion[0]]
            wrong = [w for w in wrong if w != true and len(w) == K]
            if not wrong:
                continue
            alt = rng.choice(wrong)
        if not alt or alt == true:
            continue
        turn_by, flip = rng.choice([(0, 1), (4, 0), (2, 0), (-2, 0)])
        swap = rng.choice(TYPE_SWAPS)

        comp0 = [()] * 9
        if len(specs) == 2:
            rule = lambda attr, *names: sample_1d_scalar_triples(rng, attr, rng.choice(names))
            tr = [rule("Type", "Constant", "Distribute_Three"), rule("Size", "Constant"),
                  rule("Color", "Constant", "Progression"), rule("Angle", "Constant", "Angle_Step"),
                  rule("Chirality", "Constant")]
            for li in range(3):
                for si, p in enumerate(lines[li]):
                    comp0[p] = uniform_state_to_objs((frozenset([0]),) + tuple(t[li][si] for t in tr), specs[0][1][0])
        grid9 = [None] * 9
        for li in range(3):
            for si, p in enumerate(lines[li]):
                grid9[p] = assemble_panel([comp0[p], panels[li][si]])
        cands, bits_list = [], list(itertools.product((0, 1), repeat=3))
        rng.shuffle(bits_list)
        for b0, b1, b2 in bits_list:
            objs = [(p, swap[t] if b2 else t, s, c, (a + turn_by * b1) % 8, h ^ (flip * b1))
                    for p, t, s, c, a, h in (alt if b0 else true)]
            cands.append(assemble_panel([comp0[8], objs]))
        if len(set(cands)) == 8:
            return grid9[:8], cands, bits_list.index((0, 0, 0))
    return None


# ── One verified puzzle ──────────────────────────────────────────────────────
def generate_one_puzzle_v2(rng, cfg, forced_regime=None, forced_dir_sub=None, turn=None):
    """`turn` cycles through what has to be balanced inside a regime (answer operation, collision, operator)."""
    pool = applicable_regimes_for_cfg(cfg)
    regime = forced_regime if forced_regime in pool else rng.choice(pool)
    turn = rng.randrange(1 << 20) if turn is None else turn
    specs = COMP_SPECS[cfg]
    d_1d = forced_dir_sub if forced_dir_sub in DIR_1D_SUBS else rng.choice(
        ["row", "row", "col", "col", "diag", "diag", "antidiag_dl", "antidiag_ur"])
    while True:
        d_sub = d_1d
        if regime == "Multi_Actor_Tracking":
            sub = LAWS[(turn // 2) % 2]
            res = sample_multi_actor(rng, cfg, d_sub, sub, collide=turn % 2 == 0)
            if res is None:
                continue
            ctx, cands, y = res
            if completions(ctx, cfg) != {cands[y]}:
                continue
        elif regime == "Global_Symmetry":
            sub = global_subrule(rng, cfg, turn)
            ctx, cands, y, d_sub = sample_global(rng, cfg, sub)
            if completions(ctx, cfg) != {cands[y]}:
                continue
        else:
            bool_op = bool_inputs = None
            if regime == "Single_Axis_2D":
                states, hints, sub = V2._sample_single_axis_puzzle(rng, cfg, d_sub)
            elif regime == "Row_Col_2D_Split":
                states, hints, sub = V2._sample_2d_split_puzzle(rng, cfg)
                d_sub = "2d_row_col"
            elif regime == "Row_Col_2D_Joint":
                states, hints, sub = V2._sample_2d_joint_puzzle(rng, cfg)
                d_sub = "2d_row_col"
            elif regime == "Coupled_Conditional":
                states, hints, sub = V2._sample_coupled_puzzle(rng, cfg, d_sub)
            else:
                states, hints, sub = V2._sample_boolean_overlay_puzzle(rng, cfg, d_sub)
                if sub != sorted(BOOL_OPS)[turn % 3]:
                    continue
                last = LINES_1D[d_sub][2]
                bool_op, bool_inputs = sub, (states[-1][last[0]][0], states[-1][last[1]][0])
                if len({op(*bool_inputs) for op in BOOL_OPS.values()} | set(bool_inputs) | {frozenset()}) < 6:
                    continue  # the three operators must give three new, non-empty sets
            if sub == "Type_Couples_Size":
                continue
            if sub != "Twist_Swap" and not shapes_are_plain(states, cfg, [d_sub] if d_sub in LINES_1D else ["row", "col"]):
                continue
            grid9 = [assemble_panel([uniform_state_to_objs(tuple(states[ci][p]), specs[ci][1][0])
                                     for ci in range(len(specs))]) for p in range(9)]
            if completions(grid9[:8], cfg) != {grid9[8]}:
                continue
            required = required_channels(rng, regime, sub, cfg, states, d_sub)
            if required is None:
                continue
            traps = {}
            if regime in ("Coupled_Conditional", "Row_Col_2D_Joint"):  # what a line rule would predict
                traps = {(ci, ch): v for ci, h in hints.items() for ch, v in h.items() if ch not in (SIZE, COLOR)
                         or (ci, ch) in required}
            built = build_candidates(rng, cfg, states, required, traps, bool_op, bool_inputs)
            if built is None:
                continue
            cands, y = built
            ctx = grid9[:8]
        panels = list(ctx) + list(cands)
        if len(set(cands)) != 8 or too_small(cands, cfg):
            continue

        found = oracle_solve_v2(panels, cfg)
        if [c for c in range(8) if found[c]] != [y]:
            continue
        if regime not in ("Single_Axis_2D", "Stroke_Boolean_Overlay"):
            if regime not in found[y] or "Single_Axis_2D" in found[y]:
                continue
            if solving_directions(panels, y, cfg):
                continue
        found = oracle_solve_v2(transpose_puzzle(panels), cfg)
        if [c for c in range(8) if found[c]] != [y]:
            continue
        return panels, y, cfg, {
            "regime": REGIMES.index(regime), "subrule": SUBRULES.index(sub),
            "dir": DIR_NAMES.index(SUB_TO_MAIN[d_sub]), "dir_sub": DIR_SUB_NAMES.index(d_sub)}


def regime_shares():
    """layout -> {regime: share}: every regime a seventh of the dataset, every layout an eighth (iterative
    proportional fitting on the regimes that each layout allows)."""
    share = {c: {r: 1.0 for r in dict.fromkeys(applicable_regimes_for_cfg(c))} for c in CONSTELLATIONS}
    for _ in range(2000):
        for r in REGIMES:
            total = sum(share[c].get(r, 0.0) for c in CONSTELLATIONS)
            for c in CONSTELLATIONS:
                if r in share[c]:
                    share[c][r] *= len(CONSTELLATIONS) / len(REGIMES) / total
        for c in CONSTELLATIONS:
            total = sum(share[c].values())
            share[c] = {r: v / total for r, v in share[c].items()}
    return share


REGIME_SHARES = regime_shares()


def schedule(cfg, n):
    """The regimes of a layout's first n puzzles: always the one furthest behind its share."""
    made, out = collections.Counter(), []
    for i in range(n):
        reg = max(REGIME_SHARES[cfg], key=lambda r: REGIME_SHARES[cfg][r] * (i + 1) - made[r])
        made[reg] += 1
        out.append(reg)
    return out


def _gen_cfg_batch(args):
    cfg, n_need, seed_i, start = args  # `start` puzzles of this split and layout come from earlier batches
    rng = random.Random(seed_i)
    plan = schedule(cfg, start + n_need)
    dirs = ["row", "row", "col", "col", "diag", "diag", "antidiag_dl", "antidiag_ur"]
    out, seen = [], set()
    made = collections.Counter(plan[:start])
    while len(out) < n_need:
        reg = plan[start + len(out)]
        turn = made[reg]
        # directions advance once per cycle of `turn`, so that the two are balanced together
        puzzle = generate_one_puzzle_v2(rng, cfg, reg, dirs[(turn + turn // 6) % 8], turn)
        key = context_key_v2(puzzle[0])
        if key in seen:
            continue
        seen.add(key)
        made[reg] += 1
        out.append(puzzle)
    return out


def write_dataset(out_dir, counts, seed, workers):
    import numpy as np
    from multiprocessing import Pool

    t0 = time.time()
    chunk = 100  # small tasks, so that slow layouts do not hold up the pool
    tasks = []
    for s, n_per in counts.items():
        for cfg in CONSTELLATIONS:
            n_buf = n_per + max(16, n_per // 40)
            tasks += [(s, cfg, min(chunk, n_buf - i), i) for i in range(0, n_buf, chunk)]
    with Pool(workers) as pool:
        batches = pool.map(_gen_cfg_batch, [(cfg, n, seed + 10007 * i, start) for i, (_, cfg, n, start) in enumerate(tasks)],
                           chunksize=1)
    seen, splits = set(), {s: collections.defaultdict(list) for s in counts}
    for (s, cfg, _, _), batch in zip(tasks, batches):
        for puzzle in batch:
            key = context_key_v2(puzzle[0])
            if key not in seen and len(splits[s][cfg]) < counts[s]:
                seen.add(key)
                splits[s][cfg].append(puzzle)
    for s, n_per in counts.items():
        assert all(len(splits[s][cfg]) == n_per for cfg in CONSTELLATIONS), f"{s}: too few puzzles after deduplication"
    splits = {s: [p for cfg in CONSTELLATIONS for p in splits[s][cfg]] for s in counts}
    print(f"Generated {sum(map(len, splits.values()))} puzzles in {time.time() - t0:.1f}s", flush=True)

    therm, n_check = 10, 24

    def arrays(data):
        n, maxobj = len(data), max(len(p) for panels, _, _, _ in data for p in panels)
        vals = np.full((n, 16, maxobj, 6), -1, dtype=np.int16)
        comp = np.full((n, 16, maxobj), -1, dtype=np.int8)
        target = np.zeros((n_check, 2, 6 * therm + N_POS))
        for i, (panels, y, cfg, _) in enumerate(data):
            for p, panel in enumerate(panels):
                for j, o in enumerate(panel):
                    vals[i, p, j], comp[i, p, j] = o, V2._comp_of_v2(cfg, o[0])
            if i < n_check:
                for ci, slots, _ in COMP_SPECS[cfg]:
                    target[i, ci] = V2._facet_target_v2(extract_comp_objs(panels[8 + y], slots), therm, N_POS)
        out = {"vals": vals, "comp": comp, "check_target_v2": target,
               "y": np.array([d[1] for d in data], dtype=np.int16),
               "ncomp": np.array([len(COMP_SPECS[d[2]]) for d in data], dtype=np.int8),
               "cfg": np.array([CONSTELLATIONS.index(d[2]) for d in data], dtype=np.int8)}
        out.update({k: np.array([d[3][k] for d in data], dtype=np.int8) for k in ("regime", "subrule", "dir", "dir_sub")})
        return out

    meta = {
        "name": NAME, "schema_version": 2, "version": VERSION, "source": "data_prep/generate_iraven_iq_v2_1.py",
        "seed": seed, "therm": therm, "n_cols": 3, "n_ctx": 8, "n_pos": N_POS, "n_obj_cols": 6,
        "obj_cols": ["pos", "type", "size", "color", "angle", "chirality"], "attrs_v2": list(ATTRS_V2),
        "nvals": [5, 6, 10], "nvals_v2": [NVALS[a] for a in ATTRS_V2], "constellations": CONSTELLATIONS,
        "regimes": REGIMES, "subrules": SUBRULES, "directions": DIR_NAMES, "dir_subs": DIR_SUB_NAMES,
        "facet_weights": {"plain": 266528, "copy": 272768}, "budget": 266528,
        "budget_from": "facet model, without copy links",
        "slots": sorted({o[0] for panels, _, _, _ in splits["train"] for p in panels for o in p}),
    }
    os.makedirs(out_dir, exist_ok=True)
    for path, names in ((f"{NAME}.npz", ("train", "sel", "unseen")), (f"{NAME}_test.npz", ("test",))):
        path = os.path.join(out_dir, path)
        np.savez_compressed(path, meta=json.dumps(meta), **{f"{s}_{k}": v for s in names for k, v in arrays(splits[s]).items()})
        print(f"Wrote {path}", flush=True)


def self_test(n_per_cfg, seed):
    t0, regimes, subs = time.time(), collections.Counter(), collections.Counter()
    hits = total = 0
    for i, cfg in enumerate(CONSTELLATIONS):
        for panels, y, _, m in _gen_cfg_batch((cfg, n_per_cfg, seed + i, 0)):
            top = mode_heuristic_v2(panels[8:])
            hits += (y in top) / len(top)
            total += 1
            regimes[REGIMES[m["regime"]]] += 1
            subs[SUBRULES[m["subrule"]]] += 1
    print(f"{total} puzzles generated and verified in {time.time() - t0:.1f}s; mode shortcut {100 * hits / total:.1f}%")
    print(dict(regimes))
    print(dict(subs))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--out", default="experiments/baselines/data")
    ap.add_argument("--n-train", type=int, default=3000, help="puzzles per constellation")
    ap.add_argument("--n-sel", type=int, default=300)
    ap.add_argument("--n-unseen", type=int, default=1000)
    ap.add_argument("--n-test", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.self_test or not args.write:
        self_test(60, args.seed)
    if args.write:
        write_dataset(args.out, {"train": args.n_train, "sel": args.n_sel, "unseen": args.n_unseen, "test": args.n_test},
                      args.seed, args.workers)


if __name__ == "__main__":
    main()
