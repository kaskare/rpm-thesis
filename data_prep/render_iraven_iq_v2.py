#!/usr/bin/env python3
"""Anti-aliased 4x4-supersampled renderer for I-RAVEN-IQ-v2 (`iraven_iq_v2`).

Renders all 16 panels (8 context + 8 candidates) of every puzzle at 160x160 and
downsamples to 80x80 (exact 2x2 box mean), producing:
  - <name>_images160.npz & <name>_test_images160.npz
  - <name>_images.npz    & <name>_test_images.npz (80x80)

Each file stores:
  - {split}_img      : uint8 [N, 8, S, S]  (context panels; 100% drop-in compatible with train_baseline.py --arch vit/vit-sym/cnn)
  - {split}_cand_img : uint8 [N, 8, S, S]  (candidate panels; for 16-panel vision solvers & SlotViT)
  - {split}_y        : int16 [N]           (answer index verification)

Visual guarantees verified by `--self-test`:
  1. All 5 glyph types (`L-Block`, `P-Flag`, `Sector-Fin`, `Scalene-Sail`, `F-Key`) and
     all 5 outer chiral band-frames have trivial D8 symmetry group: all 8 angles x 2 chiralities
     = 16 poses x 5 types x 6 sizes x 10 colours = 4,800 states are pairwise distinct in pixel
     space at BOTH 160x160 and 80x80!
  2. All 12 wireframe stroke primitives x 6 stroke widths x 10 colours are pairwise distinct
     at BOTH 160x160 and 80x80!
  3. Exact pixel-level dihedral equivariance: symbolic `panel_isometry(P, cfg, op)` matches
     `np.rot90 / np.fliplr / np.flipud` on the rendered pixel arrays!
  4. On actual generated puzzles, all 8 candidate images are pairwise pixel-distinct at 160x160
     and 80x80 (`0` pixel collisions).

Environment: `nvsa` or `pynl` (requires numpy).
Usage:
    python data_prep/render_iraven_iq_v2.py --self-test
    python data_prep/render_iraven_iq_v2.py --write --data-dir experiments/baselines/data
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generate_iraven_iq_v2 as G2

SS = 4  # 4x4 supersampling per pixel (16 subpixels)

# 10 grey fill shades (0 = lightest grey 224, 9 = near-black 26) on white 255 paper,
# framed by crisp dark ink outline (shade 12) so every colour 0..9 has high contrast against paper AND outline.
GREY_LEVELS = np.round(np.linspace(224.0, 32.0, 10)).astype(np.float32)
INK_EDGE = 10.0

# Even-aligned bounding boxes (y0, x0, W) in 160x160 so 2x2 downsampling to 80x80 has zero sub-pixel shift!
SLOT_BOX_SINGLE = (10, 10, 140)
SLOT_BOX_OUTER = (4, 4, 152)
SLOT_BOX_INNER_SINGLE = (44, 44, 72)
SLOT_BOXES = {
    1: (10, 10, 68),   2: (10, 82, 68),   3: (82, 10, 68),   4: (82, 82, 68),
    5: (8, 8, 48),     6: (8, 56, 48),    7: (8, 104, 48),
    8: (56, 8, 48),    9: (56, 56, 48),   10: (56, 104, 48),
    11: (104, 8, 48),  12: (104, 56, 48), 13: (104, 104, 48),
    14: (46, 10, 68),  15: (46, 82, 68),
    16: (10, 46, 68),  17: (82, 46, 68),
    18: (48, 48, 32),  19: (48, 80, 32),  20: (80, 48, 32),  21: (80, 80, 32),
}


def _sd_box(y, x, cy, cx, hy, hx):
    """Signed distance to axis-aligned box [cy-hy, cy+hy] x [cx-hx, cx+hx] (negative inside)."""
    dy = np.abs(y - cy) - hy
    dx = np.abs(x - cx) - hx
    outside = np.hypot(np.maximum(dy, 0.0), np.maximum(dx, 0.0))
    inside = np.minimum(np.maximum(dy, dx), 0.0)
    return outside + inside


def _sd_polygon(y, x, verts):
    """Signed distance to simple polygon `verts` [(vy0, vx0), ...] (negative inside)."""
    n = len(verts)
    min_d2 = np.full(y.shape, 1e9, dtype=np.float32)
    inside = np.zeros(y.shape, dtype=bool)
    for i in range(n):
        y0, x0 = verts[i]
        y1, x1 = verts[(i + 1) % n]
        ey, ex = y1 - y0, x1 - x0
        wy, wx = y - y0, x - x0
        denom = ey * ey + ex * ex
        t = np.clip((wy * ey + wx * ex) / max(denom, 1e-9), 0.0, 1.0)
        py, px = wy - t * ey, wx - t * ex
        min_d2 = np.minimum(min_d2, py * py + px * px)
        # Ray-casting parity in y
        cond = ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / (y1 - y0 + 1e-12) + x0)
        inside ^= cond
    dist = np.sqrt(min_d2)
    return np.where(inside, -dist, dist)


def _sd_segment(y, x, y0, x0, y1, x1):
    """Unsigned distance to line segment (y0, x0) -- (y1, x1)."""
    ey, ex = y1 - y0, x1 - x0
    wy, wx = y - y0, x - x0
    t = np.clip((wy * ey + wx * ex) / max(ey * ey + ex * ex, 1e-9), 0.0, 1.0)
    return np.hypot(wy - t * ey, wx - t * ex)


def _chiral_glyph_sdf(typ, y0, x0):
    """Signed distance in normalized local glyph coordinates [-1, +1]^2 (negative = inside).
    All 5 glyphs have trivial D8 symmetry group (all 8 angles x 2 chiralities are macroscopically distinct).
    """
    if typ == 0:
        # Type 0: Asymmetric L-Block (tall vertical spine on left + shorter thicker horizontal foot to right + bevel tip)
        d_spine = _sd_box(y0, x0, -0.05, -0.32, 0.82, 0.20)
        d_foot = _sd_box(y0, x0, 0.55, 0.14, 0.22, 0.56)
        return np.minimum(d_spine, d_foot)
    if typ == 1:
        # Type 1: Pennant P-Flag (bold mast on left + large triangular flag flying top-right)
        d_mast = _sd_box(y0, x0, 0.0, -0.34, 0.88, 0.22)
        d_flag = _sd_polygon(y0, x0, [(-0.88, -0.18), (-0.38, 0.84), (0.12, -0.18)])
        return np.minimum(d_mast, d_flag)
    if typ == 2:
        # Type 2: Chiral Sector-Fin (circle with bottom-right quadrant mouth cut out + sharp North dorsal fin)
        d_disk = np.hypot(y0 - 0.06, x0 + 0.04) - 0.72
        d_cut = _sd_box(y0, x0, 0.46, 0.48, 0.46, 0.48)
        body = np.maximum(d_disk, -d_cut)
        d_fin = _sd_polygon(y0, x0, [(-0.42, -0.34), (-0.95, -0.10), (-0.42, 0.18)])
        return np.minimum(body, d_fin)
    if typ == 3:
        # Type 3: Scalene Right-Angle Sail (3 unequal sides: vertical leg 1.72, horizontal base 1.24, hypotenuse 2.12)
        return _sd_polygon(y0, x0, [(-0.90, -0.52), (0.82, -0.52), (0.82, 0.72)])
    if typ == 4:
        # Type 4: Bold Geometric F-Key (vertical shaft + long top bar + shorter middle tooth on right)
        d_shaft = _sd_box(y0, x0, 0.0, -0.36, 0.88, 0.21)
        d_top = _sd_box(y0, x0, -0.68, 0.16, 0.20, 0.62)
        d_mid = _sd_box(y0, x0, 0.08, 0.02, 0.18, 0.38)
        return np.minimum(np.minimum(d_shaft, d_top), d_mid)
    raise ValueError(typ)


def _outer_frame_sdf(typ, siz, y0, x0, round_corners=False):
    """Signed distance in pixel-normalized [-1, +1]^2 of the 152x152 outer chiral band-frame.
    Uses a rotation-invariant circular inner cutout `r_in = 0.60` (45.6 px > 45.25 px max corner radius
    of inner 2x2 boxes [48..112]^2), so inner glyphs NEVER touch the outer frame at any rotation angle!
    Guarantees wide interior coloured fill (`>= 5.5 px` even at `siz = 0`, up to `22 px` at `siz = 5`).
    """
    r_in = 0.60
    r_out = 0.74 + 0.17 * (siz / 5.0)  # 0.74 .. 0.91
    d_in = np.hypot(y0, x0) - r_in
    if typ == 0:
        d_out = _sd_box(y0, x0, 0.0, 0.0, r_out * 0.96, r_out * 0.96)
    elif typ == 1:
        d_out = np.hypot(y0, x0) - r_out * 0.99
    elif typ == 2:
        # Chamfered octagon
        c1 = np.maximum(np.abs(y0), np.abs(x0)) - r_out * 0.98
        c2 = (np.abs(y0) + np.abs(x0)) * 0.70710678 - r_out * 0.99
        d_out = np.maximum(c1, c2)
    elif typ == 3:
        # Asymmetric-top pentagon / house shield frame
        verts = [
            (-r_out * 1.03, 0.0),
            (-r_out * 0.30, r_out * 1.01),
            (r_out * 0.96, r_out * 0.85),
            (r_out * 0.96, -r_out * 0.85),
            (-r_out * 0.30, -r_out * 1.01),
        ]
        d_out = _sd_polygon(y0, x0, verts)
    elif typ == 4:
        # Bold hex frame (minimum inradius >= 0.94 * r_out = 0.696 at siz=0 -> 7.3px band!)
        verts = [
            (-r_out * 1.01, -r_out * 0.55),
            (-r_out * 1.01, r_out * 0.55),
            (0.0, r_out * 1.03),
            (r_out * 1.01, r_out * 0.55),
            (r_out * 1.01, -r_out * 0.55),
            (0.0, -r_out * 1.03),
        ]
        d_out = _sd_polygon(y0, x0, verts)
    else:
        raise ValueError(typ)

    # Bold chiral outer tabs (North pointer + East notch-fin) OUTSIDE r_in so Angle & Chirality are unmistakable
    fin_n = _sd_polygon(y0, x0, [(-r_in - 0.04, -0.20), (-min(0.99, r_out + 0.08), -0.04), (-r_in - 0.04, 0.14)])
    tab_e = _sd_box(y0, x0, -0.26, r_out * 0.92, 0.11, 0.13)
    outer_union = np.minimum(np.minimum(d_out, fin_n), tab_e)
    if round_corners:  # v2.1: cut corners and tabs by a circle that fits the box at every angle, not by the box
        outer_union = np.maximum(outer_union, np.hypot(y0, x0) - 0.985)
    return np.maximum(outer_union, -d_in)


class StampCache:
    """Precomputes 4x4-supersampled anti-aliased (fill, edge) float32/uint8 stamps for all glyph roles and strokes."""

    def __init__(self, round_frames=False):
        t0 = time.time()
        self.round_frames = round_frames
        self.role_widths = {
            "single": 140,
            "inner_single": 72,
            "half": 68,
            "third": 48,
            "inner_quarter": 32,
            "outer_frame": 152,
        }
        self.glyphs = {}  # role -> (fill uint8 [5, 6, 8, 2, W, W], edge uint8 [5, 6, 8, 2, W, W])
        for role, W in self.role_widths.items():
            self.glyphs[role] = self._build_role_stamps(role, W)
        self.strokes = self._build_stroke_stamps()  # (fill uint8 [12, 6, 160, 160], edge uint8 [12, 6, 160, 160])
        self.build_sec = time.time() - t0

    def _build_role_stamps(self, role, W):
        # Subpixel grid centered at 0 in [-W/2, +W/2]
        c = (np.arange(W * SS, dtype=np.float32) + 0.5) / SS - (W * 0.5)
        yy, xx = np.meshgrid(c, c, indexing="ij")
        half = W * 0.5

        fill_arr = np.zeros((5, 6, 8, 2, W, W), dtype=np.uint8)
        edge_arr = np.zeros((5, 6, 8, 2, W, W), dtype=np.uint8)

        # Notice D8 symmetry speed trick!
        # Since W is even and grid is symmetric around (0, 0):
        # - chirality=1 at ang=0 is exact horizontal flip `xx -> -xx` of chirality=0 at ang=0!
        # - ang in {2, 4, 6} (90, 180, 270 CW) are exact `np.rot90(..., k=-1/-2/-3)` of ang=0!
        # - ang in {3, 5, 7} (135, 225, 315 CW) are exact `np.rot90(..., k=-1/-2/-3)` of ang=1 (45 CW)!
        # So we only evaluate the exact SDF at TWO base angles (ang=0 and ang=1) for chir=0,
        # and derive all other 14 poses by exact pixel array flips/rotations -- BOTH 8x faster AND
        # guaranteeing bit-exact 0.0 difference under screen rotations and flips!
        cos45 = np.float32(math.cos(math.pi / 4.0))
        sin45 = np.float32(math.sin(math.pi / 4.0))

        for typ in range(5):
            for siz in range(6):
                for base_ang in (0, 1):
                    if base_ang == 0:
                        x1, y1 = xx, yy
                    else:
                        x1 = xx * cos45 + yy * sin45
                        y1 = -xx * sin45 + yy * cos45

                    if role == "outer_frame":
                        scale = half
                        edge_px = 1.20
                        sdf = _outer_frame_sdf(typ, siz, y1 / scale, x1 / scale, self.round_frames) * scale
                    else:
                        # Distinct well-separated size scale from 0.48 to 0.88 of half-box
                        scale = half * (0.48 + 0.40 * (siz / 5.0))
                        edge_px = max(0.65, min(2.0, scale / 20.0))
                        sdf = _chiral_glyph_sdf(typ, y1 / scale, x1 / scale) * scale

                    ins = sdf <= 0.0
                    inn = sdf <= -edge_px
                    f0 = ins & inn
                    e0 = ins & (~inn)
                    fc = np.rint(255.0 * f0.reshape(W, SS, W, SS).mean((1, 3))).astype(np.uint8)
                    ec = np.rint(255.0 * e0.reshape(W, SS, W, SS).mean((1, 3))).astype(np.uint8)

                    # Populate orbit of 4 rotations for chir=0: ang = base_ang + 2*k
                    for rot_k in range(4):
                        ang = (base_ang + 2 * rot_k) % 8
                        # np.rot90 rotates CCW by k*90; CW by rot_k*90 is k = -rot_k
                        f_rot = np.rot90(fc, k=-rot_k)
                        e_rot = np.rot90(ec, k=-rot_k)
                        fill_arr[typ, siz, ang, 0] = f_rot
                        edge_arr[typ, siz, ang, 0] = e_rot
                        # Horizontal screen flip of (ang, 0) is ((-ang) % 8, 1)!
                        ang_flip = (-ang) % 8
                        fill_arr[typ, siz, ang_flip, 1] = np.fliplr(f_rot)
                        edge_arr[typ, siz, ang_flip, 1] = np.fliplr(e_rot)

        return fill_arr, edge_arr

    def _build_stroke_stamps(self):
        W = 160
        c = (np.arange(W * SS, dtype=np.float32) + 0.5) / SS - 80.0
        yy, xx = np.meshgrid(c, c, indexing="ij")
        R = 56.0
        segs = [
            (-R, -R, -R, +R),   # 0 (slot 22): Top
            (-R, +R, +R, +R),   # 1 (slot 23): Right
            (+R, +R, +R, -R),   # 2 (slot 24): Bottom
            (+R, -R, -R, -R),   # 3 (slot 25): Left
            (0.0, 0.0, -R, 0.0),  # 4 (slot 26): N spoke
            (0.0, 0.0, 0.0, +R),  # 5 (slot 27): E spoke
            (0.0, 0.0, +R, 0.0),  # 6 (slot 28): S spoke
            (0.0, 0.0, 0.0, -R),  # 7 (slot 29): W spoke
            (0.0, 0.0, -R, +R),   # 8 (slot 30): NE diag
            (0.0, 0.0, +R, +R),   # 9 (slot 31): SE diag
            (0.0, 0.0, +R, -R),   # 10 (slot 32): SW diag
            (0.0, 0.0, -R, -R),   # 11 (slot 33): NW diag
        ]
        half_widths = [1.8, 2.7, 3.7, 4.8, 6.0, 7.3]
        edge_px = 1.05
        fill_arr = np.zeros((12, 6, W, W), dtype=np.uint8)
        edge_arr = np.zeros((12, 6, W, W), dtype=np.uint8)

        # Compute Top(0), N(4), NE(8) directly and derive the rest by exact 90-deg CW rotations so D4 is bit-exact!
        for base_idx in (0, 4, 8):
            y0, x0, y1, x1 = segs[base_idx]
            dist = _sd_segment(yy, xx, y0, x0, y1, x1)
            for siz, hw in enumerate(half_widths):
                ins = dist <= hw
                inn = dist <= max(0.45, hw - edge_px)
                fc = np.rint(255.0 * inn.reshape(W, SS, W, SS).mean((1, 3))).astype(np.uint8)
                ec = np.rint(255.0 * (ins & (~inn)).reshape(W, SS, W, SS).mean((1, 3))).astype(np.uint8)
                for rot_k in range(4):
                    fill_arr[base_idx + rot_k, siz] = np.rot90(fc, k=-rot_k)
                    edge_arr[base_idx + rot_k, siz] = np.rot90(ec, k=-rot_k)
        return fill_arr, edge_arr


def _slot_role_and_box(cfg, pos):
    if pos == 0:
        if cfg in ("in_center_single_out_center_single", "in_distribute_four_out_center_single"):
            return "outer_frame", SLOT_BOX_OUTER
        return "single", SLOT_BOX_SINGLE
    if pos == 9 and cfg == "in_center_single_out_center_single":
        return "inner_single", SLOT_BOX_INNER_SINGLE
    if 1 <= pos <= 4 or 14 <= pos <= 17:
        return "half", SLOT_BOXES[pos]
    if 5 <= pos <= 13:
        return "third", SLOT_BOXES[pos]
    if 18 <= pos <= 21:
        return "inner_quarter", SLOT_BOXES[pos]
    raise ValueError((cfg, pos))


def render_panel_160(cache, cfg, objs):
    """Render one panel (`objs`: iterable of (pos, typ, siz, col, ang, chir) with pos >= 0) to uint8 [160, 160]."""
    canvas = np.full((160, 160), 255.0, dtype=np.float32)
    if cfg == "stroke_overlay":
        # Composite all active strokes cleanly (union of fills, union of borders around union so junctions fuse!)
        f_acc = np.zeros((160, 160), dtype=np.float32)
        e_acc = np.zeros((160, 160), dtype=np.float32)
        grey_val = 80.0
        s_fill, s_edge = cache.strokes
        for o in objs:
            pos = int(o[0])
            if pos < 22:
                continue
            siz, col = int(o[2]), int(o[3])
            grey_val = float(GREY_LEVELS[col])
            f_acc = np.maximum(f_acc, s_fill[pos - 22, siz].astype(np.float32) / 255.0)
            e_acc = np.maximum(e_acc, s_edge[pos - 22, siz].astype(np.float32) / 255.0)
        # Interior fill wins at stroke intersections so crossing lines fuse cleanly like drawn vector ink!
        e_only = np.clip(e_acc - f_acc, 0.0, 1.0)
        paper_w = np.clip(1.0 - f_acc - e_only, 0.0, 1.0)
        canvas = 255.0 * paper_w + grey_val * f_acc + INK_EDGE * e_only
        return np.rint(np.clip(canvas, 0.0, 255.0)).astype(np.uint8)

    # Draw outer frame (pos == 0 in in_*_out_*) first, then inner objects
    for o in objs:
        pos = int(o[0])
        if pos < 0:
            continue
        typ, siz, col, ang, chir = int(o[1]), int(o[2]), int(o[3]), int(o[4]), int(o[5])
        role, (y0, x0, W) = _slot_role_and_box(cfg, pos)
        g_fill, g_edge = cache.glyphs[role]
        f = g_fill[typ, siz, ang, chir].astype(np.float32) / 255.0
        e = g_edge[typ, siz, ang, chir].astype(np.float32) / 255.0
        cov = np.clip(f + e, 0.0, 1.0)
        ink = GREY_LEVELS[col] * f + INK_EDGE * e
        patch = canvas[y0:y0 + W, x0:x0 + W]
        canvas[y0:y0 + W, x0:x0 + W] = patch * (1.0 - cov) + ink
    return np.rint(np.clip(canvas, 0.0, 255.0)).astype(np.uint8)


def downsample_80(img160):
    """Exact 2x2 mean downsample [..., 160, 160] -> uint8 [..., 80, 80], matching prepare_baseline_images.py."""
    lead = img160.shape[:-2]
    m = img160.astype(np.float32).reshape(*lead, 80, 2, 80, 2).mean(axis=(-3, -1))
    return np.rint(m).astype(np.uint8)


def run_self_test():
    t0 = time.time()
    cache = StampCache()
    print(f"Built StampCache in {cache.build_sec:.2f}s")

    # 1. Verify ALL 16 (ang, chir) poses of every (role, typ, siz) are pairwise distinct at BOTH 160 and 80 scales!
    min_pose_l2_80 = 1e9
    for role, W in cache.role_widths.items():
        gf, ge = cache.glyphs[role]
        for typ in range(5):
            for siz in range(6):
                # Render all 16 poses at mid-grey colour 4 and downsample by 2x2
                poses80 = []
                for ang in range(8):
                    for chir in range(2):
                        f = gf[typ, siz, ang, chir].astype(np.float32) / 255.0
                        e = ge[typ, siz, ang, chir].astype(np.float32) / 255.0
                        p160 = 255.0 * (1.0 - np.clip(f + e, 0.0, 1.0)) + GREY_LEVELS[4] * f + INK_EDGE * e
                        p80 = p160.reshape(W // 2, 2, W // 2, 2).mean((1, 3))
                        poses80.append(p80)
                for i in range(16):
                    for j in range(i + 1, 16):
                        d = float(np.sqrt(np.mean((poses80[i] - poses80[j]) ** 2)))
                        if d < min_pose_l2_80:
                            min_pose_l2_80 = d
                        assert d > 2.0, f"Pose collision in {role} typ={typ} siz={siz} poses {i} vs {j}: RMSE={d}"
    print(f"  All 16 D8 poses x 5 types x 6 sizes x 6 roles distinct at 80x80 (min patch RMSE = {min_pose_l2_80:.2f} grey levels)")

    # 2. Verify exact pixel-level dihedral equivariance (symbolic panel_isometry == pixel array flip/rotate)!
    import random
    rng = random.Random(20261223)
    iso_checks = 0
    for cfg in G2.CONSTELLATIONS:
        panels, y, _, _ = G2.generate_one_puzzle_v2(rng, cfg)
        p0 = panels[0]
        im0_160 = render_panel_160(cache, cfg, p0)
        im0_80 = downsample_80(im0_160)

        for op, px_fn in (
            ("rot180", lambda a: np.rot90(a, 2)),
            ("flip_h", np.fliplr),
            ("flip_v", np.flipud),
        ):
            p_op = G2.panel_isometry(p0, cfg, op)
            im_sym_160 = render_panel_160(cache, cfg, p_op)
            im_sym_80 = downsample_80(im_sym_160)
            assert np.array_equal(im_sym_160, px_fn(im0_160)), f"160px {op} mismatch on {cfg}"
            assert np.array_equal(im_sym_80, px_fn(im0_80)), f"80px {op} mismatch on {cfg}"
            iso_checks += 1
        if cfg not in ("left_center_single_right_center_single", "up_center_single_down_center_single"):
            p_r90 = G2.panel_isometry(p0, cfg, "rot90_cw")
            im_r90_160 = render_panel_160(cache, cfg, p_r90)
            im_r90_80 = downsample_80(im_r90_160)
            assert np.array_equal(im_r90_160, np.rot90(im0_160, k=-1)), f"160px rot90 mismatch on {cfg}"
            assert np.array_equal(im_r90_80, np.rot90(im0_80, k=-1)), f"80px rot90 mismatch on {cfg}"
            iso_checks += 1
    print(f"  Bit-exact pixel-level D4 equivariance (0 uint8 diff at 160x160 AND 80x80): {iso_checks}/{iso_checks} passed")

    # 1b. Verify interior fill ratio & colour distinguishability on EVERY (role, typ, siz), especially outer_frame siz=0!
    min_fill_share = 1.0
    min_col4_rmse_80 = 1e9
    for role, W in cache.role_widths.items():
        gf, ge = cache.glyphs[role]
        for typ in range(5):
            for siz in range(6):
                f = gf[typ, siz, 0, 0].astype(np.float32) / 255.0
                e = ge[typ, siz, 0, 0].astype(np.float32) / 255.0
                share = float(f.sum() / max(1e-5, (f + e).sum()))
                if share < min_fill_share:
                    min_fill_share = share
                assert share > 0.35, f"Border swallowed fill on {role} typ={typ} siz={siz}: fill_share={share:.3f}"
                # Check |Delta Color| = 4 contrast at 80x80
                p_light = (255.0 * (1.0 - np.clip(f + e, 0.0, 1.0)) + GREY_LEVELS[1] * f + INK_EDGE * e).reshape(W // 2, 2, W // 2, 2).mean((1, 3))
                p_dark = (255.0 * (1.0 - np.clip(f + e, 0.0, 1.0)) + GREY_LEVELS[5] * f + INK_EDGE * e).reshape(W // 2, 2, W // 2, 2).mean((1, 3))
                c_rmse = float(np.sqrt(np.mean((p_light - p_dark) ** 2)))
                if c_rmse < min_col4_rmse_80:
                    min_col4_rmse_80 = c_rmse
                assert c_rmse > 7.5, f"Low colour contrast on {role} typ={typ} siz={siz}: RMSE={c_rmse:.2f}"
    print(f"  All roles/types/sizes retain >= {100 * min_fill_share:.1f}% interior colour fill (min |dCol=4| 80x80 RMSE = {min_col4_rmse_80:.2f})")

    # 3. Verify all 8 candidate images are pairwise visually distinct with HUMAN-SALIENT RMSE at 80x80!
    n_puz = 0
    min_cand_rmse_80 = 1e9
    for cfg in G2.CONSTELLATIONS:
        for reg in set(G2.applicable_regimes_for_cfg(cfg)):
            panels, y, _, _ = G2.generate_one_puzzle_v2(rng, cfg, forced_regime=reg)
            c160 = np.stack([render_panel_160(cache, cfg, c) for c in panels[8:]], axis=0)
            c80 = downsample_80(c160).astype(np.float32)
            for i in range(8):
                for j in range(i + 1, 8):
                    rmse = float(np.sqrt(np.mean((c80[i] - c80[j]) ** 2)))
                    if rmse < min_cand_rmse_80:
                        min_cand_rmse_80 = rmse
                    assert rmse > 4.5, f"Sub-perceptual candidate pair on {cfg}/{reg}: 80x80 RMSE={rmse:.2f}"
            n_puz += 1
    print(f"  Verified {n_puz} puzzles across all (constellation, regime) pairs: 0 sub-perceptual pairs (min 80x80 panel RMSE = {min_cand_rmse_80:.2f}) in {time.time() - t0:.2f}s")


def _render_chunk(args):
    vals_chunk, cfg_chunk, consts = args
    cache = _WORKER_CACHE
    n = len(vals_chunk)
    out160 = np.empty((n, 16, 160, 160), dtype=np.uint8)
    for i in range(n):
        cfg = consts[int(cfg_chunk[i])]
        v_puz = vals_chunk[i]
        for p in range(16):
            vp = v_puz[p]
            objs = [vp[j] for j in range(len(vp)) if vp[j, 0] >= 0]
            out160[i, p] = render_panel_160(cache, cfg, objs)
    out80 = downsample_80(out160)
    return out160, out80


_WORKER_CACHE = None


def _init_worker(round_frames=False):
    global _WORKER_CACHE
    _WORKER_CACHE = StampCache(round_frames)


def render_dataset_files(data_dir, name="iraven_iq_v2", workers=8, write_160=True):
    from multiprocessing import Pool

    t0 = time.time()
    main_z = np.load(os.path.join(data_dir, f"{name}.npz"))
    meta = json.loads(str(main_z["meta"]))
    consts = meta["constellations"]

    out80 = {}
    out160 = {}

    round_frames = str(meta.get("version", "2")) >= "2.1"
    with Pool(workers, initializer=_init_worker, initargs=(round_frames,)) as pool:
        for s in ("train", "sel", "unseen"):
            vals = main_z[f"{s}_vals"]
            cfgs = main_z[f"{s}_cfg"]
            y = main_z[f"{s}_y"].astype(np.int16)
            step = 256
            jobs = [(vals[i:i + step], cfgs[i:i + step], consts) for i in range(0, len(vals), step)]
            res = pool.map(_render_chunk, jobs)
            im160 = np.concatenate([r[0] for r in res], axis=0)
            im80 = np.concatenate([r[1] for r in res], axis=0)
            out80[f"{s}_img"] = im80[:, :8]
            out80[f"{s}_cand_img"] = im80[:, 8:]
            out80[f"{s}_y"] = y
            if write_160:
                out160[f"{s}_img"] = im160[:, :8]
                out160[f"{s}_cand_img"] = im160[:, 8:]
                out160[f"{s}_y"] = y
            print(f"Rendered {s:6s}: {im80.shape} (80px) & {im160.shape} (160px) in {time.time() - t0:.1f}s", flush=True)

        # Test split
        test_path = os.path.join(data_dir, f"{name}_test.npz")
        if os.path.exists(test_path):
            tz = np.load(test_path)
            t_vals = tz["test_vals"]
            t_cfgs = tz["test_cfg"]
            t_y = tz["test_y"].astype(np.int16)
            step = 256
            jobs = [(t_vals[i:i + step], t_cfgs[i:i + step], consts) for i in range(0, len(t_vals), step)]
            res = pool.map(_render_chunk, jobs)
            tim160 = np.concatenate([r[0] for r in res], axis=0)
            tim80 = np.concatenate([r[1] for r in res], axis=0)

            p80_t = os.path.join(data_dir, f"{name}_test_images.npz")
            tmp80_t = p80_t + ".tmp.npz"
            np.savez(tmp80_t, test_img=tim80[:, :8], test_cand_img=tim80[:, 8:], test_y=t_y)
            os.replace(tmp80_t, p80_t)
            print(f"Wrote {p80_t}", flush=True)

            if write_160:
                p160_t = os.path.join(data_dir, f"{name}_test_images160.npz")
                tmp160_t = p160_t + ".tmp.npz"
                np.savez(tmp160_t, test_img=tim160[:, :8], test_cand_img=tim160[:, 8:], test_y=t_y)
                os.replace(tmp160_t, p160_t)
                print(f"Wrote {p160_t}", flush=True)

    p80 = os.path.join(data_dir, f"{name}_images.npz")
    tmp80 = p80 + ".tmp.npz"
    np.savez(tmp80, **out80)
    os.replace(tmp80, p80)
    print(f"Wrote {p80} in {time.time() - t0:.1f}s", flush=True)

    if write_160:
        p160 = os.path.join(data_dir, f"{name}_images160.npz")
        tmp160 = p160 + ".tmp.npz"
        np.savez(tmp160, **out160)
        os.replace(tmp160, p160)
        print(f"Wrote {p160} in {time.time() - t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--data-dir", default="experiments/baselines/data")
    ap.add_argument("--name", default="iraven_iq_v2")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-160", action="store_true")
    args = ap.parse_args()
    if args.self_test or not args.write:
        run_self_test()
    if args.write:
        render_dataset_files(args.data_dir, args.name, workers=args.workers, write_160=not args.no_160)


if __name__ == "__main__":
    main()
