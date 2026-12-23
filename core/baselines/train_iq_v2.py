#!/usr/bin/env python3
"""Track 1 Symbolic & Self-Attention Solvers for I-RAVEN-IQ-v2 (`iraven_iq_v2`).

Compatible with Python 3.7 and PyTorch 1.11 (conda env `nvsa`).
All architectures are matched to the same parameter budget (default 266,528 weights, scalable via `--scale`)
and never see candidate panels during training (pure generative prediction of missing panel (2, 2)).

Architectures (`--arch`):
  1. mlp-v2             Flattened (8 context panels x 34 slots x 32 codes) -> shared slot bottleneck
                        -> 3-layer LayerNorm ReLU MLP -> 34x32 slot-bound generative logits.
  2. gnn-v2             All-to-all object MPNN (3 layers) with 2D spatial & D8 circular harmonics
                        + per-slot query nodes for panel (2, 2) -> slot-bound generative logits.
  3. attr-silo-tf       Strict Factorized Silo Transformer (45 transpose panel-pair orbits + same_slot,
                        but zero cross-attribute and zero cross-component attention). Tests Bottleneck B1.
  4. comp-silo-tf       Component-Isolated Slot-Facet Transformer (attributes interact within each component,
                        but comp 0 and comp 1 are isolated). Tests Bottleneck B2 (`Comp0_Switches`, `Twist_Swap`).
  5. panel-mean-tf-sym  Whole-Panel 2D-Symmetric Facet Transformer trained with legacy panel-averaged
                        thermometer MSE target instead of slot-bound decoding. Tests Bottleneck A (binding).
  6. slot-facet-tf-pure Textbook Pre-Norm Transformer over whole-panel slot-facet tokens (absolute cell IDs,
                        zero pairwise attention biases) -> slot-bound generative logits.
  7. slot-facet-tf-abs  Whole-Panel Cross-Component Slot-Facet Transformer with absolute 3x3 cell IDs,
                        81 directed panel-pair biases, structural biases, D8 circular & 2D spatial harmonics,
                        and slot-bound generative decoding.
  8. slot-facet-tf-sym  Flagship Whole-Panel 2D-Symmetric Slot-Facet Transformer: exact outer 3x3 matrix
                        transpose invariance (45 Ravanbakhsh cell-pair orbits + 6 cell orbits), cross-component
                        & cross-attribute workspace, D8 circular & 34-slot spatial harmonics, and slot-bound
                        generative decoding.
  9. attr-silo-lines, slot-facet-lines   One rule, any line direction: the network of 3 or 8 reads the matrix five times
                        with the same weights, along the rows, the columns, the diagonals and both orders of the
                        antidiagonals, always as if the rule ran along the rows. Every reading proposes the missing panel,
                        and a learned gate per slot and attribute mixes the five proposals (`LineViews`). The cells of a
                        reading are named. With the suffix `-x` the two complete lines are exchangeable instead, which also
                        makes the model exactly invariant to transposition.
"""
import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

N_POS_V2 = 34
SPLIT_LOGITS = (1, 5, 6, 10, 8, 2)  # occ(1), type(5), size(6), color(10), angle(8), chirality(2) -> 32

POS_MAP_V2 = {
    "center_single": [0],
    "distribute_four": [1, 2, 3, 4],
    "distribute_nine": [5, 6, 7, 8, 9, 10, 11, 12, 13],
    "left_center_single_right_center_single": [14, 15],
    "up_center_single_down_center_single": [16, 17],
    "in_center_single_out_center_single": [0, 9],
    "in_distribute_four_out_center_single": [0, 18, 19, 20, 21],
    "stroke_overlay": [22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33],
}

SLOT_COMP_BY_CFG = {
    "center_single": {0: 0},
    "distribute_four": {1: 0, 2: 0, 3: 0, 4: 0},
    "distribute_nine": {i: 0 for i in range(5, 14)},
    "left_center_single_right_center_single": {14: 0, 15: 1},
    "up_center_single_down_center_single": {16: 0, 17: 1},
    "in_center_single_out_center_single": {0: 0, 9: 1},
    "in_distribute_four_out_center_single": {0: 0, 18: 1, 19: 1, 20: 1, 21: 1},
    "stroke_overlay": {i: 0 for i in range(22, 34)},
}


def _build_transpose_orbits():
    cell_orbits = {}
    cell_map = []
    for p in range(9):
        r, c = divmod(p, 3)
        canon = (min(r, c), max(r, c))
        if canon not in cell_orbits:
            cell_orbits[canon] = len(cell_orbits)
        cell_map.append(cell_orbits[canon])

    pair_orbits = {}
    pair_map = np.zeros((9, 9), dtype=np.int64)
    for p1 in range(9):
        r1, c1 = divmod(p1, 3)
        for p2 in range(9):
            r2, c2 = divmod(p2, 3)
            k1 = ((r1, c1), (r2, c2))
            k2 = ((c1, r1), (c2, r2))
            canon = k1 if k1 <= k2 else k2
            if canon not in pair_orbits:
                pair_orbits[canon] = len(pair_orbits)
            pair_map[p1, p2] = pair_orbits[canon]
    assert len(cell_orbits) == 6 and len(pair_orbits) == 45
    return cell_map, pair_map


CELL_ORBIT_LIST, PAIR_ORBIT_NP = _build_transpose_orbits()

# The five line directions of the dataset (LINES_1D in data_prep/generate_iraven_iq_v2.py): three lines each, the question last
LINE_VIEWS = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8),  # rows
    (0, 3, 6, 1, 4, 7, 2, 5, 8),  # columns
    (1, 5, 6, 3, 7, 2, 0, 4, 8),  # diagonals
    (0, 5, 7, 2, 4, 6, 1, 3, 8),  # antidiagonals, downwards
    (0, 7, 5, 6, 4, 2, 3, 1, 8),  # antidiagonals, upwards
)


def cell_tables(cells):
    """Which cells, and which ordered pairs of cells, share their weights: (cell -> class, pair -> class)."""
    if cells == "transpose":
        return CELL_ORBIT_LIST, PAIR_ORBIT_NP
    if cells == "named":
        return list(range(9)), np.arange(81).reshape(9, 9)
    assert cells == "lines"       # rows 1 and 2 exchangeable
    swap = [3, 4, 5, 0, 1, 2, 6, 7, 8]
    cell, pair, names = [min(c, swap[c]) for c in range(9)], np.zeros((9, 9), dtype=np.int64), {}
    cell = [sorted(set(cell)).index(c) for c in cell]
    for a in range(9):
        for b in range(9):
            pair[a, b] = names.setdefault(min((a, b), (swap[a], swap[b])), len(names))
    return cell, pair


def _build_slot_geom_34():
    """8D 2D geometric features [cy, cx, cy^2-cx^2, 2*cy*cx, r2, dy, dx, kind_flag] for universal slots 0..33."""
    g = np.zeros((N_POS_V2, 8), dtype=np.float32)
    # 2x2 grids: slots 1..4 and 18..21
    for base, kf in ((1, 0.5), (18, 0.5)):
        for idx in range(4):
            y = -1.0 if (idx // 2) == 0 else 1.0
            x = -1.0 if (idx % 2) == 0 else 1.0
            g[base + idx] = [y, x, y * y - x * x, 2.0 * y * x, 1.0, 0.0, 0.0, kf]
    # 3x3 grid: slots 5..13
    for idx in range(9):
        y = float((idx // 3) - 1)
        x = float((idx % 3) - 1)
        g[5 + idx] = [y, x, y * y - x * x, 2.0 * y * x, 0.5 * (y * y + x * x), 0.0, 0.0, 0.5]
    # left/right (14, 15) & up/down (16, 17)
    g[14] = [0.0, -1.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.25]
    g[15] = [0.0, 1.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.25]
    g[16] = [-1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.25]
    g[17] = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.25]
    # 12 wireframe strokes (22..33): midpoint (cy, cx) + unit direction vector (dy, dx)
    stroke_specs = [
        (-1.0, 0.0, 0.0, 1.0),    # 22: Top
        (0.0, 1.0, 1.0, 0.0),     # 23: Right
        (1.0, 0.0, 0.0, -1.0),    # 24: Bottom
        (0.0, -1.0, -1.0, 0.0),   # 25: Left
        (-0.5, 0.0, -1.0, 0.0),   # 26: N spoke
        (0.0, 0.5, 0.0, 1.0),     # 27: E spoke
        (0.5, 0.0, 1.0, 0.0),     # 28: S spoke
        (0.0, -0.5, 0.0, -1.0),   # 29: W spoke
        (-0.5, 0.5, -0.70710678, 0.70710678),   # 30: NE
        (0.5, 0.5, 0.70710678, 0.70710678),     # 31: SE
        (0.5, -0.5, 0.70710678, -0.70710678),   # 32: SW
        (-0.5, -0.5, -0.70710678, -0.70710678), # 33: NW
    ]
    for i, (y, x, dy, dx) in enumerate(stroke_specs):
        g[22 + i] = [y, x, y * y - x * x, 2.0 * y * x, 0.5 * (y * y + x * x), dy, dx, 1.0]
    return g


SLOT_GEOM_NP = _build_slot_geom_34()


def _build_d8_harmonics():
    """8D circular harmonics for (angle in 0..7, chirality in 0..1) -> [8, 2, 8]:
    [cos a, sin a, cos 2a, sin 2a, cos 3a, sin 3a, cos 4a, 1 - 2*chir].
    """
    tbl = np.zeros((8, 2, 8), dtype=np.float32)
    for a in range(8):
        th = a * (math.pi / 4.0)
        for ch in range(2):
            tbl[a, ch] = [
                math.cos(th), math.sin(th),
                math.cos(2.0 * th), math.sin(2.0 * th),
                math.cos(3.0 * th), math.sin(3.0 * th),
                math.cos(4.0 * th), 1.0 - 2.0 * ch,
            ]
    return tbl


D8_HARM_NP = _build_d8_harmonics()


def therm(v, T):
    return (torch.arange(T, device=v.device) < v.unsqueeze(-1)).float()


# ── Dataset Wrapper with Precomputed Slot Labels & Constellation Buckets ─────
class DataV2:
    """Holds one split of I-RAVEN-IQ-v2 on GPU/CPU with dense 34-slot panel labels [N, 16, 34, 6]."""

    def __init__(self, z, split, meta, dev):
        self.m = meta
        self.dev = dev
        self.vals = torch.as_tensor(z[f"{split}_vals"].astype(np.int64), device=dev)  # [N, 16, M, 6]
        self.comp = torch.as_tensor(z[f"{split}_comp"].astype(np.int64), device=dev)  # [N, 16, M]
        self.y = z[f"{split}_y"].astype(np.int64)
        self.y_dev = torch.as_tensor(self.y, device=dev)
        self.ncomp = z[f"{split}_ncomp"].astype(np.int64)
        self.cfg = z[f"{split}_cfg"].astype(np.int64)
        self.cfg_dev = torch.as_tensor(self.cfg, device=dev)
        self.regime = z[f"{split}_regime"].astype(np.int64) if f"{split}_regime" in z else None
        self.subrule = z[f"{split}_subrule"].astype(np.int64) if f"{split}_subrule" in z else None
        self.dir = z[f"{split}_dir"].astype(np.int64) if f"{split}_dir" in z else None
        self.dir_sub = z[f"{split}_dir_sub"].astype(np.int64) if f"{split}_dir_sub" in z else None

        # Precompute dense per-slot labels: [N, 16, 34, 6] -> (occ, type, size, color, angle, chirality)
        N, P, M, _ = self.vals.shape
        slot_lab = torch.zeros((N, P, N_POS_V2, 6), dtype=torch.long, device=dev)
        b_idx, p_idx, m_idx = torch.nonzero(self.vals[..., 0] >= 0, as_tuple=True)
        pos_valid = self.vals[b_idx, p_idx, m_idx, 0]
        attrs_valid = self.vals[b_idx, p_idx, m_idx, 1:]  # [K, 5]
        ones = torch.ones((len(b_idx), 1), dtype=torch.long, device=dev)
        slot_lab[b_idx, p_idx, pos_valid] = torch.cat([ones, attrs_valid], dim=1)
        self.slot_lab = slot_lab  # [N, 16, 34, 6]

        # Valid layout slot masks [8, 34] and slot-to-comp [8, 34]
        consts = meta["constellations"]
        lmask = np.zeros((len(consts), N_POS_V2), dtype=bool)
        scomp = np.full((len(consts), N_POS_V2), -1, dtype=np.int64)
        self.cfg_slots = []
        for ci, cname in enumerate(consts):
            sl = POS_MAP_V2[cname]
            self.cfg_slots.append(torch.tensor(sl, dtype=torch.long, device=dev))
            lmask[ci, sl] = True
            for s, comp_id in SLOT_COMP_BY_CFG[cname].items():
                scomp[ci, s] = comp_id
        self.layout_masks = torch.tensor(lmask, dtype=torch.bool, device=dev)
        self.slot_comp_tbl = torch.tensor(scomp, dtype=torch.long, device=dev)

        self.keep = np.ones(N, dtype=bool)
        self._rebuild_buckets()

    def _rebuild_buckets(self):
        self.indices = np.flatnonzero(self.keep)
        self.by_cfg = {}
        for c in range(len(self.m["constellations"])):
            idx_c = np.flatnonzero(self.keep & (self.cfg == c))
            if len(idx_c) > 0:
                self.by_cfg[c] = idx_c

    def restrict(self, keep_mask):
        self.keep = keep_mask
        self._rebuild_buckets()

    def clone_transposed(self):
        """Outer 3x3 matrix transpose on the 8 context panels: (0, 3, 6, 1, 4, 7, 2, 5); candidates unchanged."""
        other = copy.copy(self)
        tp = torch.tensor([0, 3, 6, 1, 4, 7, 2, 5, 8, 9, 10, 11, 12, 13, 14, 15], dtype=torch.long, device=self.dev)
        other.vals = self.vals[:, tp]
        other.comp = self.comp[:, tp]
        other.slot_lab = self.slot_lab[:, tp]
        return other

    def answer_slot_labels(self, idx_t):
        p_ans = 8 + self.y_dev[idx_t]
        return self.slot_lab[idx_t, p_ans]  # [B, 34, 6]

    def candidate_slot_labels(self, idx_t):
        return self.slot_lab[idx_t, 8:16]   # [B, 8, 34, 6]

    def panel_mean_target(self, panel_vals, panel_comp):
        """Legacy-style panel-averaged thermometer code per component [B, 2, 6*T + 34] for `panel-mean-tf-sym`."""
        T = self.m["therm"]
        B_ = panel_vals.shape[0]
        outs = []
        for k_val in (0, 1):
            sel = (panel_vals[..., 0] >= 0) & (panel_comp == k_val)
            cnt = sel.sum(1)
            w = sel.float() / cnt.clamp(min=1)[:, None].float()
            codes = [(therm(panel_vals[..., a].clamp(min=0), T) * w[..., None]).sum(1) for a in (1, 2, 3, 4, 5)]
            occ = torch.zeros(B_, N_POS_V2, device=panel_vals.device)
            occ.scatter_add_(1, panel_vals[..., 0].clamp(min=0), sel.float())
            outs.append(torch.cat(codes + [therm(cnt, T), (occ > 0).float()], dim=1))
        return torch.stack(outs, dim=1)  # [B, 2, 94]


# ── Generative Slot-Bound Loss, Log-Likelihood Scoring & Exact Decoding ──────
def slot_generative_loss(logits_34, target_lab_34, valid_mask_34):
    """Negative log-likelihood of target panel's slot states over valid layout slots:
      logits_34     : [B, 34, 32]
      target_lab_34 : [B, 34, 6] (occ, type, size, color, angle, chirality)
      valid_mask_34 : [B, 34] bool
    """
    occ_logit = logits_34[..., 0]
    attr_logits = torch.split(logits_34[..., 1:], SPLIT_LOGITS[1:], dim=-1)
    occ_t = target_lab_34[..., 0].float()
    loss_occ = F.binary_cross_entropy_with_logits(occ_logit[valid_mask_34], occ_t[valid_mask_34])
    occ_mask = valid_mask_34 & (target_lab_34[..., 0] == 1)
    if not occ_mask.any():
        return loss_occ
    loss_attr = 0.0
    for j, al in enumerate(attr_logits):
        loss_attr = loss_attr + F.cross_entropy(al[occ_mask], target_lab_34[..., j + 1][occ_mask])
    return loss_occ + loss_attr


def slot_candidate_nll(logits_34, cand_lab_8_34, valid_mask_34):
    """Compute exact generative NLL per candidate c in 0..7: returns [B, 8] (lower = more likely)."""
    B_ = logits_34.shape[0]
    occ_logit = logits_34[:, None, :, 0].expand(B_, 8, N_POS_V2)  # [B, 8, 34]
    attr_logp = [F.log_softmax(al, dim=-1) for al in torch.split(logits_34[..., 1:], SPLIT_LOGITS[1:], dim=-1)]

    occ_c = cand_lab_8_34[..., 0].float()  # [B, 8, 34]
    vm = valid_mask_34[:, None, :].expand(B_, 8, N_POS_V2)
    nll = F.binary_cross_entropy_with_logits(occ_logit, occ_c, reduction="none") * vm.float()  # [B, 8, 34]

    occ_on = (cand_lab_8_34[..., 0] == 1) & vm  # [B, 8, 34]
    for j, lp in enumerate(attr_logp):
        # lp: [B, 34, V] -> expand to [B, 8, 34, V], gather at cand_lab_8_34[..., j+1]
        lp_exp = lp[:, None, :, :].expand(B_, 8, N_POS_V2, lp.shape[-1])
        idx_v = cand_lab_8_34[..., j + 1].clamp(min=0).unsqueeze(-1)
        picked_lp = torch.gather(lp_exp, -1, idx_v).squeeze(-1)  # [B, 8, 34]
        nll = nll - picked_lp * occ_on.float()
    return nll.sum(dim=-1)  # [B, 8]


def slot_exact_match(logits_34, target_lab_34, valid_mask_34):
    """Decode slot-bound predictions by argmax/threshold and check exact panel equality across all layout slots."""
    pred_occ = (logits_34[..., 0] > 0).long()
    true_occ = target_lab_34[..., 0]
    ok = (pred_occ == true_occ) | (~valid_mask_34)
    attr_logits = torch.split(logits_34[..., 1:], SPLIT_LOGITS[1:], dim=-1)
    for j, al in enumerate(attr_logits):
        pa = al.argmax(dim=-1)
        ta = target_lab_34[..., j + 1]
        ok = ok & ((pa == ta) | (true_occ != 1) | (~valid_mask_34))
    return ok.all(dim=-1)  # [B] bool


# ── Model 1: MLP-v2 ──────────────────────────────────────────────────────────
def encode_slot_32(slot_lab_ctx):
    """slot_lab_ctx: [B, 8, 34, 6] -> [B, 8, 34, 32] float (occ + masked one-hots of 5 attributes)."""
    occ = slot_lab_ctx[..., 0:1].float()
    ohs = [
        F.one_hot(slot_lab_ctx[..., 1].clamp(min=0), 5).float() * occ,
        F.one_hot(slot_lab_ctx[..., 2].clamp(min=0), 6).float() * occ,
        F.one_hot(slot_lab_ctx[..., 3].clamp(min=0), 10).float() * occ,
        F.one_hot(slot_lab_ctx[..., 4].clamp(min=0), 8).float() * occ,
        F.one_hot(slot_lab_ctx[..., 5].clamp(min=0), 2).float() * occ,
    ]
    return torch.cat([occ] + ohs, dim=-1)


class MLPV2(nn.Module):
    def __init__(self, h, d_slot=12, dropout=0.0):
        super().__init__()
        self.slot_enc = nn.Linear(32, d_slot)
        d_in = 8 * N_POS_V2 * d_slot + 8
        self.net = nn.Sequential(
            nn.Linear(d_in, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h, N_POS_V2 * 32),
        )

    def forward(self, slot_x32, cfg_id):
        # slot_x32: [B, 8, 34, 32]
        dt = self.slot_enc.weight.dtype
        z = F.relu(self.slot_enc(slot_x32.to(dt))).flatten(1)
        x = torch.cat([z, F.one_hot(cfg_id, 8).to(dt)], dim=1)
        return self.net(x).view(-1, N_POS_V2, 32)


# ── Model 2: Object MPNN GNN-v2 ──────────────────────────────────────────────
class ObjectGNNV2(nn.Module):
    def __init__(self, h, layers=3, dropout=0.0):
        super().__init__()
        # Node dim: row(3) + col(3) + slot(34) + comp(2) + type(5) + size(6) + color(10) + angle(8) + chir(2)
        #           + d8_harm(8) + slot_geom(8) + is_query(1) = 90
        self.d_in = 90
        self.drop = nn.Dropout(dropout)
        self.enc = nn.Linear(self.d_in, h)
        self.msg_i = nn.ModuleList([nn.Linear(h, h) for _ in range(layers)])
        self.msg_j = nn.ModuleList([nn.Linear(h, h, bias=False) for _ in range(layers)])
        self.upd = nn.ModuleList([nn.Linear(2 * h, h) for _ in range(layers)])
        self.norm = nn.ModuleList([nn.LayerNorm(h) for _ in range(layers)])
        self.head = nn.Linear(h, 32)

        self.register_buffer("slot_geom", torch.tensor(SLOT_GEOM_NP, dtype=torch.float32), persistent=False)
        self.register_buffer("d8_harm", torch.tensor(D8_HARM_NP, dtype=torch.float32), persistent=False)

    def forward(self, ctx_vals, ctx_comp, cfg_slots, cfg_slot_comps):
        # ctx_vals: [B, 8, M, 6], ctx_comp: [B, 8, M], cfg_slots: [S_q], cfg_slot_comps: [S_q]
        B_, C, M, _ = ctx_vals.shape
        dev = ctx_vals.device
        present = ctx_vals[..., 0] >= 0
        m_keep = max(1, int(present.sum(dim=2).max().item()))
        if m_keep < M:
            order = torch.argsort(present.long(), dim=2, descending=True)[:, :, :m_keep]
            ctx_vals = torch.gather(ctx_vals, 2, order[..., None].expand(B_, C, m_keep, 6))
            ctx_comp = torch.gather(ctx_comp, 2, order)
            present = torch.gather(present, 2, order)
            M = m_keep

        p_idx = torch.arange(C, device=dev)[None, :, None].expand(B_, C, M)
        row_oh = F.one_hot(torch.div(p_idx, 3, rounding_mode="floor"), 3).float()
        col_oh = F.one_hot(p_idx % 3, 3).float()
        pos_c = ctx_vals[..., 0].clamp(min=0)
        slot_oh = F.one_hot(pos_c, N_POS_V2).float()
        comp_oh = F.one_hot(ctx_comp.clamp(min=0), 2).float()
        t_oh = F.one_hot(ctx_vals[..., 1].clamp(min=0), 5).float()
        s_oh = F.one_hot(ctx_vals[..., 2].clamp(min=0), 6).float()
        c_oh = F.one_hot(ctx_vals[..., 3].clamp(min=0), 10).float()
        ang_c = ctx_vals[..., 4].clamp(min=0)
        chr_c = ctx_vals[..., 5].clamp(min=0)
        a_oh = F.one_hot(ang_c, 8).float()
        ch_oh = F.one_hot(chr_c, 2).float()
        d8_f = self.d8_harm[ang_c, chr_c]
        sg_f = self.slot_geom[pos_c]
        q_zero = torch.zeros(B_, C, M, 1, device=dev)

        ctx_x = torch.cat([row_oh, col_oh, slot_oh, comp_oh, t_oh, s_oh, c_oh, a_oh, ch_oh, d8_f, sg_f, q_zero], dim=-1)
        ctx_x = (ctx_x * present[..., None].float()).reshape(B_, C * M, self.d_in)

        S_q = len(cfg_slots)
        q_row = F.one_hot(torch.tensor(2, device=dev), 3).float().view(1, 1, 3).expand(B_, S_q, 3)
        q_col = F.one_hot(torch.tensor(2, device=dev), 3).float().view(1, 1, 3).expand(B_, S_q, 3)
        q_slot = F.one_hot(cfg_slots, N_POS_V2).float()[None].expand(B_, S_q, N_POS_V2)
        q_comp = F.one_hot(cfg_slot_comps.clamp(min=0), 2).float()[None].expand(B_, S_q, 2)
        q_pad_attr = torch.zeros(B_, S_q, 5 + 6 + 10 + 8 + 2 + 8, device=dev)
        q_sg = self.slot_geom[cfg_slots][None].expand(B_, S_q, 8)
        q_one = torch.ones(B_, S_q, 1, device=dev)
        q_x = torch.cat([q_row, q_col, q_slot, q_comp, q_pad_attr, q_sg, q_one], dim=-1)

        x = torch.cat([ctx_x, q_x], dim=1).to(self.enc.weight.dtype)
        mask = torch.cat([present.reshape(B_, C * M), torch.ones(B_, S_q, dtype=torch.bool, device=dev)], dim=1)

        h = self.drop(F.relu(self.enc(x)))
        n_tot = x.shape[1]
        w = (mask[:, None, :] & ~torch.eye(n_tot, dtype=torch.bool, device=dev)[None]).to(h.dtype)
        denom = w.sum(2).clamp(min=1.0)[..., None]
        for mi, mj, up, norm in zip(self.msg_i, self.msg_j, self.upd, self.norm):
            m = F.relu(mi(h)[:, :, None] + mj(h)[:, None, :])
            mbar = torch.einsum("bijh,bij->bih", m, w) / denom
            h = norm(h + self.drop(F.relu(up(torch.cat([h, mbar], dim=-1)))))

        q_out = self.head(h[:, -S_q:])  # [B, S_q, 32]
        full_out = torch.zeros(B_, N_POS_V2, 32, device=dev, dtype=q_out.dtype)
        full_out[:, cfg_slots] = q_out
        return full_out


# ── Self-Attention Block & Unified Slot-Facet Transformers ───────────────────
class RelSelfAttentionBlockV2(nn.Module):
    """Pre-Norm Multi-Head Self-Attention + GELU FFN with fast batch-shared 2D BLAS relational biases
    and optional structural silo mask `allow_mask`."""

    def __init__(self, h, n_heads=4, n_panel_pairs=0, n_struct=0, ffn_mult=2, dropout=0.0):
        super().__init__()
        assert h % n_heads == 0
        self.h = h
        self.n_heads = n_heads
        self.head_dim = h // n_heads
        self.scale = self.head_dim ** -0.5

        self.norm1 = nn.LayerNorm(h)
        self.qkv = nn.Linear(h, 3 * h)
        self.proj = nn.Linear(h, h)

        self.has_rel = n_panel_pairs > 0
        if self.has_rel:
            self.panel_bias_w = nn.Parameter(torch.zeros(n_panel_pairs, n_heads))
            self.struct_bias_w = nn.Parameter(torch.zeros(n_struct, n_heads))
            self.slot_w = nn.Parameter(torch.zeros(n_heads))
            self.slot_k_w = nn.Parameter(torch.zeros(n_heads))

        self.attn_drop = nn.Dropout(dropout)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(h)
        self.ffn = nn.Sequential(
            nn.Linear(h, ffn_mult * h),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_mult * h, h),
            nn.Dropout(dropout),
        )

    def forward(self, x, mask, pair_oh=None, struct_oh=None, same_s=None, same_sk=None, allow_2d=None, allow_3d=None):
        B_, N, _ = x.shape
        u = self.norm1(x)
        qkv = self.qkv(u).view(B_, N, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].permute(0, 2, 1, 3)  # [B, H, N, D]
        k = qkv[:, :, 1].permute(0, 2, 3, 1)  # [B, H, D, N]
        v = qkv[:, :, 2].permute(0, 2, 1, 3)  # [B, H, N, D]

        scores = torch.matmul(q, k) * self.scale
        if self.has_rel:
            N2 = N * N
            static_b = (
                torch.matmul(pair_oh.view(N2, -1), self.panel_bias_w)
                + torch.matmul(struct_oh.view(N2, -1), self.struct_bias_w)
            ).view(N, N, self.n_heads).permute(2, 0, 1).unsqueeze(0)
            scores = (
                scores
                + static_b
                + same_s.unsqueeze(1) * self.slot_w.view(1, self.n_heads, 1, 1)
                + same_sk.unsqueeze(1) * self.slot_k_w.view(1, self.n_heads, 1, 1)
            )

        if allow_2d is not None:
            scores = scores.masked_fill(~allow_2d[None, None, :, :], -1e9)
        if allow_3d is not None:
            scores = scores.masked_fill(~allow_3d[:, None, :, :], -1e9)
        scores = scores.masked_fill(~mask[:, None, None, :], -1e9)
        attn = self.attn_drop(F.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).permute(0, 2, 1, 3).contiguous().view(B_, N, self.h)
        x = x + self.drop(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        return x * mask.unsqueeze(-1).to(x.dtype)


class SlotFacetTransformerV2(nn.Module):
    """Unified workspace over 8 context panels + missing panel (2, 2).
    Modes:
      - `sym`        : 45 outer-transpose cell-pair orbits + 6 cell orbits -> slot-bound [B, 34, 32]
      - `abs`        : 81 directed panel-pair biases + 9 cell one-hots -> slot-bound [B, 34, 32]
      - `pure`       : absolute 9 cell one-hots, zero pairwise biases -> slot-bound [B, 34, 32]
      - `comp-silo`  : `sym` with cross-component attention masked out -> slot-bound [B, 34, 32]
      - `attr-silo`  : `sym` with 5 per-slot channel queries & cross-channel / cross-comp attention masked out
      - `panel-mean` : `sym` workspace with 2 per-component queries predicting legacy panel-mean [B, 2, 94]
    """

    def __init__(self, h, mode="sym", layers=4, n_heads=4, dropout=0.0, therm_t=10, cells="transpose", gates=False):
        super().__init__()
        self.mode = mode
        self.therm_t = therm_t
        self.use_sym_cells = mode in ("sym", "comp-silo", "attr-silo", "panel-mean")
        cell_np, pair_np = cell_tables(cells)
        self.n_cells = max(cell_np) + 1
        self.n_panel_pairs = 0 if mode == "pure" else (int(np.max(pair_np)) + 1 if self.use_sym_cells else 81)
        self.n_struct = 0 if mode == "pure" else 16  # 4 binary flags: same_p + 2*same_o + 4*same_k + 8*same_c

        # Token feature width:
        # payload (42 dims):
        #   - Type: 5 one-hot + 10 therm -> padded to 42
        #   - Size: 6 one-hot + 10 therm -> padded to 42
        #   - Color: 10 one-hot + 10 therm -> padded to 42
        #   - Pose: 8 angle one-hot + 2 chir one-hot + 8 D8 circular harmonics -> padded to 42
        #   - Space: 34 slot one-hot + 8 slot_geom -> 42!
        #   - PanelSummary: 34 occupancy bits + 4 count stats (cnt_k0/10, cnt_k1/10, has_k0, has_k1) + 4 zeros -> 42!
        #   - Query: 34 slot one-hot + 8 slot_geom (for slot queries) or 42 zeros (for panel-mean comp queries)
        # metadata:
        #   - cell feature: 6 (sym cell orbit) or 9 (abs cell one-hot)
        #   - comp feature: 3 (comp0, comp1, panel-wide) — Note: symmetric vs abs: in sym we use 1 bit `is_panel_wide`
        #     plus `same_c` relational edge bias so exchanging k0 <-> k1 is equivariant!
        #   - kind one-hot: 7 (Type, Size, Color, Pose, Space, PanelSummary, Query)
        #   - is_query: 1
        d_cell = self.n_cells if self.use_sym_cells else 9
        d_comp = 1 if self.use_sym_cells else 3
        self.d_tok = 42 + d_cell + d_comp + 7 + 1

        self.enc = nn.Linear(self.d_tok, h)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            RelSelfAttentionBlockV2(
                h, n_heads=n_heads, n_panel_pairs=self.n_panel_pairs, n_struct=self.n_struct,
                ffn_mult=2, dropout=dropout,
            )
            for _ in range(layers)
        ])
        self.norm = nn.LayerNorm(h)
        if mode == "panel-mean":
            self.head_pm = nn.Linear(h, 6 * therm_t + N_POS_V2)
        elif mode == "attr-silo":
            # 5 separate channel heads per slot: Space->occ(1), Type->5, Size->6, Color->10, Pose->10 (ang 8 + chir 2)
            self.head_occ = nn.Linear(h, 1)
            self.head_typ = nn.Linear(h, 5)
            self.head_siz = nn.Linear(h, 6)
            self.head_col = nn.Linear(h, 10)
            self.head_pos = nn.Linear(h, 10)
        else:
            self.head_slot = nn.Linear(h, 32)
        self.gates = gates
        self.save_memory = False
        if gates:                 # how much a reading of the matrix is to be trusted, per slot and attribute (`LineViews`)
            self.head_gate = nn.Linear(h, 1 if mode == "attr-silo" else 6)

        self.register_buffer("cell_orbit", torch.tensor(cell_np, dtype=torch.long), persistent=False)
        self.register_buffer("pair_orbit", torch.tensor(pair_np, dtype=torch.long), persistent=False)
        self.register_buffer("slot_geom", torch.tensor(SLOT_GEOM_NP, dtype=torch.float32), persistent=False)
        self.register_buffer("d8_harm", torch.tensor(D8_HARM_NP, dtype=torch.float32), persistent=False)

    def forward(self, ctx_vals, ctx_comp, cfg_slots, cfg_slot_comps):
        B_, C, M, _ = ctx_vals.shape
        dev = ctx_vals.device
        T = self.therm_t
        present = ctx_vals[..., 0] >= 0
        m_keep = max(1, int(present.sum(dim=2).max().item()))
        if m_keep < M:
            order = torch.argsort(present.long(), dim=2, descending=True)[:, :, :m_keep]
            ctx_vals = torch.gather(ctx_vals, 2, order[..., None].expand(B_, C, m_keep, 6))
            ctx_comp = torch.gather(ctx_comp, 2, order)
            present = torch.gather(present, 2, order)
            M = m_keep

        pos_c = ctx_vals[..., 0].clamp(min=0)
        typ_c = ctx_vals[..., 1].clamp(min=0)
        siz_c = ctx_vals[..., 2].clamp(min=0)
        col_c = ctx_vals[..., 3].clamp(min=0)
        ang_c = ctx_vals[..., 4].clamp(min=0)
        chr_c = ctx_vals[..., 5].clamp(min=0)
        cmp_c = ctx_comp.clamp(min=0)  # [B, 8, M]

        # Build 5 object-facet payloads [B, 8, M, 5, 42]
        pay_t = F.pad(torch.cat([F.one_hot(typ_c, 5).float(), therm(typ_c, T)], dim=-1), (0, 42 - 15))
        pay_s = F.pad(torch.cat([F.one_hot(siz_c, 6).float(), therm(siz_c, T)], dim=-1), (0, 42 - 16))
        pay_c = F.pad(torch.cat([F.one_hot(col_c, 10).float(), therm(col_c, T)], dim=-1), (0, 42 - 20))
        pay_p = F.pad(
            torch.cat([F.one_hot(ang_c, 8).float(), F.one_hot(chr_c, 2).float(), self.d8_harm[ang_c, chr_c]], dim=-1),
            (0, 42 - 18),
        )
        pay_g = torch.cat([F.one_hot(pos_c, N_POS_V2).float(), self.slot_geom[pos_c]], dim=-1)  # exact 42!
        obj_pay = torch.stack([pay_t, pay_s, pay_c, pay_p, pay_g], dim=3)  # [B, 8, M, 5, 42]

        p_arange = torch.arange(C, device=dev)
        if self.use_sym_cells:
            p_feat = F.one_hot(self.cell_orbit[p_arange], self.n_cells).float()   # [8, 6]
            q_pfeat = F.one_hot(self.cell_orbit[8], self.n_cells).float()         # [6]
            obj_cfeat = torch.zeros(B_, C, M, 5, 1, device=dev)
        else:
            p_feat = F.one_hot(p_arange, 9).float()                         # [8, 9]
            q_pfeat = F.one_hot(torch.tensor(8, device=dev), 9).float()     # [9]
            obj_cfeat = F.pad(F.one_hot(cmp_c, 2).float(), (0, 1))[:, :, :, None, :].expand(B_, C, M, 5, 3)

        eye7 = torch.eye(7, device=dev)
        obj_kfeat = eye7[:5].view(1, 1, 1, 5, 7).expand(B_, C, M, 5, 7)
        obj_pfeat = p_feat[None, :, None, None, :].expand(B_, C, M, 5, p_feat.shape[-1])
        obj_qflag = torch.zeros(B_, C, M, 5, 1, device=dev)
        obj_tok = torch.cat([obj_pay, obj_pfeat, obj_cfeat, obj_kfeat, obj_qflag], dim=-1)
        obj_tok = (obj_tok * present[..., None, None].float()).reshape(B_, C * M * 5, self.d_tok)
        obj_mask = present[..., None].expand(B_, C, M, 5).reshape(B_, C * M * 5)

        m_arange = torch.arange(M, device=dev)
        obj_uid = (p_arange[:, None] * M + m_arange[None, :])  # [8, M]
        k5 = torch.arange(5, device=dev)
        obj_p_id = p_arange[None, :, None, None].expand(B_, C, M, 5).reshape(B_, C * M * 5)
        obj_o_id = obj_uid[None, :, :, None].expand(B_, C, M, 5).reshape(B_, C * M * 5)
        obj_k_id = k5[None, None, None, :].expand(B_, C, M, 5).reshape(B_, C * M * 5)
        obj_s_id = pos_c[..., None].expand(B_, C, M, 5).reshape(B_, C * M * 5)
        obj_c_id = torch.where(present, cmp_c, torch.full_like(cmp_c, -1))[..., None].expand(B_, C, M, 5).reshape(B_, C * M * 5)

        # Panel summary tokens (if comp-silo or attr-silo, 2 summary tokens per panel so k0 & k1 stay strictly separated!)
        if self.mode in ("comp-silo", "attr-silo"):
            sum_toks, sum_p, sum_c = [], [], []
            for cid in (0, 1):
                sel_c = present & (cmp_c == cid)
                occ_c = torch.zeros(B_, C, N_POS_V2, device=dev)
                occ_c.scatter_add_(2, pos_c, sel_c.float())
                occ_c = (occ_c > 0).float()
                cnt_c = sel_c.sum(2).float() / 12.0
                spay = F.pad(torch.cat([occ_c, cnt_c.unsqueeze(-1)], dim=-1), (0, 42 - 35))
                scfeat = torch.ones(B_, C, 1, device=dev)
                skfeat = eye7[5].view(1, 1, 7).expand(B_, C, 7)
                sqflag = torch.zeros(B_, C, 1, device=dev)
                sum_toks.append(torch.cat([spay, p_feat[None].expand(B_, C, -1), scfeat, skfeat, sqflag], dim=-1))
                sum_p.append(p_arange[None].expand(B_, C))
                sum_c.append(torch.full((B_, C), cid, dtype=torch.long, device=dev))
            sum_tok = torch.cat(sum_toks, dim=1)
            sum_p_id = torch.cat(sum_p, dim=1)
            sum_c_id = torch.cat(sum_c, dim=1)
            n_sum = 2 * C
        else:
            occ_all = torch.zeros(B_, C, N_POS_V2, device=dev)
            occ_all.scatter_add_(2, pos_c, present.float())
            occ_all = (occ_all > 0).float()
            cnt0 = (present & (cmp_c == 0)).sum(2).float() / 12.0
            cnt1 = (present & (cmp_c == 1)).sum(2).float() / 12.0
            spay = F.pad(torch.cat([occ_all, cnt0.unsqueeze(-1), cnt1.unsqueeze(-1)], dim=-1), (0, 42 - 36))
            scfeat = torch.ones(B_, C, 1, device=dev) if self.use_sym_cells else torch.tensor([0.0, 0.0, 1.0], device=dev).view(1, 1, 3).expand(B_, C, 3)
            skfeat = eye7[5].view(1, 1, 7).expand(B_, C, 7)
            sqflag = torch.zeros(B_, C, 1, device=dev)
            sum_tok = torch.cat([spay, p_feat[None].expand(B_, C, -1), scfeat, skfeat, sqflag], dim=-1)
            sum_p_id = p_arange[None].expand(B_, C)
            sum_c_id = torch.full((B_, C), -1, dtype=torch.long, device=dev)
            n_sum = C
        sum_o_id = torch.full((B_, n_sum), -1, dtype=torch.long, device=dev)
        sum_k_id = torch.full((B_, n_sum), 5, dtype=torch.long, device=dev)
        sum_s_id = torch.full((B_, n_sum), -1, dtype=torch.long, device=dev)
        sum_mask = torch.ones((B_, n_sum), dtype=torch.bool, device=dev)

        # Query tokens at p = 8
        S_q = len(cfg_slots)
        if self.mode == "panel-mean":
            n_q = 2
            q_pay = torch.zeros(B_, 2, 42, device=dev)
            q_pf = q_pfeat.view(1, 1, -1).expand(B_, 2, -1)
            q_cf = torch.zeros(B_, 2, 1, device=dev)
            q_kf = eye7[6].view(1, 1, 7).expand(B_, 2, 7)
            q_qf = torch.ones(B_, 2, 1, device=dev)
            q_tok = torch.cat([q_pay, q_pf, q_cf, q_kf, q_qf], dim=-1)
            q_p_id = torch.full((B_, 2), 8, dtype=torch.long, device=dev)
            q_o_id = torch.full((B_, 2), -1, dtype=torch.long, device=dev)
            q_k_id = torch.full((B_, 2), 6, dtype=torch.long, device=dev)
            q_s_id = torch.full((B_, 2), -1, dtype=torch.long, device=dev)
            q_c_id = torch.tensor([0, 1], dtype=torch.long, device=dev)[None].expand(B_, 2)
        elif self.mode == "attr-silo":
            # 5 queries per slot s: channels 0..4 (Type, Size, Color, Pose, Space/Occ)
            n_q = S_q * 5
            base_pay = torch.cat([F.one_hot(cfg_slots, N_POS_V2).float(), self.slot_geom[cfg_slots]], dim=-1)  # [S_q, 42]
            q_pay = base_pay[:, None, :].expand(S_q, 5, 42).reshape(1, n_q, 42).expand(B_, n_q, 42)
            q_pf = q_pfeat.view(1, 1, -1).expand(B_, n_q, -1)
            q_cf = torch.zeros(B_, n_q, 1, device=dev)
            q_kf = eye7[:5].view(1, 5, 7).expand(S_q, 5, 7).reshape(1, n_q, 7).expand(B_, n_q, 7)
            q_qf = torch.ones(B_, n_q, 1, device=dev)
            q_tok = torch.cat([q_pay, q_pf, q_cf, q_kf, q_qf], dim=-1)
            q_p_id = torch.full((B_, n_q), 8, dtype=torch.long, device=dev)
            q_o_id = torch.full((B_, n_q), -1, dtype=torch.long, device=dev)
            q_k_id = k5[None, :].expand(S_q, 5).reshape(1, n_q).expand(B_, n_q)
            q_s_id = cfg_slots[:, None].expand(S_q, 5).reshape(1, n_q).expand(B_, n_q)
            q_c_id = cfg_slot_comps[:, None].expand(S_q, 5).reshape(1, n_q).expand(B_, n_q)
        else:
            n_q = S_q
            base_pay = torch.cat([F.one_hot(cfg_slots, N_POS_V2).float(), self.slot_geom[cfg_slots]], dim=-1)  # [S_q, 42]
            q_pay = base_pay[None].expand(B_, S_q, 42)
            q_pf = q_pfeat.view(1, 1, -1).expand(B_, S_q, -1)
            if self.use_sym_cells:
                q_cf = torch.zeros(B_, S_q, 1, device=dev)
            else:
                q_cf = F.pad(F.one_hot(cfg_slot_comps.clamp(min=0), 2).float(), (0, 1))[None].expand(B_, S_q, 3)
            q_kf = eye7[6].view(1, 1, 7).expand(B_, S_q, 7)
            q_qf = torch.ones(B_, S_q, 1, device=dev)
            q_tok = torch.cat([q_pay, q_pf, q_cf, q_kf, q_qf], dim=-1)
            q_p_id = torch.full((B_, S_q), 8, dtype=torch.long, device=dev)
            q_o_id = torch.full((B_, S_q), -1, dtype=torch.long, device=dev)
            q_k_id = torch.full((B_, S_q), 6, dtype=torch.long, device=dev)
            q_s_id = cfg_slots[None].expand(B_, S_q)
            q_c_id = cfg_slot_comps[None].expand(B_, S_q)
        q_mask = torch.ones((B_, n_q), dtype=torch.bool, device=dev)

        tok_x = torch.cat([obj_tok, sum_tok, q_tok], dim=1).to(self.enc.weight.dtype)
        mask = torch.cat([obj_mask, sum_mask, q_mask], dim=1)
        p_ids = torch.cat([obj_p_id, sum_p_id, q_p_id], dim=1)
        o_ids = torch.cat([obj_o_id, sum_o_id, q_o_id], dim=1)
        k_ids = torch.cat([obj_k_id, sum_k_id, q_k_id], dim=1)
        s_ids = torch.cat([obj_s_id, sum_s_id, q_s_id], dim=1)
        c_ids = torch.cat([obj_c_id, sum_c_id, q_c_id], dim=1)

        pair_oh, struct_oh, same_s, same_sk = None, None, None, None
        allow_2d, allow_3d = None, None

        p0, o0, k0 = p_ids[0], o_ids[0], k_ids[0]
        if self.mode != "pure":
            if self.use_sym_cells:
                pair_idx_2d = self.pair_orbit[p0[:, None], p0[None, :]]
            else:
                pair_idx_2d = p0[:, None] * 9 + p0[None, :]
            pair_oh = F.one_hot(pair_idx_2d, self.n_panel_pairs).to(tok_x.dtype)

            same_p = (p0[:, None] == p0[None, :]).long()
            same_o = ((o0[:, None] == o0[None, :]) & (o0[:, None] >= 0)).long()
            same_k_2d = (k0[:, None] == k0[None, :])
            # Notice c_ids can vary across batch items if object ordering within a panel mixes components;
            # compute static part in 2D and add batch-specific same_c cleanly, or use c_ids[0] when sorted?
            # Wait: in a 2-comp layout, objects in `vals` are sorted by `pos`, and comp_of(pos) depends ONLY on `pos`,
            # while empty objects are masked! Still, in `in_distribute_four`, if comp 0 is always at slot 0 (index 0),
            # `c_ids` CAN vary across batch items if a panel had 0 objects in comp 0 (never happens except XOR empty).
            # So let's keep `struct_2d` batch-static on (same_p, same_o, same_k) [8 states] and fold `same_c` into 16
            # ONLY if static, OR even cleaner: 8 static struct states + scalar `same_c` weight!
            # Wait: checking `struct_oh` with 8 static states + `same_c` weight is BOTH 100% exact across any batch AND O(N^2)!
            # Let's check: we allocated `n_struct = 16`; let's use indices 0..7 for static `(same_p + 2*same_o + 4*same_k)`
            # and index 8..15 unused, OR pass `same_c` into `same_sk`! Even cleaner: let's make `same_c` exact per-batch!
            struct_2d = same_p + 2 * same_o + 4 * same_k_2d.long()
            struct_oh = F.one_hot(struct_2d, self.n_struct).to(tok_x.dtype)

            same_s = ((s_ids[:, :, None] == s_ids[:, None, :]) & (s_ids[:, :, None] >= 0)).to(tok_x.dtype)
            same_c = ((c_ids[:, :, None] == c_ids[:, None, :]) & (c_ids[:, :, None] >= 0)).to(tok_x.dtype)
            same_sk = same_c  # exact per-batch component-match attention bias!

        if self.mode == "comp-silo":
            # Forbid any token in comp 0 from attending to comp 1 and vice versa
            allow_3d = (c_ids[:, :, None] == c_ids[:, None, :]) & (c_ids[:, :, None] >= 0)
        elif self.mode == "attr-silo":
            # Forbid cross-component attention AND forbid cross-attribute attention (only same k_id, or space channel k=4 with summary k=5)
            same_comp_3d = (c_ids[:, :, None] == c_ids[:, None, :]) & (c_ids[:, :, None] >= 0)
            same_ch_2d = (k0[:, None] == k0[None, :]) | ((k0[:, None] == 4) & (k0[None, :] == 5)) | ((k0[:, None] == 5) & (k0[None, :] == 4))
            allow_3d = same_comp_3d & same_ch_2d[None, :, :]

        h = self.drop(F.gelu(self.enc(tok_x)))
        for blk in self.blocks:
            if self.save_memory and self.training:                 # recompute a block in the backward pass; same gradients
                h = checkpoint(blk, h, mask, pair_oh, struct_oh, same_s, same_sk, allow_2d, allow_3d)
            else:
                h = blk(h, mask, pair_oh, struct_oh, same_s, same_sk, allow_2d=allow_2d, allow_3d=allow_3d)
        h = self.norm(h)

        hq = h[:, -n_q:]
        if self.mode == "panel-mean":
            return self.head_pm(hq)  # [B, 2, 94]
        if self.mode == "attr-silo":
            hq5 = hq.view(B_, S_q, 5, -1)
            o_typ = self.head_typ(hq5[:, :, 0])   # [B, S_q, 5]
            o_siz = self.head_siz(hq5[:, :, 1])   # [B, S_q, 6]
            o_col = self.head_col(hq5[:, :, 2])   # [B, S_q, 10]
            o_pos = self.head_pos(hq5[:, :, 3])   # [B, S_q, 10] -> ang(8) + chir(2)
            o_occ = self.head_occ(hq5[:, :, 4])   # [B, S_q, 1]
            q_out = torch.cat([o_occ, o_typ, o_siz, o_col, o_pos], dim=-1)  # [B, S_q, 32]
        else:
            q_out = self.head_slot(hq)  # [B, S_q, 32]

        full_out = torch.zeros(B_, N_POS_V2, 32, device=dev, dtype=q_out.dtype)
        full_out[:, cfg_slots] = q_out
        if not self.gates:
            return full_out
        if self.mode == "attr-silo":
            g = self.head_gate(hq5).squeeze(-1)                    # type, size, colour, pose, space
            g = g[:, :, [4, 0, 1, 2, 3, 3]]                        # occupied, type, size, colour, angle, chirality
        else:
            g = self.head_gate(hq)
        full_g = torch.zeros(B_, N_POS_V2, 6, device=dev, dtype=g.dtype)
        full_g[:, cfg_slots] = g
        return full_out, full_g


class LineViews(nn.Module):
    """One network, five readings of the matrix. Reading d puts the lines along direction d into the rows, so a rule looks the
    same to the network whatever its direction, and every example of it trains the same weights. The proposals are mixed as
    probabilities, p(v) = sum_d g_d p_d(v), with gates g that the network computes for every reading, slot and attribute."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        base.save_memory = True                                    # five readings make a batch five times as large
        self.register_buffer("views", torch.tensor(LINE_VIEWS, dtype=torch.long)[:, :8], persistent=False)

    def proposals(self, ctx_vals, ctx_comp, cfg_slots, cfg_slot_comps):
        B_, V = ctx_vals.shape[0], len(self.views)
        v = ctx_vals[:, self.views].flatten(0, 1)                  # [B * 5, 8, M, 6]
        c = ctx_comp[:, self.views].flatten(0, 1)
        out, gate = self.base(v, c, cfg_slots, cfg_slot_comps)
        return out.view(B_, V, N_POS_V2, 32), gate.view(B_, V, N_POS_V2, 6)

    def forward(self, ctx_vals, ctx_comp, cfg_slots, cfg_slot_comps):
        out, gate = self.proposals(ctx_vals, ctx_comp, cfg_slots, cfg_slot_comps)
        w = F.log_softmax(gate, dim=1)                             # over the five readings
        on = torch.logsumexp(w[..., 0] + F.logsigmoid(out[..., 0]), dim=1)
        off = torch.logsumexp(w[..., 0] + F.logsigmoid(-out[..., 0]), dim=1)
        mix = [(on - off).unsqueeze(-1)]
        for j, lg in enumerate(torch.split(out[..., 1:], SPLIT_LOGITS[1:], dim=-1)):
            mix.append(torch.logsumexp(w[..., j + 1].unsqueeze(-1) + F.log_softmax(lg, dim=-1), dim=1))
        return torch.cat(mix, dim=-1)                              # logits, read like those of one network


ARCHS_V2 = (
    "mlp-v2",
    "gnn-v2",
    "attr-silo-tf",
    "comp-silo-tf",
    "panel-mean-tf-sym",
    "slot-facet-tf-pure",
    "slot-facet-tf-abs",
    "slot-facet-tf-sym",
    "attr-silo-lines",
    "attr-silo-lines-x",
    "slot-facet-lines",
    "slot-facet-lines-x",
)


def n_weights(model):
    return sum(p.numel() for p in model.parameters())


def build_v2_model(arch, h, layers=4, n_heads=4, dropout=0.0, therm_t=10):
    if arch == "mlp-v2":
        return MLPV2(h, d_slot=12, dropout=dropout)
    if arch == "gnn-v2":
        return ObjectGNNV2(h, layers=3, dropout=dropout)
    if "-lines" in arch:
        base = SlotFacetTransformerV2(h, mode="attr-silo" if arch.startswith("attr") else "sym", layers=layers, n_heads=n_heads,
                                      dropout=dropout, therm_t=therm_t, cells="lines" if arch.endswith("-x") else "named", gates=True)
        return LineViews(base)
    mode_map = {
        "attr-silo-tf": "attr-silo",
        "comp-silo-tf": "comp-silo",
        "panel-mean-tf-sym": "panel-mean",
        "slot-facet-tf-pure": "pure",
        "slot-facet-tf-abs": "abs",
        "slot-facet-tf-sym": "sym",
    }
    return SlotFacetTransformerV2(h, mode=mode_map[arch], layers=layers, n_heads=n_heads, dropout=dropout, therm_t=therm_t)


def match_width_v2(arch, budget, layers=4, n_heads=4, therm_t=10):
    step = n_heads if "tf" in arch or "-lines" in arch else 2
    best_h, best_diff = step, 10 ** 12
    for h in range(step, 1024 + step, step):
        cnt = n_weights(build_v2_model(arch, h, layers=layers, n_heads=n_heads, therm_t=therm_t))
        diff = abs(cnt - budget)
        if diff < best_diff:
            best_h, best_diff = h, diff
        if cnt > budget and diff > best_diff:
            break
    return best_h


def forward_batch(model, arch, data, c_id, idx_t):
    if arch == "mlp-v2":
        x32 = encode_slot_32(data.slot_lab[idx_t, :8])
        return model(x32, data.cfg_dev[idx_t])
    cfg_slots = data.cfg_slots[c_id]
    cfg_scomps = data.slot_comp_tbl[c_id, cfg_slots]
    return model(data.vals[idx_t, :8], data.comp[idx_t, :8], cfg_slots, cfg_scomps)


@torch.no_grad()
def check_transpose_symmetry_float64(model, arch, data):
    """Verify max |output(transpose(P)) - output(P)| in float64 across all 8 constellations."""
    m64 = copy.deepcopy(model).double().eval()
    dt = data.clone_transposed()
    max_diff = 0.0
    for c_id, idx_arr in data.by_cfg.items():
        pick = torch.as_tensor(idx_arr[:4], device=data.dev)
        if arch == "mlp-v2":
            o1 = m64(encode_slot_32(data.slot_lab[pick, :8]).double(), data.cfg_dev[pick])
            o2 = m64(encode_slot_32(dt.slot_lab[pick, :8]).double(), dt.cfg_dev[pick])
        else:
            cfg_slots = data.cfg_slots[c_id]
            cfg_scomps = data.slot_comp_tbl[c_id, cfg_slots]
            # Temporarily swap buffer dtypes in m64 (already double from .double())
            o1 = m64(data.vals[pick, :8], data.comp[pick, :8], cfg_slots, cfg_scomps)
            o2 = m64(dt.vals[pick, :8], dt.comp[pick, :8], cfg_slots, cfg_scomps)
        d = float((o1 - o2).abs().max().item())
        if d > max_diff:
            max_diff = d
    return max_diff


@torch.no_grad()
def evaluate_v2(model, arch, data, meta, bs=128):
    model.eval()
    N = len(data.y)
    matched_arr = np.zeros(N, dtype=bool)
    exact_arr = np.zeros(N, dtype=bool)
    losses = []

    for c_id, idx_np in data.by_cfg.items():
        for s in range(0, len(idx_np), bs):
            sub_np = idx_np[s:s + bs]
            idx_t = torch.as_tensor(sub_np, device=data.dev)
            out = forward_batch(model, arch, data, c_id, idx_t)

            if arch == "panel-mean-tf-sym":
                pred = torch.sigmoid(out)  # [B, 2, 94]
                p_ans = 8 + data.y_dev[idx_t]
                tgt = data.panel_mean_target(data.vals[idx_t, p_ans], data.comp[idx_t, p_ans])
                ncomp_b = torch.as_tensor(data.ncomp[sub_np], device=data.dev)
                cmask = (torch.arange(2, device=data.dev)[None, :] < ncomp_b[:, None]).float()  # [B, 2]
                losses.append(float((((pred - tgt) ** 2).mean(-1) * cmask).sum().item() / cmask.sum().item()))

                cands = torch.stack([
                    data.panel_mean_target(data.vals[idx_t, 8 + c], data.comp[idx_t, 8 + c])
                    for c in range(8)
                ], dim=1)  # [B, 8, 2, 94]
                dist = (((pred[:, None] - cands) ** 2).sum(-1) * cmask[:, None, :]).sum(-1).cpu().numpy()  # [B, 8]
                best = dist <= dist.min(1, keepdims=True) + 1e-9
                hit = best[np.arange(len(sub_np)), data.y[sub_np]] & (best.sum(1) == 1)
                matched_arr[sub_np] = hit
                # Exact check against candidate y's code (0 tolerance within half-bit)
                exact_arr[sub_np] = (((pred - tgt).abs().max(-1)[0] * cmask).max(-1)[0] < 0.25).cpu().numpy()
            else:
                vm = data.layout_masks[data.cfg_dev[idx_t]]  # [B, 34]
                ans_lab = data.answer_slot_labels(idx_t)
                cand_lab = data.candidate_slot_labels(idx_t)
                loss = slot_generative_loss(out, ans_lab, vm)
                losses.append(float(loss.item()))
                nll = slot_candidate_nll(out, cand_lab, vm).cpu().numpy()  # [B, 8]
                best = nll <= nll.min(1, keepdims=True) + 1e-7
                hit = best[np.arange(len(sub_np)), data.y[sub_np]] & (best.sum(1) == 1)
                matched_arr[sub_np] = hit
                exact_arr[sub_np] = slot_exact_match(out, ans_lab, vm).cpu().numpy()

    keep = data.keep
    n_keep = max(1, int(keep.sum()))
    res = {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "matched": float(matched_arr[keep].sum() / n_keep),
        "exact": float(exact_arr[keep].sum() / n_keep),
    }

    def _group_acc(arr_ids, names):
        if arr_ids is None:
            return {}
        out_d = {}
        for gid, gname in enumerate(names):
            sel = keep & (arr_ids == gid)
            if sel.any():
                out_d[gname] = round(100.0 * float(matched_arr[sel].sum()) / float(sel.sum()), 2)
        return out_d

    res["by_constellation"] = _group_acc(data.cfg, meta["constellations"])
    res["by_regime"] = _group_acc(data.regime, meta.get("regimes", []))
    res["by_direction"] = _group_acc(data.dir, meta.get("directions", []))
    res["by_subrule"] = _group_acc(data.subrule, meta.get("subrules", []))
    return res


def first_per_layout(cfg, n):
    seen = np.zeros(len(cfg), dtype=np.int64)
    for c in np.unique(cfg):
        seen[cfg == c] = np.arange((cfg == c).sum())
    return seen < n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="iraven_iq_v2")
    ap.add_argument("--data-dir", default="experiments/baselines/data")
    ap.add_argument("--out", default="experiments/iq_v2_runs")
    ap.add_argument("--arch", choices=ARCHS_V2, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--n-train", type=int, default=None, help="puzzles per constellation (e.g. 300, 1000, 3000)")
    ap.add_argument("--hold-regime", default=None, help="leave out a regime from training & selection for OOD test")
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--tag", default="")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--check-symmetry", action="store_true")
    ap.add_argument("--no-test", action="store_true", help="a run for choosing between versions: the test split is not touched")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    z = np.load(os.path.join(args.data_dir, f"{args.data}.npz"))
    meta = json.loads(str(z["meta"]))
    budget = int(round(meta["budget"] * args.scale))
    h = args.width or match_width_v2(args.arch, budget, layers=args.layers, n_heads=args.heads, therm_t=meta["therm"])
    model = build_v2_model(args.arch, h, layers=args.layers, n_heads=args.heads, dropout=args.dropout, therm_t=meta["therm"]).to(dev)
    params = n_weights(model)

    splits = {s: DataV2(z, s, meta, dev) for s in ("train", "sel", "unseen")}
    if args.n_train is not None:
        splits["train"].restrict(splits["train"].keep & first_per_layout(splits["train"].cfg, args.n_train))
    if args.hold_regime is not None:
        rid = meta["regimes"].index(args.hold_regime)
        for s in ("train", "sel"):
            splits[s].restrict(splits[s].keep & (splits[s].regime != rid))

    tp_diff = check_transpose_symmetry_float64(model, args.arch, splits["sel"])
    print(
        f"arch={args.arch} h={h} weights={params:,} (target={budget:,}) dev={dev} "
        f"train={int(splits['train'].keep.sum())} float64_transpose_diff={tp_diff:.2e}",
        flush=True,
    )
    if args.check_symmetry:
        return

    scale_tag = f"_x{args.scale:g}" if args.scale != 1.0 else ""
    nt_tag = f"_n{args.n_train}" if args.n_train else ""
    hr_tag = f"_hold_{args.hold_regime}" if args.hold_regime else ""
    extra_tag = f"_{args.tag}" if args.tag else ""
    run_dir = os.path.join(args.out, f"{args.data}_{args.arch}{scale_tag}{nt_tag}{hr_tag}{extra_tag}_s{args.seed}")
    os.makedirs(run_dir, exist_ok=True)

    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if p.ndim >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.wd}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr,
    )

    # Pre-count batches per epoch across constellation buckets
    tr = splits["train"]
    n_batches = sum((len(arr) + args.batch - 1) // args.batch for arr in tr.by_cfg.values())
    total_steps = max(1, args.epochs * n_batches)
    warmup_steps = args.warmup * n_batches

    def set_lr(step_i):
        if warmup_steps > 0 and step_i < warmup_steps:
            fac = float(step_i + 1) / float(warmup_steps)
        else:
            prog = float(step_i - warmup_steps) / float(max(1, total_steps - warmup_steps))
            fac = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))
        for g in opt.param_groups:
            g["lr"] = args.lr * fac

    start_ep = 1
    step_num = 0
    best = {"epoch": 0, "sel_matched": -1.0}
    last_ckpt = os.path.join(run_dir, "last.pt")
    best_pt = os.path.join(run_dir, "model_best.pt")
    best_json = os.path.join(run_dir, "best.json")

    if args.resume and os.path.exists(last_ckpt):
        ck = torch.load(last_ckpt, map_location=dev)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_ep = ck["epoch"] + 1
        step_num = ck["step_num"]
        best = ck["best"]
        print(f"Resumed from epoch {ck['epoch']} (best sel_matched={100 * best['sel_matched']:.2f}%)", flush=True)

    rng = np.random.RandomState(args.seed + 17)
    t0 = time.time()

    for ep in range(start_ep, args.epochs + 1):
        model.train()
        # Form constellation-homogeneous mini-batches and shuffle mini-batch order across the epoch!
        batch_plan = []
        for c_id, idx_np in tr.by_cfg.items():
            perm = idx_np[rng.permutation(len(idx_np))]
            for s in range(0, len(perm), args.batch):
                batch_plan.append((c_id, perm[s:s + args.batch]))
        rng.shuffle(batch_plan)

        ep_loss = 0.0
        for c_id, sub_np in batch_plan:
            set_lr(step_num)
            step_num += 1
            idx_t = torch.as_tensor(sub_np, device=dev)
            out = forward_batch(model, args.arch, tr, c_id, idx_t)
            if args.arch == "panel-mean-tf-sym":
                pred = torch.sigmoid(out)
                p_ans = 8 + tr.y_dev[idx_t]
                tgt = tr.panel_mean_target(tr.vals[idx_t, p_ans], tr.comp[idx_t, p_ans])
                ncomp_b = torch.as_tensor(tr.ncomp[sub_np], device=dev)
                cmask = (torch.arange(2, device=dev)[None, :] < ncomp_b[:, None]).float()
                loss = (((pred - tgt) ** 2).mean(-1) * cmask).sum() / cmask.sum()
            else:
                vm = tr.layout_masks[tr.cfg_dev[idx_t]]
                ans_lab = tr.answer_slot_labels(idx_t)
                loss = slot_generative_loss(out, ans_lab, vm)

            opt.zero_grad()
            loss.backward()
            if args.clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step()
            ep_loss += float(loss.item())

        if ep == 1 or ep % args.eval_every == 0 or ep == args.epochs:
            sel_res = evaluate_v2(model, args.arch, splits["sel"], meta)
            uns_res = evaluate_v2(model, args.arch, splits["unseen"], meta)
            is_best = sel_res["matched"] > best["sel_matched"]
            if is_best:
                best = {
                    "arch": args.arch,
                    "data": args.data,
                    "seed": args.seed,
                    "width": h,
                    "weights": params,
                    "budget": budget,
                    "scale": args.scale,
                    "n_train": args.n_train or int(tr.keep.sum() // len(meta["constellations"])),
                    "hold_regime": args.hold_regime,
                    "float64_transpose_diff": tp_diff,
                    "epoch": ep,
                    "train_loss": round(ep_loss / max(1, len(batch_plan)), 5),
                    "sel_matched": sel_res["matched"],
                    "sel_exact": sel_res["exact"],
                    "unseen_matched": uns_res["matched"],
                    "unseen_exact": uns_res["exact"],
                    "unseen_by_regime": uns_res["by_regime"],
                    "unseen_by_direction": uns_res["by_direction"],
                    "unseen_by_constellation": uns_res["by_constellation"],
                    "unseen_by_subrule": uns_res["by_subrule"],
                    "args": vars(args),
                }
                torch.save(model.state_dict(), best_pt)
                with open(best_json + ".tmp", "w") as f:
                    json.dump(best, f, indent=2)
                os.replace(best_json + ".tmp", best_json)
            if args.resume:
                torch.save({
                    "epoch": ep, "step_num": step_num, "model": model.state_dict(),
                    "opt": opt.state_dict(), "best": best,
                }, last_ckpt + ".tmp")
                os.replace(last_ckpt + ".tmp", last_ckpt)
            mark = "*" if is_best else " "
            print(
                f"ep {ep:3d}/{args.epochs} ({time.time() - t0:5.1f}s) loss={ep_loss / max(1, len(batch_plan)):.4f} | "
                f"sel {100 * sel_res['matched']:5.1f}% | unseen {100 * uns_res['matched']:5.1f}% "
                f"(exact {100 * uns_res['exact']:4.1f}%) {mark}",
                flush=True,
            )

    # Final evaluation of best checkpoint on transposed unseen + one-shot test + transposed test!
    model.load_state_dict(torch.load(best_pt, map_location=dev))
    uns_tp = evaluate_v2(model, args.arch, splits["unseen"].clone_transposed(), meta)
    best["unseen_transposed_matched"] = uns_tp["matched"]
    best["unseen_transposed_exact"] = uns_tp["exact"]

    test_path = os.path.join(args.data_dir, f"{args.data}_test.npz")
    if os.path.exists(test_path) and not args.no_test:
        zt = np.load(test_path)
        d_test = DataV2(zt, "test", meta, dev)
        test_res = evaluate_v2(model, args.arch, d_test, meta)
        test_tp = evaluate_v2(model, args.arch, d_test.clone_transposed(), meta)
        best["test_matched"] = test_res["matched"]
        best["test_exact"] = test_res["exact"]
        best["test_transposed_matched"] = test_tp["matched"]
        best["test_transposed_exact"] = test_tp["exact"]
        best["test_by_regime"] = test_res["by_regime"]
        best["test_by_direction"] = test_res["by_direction"]
        best["test_by_constellation"] = test_res["by_constellation"]
        best["test_by_subrule"] = test_res["by_subrule"]
        print(
            f"FINAL [{args.arch}]: test={100 * test_res['matched']:.2f}% (exact={100 * test_res['exact']:.2f}%) | "
            f"test_transpose={100 * test_tp['matched']:.2f}% | regimes={test_res['by_regime']}",
            flush=True,
        )

    with open(best_json + ".tmp", "w") as f:
        json.dump(best, f, indent=2)
    os.replace(best_json + ".tmp", best_json)


if __name__ == "__main__":
    main()
