#!/usr/bin/env python3
"""Train and evaluate both existing flagship PyTorch baselines (mlp, gnn, attr-abs, attr-rel)
and Self-Attention models (obj-tf, facet-tf-pure, facet-tf-abs, facet-tf-sym) on I-RAVEN-IQ
(or I-RAVEN), matched to the exact same parameter budget (266,528 weights).

Compatible with Python 3.7 and PyTorch 1.11 (conda env `nvsa`).
Reuses `core/baselines/train_baseline.py` directly for data loading, target/decode verification,
and the four existing flagship baselines so comparisons have zero confounders.

Architectures:
  Existing flagship baselines (from train_baseline.py):
    mlp            Flattened panel-slot input -> 3-layer LayerNorm ReLU MLP
    gnn            Object-level all-to-all MPNN
    attr-abs       Attribute GNN A ((object, attribute) nodes, absolute IDs, uniform MPNN)
    attr-rel       Attribute GNN B ((object, attribute) nodes, row-only relative IDs, uniform MPNN)

  New Self-Attention models:
    obj-tf         Pre-Norm Multi-Head Self-Attention over object tokens (attention counterpart of gnn)
    facet-tf-pure  Pure textbook Pre-Norm Transformer where every (object, attribute) pair + panel number/pos
                   is a token with absolute embeddings, zero pairwise attention biases
    facet-tf-abs   Unified Facet Transformer over (object, attribute) + panel number/pos tokens with
                   absolute embeddings and learned 2D panel-pair & structural attention biases
    facet-tf-sym   2D-Symmetric Unified Facet Transformer: exact invariance/equivariance to object
                   permutation, component exchange, attribute exchange (type/size/color), and outer 3x3
                   matrix transpose (r, c) <-> (c, r) via Ravanbakhsh-orbit attention biases (45 cell-pair
                   orbits + 16 structural-match states), with zero hand-coded diagonal or rotation rules.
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_baseline as TB

# Precompute 3x3 cell orbits (0..5) and ordered cell-pair orbits (0..44) under transpose (r, c) <-> (c, r)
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


def _build_slot_harmonics():
    """2D centered harmonic coordinates [cy, cx, cy^2 - cx^2, 2*cy*cx, r2, is_grid] for universal slots 0..21.
    Single-slot components sit at (0, 0); 2x2 grids (1..4 and 18..21) use {-1, +1}^2; 3x3 grid (5..13) uses {-1, 0, +1}^2.
    """
    coords = np.zeros((22, 6), dtype=np.float32)
    for base in (1, 18):
        for idx in range(4):
            y = -1.0 if (idx // 2) == 0 else 1.0
            x = -1.0 if (idx % 2) == 0 else 1.0
            coords[base + idx] = [y, x, y * y - x * x, 2.0 * y * x, 1.0, 1.0]
    for idx in range(9):
        y = float((idx // 3) - 1)
        x = float((idx % 3) - 1)
        coords[5 + idx] = [y, x, y * y - x * x, 2.0 * y * x, 0.5 * (y * y + x * x), 1.0]
    return coords


SLOT_HARMONICS_NP = _build_slot_harmonics()


class RelSelfAttentionBlock(nn.Module):
    """Pre-Norm Multi-Head Self-Attention + GELU FFN block (PyTorch 1.11 compatible).
    Uses fast batch-shared BLAS matmul for panel-pair & structural biases (no 3D Embedding scatter-add).
    """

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
        )

    def forward(self, x, mask, pair_oh=None, struct_oh=None, same_s=None, same_sk=None):
        B, N, H = x.shape
        z = self.norm1(x)
        qkv = self.qkv(z).view(B, N, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # [B, heads, N, d]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if self.has_rel and pair_oh is not None:
            b_static = torch.matmul(pair_oh, self.panel_bias_w) + torch.matmul(struct_oh, self.struct_bias_w)
            logits = logits + b_static.permute(2, 0, 1).unsqueeze(0)
            logits = logits + same_s.unsqueeze(1) * self.slot_w.view(1, self.n_heads, 1, 1)
            logits = logits + same_sk.unsqueeze(1) * self.slot_k_w.view(1, self.n_heads, 1, 1)

        logits = logits.masked_fill(~mask[:, None, None, :], -1e9)
        attn = self.attn_drop(F.softmax(logits, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, N, H)
        x = x + self.drop(self.proj(out))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class ObjectTransformer(nn.Module):
    """Self-attention counterpart of AllToAllGNN over object tokens + 1 query token."""

    def __init__(self, d_in, h, d_out, layers=4, n_heads=4, dropout=0.0):
        super().__init__()
        self.enc = nn.Linear(d_in, h)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            RelSelfAttentionBlock(h, n_heads=n_heads, ffn_mult=2, dropout=dropout)
            for _ in range(layers)
        ])
        self.norm = nn.LayerNorm(h)
        self.head = nn.Linear(h, d_out)

    def forward(self, x, mask):
        h = self.drop(F.gelu(self.enc(x)))
        for blk in self.blocks:
            h = blk(h, mask)
        return self.head(self.norm(h[:, -1]))


class UnifiedFacetTransformer(nn.Module):
    """Unified Self-Attention Transformer where every (panel, object, attribute) facet,
    panel object-count facet, panel 2D occupancy facet, and the 5 target query facets
    are tokens in a single workspace.
    """

    def __init__(self, d_tok, h, T, n_pos, mode="abs", layers=4, n_heads=4, dropout=0.0):
        super().__init__()
        self.mode = mode
        self.n_panel_pairs = 0 if mode == "pure" else (45 if mode in ("sym", "grid") else 81)
        self.n_struct = 0 if mode == "pure" else 8

        self.enc = nn.Linear(d_tok, h)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            RelSelfAttentionBlock(
                h, n_heads=n_heads, n_panel_pairs=self.n_panel_pairs, n_struct=self.n_struct,
                ffn_mult=2, dropout=dropout,
            )
            for _ in range(layers)
        ])
        self.norm = nn.LayerNorm(h)
        self.head_attr = nn.Linear(h, T)
        self.head_pos = nn.Linear(h, n_pos)

        self.register_buffer("cell_orbit", torch.tensor(CELL_ORBIT_LIST, dtype=torch.long), persistent=False)
        self.register_buffer("pair_orbit", torch.tensor(PAIR_ORBIT_NP, dtype=torch.long), persistent=False)

    def forward(self, tok_x, mask, p_ids, o_ids, k_ids, s_ids):
        pair_oh, struct_oh, same_s, same_sk = None, None, None, None
        if self.mode != "pure":
            # p_ids, o_ids, k_ids are identical across batch items -> [N, N] static matrices!
            p0, o0, k0 = p_ids[0], o_ids[0], k_ids[0]
            if self.mode in ("sym", "grid"):
                pair_idx_2d = self.pair_orbit[p0[:, None], p0[None, :]]
            else:
                pair_idx_2d = p0[:, None] * 9 + p0[None, :]
            pair_oh = F.one_hot(pair_idx_2d, self.n_panel_pairs).to(tok_x.dtype)

            same_p = (p0[:, None] == p0[None, :]).long()
            same_o = ((o0[:, None] == o0[None, :]) & (o0[:, None] >= 0)).long()
            same_k_2d = (k0[:, None] == k0[None, :])
            struct_2d = same_p + 2 * same_o + 4 * same_k_2d.long()
            struct_oh = F.one_hot(struct_2d, self.n_struct).to(tok_x.dtype)

            same_s = ((s_ids[:, :, None] == s_ids[:, None, :]) & (s_ids[:, :, None] >= 0)).to(tok_x.dtype)
            same_sk = same_s * same_k_2d.to(tok_x.dtype).unsqueeze(0)

        h = self.drop(F.gelu(self.enc(tok_x)))
        for blk in self.blocks:
            h = blk(h, mask, pair_oh, struct_oh, same_s, same_sk)
        h = self.norm(h)
        # Last 5 tokens are queries: [type, size, color, number, pos]
        ha = self.head_attr(h[:, -5:-1])  # [B, 4, T]
        hp = self.head_pos(h[:, -1])      # [B, n_pos]
        return torch.cat([ha.flatten(1), hp], dim=1)


def build_facet_tokens(data, idx, k, mode="abs", swap=None):
    """Build unified facet token tensors for batch samples (puzzle idx, component k).
    Tokens per sample:
      - C * M * 3 entity-attribute tokens (panel p in 0..7, object m in 0..M-1, attr a in 0..2)
      - C * 1     panel number tokens     (panel p in 0..7, attr=3)
      - C * 1     panel position tokens   (panel p in 0..7, attr=4, carrying 22-bit occupancy)
      - 5         query tokens at p=8     (attrs 0, 1, 2, 3, 4)
    """
    T, n, S, P = data.m["therm"], data.m["n_cols"], len(data.m["slots"]), data.m["n_pos"]
    assert n == 3
    v, c = data.context(idx, swap)  # [B, 8, M, 4], [B, 8, M]
    B_, C, M = c.shape
    dev = v.device

    sel = (v[..., 0] >= 0) & (c == k[:, None, None])  # [B, 8, M]
    cnt = sel.sum(2)                                  # [B, 8]
    occ = torch.zeros(B_, C, P, device=dev)
    occ.scatter_add_(2, v[..., 0].clamp(min=0), sel.float())
    occ = (occ > 0).float()                           # [B, 8, 22]

    # Compact component k's active objects to max active count in this batch (object order is permutation-invariant)
    m_keep = max(1, int(cnt.max().item()))
    if m_keep < M:
        order = torch.argsort(sel.long(), dim=2, descending=True)[:, :, :m_keep]
        v = torch.gather(v, 2, order[..., None].expand(B_, C, m_keep, 4))
        sel = torch.gather(sel, 2, order)
        M = m_keep

    # Content payload width = max(T, P) = 22 (thermometer codes padded to P=22, occupancy uses all 22)
    D_val = max(T, P)
    pad_t = D_val - T
    pad_p = D_val - P

    def pad_code(t_code):
        if pad_t == 0:
            return t_code
        return F.pad(t_code, (0, pad_t))

    def pad_occ(o_vec):
        if pad_p == 0:
            return o_vec
        return F.pad(o_vec, (0, pad_p))

    # 1. Entity attribute payloads: [B, 8, M, 3, D_val]
    ent_codes = pad_code(TB.therm(v[..., 1:], T))     # [B, 8, M, 3, D_val]
    # 2. Number payloads: [B, 8, 1, D_val]
    num_codes = pad_code(TB.therm(cnt, T))[:, :, None, :]
    # 3. Position occupancy payloads: [B, 8, 1, D_val]
    pos_codes = pad_occ(occ)[:, :, None, :]
    # 4. Query payloads: [B, 5, D_val] (zeros)
    qry_codes = torch.zeros(B_, 5, D_val, device=dev)

    p_arange = torch.arange(C, device=dev)  # 0..7
    if mode == "grid":
        # Symmetric 2D Grid mode: adds 1 per-object 2D geometric spatial token (p, o, space) with centered
        # circular harmonics [cy, cx, cy^2-cx^2, 2*cy*cx, r2, is_grid] + 22-bit slot one-hot (total payload 28),
        # so rotations (90/180/+-45 deg) and H/V mirrors become direct rank-2 Q K^T dot products!
        D_val_g = P + 6
        harm_tbl = torch.tensor(SLOT_HARMONICS_NP, device=dev, dtype=torch.float)  # [22, 6]
        u_pos = v[..., 0].clamp(min=0)                                             # [B, 8, M]
        obj_harm = harm_tbl[u_pos]                                                 # [B, 8, M, 6]
        obj_slot_oh = F.one_hot(u_pos, P).float()                                  # [B, 8, M, 22]

        ent_codes_g = F.pad(TB.therm(v[..., 1:], T), (0, D_val_g - T))             # [B, 8, M, 3, 28]
        spc_codes_g = torch.cat([obj_slot_oh, obj_harm], dim=-1)[:, :, :, None, :] # [B, 8, M, 1, 28]
        num_codes_g = F.pad(TB.therm(cnt, T), (0, D_val_g - T))[:, :, None, :]     # [B, 8, 1, 28]
        pos_codes_g = F.pad(occ, (0, 6))[:, :, None, :]                            # [B, 8, 1, 28]
        qry_codes_g = torch.zeros(B_, 5, D_val_g, device=dev)

        cell_orb = torch.tensor(CELL_ORBIT_LIST, device=dev, dtype=torch.long)
        p_feat = F.one_hot(cell_orb[p_arange], 6).float()
        q_pfeat = F.one_hot(cell_orb[torch.tensor(8, device=dev)], 6).float()

        # 4 role kinds: entity_attr, obj_space, number, panel_pos
        k_ent = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev)
        k_spc = torch.tensor([0.0, 1.0, 0.0, 0.0], device=dev)
        k_num = torch.tensor([0.0, 0.0, 1.0, 0.0], device=dev)
        k_pos = torch.tensor([0.0, 0.0, 0.0, 1.0], device=dev)

        ent_meta = torch.cat([
            p_feat[None, :, None, None].expand(B_, C, M, 3, 6),
            k_ent.view(1, 1, 1, 1, 4).expand(B_, C, M, 3, 4),
            torch.zeros(B_, C, M, 3, 1, device=dev),
        ], dim=-1)
        spc_meta = torch.cat([
            p_feat[None, :, None, None].expand(B_, C, M, 1, 6),
            k_spc.view(1, 1, 1, 1, 4).expand(B_, C, M, 1, 4),
            torch.zeros(B_, C, M, 1, 1, device=dev),
        ], dim=-1)
        num_meta = torch.cat([
            p_feat[None, :, None].expand(B_, C, 1, 6),
            k_num.view(1, 1, 1, 4).expand(B_, C, 1, 4),
            torch.zeros(B_, C, 1, 1, device=dev),
        ], dim=-1)
        pos_meta = torch.cat([
            p_feat[None, :, None].expand(B_, C, 1, 6),
            k_pos.view(1, 1, 1, 4).expand(B_, C, 1, 4),
            torch.zeros(B_, C, 1, 1, device=dev),
        ], dim=-1)
        q_kinds = torch.stack([k_ent, k_ent, k_ent, k_num, k_pos], dim=0)
        qry_meta = torch.cat([
            q_pfeat.view(1, 1, 6).expand(B_, 5, 6),
            q_kinds[None].expand(B_, 5, 4),
            torch.ones(B_, 5, 1, device=dev),
        ], dim=-1)

        ent_tok = (torch.cat([ent_codes_g, ent_meta], dim=-1) * sel[..., None, None].float()).reshape(B_, C * M * 3, -1)
        spc_tok = (torch.cat([spc_codes_g, spc_meta], dim=-1) * sel[..., None, None].float()).reshape(B_, C * M, -1)
        num_tok = torch.cat([num_codes_g, num_meta], dim=-1).reshape(B_, C, -1)
        pos_tok = torch.cat([pos_codes_g, pos_meta], dim=-1).reshape(B_, C, -1)
        qry_tok = torch.cat([qry_codes_g, qry_meta], dim=-1)
        tok_x = torch.cat([ent_tok, spc_tok, num_tok, pos_tok, qry_tok], dim=1)

        ent_mask = sel[..., None].expand(B_, C, M, 3).reshape(B_, C * M * 3)
        spc_mask = sel.reshape(B_, C * M)
        other_mask = torch.ones(B_, C + C + 5, dtype=torch.bool, device=dev)
        mask = torch.cat([ent_mask, spc_mask, other_mask], dim=1)

        a3 = torch.arange(3, device=dev)
        m_arange = torch.arange(M, device=dev)
        obj_uid = (p_arange[:, None] * M + m_arange[None, :])  # [8, M]
        ent_p = p_arange[None, :, None, None].expand(B_, C, M, 3).reshape(B_, C * M * 3)
        ent_o = obj_uid[None, :, :, None].expand(B_, C, M, 3).reshape(B_, C * M * 3)
        ent_k = a3.view(1, 1, 1, 3).expand(B_, C, M, 3).reshape(B_, C * M * 3)
        ent_s = v[..., 0][..., None].expand(B_, C, M, 3).reshape(B_, C * M * 3)

        spc_p = p_arange[None, :, None].expand(B_, C, M).reshape(B_, C * M)
        spc_o = obj_uid[None, :, :].expand(B_, C, M).reshape(B_, C * M)
        spc_k = torch.full((B_, C * M), 5, dtype=torch.long, device=dev)
        spc_s = v[..., 0].reshape(B_, C * M)

        num_p = p_arange[None, :].expand(B_, C)
        pos_p = p_arange[None, :].expand(B_, C)
        qry_p = torch.full((B_, 5), 8, dtype=torch.long, device=dev)
        p_ids = torch.cat([ent_p, spc_p, num_p, pos_p, qry_p], dim=1)

        neg_c = torch.full((B_, C), -1, dtype=torch.long, device=dev)
        neg_q = torch.full((B_, 5), -1, dtype=torch.long, device=dev)
        o_ids = torch.cat([ent_o, spc_o, neg_c, neg_c, neg_q], dim=1)
        s_ids = torch.cat([ent_s, spc_s, neg_c, neg_c, neg_q], dim=1)

        num_k = torch.full((B_, C), 3, dtype=torch.long, device=dev)
        pos_k = torch.full((B_, C), 4, dtype=torch.long, device=dev)
        qry_k = torch.arange(5, device=dev)[None, :].expand(B_, 5)
        k_ids = torch.cat([ent_k, spc_k, num_k, pos_k, qry_k], dim=1)
        return tok_x, mask, p_ids, o_ids, k_ids, s_ids

    if mode == "sym":
        # Symmetric metadata: cell_orbit (6) + kind_role (3: entity_attr / number / pos) + is_query (1) = 10
        cell_orb = torch.tensor(CELL_ORBIT_LIST, device=dev, dtype=torch.long)
        p_feat = F.one_hot(cell_orb[p_arange], 6).float()        # [8, 6]
        q_pfeat = F.one_hot(cell_orb[torch.tensor(8, device=dev)], 6).float()  # [6]

        k_ent = torch.tensor([1.0, 0.0, 0.0], device=dev)
        k_num = torch.tensor([0.0, 1.0, 0.0], device=dev)
        k_pos = torch.tensor([0.0, 0.0, 1.0], device=dev)

        ent_meta = torch.cat([
            p_feat[None, :, None, None].expand(B_, C, M, 3, 6),
            k_ent.view(1, 1, 1, 1, 3).expand(B_, C, M, 3, 3),
            torch.zeros(B_, C, M, 3, 1, device=dev),
        ], dim=-1)
        num_meta = torch.cat([
            p_feat[None, :, None].expand(B_, C, 1, 6),
            k_num.view(1, 1, 1, 3).expand(B_, C, 1, 3),
            torch.zeros(B_, C, 1, 1, device=dev),
        ], dim=-1)
        pos_meta = torch.cat([
            p_feat[None, :, None].expand(B_, C, 1, 6),
            k_pos.view(1, 1, 1, 3).expand(B_, C, 1, 3),
            torch.zeros(B_, C, 1, 1, device=dev),
        ], dim=-1)

        q_kinds = torch.stack([k_ent, k_ent, k_ent, k_num, k_pos], dim=0)  # [5, 3]
        qry_meta = torch.cat([
            q_pfeat.view(1, 1, 6).expand(B_, 5, 6),
            q_kinds[None].expand(B_, 5, 3),
            torch.ones(B_, 5, 1, device=dev),
        ], dim=-1)
    else:
        # Absolute metadata: row (3) + col (3) + comp (2) + facet_kind (5) + slot (S) + is_query (1)
        row, col = torch.div(p_arange, 3, rounding_mode="floor"), p_arange % 3
        rc_ctx = torch.cat([F.one_hot(row, 3), F.one_hot(col, 3)], dim=-1).float()  # [8, 6]
        rc_qry = torch.tensor([0, 0, 1, 0, 0, 1], dtype=torch.float, device=dev)    # (2, 2)
        kk = F.one_hot(k, 2).float()                                                # [B, 2]
        K5 = torch.eye(5, device=dev)
        slot_oh = F.one_hot(data.slot[v[..., 0].clamp(min=0)], S).float()           # [B, 8, M, S]
        zero_slot = torch.zeros(S, device=dev)

        ent_meta = torch.cat([
            rc_ctx[None, :, None, None].expand(B_, C, M, 3, 6),
            kk[:, None, None, None].expand(B_, C, M, 3, 2),
            K5[:3].view(1, 1, 1, 3, 5).expand(B_, C, M, 3, 5),
            slot_oh[:, :, :, None, :].expand(B_, C, M, 3, S),
            torch.zeros(B_, C, M, 3, 1, device=dev),
        ], dim=-1)
        num_meta = torch.cat([
            rc_ctx[None, :, None].expand(B_, C, 1, 6),
            kk[:, None, None].expand(B_, C, 1, 2),
            K5[3].view(1, 1, 1, 5).expand(B_, C, 1, 5),
            zero_slot.view(1, 1, 1, S).expand(B_, C, 1, S),
            torch.zeros(B_, C, 1, 1, device=dev),
        ], dim=-1)
        pos_meta = torch.cat([
            rc_ctx[None, :, None].expand(B_, C, 1, 6),
            kk[:, None, None].expand(B_, C, 1, 2),
            K5[4].view(1, 1, 1, 5).expand(B_, C, 1, 5),
            zero_slot.view(1, 1, 1, S).expand(B_, C, 1, S),
            torch.zeros(B_, C, 1, 1, device=dev),
        ], dim=-1)
        qry_meta = torch.cat([
            rc_qry.view(1, 1, 6).expand(B_, 5, 6),
            kk[:, None].expand(B_, 5, 2),
            K5[None].expand(B_, 5, 5),
            zero_slot.view(1, 1, S).expand(B_, 5, S),
            torch.ones(B_, 5, 1, device=dev),
        ], dim=-1)

    ent_tok = (torch.cat([ent_codes, ent_meta], dim=-1) * sel[..., None, None].float()).reshape(B_, C * M * 3, -1)
    num_tok = torch.cat([num_codes, num_meta], dim=-1).reshape(B_, C, -1)
    pos_tok = torch.cat([pos_codes, pos_meta], dim=-1).reshape(B_, C, -1)
    qry_tok = torch.cat([qry_codes, qry_meta], dim=-1)
    tok_x = torch.cat([ent_tok, num_tok, pos_tok, qry_tok], dim=1)

    ent_mask = sel[..., None].expand(B_, C, M, 3).reshape(B_, C * M * 3)
    other_mask = torch.ones(B_, C + C + 5, dtype=torch.bool, device=dev)
    mask = torch.cat([ent_mask, other_mask], dim=1)

    # Structural IDs for pairwise bias
    a3 = torch.arange(3, device=dev)
    m_arange = torch.arange(M, device=dev)
    ent_p = p_arange[None, :, None, None].expand(B_, C, M, 3).reshape(B_, C * M * 3)
    ent_o = (p_arange[:, None] * M + m_arange[None, :])[None, :, :, None].expand(B_, C, M, 3).reshape(B_, C * M * 3)
    ent_k = a3.view(1, 1, 1, 3).expand(B_, C, M, 3).reshape(B_, C * M * 3)
    ent_s = v[..., 0][..., None].expand(B_, C, M, 3).reshape(B_, C * M * 3)

    num_p = p_arange[None, :].expand(B_, C)
    pos_p = p_arange[None, :].expand(B_, C)
    qry_p = torch.full((B_, 5), 8, dtype=torch.long, device=dev)
    p_ids = torch.cat([ent_p, num_p, pos_p, qry_p], dim=1)

    neg_c = torch.full((B_, C), -1, dtype=torch.long, device=dev)
    neg_q = torch.full((B_, 5), -1, dtype=torch.long, device=dev)
    o_ids = torch.cat([ent_o, neg_c, neg_c, neg_q], dim=1)
    s_ids = torch.cat([ent_s, neg_c, neg_c, neg_q], dim=1)

    num_k = torch.full((B_, C), 3, dtype=torch.long, device=dev)
    pos_k = torch.full((B_, C), 4, dtype=torch.long, device=dev)
    qry_k = torch.arange(5, device=dev)[None, :].expand(B_, 5)
    k_ids = torch.cat([ent_k, num_k, pos_k, qry_k], dim=1)

    return tok_x, mask, p_ids, o_ids, k_ids, s_ids


NEW_ARCHS = ("obj-tf", "facet-tf-pure", "facet-tf-abs", "facet-tf-sym", "facet-tf-grid")
ALL_ARCHS = ("mlp", "gnn", "attr-abs", "attr-rel") + NEW_ARCHS


def _fast_labelled_gnn_forward(self, x, ids, mask):
    """L3-cache-friendly chunked execution of TB.LabelledGNN.forward: avoids allocating 2.25 GB [B, N, N, H]
    tensors per layer on CPU (which causes OS mmap/munmap page-fault storms), keeping working memory < 20 MB
    with bit-for-bit identical math, parameter names, and gradients.
    """
    h = self.drop(F.relu(self.enc(x)))
    n = x.shape[1]
    w = (mask[:, None, :] & ~torch.eye(n, dtype=torch.bool, device=x.device)[None]).to(x.dtype)
    if self.training and self.drop_edge:
        w = w * (torch.rand_like(w) >= self.drop_edge).to(x.dtype)
    denom = w.sum(2).clamp(min=1)[..., None]
    step = 32
    for mi, mj, me, up, norm in zip(self.msg_i, self.msg_j, self.edge, self.upd, self.norm):
        ih = mi(h)
        jh = mj(h)
        chunks = []
        for s in range(0, n, step):
            sl = slice(s, min(s + step, n))
            e_c = ((ids[:, sl, None] == ids[:, None, :]) & (ids[:, sl, None] >= 0)).to(x.dtype)
            m_c = F.relu(ih[:, sl, None] + jh[:, None, :] + me(e_c))
            chunks.append((m_c * w[:, sl, :, None]).sum(2))
        mbar = torch.cat(chunks, dim=1) / denom
        h = norm(h + self.drop(F.relu(up(torch.cat([h, mbar], -1)))))
    return h


def build_any(arch, meta, h, norm=False, dropout=0.0, drop_edge=0.0):
    if arch in ("mlp", "gnn", "attr-abs", "attr-rel"):
        m = TB.build(arch, meta, h, norm, dropout, drop_edge)
        if arch in ("attr-abs", "attr-rel") and not torch.cuda.is_available():
            import types
            m.attr.forward = types.MethodType(_fast_labelled_gnn_forward, m.attr)
            m.pos.forward = types.MethodType(_fast_labelled_gnn_forward, m.pos)
        return m
    T, S, n, P = meta["therm"], len(meta["slots"]), meta["n_cols"], meta["n_pos"]
    d_out = 4 * T + P
    if arch == "obj-tf":
        d_in = 3 + n + S + 2 + 3 * T + 1
        return ObjectTransformer(d_in, h, d_out, layers=4, n_heads=4, dropout=dropout)
    mode = {"facet-tf-pure": "pure", "facet-tf-abs": "abs", "facet-tf-sym": "sym", "facet-tf-grid": "grid"}[arch]
    if mode == "grid":
        d_tok = (P + 6) + (6 + 4 + 1)
    else:
        d_val = max(T, P)
        d_meta = 10 if mode == "sym" else (6 + 2 + 5 + S + 1)
        d_tok = d_val + d_meta
    return UnifiedFacetTransformer(d_tok, h, T, P, mode=mode, layers=4, n_heads=4, dropout=dropout)


def width_for_any(arch, meta, budget, norm=False):
    if arch in ("mlp", "gnn", "attr-abs", "attr-rel"):
        return TB.width_for(arch, meta, budget, norm)
    step = 4  # multiple of n_heads=4
    h = step
    while TB.n_weights(build_any(arch, meta, h + step, norm)) <= budget:
        h += step
    return min((h, h + step), key=lambda w: abs(TB.n_weights(build_any(arch, meta, w, norm)) - budget))


def _trim_data_view(data, idx):
    """Shallow view of data with trailing unused object slots trimmed for this batch (lossless speedup for GNNs)."""
    rows = torch.as_tensor(idx, device=data.vals.device)
    occ_any = (data.vals[rows, :data.m["n_ctx"], :, 0] >= 0).any(dim=0).any(dim=0)
    nz = torch.nonzero(occ_any, as_tuple=False)
    m_used = max(1, int(nz[-1].item()) + 1) if len(nz) > 0 else 1
    if m_used >= data.vals.shape[2]:
        return data
    d = copy.copy(data)
    d.vals = data.vals[:, :, :m_used, :]
    d.comp = data.comp[:, :, :m_used]
    return d


def forward_batch(model, arch, data, idx, k, swap=None):
    if arch == "mlp":
        return model(*TB.model_input(arch, data, idx, k, swap))
    if arch in ("gnn", "attr-abs", "attr-rel"):
        d_view = _trim_data_view(data, idx)
        return model(*TB.model_input(arch, d_view, idx, k, swap))
    if arch == "obj-tf":
        d_view = _trim_data_view(data, idx)
        return model(*d_view.gnn_input(idx, k, swap))
    mode = {"facet-tf-pure": "pure", "facet-tf-abs": "abs", "facet-tf-sym": "sym", "facet-tf-grid": "grid"}[arch]
    return model(*build_facet_tokens(data, idx, k, mode=mode, swap=swap))


@torch.no_grad()
def evaluate_detailed(model, arch, data, meta, z_split_extra=None):
    model.eval()
    dev = data.vals.device
    bs = 64 if (arch.startswith("attr") or arch.startswith("facet")) else 256
    outs = []
    for s in range(0, len(data.units), bs):
        u = data.units[s:s + bs]
        k = torch.as_tensor(u[:, 1], device=dev)
        outs.append(torch.sigmoid(forward_batch(model, arch, data, u[:, 0], k)))
    out = torch.cat(outs)

    k_all = torch.as_tensor(data.units[:, 1], device=dev)
    cand = torch.cat([data.candidate_targets(data.units[s:s + 512, 0], k_all[s:s + 512]) for s in range(0, len(k_all), 512)])
    tgt = torch.cat([data.batch_target(data.units[s:s + 512, 0], k_all[s:s + 512]) for s in range(0, len(k_all), 512)])
    mse = float(((out - tgt) ** 2).mean())
    d = ((out[:, None] - cand) ** 2).sum(-1).cpu().numpy()
    out_np, tgt_np = out.cpu().numpy(), tgt.cpu().numpy()
    parts = TB.spec_parts(meta)
    n = len(data.y)
    dist = np.zeros((n, 8))
    ok = {p: np.ones(n, bool) for p in parts}
    for j, (i, _) in enumerate(data.units):
        dist[i] += d[j]
        got, want = TB.decode(out_np[j], meta), TB.decode(tgt_np[j], meta)
        for p, sl in parts.items():
            ok[p][i] &= bool((got[sl] == want[sl]).all())

    best = dist <= dist.min(1, keepdims=True) + 1e-9
    matched = best[np.arange(n), data.y] & (best.sum(1) == 1)
    exact = np.logical_and.reduce(list(ok.values()))

    per_cfg = {}
    for c in np.unique(data.cfg[data.keep]):
        sel = (data.cfg == c) & data.keep
        per_cfg[meta["constellations"][c]] = [int(matched[sel].sum()), int(sel.sum())]

    by_dir = {}
    by_pos_rule = {}
    if z_split_extra is not None:
        if z_split_extra.get("dir") is not None and "directions" in meta:
            dir_arr = z_split_extra["dir"]
            for di, dname in enumerate(meta["directions"]):
                sel = (dir_arr == di) & data.keep
                if sel.any():
                    by_dir[dname] = {
                        "n": int(sel.sum()),
                        "matched": float(matched[sel].mean()),
                        "exact": float(exact[sel].mean()),
                    }
        if z_split_extra.get("pos_rules") is not None and "pos_rules" in meta:
            pr_arr = z_split_extra["pos_rules"]
            for ri, rname in enumerate(meta["pos_rules"]):
                if rname == "Constant":
                    continue
                sel = (pr_arr == ri).any(axis=1) & data.keep
                if sel.any():
                    by_pos_rule[rname] = {
                        "n": int(sel.sum()),
                        "matched": float(matched[sel].mean()),
                        "exact": float(exact[sel].mean()),
                    }

    model.train()
    return {
        "mse": mse,
        "matched": float(matched[data.keep].mean()),
        "exact": float(exact[data.keep].mean()),
        "exact_parts": {p: float(v[data.keep].mean()) for p, v in ok.items()},
        "per_constellation": per_cfg,
        "by_direction": by_dir,
        "by_pos_rule": by_pos_rule,
    }


def transform_data(data, name, meta):
    if name == "transpose":
        if meta["n_cols"] != 3:
            return None
        d = copy.copy(data)
        perm = torch.tensor([0, 3, 6, 1, 4, 7, 2, 5] + list(range(8, data.vals.shape[1])),
                            device=data.vals.device, dtype=torch.long)
        d.vals = data.vals[:, perm]
        d.comp = data.comp[:, perm]
        return d
    return TB.transformed(data, name, meta)


@torch.no_grad()
def check_symmetries_float64(model, arch, data, meta, n_puzzles=28):
    m64 = copy.deepcopy(model).double().eval()
    T = meta["therm"]
    picks = np.concatenate([
        np.flatnonzero(data.cfg == c)[:max(1, n_puzzles // len(np.unique(data.cfg)))]
        for c in np.unique(data.cfg)
    ])
    units = data.units[np.isin(data.units[:, 0], picks)]
    where = {(int(i), int(k)): j for j, (i, k) in enumerate(units)}

    def run64(d):
        # Temporarily convert float outputs inside forward by running model in float64
        # Note: forward_batch builds float32 tensors; hook linear enc or cast inputs
        res = []
        for s in range(0, len(units), 16):
            u = units[s:s + 16]
            k = torch.as_tensor(u[:, 1], device=d.vals.device)
            if arch in ("mlp", "gnn", "attr-abs", "attr-rel"):
                args = TB.model_input(arch, d, u[:, 0], k)
                args = [a.double() if a.is_floating_point() else a for a in args]
                res.append(m64(*args))
            elif arch == "obj-tf":
                x, mask = d.gnn_input(u[:, 0], k)
                res.append(m64(x.double(), mask))
            else:
                mode = {"facet-tf-pure": "pure", "facet-tf-abs": "abs", "facet-tf-sym": "sym", "facet-tf-grid": "grid"}[arch]
                tx, mask, pi, oi, ki, si = build_facet_tokens(d, u[:, 0], k, mode=mode)
                res.append(m64(tx.double(), mask, pi, oi, ki, si))
        return torch.cat(res)

    base = run64(data)
    diffs = {}
    for t in ("objects", "rows12", "transpose", "size-colour", "mirror"):
        dt = transform_data(data, t, meta)
        if dt is None:
            continue
        o = run64(dt)
        if t == "size-colour":
            want = base.clone()
            want[:, T:2 * T], want[:, 2 * T:3 * T] = base[:, 2 * T:3 * T], base[:, T:2 * T]
            diff = float((o - want).abs().max())
        elif t == "mirror":
            lr = [meta["constellations"].index(c) for c in TB.MIRRORED if c in meta["constellations"]]
            on = np.isin(data.cfg[units[:, 0]], lr)
            js = [int(j) for j in np.flatnonzero(on)]
            if not js:
                continue
            other = [where[(int(units[j, 0]), 1 - int(units[j, 1]))] for j in js]
            diff = float((o[js, :4 * T] - base[other, :4 * T]).abs().max())
        else:
            diff = float((o - base).abs().max())
        diffs[t] = diff
        print(f"  symmetry {t:12s} max |diff| = {diff:.2e}", flush=True)
    return diffs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="iraven_iq")
    ap.add_argument("--arch", required=True, choices=ALL_ARCHS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--norm", action="store_true")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--drop-edge", type=float, default=0.0)
    ap.add_argument("--wd", type=float, default=0.5)
    ap.add_argument("--schedule", choices=["constant", "cosine"], default="cosine")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--n-train", type=int, default=None, help="train puzzles per constellation (default: all)")
    ap.add_argument("--train-dirs", default=None, help="comma list of directions to keep in train/sel (e.g. row)")
    ap.add_argument("--hold-dir", default=None, help="direction to hold out of train/sel (e.g. col)")
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = torch default)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--data-dir", default="experiments/baselines/data")
    ap.add_argument("--out", default="experiments/iq_runs")
    ap.add_argument("--check-symmetry-only", action="store_true")
    args = ap.parse_args()

    if args.batch is None:
        args.batch = 64 if (args.arch.startswith("attr") or args.arch.startswith("facet")) else 128

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    z = np.load(os.path.join(args.data_dir, f"{args.data}.npz"))
    meta = json.loads(str(z["meta"]))
    sets = {s: TB.Data(z, s, meta, dev) for s in ("train", "sel", "unseen")}
    extras = {
        s: {
            "dir": z[f"{s}_dir"] if f"{s}_dir" in z else None,
            "pos_rules": z[f"{s}_pos_rules"] if f"{s}_pos_rules" in z else None,
        }
        for s in ("train", "sel", "unseen")
    }
    for d in sets.values():
        TB.check(d, meta)

    if args.n_train is not None:
        keep = TB.first_per_layout(sets["train"].cfg, args.n_train)
        TB.restrict(sets["train"], keep)

    if args.train_dirs or args.hold_dir:
        assert "directions" in meta, "--train-dirs / --hold-dir require a multi-directional dataset"
        for s in ("train", "sel"):
            keep = sets[s].keep.copy()
            d_arr = extras[s]["dir"]
            if args.train_dirs:
                allowed = [meta["directions"].index(dn) for dn in args.train_dirs.split(",")]
                keep &= np.isin(d_arr, allowed)
            if args.hold_dir:
                held = meta["directions"].index(args.hold_dir)
                keep &= (d_arr != held)
            TB.restrict(sets[s], keep)

    budget = int(round(args.scale * meta["budget"]))
    h = args.width or width_for_any(args.arch, meta, budget, args.norm)
    model = build_any(args.arch, meta, h, args.norm, args.dropout, args.drop_edge).to(dev)

    print(f"=== {args.arch} on {args.data} (n_train={args.n_train or 'all'}/cfg) | width={h} | "
          f"weights={TB.n_weights(model)} (budget={budget}) | device={dev} ===", flush=True)
    sym_diffs = check_symmetries_float64(model, args.arch, sets["sel"], meta)
    if args.check_symmetry_only:
        return

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in params if p.dim() > 1], "weight_decay": args.wd},
            {"params": [p for p in params if p.dim() <= 1], "weight_decay": 0.0},
        ],
        lr=args.lr,
    )
    per_epoch = -(-len(sets["train"].units) // args.batch)
    warm_steps = args.warmup * per_epoch
    total_steps = args.epochs * per_epoch

    def lr_factor(step):
        if warm_steps > 0 and step < warm_steps:
            return float(step + 1) / float(warm_steps)
        if args.schedule == "cosine":
            return 0.5 * (1.0 + math.cos(math.pi * (step - warm_steps) / max(1, total_steps - warm_steps)))
        return 1.0

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)

    ntag = f"_n{args.n_train}" if args.n_train is not None else "_nall"
    stag = f"_x{args.scale:g}" if args.scale != 1.0 else ""
    dtag = (f"_only-{args.train_dirs.replace(',', '-')}" if args.train_dirs else "") + \
           (f"_hold-{args.hold_dir}" if args.hold_dir else "")
    run_name = f"{args.data}_{args.arch}{ntag}{stag}{dtag}" + (f"_{args.tag}" if args.tag else "") + f"_s{args.seed}"
    out_dir = os.path.join(args.out, run_name)
    os.makedirs(out_dir, exist_ok=True)

    info = {
        "args": vars(args),
        "width": h,
        "weights": TB.n_weights(model),
        "budget": budget,
        "device": str(dev),
        "symmetries_random_weights": sym_diffs,
        "puzzles": {s: int(d.keep.sum()) for s, d in sets.items()},
        "samples": {s: len(d.units) for s, d in sets.items()},
    }

    train_d = sets["train"]
    hist = []
    best = None

    # Group training units by constellation max-object bucket for fast padded batching, then shuffle all batches
    cfg_of_unit = train_d.cfg[train_d.units[:, 0]]
    # Bucket 0: single-object components; Bucket 1: 2x2 grids (cfg 1, 6); Bucket 2: 3x3 grid (cfg 2)
    bucket_id = np.where(cfg_of_unit == 2, 2, np.where((cfg_of_unit == 1) | (cfg_of_unit == 6), 1, 0))

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        losses = []
        if args.arch != "mlp":
            batches = []
            for b_id in (0, 1, 2):
                u_b = train_d.units[bucket_id == b_id]
                if len(u_b) > 0:
                    u_b = u_b[np.random.permutation(len(u_b))]
                    for s in range(0, len(u_b), args.batch):
                        batches.append(u_b[s:s + args.batch])
            perm_b = np.random.permutation(len(batches))
            iter_batches = [batches[i] for i in perm_b]
        else:
            units = train_d.units[np.random.permutation(len(train_d.units))]
            iter_batches = [units[s:s + args.batch] for s in range(0, len(units), args.batch)]

        for b in iter_batches:
            opt.zero_grad()
            k = torch.as_tensor(b[:, 1], device=dev)
            out = forward_batch(model, args.arch, train_d, b[:, 0], k)
            loss = F.mse_loss(torch.sigmoid(out), train_d.batch_target(b[:, 0], k))
            loss.backward()
            if args.clip > 0:
                nn.utils.clip_grad_norm_(params, args.clip)
            opt.step()
            sched.step()
            losses.append(float(loss.item()))

        if ep % args.eval_every != 0 and ep != args.epochs:
            continue

        sel_res = evaluate_detailed(model, args.arch, sets["sel"], meta, extras["sel"])
        un_res = evaluate_detailed(model, args.arch, sets["unseen"], meta, extras["unseen"])
        rec = {
            "epoch": ep,
            "train_loss": float(np.mean(losses)),
            "sel": sel_res,
            "unseen": un_res,
            "seconds": time.time() - t0,
        }
        hist.append(rec)
        dirs_str = " ".join(f"{dn}:{100*v['matched']:.1f}" for dn, v in un_res["by_direction"].items())
        print(f"epoch {ep:4d} | loss {rec['train_loss']:.5f} | sel {100*sel_res['matched']:5.1f}% | "
              f"unseen matched {100*un_res['matched']:5.1f}% exact {100*un_res['exact']:5.1f}% | "
              f"[{dirs_str}] ({rec['seconds']:.1f}s)", flush=True)

        if best is None or sel_res["matched"] > best["sel"]["matched"]:
            best = rec
            torch.save(model.state_dict(), os.path.join(out_dir, "model_best.pt"))
        json.dump(hist, open(os.path.join(out_dir, "history.json"), "w"))
        json.dump(dict(info, best=best), open(os.path.join(out_dir, "best.json"), "w"), indent=1)

    model.load_state_dict(torch.load(os.path.join(out_dir, "model_best.pt"), map_location=dev))
    transforms = {}
    for tname in ("rows12", "transpose", "mirror"):
        dt = transform_data(sets["unseen"], tname, meta)
        if dt is not None:
            transforms[tname] = evaluate_detailed(model, args.arch, dt, meta)
            print(f"  transform {tname:10s}: unseen matched {100*transforms[tname]['matched']:5.1f}% "
                  f"exact {100*transforms[tname]['exact']:5.1f}%", flush=True)

    # Also score once on held-out test split if present
    test_path = os.path.join(args.data_dir, f"{args.data}_test.npz")
    test_res = None
    if os.path.isfile(test_path):
        zt = np.load(test_path)
        test_d = TB.Data(zt, "test", meta, dev)
        TB.check(test_d, meta)
        test_extra = {
            "dir": zt["test_dir"] if "test_dir" in zt else None,
            "pos_rules": zt["test_pos_rules"] if "test_pos_rules" in zt else None,
        }
        test_res = evaluate_detailed(model, args.arch, test_d, meta, test_extra)
        print(f"  test split          : matched {100*test_res['matched']:5.1f}% "
              f"exact {100*test_res['exact']:5.1f}%", flush=True)

    final_info = dict(info, best=best, transforms=transforms, test=test_res)
    json.dump(final_info, open(os.path.join(out_dir, "best.json"), "w"), indent=1)
    print(f"Best (epoch {best['epoch']}): unseen matched {100*best['unseen']['matched']:.1f}%, "
          f"exact {100*best['unseen']['exact']:.1f}% -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
