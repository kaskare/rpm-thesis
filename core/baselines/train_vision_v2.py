#!/usr/bin/env python3
"""Track 2 Black-Box End-to-End Vision Baselines for I-RAVEN-IQ-v2 (`iraven_iq_v2`).

Compatible with Python 3.7 and PyTorch 1.11 (conda env `nvsa`).
Reads 80x80 rendered images from `iraven_iq_v2_images.npz` and `iraven_iq_v2_test_images.npz`.

Covers BOTH major end-to-end visual IQ paradigms:
  A. 8-Panel Generative Vision (candidates never seen in training; predicts 34x32 slot-bound logits):
     - `cnn-8`          : 4-stage ResNet over 8 stacked context channels [B, 8, 80, 80] + layout token
     - `vit-8`          : Monolithic matrix ViT over [B, 1, 240, 240] (missing cell blank, 16x16 patches)
     - `vit-sym-8`      : 2D-Transpose-Symmetric ViT over 8 context panels (shared intra-panel patch
                          embeddings + 6 Ravanbakhsh outer-transpose cell-orbit embeddings)

  B. 16-Panel Discriminative Pure-Pixel Vision (ZERO symbolic labels even during training! Trained purely
     from 16 panel images + multiple-choice answer index `y in 0..7` via 8-way Cross-Entropy):
     - `resnet-16`      : Classic RAVEN/I-RAVEN 9-channel ResNet scoring each completed 3x3 candidate stack
                          [B*8, 9, 80, 80] -> 8 logits.
     - `panel-tf-sym-16`: Shared per-panel ResNet spatial encoder (preserving 5x5 2D layout inside every panel)
                          + 4-layer 2D-Transpose-Symmetric Relational Transformer (45 Ravanbakhsh cell-pair
                          orbits) over each 9-panel candidate matrix -> 8 logits. Provably outer-transpose
                          invariant (`score(transpose(ctx), cand) == score(ctx, cand)` in float64!).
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
import train_iq_v2 as T2


class ResBlock2d(nn.Module):
    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.skip = (
            nn.Identity()
            if (stride == 1 and c_in == c_out)
            else nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))
        )

    def forward(self, x):
        y = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))
        return F.relu(y + self.skip(x))


def _make_resnet_stages(c_in, base_c):
    # 80 -> 40 (stem) -> 40 (s0) -> 20 (s1) -> 10 (s2) -> 5 (s3)
    stem = nn.Sequential(nn.Conv2d(c_in, base_c, 3, 2, 1, bias=False), nn.BatchNorm2d(base_c), nn.ReLU())
    widths = [base_c, 2 * base_c, 4 * base_c, 8 * base_c]
    blocks = []
    for i, w in enumerate(widths):
        w_prev = widths[max(i - 1, 0)]
        blocks.append(ResBlock2d(w_prev, w, stride=(2 if i > 0 else 1)))
        blocks.append(ResBlock2d(w, w, stride=1))
    return stem, nn.Sequential(*blocks), 8 * base_c


# ── A. 8-Panel Generative Vision Models ──────────────────────────────────────
class CNN8V2(nn.Module):
    def __init__(self, base_c=24):
        super().__init__()
        self.stem, self.stages, c_out = _make_resnet_stages(8, base_c)
        # Preserve 2x2 spatial quadrants before head so panel positions aren't completely washed out
        self.pool = nn.AdaptiveAvgPool2d((2, 2))
        d_feat = c_out * 4 + 8
        self.head = nn.Sequential(
            nn.Linear(d_feat, 2 * c_out),
            nn.LayerNorm(2 * c_out),
            nn.GELU(),
            nn.Linear(2 * c_out, T2.N_POS_V2 * 32),
        )

    def forward(self, ctx_img, cfg_id):
        # ctx_img: [B, 8, 80, 80] in [0, 1] (ink=1)
        x = self.pool(self.stages(self.stem(ctx_img))).flatten(1)
        x = torch.cat([x, F.one_hot(cfg_id, 8).to(ctx_img.dtype)], dim=1)
        return self.head(x).view(-1, T2.N_POS_V2, 32)


class ViT8V2(nn.Module):
    def __init__(self, h=128, patch=16, depth=6, dropout=0.0):
        super().__init__()
        assert h % 32 == 0
        n_tok = (240 // patch) ** 2  # 15x15 = 225
        self.embed = nn.Conv2d(1, h, patch, stride=patch)
        self.pos = nn.Parameter(torch.zeros(1, n_tok, h))
        self.query = nn.Parameter(torch.zeros(8, h))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.query, std=0.02)
        layer = nn.TransformerEncoderLayer(
            h, h // 32, 4 * h, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.blocks = nn.TransformerEncoder(layer, depth)
        self.norm = nn.LayerNorm(h)
        self.head = nn.Linear(h, T2.N_POS_V2 * 32)

    def forward(self, ctx_img, cfg_id):
        # Assemble 3x3 matrix image [B, 1, 240, 240] with missing cell (2, 2) blank
        B_, _, s, _ = ctx_img.shape
        nine = torch.cat([ctx_img, torch.zeros_like(ctx_img[:, :1])], dim=1).view(B_, 3, 3, s, s)
        mat = nine.permute(0, 1, 3, 2, 4).reshape(B_, 1, 3 * s, 3 * s)
        x = self.embed(mat).flatten(2).transpose(1, 2) + self.pos
        x = torch.cat([x, self.query[cfg_id][:, None, :]], dim=1)
        out = self.head(self.norm(self.blocks(x)[:, -1]))
        return out.view(B_, T2.N_POS_V2, 32)


class ViTSym8V2(nn.Module):
    """2D-Transpose-Symmetric ViT over 8 context panels (shared intra-panel patch pos + 6 outer cell orbits)."""

    def __init__(self, h=128, patch=16, depth=6, dropout=0.0):
        super().__init__()
        assert h % 32 == 0
        n_sub = (80 // patch) ** 2  # 25
        self.embed = nn.Conv2d(1, h, patch, stride=patch)
        self.pos = nn.Parameter(torch.zeros(1, 1, n_sub, h))
        self.cell_emb = nn.Parameter(torch.zeros(1, 6, 1, h))
        self.query = nn.Parameter(torch.zeros(8, h))
        for t in (self.pos, self.cell_emb, self.query):
            nn.init.trunc_normal_(t, std=0.02)
        self.register_buffer("cell_orb", torch.tensor(T2.CELL_ORBIT_LIST[:8], dtype=torch.long), persistent=False)
        layer = nn.TransformerEncoderLayer(
            h, h // 32, 4 * h, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.blocks = nn.TransformerEncoder(layer, depth)
        self.norm = nn.LayerNorm(h)
        self.head = nn.Linear(h, T2.N_POS_V2 * 32)

    def forward(self, ctx_img, cfg_id):
        B_, C, s, _ = ctx_img.shape
        x = self.embed(ctx_img.reshape(B_ * C, 1, s, s)).flatten(2).transpose(1, 2)
        x = x.view(B_, C, -1, x.shape[-1]) + self.pos + self.cell_emb[:, self.cell_orb]
        x = torch.cat([x.flatten(1, 2), self.query[cfg_id][:, None, :]], dim=1)
        out = self.head(self.norm(self.blocks(x)[:, -1]))
        return out.view(B_, T2.N_POS_V2, 32)


# ── B. 16-Panel Discriminative Pure-Pixel Vision Models (Zero Symbolic Labels!) ─
class ResNet16V2(nn.Module):
    """Classic 9-channel 16-panel discriminative ResNet: scores each [ctx_0..7, cand_c] 9-channel stack."""

    def __init__(self, base_c=20):
        super().__init__()
        self.stem, self.stages, c_out = _make_resnet_stages(9, base_c)
        self.pool = nn.AdaptiveAvgPool2d((2, 2))
        self.head = nn.Sequential(
            nn.Linear(c_out * 4, c_out),
            nn.ReLU(),
            nn.Linear(c_out, 1),
        )

    def forward(self, ctx_img, cand_img):
        # ctx_img: [B, 8, 80, 80], cand_img: [B, 8, 80, 80]
        B_, _, s, _ = ctx_img.shape
        ctx_exp = ctx_img[:, None, :, :, :].expand(B_, 8, 8, s, s)
        cnd_exp = cand_img[:, :, None, :, :]  # [B, 8, 1, s, s]
        nine = torch.cat([ctx_exp, cnd_exp], dim=2).reshape(B_ * 8, 9, s, s)
        feat = self.pool(self.stages(self.stem(nine))).flatten(1)
        return self.head(feat).view(B_, 8)


class PanelTFSym16V2(nn.Module):
    """Per-panel shared spatial ResNet encoder + 4-layer 2D-Transpose-Symmetric 3x3 Relational Transformer!
    Trains purely from 16 raw images + multiple-choice answer `y` (zero symbolic labels), while preserving:
      1. 2D spatial geometry inside each panel (3x3 spatial feature grid flattened -> H, no global avg pool!)
      2. Exact outer 3x3 matrix transpose invariance `(r, c) <-> (c, r)` via 45 Ravanbakhsh cell-pair orbits!
    """

    def __init__(self, base_c=16, h=128, layers=4, n_heads=4, dropout=0.0):
        super().__init__()
        self.stem, self.stages, c_out = _make_resnet_stages(1, base_c)
        self.pool = nn.AdaptiveAvgPool2d((3, 3))
        self.panel_proj = nn.Sequential(
            nn.Linear(c_out * 9, h),
            nn.LayerNorm(h),
            nn.GELU(),
        )
        self.cell_emb = nn.Parameter(torch.zeros(6, h))
        nn.init.trunc_normal_(self.cell_emb, std=0.02)

        self.blocks = nn.ModuleList([
            T2.RelSelfAttentionBlockV2(h, n_heads=n_heads, n_panel_pairs=45, n_struct=2, ffn_mult=2, dropout=dropout)
            for _ in range(layers)
        ])
        self.norm = nn.LayerNorm(h)
        self.score_head = nn.Linear(h, 1)

        self.register_buffer("cell_orb9", torch.tensor(T2.CELL_ORBIT_LIST, dtype=torch.long), persistent=False)
        self.register_buffer("pair_orb9", torch.tensor(T2.PAIR_ORBIT_NP, dtype=torch.long), persistent=False)

    def forward(self, ctx_img, cand_img):
        B_, _, s, _ = ctx_img.shape
        dev = ctx_img.device
        # Encode all 16 panels of every puzzle in ONE shared batch [B*16, 1, 80, 80]!
        all16 = torch.cat([ctx_img, cand_img], dim=1).reshape(B_ * 16, 1, s, s)
        z = self.panel_proj(self.pool(self.stages(self.stem(all16))).flatten(1)).view(B_, 16, -1)  # [B, 16, H]

        z_ctx = z[:, :8]   # [B, 8, H]
        z_cnd = z[:, 8:]   # [B, 8, H]

        # Form 8 candidate 9-panel sequences [B*8, 9, H]
        seq9 = torch.cat([
            z_ctx[:, None, :, :].expand(B_, 8, 8, z.shape[-1]),
            z_cnd[:, :, None, :],
        ], dim=2).reshape(B_ * 8, 9, -1)
        seq9 = seq9 + self.cell_emb[self.cell_orb9][None, :, :]

        pair_oh = F.one_hot(self.pair_orb9, 45).to(seq9.dtype)
        struct_oh = F.one_hot(torch.eye(9, dtype=torch.long, device=dev), 2).to(seq9.dtype)
        zeros_3d = torch.zeros((B_ * 8, 9, 9), dtype=seq9.dtype, device=dev)
        mask9 = torch.ones((B_ * 8, 9), dtype=torch.bool, device=dev)

        h = seq9
        for blk in self.blocks:
            h = blk(h, mask9, pair_oh, struct_oh, zeros_3d, zeros_3d)
        h = self.norm(h)
        # Pool cell (2, 2) state + global mean of the 9 cells (both outer-transpose invariant!)
        joint = 0.5 * (h[:, 8] + h.mean(dim=1))
        return self.score_head(joint).view(B_, 8)


VISION_ARCHS = ("cnn-8", "vit-8", "vit-sym-8", "resnet-16", "panel-tf-sym-16")


def build_vision_model(arch, scale=1.0, dropout=0.0, width=None):
    # Parameter counts ~900k-1.1M (standard compact vision scale; adjustable via --scale)
    if arch == "cnn-8":
        bc = max(12, int(round(18 * math.sqrt(scale))))
        return CNN8V2(base_c=bc)
    if arch == "vit-8":
        h = width or (128 if scale <= 1.5 else 256)
        return ViT8V2(h=h, patch=16, depth=6, dropout=dropout)
    if arch == "vit-sym-8":
        h = width or (128 if scale <= 1.5 else 256)
        return ViTSym8V2(h=h, patch=16, depth=6, dropout=dropout)
    if arch == "resnet-16":
        bc = max(12, int(round(22 * math.sqrt(scale))))
        return ResNet16V2(base_c=bc)
    if arch == "panel-tf-sym-16":
        bc = max(12, int(round(16 * math.sqrt(scale))))
        h = 128 if scale <= 1.5 else 192
        return PanelTFSym16V2(base_c=bc, h=h, layers=4, n_heads=4, dropout=dropout)
    raise ValueError(arch)


class VisionSplit80:
    def __init__(self, z_sym, z_im80, split, meta, dev, keep_16=False):
        self.m = meta
        self.dev = dev
        self.keep_16 = keep_16
        self.y = z_sym[f"{split}_y"].astype(np.int64)
        assert np.array_equal(self.y, z_im80[f"{split}_y"]), f"{split}: image y mismatch"
        self.y_dev = torch.as_tensor(self.y, device=dev)
        self.cfg = z_sym[f"{split}_cfg"].astype(np.int64)
        self.cfg_dev = torch.as_tensor(self.cfg, device=dev)
        self.regime = z_sym[f"{split}_regime"].astype(np.int64) if f"{split}_regime" in z_sym else None
        self.subrule = z_sym[f"{split}_subrule"].astype(np.int64) if f"{split}_subrule" in z_sym else None
        self.dir = z_sym[f"{split}_dir"].astype(np.int64) if f"{split}_dir" in z_sym else None

        # Keep uint8 on CPU (only 3.3 GB total across all splits!) and stream mini-batches cleanly to GPU
        self.ctx_u8 = z_im80[f"{split}_img"]  # [N, 8, 80, 80] uint8
        self.cnd_u8 = z_im80[f"{split}_cand_img"] if keep_16 else None

        if not keep_16:
            # Generative 8-panel models need slot labels for generative NLL loss & candidate matching
            vals = torch.as_tensor(z_sym[f"{split}_vals"].astype(np.int64), device=dev)
            N, P, _, _ = vals.shape
            slot_lab = torch.zeros((N, P, T2.N_POS_V2, 6), dtype=torch.long, device=dev)
            bi, pi, mi = torch.nonzero(vals[..., 0] >= 0, as_tuple=True)
            pv = vals[bi, pi, mi, 0]
            av = vals[bi, pi, mi, 1:]
            slot_lab[bi, pi, pv] = torch.cat([torch.ones((len(bi), 1), dtype=torch.long, device=dev), av], dim=1)
            self.slot_lab = slot_lab
        else:
            self.slot_lab = None

        lmask = np.zeros((len(meta["constellations"]), T2.N_POS_V2), dtype=bool)
        for ci, cname in enumerate(meta["constellations"]):
            lmask[ci, T2.POS_MAP_V2[cname]] = True
        self.layout_masks = torch.tensor(lmask, dtype=torch.bool, device=dev)
        self.keep = np.ones(len(self.y), dtype=bool)
        self.indices = np.flatnonzero(self.keep)

    def restrict(self, keep_mask):
        self.keep = keep_mask
        self.indices = np.flatnonzero(self.keep)

    def get_ctx(self, idx_np, transpose=False):
        u = self.ctx_u8[idx_np]
        if transpose:
            u = u[:, [0, 3, 6, 1, 4, 7, 2, 5]]
        return 1.0 - torch.as_tensor(u, device=self.dev, dtype=torch.float32).div_(255.0)

    def get_cnd(self, idx_np):
        return 1.0 - torch.as_tensor(self.cnd_u8[idx_np], device=self.dev, dtype=torch.float32).div_(255.0)


@torch.no_grad()
def evaluate_vision(model, arch, vsplit, meta, bs=128, transpose=False):
    model.eval()
    N = len(vsplit.y)
    matched = np.zeros(N, dtype=bool)
    exact = np.zeros(N, dtype=bool)
    losses = []
    is_16 = arch.endswith("-16")

    all_idx = vsplit.indices
    for s in range(0, len(all_idx), bs):
        sub_np = all_idx[s:s + bs]
        idx_t = torch.as_tensor(sub_np, device=vsplit.dev)
        ctx = vsplit.get_ctx(sub_np, transpose=transpose)
        if is_16:
            cnd = vsplit.get_cnd(sub_np)
            logits8 = model(ctx, cnd)  # [B, 8]
            y_t = vsplit.y_dev[idx_t]
            losses.append(float(F.cross_entropy(logits8, y_t).item()))
            lg_np = logits8.cpu().numpy()
            mx = lg_np.max(1, keepdims=True)
            best = lg_np >= mx - 1e-7
            matched[sub_np] = best[np.arange(len(sub_np)), vsplit.y[sub_np]] & (best.sum(1) == 1)
        else:
            out = model(ctx, vsplit.cfg_dev[idx_t])  # [B, 34, 32]
            vm = vsplit.layout_masks[vsplit.cfg_dev[idx_t]]
            ans_lab = vsplit.slot_lab[idx_t, 8 + vsplit.y_dev[idx_t]]
            cand_lab = vsplit.slot_lab[idx_t, 8:16]
            losses.append(float(T2.slot_generative_loss(out, ans_lab, vm).item()))
            nll = T2.slot_candidate_nll(out, cand_lab, vm).cpu().numpy()
            best = nll <= nll.min(1, keepdims=True) + 1e-7
            matched[sub_np] = best[np.arange(len(sub_np)), vsplit.y[sub_np]] & (best.sum(1) == 1)
            exact[sub_np] = T2.slot_exact_match(out, ans_lab, vm).cpu().numpy()

    keep = vsplit.keep
    n_keep = max(1, int(keep.sum()))

    def _grp(ids, names):
        if ids is None:
            return {}
        out_d = {}
        for gid, gname in enumerate(names):
            sel = keep & (ids == gid)
            if sel.any():
                out_d[gname] = round(100.0 * float(matched[sel].sum()) / float(sel.sum()), 2)
        return out_d

    return {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "matched": float(matched[keep].sum() / n_keep),
        "exact": float(exact[keep].sum() / n_keep),
        "by_regime": _grp(vsplit.regime, meta.get("regimes", [])),
        "by_direction": _grp(vsplit.dir, meta.get("directions", [])),
        "by_constellation": _grp(vsplit.cfg, meta["constellations"]),
        "by_subrule": _grp(vsplit.subrule, meta.get("subrules", [])),
    }


@torch.no_grad()
def check_vision_transpose_float64(model, arch, vsplit):
    m64 = copy.deepcopy(model).double().eval()
    pick = vsplit.indices[:8]
    ctx1 = vsplit.get_ctx(pick, transpose=False).double()
    ctx2 = vsplit.get_ctx(pick, transpose=True).double()
    if arch.endswith("-16"):
        cnd = vsplit.get_cnd(pick).double()
        o1 = m64(ctx1, cnd)
        o2 = m64(ctx2, cnd)
    else:
        cfg_t = vsplit.cfg_dev[torch.as_tensor(pick, device=vsplit.dev)]
        o1 = m64(ctx1, cfg_t)
        o2 = m64(ctx2, cfg_t)
    return float((o1 - o2).abs().max().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="iraven_iq_v2")
    ap.add_argument("--data-dir", default="experiments/baselines/data")
    ap.add_argument("--out", default="experiments/iq_v2_runs")
    ap.add_argument("--arch", choices=VISION_ARCHS, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--warmup", type=int, default=6)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--width", type=int, default=None, help="vit-8 and vit-sym-8 only, instead of --scale; the thesis's ViT has 224")
    ap.add_argument("--n-train", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--check-symmetry", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    z_sym = np.load(os.path.join(args.data_dir, f"{args.data}.npz"))
    z_im80 = np.load(os.path.join(args.data_dir, f"{args.data}_images.npz"))
    meta = json.loads(str(z_sym["meta"]))
    is_16 = args.arch.endswith("-16")

    model = build_vision_model(args.arch, scale=args.scale, dropout=args.dropout, width=args.width).to(dev)
    params = sum(p.numel() for p in model.parameters())

    splits = {s: VisionSplit80(z_sym, z_im80, s, meta, dev, keep_16=is_16) for s in ("train", "sel", "unseen")}
    if args.n_train is not None:
        splits["train"].restrict(splits["train"].keep & T2.first_per_layout(splits["train"].cfg, args.n_train))

    tp_diff = check_vision_transpose_float64(model, args.arch, splits["sel"])
    print(
        f"vision arch={args.arch} weights={params:,} train={len(splits['train'].indices)} "
        f"dev={dev} float64_transpose_diff={tp_diff:.2e}",
        flush=True,
    )
    if args.check_symmetry:
        return

    scale_tag = f"_w{args.width}" if args.width else f"_x{args.scale:g}" if args.scale != 1.0 else ""
    nt_tag = f"_n{args.n_train}" if args.n_train else ""
    run_dir = os.path.join(args.out, f"{args.data}_{args.arch}{scale_tag}{nt_tag}_s{args.seed}")
    os.makedirs(run_dir, exist_ok=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    tr = splits["train"]
    n_batches = (len(tr.indices) + args.batch - 1) // args.batch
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
        print(f"Resumed {args.arch} from epoch {ck['epoch']}", flush=True)

    rng = np.random.RandomState(args.seed + 53)
    t0 = time.time()

    for ep in range(start_ep, args.epochs + 1):
        model.train()
        perm = tr.indices[rng.permutation(len(tr.indices))]
        ep_loss = 0.0
        nb = 0
        for s in range(0, len(perm), args.batch):
            set_lr(step_num)
            step_num += 1
            sub_np = perm[s:s + args.batch]
            idx_t = torch.as_tensor(sub_np, device=dev)
            ctx = tr.get_ctx(sub_np)
            if is_16:
                cnd = tr.get_cnd(sub_np)
                logits8 = model(ctx, cnd)
                loss = F.cross_entropy(logits8, tr.y_dev[idx_t])
            else:
                out = model(ctx, tr.cfg_dev[idx_t])
                vm = tr.layout_masks[tr.cfg_dev[idx_t]]
                ans_lab = tr.slot_lab[idx_t, 8 + tr.y_dev[idx_t]]
                loss = T2.slot_generative_loss(out, ans_lab, vm)

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            nb += 1

        if ep == 1 or ep % args.eval_every == 0 or ep == args.epochs:
            sel_res = evaluate_vision(model, args.arch, splits["sel"], meta)
            uns_res = evaluate_vision(model, args.arch, splits["unseen"], meta)
            is_best = sel_res["matched"] > best["sel_matched"]
            if is_best:
                best = {
                    "arch": args.arch,
                    "supervision": "pixels_and_y_only" if is_16 else "pixels_to_slot_target",
                    "data": args.data,
                    "seed": args.seed,
                    "weights": params,
                    "scale": args.scale,
                    "n_train": args.n_train or (len(tr.indices) // len(meta["constellations"])),
                    "float64_transpose_diff": tp_diff,
                    "epoch": ep,
                    "train_loss": round(ep_loss / max(1, nb), 5),
                    "sel_matched": sel_res["matched"],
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
                f"ep {ep:3d}/{args.epochs} ({time.time() - t0:5.1f}s) loss={ep_loss / max(1, nb):.4f} | "
                f"sel {100 * sel_res['matched']:5.1f}% | unseen {100 * uns_res['matched']:5.1f}% {mark}",
                flush=True,
            )

    model.load_state_dict(torch.load(best_pt, map_location=dev))
    uns_tp = evaluate_vision(model, args.arch, splits["unseen"], meta, transpose=True)
    best["unseen_transposed_matched"] = uns_tp["matched"]

    zt_s = np.load(os.path.join(args.data_dir, f"{args.data}_test.npz"))
    zt_i = np.load(os.path.join(args.data_dir, f"{args.data}_test_images.npz"))
    d_test = VisionSplit80(zt_s, zt_i, "test", meta, dev, keep_16=is_16)
    test_res = evaluate_vision(model, args.arch, d_test, meta, transpose=False)
    test_tp = evaluate_vision(model, args.arch, d_test, meta, transpose=True)
    best["test_matched"] = test_res["matched"]
    best["test_exact"] = test_res["exact"]
    best["test_transposed_matched"] = test_tp["matched"]
    best["test_by_regime"] = test_res["by_regime"]
    best["test_by_direction"] = test_res["by_direction"]
    best["test_by_constellation"] = test_res["by_constellation"]
    best["test_by_subrule"] = test_res["by_subrule"]

    with open(best_json + ".tmp", "w") as f:
        json.dump(best, f, indent=2)
    os.replace(best_json + ".tmp", best_json)
    print(
        f"FINAL VISION [{args.arch}]: test={100 * test_res['matched']:.2f}% | "
        f"test_tp={100 * test_tp['matched']:.2f}% | regimes={test_res['by_regime']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
