#!/usr/bin/env python3
"""Track 3 End-to-End Perception & Neuro-Structural Pipeline for I-RAVEN-IQ-v2 (`iraven_iq_v2`).

Compatible with Python 3.7 and PyTorch 1.11 (conda env `nvsa`).
Reads 160x160 rendered panels directly from `iraven_iq_v2_images160.npz` & `iraven_iq_v2_test_images160.npz`
and ground-truth training slot labels from `iraven_iq_v2.npz`.

Modes:
  1. `train`:
     Trains `SlotViTV2` on single 160x160 panels (using only the first `--n-train` training puzzles per
     constellation so end-to-end data-efficiency curves have zero perception label leakage!).
     Architecture:
       - Early overlapping 4-stage 3x3 Conv stem (stride 2x4 = 16 -> 10x10 = 100 visual tokens)
         that cleanly resolves 2px chiral fins, nested frames, and thin wireframe strokes
       - 34 learned universal slot query tokens
       - 6 Pre-Norm Transformer blocks -> per-slot 32-dim head [occ(1), Type(5), Size(6), Color(10), Angle(8), Chir(2)].
     Best epoch selected on `sel` panels by `panel_right` (every valid layout slot has exact occupancy & all 5 attributes).

  2. `eval-e2e`:
     Evaluates a trained `SlotViTV2` + a trained Track 1 symbolic reasoner (e.g. `slot-facet-tf-sym`)
     100% END TO END from all 16 raw 160x160 panel images on `unseen`, `unseen_transposed`, `test`, and `test_transposed`:
       - `pure_image_matched` : Recognizer reads all 8 context images AND all 8 candidate images;
                                reasoner predicts panel (2,2) distribution from recognized context objects and
                                scores the 8 recognized candidate panels (ZERO ground-truth symbolic labels at test time!).
       - `soft_image_matched` : Same 16-image pipeline, scoring each candidate image by expected log-likelihood
                                under `SlotViTV2`'s continuous candidate posterior probabilities (soft binding!).
       - `gen_xml_matched`    : Recognizer reads 8 context images -> reasoner matched against clean symbolic candidates
                                (directly comparable to 8-panel generative `vit-8` / `cnn-8`).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "core", "baselines"))
import train_iq_v2 as T2


class SlotViTV2(nn.Module):
    """Per-panel 160x160 -> 34 universal slot recognizer with overlapping early conv stem."""

    def __init__(self, h=128, depth=6, dropout=0.0, stem="conv"):
        super().__init__()
        assert h % 32 == 0, "SlotViTV2 width must be a multiple of 32"
        self.h = h
        self.stem_kind = stem
        if stem == "conv":
            # 160 -> 80 -> 40 -> 20 -> 10 (10x10 = 100 tokens with overlapping 3x3 receptive fields!)
            c1 = max(32, h // 4)
            c2 = max(48, h // 2)
            c3 = max(64, (3 * h) // 4)
            self.embed = nn.Sequential(
                nn.Conv2d(1, c1, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(c1),
                nn.GELU(),
                nn.Conv2d(c1, c2, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(c2),
                nn.GELU(),
                nn.Conv2d(c2, c3, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(c3),
                nn.GELU(),
                nn.Conv2d(c3, h, 3, stride=2, padding=1),
            )
            n_patches = 100
        else:
            self.embed = nn.Conv2d(1, h, 16, stride=16)
            n_patches = 100

        self.pos = nn.Parameter(torch.zeros(1, n_patches, h))
        self.slot = nn.Parameter(torch.zeros(1, T2.N_POS_V2, h))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.slot, std=0.02)

        layer = nn.TransformerEncoderLayer(
            h, h // 32, 4 * h, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.blocks = nn.TransformerEncoder(layer, depth)
        self.norm = nn.LayerNorm(h)
        self.head = nn.Linear(h, 32)

    def forward_features(self, img):
        # img: [B, 1, 160, 160] in [0, 1] (ink=1, paper=0)
        x = self.embed(img).flatten(2).transpose(1, 2) + self.pos
        x = torch.cat([x, self.slot.expand(len(x), -1, -1)], dim=1)
        return self.norm(self.blocks(x)[:, -T2.N_POS_V2:])  # [B, 34, h]

    def forward(self, img):
        return self.head(self.forward_features(img))  # [B, 34, 32]


def build_dense_slot_labels_np(vals_np):
    """vals_np [N, 16, M, 6] int16 -> slot_lab [N, 16, 34, 6] int8."""
    N, P, M, _ = vals_np.shape
    lab = np.zeros((N, P, T2.N_POS_V2, 6), dtype=np.int8)
    b_i, p_i, m_i = np.nonzero(vals_np[..., 0] >= 0)
    pos = vals_np[b_i, p_i, m_i, 0]
    lab[b_i, p_i, pos, 0] = 1
    lab[b_i, p_i, pos, 1:] = vals_np[b_i, p_i, m_i, 1:]
    return lab


class PanelSplit160:
    """CPU-resident uint8 [N, 16, 160, 160] panels + int8 [N, 16, 34, 6] slot labels (streams mini-batches to GPU)."""

    def __init__(self, z_sym, z_im160, split, n_train_limit=None):
        cfg = z_sym[f"{split}_cfg"].astype(np.int64)
        if n_train_limit is not None:
            keep = T2.first_per_layout(cfg, n_train_limit)
        else:
            keep = slice(None)
        self.cfg = cfg[keep]
        self.y = z_sym[f"{split}_y"][keep].astype(np.int64)
        assert np.array_equal(self.y, z_im160[f"{split}_y"][keep]), f"{split}: image y mismatch!"

        ctx = z_im160[f"{split}_img"][keep]
        cnd = z_im160[f"{split}_cand_img"][keep]
        self.img = np.concatenate([ctx, cnd], axis=1)  # uint8 [N, 16, 160, 160]
        self.lab = build_dense_slot_labels_np(z_sym[f"{split}_vals"][keep])  # int8 [N, 16, 34, 6]
        self.n_puzzles = len(self.y)
        self.n_panels = self.n_puzzles * 16

    def get_panel_batch(self, flat_idx_np, layout_masks_dev, dev):
        p = flat_idx_np // 16
        q = flat_idx_np % 16
        im_u8 = self.img[p, q]  # [B, 160, 160]
        # Convert to ink=1, paper=0 float32 on GPU
        im = 1.0 - torch.as_tensor(im_u8, device=dev, dtype=torch.float32).div_(255.0).unsqueeze(1)
        lb = torch.as_tensor(self.lab[p, q], device=dev, dtype=torch.long)  # [B, 34, 6]
        cfg_t = torch.as_tensor(self.cfg[p], device=dev, dtype=torch.long)
        vm = layout_masks_dev[cfg_t]  # [B, 34]
        return im, lb, vm


@torch.no_grad()
def evaluate_recognizer_panels(rec, panel_split, layout_masks_dev, dev, bs=256):
    rec.eval()
    total_panels = panel_split.n_panels
    panel_ok = 0
    occ_ok, occ_tot = 0, 0
    attr_ok = np.zeros(5, dtype=np.int64)
    attr_tot = 0

    all_idx = np.arange(total_panels)
    for s in range(0, total_panels, bs):
        sub = all_idx[s:s + bs]
        im, lb, vm = panel_split.get_panel_batch(sub, layout_masks_dev, dev)
        out = rec(im)  # [B, 34, 32]
        panel_ok += int(T2.slot_exact_match(out, lb, vm).sum().item())

        pred_occ = (out[..., 0] > 0).long()
        true_occ = lb[..., 0]
        occ_ok += int(((pred_occ == true_occ) & vm).sum().item())
        occ_tot += int(vm.sum().item())

        on = vm & (true_occ == 1)
        n_on = int(on.sum().item())
        if n_on > 0:
            attr_tot += n_on
            splits = torch.split(out[..., 1:], T2.SPLIT_LOGITS[1:], dim=-1)
            for j, al in enumerate(splits):
                attr_ok[j] += int((al.argmax(dim=-1)[on] == lb[..., j + 1][on]).sum().item())

    names = ("type", "size", "color", "angle", "chirality")
    return {
        "panel_right": float(panel_ok / max(1, total_panels)),
        "slot_occ_acc": float(occ_ok / max(1, occ_tot)),
        "attr_acc": {names[j]: round(100.0 * float(attr_ok[j]) / max(1, attr_tot), 2) for j in range(5)},
    }


@torch.no_grad()
def logits_to_recognized_arrays(logits_16_34_32, cfg_np, meta, dev):
    """Convert recognizer logits [N, 16, 34, 32] (on CPU or GPU) into symbolic `(vals, comp, pred_slot_lab)`
    using ONLY layout slot masks and predicted occupancy/argmax attributes (zero ground-truth labels!)."""
    consts = meta["constellations"]
    N = len(cfg_np)
    maxobj = 12
    vals_np = np.full((N, 16, maxobj, 6), -1, dtype=np.int16)
    comp_np = np.full((N, 16, maxobj), -1, dtype=np.int8)
    pred_lab = np.zeros((N, 16, T2.N_POS_V2, 6), dtype=np.int64)

    occ_np = (logits_16_34_32[..., 0] > 0.0)  # [N, 16, 34] bool
    off = 1
    attr_preds = []
    for dim_a in T2.SPLIT_LOGITS[1:]:
        attr_preds.append(logits_16_34_32[..., off:off + dim_a].argmax(axis=-1))  # [N, 16, 34]
        off += dim_a

    for i in range(N):
        cname = consts[int(cfg_np[i])]
        valid_slots = T2.POS_MAP_V2[cname]
        scomp_map = T2.SLOT_COMP_BY_CFG[cname]
        for p in range(16):
            cnt = 0
            for s in valid_slots:
                if occ_np[i, p, s]:
                    t_v = int(attr_preds[0][i, p, s])
                    s_v = int(attr_preds[1][i, p, s])
                    c_v = int(attr_preds[2][i, p, s])
                    a_v = int(attr_preds[3][i, p, s])
                    ch_v = int(attr_preds[4][i, p, s])
                    pred_lab[i, p, s] = (1, t_v, s_v, c_v, a_v, ch_v)
                    if cnt < maxobj:
                        vals_np[i, p, cnt] = (s, t_v, s_v, c_v, a_v, ch_v)
                        comp_np[i, p, cnt] = scomp_map[s]
                        cnt += 1

    return (
        torch.as_tensor(vals_np, dtype=torch.long, device=dev),
        torch.as_tensor(comp_np, dtype=torch.long, device=dev),
        torch.as_tensor(pred_lab, dtype=torch.long, device=dev),
    )


def soft_candidate_nll(reasoner_logits_34, rec_cand_logits_8_34, valid_mask_34):
    """Expected NLL of each candidate image c in 0..7 under recognizer's soft posterior probabilities P_rec(cand_c)
    scored against reasoner's predicted log-probabilities log P_reas(panel_(2,2) | ctx)!
      reasoner_logits_34   : [B, 34, 32]
      rec_cand_logits_8_34 : [B, 8, 34, 32]
      valid_mask_34        : [B, 34]
    """
    B_ = reasoner_logits_34.shape[0]
    vm = valid_mask_34[:, None, :].float()  # [B, 1, 34]

    # Occupancy cross-entropy H(P_rec(occ), P_reas(occ))
    p_occ_rec = torch.sigmoid(rec_cand_logits_8_34[..., 0])  # [B, 8, 34]
    reas_occ_logit = reasoner_logits_34[:, None, :, 0].expand(B_, 8, T2.N_POS_V2)
    # BCE with soft target p_occ_rec:
    ce_occ = F.binary_cross_entropy_with_logits(reas_occ_logit, p_occ_rec, reduction="none") * vm

    reas_logp = [F.log_softmax(al, dim=-1) for al in torch.split(reasoner_logits_34[..., 1:], T2.SPLIT_LOGITS[1:], dim=-1)]
    rec_prob = [F.softmax(al, dim=-1) for al in torch.split(rec_cand_logits_8_34[..., 1:], T2.SPLIT_LOGITS[1:], dim=-1)]

    ce_attr = 0.0
    for lp_r, pr_c in zip(reas_logp, rec_prob):
        # lp_r: [B, 34, V] -> [B, 1, 34, V]; pr_c: [B, 8, 34, V]
        ce_a = -(pr_c * lp_r[:, None, :, :]).sum(dim=-1)  # [B, 8, 34]
        ce_attr = ce_attr + ce_a * p_occ_rec * vm

    return (ce_occ + ce_attr).sum(dim=-1)  # [B, 8]


@torch.no_grad()
def run_e2e_evaluation(rec, reasoner, reas_arch, z_sym, z_im160, split_name, meta, dev, transpose_ctx=False):
    """Run full 16-image end-to-end evaluation on `split_name` (`unseen` or `test`)."""
    rec.eval()
    reasoner.eval()

    ps = PanelSplit160(z_sym, z_im160, split_name)
    N = ps.n_puzzles
    im_all = ps.img  # uint8 [N, 16, 160, 160]
    if transpose_ctx:
        tp = np.array([0, 3, 6, 1, 4, 7, 2, 5, 8, 9, 10, 11, 12, 13, 14, 15])
        im_all = im_all[:, tp]

    # Step 1: Run SlotViTV2 over all N*16 raw images!
    rec_logits_np = np.empty((N, 16, T2.N_POS_V2, 32), dtype=np.float32)
    bs_p = 32  # 32 * 16 = 512 panel images per forward
    for s in range(0, N, bs_p):
        e = min(N, s + bs_p)
        chunk_u8 = im_all[s:e].reshape((e - s) * 16, 160, 160)
        im_t = 1.0 - torch.as_tensor(chunk_u8, device=dev, dtype=torch.float32).div_(255.0).unsqueeze(1)
        rec_logits_np[s:e] = rec(im_t).cpu().numpy().reshape(e - s, 16, T2.N_POS_V2, 32)

    # Step 2: Build recognized context & candidate symbolic tensors (touching zero ground-truth labels!)
    d_true = T2.DataV2(z_sym, split_name, meta, dev)
    if transpose_ctx:
        d_true = d_true.clone_transposed()

    rec_vals, rec_comp, rec_slot_lab = logits_to_recognized_arrays(rec_logits_np, ps.cfg, meta, dev)
    d_rec = T2.DataV2(z_sym, split_name, meta, dev)
    d_rec.vals = rec_vals
    d_rec.comp = rec_comp
    d_rec.slot_lab = rec_slot_lab

    pure_matched = np.zeros(N, dtype=bool)
    soft_matched = np.zeros(N, dtype=bool)
    gen_xml_matched = np.zeros(N, dtype=bool)

    bs = 128
    for c_id, idx_np in d_rec.by_cfg.items():
        for s in range(0, len(idx_np), bs):
            sub_np = idx_np[s:s + bs]
            idx_t = torch.as_tensor(sub_np, device=dev)
            reas_out = T2.forward_batch(reasoner, reas_arch, d_rec, c_id, idx_t)  # [B, 34, 32]
            vm = d_rec.layout_masks[d_rec.cfg_dev[idx_t]]

            # A. Pure 16-image discrete recognized candidate matching (0 XML labels!)
            nll_pure = T2.slot_candidate_nll(reas_out, d_rec.candidate_slot_labels(idx_t), vm).cpu().numpy()
            b_pure = nll_pure <= nll_pure.min(1, keepdims=True) + 1e-7
            pure_matched[sub_np] = b_pure[np.arange(len(sub_np)), d_rec.y[sub_np]] & (b_pure.sum(1) == 1)

            # B. Pure 16-image soft expected NLL matching (0 XML labels!)
            rec_cand_t = torch.as_tensor(rec_logits_np[sub_np, 8:16], device=dev)
            nll_soft = soft_candidate_nll(reas_out, rec_cand_t, vm).cpu().numpy()
            b_soft = nll_soft <= nll_soft.min(1, keepdims=True) + 1e-7
            soft_matched[sub_np] = b_soft[np.arange(len(sub_np)), d_rec.y[sub_np]] & (b_soft.sum(1) == 1)

            # C. 8-image generative matched against clean symbolic candidates (comparable to ViT-8 / CNN-8)
            nll_xml = T2.slot_candidate_nll(reas_out, d_true.candidate_slot_labels(idx_t), vm).cpu().numpy()
            b_xml = nll_xml <= nll_xml.min(1, keepdims=True) + 1e-7
            gen_xml_matched[sub_np] = b_xml[np.arange(len(sub_np)), d_true.y[sub_np]] & (b_xml.sum(1) == 1)

    def _group(arr_bool, ids, names):
        if ids is None:
            return {}
        out_d = {}
        for gid, gname in enumerate(names):
            sel = ids == gid
            if sel.any():
                out_d[gname] = round(100.0 * float(arr_bool[sel].sum()) / float(sel.sum()), 2)
        return out_d

    return {
        "pure_16img_matched": float(pure_matched.mean()),
        "soft_16img_matched": float(soft_matched.mean()),
        "gen_8img_matched": float(gen_xml_matched.mean()),
        "soft_by_regime": _group(soft_matched, d_true.regime, meta.get("regimes", [])),
        "soft_by_direction": _group(soft_matched, d_true.dir, meta.get("directions", [])),
        "soft_by_constellation": _group(soft_matched, d_true.cfg, meta["constellations"]),
        "soft_by_subrule": _group(soft_matched, d_true.subrule, meta.get("subrules", [])),
        "pure_by_regime": _group(pure_matched, d_true.regime, meta.get("regimes", [])),
    }


def cmd_train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    z_sym = np.load(os.path.join(args.data_dir, f"{args.data}.npz"))
    z_im160 = np.load(os.path.join(args.data_dir, f"{args.data}_images160.npz"))
    meta = json.loads(str(z_sym["meta"]))

    lmask = np.zeros((len(meta["constellations"]), T2.N_POS_V2), dtype=bool)
    for ci, cname in enumerate(meta["constellations"]):
        lmask[ci, T2.POS_MAP_V2[cname]] = True
    lmask_dev = torch.tensor(lmask, dtype=torch.bool, device=dev)

    tr_ps = PanelSplit160(z_sym, z_im160, "train", n_train_limit=args.n_train)
    sel_ps = PanelSplit160(z_sym, z_im160, "sel")
    uns_ps = PanelSplit160(z_sym, z_im160, "unseen")

    rec = SlotViTV2(h=args.width, depth=args.depth, dropout=args.dropout, stem=args.stem).to(dev)
    params = sum(p.numel() for p in rec.parameters())
    print(
        f"SlotViTV2 stem={args.stem} h={args.width} depth={args.depth} weights={params:,} "
        f"train_puzzles={tr_ps.n_puzzles} ({tr_ps.n_panels:,} panels) dev={dev}",
        flush=True,
    )

    os.makedirs(args.out, exist_ok=True)
    opt = torch.optim.AdamW(rec.parameters(), lr=args.lr, weight_decay=args.wd)
    n_batches = (tr_ps.n_panels + args.batch - 1) // args.batch
    total_steps = max(1, args.epochs * n_batches)
    warmup_steps = min(total_steps // 10, 2 * n_batches)

    def set_lr(step_i):
        if warmup_steps > 0 and step_i < warmup_steps:
            fac = float(step_i + 1) / float(warmup_steps)
        else:
            prog = float(step_i - warmup_steps) / float(max(1, total_steps - warmup_steps))
            fac = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))
        for g in opt.param_groups:
            g["lr"] = args.lr * fac

    best = {"epoch": 0, "sel_panel_right": -1.0}
    best_pt = os.path.join(args.out, "model_best.pt")
    best_json = os.path.join(args.out, "best.json")
    rng = np.random.RandomState(args.seed + 31)
    step_num = 0
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        rec.train()
        perm = rng.permutation(tr_ps.n_panels)
        ep_loss = 0.0
        nb = 0
        for s in range(0, tr_ps.n_panels, args.batch):
            set_lr(step_num)
            step_num += 1
            sub = perm[s:s + args.batch]
            im, lb, vm = tr_ps.get_panel_batch(sub, lmask_dev, dev)
            out = rec(im)
            loss = T2.slot_generative_loss(out, lb, vm)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(rec.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            nb += 1

        sel_res = evaluate_recognizer_panels(rec, sel_ps, lmask_dev, dev)
        is_best = sel_res["panel_right"] > best["sel_panel_right"]
        if is_best:
            uns_res = evaluate_recognizer_panels(rec, uns_ps, lmask_dev, dev)
            best = {
                "arch": f"slot-vit-v2-{args.stem}",
                "width": args.width,
                "depth": args.depth,
                "stem": args.stem,
                "weights": params,
                "n_train": args.n_train or (tr_ps.n_puzzles // len(meta["constellations"])),
                "seed": args.seed,
                "epoch": ep,
                "train_loss": round(ep_loss / max(1, nb), 5),
                "sel_panel_right": sel_res["panel_right"],
                "unseen_panel_right": uns_res["panel_right"],
                "unseen_slot_occ_acc": uns_res["slot_occ_acc"],
                "unseen_attr_acc": uns_res["attr_acc"],
                "args": vars(args),
            }
            torch.save(rec.state_dict(), best_pt)
            with open(best_json + ".tmp", "w") as f:
                json.dump(best, f, indent=2)
            os.replace(best_json + ".tmp", best_json)
        mark = "*" if is_best else " "
        print(
            f"ep {ep:2d}/{args.epochs} ({time.time() - t0:5.1f}s) loss={ep_loss / max(1, nb):.4f} | "
            f"sel panel_right={100 * sel_res['panel_right']:5.2f}% | attrs={sel_res['attr_acc']} {mark}",
            flush=True,
        )

    # Score test split panels once on best checkpoint
    test_sym_p = os.path.join(args.data_dir, f"{args.data}_test.npz")
    test_im_p = os.path.join(args.data_dir, f"{args.data}_test_images160.npz")
    if os.path.exists(test_sym_p) and os.path.exists(test_im_p):
        rec.load_state_dict(torch.load(best_pt, map_location=dev))
        zt_s = np.load(test_sym_p)
        zt_i = np.load(test_im_p)
        test_ps = PanelSplit160(zt_s, zt_i, "test")
        t_res = evaluate_recognizer_panels(rec, test_ps, lmask_dev, dev)
        best["test_panel_right"] = t_res["panel_right"]
        best["test_slot_occ_acc"] = t_res["slot_occ_acc"]
        best["test_attr_acc"] = t_res["attr_acc"]
        with open(best_json + ".tmp", "w") as f:
            json.dump(best, f, indent=2)
        os.replace(best_json + ".tmp", best_json)
        print(f"FINAL SlotViTV2 test panel_right={100 * t_res['panel_right']:.2f}% | attrs={t_res['attr_acc']}", flush=True)


def cmd_eval_e2e(args):
    torch.set_num_threads(args.threads)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    z_sym = np.load(os.path.join(args.data_dir, f"{args.data}.npz"))
    z_im160 = np.load(os.path.join(args.data_dir, f"{args.data}_images160.npz"))
    meta = json.loads(str(z_sym["meta"]))

    rec_meta = json.load(open(os.path.join(args.recognizer, "best.json")))
    rec = SlotViTV2(
        h=rec_meta["width"], depth=rec_meta["depth"], dropout=0.0, stem=rec_meta.get("stem", "conv")
    ).to(dev)
    rec.load_state_dict(torch.load(os.path.join(args.recognizer, "model_best.pt"), map_location=dev))

    reas_meta = json.load(open(os.path.join(args.reasoner, "best.json")))
    r_args = reas_meta["args"]
    reasoner = T2.build_v2_model(
        reas_meta["arch"], reas_meta["width"],
        layers=r_args.get("layers", 4), n_heads=r_args.get("heads", 4), therm_t=meta["therm"],
    ).to(dev)
    reasoner.load_state_dict(torch.load(os.path.join(args.reasoner, "model_best.pt"), map_location=dev))

    t0 = time.time()
    uns = run_e2e_evaluation(rec, reasoner, reas_meta["arch"], z_sym, z_im160, "unseen", meta, dev, transpose_ctx=False)
    uns_tp = run_e2e_evaluation(rec, reasoner, reas_meta["arch"], z_sym, z_im160, "unseen", meta, dev, transpose_ctx=True)

    out_rec = {
        "arch": f"e2e-{rec_meta['arch']}+{reas_meta['arch']}",
        "data": args.data,
        "seed": reas_meta["seed"],
        "n_train": reas_meta["n_train"],
        "weights": rec_meta["weights"] + reas_meta["weights"],
        "recognizer_weights": rec_meta["weights"],
        "reasoner_weights": reas_meta["weights"],
        "recognizer_dir": args.recognizer,
        "reasoner_dir": args.reasoner,
        "recognizer_test_panel_right": rec_meta.get("test_panel_right", rec_meta.get("unseen_panel_right")),
        "unseen_matched": uns["soft_16img_matched"],
        "unseen_pure_discrete_matched": uns["pure_16img_matched"],
        "unseen_gen_8img_matched": uns["gen_8img_matched"],
        "unseen_transposed_matched": uns_tp["soft_16img_matched"],
        "unseen_by_regime": uns["soft_by_regime"],
        "unseen_by_direction": uns["soft_by_direction"],
        "unseen_by_constellation": uns["soft_by_constellation"],
        "unseen_by_subrule": uns["soft_by_subrule"],
    }

    zt_s = np.load(os.path.join(args.data_dir, f"{args.data}_test.npz"))
    zt_i = np.load(os.path.join(args.data_dir, f"{args.data}_test_images160.npz"))
    tst = run_e2e_evaluation(rec, reasoner, reas_meta["arch"], zt_s, zt_i, "test", meta, dev, transpose_ctx=False)
    tst_tp = run_e2e_evaluation(rec, reasoner, reas_meta["arch"], zt_s, zt_i, "test", meta, dev, transpose_ctx=True)

    out_rec["test_matched"] = tst["soft_16img_matched"]
    out_rec["test_pure_discrete_matched"] = tst["pure_16img_matched"]
    out_rec["test_gen_8img_matched"] = tst["gen_8img_matched"]
    out_rec["test_transposed_matched"] = tst_tp["soft_16img_matched"]
    out_rec["test_by_regime"] = tst["soft_by_regime"]
    out_rec["test_pure_by_regime"] = tst["pure_by_regime"]
    out_rec["test_by_direction"] = tst["soft_by_direction"]
    out_rec["test_by_constellation"] = tst["soft_by_constellation"]
    out_rec["test_by_subrule"] = tst["soft_by_subrule"]

    os.makedirs(args.out, exist_ok=True)
    best_json = os.path.join(args.out, "best.json")
    with open(best_json + ".tmp", "w") as f:
        json.dump(out_rec, f, indent=2)
    os.replace(best_json + ".tmp", best_json)
    print(
        f"E2E FINAL ({time.time() - t0:.1f}s): test_soft_16img={100 * tst['soft_16img_matched']:.2f}% | "
        f"test_pure_16img={100 * tst['pure_16img_matched']:.2f}% | test_tp={100 * tst_tp['soft_16img_matched']:.2f}% | "
        f"regimes={tst['soft_by_regime']}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--data", default="iraven_iq_v2")
    p_tr.add_argument("--data-dir", default="experiments/baselines/data")
    p_tr.add_argument("--out", required=True)
    p_tr.add_argument("--width", type=int, default=128)
    p_tr.add_argument("--depth", type=int, default=6)
    p_tr.add_argument("--stem", choices=("conv", "patch16"), default="conv")
    p_tr.add_argument("--n-train", type=int, default=None)
    p_tr.add_argument("--epochs", type=int, default=25)
    p_tr.add_argument("--batch", type=int, default=256)
    p_tr.add_argument("--lr", type=float, default=1e-3)
    p_tr.add_argument("--wd", type=float, default=1e-2)
    p_tr.add_argument("--dropout", type=float, default=0.0)
    p_tr.add_argument("--seed", type=int, default=0)
    p_tr.add_argument("--threads", type=int, default=4)

    p_e2e = sub.add_parser("eval-e2e")
    p_e2e.add_argument("--data", default="iraven_iq_v2")
    p_e2e.add_argument("--data-dir", default="experiments/baselines/data")
    p_e2e.add_argument("--recognizer", required=True)
    p_e2e.add_argument("--reasoner", required=True)
    p_e2e.add_argument("--out", required=True)
    p_e2e.add_argument("--threads", type=int, default=4)

    args = ap.parse_args()
    if args.cmd == "train":
        cmd_train(args)
    else:
        cmd_eval_e2e(args)


if __name__ == "__main__":
    main()
