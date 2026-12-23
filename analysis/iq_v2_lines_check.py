#!/usr/bin/env python3
"""Checks of the five-direction models (`*-lines` in core/baselines/train_iq_v2.py) on random weights, before any training:
the readings are the dataset's lines, a rule moved to another direction gives the same proposal, transposition (`-x`), the
mixed probabilities sum to one, an old checkpoint still scores as before, and time and memory per batch on the GPU.

    srun -p amdgpufast --gres=gpu:1 --cpus-per-task=8 --mem=32G python analysis/iq_v2_lines_check.py
"""
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "core/baselines"), os.path.join(ROOT, "data_prep")]
import generate_iraven_iq_v2_1 as G
import train_iq_v2 as T

assert [tuple(c for l in G.LINES_1D[d] for c in l) for d in G.DIR_1D_SUBS] == list(T.LINE_VIEWS)
print("the five readings are the dataset's line directions")
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
z = np.load(os.path.join(ROOT, "experiments/baselines/data/iraven_iq_v2_1.npz"))
meta = json.loads(str(z["meta"]))
sel, uns, tr = (T.DataV2(z, s, meta, dev) for s in ("sel", "unseen", "train"))
torch.manual_seed(0)

d = os.path.join(ROOT, "experiments/iq_v2_runs/iraven_iq_v2_1_attr-silo-tf_s0")
m = T.build_v2_model("attr-silo-tf", 88, therm_t=meta["therm"]).to(dev)
m.load_state_dict(torch.load(d + "/model_best.pt", map_location=dev))
with torch.no_grad():
    now, then = 100 * T.evaluate_v2(m, "attr-silo-tf", uns, meta)["matched"], 100 * json.load(open(d + "/best.json"))["unseen_matched"]
print(f"old checkpoint, unseen: {now:.2f} now, {then:.2f} recorded")
assert abs(now - then) < 0.05

for arch in ("attr-silo-lines", "attr-silo-lines-x", "slot-facet-lines", "slot-facet-lines-x"):
    h = T.match_width_v2(arch, meta["budget"], therm_t=meta["therm"])
    model = T.build_v2_model(arch, h, therm_t=meta["therm"]).to(dev)
    m64, moved, total = __import__("copy").deepcopy(model).double().eval(), 0.0, 0.0
    with torch.no_grad():
        for c, idx in sel.by_cfg.items():
            i = torch.as_tensor(idx[:4], device=dev)
            slots = sel.cfg_slots[c]
            comps = sel.slot_comp_tbl[c, slots]
            v, k = sel.vals[i, :8], sel.comp[i, :8]
            out, gate = m64.proposals(v, k, slots, comps)
            for a, la in enumerate(T.LINE_VIEWS):
                for b, lb in enumerate(T.LINE_VIEWS):
                    perm = torch.empty(9, dtype=torch.long, device=dev)       # the lines along a take the places of those along b
                    perm[list(lb)] = torch.tensor(la, device=dev)
                    o2, g2 = m64.proposals(v[:, perm[:8]], k[:, perm[:8]], slots, comps)
                    moved = max(moved, float((o2[:, b] - out[:, a]).abs().max()), float((g2[:, b] - gate[:, a]).abs().max()))
            mix = m64(v, k, slots, comps)[:, slots]
            for part in torch.split(mix[..., 1:], T.SPLIT_LOGITS[1:], dim=-1):
                total = max(total, float((part.exp().sum(-1) - 1).abs().max()))
    tp = T.check_transpose_symmetry_float64(model, arch, sel)
    line = f"{arch:20s} width {h} weights {T.n_weights(model):,} | rule moved to another direction {moved:.1e} | transposition {tp:.1e} | probabilities off by {total:.1e}"
    if dev.type == "cuda":
        opt, worst = torch.optim.AdamW(model.parameters(), lr=1e-3), 0.0
        torch.cuda.reset_peak_memory_stats()
        for c, idx in tr.by_cfg.items():
            i = torch.as_tensor(idx[:64], device=dev)
            for step in range(4):
                if step == 1:
                    torch.cuda.synchronize(); t0 = time.time()
                loss = T.slot_generative_loss(T.forward_batch(model, arch, tr, c, i), tr.answer_slot_labels(i), tr.layout_masks[tr.cfg_dev[i]])
                opt.zero_grad(); loss.backward(); opt.step()
            torch.cuda.synchronize(); worst += (time.time() - t0) / 3 * np.ceil(len(idx) / 64)
        line += f" | {worst:.0f} s per epoch of 24,000, {torch.cuda.max_memory_allocated() / 2**30:.1f} GB on {torch.cuda.get_device_name(0)}"
    print(line, flush=True)
