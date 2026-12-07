#!/usr/bin/env python3
"""The MLP baseline of Learn-VRF (Hersche et al. 2024, arXiv 2401.16024, Appendices A and B; 87.1% on I-RAVEN), rebuilt
in their setup so that our MLP can be compared with the published one (plan §4d, item 4).

What the paper states, and what this script does:
  - The attribute values are turned into one-hot PMFs, panel by panel. One MLP per attribute ("the MLPs cannot be
    shared across the attributes"), three hidden layers of 1024 with layer normalization between them. Its output is a
    PMF over the attribute's values for the missing panel.
  - lr 1e-4, batch 32, 50 epochs, the checkpoint with the lowest validation loss.
  - Every candidate's PMF is compared with the predicted one by cross-entropy, averaged over the attributes, and the
    best candidate is chosen.

What the paper leaves open (its code link is dead), and the choice made here:
  - Input: the eight context panels' PMFs of that attribute, concatenated.
  - Panels with several objects: the panel's PMF is the histogram of its objects' values (PrAE's panel-level PMF is
    cited). In I-RAVEN the objects of a component differ only under Constant, where RAVEN draws each object's value at
    random; elsewhere the histogram is one-hot.
  - Number: one-hot over the object count. Position: one-hot over the occupied set of the component's slots (PrAE's
    representation; 2^9 classes in the 3x3 grid). Attributes with one possible value (number and position of a single
    object) are left out: they score every candidate alike.
  - One MLP per constellation, component and attribute, each trained on its constellation's puzzles; ReLU; Adam;
    no weight decay or dropout; cross-entropy against the answer's PMF as the loss; each MLP keeps the epoch with its
    lowest loss on the selection puzzles.
  - The score is the cross-entropy averaged over all attributes of all components; the lowest wins, ties count wrong
    (our "matched").

Splits are the baselines' (data_prep/prepare_baseline_data.py): train 0-5999 per constellation, selection val 0-299,
unseen val 300-1299; the test split (test 0-1999) is scored once, after selection, into test.json.

Environment nvsa, one GPU, from the repository root (jobs/baselines/submit_learnvrf_mlp.sh):
    python core/baselines/learnvrf_mlp.py --seed 0
"""
import argparse, json, os, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DATA = "experiments/baselines/data"
ATTRS = ("type", "size", "color", "number", "position")
NVALS = (5, 6, 10)


def load(name, split):
    z = np.load(os.path.join(DATA, name + ".npz"), allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    return meta, {k: z["{}_{}".format(split, k)].astype(np.int64) for k in ("vals", "comp", "y", "cfg")}


def component_slots(train, c, k):
    """The position slots component k of constellation c uses, from the training puzzles."""
    sel = train["cfg"] == c
    v, comp = train["vals"][sel], train["comp"][sel]
    return sorted(set(v[..., 0][(v[..., 0] >= 0) & (comp == k)].tolist()))


def pmfs(d, c, k, slots):
    """{attribute: [N, 16, D]} PMFs of component k for the puzzles of constellation c."""
    sel = d["cfg"] == c
    v, comp = d["vals"][sel], d["comp"][sel]                                           # [N, 16, M, 4], [N, 16, M]
    on = (v[..., 0] >= 0) & (comp == k)
    cnt = on.sum(-1)
    out = {}
    for j, (a, nv) in enumerate(zip(ATTRS[:3], NVALS)):
        h = np.zeros(on.shape[:2] + (nv,), np.float32)
        for m in range(v.shape[2]):
            n_i, p_i = np.nonzero(on[..., m])
            np.add.at(h, (n_i, p_i, v[n_i, p_i, m, j + 1]), 1.0)
        out[a] = h / np.maximum(cnt, 1)[..., None]
    if len(slots) > 1:
        out["number"] = np.eye(len(slots) + 1, dtype=np.float32)[cnt]
        bit = np.zeros(64, np.int64)
        bit[slots] = 1 << np.arange(len(slots))
        mask = np.zeros(on.shape[:2], np.int64)
        for m in range(v.shape[2]):
            mask |= np.where(on[..., m], bit[np.clip(v[..., m, 0], 0, None)], 0)
        out["position"] = np.eye(1 << len(slots), dtype=np.float32)[mask]
    return out, sel


class MLP(nn.Module):
    def __init__(self, d_in, d_out, h=1024):
        super().__init__()
        layers = []
        for d in (d_in, h, h):
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.ReLU()]
        self.net = nn.Sequential(*layers, nn.Linear(h, d_out))

    def forward(self, x):
        return F.log_softmax(self.net(x), -1)


def soft_ce(logp, t):
    return -(t * logp).sum(-1)


@torch.no_grad()
def predict(model, x, bs=1024):
    model.eval()
    out = torch.cat([model(x[s:s + bs]) for s in range(0, len(x), bs)])
    model.train()
    return out


def tensors(p, y, dev):
    """Context input [N, 8D], answer PMF [N, D], candidate PMFs [N, 8, D]."""
    p = torch.as_tensor(p, dtype=torch.float32, device=dev)
    y = torch.as_tensor(y.astype(np.int64), device=dev)
    return p[:, :8].flatten(1), p[torch.arange(len(y), device=dev), 8 + y], p[:, 8:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--n-train", type=int, default=None, help="first puzzles per constellation (smoke runs)")
    ap.add_argument("--layouts", default=None, help="comma-separated constellation indices (smoke runs)")
    ap.add_argument("--no-test", action="store_true", help="do not touch the test split")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = a.out or "experiments/baselines/runs/iraven_learnvrf-mlp_s{}".format(a.seed)
    os.makedirs(out_dir, exist_ok=True)
    meta, train = load("iraven", "train")
    splits = {"train": train, "sel": load("iraven", "sel")[1], "unseen": load("iraven", "unseen")[1]}
    if not a.no_test:
        splits["test"] = load("iraven_test", "test")[1]
    names = meta["constellations"]
    layouts = range(len(names)) if a.layouts is None else [int(s) for s in a.layouts.split(",")]
    result = {"args": vars(a), "per_constellation": {}, "mlps": {}, "n_weights": 0}
    states = {}
    t0 = time.time()
    for c in layouts:
        ncomp = int(train["comp"][train["cfg"] == c].max() + 1)
        scores = {s: 0.0 for s in splits if s != "train"}
        n_attr = 0
        for k in range(ncomp):
            slots = component_slots(train, c, k)
            data = {s: pmfs(d, c, k, slots)[0] for s, d in splits.items()}
            ys = {s: d["y"][d["cfg"] == c] for s, d in splits.items()}
            for attr in data["train"]:
                key = "{}/{}/{}".format(names[c], k, attr)
                torch.manual_seed(a.seed * 1000 + c * 10 + k * 5 + ATTRS.index(attr))
                T = {s: tensors(data[s][attr], ys[s], dev) for s in splits}
                xtr, ttr, _ = T["train"]
                if a.n_train:
                    xtr, ttr = xtr[:a.n_train], ttr[:a.n_train]
                D = ttr.shape[1]
                model = MLP(8 * D, D, a.hidden).to(dev)
                opt = torch.optim.Adam(model.parameters(), lr=a.lr)
                best, best_ep, best_state = float("inf"), -1, None
                for ep in range(1, a.epochs + 1):
                    perm = torch.randperm(len(xtr), device=dev)
                    for s in range(0, len(perm), a.batch):
                        i = perm[s:s + a.batch]
                        loss = soft_ce(model(xtr[i]), ttr[i]).mean()
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                    vloss = float(soft_ce(predict(model, T["sel"][0]), T["sel"][1]).mean())
                    if vloss < best:
                        best, best_ep = vloss, ep
                        best_state = {n: p.detach().clone() for n, p in model.state_dict().items()}
                model.load_state_dict(best_state)
                states[key] = {n: p.cpu() for n, p in best_state.items()}
                nw = sum(p.numel() for p in model.parameters())
                result["n_weights"] += nw
                info = {"dim": D, "weights": nw, "epoch": best_ep, "sel_loss": best}
                for s in scores:
                    x, t, cand = T[s]
                    logp = predict(model, x)
                    scores[s] = scores[s] + soft_ce(logp[:, None], cand).cpu().numpy()     # [N, 8]
                    info[s + "_top1"] = float((logp.argmax(-1) == t.argmax(-1)).float().mean())
                n_attr += 1
                result["mlps"][key] = info
                print("{:7.0f}s {} epoch {} sel loss {:.4f} unseen top1 {:.3f}".format(
                    time.time() - t0, key, best_ep, best, info["unseen_top1"]), flush=True)
        per = {}
        for s, sc in scores.items():
            sc = sc / n_attr
            y = splits[s]["y"][splits[s]["cfg"] == c]
            best_c = sc <= sc.min(1, keepdims=True) + 1e-9
            ok = best_c[np.arange(len(y)), y] & (best_c.sum(1) == 1)
            per[s] = [int(ok.sum()), int(len(y))]
        result["per_constellation"][names[c]] = per
        print(names[c], {s: round(100.0 * h / n, 1) for s, (h, n) in per.items()}, flush=True)
    for s in [s for s in splits if s != "train"]:
        h = sum(v[s][0] for v in result["per_constellation"].values())
        n = sum(v[s][1] for v in result["per_constellation"].values())
        result[s] = h / n
    test = {"test": result.pop("test", None), "per_constellation": {c: v.pop("test") for c, v in
            result["per_constellation"].items() if "test" in v}}
    torch.save(states, os.path.join(out_dir, "model_best.pt"))
    json.dump(result, open(os.path.join(out_dir, "best.json"), "w"), indent=1)
    if test["test"] is not None:
        path = os.path.join(out_dir, "test.json")
        assert not os.path.exists(path), "the test split was already scored for this run"
        json.dump(test, open(path, "w"), indent=1)
    print("selection {:.4f}  unseen {:.4f}  test {}  weights {}".format(result["sel"], result["unseen"], test["test"],
                                                                        result["n_weights"]))


if __name__ == "__main__":
    main()
