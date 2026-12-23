#!/usr/bin/env python3
"""The fixed rule solver on I-RAVEN-IQ v2.1, from perfect symbols or end to end from images: the upper limit for a
model that is told the rules (env `nvsa`, CPU is enough).

Nothing is learned in the solver. `completions` (data_prep/generate_iraven_iq_v2_1.py) tries every rule of the dataset on
the eight context panels and returns the panel, or panels, that continue them. End to end, a trained recognizer
(core/frontend/train_slot_vit_v2.py) reads all 16 images; like every end-to-end result on this data, it is told the layout.
  answer      the generated panel; the chosen candidate is the image that the recognizer finds most likely to show it
  repair      if the panels as read allow no single answer, the readings that the recognizer was least sure of are changed
              one at a time, the least sure first, until the rules give one answer that is among the candidates
A puzzle without an answer counts as wrong, there is no guessing.

    python analysis/rule_solver_iq_v2_1.py --symbols --splits unseen
    python analysis/rule_solver_iq_v2_1.py --recognizer experiments/iq_v2_rec/<run> --splits unseen test
"""
import argparse
import collections
import json
import multiprocessing
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "data_prep"))
import generate_iraven_iq_v2_1 as G

WIDTHS = (1, 5, 6, 10, 8, 2)  # logits per slot: occupied, type, size, colour, angle, chirality
SLOTS = {c: sorted(s for _, slots, _ in G.COMP_SPECS[c] for s in slots) for c in G.CONSTELLATIONS}
TRIES = 60


def truth_panels(vals):
    return [tuple(tuple(int(x) for x in o) for o in p if o[0] >= 0) for p in vals]


def read_panel(logp, cfg):
    """The recognizer's most likely reading of one panel, as objects."""
    out = []
    for s in SLOTS[cfg]:
        if logp[s][0][1] > logp[s][0][0]:
            a = [int(np.argmax(logp[s][f])) for f in range(1, 6)]
            out.append((s, 0, a[1], a[2], 0, 0) if cfg == "stroke_overlay" else (s,) + tuple(a))
    return tuple(out)


def log_probs(logits, cfg):
    """[34, 32] logits -> slot -> six arrays of log-probabilities (occupancy as [empty, occupied])."""
    out = {}
    for s in SLOTS[cfg]:
        row, off = [], 1
        o = float(logits[s, 0])
        row.append(np.array([-np.logaddexp(0, o), -np.logaddexp(0, -o)]))
        for w in WIDTHS[1:]:
            x = logits[s, off:off + w].astype(np.float64)
            row.append(x - np.logaddexp.reduce(x))
            off += w
        out[s] = row
    return out


def likelihood(panel, logp, cfg):
    """How likely an image shows `panel`, according to the recognizer."""
    objs, fields, total = {o[0]: o for o in panel}, (2, 3) if cfg == "stroke_overlay" else range(1, 6), 0.0
    for s in SLOTS[cfg]:
        total += logp[s][0][int(s in objs)]
        if s in objs:
            total += sum(logp[s][f][objs[s][f]] for f in fields)
    return total


def unsure_changes(logps, panels, cfg):
    """(cost, panel, changed panel) for every single change of a reading, the least sure reading first."""
    fields, out = (2, 3) if cfg == "stroke_overlay" else range(1, 6), []
    for p, (logp, panel) in enumerate(zip(logps, panels)):
        objs = {o[0]: o for o in panel}
        for s in SLOTS[cfg]:
            rest = [o for o in panel if o[0] != s]
            occ = logp[s][0]
            if s in objs:
                out.append((occ[1] - occ[0], p, tuple(rest)))
                for f in fields:
                    x = logp[s][f]
                    for v in range(len(x)):
                        if v != objs[s][f]:
                            new = objs[s][:f] + (v,) + objs[s][f + 1:]
                            out.append((x[objs[s][f]] - x[v], p, tuple(sorted(rest + [new]))))
            else:
                a = [int(np.argmax(logp[s][f])) for f in range(1, 6)]
                new = (s, 0, a[1], a[2], 0, 0) if cfg == "stroke_overlay" else (s,) + tuple(a)
                out.append((occ[0] - occ[1], p, tuple(sorted(rest + [new]))))
    out.sort(key=lambda t: t[0])
    return out


def solve(args):
    """-> (generated panel or None, chosen candidate or -1, number of changed readings, panels as read)"""
    cfg, given, logits = args
    if logits is None:
        panels = given
        found = G.completions(panels[:8], cfg)
        answer = next(iter(found)) if len(found) == 1 else None
        return answer, panels[8:].index(answer) if answer in panels[8:] else -1, 0, panels
    logps = [log_probs(l, cfg) for l in logits]
    panels = [read_panel(l, cfg) for l in logps]
    found, changed = G.completions(panels[:8], cfg), 0
    if len(found) != 1:
        for _, p, new in unsure_changes(logps[:8], panels[:8], cfg)[:TRIES]:
            again = G.completions(panels[:p] + [new] + panels[p + 1:8], cfg)
            if len(again) == 1 and next(iter(again)) in panels[8:]:
                found, changed = again, 1
                break
    if len(found) != 1:
        return None, -1, 0, panels
    answer = next(iter(found))
    score = [likelihood(answer, l, cfg) for l in logps[8:]]
    return answer, int(np.argmax(score)), changed, panels


def read_images(path, imgs):
    """All panels through the recognizer: uint8 [N, 16, 160, 160] -> float32 logits [N, 16, 34, 32]."""
    import torch
    sys.path.insert(0, os.path.join(ROOT, "core", "frontend"))
    import train_slot_vit_v2 as T
    with open(os.path.join(path, "best.json")) as f:
        info = json.load(f)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rec = T.SlotViTV2(h=info["width"], depth=info["depth"], stem=info["stem"]).to(dev).eval()
    state = torch.load(os.path.join(path, "model_best.pt"), map_location=dev)
    rec.load_state_dict(state.get("model", state) if isinstance(state, dict) else state)
    out = np.empty(imgs.shape[:2] + (34, 32), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(imgs), 16):
            x = 1.0 - torch.as_tensor(imgs[i:i + 16].reshape(-1, 1, 160, 160), device=dev, dtype=torch.float32) / 255.0
            out[i:i + 16] = rec(x).cpu().numpy().reshape(-1, 16, 34, 32)
    return out, info


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="iraven_iq_v2_1")
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "experiments", "baselines", "data"))
    ap.add_argument("--splits", nargs="+", default=["unseen"], choices=["sel", "unseen", "test"])
    ap.add_argument("--symbols", action="store_true", help="perfect symbols instead of images")
    ap.add_argument("--recognizer")
    ap.add_argument("--limit", type=int, help="only this many puzzles, spread over the split")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", help="JSON file for the results")
    args = ap.parse_args()
    assert args.symbols != bool(args.recognizer), "give either --symbols or --recognizer"
    pool = multiprocessing.Pool(args.workers)  # before torch starts its threads
    results = {"data": args.data, "recognizer": args.recognizer or "perfect symbols"}
    for split in args.splits:
        t0, part = time.time(), "_test" if split == "test" else ""
        z = np.load(os.path.join(args.data_dir, args.data + part + ".npz"))
        meta = json.loads(str(z["meta"]))
        assert str(meta.get("version")) == G.VERSION, "the solver knows the rules of v2.1 only"
        n = len(z[split + "_y"])
        keep = np.arange(n) if not args.limit else np.linspace(0, n - 1, min(args.limit, n)).astype(int)
        vals, y, cfg, reg = (z[f"{split}_{k}"][keep] for k in ("vals", "y", "cfg", "regime"))
        true = [truth_panels(v) for v in vals]
        names = [meta["constellations"][c] for c in cfg]
        logits = None
        if args.recognizer:
            zi = np.load(os.path.join(args.data_dir, args.data + part + "_images160.npz"))
            assert np.array_equal(zi[split + "_y"][keep], y)
            imgs = np.concatenate([zi[split + "_img"][keep], zi[split + "_cand_img"][keep]], axis=1)
            logits, info = read_images(args.recognizer, imgs)
            results["recognizer_n_train"] = info.get("n_train")
        done = pool.map(solve, [(names[i], true[i], None if logits is None else logits[i]) for i in range(len(y))], 50)

        right = np.array([d[1] == t for d, t in zip(done, y)])
        exact = np.array([d[0] == p[8 + t] for d, p, t in zip(done, true, y)])
        none = np.array([d[0] is None for d in done])
        fixed = np.array([d[2] > 0 for d in done])
        misread = np.array([[a != b for a, b in zip(d[3], p)] for d, p in zip(done, true)])
        pct = lambda a: round(100.0 * float(np.mean(a)), 2) if len(a) else None
        res = {
            "puzzles": len(y), "matched": pct(right), "exact": pct(exact), "no_answer": pct(none),
            "panels_right": pct(~misread), "puzzles_with_a_misread_context": int(misread[:, :8].any(1).sum()),
            "of_these_matched": int(right[misread[:, :8].any(1)].sum()), "repaired": int(fixed.sum()),
            "repaired_and_matched": int((fixed & right).sum()),
            "matched_without_repair": pct(right & ~fixed),
            "by_rule_type": {r: pct(right[reg == i]) for i, r in enumerate(meta["regimes"]) if (reg == i).any()},
            "by_layout": {c: pct(right[cfg == i]) for i, c in enumerate(meta["constellations"]) if (cfg == i).any()},
            "misread_panels_by_layout": dict(collections.Counter(names[i] for i in np.nonzero(misread)[0])),
        }
        results[split] = res
        print(f"[{split}] {time.time() - t0:.0f} s", json.dumps(res, indent=1), flush=True)
    pool.close()
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
