#!/usr/bin/env python3
"""Build the human test on I-RAVEN-IQ v2.1: one self-contained page and its answer key (env `pynl`, for Pillow).

Three forms of 20 puzzles. Each has two puzzles of every v2.1 rule type, drawn at random from the unseen split with the
layouts spread out, and six puzzles from the norming study of Matzen et al. (2010): two with two changing attributes, two with
three, and two logic puzzles, also drawn at random. Students' scores on these types are known (74, 55 and 38%), so they show
how a group of participants compares with students. Three practice puzzles come from the selection split.

Needs `experiments/human_test/sandia_norming_stimuli.zip` (Matzen_et_al_2010_norming_stim.zip from
github.com/sandialabs/Matrices) and `sandia_items.csv`, its spreadsheet's items as name, type, structure, answer, share_right.

    python3 data_prep/build_human_test.py        # docs/human_test/pattern_puzzles.html and key.json
Scoring: analysis/human_test_scores.py
"""
import base64
import collections
import csv
import io
import json
import os
import random
import sys
import zipfile

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "data_prep"))
import render_iraven_iq_v2 as RR

VERSION, SEED, FORMS = "v2.1-1", 20261223, "ABC"
DATA, SANDIA, OUT = (os.path.join(ROOT, *p) for p in (
    ("experiments", "baselines", "data", "iraven_iq_v2_1.npz"), ("experiments", "human_test"), ("docs", "human_test")))
FOLDERS = {"Two Relations": "2 Layer Stim", "Three Relations": "3 Layer Stim", "Logic": "Logic Stim"}
PRACTICE = [  # (index in the selection split, right answer 1-8, explanation)
    (114, 7, "In each row the shape turns 90° clockwise at every step. Its shape, size and shade stay the same."),
    (2136, 6, "Down each column, the third panel has all the lines of the first two. The lines also get thinner at every step, "
              "and every column uses the same three shades."),
    (14, 2, "This rule covers the whole grid. In each row the third panel is the first one mirrored left to right. In each "
            "column the third panel is the first one flipped top to bottom."),
]


def data_uri(sheet):
    buf = io.BytesIO()
    Image.fromarray(sheet).save(buf, "PNG", optimize=True)  # all greys kept: the shade matters
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def sheet_of(panels):
    """16 equal square panels as a 4x4 sheet: the eight of the grid, then the eight answers."""
    return np.vstack([np.hstack(panels[4 * r:4 * r + 4]) for r in range(4)])


def sandia_sheet(z, folder, name):
    def load(path):
        im = Image.open(io.BytesIO(z.read(path))).convert("RGBA")
        return np.asarray(Image.alpha_composite(Image.new("RGBA", im.size, "white"), im).convert("L"))
    grid, answers = load(f"{folder}/{name}.png"), load(f"{folder}/{name}_Answers.png")
    def cut(im, r, c, rows, cols, side):
        y, x = round((r + .5) * im.shape[0] / rows) - side // 2, round((c + .5) * im.shape[1] / cols) - side // 2
        return np.pad(im[y:y + side, x:x + side], (102 - side) // 2, constant_values=255)
    # the grid has no lines between its panels, the answers do
    lost = (grid < 128).sum() - sum((cut(grid, r, c, 3, 3, 102) < 128).sum() for r in range(3) for c in range(3))
    return sheet_of([cut(grid, *divmod(n, 3), 3, 3, 102) for n in range(8)]
                    + [cut(answers, *divmod(n, 4), 2, 4, 98) for n in range(8)]), int(lost)


def build(seed, z, images=True):
    """One draw of the three forms; without `images` only the right answers are filled in."""
    rng = random.Random(seed)
    meta = json.loads(str(z["meta"]))
    regimes, layouts, subrules = meta["regimes"], meta["constellations"], meta["subrules"]
    cache = RR.StampCache(round_frames=True) if images else None
    puzzles, key, forms = {}, {}, {f: [] for f in FORMS}

    def add(split, i, arrays, name):
        vals, y, cfg, reg, sub = (int(a[i]) if a.ndim == 1 else a[i] for a in arrays)
        puzzles[name] = {"y": y + 1}
        if images:
            puzzles[name]["sheet"] = data_uri(sheet_of(
                [RR.render_panel_160(cache, layouts[cfg], [o for o in p if o[0] >= 0]) for p in vals]))
        key[name] = {"answer": y + 1, "source": "I-RAVEN-IQ v2.1", "split": split, "index": int(i), "rule_type": regimes[reg],
                     "subrule": subrules[sub], "layout": layouts[cfg]}

    load = lambda s: [z[f"{s}_{k}"] for k in ("vals", "y", "cfg", "regime", "subrule")]
    sel, unseen = load("sel"), load("unseen")
    for n, (i, right, _) in enumerate(PRACTICE):
        add("sel", i, sel, f"p{n + 1}")
        assert puzzles[f"p{n + 1}"]["y"] == right, f"practice puzzle {i} changed: rewrite its explanation"
    for r, reg in enumerate(regimes):
        # six puzzles from as many different layouts as the rule type has, in random order
        by_layout = {c: [i for i in np.flatnonzero((unseen[3] == r) & (unseen[2] == c))] for c in range(len(layouts))}
        order = [c for c in by_layout if by_layout[c]]
        rng.shuffle(order)
        for n in range(6):
            i = rng.choice(by_layout[order[n % len(order)]])
            by_layout[order[n % len(order)]].remove(i)
            name = f"n{r + 1}{n + 1}"
            add("unseen", i, unseen, name)
            forms[FORMS[n % 3]].append(name)

    items = collections.defaultdict(list)
    with open(os.path.join(SANDIA, "sandia_items.csv")) as f:
        for row in csv.DictReader(f):
            items[row["type"]].append(row)
    with zipfile.ZipFile(os.path.join(SANDIA, "sandia_norming_stimuli.zip")) as stimuli:
        for t, (kind, folder) in enumerate(FOLDERS.items()):
            share = sum(float(q["share_right"]) for q in items[kind]) / len(items[kind])
            for n, q in enumerate(rng.sample(items[kind], 6)):
                name = f"k{t + 1}{n + 1}"
                puzzles[name] = {"y": int(q["answer"]), "known": True}
                if images:
                    sheet, lost = sandia_sheet(stimuli, folder, q["name"])
                    assert lost == 0, f"{q['name']}: {lost} dark pixels fall between the panels"
                    puzzles[name]["sheet"] = data_uri(sheet)
                key[name] = {"answer": int(q["answer"]), "source": "Matzen et al. 2010", "item": q["name"], "rule_type": kind,
                             "students_this_item": float(q["share_right"]), "students_this_type": round(share, 3)}
                forms[FORMS[n % 3]].append(name)

    assert all(len(f) == 20 == len(set(f)) for f in forms.values())
    return puzzles, key, forms


def main():
    z = {k: v for k, v in np.load(DATA).items() if k == "meta" or k.startswith(("sel_", "unseen_"))}
    for seed in range(SEED, SEED + 200):  # the first draw in which no answer position is right too often or never
        puzzles, key, forms = build(seed, z, images=False)
        counts = {f: [sum(puzzles[i]["y"] == k for i in ids) for k in range(1, 9)] for f, ids in forms.items()}
        if all(1 <= n <= 4 for c in counts.values() for n in c):
            break
    else:
        raise SystemExit("no balanced draw")
    puzzles, key, forms = build(seed, z)
    data = {"version": VERSION, "forms": forms, "puzzles": puzzles,
            "practice": [{"id": f"p{n + 1}", "why": why} for n, (_, _, why) in enumerate(PRACTICE)]}
    with open(os.path.join(ROOT, "data_prep", "human_test_template.html"), encoding="utf-8") as f:
        page = f.read()
    assert page.count("/*DATA*/null") == 1
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "pattern_puzzles.html"), "w", encoding="utf-8") as f:
        f.write(page.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")))
    with open(os.path.join(OUT, "key.json"), "w") as f:
        json.dump({"version": VERSION, "seed": seed, "forms": forms, "puzzles": key}, f, indent=1)
    size = os.path.getsize(os.path.join(OUT, "pattern_puzzles.html")) / 1e6
    print(f"{len(puzzles)} puzzles in {len(forms)} forms, {size:.1f} MB")
    for f, ids in forms.items():
        print(f, "right answers per position", counts[f],
              "| new:", dict(collections.Counter(key[i]["layout"][:14] for i in ids if i[0] == "n")))


if __name__ == "__main__":
    main()
