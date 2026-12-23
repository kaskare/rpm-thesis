# Results tables

Every result that still holds, in one place (last updated 2026-12-23: the checks of I-RAVEN-IQ v2 and v2.1, §19; 2026-12-06: small to large by recursion, §16, with row recursion v2 and the no-average facet comparison; 2026-12-03:
the MLP in Learn-VRF's setup, §1 and §4; 2026-12-02: three seeds of the main tables, plan §4d item 3,
§1, §3, §4, §5, §14, the learning curves, the held-out pair and the test pass of every new main-table checkpoint; 2026-11-29: the facet model with values as constants, with and
without `plus`, also scored on values 0–100 and 0–1000, §1, §5, §9 and §15; 2026-11-25: the 8 torch runs with the schedule bug, rerun with the fix, §1, §3 and §7; 2026-11-24: the
black-box reasoner on the recognizer's labels, §8; 2026-11-23: the test pass of
Chapters 5–7, §14, and the end-to-end learning curve, §8). How each was obtained: the lab notes
(`docs/PYNEURALOGIC_NOTES.md`, section numbers below); in what order: `docs/FINDINGS.md`.

**Conventions.**
- Cells are **matched % (exact %)**:
  - *matched*: the candidate closest to the generated answer is the right one; ties count as wrong; chance
    12.5%;
  - *exact*: the generated panel equals the answer. For the value axis this is the argmax of its value
    distribution, its own answer (since 2026-10-31). Decoded through the facet model's thermometer code, which
    reads off the distribution's median instead, it came out up to 16 points lower where the distribution is
    spread (3×3: 95.3 vs 99.7; 3×10: 98.4 vs 100.0). The per-rule exacts were argmax all along. † marks the
    one value-axis cell still code-decoded (the smoke run's rows of 10, read from its training log).
- **Splits:**
  - I-RAVEN: unseen validation puzzles 300–1299 per layout (7000), the epoch picked on val 0–299;
  - I-RAVEN test: marked *test*;
  - I-RAVEN-X: unseen puzzles 6300–7299, the epoch picked on 6000–6299;
  - I-RAVEN-X test: puzzles 8000–9999, scored once per final checkpoint of Chapters 5–7 (§14) and of §15.
- **Seeds:** one seed, unless "± sd (2 seeds)".
- **Inputs:** ground-truth attributes; "end to end" means through the ResNet-18 frontend, except the
  black-box ViT rows, which read the eight context panels themselves (their target is still the facet code,
  and the candidates are still compared through their XML labels).
- **Pending results:** marked *running* (training) or *queued* (scoring a finished run).

## 1. Main table

| model | weights | I-RAVEN | I-RAVEN-X 3×3, 0–10 | 3×10, 0–50 | 3×10, 0–100 | 3×10, 0–1000 |
|---|---|---|---|---|---|---|
| **Facet model (PyNeuraLogic)** | | | | | | |
| facet, named columns, 60–80 epochs | 267k / 267k / 1,411k / 1,425k / 1,685k | 97.3 (69.1); 3 seeds 96.9 ± 0.4 (68.2 ± 1.1) | **99.2** (97.0) | 85.4 (15.0) | 84.9 (6.4) | 81.2 (0.0) |
| facet, named columns, **end to end** through the ViT slot recognizer (same checkpoint; hard mapping, candidates perceived; job 12028100) | 267k + 326k recognizer | 97.1 (68.8); 3 seeds 96.7 ± 0.4 (67.8 ± 1.1) | – | – | – | – |
| the same checkpoint on the **test split**, scored once (2026-11-14, job 12031767): labels / end to end | 267k / + 326k | **97.19** (68.35) *test* / **97.03** (68.09) *test*; 3 seeds (seeds 1–2: jobs 12127393–94) 97.0 ± 0.3 (67.6 ± 1.0) / 96.8 ± 0.3 (67.3 ± 1.0) *test* | – | – | – | – |
| facet, 150 epochs | 267k / 1,411k / 1,425k / 1,685k | 97.4 (69.3) | – | 89.1 (23.8) | 86.3 (6.5) | 85.4 (0.1) |
| + copy links, per-panel gates (I-RAVEN: job 11932362, epoch 60) | 277k / 277k / 1,598k / 1,799k / 5,426k | **98.2** (**72.1**) | 99.8 (99.3) | 97.8 (60.6); 3 seeds 97.7 ± 0.6 (56.2 ± 4.9), test 96.7 ± 0.5 (56.4 ± 5.8) | **96.2** (30.8) | **94.3** (15.0) |
| + copy links, content gates (I-RAVEN: job 11932572, epoch 40) | 272k / 272k / 1,436k | 97.4 (68.7) | 99.8 (98.5) | 94.9 (52.3); 3 seeds 93.7 ± 1.3 (44.1 ± 7.3), test 93.7 ± 1.9 (44.1 ± 6.5) | – | – |
| + copy links, shuffled control | 1,598k | – | – | 87.3 (21.5, old exact scorer) | – | – |
| column roles | 288k | (= named at 3 columns) | – | 94.1 (29.2) | – | – |
| column roles + content gates | 314k | – | – | 96.3 (43.7) | – | – |
| column roles, widths 64/144/288 (equal weights to named) | 1,390k | – | – | 94.9 (28.6) | – | – |
| column roles + content gates, widths 64/144/288 | 1,448k | – | – | 93.1 (30.0) | – | – |
| row fold | 283k / 283k / 305k | 95.8 (63.0) | 99.6 (98.9) | 92.2 (28.0) | – | – |
| row fold + content gates | 330k | – | – | 93.7 (35.0) | – | – |
| column roles, values as constants (§15), 3 seeds | 277k | – | – | 86.6 ± 0.8 (59.3 ± 0.2) | 83.5 ± 1.3 (60.3 ± 0.3), trained on 0–50 | 72.2 ± 1.0 (56.9 ± 0.2), trained on 0–50 |
| the same with `plus` used by learned rules (addition given; compare with the row above only), 3 seeds | 359k | – | – | **100.0** (**100.0**) at every seed; test 99.98 ± 0.03 (**100.0**) | **100.0** (**100.0**), trained on 0–50 | 99.97 ± 0.06 (**100.0**), trained on 0–50 |
| **Value axis (PyNeuraLogic, §27): addition and rule features given** | | | | | | |
| value axis, 6000 puzzles per layout, slots and count added (job 11932367, epoch 25) | 18.0k | **99.3** (**75.1**) | – | – | – | – |
| value axis, 1000 puzzles per layout, slots and count added (job 11932368, epoch 55) | 18.0k | 99.2 (74.7) | – | – | – | – |
| value axis, 6000 puzzles | 10.8k | – | **99.8** (**99.7**) | **100.0** (**100.0**) | 100.0 (100.0), trained on 0–50 | – |
| value axis, 600 puzzles | 10.8k | – | – | 99.9 (99.9) | 100.0 (99.9), trained on 0–50 | – |
| value axis, 100 puzzles | 10.8k | – | – | 99.0 (97.3) | 98.1 (96.8), trained on 0–50 | – |
| value axis, 500 puzzles (smoke, 300 unseen) | 10.8k | – | – | 99.3 (98.3†) | 98.5 (97.9), trained on 0–50 | – |
| value axis, 6000 puzzles, without plus (I-RAVEN: job 11932570, epoch 15) | 17.8k on I-RAVEN, 10.7k | 94.2 (59.0) | 94.4 (86.3) | 84.0 (59.6) | 78.9 (60.5), trained on 0–50 | – |
| value axis, 1000 puzzles per layout, without plus or the union and difference sizes (job 11932569, epoch 35) | 17.8k | 94.2 (59.4) | – | – | – | – |
| value axis, weights per value (symmetry removed), 600 puzzles | 335k | – | – | 92.7 (81.0) | cannot run | – |
| value axis, weights per value, 100 puzzles | 335k | – | – | 38.3 (4.0) | cannot run | – |
| value axis, weights per value, 6000 puzzles | 335k | – | – | 98.4 (97.4) | cannot run | – |
| value axis, plus used by learned rules (no built-in sums or checks; §27), 6000 puzzles (jobs 11962271, 11962269) | 15.8k | – | 99.6 (99.4) | 100.0 (100.0) | 99.2 (99.0), trained on 0–50 | – |
| value axis, plus used by learned rules, the state also along next (jobs 11962272, 11962270) | 21.0k | – | 100.0 (99.9) | 99.3 (94.4) | 98.4 (92.9), trained on 0–50 | – |
| **Symbolic (rules given)** | | | | | | |
| symbolic template, rules (PyNeuraLogic) | 41 | **98.33** *test*; end to end 96.31 | – | – | – | – |
| symbolic template, primitives | 94 | 97.55 *test*; end to end 95.71 | – | – | – | – |
| reference solver, rules (Python, nothing learned) | 0 | 97.78 *test*; end to end 95.74 | – | – | – | – |
| reference solver, primitives | 0 | 96.42 *test*; end to end 94.73 | – | – | – | – |
| **Torch baselines** (same task and metrics, §23) | | | | | | |
| MLP, facet's weights | 264k / 267k / 1,597k / 1,802k / 5,383k | 60.6 ± 0.8 (17.1) | 92.8 ± 0.2 (64.8) | 83.5 ± 0.4 (3.9) | 80.0 ± 2.3 (0.5) | 74.3 ± 3.2 (0.0) |
| all-to-all object GNN, facet's weights | 265k / 265k / 1,593k / 1,798k / 5,430k | 87.2 ± 1.1 (51.5) | 92.0 ± 0.4 (58.5) | 71.6 ± 0.1 (1.2) | 64.7 ± 5.4 (0.0) | 54.1 ± 3.1 (0.0) |
| MLP, regularized | 264k / 266k / 1,599k / 1,803k / 5,384k | 72.4 ± 1.0 (28.1 ± 2.7), 3 seeds | 95.1 ± 0.4 (74.3) | 84.5 ± 0.1 (2.7) | 76.3 ± 1.4 (0.1) | 73.8 ± 0.2 (0.0) |
| MLP in Learn-VRF's setup: per layout, component and attribute, on panel-level PMFs, picks a candidate (job 12145072; plan §4d item 4) | 89,476k | 94.7 ± 0.1, 3 seeds; *test* 94.6 ± 0.1 | – | – | – | – |
| object GNN, regularized | 265k / 265k / 1,593k / 1,798k / 5,430k | 90.3 ± 0.9 (54.7 ± 1.6), 3 seeds | 93.9 ± 0.2 (67.7) | 85.3 ± 1.9 (4.2) | 76.8 ± 2.1 (0.2) | 55.1 ± 1.0 (0.0) |
| strongest object-level baseline, picked on selection | 4,258k / 267k / 25,556k / 1,802k / 5,383k | 93.8 (63.7) GNN 16× reg.; 3 seeds 92.5 ± 2.0 (62.4 ± 2.7) | 92.8 (64.8) MLP | 86.4 (2.1) MLP 16× | 80.0 (0.5) MLP | 74.3 (0.0) MLP |
| attribute GNN A, absolute labels | 266k / 1,596k | 95.0 (62.5); 3 seeds 95.1 ± 0.6 (62.4 ± 1.5) | – | 95.0 (27.7); 3 seeds 96.6 ± 1.4 (34.5 ± 6.4) | – | – |
| attribute GNN B, relative labels (symmetric) | 267k / 1,599k | 96.8 (67.9); 3 seeds 95.8 ± 1.0 (64.7 ± 3.2) | – | 85.8 (3.5); 3 seeds 86.5 ± 2.3 (5.6 ± 3.2) | – | – |
| **Black-box vision, end to end** (reads the images; same task and metrics) | | | | | | |
| ViT over the matrix as one image, width 64 (job 11931310) | 335k / 335k / 428k | 79.1 (37.6) | 35.4 (2.6) | 52.9 (0.0) | – | – |
| ViT, width 224 (job 11931310) | 3,753k / 3,753k / 4,079k | 93.4 (64.4) | 47.5 (5.6) | 45.3 (0.2) | – | – |
| ViT, rows 1 ↔ 2 built in, width 64 | 323k | 89.4 (55.3) | – | – | – | – |
| ViT, rows 1 ↔ 2 built in, width 224 | 3,709k / 3,709k / 3,919k | 92.1 (62.1) | 44.0 (5.6) | 46.0 (0.1) | – | – |
| ViT, width 64, a separate filter per patch | 4,019k | 49.8 (9.2) | – | – | – | – |
| CNN (small ResNet, panels stacked as channels) | 286k | 39.4 (2.1) | – | – | – | – |
| CNN, 16× | 4,270k | 50.5 (6.3) | – | – | – | – |
| **Literature (reported, other protocols)** | | | | | | |
| ARLC, learned (trains on 2×2 only) | | 92.6 | 98.4 | 95.0 | 95.0 | 90.6 |
| ARLC, programmed | | – | 97.2 | 100 | 100 | 99.7 |
| GPT-4 | | – | 93.2 | 82.2 | 79.6 | 76.6 |
| DeepSeek R1 | | – | – | – | 84.0 | 82.8 |
| MLP (as reported with ARLC) | | 87.1 | – | – | – | – |

Notes on the main table:
- **Weights** are learnable parameters, given per dataset in column order for the datasets a row has results
  on; §9 has the exact counts, read from the checkpoints. They grow with the value range on 3×10, because the
  thermometer codes do.
  - The torch baselines were sized to the plain facet model on I-RAVEN and 3×3, and to the facet model with
    per-panel copy links on 3×10. At 0–1000 that is 3.2× the named-column facet model's weights.
  - ViT widths move in steps of 32, so the closest to the facet model's weights is 1.26× (width 64), and the
    closest to 16× is 14× (width 224).
  - The I-RAVEN-X images are drawn by `data_prep/render_iravenx.py`: 80 px panels and 16 px patches on 3×3, 160 px
    panels and 32 px patches on 3×10, where one value step is one pixel.
- **Copy links:** the per-panel gates break the row symmetry; see §3.
- **Exact for the facet model on I-RAVEN-X was rescored on 2026-11-08** (jobs 11977983–86). The generator draws values
  up to maxval inclusive, and `bench_hub_grounding.evaluate` decoded the answer through a description that cannot hold
  maxval, so perfect outputs scored 95.6% exact on 3×3 (0–10) and 98.4% on 3×10 (0–50); fixed, notes §23. The
  3×3 cells rose 3.6–4.4 points; on 3×10 0–50, 13 of 18 runs are unchanged, the rest rose 0.1–0.6. Matching,
  epoch choice and the per-rule exact values (thermometer bits summed) were never affected; the rescored runs
  reproduce their matched exactly.
  - Not rescored, still the old scorer, with the most they can rise: 0–100 (+0.4), 0–1000 (+0.1), rows of 5 / 20
    (+0.7 / +1.3), the shuffled control (+1.6; `facet_rule_eval.py` cannot rebuild its shuffled copy sources), and
    the transformed-puzzle tables (§3).
- **Torch baselines:**
  - "regularized" is the setting picked on selection puzzles of I-RAVEN and 3×10 0–50 (§23.3), run unchanged
    on every dataset with 2 seeds: LayerNorm (MLP), weight decay 0.5, dropout 0 on I-RAVEN and 0.3 on
    I-RAVEN-X, cosine schedule, clipping.
  - **The schedule bug** (found 2026-11-23, fixed; corrected 2026-11-24). From 2026-11-02, when `--accum` came in,
    `train_baseline.py` overwrote the step count its cosine schedule read with each batch's loss, so after warm-up the
    learning rate was full and zero in turn, never decaying (`--schedule alternating` reproduces it step for step).
    Only 8 runs here were trained with that code: the ViT at width 224 and its row-symmetric version on 3×10 (rerun with accumulated batches on 2026-11-02), the two finer-grid ViTs of §7 (`grids_p8_s80`, `grids_p16_s160`), and seeds 1 and 2 of the ViT with and without rows built in at 3000 puzzles (2026-11-22). Every other
    torch run predates it and had the decaying schedule. This was first missed: all 149 runs with `--schedule cosine`
    were queued for a rerun on 2026-11-23 (`_cosfix`, job ids in `experiments/baselines/cosfix_jobs.txt`), and the 99
    reruns of unaffected runs that finished reproduce them, 95 to the last digit and 4 within float or GPU noise
    (the ViT at 1000 puzzles diverges inside warm-up: 19.8 against 19.2). The 8 were rerun with the fix (jobs
    12081327_33–34, 12081328–29, 12081330_4–5), and their cells here are the reruns. Every one went up, by 2 to 11
    points matched: on 3×10 the ViT 43.1 → 45.3 and with rows built in 40.1 → 46.0; the grid ViTs of §7 25.8 → 29.3
    and 24.3 → 28.3 over all layouts; at 3000 puzzles seeds 1 and 2 46.2 / 38.2 → 53.0 / 49.0 without rows built in
    and 53.9 / 63.8 → 61.7 / 72.2 with. The other reruns were cancelled on 2026-11-25 once these had finished (their
    unfinished folders are listed in `cosfix_jobs.txt`). The supervision control (§8) used the fixed code.
  - "strongest" is the run with the highest selection accuracy among all object-level runs on that dataset
    (MLP and GNN, 1× to 64×, with and without regularization, §23.4). Selection is 300 puzzles, so it does not
    always pick the best unseen score (3×3: the regularized MLP reaches 95.1).
  - A and B are one seed each (notes §23.5).
- **Literature:** from the respective papers; they see candidates or train differently, so they are not
  directly comparable.

**I-RAVEN test split, one pass per checkpoint** (2026-11-14; test puzzles 0–1999 of every layout, 14,000 puzzles; facet
job 12031767, baselines job 12032179 with `core/baselines/test_eval.py`). Every baseline checkpoint first reproduced its
recorded validation numbers exactly, then was scored on test once; the result is in the run's `test.json`, and a run that
has one is skipped. These passes are spent. The sweeps the baselines' settings were picked from got no test pass.
Matched (exact); layouts are matched on test.

| model | weights | validation | **test** | center | 2×2 | 3×3 | L-R | U-D | in-out | in-out grid |
|---|---|---|---|---|---|---|---|---|---|---|
| facet, XML labels | 267k | 97.31 (69.09) | **97.19** (68.35) | 99.6 | 95.0 | 89.1 | 99.8 | 99.7 | 99.8 | 97.5 |
| facet, end to end (ViT slot recognizer) | 267k + 326k | 97.13 (68.79) | **97.03** (68.09) | 99.6 | 95.0 | 89.1 | 99.8 | 99.7 | 99.8 | 96.4 |
| attribute GNN B (symmetric) | 267k | 96.76 (67.94) | **96.79** (67.84) | 99.8 | 95.2 | 85.5 | 100.0 | 99.9 | 99.7 | 97.5 |
| attribute GNN A | 266k | 95.03 (62.53) | **95.09** (62.51) | 99.9 | 89.5 | 84.4 | 100.0 | 99.9 | 100.0 | 92.0 |
| attribute GNN B, seed 1 | 267k | 94.76 (61.46) | 94.64 (61.12) | 99.9 | 88.3 | 83.3 | 99.9 | 100.0 | 99.9 | 91.2 |
| attribute GNN A, seed 1 | 266k | 95.73 (63.91) | 95.77 (64.26) | 99.9 | 91.4 | 84.8 | 100.0 | 99.9 | 99.8 | 94.5 |
| attribute GNN B, seed 2 | 267k | 95.94 (64.81) | 96.01 (64.62) | 99.8 | 93.2 | 83.8 | 99.7 | 99.7 | 99.7 | 96.2 |
| attribute GNN A, seed 2 | 266k | 94.54 (60.87) | 94.65 (60.83) | 99.8 | 88.5 | 82.7 | 100.0 | 99.8 | 99.8 | 92.0 |
| object GNN, regularized, 16× | 4,258k | 93.79 (63.66) | **93.44** (63.66) | 99.8 | 88.2 | 74.5 | 99.8 | 99.8 | 99.8 | 92.2 |
| object GNN, regularized, 16×, seed 1 | 4,258k | 90.26 (59.30) | 90.21 (59.10) | 99.7 | 79.2 | 69.7 | 99.6 | 99.7 | 99.7 | 84.0 |
| object GNN, regularized, 16×, seed 2 | 4,258k | 93.47 (64.13) | 93.23 (63.85) | 99.7 | 86.8 | 74.7 | 99.8 | 99.7 | 99.8 | 92.0 |
| object GNN, regularized, seed 0 | 265k | 91.31 (56.51) | 91.71 (56.43) | 99.2 | 82.1 | 73.0 | 99.3 | 98.9 | 99.7 | 89.8 |
| object GNN, regularized, seed 1 | 265k | 89.66 (53.71) | 89.98 (53.84) | 99.4 | 80.4 | 71.8 | 99.0 | 98.7 | 99.5 | 81.0 |
| object GNN, regularized, seed 2 | 265k | 89.81 (53.81) | 89.84 (53.41) | 99.5 | 78.3 | 69.8 | 99.2 | 98.8 | 99.0 | 84.3 |
| object GNN, facet's weights, seed 0 | 265k | 88.00 (54.94) | 88.52 (55.04) | 99.0 | 73.8 | 66.8 | 99.3 | 99.2 | 99.7 | 81.8 |
| object GNN, facet's weights, seed 1 | 265k | 86.47 (48.07) | 86.98 (49.05) | 98.4 | 71.8 | 63.2 | 97.6 | 97.3 | 99.0 | 81.5 |
| MLP, regularized, seed 0 | 264k | 72.81 (29.94) | 73.55 (29.59) | 94.4 | 46.4 | 38.8 | 91.2 | 87.1 | 95.3 | 61.6 |
| MLP, regularized, seed 1 | 264k | 71.29 (25.07) | 71.89 (24.81) | 91.0 | 46.9 | 37.4 | 84.7 | 84.3 | 95.0 | 64.0 |
| MLP, regularized, seed 2 | 264k | 73.04 (29.36) | 73.47 (28.95) | 95.0 | 45.0 | 37.5 | 90.0 | 87.5 | 94.8 | 64.7 |
| MLP, facet's weights, seed 0 | 264k | 60.06 (16.37) | 60.72 (16.63) | 89.3 | 33.3 | 25.6 | 72.9 | 63.1 | 89.5 | 51.3 |
| MLP, facet's weights, seed 1 | 264k | 61.17 (17.91) | 60.90 (17.50) | 85.5 | 29.0 | 24.6 | 72.2 | 73.5 | 91.9 | 49.6 |
| ViT, width 224, end to end | 3,753k | 93.40 (64.39) | **93.10** (64.36) | 99.1 | 92.8 | 80.5 | 99.8 | 99.6 | 99.8 | 80.0 |
| ViT, width 64, end to end | 335k | 79.09 (37.61) | 78.69 (37.36) | 89.3 | 57.2 | 55.4 | 95.8 | 95.6 | 89.9 | 67.7 |
| ViT, rows 1 ↔ 2 built in, width 224 | 3,709k | 92.07 (62.14) | 92.26 (62.40) | 99.5 | 88.8 | 77.8 | 99.9 | 99.7 | 99.7 | 80.5 |
| ViT, rows 1 ↔ 2 built in, width 64 | 323k | 89.43 (55.30) | 89.79 (54.52) | 98.7 | 79.7 | 71.3 | 99.2 | 99.0 | 99.0 | 81.6 |

- Means of the two seeds on test: object GNN regularized 90.8 ± 1.2 (55.1), with the facet's weights 87.75 ± 1.1 (52.0);
  MLP regularized 72.7 ± 1.2 (27.2), with the facet's weights 60.8 ± 0.1 (17.1). Three seeds (2026-12-02, job
  12137182, plan §4d item 3): object GNN regularized 90.5 ± 1.0 (54.6 ± 1.6), MLP regularized 73.0 ± 0.9 (27.8 ± 2.6).
- Seed 1 of the attribute GNNs (job 12137182): GNN A 95.77 (64.26), GNN B 94.64 (61.12) on test, so GNN B's seed 1 sits
  2.2 points under its seed 0 and 1.1 under GNN A's seed 1. Seeds 2 and the object GNN 16× seeds 1 and 2: job 12140724.
- Three seeds on test: GNN B 95.8 ± 1.1 (64.5 ± 3.4), GNN A 95.2 ± 0.6 (62.5 ± 1.7), object GNN 16× 92.3 ± 1.8
  (62.2 ± 2.7). The facet model over three seeds is 97.0 ± 0.3 (67.6 ± 1.0) on test (§1), 1.2 points matched and 3.1
  exact above GNN B, where seed 0 alone gave 0.4 matched.
- **Test and validation agree.** No checkpoint moves by more than 0.8 points matched, and the order of the models is the same
  on both splits. The facet model keeps its lead over GNN B (97.19 against 96.79, 0.4 points, one seed each) and over the
  ViT end to end (97.03 against 93.10, with 592k weights against 3,753k).
- By layout, the facet model's lead over GNN B is the 3×3 grid (89.1 against 85.5); on the other six layouts the two are
  within 0.2 points. The ViT's deficit is the 3×3 grid and the in-out grid (80.5 and 80.0).
- The copy-link variants, the row fold, the value axis and the CNNs were not scored on test.

## 2. Row-length transfer (trained on rows of 10, values 0–50)

| model | rows of 5 | rows of 10 (trained) | rows of 20 |
|---|---|---|---|
| column roles | 65.6 (4.0) | 94.1 (29.2) | 50.1 (4.6) |
| column roles + content gates | 66.3 (5.2) | 96.3 (43.7) | 49.2 (4.6) |
| column roles, wide (1,390k) | 63.9 (2.8) | 94.9 (28.6) | 49.3 (4.1) |
| column roles + content gates, wide (1,448k) | 67.7 (6.0) | 93.1 (30.0) | 50.1 (5.1) |
| row fold | 53.8 (0.4) | 92.2 (28.0) | 55.1 (5.9) |
| row fold + content gates | 61.0 (8.1) | 93.7 (35.0) | 60.5 (10.1) |
| row fold, trained on rows of 5 and 10 (job 11961921, epoch 40) | 87.9 (7.4), trained | 90.4 (23.3) | 47.7 (4.1) |
| column roles, trained on rows of 5 and 10 (job 11961922, epoch 55) | 79.3 (14.2), trained | 93.6 (27.3) | 54.0 (7.9) |
| value axis, 6000 puzzles | 89.8 (78.9) | 100.0 (100.0) | 98.6 (63.7) |
| value axis, 6000 puzzles, without plus | 57.0 (23.9) | 84.0 (59.6) | 80.1 (60.2) |
| value axis, plus used by learned rules, 6000 puzzles | 63.8 (43.3) | 100.0 (100.0) | 71.2 (26.4) |
| value axis, plus used by learned rules, also along next, 6000 puzzles | 61.9 (31.6) | 99.3 (94.4) | 74.7 (59.7) |
| value axis, 600 puzzles | 75.8 (68.8) | 99.9 (99.9) | 92.4 (90.6) |
| value axis, weights per value, 6000 puzzles | 55.7 (17.0) | 98.4 (97.4) | 98.9 (98.2) |
| value axis, weights per value, 600 puzzles | 63.6 (23.7) | 92.7 (81.0) | 87.6 (65.4) |
| value axis, weights per value, 100 puzzles | 27.3 (0.8) | 38.3 (4.0) | 33.5 (3.6) |
| value axis, 100 puzzles | 59.7 (32.6) | 99.0 (97.3) | 97.4 (84.8) |
| value axis, 500 puzzles (smoke) | 58.6 (34.2) | 99.3 (98.3†), 300 unseen | 86.6 (82.3) |

Named-column models and the torch baselines cannot be run on another row length: their weights are tied to
the columns. Test sets: IBM's `iravenx_task.py --n 5 / 20 --maxval 50 --nconf 0`, seed 1234.

Rows of 20, exact value per rule (Constant / Progression / Distribute / Arithmetic): shared weights 6000
100 / 51.2 / 100 / 100, 600 100 / 89.2 / 100 / 100, 100 100 / 81.7 / 100 / 99.1; weights per value 6000
100 / 99.8 / 100 / 96.6, 600 98.0 / 67.0 / 96.5 / 87.3, 100 61.8 / 27.3 / 16.7 / 24.4; `plus` used by learned rules
38.1 / 68.9 / 100 / 44.8, also along next 99.3 / 99.9 / 100 / 1.3; row fold trained on rows of 5 and 10
99.7 / 2.9 / 11.3 / 4.7, column roles trained on rows of 5 and 10 98.3 / 38.6 / 5.8 / 3.9.

**Training on rows of 5 and 10 together** (plan M2.1, 6000 puzzles of each, epoch picked on 300 selection puzzles of
each) does not lift rows of 20: the fold gets 47.7, below its 55.1 when trained on rows of 10 alone, and the roles 54.0
(50.1). The prediction was that rows of 20 rise well above 55 if the single training length were the cause, so it is
not. Rows of 5 are a training length here, so 87.9 and 79.3 are not transfer.

**Value axis trained on 3×3** (job 11926965; 6000 puzzles, epoch 10 picked on selection; the data's values are
0–10). Unseen 3×3: 99.8 (99.7); exact per rule 100 / 100 / 100 / 99.4 (facet 99.2 (97.0)). The same checkpoint
on 3×10, values 0–50 (rows 3× longer, values 5× wider than it saw): 65.2 (46.2); exact per rule 93.9 / 36.9 /
**100** / **76.7**.

**Value axis with `plus` used by learned rules, trained on 3×3** (2026-11-06; `docs/ARITHMETIC.md`, "Numbers as
objects"). Exact per rule on unseen 3×3: `plus` steps only (job 11962271, epoch 10) 100 / 100 / 100 / 98.8; the
state also along `next` (job 11962272, epoch 25) 100 / 100 / 100 / 99.8; without `plus` (job 11932568) 100 / 100 /
99.9 / 70.7. On 3×10, values 0–50: 57.7 (32.3), per rule 100 / 45.1 / 99.8 / 5.9; and 24.5 (1.0), 51.1 / 12.0 /
20.9 / 2.8. Trained on 3×10, values 0–50 (jobs 11962269, epoch 5, and 11962270, epoch 15): Arithmetic exact 100
and 88.7, with the other rules at 100 (§5); values 0–100 carry over (Arithmetic 100 and 84.9), other row lengths do
not (rows of 5 / 20: 12.7 / 44.8 and 1.8 / 1.3).

**`plus` derived from the zero and next** (`--peano`, 2026-11-06): the trained checkpoints above, loaded into the
zero-and-next template, give the same outputs (max difference 2e-16 on 3×3, 1e-17 on 3×10). Trained from scratch on
3×3: `plus` steps only (job 11962979, epoch 15) 99.9 (99.8), per rule 100 / 100 / 100 / 99.6; also along `next` (job
11962980, epoch 5) 99.8 (99.5), 100 / 100 / 99.4 / 100. Scored on 3×10, values 0–50: 54.5 (27.4), Arithmetic 23.5; and
17.5 (0.2), 3.2. Level with the table runs, as it must be: the network is the same, and the runs are not seeded, so
the gaps are between two runs, not an effect of the zero and next.

## 3. Transformed puzzles (does a model give the same answers when the puzzle is transformed?)

Each transformation is either a symmetry of the data or one under which the answer stays the same
(notes §22). "–" = not applicable or not run.

| model | as is | rows 1 ↔ 2 | middle columns 2 ↔ 3 | size ↔ colour | left-right / up-down mirrored |
|---|---|---|---|---|---|
| **I-RAVEN** | | | | | |
| facet | 97.3 | identical (built in) | – | – | identical (built in) |
| attribute GNN B (symmetric) | 96.8 | identical | – | – | identical |
| attribute GNN A | 95.0 | 95.0 | – | – | 95.0 |
| object GNN, regularized (seed 0) | 91.3 | 91.3 | – | – | 91.1 |
| MLP, regularized (seed 0) | 72.8 | 72.4 | – | – | 73.0 |
| ViT, width 224 | 93.4 | 93.4 | – | – | – |
| ViT, width 64 | 79.1 | 78.9 | – | – | – |
| ViT, rows 1 ↔ 2 built in, widths 224 / 64 | 92.1 / 89.4 | identical | – | – | – |
| **I-RAVEN-X 3×3, values 0–10** | | | | | |
| ViT, width 224 | 47.5 | 46.4 | – | – | – |
| ViT, width 64 | 35.4 | 35.1 | – | – | – |
| ViT, rows 1 ↔ 2 built in, width 224 | 44.0 | identical | – | – | – |
| **I-RAVEN-X 3×10, values 0–50** | | | | | |
| facet, named columns | 85.4 | 85.4 (identical) | 70.2 | identical (built in) | – |
| + copy links, per-panel gates | 97.8; 3 seeds 97.7 ± 0.6 | ≈60.0 (puzzles with Distribute 98.3 → 39.5); seeds 1 / 2: 58.8 / 59.9, Distribute exact 1.2 / 1.0 | seeds 1 / 2: 83.8 / 84.0 | – | – |
| + copy links, content gates | 94.9; 3 seeds 93.7 ± 1.3 | identical | 74.9; 3 seeds 75.6 ± 1.7 | – | – |
| column roles (± content gates) | 94.1 / 96.3 | identical | identical | identical | – |
| column roles, wide (± content gates) | 94.9 / 93.1 | identical | identical | – | – |
| row fold (± content gates) | 92.2 / 93.7 | identical | 91.7 / 93.1 | – | – |
| attribute GNN B (symmetric) | 85.8 | identical | identical | identical | – |
| attribute GNN A | 95.0 | 55.5 (Distribute exact 59.9 → 1.0) | 82.0 | 95.0 | – |
| object GNN, regularized (seed 0) | 84.0 | 52.7 | 71.6 | 85.0 | – |
| MLP, regularized (seed 0) | 84.4 | 47.7 | 63.9 | 83.5 | – |
| ViT, width 64 | 52.9 | 38.5 | 47.3 | – | – |
| ViT, width 224 | 45.3 | 39.2 | 45.6 | – | – |
| ViT, rows 1 ↔ 2 built in, width 224 | 46.0 | 45.9 (built in; one puzzle of 1000 differs) | 46.0 | – | – |

The rows-swap row for per-panel gates combines §21.5's two groups (646 puzzles with a Distribute attribute,
354 without).

**Transposed** (2026-11-22, job 12074421, `jobs/pynl/submit_transpose.sh`): rows ↔ columns of the 3×3 context on
I-RAVEN, so the rules run down the columns; the answer keeps its place. Facet models on 1000 val puzzles (300..) per
layout, matched (exact); reference solvers on ground-truth attributes, 2000 val puzzles per layout:

| model | as is | transposed | exact by rule, transposed: Constant / Progression / Distribute / Arithmetic |
|---|---|---|---|
| facet | 97.3 (69.1) | 45.0 (3.9) | 39.6 / 39.8 / 82.1 / 13.0 (as is 83.7 / 89.7 / 88.7 / 83.8) |
| facet, copy links, content gates | 97.4 (68.7) | 45.1 (3.7) | 40.4 / 38.3 / 81.8 / 13.3 |
| row fold | 95.8 (63.0) | 45.1 (4.1) | 39.3 / 41.4 / 81.4 / 13.8 |
| reference: RAVEN's rules along rows | 97.8 | 47.7 | – |
| reference: generic row relations (primitives) | 96.3 | 72.5 | – |

- All three facet models fall to the same 45%, close to RAVEN's rules applied along rows. Distribute Three keeps
  most of its exact score because its values form a Latin square, which transposing keeps (Ch 4 counts 100% of its
  instances still valid, 3% for Progression, 1% for Arithmetic).
- Generic row relations keep more (72.5): a Constant attribute becomes three equal rows, which "the same as the other
  rows" still continues. So the rule solver is not a ceiling for models that read rows only.
- This is the prior's cost when the generator turns the matrix, not its worth in data. That needs a model with rows
  and columns both as lines (thesis 8.7, item 2).

## 4. I-RAVEN by layout (matched %)

| model | center | 2×2 | 3×3 | L-R | U-D | in-out | in-out grid |
|---|---|---|---|---|---|---|---|
| facet | 99.3 | 95.5 | 89.8 | 99.5 | 99.7 | 99.6 | 97.8 |
| facet, 3 seeds (2026-12-01; epochs 55, 65, 25) | 99.3 ± 0.2 | 94.5 ± 1.0 | 88.3 ± 1.3 | 99.7 ± 0.2 | 99.5 ± 0.2 | 99.5 ± 0.2 | 97.4 ± 0.4 |
| row fold (job 11921354, epoch 40) | 98.6 | 93.9 | 86.2 | 98.6 | 98.2 | 99.0 | 96.0 |
| + copy links, per-panel gates (job 11932362, epoch 60) | 99.6 | 96.8 | 93.3 | 99.9 | 100.0 | 99.5 | 98.0 |
| + copy links, content gates (job 11932572, epoch 40) | 99.6 | 95.6 | 89.2 | 99.8 | 99.8 | 100.0 | 97.9 |
| symbolic rules (*test*) | 99.90 | 95.98 | 95.46 | 99.95 | 99.95 | 99.85 | 97.26 |
| attribute GNN B (symmetric) | 99.7 | 93.6 | 87.2 | 99.9 | 99.3 | 99.8 | 97.8 |
| attribute GNN A | 99.6 | 89.4 | 83.6 | 100 | 100 | 99.9 | 92.7 |
| object GNN, regularized, 16× | 99.5 | 89.6 | 75.2 | 99.8 | 99.7 | 99.9 | 92.8 |
| object GNN, regularized (2 seeds) | 99.2 | 80.1 | 72.5 | 99.2 | 98.9 | 99.5 | 84.0 |
| object GNN, facet's weights (seed 0) | 98.7 | 73.3 | 64.6 | 99.0 | 98.7 | 99.7 | 82.0 |
| MLP, regularized, 16× | 97.5 | 57.8 | 45.2 | 96.1 | 97.9 | 99.3 | 74.7 |
| MLP, regularized (2 seeds) | 93.2 | 46.8 | 37.6 | 85.0 | 84.9 | 95.0 | 61.8 |
| MLP in Learn-VRF's setup, 3 seeds (job 12145072; plan §4d item 4) | 96.7 | 94.9 | 82.6 | 97.9 | 96.6 | 97.8 | 96.4 |
| MLP as published (Learn-VRF, Table 2) | 97.6 | 87.1 | 61.8 | 99.4 | 99.4 | 98.7 | 65.6 |
| MLP, facet's weights (seed 0) | 87.8 | 32.7 | 20.3 | 74.0 | 63.0 | 90.5 | 52.1 |
| ViT, width 224, reads the images (job 11931310, epoch 271) | 99.4 | 93.0 | 81.8 | 99.6 | 99.3 | 99.6 | 81.1 |
| ViT, width 64, reads the images (job 11931310, epoch 264) | 89.8 | 56.2 | 57.9 | 96.7 | 95.1 | 90.0 | 67.9 |
| ViT, rows 1 ↔ 2 built in, width 224 (job 11932145, epoch 291) | 99.0 | 89.2 | 77.4 | 99.4 | 99.8 | 99.7 | 80.0 |
| ViT, rows 1 ↔ 2 built in, width 64 (job 11932145, epoch 279) | 97.6 | 78.2 | 71.0 | 99.6 | 99.3 | 98.7 | 81.6 |
| ViT, width 64, a separate filter per patch (epoch 213) | 65.8 | 31.5 | 31.3 | 57.8 | 63.8 | 58.8 | 39.7 |
| CNN, 16× (job 11932164, epoch 171) | 56.9 | 37.1 | 35.5 | 60.5 | 62.4 | 59.2 | 41.7 |
| CNN (job 11932164, epoch 33) | 48.4 | 30.9 | 27.5 | 44.6 | 45.9 | 46.2 | 32.4 |
| value axis, 1000 puzzles, rules given (job 11932368, epoch 55) | 99.3 | 98.3 | 98.4 | 99.9 | 99.4 | 99.7 | 99.5 |
| value axis, 6000 puzzles, rules given (job 11932367, epoch 25) | 99.5 | 98.6 | 99.0 | 99.6 | 99.5 | 99.6 | 99.2 |
| value axis, 6000 puzzles, without plus (job 11932570, epoch 15) | 91.8 | 94.6 | 92.6 | 93.9 | 92.1 | 96.5 | 97.8 |

**Copy links on I-RAVEN by rule** (jobs 11932362 and 11932572, type, size and colour exact). Per-panel gates: 84.5 / 90.0 /
89.4 / 85.5, content gates: 84.3 / 89.3 / 88.9 / 81.7, in the order Constant / Progression / Distribute / Arithmetic.

**Facet model / row fold on I-RAVEN by rule** (jobs 11920318 and 11921354, `facet_rule_eval.py`, 1000 unseen
puzzles per layout; facet reproduces 97.3 (69.1), fold 95.8 (63.0)). Cells: facet / fold. Rules from each puzzle's XML, per component. Exact: the component's value histogram
for that attribute (its object count for Number, its positions for Position and Number/Position).

| part | Constant | Progression | Distribute | Arithmetic |
|---|---|---|---|---|
| type, size and colour | 83.7 / 82.1 | 89.7 / 88.8 | 88.7 / 88.4 | 83.8 / **75.9** |
| type | 81.4 / 80.1 | 90.8 / 90.3 | 89.5 / 89.3 | – |
| size | 81.8 / 79.9 | 90.3 / 90.4 | 90.4 / 90.8 | 83.9 / 77.1 |
| colour | 87.0 / 85.4 | 87.1 / 84.5 | 85.0 / 83.6 | 83.7 / 74.6 |
| Number/Position | 99.5 / 99.7 | – | – | – |
| Number | – | 44.4 / 46.8 | 49.0 / 44.6 | 47.6 / 45.1 |
| Position | – | 50.9 / 48.7 | 70.7 / 71.3 | 63.5 / 63.5 |

Matched: facet 97.3% of the 4031 puzzles with an Arithmetic rule and 97.3% of the 2969 without; fold 95.3 / 96.5.

**ViT on I-RAVEN by rule** (jobs 11931809–10, `core/baselines/rule_eval.py`, the same definitions on the same 7000
puzzles; reproduces 93.4 (64.4) and 79.1 (37.6)). Cells: width 224 / width 64.

| part | Constant | Progression | Distribute | Arithmetic |
|---|---|---|---|---|
| type, size and colour | 82.4 / 76.0 | 89.7 / 73.2 | 86.6 / 68.2 | 86.3 / 65.1 |
| type | 79.2 / 69.3 | 90.4 / 72.6 | 86.9 / 61.8 | – |
| size | 78.6 / 72.6 | 88.3 / 72.3 | 84.6 / 70.1 | 87.0 / 60.9 |
| colour | 87.7 / 84.3 | 90.1 / 75.3 | 89.0 / 76.2 | 85.6 / 69.5 |
| Number/Position | 99.3 / 96.7 | – | – | – |
| Number | – | 57.6 / 34.3 | 65.1 / 38.2 | 63.4 / 40.1 |
| Position | – | 51.3 / 13.9 | 61.4 / 23.2 | 65.6 / 23.7 |

Matched, width 224 / 64: 93.8 / 78.1 with an Arithmetic rule, 92.9 / 80.4 without.

**ViT, width 224, by layout and rule** (type, size and colour exact). On grids, Constant is low because panels
that are not uniform hold noise values there (§22.2), which no model can generate.

| layout | matched (exact) | Constant | Progression | Distribute | Arithmetic |
|---|---|---|---|---|---|
| center | 99.4 (97.3) | 99.9 | 99.6 | 98.6 | 97.6 |
| L-R | 99.6 (97.3) | 99.9 | 99.9 | 99.8 | 97.8 |
| U-D | 99.3 (97.1) | 100 | 100 | 99.9 | 97.2 |
| in-out | 99.6 (97.5) | 100 | 99.9 | 99.6 | 96.3 |
| 2×2 | 93.0 (41.4) | 37.9 | 86.0 | 79.6 | 79.6 |
| in-out grid | 81.1 (12.5) | 74.9 | 78.5 | 71.6 | 74.0 |
| 3×3 | 81.8 (7.6) | 11.0 | 41.4 | 34.5 | 37.4 |

**Regularized MLP and object GNN by rule on I-RAVEN** (job 11932364, `core/baselines/rule_eval.py`, mean of 2 seeds;
type, size and colour exact): MLP 74.5 / 69.0 / 63.2 / 38.2, GNN 78.8 / 78.5 / 78.2 / 68.7 (Constant / Progression /
Distribute / Arithmetic). Distribute on the single-object layouts: MLP 79.3–95.1, GNN 99.8–99.9.

**Facet model on 3×3, values 0–10, by rule** (job 11932363, epoch 10, 1000 unseen puzzles; reproduces 99.2 (92.7) under the old exact scorer, 99.2 (97.0) after its fix):
Constant 99.6, Progression 99.5, Distribute 99.3, Arithmetic 95.0.

**Copy links and row fold on 3×3, values 0–10, by rule** (jobs 11932361 and 11932360, both epoch 10). Copy links:
Constant 99.6, Progression 100, Distribute 100, Arithmetic 98.3. Row fold: 99.6, 100, 99.6, 98.3.

**Value axis on I-RAVEN** (`core/pynl/value_axis_iraven.py`, job 11932368, 1000 puzzles per layout, 18,018 weights, epoch 55
of 60 picked on selection; besides `plus` it is given the slot descriptors and the union and difference sizes of the
question row's sets). Matched (exact) by layout: center 99.3 (99.1), 2×2 98.3 (46.0), 3×3 98.4 (33.6), L-R 99.9 (98.7),
U-D 99.4 (98.6), in-out 99.7 (99.2), in-out grid 99.5 (47.9). The low grid exacts are Constant's noise: Constant 36.4
/ 31.5 / 81.0 on the grids, the other rules 97.3 or more.

| part | Constant | Progression | Distribute | Arithmetic |
|---|---|---|---|---|
| type, size and colour | 85.3 | 99.8 | 99.8 | 98.3 |
| type | 83.1 | 99.8 | 99.8 | – |
| size | 83.3 | 99.9 | 99.9 | 99.0 |
| colour | 88.5 | 99.8 | 99.6 | 97.7 |
| Number/Position | 100 | – | – | – |
| Number | – | 99.7 | 99.6 | 98.8 |
| Position | – | 90.8 | 96.1 | 97.4 |

Distribute by layout: 100 / 99.3 / 99.4 / 99.9 / 100 / 99.9 / 99.5 (order of §4).

**Value axis without `plus`, on I-RAVEN and 3×3** (jobs 11932569 and 11932568). I-RAVEN, 1000 puzzles per layout, no
union or difference sizes either, 17,826 weights, epoch 35: 94.2 (59.4); type, size and colour together 84.8 / 97.6 /
97.9 / 66.4 (size 74.0, colour 58.7 on Arithmetic); Number 99.0 / 98.5 / 74.1; Position 89.7 / 93.9 / 76.9. 3×3, 10,689
weights, epoch 35: 94.4 (86.3), 100 / 100 / 99.9 / 70.7. So Arithmetic without `plus` is not 11.1 on small ranges. A
reference that sees only differences, a lookup table fit on the training puzzles, gets 47.5 on 3×3, 43.4 on the I-RAVEN
center layout and 2.4 on 3×10; 44.6% of 3×3 Arithmetic question rows have a zero operand. The model's lead over that
reference is not explained.

**Content gates on 3×3, values 0–10, by rule** (job 11932571, epoch 10, 1000 unseen puzzles, 271,668 weights): 99.6 / 100
/ 100 / 97.5; 99.8 (98.5) overall.

**Learning curves** (I-RAVEN, puzzles per layout, seed 0; `jobs/baselines/submit_curves.sh`, `jobs/pynl/submit_facet_curves.sh`).
Every run takes the same number of updates: epochs scale with 6000/n. At 6000, MLP and object GNN are regularized, mean of
2 seeds. The ViT is not trained on shifted images.

| puzzles | facet | GNN B | GNN A | object GNN | MLP | ViT 64 | ViT 224 | ViT 64, rows built in | ViT 224, rows built in |
|---|---|---|---|---|---|---|---|---|---|
| 300 | 90.0 (53.3) | 87.0 (53.0) | 86.1 (50.8) | 29.6 (1.1) | 24.9 (0.5) | 15.1 (0.1) | 15.6 (0.2) | 16.0 (0.1) | 14.6 (0.1) |
| 1000 | 94.1 (62.7) | 93.9 (64.0) | 93.4 (61.5) | 68.7 (21.9) | 48.1 (7.7) | 19.2 (0.2) | 18.6 (0.2) | 24.3 (0.4) | 23.8 (0.5) |
| 3000 | 96.1 (66.0) | 96.8 (68.8) | 95.9 (65.3) | 86.5 (49.8) | 64.5 (19.1) | 42.7 (3.5) | 45.8 (4.5) | 70.7 (24.2) | 62.0 (13.3) |
| 300, seeds 0–2 | 90.4 ± 0.3 (53.6 ± 0.5) | 86.8 ± 1.1 (51.3 ± 2.2) | 85.5 ± 1.2 (49.5 ± 1.8) | 28.8 ± 0.7 (0.9 ± 0.2) | 25.5 ± 0.6 (0.7 ± 0.2) | | | | |
| 1000, seeds 0–2 | 94.4 ± 0.3 (61.4 ± 1.2) | 94.2 ± 0.6 (64.6 ± 1.5) | 93.8 ± 0.4 (63.3 ± 1.6) | 67.7 ± 1.3 (20.6 ± 2.8) | 47.9 ± 0.2 (7.9 ± 0.5) | | | | |
| 3000, seeds 0–2 | 96.4 ± 0.3 (66.3 ± 0.4) | 96.1 ± 0.8 (66.8 ± 1.8) | 95.8 ± 0.4 (65.8 ± 1.2) | 86.7 ± 0.5 (49.8 ± 0.2) | 65.4 ± 1.1 (19.7 ± 0.6) | 48.2 ± 5.2 | | 68.2 ± 5.7 | |
| 6000 | 97.3 (69.1) | 96.8 (67.9) | 95.0 (62.5) | 90.5 (55.1) | 72.0 (27.5) | 79.1 (37.6) | 93.4 (64.4) | 89.4 (55.3) | 92.1 (62.1) |
| 6000, seeds 0–2 | 96.9 ± 0.4 (68.2 ± 1.1) | 95.8 ± 1.0 (64.7 ± 3.2) | 95.1 ± 0.6 (62.4 ± 1.5) | 90.3 ± 0.9 (54.7 ± 1.6) | 72.4 ± 1.0 (28.1 ± 2.7) | | | | |

Facet by rule at 1000: 81.8 / 85.6 / 84.8 / 75.8. GNN A and B at 3000 are level with or above their 6000 runs, so the
curve has flattened and the last step is within a run's noise. The facet column end to end, with the recognizer trained on
the same N puzzles (§8, 2026-11-23): 89.8 (53.1) / 93.9 (62.4) / 95.8 (65.7) / 97.1 (68.8), 0.2–0.3 below the labels.
Seeds 0–2 end to end (seeds 1–2: jobs 12125596–99, 12125893–94; every labels pass reproduced its checkpoint's record):
90.1 ± 0.2 (53.4 ± 0.5) / 94.2 ± 0.3 (61.1 ± 1.2) / 96.1 ± 0.3 (66.0 ± 0.4) at 300 / 1000 / 3000, again 0.2–0.3 below
the labels at every seed; 96.7 ± 0.4 (67.8 ± 1.1) at 6000 (jobs 12125983, 12125985).
The torch seeds 1 and 2 (jobs 12122589, 12122591 and, after the disk-full events of plan §4d, 12128968–69 and
12128972): over three seeds the facet model leads GNN B by 3.6 points matched at 300 puzzles and by 0.2 at 1000, where
GNN B is 3.2 points higher in exact (64.6 against 61.4); at 3000 the two are level (96.4 against 96.1) and at 6000 the
facet model leads by 1.1 (96.9 ± 0.4 against 95.8 ± 1.0; exact 68.2 against 64.7). GNN A sits 0.3 to 1.3 points below
GNN B at every size. GNN A and B at 3000 are again level with or above their 6000 runs over three seeds. MLP and object
GNN stay within about a point of their seed 0 at every size.

## 5. I-RAVEN-X 3×10, values 0–50: exact value per rule (%)

| model | Constant | Progression | Distribute | Arithmetic |
|---|---|---|---|---|
| facet, named columns | 93.4 | 77.4 | 9.8 | 18.6 |
| facet, named columns, 3 seeds (§7) | 95.8 ± 2.5 | 86.0 ± 7.5 | 11.3 ± 1.3 | 20.7 ± 2.2 |
| + copy links, per-panel gates | **100** | 92.9 | **86.8** | 30.2 |
| + copy links, per-panel gates, 3 seeds (2026-12-01) | **100.0 ± 0.1** | 88.9 ± 4.1 | **85.3 ± 2.5** | 26.1 ± 3.6 |
| + copy links, content gates | **100** | 98.2 | 59.8 | 30.0 |
| + copy links, content gates, 3 seeds (2026-12-01) | 99.7 ± 0.3 | 96.4 ± 2.9 | 44.1 ± 13.7 | 25.4 ± 4.2 |
| column roles | 98.6 | 94.3 | 22.0 | **40.5** |
| column roles, 3 seeds (§7) | 97.5 ± 2.8 | 92.8 ± 1.6 | 22.9 ± 0.8 | **39.6 ± 1.3** |
| column roles + content gates | 99.6 | 94.8 | 42.8 | 37.5 |
| column roles, wide (1,390k) | 97.1 | 94.8 | 20.9 | 36.6 |
| column roles + content gates, wide (1,448k) | 99.4 | 80.2 | 27.5 | 25.1 |
| row fold | 99.9 | **99.2** | 15.1 | 36.2 |
| row fold, 3 seeds (§7) | 99.8 ± 0.2 | **97.2 ± 1.7** | 15.6 ± 0.5 | 32.4 ± 4.6 |
| row fold + content gates | 99.6 | 89.8 | 32.4 | 29.4 |
| column roles, values as constants, 3 seeds (§15) | 100 | 100 | 100 | 10.3 ± 0.3 |
| the same with `plus` used by learned rules, 3 seeds (§15) | 100 | 100 | 100 | 100 |
| value axis, 6000 puzzles | 100 | 100 | 100 | 100 |
| value axis, 600 puzzles | 100 | 100 | 100 | 99.8 |
| value axis, 100 puzzles | 99.9 | 98.5 | 100 | 97.2 |
| value axis without plus, 6000 puzzles | 100 | 100 | 100 | 11.1 |
| value axis, plus used by learned rules, 6000 puzzles | 100 | 100 | 100 | 100 |
| value axis, plus used by learned rules, the state also along next, 6000 puzzles | 100 | 100 | 100 | 88.7 |
| value axis, weights per value, 6000 puzzles | 100 | 100 | 100 | 94.9 |
| value axis, weights per value, 600 puzzles | 98.0 | 87.8 | 97.7 | 86.8 |
| value axis, weights per value, 100 puzzles | 60.5 | 30.8 | 21.4 | 22.3 |
| attribute GNN A | 95.2 | 73.9 | 59.9 | 18.0 |
| attribute GNN B (symmetric), regularized | 54.7 | 39.4 | 12.3 | 22.7 |
| attribute GNN B, no dropout or decay, 425 epochs (seeds 0 / 1, last epoch; §12) | 100 / 99.8 | 100 / 99.7 | 82.1 / 79.0 | **50.6 / 49.2** |
| object GNN, regularized (2 seeds) | 58.4 | 43.2 | 24.9 | 10.7 |
| MLP, regularized (2 seeds) | 50.3 | 34.2 | 19.8 | 10.5 |

Count of attribute values per rule (of 3000): Constant 837, Progression 792, Distribute 865, Arithmetic 506.
The value-axis rows and the facet model with `plus` get their sums from the given `plus` relation: compare them with
one another and with the same model without `plus`, not with the other rows, which have to learn the sum.

## 6. Torch baselines in detail (§23)

**More weights** (seed 0; 1× is the mean of 2 seeds):

| weights | I-RAVEN MLP | I-RAVEN GNN | 3×10 0–50 MLP | 3×10 0–50 GNN |
|---|---|---|---|---|
| 1× (264–265k / 1,593–1,597k) | 60.6 (17.1) | 87.2 (51.5) | 83.5 (3.9) | 71.6 (1.2) |
| 4× | 68.9 (25.2) | 86.3 (50.9) | 87.2 (2.5) | 72.3 (1.2) |
| 16× | 71.0 (27.3) | 88.5 (58.8) | 86.4 (2.1) | 64.9 (1.3) |
| 64× (17M / 102M) | 69.9 (26.0) | 86.5 (54.9) | 84.6 (2.4), lr 1e-4 | 63.3 (0.3) |
| 1×, regularized (2 seeds) | 72.0 (27.5) | 90.5 (55.1) | 84.5 (2.7) | 85.3 (4.2) |
| 4×, regularized | 79.4 (40.4) | 92.9 (62.6) | 84.1 (2.6) | 83.4 (2.6) |
| 16×, regularized | 81.2 (46.1) | **93.8** (63.7) | 82.3 (1.8) | 72.8 (1.2) |

**Regularization at 1×** (setting picked on selection; 40 runs, §23.3):

| | without | best | setting |
|---|---|---|---|
| I-RAVEN MLP | 60.6 (17.1) | 72.8 (29.9) | weight decay 0.5 |
| I-RAVEN GNN | 87.2 (51.5) | 91.3 (56.5) | weight decay 0.5 |
| 3×10 MLP | 83.5 (3.9) | 84.4 (2.6) | weight decay 0.5, dropout 0.3 |
| 3×10 GNN | 71.6 (1.2) | 84.0 (3.3) | weight decay 0.5, dropout 0.3 |
| I-RAVEN, + row-swap augmentation | MLP 67.5 → 70.4; GNN 89.3 → 90.5 | | at dropout 0.1, weight decay 0.05 |

**The regularized setting on every dataset** (2 seeds, not re-tuned; §23.4):

| | I-RAVEN | 3×3, 0–10 | 3×10, 0–50 | 3×10, 0–100 | 3×10, 0–1000 |
|---|---|---|---|---|---|
| MLP | 60.6 → 72.0 | 92.8 → 95.1 | 83.5 → 84.5 | 80.0 → 76.3 | 74.3 → 73.8 |
| object GNN | 87.2 → 90.5 | 92.0 → 93.9 | 71.6 → 85.3 | 64.7 → 76.8 | 54.1 → 55.1 |

Exact per rule on 3×3, values 0–10, regularized MLP / GNN: Constant 99.7 / 98.1, Progression 94.7 / 88.8,
Distribute 93.4 / 87.7, Arithmetic 64.4 / 69.4.

## 7. Symmetry ablations (§26, §27): one symmetry removed

**Components and attributes in the facet model** (unseen puzzles; matched (exact)):

| data | training puzzles | shared, symmetric (default) | labels (shared weights) | separate weights, same widths | separate weights, matched count |
|---|---|---|---|---|---|
| I-RAVEN L-R + U-D (components) | 100 per layout | **86.6** (40.4) | 87.3 (41.3) | 75.6 (22.2) | 74.6 (19.6) |
| | 1000 | **99.3** (95.6) | 99.6 (95.7) | 97.9 (84.5) | 98.5 (84.5) |
| | 6000 | 99.9 (97.7) | 99.8 (98.7) | 100.0 (97.8) | 100.0 (98.8) |
| I-RAVEN-X 3×10, 0–50, column roles (attributes) | 600 | **66.3** (16.4) | 64.6 (14.2) | 52.5 (4.1) | 53.0 (3.6) |
| | 6000 | **94.1** (29.2) | 93.9 (28.6) | 90.5 (17.8), still rising at epoch 60 | 88.1 (17.6) |

- Weights: components 266,528 shared, 533,056 separate, 265,532 matched (widths 22, 45, 90); attributes 288,328
  shared, 932,190 separate, 288,214 matched (18, 35, 69). Labels add 320 / 512.
- Transformed puzzles (mirror, size ↔ colour): the shared models are identical by construction, at every seed; labelled and
  separate models move by at most 2.2 points (matched count at 6000, seed 2: 86.3 → 88.5; all others within 1.3). They
  learn most of the symmetry from the symmetric data.
- The table is one run each (its seed was not recorded). Seeds 1 and 2 of the small-data cells and of the 6000 attributes
  cells (2026-11-22, `submit_symmetry_ablation.sh` with SEED; `analysis/seeds_summary.py`; for shared at 6000 the first run
  is `facet_iravenx_n10_m50_roles`):

  | data, puzzles | shared, symmetric | labels | separate, matched count | gain over matched, per seed |
  |---|---|---|---|---|
  | components, 100 | first 86.6, seeds 87.3 / 90.2: **88.0 ± 1.9** (42.4 ± 3.0) | 87.3 / 89.5 / 91.6: 89.5 ± 2.1 (44.6 ± 3.2) | 74.6 / 72.2 / 74.8: 73.8 ± 1.4 (19.4 ± 1.4) | 12.0 / 15.1 / 15.4: **+14.2 ± 1.9** |
  | attributes, 600 | 66.3 / 68.8 / 63.4: **66.2 ± 2.7** (13.3 ± 2.8) | 64.6 / 67.0 / 62.9: 64.8 ± 2.1 (13.8 ± 0.3) | 53.0 / 53.1 / 51.9: 52.7 ± 0.7 (3.6 ± 0.0) | 13.3 / 15.7 / 11.5: **+13.5 ± 2.1** |
  | attributes, 6000 | 94.1 / 94.2 / 94.4: **94.2 ± 0.2** (27.6 ± 2.0) | (one run, 93.9) | 88.1 / 89.4 / 86.3: 87.9 ± 1.6 (15.4 ± 2.7) | 6.0 / 4.8 / 8.1: **+6.3 ± 1.7** |

  The first runs were neither lucky nor unlucky: each gain is within one sd of its mean. Labels against the symmetry:
  +1.4 ± 0.8 on components, −1.3 ± 0.7 on attributes, so "labels lose nothing" holds to within about 1.5 points.
- Seeds of the 3×10 facet models, 6000 puzzles (2026-11-22, `submit_column_roles.sh` RUN=named / fold with SEED; column
  roles are the shared arm above; per rule from `facet_rule_eval.py`, exact value; the named seeds scored by
  `log/eval_named_seeds.sh`, because the check for named columns had refused the training file itself, fixed):

  | model | matched, first / s1 / s2 | mean ± sd (exact) | Constant | Progression | Distribute | Arithmetic | middle columns 2 ↔ 3 |
  |---|---|---|---|---|---|---|---|
  | named columns | 85.4 / 88.4 / 88.5 | 87.4 ± 1.8 (18.4 ± 3.0) | 95.8 ± 2.5 | 86.0 ± 7.5 (77.4 / 89.8 / 90.8) | 11.3 ± 1.3 | 20.7 ± 2.2 | 71.1 ± 1.0 |
  | column roles | 94.1 / 94.2 / 94.4 | **94.2 ± 0.2** (27.6 ± 2.0) | 97.5 ± 2.8 | 92.8 ± 1.6 | 22.9 ± 0.8 | **39.6 ± 1.3** | identical |
  | row fold | 92.2 / 91.1 / 91.5 | 91.6 ± 0.6 (26.7 ± 1.1) | 99.8 ± 0.2 | **97.2 ± 1.7** | 15.6 ± 0.5 | 32.4 ± 4.6 | 91.2 ± 0.5 |

  The first named run was the weakest of three, on Progression by 12 points. Per seed, column roles over named columns:
  matched +6.8 ± 1.6 (was +8.7), Arithmetic +18.9 ± 3.4, Distribute +11.6 ± 0.7, Progression +6.8 ± 8.9 (was +16.9).
  The fold over named columns on Progression +11.2 ± 9.2 (was +21.8); over column roles +4.4 ± 0.9, at every seed.

**The data factor, counted before the runs (2026-11-22).** Chapter 6 says a data symmetry saves data "by up to the size of
the group", but measured the saving in points at a fixed amount of data. Here it is counted in training puzzles first.
The arm is *separate weights, same widths*: each copy is then the same network as the shared model's.
- *Components.* Each sample is one (puzzle, component); with separate weights the k0 copy trains only on k0 samples and
  the k1 copy only on k1 samples. Under the data symmetry the two components' samples have the same distribution. So at
  2N puzzles per layout each copy gets as many samples of the same distribution, and with equal epochs as many updates,
  as the shared network at N. **Predicted: separate at 200 puzzles = shared at 100, 88.0 ± 1.9**, the difference of
  means within about 4 points (the seeds' spread). Factor exactly 2, the order of the group.
  **Met:** separate at 200, seeds 1–3: 87.9 / 88.0 / 88.2, **88.1 ± 0.2** (42.2 ± 2.7 exact), against 88.0 ± 1.9
  (42.4 ± 3.0); at 100 the same arm had 75.6 (22.2). Mirrored: 88.0 / 88.8 / 89.2 (within 1.0 of as is).
- *Attributes* (3×10). The shared network serves type, size and colour; each separate copy sees one. Size and colour carry
  the four rules equally often (about 25% each, training puzzles 0–5999); type never carries Arithmetic (one third each
  of the other three). So for the size and colour copies the shared model at N gives 2N examples of their own
  distribution, plus N type examples without Arithmetic. **Predicted: factor 2 on Arithmetic, between 2 and 3 overall.**
  Separate at 1200 matches shared at 600 on puzzles with Arithmetic (63.0 ± 2.9 matched) and at most matches it on the
  rest (68.7 ± 2.8); separate at 1800 reaches shared at 600 overall (66.2 ± 2.7). Falsified if separate at 1200 is
  clearly above shared at 600 (factor below 2), or separate at 1800 clearly below it (factor above 3: sharing would buy
  more than data). "Clearly": more than about 4 points.

  | separate weights, seeds 1–3 | matched | with Arithmetic (444) | without (556) | exact | Arithmetic exact |
  |---|---|---|---|---|---|
  | 1200 puzzles | 61.9 / 63.0 / 62.8: **62.6 ± 0.6** | 60.1 / 62.2 / 60.1: 60.8 ± 1.2 | 63.3 / 63.7 / 64.9: 64.0 ± 0.8 | 9.3 ± 0.9 | 8.6 ± 1.4 |
  | 1800 puzzles | 69.1 / 70.8 / 69.6: **69.8 ± 0.9** | 68.7 / 70.5 / 70.3: 69.8 ± 1.0 | 69.4 / 71.0 / 69.1: 69.8 ± 1.0 | 13.2 ± 1.1 | 11.4 ± 1.4 |
  | shared, 600 (for comparison) | 66.2 ± 2.7 | 63.0 ± 2.9 | 68.7 ± 2.8 | 13.3 ± 2.8 | 7.8 ± 1.0 |

  **1200 met:** on puzzles with Arithmetic 2.2 behind (factor 2 there, within the 4 points); on the rest 4.7 behind, as
  allowed (the shared network also learns from type's examples, factor above 2 there); overall 3.6 behind. Arithmetic
  exact is near the floor in both (8.6 against 7.8) and does not decide anything.
  **1800 met:** 69.8 ± 0.9 against 66.2 ± 2.7, so shared at 600 lies between separate at 1200 and at 1800: the factor
  is between 2 and 3 (about 2.5 read linearly between the two points). By kind of puzzle it is the counted one: with
  Arithmetic separate weights draw level at 2× and pass at 3× (+6.8), so about 2; without Arithmetic they are behind at
  2× and level at 3× (+1.1), so about 3. Size ↔ colour moves the separate models up by 0.7–2.7 points (71.8 / 72.2 /
  70.3). Sharing buys data, by the counted factor, and nothing else measurable.
- Runs: `submit_symmetry_ablation.sh` RUN=lrud_sep_200, irx_sep_1200, irx_sep_1800, SEED 1–3; epochs as at the shared
  model's size (300 for 200, 200 for 1200 and 1800), selection as always. Jobs 12075941–49 (2026-11-22/23); the 1800
  runs picked epochs 140, 200 and 200.

**The value symmetry in the value-axis model** (3×10, values 0–50, plus relation given; matched (exact)):

| training puzzles | shared across values (10.8k) | weights per value (335k) |
|---|---|---|
| 100 | **99.0** (97.3) | 38.3 (4.0) |
| 600 | **99.9** (99.9) | 92.7 (81.0) |
| 6000 | **100.0** (**100.0**) | 98.4 (97.4) |

**Transfer to an unseen layout** (trained and selected on six layouts without up-down, scored on up-down, 1000 unseen
puzzles; left-right is the mirror layout, which is trained). Matched %; chance 12.5:

| model | up-down, never seen | left-right, trained |
|---|---|---|
| facet | **99.1** | 99.3 |
| attribute GNN B | **99.5** | 99.8 |
| attribute GNN A | **99.9** | 99.9 |
| object GNN | 23.6 | 97.6 |
| ViT, width 224 | 14.0 | 98.1 |
| ViT, rows 1 ↔ 2 built in, width 224 | 13.7 | 99.2 |
| MLP | 13.3 | 86.6 |

Exact on up-down is 0 for every model, because the position bits of an unseen layout were never trained. The facet model's
type, size and colour on up-down are 99.9 / 98.4 / 99.3 / 94.3 exact by rule (Constant / Progression / Distribute Three /
Arithmetic). The torch models on the same score, with the occupancy given: GNN B 100.0 / 100.0 / 100.0 / 97.6, GNN A 100.0 /
100.0 / 100.0 / 98.5, object GNN 28.6 / 23.0 / 31.9 / 19.9, ViT 20.5 / 14.8 / 16.7 / 16.6, ViT rows built in 21.6 / 14.2 / 17.5 /
15.1, MLP 17.1 / 20.5 / 15.8 / 12.2.

**A rule on an attribute it was never seen on** (no puzzle with Progression on Size in training or selection, which leaves
28,067 training puzzles, about 4000 per layout, so the fair reference lies between 3000 and 6000). Exact % on size among the
2577 unseen components with Progression on Size:

| model | held out | with it, 3000 puzzles | with it, 6000 puzzles | size, other rules, held out |
|---|---|---|---|---|
| facet | **87.7** | 89.9 | 90.3 | 85.6 |
| facet, seeds 0–2 (2026-12-01) | **88.6 ± 1.0** | 89.1 ± 0.7 | 90.7 ± 0.8 | 85.3 ± 0.4 |
| attribute GNN B | **84.1** | 89.4 | 88.0 | 85.1 |
| attribute GNN B, seeds 0–2 (2026-12-02) | **84.7 ± 0.6** | 87.4 ± 1.8 | 86.3 ± 2.6 | 85.5 ± 0.7 |
| attribute GNN A | 42.3 | 85.9 | 84.2 | 84.6 |
| attribute GNN A, seeds 0–2 (2026-12-23) | **35.4 ± 8.5** (42.3 / 26.0 / 38.0) | 86.2 ± 0.4 | – | – |
| facet with attribute labels, seeds 0–2 (2026-12-23) | **61.8 ± 6.8** (65.5 / 53.9 / 65.9) | 88.9 ± 0.4 | – | 86.5 ± 0.3 |
| ViT, rows 1 ↔ 2 built in, width 224 | 23.6 | 65.3 | 86.9 | 73.9 |
| object GNN | 20.6 | 83.2 | 81.2 | 75.7 |
| MLP | 19.7 | 68.0 | 73.6 | 66.0 |
| ViT, width 224 | 18.5 | 48.9 | 88.3 | 65.0 |

GNN B's seeds 1 and 2 held out (jobs 12128968_40, 12128969_40) give 84.6 and 85.3, so its seed 0 was typical. With the
pair in training at 3000 puzzles its seeds give 89.4, 87.0 and 85.8 (seeds 1 and 2: jobs 12128977, 12128969_15), so
holding the pair out costs it 5.2, 2.5 and 0.4 points, 2.7 ± 2.4 over three seeds; seed 0 was its worst case, as it
was the facet model's. Against 6000 puzzles (seeds 1 and 2 scored per rule in job 12140725: 83.3 and 87.4; seed 0
88.0) it loses 1.6 ± 2.6 (84.7 ± 0.6 against 86.3 ± 2.6), the facet model 2.1. Over three seeds the two models lose
about the same, within their spread, and the facet model stays 3.9 points ahead held out. The facet model's seeds 1 and 2 (jobs 12122576 and
12122583) give 88.4 and 89.7 held out, its seeds 1 and 2 at 3000 puzzles 88.6 and 88.9, and at 6000 puzzles 91.6 and
90.1. Over three seeds it loses 0.5 ± 1.5 points against 3000 puzzles, not the 2.2 of seed 0, which is within the
seeds' spread, and 2.1 against 6000 (88.6 ± 1.0 against 90.7 ± 0.8).

Matched on the 2368 puzzles with that pair: facet 97.6 (seeds 0–2: 97.7 ± 0.1), GNN B 97.4 (seeds 0–2: 97.4 ± 0.3), GNN A 89.5, object GNN 67.5,
ViT rows built in 65.4, MLP 52.9, ViT 48.3. In seed 0 the facet model loses 2.2 points against 3000 puzzles and GNN B 5.3.
GNN A has the same sharing as B plus labels, and loses 43.6.
The matched references with the pair in training at 3000 puzzles, on the same 2368 puzzles (read from the runs'
`rule_eval.json` on 2026-12-22): GNN A 97.4 / 97.6 / 97.3, GNN B 98.0 / 97.4 / 97.3 (97.6 ± 0.4). So in matched GNN A
(one seed held out) loses 7.9 points, 97.4 to 89.5, and GNN B 0.2, 97.6 to 97.4; the 43.6 is exact size only.

**Rows 1 ↔ 2 built into the ViT** (the same ViT with the two rows given as a set; same-size comparison in the learning curves
above). Width 64: 79.1 → 89.4 at 6000 and 42.7 → 70.7 at 3000 (seed 0). Seeds 0 / 1 / 2 at 3000 (2026-11-22, jobs
12074391–92; seeds 1 and 2 rerun with the fixed schedule, jobs 12081328–29): without 42.7 / 53.0 / 49.0 (48.2 ± 5.2;
exact 5.0 ± 2.1), with 70.7 / 61.7 / 72.2 (68.2 ± 5.7; exact 20.6 ± 7.0); the gain is 28.0 / 8.6 / 23.2, +20.0 ± 10.1. Width 224: 93.4 → 92.1 and 45.8 → 62.0. Neither learns
at 300 or 1000. Rows built in do not help transfer: up-down stays at chance, 13.7.

**Weight sharing across patches in the ViT** (width 64): a separate filter per patch, 4,019k weights, gets 49.8 (9.2) at 6000
against 79.1 (37.6) with one filter, 335k; at 1000 both fail, 22.5 (0.3) and 19.2 (0.2).

**Why the ViT loses on grids** (width 224, one seed; matched % on 1000 unseen puzzles per layout; panel and patch sides in
pixels). The last three rows are the runs above, read by layout:

| trained on | puzzles | of them grid | panel, patch | 2×2 | 3×3 | in-out grid |
|---|---|---|---|---|---|---|
| grids only | 18,000 | 18,000 | 80, 16 | 37.6 | 28.3 | 43.0 |
| grids only, finer patches (3,861k) | 18,000 | 18,000 | 80, 8 | 34.1 | 32.9 | 47.3 |
| grids only, larger images (3,904k) | 18,000 | 18,000 | 160, 16 | 41.8 | 36.5 | 44.1 |
| all layouts | 21,000 | 9,000 | 80, 16 | 41.8 | 37.1 | 41.8 |
| all but up-down | 36,000 | 18,000 | 80, 16 | 82.7 | 73.4 | 73.8 |
| all layouts | 42,000 | 18,000 | 80, 16 | 93.0 | 81.8 | 81.1 |

Exact is at most 0.4 in the three grids-only runs. All three memorise: training loss ends at 0.0002–0.0004 while selection
ends at 35–42, with the best epochs at 54, 192 and 159. Finer images move a grid layout by −3.5 to +8.2 points at this
amount of data. The same
18,000 grid puzzles reach 73–83 once 18,000 single-object puzzles are added, and 9,000 grid puzzles with 12,000 others match
the grids-only runs. Finer images on a ViT that has learned the task (42,000 puzzles) were not tested.

**Wrong symmetries** (plan E4, 2026-11-08; facet model, I-RAVEN-X 3×3, values 0–10; jobs 11978039, 11978041–42, 11978387–88). A symmetry
the data does not have, built in exactly (max output difference 0 under its transformation with random weights).
Against the plain model (6000 puzzles: 99.2 (92.7), exact per rule 99.6 / 99.5 / 99.3 / 95.0). Exact per rule is
Constant / Progression / Distribute / Arithmetic.

| built in | kind | prediction | 6000 puzzles | 600 puzzles (600 epochs) |
|---|---|---|---|---|
| none (plain, named columns) | – | – | 99.2 (92.7); per rule 99.6 / 99.5 / 99.3 / 95.0 | 95.1 (82.2); per rule 99.6 / 99.3 / 89.2 / 76.2 |
| columns 1 ↔ 2 tied (`--columns tie12`) | out of support: the swap breaks Progression rows | no ceiling; at most a data cost | 98.6 (95.1); per rule 99.6 / 100.0 / 96.3 / 89.9 | 92.1 (79.2); per rule 99.6 / 99.5 / 94.7 / 62.4 |
| v ↔ 10 − v in the input (`--fold-values`) | conflicting: the reflected puzzle is valid with another answer | recorded before the runs: Constant / Progression / Distribute at most 54.4 / 56.0 / 55.0, Arithmetic no cap. **Wrong count, corrected 2026-12-23:** 60.0 / 74.1 / 54.5 / 68.6, so type 62.9, size and colour 64.3 (`analysis/fold_ceilings.py`) | 46.6 (13.4); per attribute 52 / 53 / 50 | 39.7 (14.0); per attribute 57 / 52 / 49 |

- **Out of support costs little at full data, more at 600 puzzles.** Tying columns 1 and 2 keeps 98.6 matched at 6000
  puzzles; Distribute and Arithmetic lose 3 and 5 points exact. No ceiling, as predicted. At 600 puzzles it costs 3 points
  matched (92.1 against 95.1), all of it on Arithmetic (62.4 against 76.2 exact), while Distribute gains (94.7 against 89.2):
  Distribute does not care about column order, Arithmetic's operands do.
- **Conflicting caps the model where the count says.** Folding v and 10 − v leaves 50–53% of attribute values exact (type,
  size, colour, all rules pooled), 10 to 14 points under the corrected ceilings (62.9 for type, 64.3 for size and colour). More
  data barely moves it (600 → 6000: 39.7 → 46.6 matched, 14.0 → 13.4 exact). Per attribute is the bench's decoding, which picks one side of
  the reflected pair. `facet_rule_eval.py`'s per-rule exact sums the thermometer bits instead, which lands between v and
  10 − v when the model hedges, so its per-rule numbers for these runs (Constant 17.9, Progression 36.3) understate and are
  left out.

## 8. Perception (ResNet-18 frontend, trained on RAVEN; I-RAVEN test)

| | panels exactly right | puzzles with all 16 right |
|---|---|---|
| center, L-R, U-D, in-out | 100.00 | 100.00 |
| 2×2 / 3×3 / in-out grid | 99.99 / 96.02 / 96.34 | 99.90 / 76.45 / 71.55 |
| overall | 98.91 | 92.56 |

**ViT slot recognizer** (`core/frontend/train_vit_recognizer.py`, width 64, 325,718 weights, trained on 2000 I-RAVEN
puzzles per layout, epoch 22 of 30 picked on val 0–299; jobs 11978381–83). The facet model reads its panels end to end below; the same recognizer trained on 300, 1000 and 3000 puzzles per layout is in "The learning curve end to end".

| | panels exactly right | puzzles with all 16 right |
|---|---|---|
| center, 2×2, L-R, U-D | 100.00 | – |
| 3×3 / in-out / in-out grid | 99.92 / 99.99 / 95.56 | – |
| overall, val 300–1299 | 99.35 | 95.69 |
| overall, test | 99.40 | 95.64 |

It reads the 3×3 grid far better than the ResNet-18 (99.92 against 96.02); its weak layout is the in-out grid.

**The facet model end to end** (`core/pynl/facet_e2e_eval.py`, job 12028100; checkpoint `experiments/facet_all_w32-64-128_hidden`,
val 300–1299, 7000 puzzles; the test split follows below). Context panels and candidates come from the recognizer.
Exact is against the true answer.

| input | matched | matched on the labels' candidates | exact | in-out grid | the other six layouts |
|---|---|---|---|---|---|
| XML labels | 97.31 | 97.31 | 69.09 | 97.8 | as recorded |
| recognizer, hard (argmax) | **97.13** | 97.23 | 68.79 | 96.5 | unchanged |
| recognizer, soft where unsure | 97.13 | 97.24 | 68.86 | 96.5 | unchanged |

- The labels pass reproduces the checkpoint's record exactly (6812 matched, 4836 exact), from the recognizer data's label
  array and in slot order, so the scorer and the slot conventions are right.
- Reading the panels costs 0.18 points, 13 puzzles of 7000, all in the in-out grid, the one layout the recognizer
  misreads. Where all 16 panels were read right the model matches 97.33; in the 302 puzzles with a misread panel, 92.72.
- Soft codes change nothing here: the recognizer is unsure of too few bits. Raw soft codes cannot be used at all: value 0
  is the all-zero thermometer code, the template has no biases, and `NORM` rescales any non-zero vector to full size, so
  1e-6 in place of 0 flips outputs by 1.0. The soft pass therefore keeps bits below 0.01 and above 0.99 exact.
- For comparison, the symbolic rules lose 2.0 points through the ResNet-18 (98.33 → 96.31, test), and the black-box ViT
  gets 93.4 (64.4) on these puzzles with 3,753k weights.

**Test split, one pass** (2026-11-14, job 12031767; test puzzles 0–1999 of every layout, 14,000 puzzles; the mapping was
fixed to hard on the unseen split first). This checkpoint's test pass is now spent: do not score it on test again.

| input | matched | exact | center | 2×2 | 3×3 | L-R | U-D | in-out | in-out grid |
|---|---|---|---|---|---|---|---|---|---|
| XML labels | **97.19** | 68.35 | 99.6 | 95.0 | 89.1 | 99.8 | 99.7 | 99.8 | 97.5 |
| recognizer, hard | **97.03** | 68.09 | 99.6 | 95.0 | 89.1 | 99.8 | 99.7 | 99.8 | 96.4 |

The test numbers sit 0.1 below the unseen validation ones (97.31 and 97.13), so weeks of looking at those puzzles did not
inflate them. End to end costs 0.16 points, again all in the in-out grid; in the 611 puzzles with a misread panel the
model still matches 92.64. The recognizer reads all 16 panels right in 95.64% of test puzzles. The baselines' test
passes are in §1 ("I-RAVEN test split, one pass per checkpoint"): ViT 93.10, GNN B 96.79.

**The learning curve end to end** (2026-11-23; jobs 12079339–48 and 12081009–11). The recognizer retrained from scratch on
the first N puzzles per layout, the same puzzles the facet checkpoint of the learning curves (§4, `facet_cmp_nN`) was trained
on; epochs 30·2000/N (200, 60, 20), the epoch picked on val 0–299 by panels right (178, 44, 18); for 3000 a larger
recognizer data set (`experiments/recognizer/data3000`). The facet model is then scored on its panels, hard mapping,
candidates perceived. Val 300–1299, 7000 puzzles; matched (exact):

| puzzles per layout | recognizer: panels right / puzzles with all 16 right | facet, XML labels | **facet, end to end** | ViT 64 / ViT 224 (§4) |
|---|---|---|---|---|
| 300 | 98.77 / 89.91 | 90.03 (53.34) | **89.84** (53.13) | 15.1 / 15.6 |
| 1000 | 99.24 / 94.51 | 94.13 (62.69) | **93.90** (62.43) | 19.2 / 18.6 |
| 3000 | 99.36 / 95.80 | 96.07 (66.04) | **95.77** (65.67) | 42.7 / 45.8 |
| 6000 (recognizer on 2000) | 99.35 / 95.69 | 97.31 (69.09) | **97.13** (68.79) | 79.1 / 93.4 |

- Reading the panels costs 0.19 to 0.30 points matched at every size, almost all of it in the in-out grid (87.6 → 86.5 at
  300, 93.5 → 91.9 at 1000, 97.0 → 94.9 at 3000); the other six layouts move by at most 0.2. In the puzzles with a misread
  panel the facet model still matches 77.6 (706 puzzles), 86.5 (384) and 89.5 (294).
- So the end-to-end pipeline at 300 puzzles per layout is 74 points above the ViT on the same puzzles, as with labels.
  The two do not see the same supervision: the recognizer learns from the labelled objects of all 16 panels of each
  training puzzle, the ViT only from the answer's index (its target is the facet code of the answer panel). The curve
  removes the labels at test time, not the labels' help in training; the control below gives a black-box reasoner the
  same labels.
- The labels pass reproduces each checkpoint's record exactly (6302 / 3734, 6589 / 4388, 6725 / 4623 of 7000). The first
  submission of these three scorings ran the labels pass only (`MODES=labels,hard` inside `sbatch --export`, whose commas
  split it); its files are kept in `experiments/e2e_curve_labels_only/`.

**The same labels with a black-box reasoner** (2026-11-24; job 12081101, `core/baselines/train_baseline.py --arch rec-tf`,
`jobs/baselines/submit_rec_tf.sh`). The control for supervision. The recognizer of the curve above, trained on the same
first N puzzles per layout (at 6000 the one trained on 2000), reads the eight context panels, and a plain transformer of
depth 6 over its 8 × 22 slot states generates the answer's facet code, on the baselines' task, splits and metrics. With
the recognizer frozen, the reasoner at width 64 has 309k trained weights (635k with the recognizer, against the facet
pipeline's 592k) and at width 224 3,661k. Fine-tuned: the recognizer trained along, with its label loss kept on the
context panels (`--aux 1`), width 64, all 635k weights trained. The ViT's recipe with the fixed cosine schedule
(conventions, "The schedule bug"), epochs 300·6000/N, the epoch picked on the selection puzzles; one seed.
Val 300–1299, 7000 puzzles; matched (exact):

| puzzles per layout | facet, end to end | recognizer + transformer 64 | recognizer + transformer 224 | the same, fine-tuned, 64 | ViT 64 / ViT 224 (old schedule) |
|---|---|---|---|---|---|
| 300 | **89.84** (53.13) | 18.94 (0.39) | 17.57 (0.33) | 20.41 (0.46) | 15.1 / 15.6 |
| 1000 | **93.90** (62.43) | 35.89 (1.79) | 32.47 (1.96) | 76.27 (33.41) | 19.2 / 18.6 |
| 3000 | **95.77** (65.67) | 87.60 (56.00) | 88.77 (60.63) | 90.01 (59.80) | 42.7 / 45.8 |
| 6000 | **97.13** (68.79) | 91.43 (59.06) | 95.11 (69.87) | – | 79.1 / 93.4 |

By layout at 6000 (center / 2×2 / 3×3 / L-R / U-D / in-out / in-out grid):

| | | | | | | | |
|---|---|---|---|---|---|---|---|
| facet, end to end | 99.3 | 95.5 | 89.8 | 99.5 | 99.7 | 99.6 | 96.5 |
| recognizer + transformer 224 | 99.8 | 91.7 | 78.9 | 99.7 | 99.5 | 99.8 | 96.4 |
| recognizer + transformer 64 | 99.2 | 80.4 | 75.7 | 99.5 | 98.8 | 99.6 | 86.8 |

- **With little data the labels are not what the facet model has over the ViT.** At 300 and 1000 puzzles the reasoner on
  the recognizer's slots stays near guessing (12.5), as the ViT does: 71 and 58 points below the facet model reading the
  same recognizer. Its training loss falls to 10⁻⁴ while selection stays at 20 and 36, so it memorises the training
  puzzles. The width does not matter there (17.6 and 32.5 at 224).
- **From 3000 puzzles the labels carry most of the ViT's gap.** At 3000 the reasoner is 45 points above the ViT at the
  same width (87.6 against 42.7) and 6 to 8 below the facet model. At 6000, with 14× the facet model's weights, it is 2.0
  below in matched (95.11 against 97.13; a proportion's standard error on 7000 puzzles is about 0.3) and level in exact
  (69.87 against 68.79). At width 64 it stays 5.7 below.
- **What remains at 6000 is the grids.** Level on the single-object layouts and on the in-out grid, 3.8 points below on
  2×2 and 10.9 on 3×3, the layouts with the most objects per panel.
- **Fine-tuning the recognizer** with its label loss kept helps at 1000 (76.3 against 35.9) and at 3000 a little (90.0
  against 87.6), not at 300 (20.4).
- So of the 74 points between the facet model end to end and the ViT at 300 puzzles, about 4 come with the labels and 71
  with the structure. At 6000 and width 224 the two are 1.7 and 2.0 points. The ViT runs of this curve predate the
  schedule bug, and their reruns with the fix reproduce them.

## 9. Weight counts

Learnable parameters, counted on 2026-10-31 from the saved checkpoints (`template_best.bin`, `model_best.pt`).
All 102 torch checkpoints agree with their `best.json`.

| model | I-RAVEN | 3×3, 0–10 | 3×10, 0–50 | 3×10, 0–100 | 3×10, 0–1000 |
|---|---|---|---|---|---|
| facet, named columns (60–80 or 150 epochs) | 266,528 | 266,528 | 1,410,632 | 1,425,082 | 1,685,182 |
| + copy links, per-panel gates (also shuffled control at 0–50) | 276,848 | 276,848 | 1,597,682 | 1,799,182 | 5,426,182 |
| + copy links, content gates | 271,668 | 271,668 | 1,436,332 | – | – |
| column roles | – | – | 288,328 | – | – |
| column roles + content gates | – | – | 314,028 | – | – |
| column roles, wide | – | – | 1,389,960 | – | – |
| column roles + content gates, wide | – | – | 1,447,660 | – | – |
| row fold | 282,912 | 282,912 | 304,712 | – | – |
| row fold + content gates | – | – | 330,412 | – | – |
| column roles, values as constants / with `plus` used by learned rules | – | – | 276,896 / 358,944 | – | – |
| value axis (I-RAVEN adds the slot block and the count) | 18,018 | 10,817 | 10,817 | same checkpoint | – |
| value axis, without plus | 17,826 | 10,689 | 10,689 | same checkpoint | – |
| value axis, plus used by learned rules | – | 15,841 | 15,841 | same checkpoint | – |
| value axis, plus used by learned rules, the state also along next | – | 20,961 | 20,961 | same checkpoint | – |
| value axis, weights per value | – | – | 335,475 | – | – |
| symbolic template, rules / primitives | 41 / 94 | – | – | – | – |
| MLP | 264,061 | 267,037 | 1,596,930 | 1,802,348 | 5,383,288 |
| MLP, regularized (adds LayerNorm) | 264,343 | 265,813 | 1,598,766 | 1,803,482 | 5,383,642 |
| object GNN, plain and regularized | 264,898 | 265,454 | 1,593,366 | 1,798,274 | 5,430,102 |
| attribute GNN A | 266,252 | – | 1,595,743 | – | – |
| attribute GNN B | 267,008 | – | 1,599,256 | – | – |
| MLP 4× / 16× / 64× | 1,065,247 / 4,265,311 / 17,062,612 | – | 6,392,322 / 25,555,878 / 102,255,930 | – | – |
| MLP, regularized 4× / 16× | 1,066,333 / 4,261,042 | – | 6,389,662 / 25,556,476 | – | – |
| object GNN 4× / 16× / 64× (regularized: 4×, 16×) | 1,062,942 / 4,257,502 / 17,069,122 | – | 6,387,276 / 25,567,296 / 102,226,074 | – | – |
| ViT, width 64 / width 224 | 335,038 / 3,752,958 | 335,038 / 3,752,958 | 428,190 / 4,078,590 | – | – |
| ViT, rows 1 ↔ 2 built in, width 64 / width 224 | 322,558 / 3,709,278 | – / 3,709,278 | – / 3,918,878 | – | – |
| ViT, width 64, a separate filter per patch | 4,019,390 | – | – | – | – |
| CNN / CNN 16× | 286,282 / 4,269,548 | – | – | – | – |

**Compute cost** (peak memory from SLURM's MaxRSS, CPU nodes, one run each; 2026-11-08). PyNeuraLogic grounds every
puzzle into its own network and keeps it in the JVM, so memory grows with the number of puzzles, the code length and
the value range. This is a real cost of the approach: the torch baselines of the same size train on one GPU in a few
GB.

| run | job | memory requested / peak | time |
|---|---|---|---|
| facet + copy links, I-RAVEN-X 3×10, values 0–1000 (5,426k weights) | 11904250 | 420 GB / **344 GB** (an earlier try died at 180 GB while grounding) | 16.3 h |
| facet + content gates, I-RAVEN, all seven layouts | 11932572 | 420 GB / 327 GB | 15.0 h |
| row fold, 3×10, values 0–50 | 11914473 | 160 GB / 71 GB | 5.0 h |
| value axis, `plus` used by learned rules, also along `next`, 3×10 | 11962270 | 180 GB / 161 GB | 6.8 h |
| value axis, `plus` used by learned rules, 3×10 | 11962269 | 120 GB / 104 GB | 3.0 h |
| column roles, values as constants, 3×10, 6000 puzzles, 60 epochs (3 seeds) | 12112964, -66, -68 | 240 GB / 225 GB (the JVM's 220 GB heap) | 17.3–17.7 h, grounding 1 h |
| the same with `plus` | 12112963, -65, -67 | 240 GB / 225 GB (the same heap) | 25.6–30.4 h: grounding 2.2–3.9 h, 60 epochs 22.8–25.9 h |

- Grounding alone took 30–45 minutes on the largest runs; `plus` derived from the zero and `next` (`--peano`) grounds
  22× slower on 3×10 than the table.
- A grounded wide column-roles puzzle takes up to 12 MB, so 100,000 puzzles do not fit a node and
  `core/pynl/facet_stream.py` grounds them in chunks, again every epoch.
- Updates are one puzzle at a time (no batching in native PyNeuraLogic training), so an epoch costs about as many
  steps as there are puzzles.

## 10. What the models do inside

**Are the rules readable from the facet model's row relation?** Unseen I-RAVEN puzzles, 200 per layout. A linear
classifier predicts an attribute's rule from `rel(Rw, C, A)`, the mean over rows 1 and 2, fitted on half of the puzzles
and scored on the other half (`analysis/facet_rel_vectors.py`, `analysis/facet_rel_analysis.py`). Untrained: the same template at
its random initial weights, one draw. Raw input: the thermometer codes of the six panels. AMI: k-means against the rules,
no labels used.

| layouts | trained | untrained | raw input | commonest rule | AMI trained / untrained |
|---|---|---|---|---|---|
| single-object | 95.6 | **94.0** | 54.4 | 31.6 | 0.182 / 0.159 |
| grids | **93.7** | 79.5 | 54.4 | 37.9 | 0.186 / 0.095 |

Per attribute, trained / untrained: single-object type 100.0 / 100.0, size 96.3 / 94.0, colour 94.0 / 88.3; grids type
99.8 / 88.5, size 95.8 / 80.5, colour 87.8 / 68.8.

**A trained model's answers when the picture moves** (`analysis/vit_translation.py`, matched on unseen puzzles; the
training images are never shifted):

| model | 0 px | 1 px | 2 px | 4 px | 8 px | 16 px | 32 px |
|---|---|---|---|---|---|---|---|
| ViT, width 224 | 93.4 | 43.3 | 37.8 | 31.8 | 23.5 | 21.8 | 20.2 |
| ViT, width 64 | 79.1 | 35.0 | 32.1 | 27.2 | 21.1 | 19.7 | 14.9 |
| CNN, 16× | 50.5 | 46.6 | 42.4 | 33.4 | 26.4 | 32.8 | 21.8 |
| CNN | 39.4 | 34.8 | 33.0 | 26.0 | 21.9 | 23.8 | 18.8 |

Neither is invariant. The CNN loses less at 1 px, 8–12% against the ViT's 54–56%, but it starts far lower, and it differs from
the ViT in more than filters, so this table does not say how much of that is translation.

## 11. Rule twins: is the missing symmetry what makes Arithmetic hard?

I-RAVEN-X rows of 3, values 0–50, with Arithmetic swapped for a test rule (`data_prep/rule_twins.py`). Design, refutation tests and
limits: `docs/ARITHMETIC.md`. Exact % on the test rule at 100 / 600 / 6000 puzzles, on unseen puzzles, epoch picked by exact
on the selection puzzles. No model is given `plus`. For the facet rows, that epoch was picked with the old exact scorer
(notes on the main table), which counted 2.4–3.7% of these puzzles wrong even when perfect; the per-rule exacts here
are unaffected, the epoch choice may not be.

| model | weights | sum | midpoint | mirror | lookup |
|---|---|---|---|---|---|
| shared, shift-equivariant | 14,785 | 4.7 / 6.9 / 7.1 | 57.4 / 89.3 / 92.7 | 45.3 / 78.3 / 88.1 | 35.9 / 74.3 / 77.7 |
| per value | 459,635 | 4.9 / 19.3 / 69.8 | 5.7 / 17.8 / 75.2 | 4.6 / 15.7 / 63.2 | 53.0 / 97.5 / 97.5 |
| facet (600 / 6000) | 278,088 | 31.2 / 65.5 | 24.0 / 76.6 | 14.7 / 41.9 | 60.3 / 97.1 |
| MLP, mean of 2 seeds | 277,828 | 2.7 / 3.0 / 26.4 | 4.8 / 5.9 / 21.7 | 2.9 / 2.9 / 10.2 | 2.8 / 5.6 / 17.7 |
| memorising answered rows | – | 4.7 / 24.1 / 90.7 | 5.0 / 21.6 / 90.5 | 4.0 / 19.7 / 91.7 | 65.3 / 100 / 100 |
| shared + `plus` used by learned rules (jobs 11974990–93; 100 / 600) | 19,937 | **97.6 / 99.8** | 70.5 / 91.5 | – | – |

**Three seeds** (2026-11-14, jobs 12034883–12034918, `analysis/twins_seeds.py`; per seed in `docs/ARITHMETIC.md`,
"Three seeds"). Mean ± sd of seeds 1–3, exact % on the test rule on unseen puzzles. One rule for every cell, fixed
before the runs: the epoch with the highest whole-puzzle exact on the selection puzzles.

| model | sum, 100 puzzles | sum, 600 | midpoint, 100 | midpoint, 600 |
|---|---|---|---|---|
| shared, shift-equivariant | 4.5 ± 2.3 | 6.2 ± 0.8 | 60.3 ± 2.7 | 91.0 ± 3.4 |
| per value | 4.8 ± 0.6 | 19.4 ± 1.1 | 5.0 ± 0.5 | 18.0 ± 0.9 |
| shared + `plus` used by learned rules | 98.2 ± 0.8 | 99.7 ± 0.4 | 63.9 ± 3.9 | 91.7 ± 1.8 |

- The single runs above lie inside the seeds' range or within 0.2 points of it, except `plus` on midpoint at 100
  puzzles (70.5 against 59.4–66.1). So `plus` does not help midpoint: 63.9 ± 3.9 against 60.3 ± 2.7.
- The `plus` cells on sum above (97.6 / 99.8) were picked by exact on the test rule; under the rule here that run
  gives 98.2 / 99.2.
- Sum on the shared model is under its ceiling of 7.9 in all six seeded cells (1.8 to 7.1).
- Midpoint rows whose first step no training question had, shared model at 100 puzzles: 0 of 101 right at each seed,
  against 71.5 / 77.5 / 77.2% of the 404 others, from the checkpoints in this table (job 12034926).
- The 6000-puzzle column, mirror, lookup and the facet rows remain one run each.

**The scaling kernel** (2026-11-15, jobs 12039041–12039065; `docs/ARITHMETIC.md`, "The scaling kernel"). The shared model
with every row read in its own unit: its first step (*scaled*, `--scale step`, equivariant to v → kv + s on the ring of
101 values) or the largest power of two in its first step (*doubled*, `--scale pow2`, equivariant to doubling). 14,785
weights each; both symmetries exact with random weights on 100 puzzles (job 12039067). Same selection rule, seeds 1–3,
exact % on the test rule on unseen puzzles:

| model | sum, 100 puzzles | sum, 600 | midpoint, 100 | midpoint, 600 |
|---|---|---|---|---|
| shared (shift only) | 4.5 ± 2.3 | 6.2 ± 0.8 | 60.3 ± 2.7 | 91.0 ± 3.4 |
| doubled | 3.6 ± 0.2 | 4.1 ± 0.3 | 49.9 ± 5.3 | 67.5 ± 2.0 |
| scaled, seeds 1 / 2 / 3 | 3.2 / 0.8 / 2.0 | 3.4 / 1.0 / 3.4 | 19.0 / 100.0 / 21.0 | 29.5 / 100.0 / 20.2 |

Unseen midpoint rows right, seeds 1 / 2 / 3 (`analysis/twins_seeds.py --dumps experiments/twins_eval`):

| rows | shared | doubled | scaled |
|---|---|---|---|
| 100 puzzles: first step new, its odd part seen (72) | 0 / 0 / 0 | 50 / 43 / 39 | 18 / 72 / 19 |
| 100 puzzles: first step and odd part new (29) | 0 / 0 / 0 | 0 / 0 / 0 | 4 / 29 / 4 |
| 600 puzzles: rows that start like a Progression row in the model's unit | 0 / 0 / 0 of 33 | 1 / 11 / 1 of 152 | 149 / 505 / 102 of 505 |
| 600 puzzles: the other rows | 440 / 470 / 469 of 472 | 330 / 340 / 340 of 353 | none |

- The split of the rows with a new first step was predicted by counting before the runs (72 answerable, 29 not, for
  the doubled model; all 101 for the scaled one) and held at every seed.
- Not predicted: a midpoint row whose first step is one unit has the first two panels of a Progression row, and the
  network continues it as a Progression (it generates 2b − a on 139 to 150 of the doubled model's 152 such rows, and on
  all 33 of the shared model's). The scaled model merges every row; one seed of three tells the rules apart by the
  complete rows and is then right on all 505 rows from 100 puzzles.
- Sum: doubled under its ceiling of 7.2; scaled at most 3.4, which is the 17 unseen rows with b = 2a, where continuing a row by its first step is right (the most one multiple can reach on these rows).

**The rule gate** (2026-11-16, jobs 12043421–32; `docs/ARITHMETIC.md`, "The rule gate"). Why does the scaled model learn
midpoint at one seed of three? Tested first: the answer layer. `--gate` multiplies the question row's kernel features
by a sigmoid of the rule descriptor, feature by feature (15,841 weights, 1,056 more; the symmetries stay exact with
random weights, job 12043433). Predicted before the runs: scaled with the gate at 100 at every seed; shared with the
gate right on its 33 rows with first step ±2 at 600 puzzles. Exact % on midpoint, unseen puzzles, seeds 1 / 2 / 3:

| model | 100 puzzles | 600 puzzles | the 33 rows with first step ±2, 600 puzzles |
|---|---|---|---|
| shared | 57.2 / 62.0 / 61.8 | 87.1 / 93.1 / 92.9 | 0 / 0 / 0 |
| shared with the gate | 72.5 / 65.7 / 61.6 | 90.3 / 88.1 / 92.5 | 0 / 0 / 0 |
| scaled | 19.0 / 100.0 / 21.0 | 29.5 / 100.0 / 20.2 | |
| scaled with the gate | 23.2 / 20.2 / 24.0 | 20.2 / 20.2 / 30.5 | |

Both predictions failed. Measured next on the saved checkpoints (`analysis/twins_probe.py`, job 12043845, 30 unseen
puzzles): the row descriptor `rd` of the first row, for attributes under midpoint against attributes under Progression,
largest difference per feature (features in −1..1).

| runs | midpoint, exact % | `rd`: midpoint row against Progression row |
|---|---|---|
| scaled, seed 2 (100 and 600 puzzles) | 100.0, 100.0 | 1.5, 1.4 |
| scaled, seeds 1 and 3 (4 runs) | 19.0 to 29.5 | 5e-11 to 7e-05 |
| scaled with the gate (6 runs) | 20.2 to 30.5 | 1e-14 to 2e-05 |
| shared (6 runs) | 57.2 to 93.1, none of the 33 rows | 6e-14 to 1e-05 |
| shared with the gate (6 runs) | 61.6 to 92.5, none of the 33 rows | 1e-13 to 2e-07 |

- In the 22 runs that fail, the row descriptor is one vector for every row, so the complete rows cannot tell the model
  the rule. In the two runs that learn midpoint it separates the rules.
- What the failed scaled runs use instead: at 600 puzzles they are right on 101 to 107 of the 108 midpoint rows whose
  question row shares a value with a complete row, and on 0 to 47 of the 397 others (seeds 1 and 3 without the gate,
  all three with it; `analysis/twins_seeds.py --dumps`, third split).
- Run on 2026-11-17: a row descriptor that reads a pair's step directly ("The row descriptor reads the steps" below).

**Learners that know only a symmetry** (`analysis/rule_orbits.py`, no network; fit by majority vote per orbit on the
training question rows, rule told; `docs/ARITHMETIC.md`, "Sum and midpoint compared"). Exact % at 100 / 600 / 6000
puzzles, and with unlimited data:

| built-in move | sum | midpoint | mirror |
|---|---|---|---|
| none (memorising) | 4.7 / 24.1 / 90.7; 100 | 5.0 / 21.6 / 90.5; 100 | 4.0 / 19.7 / 91.7; 100 |
| every panel +s (the convolution's) | 3.6 / 6.3 / 7.3; 6.9 | 80.0 / 99.8 / 100; 100 | 70.8 / 98.0 / 100; 100 |
| one operand with the answer (addition's) | 100 / 100 / 100; 100 | 3.4 / 2.2 / 2.2; 2.2 | 0.8 / 1.0 / 1.2; 2.0 |
| every panel +s and ×2 (the doubled model's) | 3.0 / 5.1 / 6.1; 6.3 | 94.3 / 99.8 / 100; 100 | 88.9 / 100 / 100; 100 |
| every panel +s and ×k (the scaled model's) | 1.0 / 0.6 / 2.0; 2.0 | 100 / 100 / 100; 100 | 100 / 100 / 100; 100 |

**Two checks without training** (2026-11-17; `docs/ARITHMETIC.md`, same heading). Unseen midpoint rows right by how
many training question rows fall in the row's orbit (first step for shared, pair for per value), three seeds pooled
(`analysis/twins_seeds.py --dumps`):

| training rows in the orbit | 0 | 1 | 2 | 3–4 | 5–8 | 9+ |
|---|---|---|---|---|---|---|
| shared, 100 puzzles | 0 of 303 | 422 of 573 (74%) | 286 of 417 (69%) | 172 of 186 (92%) | 34 of 36 | – |
| shared, 600 puzzles | 0 of 3 | 71 of 72 (99%) | 2 of 3 | 89 of 90 (99%) | 696 of 768 (91%) | 521 of 579 (90%) |
| per value, 100 puzzles | 11 of 1,440 (1%) | 65 of 75 (87%) | – | – | – | – |
| per value, 600 puzzles | 22 of 1,188 (2%) | 200 of 270 (74%) | 45 of 51 (88%) | 6 of 6 | – | – |

With no training row in the orbit a model is at chance or below; one row is enough for most of an orbit. At 600 puzzles
99 of the 133 wrong rows are the rows with first step ±2, which sit in the last two bins.

A fit with no training, c = p·a + q·b on the puzzle's two complete rows (`analysis/twins_linear_fit.py`), exact % on
the unseen puzzles: sum 99.6, midpoint 99.8, mirror 99.8, lookup 1.7; Progression 98.6 to 99.3, Constant 100,
Distribute Three 0. A reference with values read as numbers and the linear form given; it is not ranked against the
learned models.

**The counts behind the proofs** (2026-11-17; `analysis/pricing_checks.py`, nothing trained; `docs/ARITHMETIC.md`,
same heading; proofs in `docs/thesis/ch3_pricing_proofs.md`). Midpoint, share of unseen rows whose orbit the training
rows reach: expected from the table alone / reached by the counting learner.

| built in | orbits | 100 puzzles | 600 | 6,000 | rows for 90% |
|---|---|---|---|---|---|
| nothing (one answer per pair) | 1,250 | 4.5 / 5.0 | 22.0 / 21.6 | 91.2 / 90.5 | 2,878 |
| every panel +s | 50 | 74.8 / 80.0 | 98.7 / 99.8 | 100 / 100 | 107 |
| +s and ×2 | 26 | 90.5 / 94.3 | 99.3 / 99.8 | 100 / 100 | 55 |
| +s and ×k | 1 | 100 / 100 | 100 / 100 | 100 / 100 | 1 |

A function of the whole puzzle built from differences only, c₃ = b₃ + (c₁ − b₁) + (a₃ − a₁), is right on 507 of 507
unseen sum rows: the 7.9% ceiling belongs to learners that answer from the question row, not to the puzzle-wide shift.
The shared model is 7.1 or less on sum at every picked epoch; over all 172 evaluated epochs of its nine runs, 8 are
above 7.9 (9.7 at the most), and 507 rows fix the rate only to 1.2 points.

**The row descriptor reads the steps** (2026-11-17, jobs 12049211–46, probe 12049249; `value_axis.py --steps`;
`docs/ARITHMETIC.md`, same heading; predictions written before the runs). The row descriptor also reads each
neighbouring pair's step directly, 2,048 more weights (16,833), the same symmetries. Exact % on midpoint, unseen
puzzles, seeds 1 / 2 / 3:

| model | 100 puzzles | 600 puzzles |
|---|---|---|
| shared | 57.2 / 62.0 / 61.8 (60.3 ± 2.7) | 87.1 / 93.1 / 92.9 (91.0 ± 3.4) |
| shared with the steps | 54.9 / 63.4 / 61.4 (59.9 ± 4.5) | **96.0 / 99.4 / 99.4** (98.3 ± 1.9) |
| doubled | 55.6 / 48.7 / 45.3 (49.9 ± 5.3) | 65.5 / 69.5 / 67.5 (67.5 ± 2.0) |
| doubled with the steps | **90.1 / 91.3 / 86.1** (89.2 ± 2.7) | **99.4 / 99.0 / 99.2** (99.2 ± 0.2) |
| scaled | 19.0 / 100.0 / 21.0 | 29.5 / 100.0 / 20.2 |
| scaled with the steps | **100.0 / 100.0 / 100.0** | **100.0 / 100.0 / 100.0** |
| counting learners: shared, doubled, scaled | 80.0, 94.3, 100 | 99.8, 99.8, 100 |

| rows right with the steps, seeds 1 / 2 / 3 | shared | doubled | scaled |
|---|---|---|---|
| 100 puzzles: new first step, odd part seen (72) | 0 / 1 / 0 | 64 / 69 / 67 | 72 / 72 / 72 |
| 100 puzzles: new first step, new odd part (29) | 0 / 0 / 0 | 0 / 0 / 0 | 29 / 29 / 29 |
| 100 puzzles: rows that begin like a Progression row | 17 / 27 / 19 of 33 | 152 / 149 / 147 of 152 | 505 / 505 / 505 of 505 |
| 600 puzzles: rows that begin like a Progression row | 33 / 33 / 33 of 33 | 152 / 151 / 152 of 152 | 505 / 505 / 505 of 505 |

- Six predictions met, one missed by one row (the shared model is right on 1 of 303 rows with a first step it never
  saw, the rate of guessing).
- The probe: in all 18 runs the row descriptor of a midpoint row differs from a Progression row's by 0.87 to 2.0 per
  feature; it was below 0.0001 in 22 of the 24 runs without the steps.
- The accuracy lost with the scaling kernel was the row descriptor's, not the symmetry's.

**Sum with the steps** (2026-11-22, jobs 12074371–88; prediction written before the runs: each model stays at its
ceiling, because the steps are read inside a row and nothing measures from the question row to row 1):

| sum, exact %, seeds 1 / 2 / 3 | 100 puzzles | 600 puzzles | ceiling |
|---|---|---|---|
| shared with the steps | 4.9 / 2.0 / 5.1 (4.0 ± 1.8) | 8.1 / 6.7 / 8.1 (7.6 ± 0.8) | 7.9 |
| doubled with the steps | 4.3 / 3.0 / 3.0 (3.4 ± 0.8) | 5.9 / 4.5 / 5.1 (5.2 ± 0.7) | 7.2 |
| scaled with the steps | 1.4 / 1.2 / 1.0 (1.2 ± 0.2) | 2.4 / 1.0 / 1.6 (1.6 ± 0.7) | 1.4 |
| the same without the steps: shared, doubled, scaled | 4.5, 3.6, 2.0 | 6.2, 4.1, 2.6 | |

- Met: every mean is at or under its ceiling within sampling error (507 rows: ±1.2 points near 7.9, ±0.5 near 1.4).
  The steps move sum by 0.2 to 1.4 points.

## 12. Arithmetic-only training (does it grok?): a diagnostic, not a benchmark result

I-RAVEN-X 3×10, values 0–50, every attribute Arithmetic (`data_prep/arith_big_data.py`); 300 selection and 1000 unseen puzzles of
the same kind. Arithmetic exact %, type, size and colour pooled. Details: `docs/ARITHMETIC.md`, "Does it grok?".
The rule is known in training and test, so these rows say whether a model can learn the sum, not how it does on Arithmetic
in the benchmark: compare models on Arithmetic only on the mixed-rule puzzles (§1, §5).

| model | weights | weight decay | train / unseen |
|---|---|---|---|
| column roles, wide | 1,390k | 0.1, decoupled, per puzzle | 51.6 / 52.4 at 40,000 puzzles, 38.7 / 38.8 at 120,000; cancelled |
| attribute GNN B, 16×, no dropout | 25.6M | 0.1, constant learning rate | 99.2 / 99.3 (epoch 45) |
| attribute GNN B, 16×, first 1000 / 3000 / 10000 puzzles | 25.6M | 1, β2 0.98 | best 51.6 / 46.3, 19.0 / 20.1, 26.5 / 27.1; loss rising by 12,000 steps, cancelled |
| attribute GNN B, 16×, first 1000 puzzles | 25.6M | 0 / 0.1 | 99.8 / **98.3**, 99.7 / 97.0 (by 16,000 steps) |
| attribute GNN B, 16×, first 3000 puzzles | 25.6M | 0.1 | 99.1 / **99.0** (12,000 steps) |
| attribute GNN B, 16×, first 100 puzzles | 25.6M | 0 / 0.1 | 100 / 6.4, 100 / 10.4 (300,000 steps) |
| attribute GNN B, 16×, first 300 puzzles | 25.6M | 0.1 | 100 / 61.7 at 16,000 steps, then down to 24–30 by 300,000 |
| row fold, first 1000 puzzles, no decay (job 11974980) | 305k | 0 | best 90.7 / **63.4** (epoch 110), then train 98 / unseen 48 by 400,000 updates |
| row fold, first 1000 puzzles (jobs 11974981–82) | 305k | 1, decoupled, every 100 puzzles; ×1 / ×3 initial weights | best 25.7 / 24.6, 23.9 / 24.5: train never fits |
| row fold, first 300 puzzles (job 11974983) | 305k | 1 | best 31.7 / 29.0: train never fits |
| row fold, first 1000 puzzles (jobs 11978016–17) | 305k | 0.03 / 0.01 | best 86.1 / **65.7** (epoch 125), 81.1 / 58.7 (epoch 95); over the last 100 epochs train 86 / unseen 43 and 97 / 46: memorised, no grokking in 600,000 updates |
| attribute GNN B, **1×**, first 1000 puzzles (job 11978018) | 1.6M | 0 | 100 / **98.0** (epoch 1750 of 2500, picked on selection; 98.6 / 97.5 / 98.0 per attribute, 99.5 matched) |

For comparison on the benchmark, **mixed rules**: attribute GNN B at 1× gets 22.7 on Arithmetic (§5) with dropout 0.3 and decay 0.5;
with the recipe above instead (no dropout, no decay, constant learning rate 1e-3, 40,000 steps; seeds 0 and 1, jobs
11978453–54) it gets **45.1 / 54.0** at the epoch picked by matched on selection (132 / 176 of 425), and 50.6 / 49.2 at the
last epoch. Whole puzzles: 97.9 (45.5) / 98.2 (56.5) picked, 99.2 (63.9) / 99.3 (61.5) at the end; per rule at the end
Constant 100 / 99.8, Progression 100 / 99.7, Distribute 82.1 / 79.0. So the 22.7 was the regularisation, not the mixing of
rules, and this is the best Arithmetic of any model that has to learn the sum on 3×10 (column roles: 40.5). **The
regularized recipe of §1 and §5 was chosen on I-RAVEN and holds the torch baselines back on 3×10; GNN A, the object GNN and
the MLP have not been rerun without it, and the facet models saw 60–150 epochs against these 425.** Until that is done, the
3×10 comparisons between the facet family and the torch baselines are not like for like.

## 13. Plus and minus apart

Column roles (288k weights) on the I-RAVEN-X 3×10 puzzles whose Arithmetic uses one operator (`data_prep/arith_op_data.py`),
against the two-operator checkpoint on the same unseen puzzles. Exact value on Arithmetic, epoch picked by matched; one seed.
Details: `docs/ARITHMETIC.md`, "Plus and minus apart".

| trained on | puzzles | plus (751 unseen) | minus (769 unseen) |
|---|---|---|---|
| both operators | 6000 | **49.5** | 29.8 |
| plus only | 4622 | 35.0 | – |
| minus only | 4588 | – | **34.2** |

## 14. The test pass of Chapters 5–7 (2026-11-23)

Every final checkpoint behind an I-RAVEN-X, twins or components number in Chapters 5–7, scored once on puzzles no run had
touched, after an external review asked for it: I-RAVEN-X and the rule twins on puzzles 8000–9999 of the training file
(2000 puzzles), the components ablation on the I-RAVEN test split 0–1999 of left-right and up-down (4000 puzzles). 187
checkpoints; each now has `<ckpt>/test.json`, and its test pass is spent. Jobs 12079359–73, 12079484–95 and, with a
200 GB heap for the value-axis kernels that ran out of 48 GB, 12079823–36 (`jobs/pynl/submit_test_pass.sh`; summary
`analysis/test_pass_summary.py`, which prints `best.json` beside `test.json`).

- *Unseen* below is the cell as reported in the sections above. `best.json` still holds the old exact for facet runs on
  I-RAVEN-X before 2026-11-08 and value-axis runs before 2026-10-31 (notes on the main table), so its exact can sit up to
  4.4 points under these cells; the test pass uses the fixed scorers.
- The rule mix is the same in both ranges (I-RAVEN-X 3×10: Arithmetic on 16.9% of attributes in each). On the sum twin
  43.8% of test puzzles have the twin rule against 45.3% of unseen ones, and those puzzles are almost never exact, which
  is why whole-puzzle exact on sum runs 1.5–2.4 points higher on test while matched does not move.

**Chapter 6, one symmetry removed** (matched (exact); mean ± sd of 3 seeds where three runs are listed above, else one run):

| data, puzzles | arm | unseen | test |
|---|---|---|---|
| components, 100 | shared, symmetric | 88.0 ± 1.9 (42.4 ± 3.0) | 88.4 ± 1.3 (40.6 ± 3.2) |
| | labels | 89.5 ± 2.1 (44.6 ± 3.2) | 88.9 ± 1.8 (42.1 ± 2.3) |
| | separate, same widths (one run) | 75.6 (22.2) | 75.2 (21.4) |
| | separate, matched count | 73.8 ± 1.4 (19.4 ± 1.4) | 72.9 ± 1.0 (19.1 ± 1.0) |
| | gain over matched count, per seed | +14.2 ± 1.9 | **+15.5 ± 0.9** |
| components, 200 | separate, same widths (the data factor) | 88.1 ± 0.2 (42.2 ± 2.7) | **88.3 ± 0.6** (41.1 ± 1.8) |
| components, 1000 | shared / labels / separate / matched count | 99.3 / 99.6 / 97.9 / 98.5 | 99.7 / 99.6 / 98.5 / 98.4 |
| components, 6000 | shared / labels / separate / matched count | 99.9 / 99.8 / 100.0 / 100.0 | 99.7 / 99.8 / 99.7 / 99.9 |
| attributes 3×10, 600 | shared, symmetric | 66.2 ± 2.7 (13.3 ± 2.8) | 68.3 ± 2.9 (13.2 ± 1.7) |
| | labels | 64.8 ± 2.1 (13.8 ± 0.3) | 67.0 ± 1.8 (13.7 ± 0.2) |
| | separate, same widths (one run) | 52.5 (4.1) | 54.5 (4.2) |
| | separate, matched count | 52.7 ± 0.7 (3.6 ± 0.0) | 55.4 ± 0.8 (3.7 ± 0.5) |
| | gain over matched count, per seed | +13.5 ± 2.1 | **+12.9 ± 3.6** |
| attributes, 1200 | separate, same widths | 62.6 ± 0.6 (9.3 ± 0.9) | 65.0 ± 0.1 (8.6 ± 0.6) |
| attributes, 1800 | separate, same widths | 69.8 ± 0.9 (13.2 ± 1.1) | 72.3 ± 1.0 (12.7 ± 0.7) |
| attributes, 6000 | shared, symmetric | 94.2 ± 0.2 (27.6 ± 2.0) | 94.3 ± 0.5 (28.6 ± 1.5) |
| | labels (one run) | 93.9 (28.6) | 94.0 (30.1) |
| | separate, same widths (one run) | 90.5 (17.8) | 90.7 (18.8) |
| | separate, matched count | 87.9 ± 1.6 (15.4 ± 2.7) | 89.2 ± 0.8 (17.2 ± 3.0) |
| | gain over matched count, per seed | +6.3 ± 1.7 | **+5.2 ± 1.3** |

- **The counted data factor holds on test.** Components: separate weights at 200 puzzles 88.3 ± 0.6 against shared at
  100 88.4 ± 1.3, a factor of 2 to a tenth of a point again. Attributes: shared at 600 (68.3) lies between separate at
  1200 (65.0) and 1800 (72.3), about 2.5 read linearly, as on unseen (2.5). By kind of puzzle (888 test puzzles with
  Arithmetic, 1112 without): with Arithmetic separate weights are 1.6 behind at 2× (62.2 ± 0.6 against 63.8 ± 3.7) and
  7.7 ahead at 3× (71.5 ± 2.3), so about 2; without, 4.6 behind at 2× (67.3 ± 0.4 against 71.9 ± 2.2) and 1.1 ahead at 3×
  (73.0 ± 0.3), so about 3. The same reading as on unseen, to within a point.
- On attributes at 600–1800 puzzles every arm sits 2.0–2.7 points higher on test than on unseen, and at 6000 0.1–1.3
  higher, all arms alike, so the gains move by less than their spread. Labels against the symmetry: +0.5 ± 0.7 on components, −1.3 ± 2.2 on attributes.

**Chapter 5, facet models on I-RAVEN-X** (one run unless noted):

| model | unseen | test |
|---|---|---|
| named columns, 3×3, 0–10 | 99.2 (97.0) | 99.6 (97.7) |
| named columns, 3×10, 0–50, 3 seeds | 87.4 ± 1.8 (18.4 ± 3.0) | 87.1 ± 2.0 (18.6 ± 1.9) |
| copy links, per-panel gates, 3×10 0–50 / 0–100 / 0–1000 | 97.8 (60.6) / 96.2 (30.8) / 94.3 (15.0) | 96.5 (61.5) / 97.0 (31.6) / 95.4 (16.6) |
| copy links, content gates, 3×10 | 94.9 (52.3) | 95.8 (51.5) |
| copy links, per-panel gates, 3×10 0–50, 3 seeds (seeds 1–2: 2026-12-01, job 12125590) | 97.7 ± 0.6 (56.2 ± 4.9) | 96.7 ± 0.5 (56.4 ± 5.8) |
| copy links, content gates, 3×10, 3 seeds | 93.7 ± 1.3 (44.1 ± 7.3) | 93.7 ± 1.9 (44.1 ± 6.5) |
| column roles, 3×10 | 94.1 (29.2) | 93.7 (29.4) |
| row fold, 3×10, 3 seeds | 91.6 ± 0.6 (26.7 ± 1.1) | 91.4 ± 0.4 (26.9 ± 0.2) |
| wrong symmetries, 3×3, 6000 / 600: none (600) | 95.1 (82.2) | 95.7 (82.5) |
| columns 1 ↔ 2 tied | 98.6 (95.1) / 92.1 (79.2) | 98.8 (94.2) / 92.6 (78.4) |
| v ↔ 10 − v folded | 46.6 (13.4) / 39.7 (14.0) | 47.1 (14.2) / 42.8 (16.6) |

The largest move is copy links on 3×10 0–50, 1.3 points down in matched (97.8 to 96.5) and 0.9 up in exact; every other
cell moves by at most 1.1 matched, except the folded control at 600 puzzles (+3.1).

Exact value per rule on 3×10, 0–50, three seeds (Constant / Progression / Distribute / Arithmetic), unseen as in §7 → test:
- named columns: 95.8 / 86.0 / 11.3 / 20.7 → 96.3 ± 1.1 / 85.2 ± 6.1 / 10.5 ± 1.4 / 20.9 ± 0.5;
- column roles: 97.5 / 92.8 / 22.9 / 39.6 → 97.9 ± 2.4 / 93.6 ± 1.0 / 21.6 ± 0.6 / **36.0 ± 2.1**;
- row fold: 99.8 / 97.2 / 15.6 / 32.4 → 99.7 ± 0.2 / **97.9 ± 1.0** / 15.6 ± 0.4 / 30.5 ± 4.4;
- copy links, per-panel gates: 100.0 / 88.9 / 85.3 / 26.1 → 99.8 ± 0.0 / 88.2 ± 5.6 / 87.0 ± 1.3 / 25.6 ± 1.5;
- copy links, content gates: 99.7 / 96.4 / 44.1 / 25.4 → 99.6 ± 0.3 / 96.3 ± 2.6 / 44.0 ± 14.2 / 23.3 ± 1.9.

Seed 0 of both copy-link models was a good seed in exact, not in matched. Content gates: 52.3 at seed 0 against 38.5 and
41.5 at seeds 1 and 2 (test 51.5 against 39.5 and 41.2), almost all of it from Distribute (59.8 against 37.1 and 35.3).
Per-panel gates: Arithmetic 30.2 at seed 0 against 23.7 and 24.3. Over three seeds copy links reach Arithmetic 26.1 ± 3.6
(per-panel) and 25.4 ± 4.2 (content) on unseen, under column roles' 39.6 ± 1.3 and close to named columns' 20.7 ± 2.2.
The rows swap still breaks per-panel gates at every seed (≈60.0, 58.8, 59.9; Distribute exact 1.2 and 1.0 at seeds 1
and 2), and content gates keep the swap exact.

Column roles' Arithmetic drops by 3.6 points at every seed (33.8 / 37.9 / 36.2 against 40.5 / 40.3 / 38.1 on unseen). The
three seeds share the same 507 unseen Arithmetic rows, so the yardstick is that sample's error, about ±2.2 points near
40% (±1.5 for the 1016 test rows): the drop is 1.4 standard errors. It is also the direction a choice made with these
puzzles in view would leave, and column roles were chosen that way, so the test number is the one to quote. Over named columns, per seed, Arithmetic +15.1 ± 1.8 on test (+18.9 ± 3.4
on unseen), Distribute +11.1 ± 1.7 (+11.6 ± 0.7). The row fold's lead on Progression holds (97.9 against 93.6).

**Chapter 6, the value shift in the value-axis model** (3×10, 0–50, plus given):

| puzzles | shared across values: unseen | test | weights per value: unseen | test |
|---|---|---|---|---|
| 100 | 99.0 (97.3) | 98.8 (97.5) | 38.3 (4.0) | 38.2 (4.6) |
| 600 | 99.9 (99.9) | 100.0 (100.0) | 92.7 (81.0) | 94.3 (80.5) |
| 6000 | 100.0 (100.0) | 100.0 (100.0) | 98.4 (97.4) | 98.7 (98.2) |

**Chapter 7, the rule twins** (exact % on the twin rule; 963 midpoint and 1014 sum rows in the test range, about 500 of
each in the unseen one; mean ± sd of seeds 1–3, epoch picked by whole-puzzle exact on selection):

| model | sum 100: unseen / test | sum 600 | midpoint 100 | midpoint 600 |
|---|---|---|---|---|
| shared, shift-equivariant | 4.5 ± 2.3 / 3.4 ± 1.3 | 6.2 ± 0.8 / 5.6 ± 1.0 | 60.3 ± 2.7 / 57.8 ± 2.8 | 91.0 ± 3.4 / 89.6 ± 3.9 |
| per value | 4.8 ± 0.6 / 4.4 ± 0.2 | 19.4 ± 1.1 / 17.1 ± 0.7 | 5.0 ± 0.5 / 5.6 ± 1.0 | 18.0 ± 0.9 / 19.0 ± 0.8 |
| shared + `plus` used by learned rules | 98.2 ± 0.8 / 97.6 ± 1.2 | 99.7 ± 0.4 / 99.0 ± 0.4 | 63.9 ± 3.9 / 61.5 ± 3.8 | 91.7 ± 1.8 / 91.0 ± 1.4 |
| shared with the gate | – | – | 66.6 ± 5.5 / 63.4 ± 5.1 | 90.3 ± 2.2 / 89.1 ± 2.3 |
| doubled | 3.6 ± 0.2 / 3.2 ± 0.6 | 4.1 ± 0.3 / 3.6 ± 0.3 | 49.9 ± 5.3 / 48.0 ± 5.1 | 67.5 ± 2.0 / 66.2 ± 1.7 |
| scaled, seeds 1 / 2 / 3 | 3.2 / 0.8 / 2.0; 2.1 / 1.3 / 0.9 | 3.4 / 1.0 / 3.4; 2.0 / 1.2 / 2.0 | 19.0 / 100.0 / 21.0; 19.1 / 100.0 / 21.2 | 29.5 / 100.0 / 20.2; 29.7 / 100.0 / 21.0 |
| scaled with the gate | – | – | 22.4 ± 2.0 / 23.1 ± 1.8 | 23.6 ± 5.9 / 24.5 ± 5.8 |
| shared with the steps | 4.0 ± 1.8 / 3.6 ± 1.1 | 7.6 ± 0.8 / 6.6 ± 0.5 | 59.9 ± 4.5 / 59.4 ± 3.8 | 98.3 ± 1.9 / 97.4 ± 2.8 |
| doubled with the steps | 3.4 ± 0.8 / 2.2 ± 0.7 | 5.2 ± 0.7 / 4.0 ± 0.7 | 89.2 ± 2.7 / 88.2 ± 2.5 | 99.2 ± 0.2 / 99.1 ± 0.3 |
| scaled with the steps | 1.2 ± 0.2 / 1.3 ± 0.7 | 1.6 ± 0.7 / 1.2 ± 0.2 | 100.0 / 100.0 | 100.0 / 100.0 |

- **Every reading of Chapter 7 survives.** On sum every mean is at or under its ceiling within sampling error: the shift
  models 3.4–6.6 against 7.9 (single seeds at most 7.2), doubled 2.2–4.0 against 7.2 (at most 4.7), scaled 1.2–1.7
  against 1.4, where 1014 rows fix a rate near 1.4 to about ±0.4 (single seeds up to 2.1; on unseen up to 3.4). The
  ladder keeps its order on midpoint at 100 puzzles with the steps (59.4, 88.2, 100.0 against the counts 80.0, 94.3,
  100), and the gap between the shared model and its count is still there (59.4 against 80.0). Scaled seed 2 is the one
  run that reaches 100 without the steps, on test as on unseen.
- Midpoint at 100 puzzles runs 0.5–3 points lower on test for the shift models; within one sd in every row.
- The 0 of 101 unseen first steps was counted from dumps of the unseen puzzles (`analysis/twins_seeds.py --dumps`) and
  was not recounted on test.
- **The facet model on the twins** (one run each; `facet_rule_eval.py` on the unseen range first, job 12081017, which
  reproduces every cell of the table at the head of this section), unseen → test, 600 / 6000 puzzles: sum 31.2 → **24.7**
  / 65.5 → 64.4, midpoint 24.0 → 21.8 / 76.6 → 78.0, mirror 14.7 → 13.2 / 41.9 → 42.3, lookup 60.3 → 61.8 / 97.1 → 97.8.
  Sum at 600 puzzles is the largest move of the whole pass against its sampling error: 6.5 points where 507 and 1014
  rows allow about ±2.5, so 2.6 standard errors. The next is copy links' matched on 3×10, 97.8 → 96.5 (2.1); nothing
  else passes 2. The comparison Chapter 7 draws from these rows keeps its sign but shrinks: at 600 puzzles sum leads
  midpoint by 2.9 points on test instead of 7.2, and at 6000 midpoint leads sum by 13.6 instead of 11.1.

**Not comparable, scored anyway.** The 6000-puzzle twins runs (one each, Chapter 7's last column) saved the epoch picked by
matched, while their cells were read from history at the epoch picked by exact. Their test pass therefore scores the
saved checkpoint, and compares with that checkpoint's own unseen score: shared sum 7.5 → 8.4, shared midpoint 92.9 → 91.0,
per value sum 53.5 → 51.6, per value midpoint 75.2 → 73.8 (thesis cells 7.1, 92.7, 69.8, 75.2). The shared sum at 8.4 is
over the 7.9 ceiling by less than the ±0.85 that 1014 rows allow.

## 15. Values as constants inside the facet model (plan §4d, item 1; 2026-11-29)

The facet model with column roles, with each value as a constant and a kernel along the values in place of the
thermometer code, with and without `plus` used by learned rules (`core/pynl/facet_axis.py`,
`jobs/pynl/submit_facet_axis.sh`; the design in `docs/ARITHMETIC.md`, "Values as constants inside the facet model").
I-RAVEN-X 3×10, values 0–50, 6000 puzzles, lr 3e-4, 60 epochs, the epoch picked on matched (selection 6000–6299);
jobs 12112963–68. Exact is the argmax of the value distribution, as for the value axis. Through the thermometer code,
which `best.json` holds, it is 1–3 points lower. Unseen exact was rescored from the saved checkpoints (job 12118182); the
test pass is each training job's own, once per checkpoint.

| model | weights | seed | epoch | unseen | test | Arithmetic exact, unseen / test |
|---|---|---|---|---|---|---|
| values as constants | 276,896 | 0 | 40 | 85.7 (59.3) | 86.5 (60.5) | 10.1 / 12.2 |
| | | 1 | 40 | 86.9 (59.5) | 87.35 (60.35) | 10.7 / 12.3 |
| | | 2 | 45 | 87.1 (59.1) | 87.4 (60.1) | 10.3 / 11.4 |
| | | mean ± sd | | **86.6 ± 0.8** (59.3 ± 0.2) | **87.1 ± 0.5** (60.3 ± 0.2) | **10.3 ± 0.3** / **12.0 ± 0.5** |
| with `plus` used by learned rules | 358,944 | 0 / 1 / 2 | 5 / 5 / 5 | **100.0** (**100.0**) at each | 100.0 / 99.95 / 100.0 (**100.0** at each) | 100 / 100 |
| column roles (thermometer codes; §7, §14) | 288,328 | mean ± sd | | 94.2 ± 0.2 (27.6 ± 2.0) | 94.3 ± 0.5 (28.6 ± 1.5) | 39.6 ± 1.3 / 36.0 ± 2.1 |

- **Per rule.** Without `plus`, Constant, Progression and Distribute are 100 at every seed, on unseen and on test (4984
  test values of 6000). With `plus`, every rule is 100 on unseen at every seed. Column roles get 97.5 / 92.8 / 22.9 / 39.6
  on unseen (§5).
- **Selection.** With `plus`, selection was 100 from the first evaluation (epoch 5) at every seed, so epoch 5 is the
  checkpoint. Unseen stayed at 100.0 (100.0) at every epoch scored, up to epoch 60. On test, every rule is 100 at
  every seed (1678 Constant, 1649 Progression, 1657 Distribute and 1016 Arithmetic values). Matched misses one
  puzzle of 2000 at seed 1, where the argmax has all three values right.
- **Smoke runs** with `plus`, 500 puzzles, 300 unseen, the thermometer-code exact: lr 3e-4 (job 12112804) 99.3 (99.0)
  at epoch 5, per rule 100 / 100 / 100 / 97.8; lr 1e-3 (job 12112805) 100.0 (99.7), 100 / 100 / 99.6 / 100.
- **Shift check** (`--check-shift`, random weights; job 12112806): without `plus`, shifting every value of one
  attribute by +1, +3 or −2 shifts the output by as much, to at most 1.1e-16, in all 26–40 puzzles per attribute and
  shift; without the shift the outputs differ by 0.03 on average. With `plus` it is exact only in the 9–20 puzzles per
  case whose `plus` atoms the shift leaves unchanged (largest difference 0.018 elsewhere).
- **Against column roles,** the same structure with thermometer codes: values as constants solve the three rules that
  keep their answer under the value shift (Distribute 22.9 → 100, Progression 92.8 → 100) and lose Arithmetic (39.6 →
  10.3). Matched falls by 7.6 points because Arithmetic does, while whole-puzzle exact goes from 27.6 to 59.3.
- **The price of `plus`,** in the same model: Arithmetic 10.3 → 100, matched 86.6 → 100. As in the value axis with `plus`
  steps only, the grounding nearly gives the rule (`docs/ARITHMETIC.md`), so the `plus` row compares only with the one
  without it.
- **Larger values** (plan §4d, item 2; jobs 12118604–09 and 12118664–69). The same checkpoints, trained on 0–50, were
  scored with no training on puzzles 6300–7299 of the 0–100 and 0–1000 files. The predictions were written first
  (`docs/ARITHMETIC.md`, "Larger values"). Mean ± sd of three seeds; the rules are Constant / Progression / Distribute /
  Arithmetic, exact by argmax:

  | trained on 0–50, scored on | without `plus` | per rule | with `plus` | per rule |
  |---|---|---|---|---|
  | 0–50 (unseen, above) | 86.6 ± 0.8 (59.3 ± 0.2) | 100 / 100 / 100 / 10.3 ± 0.3 | 100.0 (100.0) | 100 throughout |
  | 0–100 | 83.5 ± 1.3 (60.3 ± 0.3) | 100 / 100 / 100 / 6.7 ± 0.2 | 100.0 (100.0) | 100 throughout |
  | 0–1000 | 72.2 ± 1.0 (56.9 ± 0.2) | 100 / 100 / 100 / 0.6 ± 0.4 | 99.97 ± 0.06 (100.0) | 100 throughout |

  Every prediction held except one: Arithmetic without `plus` at 0–1000 came in at 0.6 against the predicted 1–5. With
  `plus`, the one miss in 3000 puzzles (seed 0, 0–1000) is in matched only; the argmax has all three values right
  there.

## 16. Small to large by recursion (plan §4d, item 5; 2026-12-06)

Row recursion v1 (`core/pynl/row_recursion.py` as of 2026-12-06; notes `docs/NOTES_2026-12-06.md`; 37 weights; every
row-level rule applied along `next`, nothing names the row length),
trained on I-RAVEN-X rows of 3, values 0–50 (6000 puzzles, IBM's generator `--n 3 --maxval 50 --nconf 0`, new),
lr 1e-2, 30 epochs, the epoch picked on matched over 6000–6299; then scored with no training on puzzles 6300–7299 of
rows of 3, 4 (new), 5, 10 and 20, all values 0–50. Job 12156002, three seeds; exact value per rule by argmax.

| rows of | 3 | 4 | 5 | 10 | 20 |
|---|---|---|---|---|---|
| matched, seeds 0 / 1 / 2 | 99.5 / 96.6 / 99.8 | 89.5 / 99.6 / 99.8 | 99.6 / 100 / 99.2 | 84.9 / 100 / 87.6 | 81.9 / 100 / 82.7 |
| exact | 99.3 / 94.4 / 99.6 | 73.1 / 99.6 / 99.6 | 99.5 / 100 / 98.7 | 74.9 / 100 / 78.6 | 69.8 / 100 / 68.0 |
| Arithmetic exact | 98.9 / 99.0 / 99.6 | 45.2 / 100 / 99.2 | 99.2 / 100 / 97.6 | 48.0 / 100 / 61.5 | 28.0 / 100 / 20.9 |

- Constant, Progression and Distribute are 99.6 to 100 at every length and seed (rows of 3, seed 1: 95.7 / 99.0 / 98.8).
- Epochs picked: 12, 2 and 2. Seed 1's selection fell after epoch 2 (Distribute 0 from epoch 18), so its checkpoint is
  the early one; lr 1e-2 is high for this template.
- Traces (`--trace`, in the logs): the step chain carries the same value at every panel of a row of 20 (0.762, seed 0
  of the smoke run, 0.753 for the minus sum chain of seed 0), so the learned step sits on its fixed point. On the long
  Arithmetic rows that fail, the sum chain reaches the answer, but the Distribute rule wins: those rows are mostly
  zeros, so most of their values are also in row 1 (plan §4d, item 5). Measured on the complete rows of Arithmetic
  attributes, puzzles 6300–7299: zeros 5 / 16 / 48 / 74%, and row 2's values also in row 1 7 / 21 / 60 / 79%, on rows
  of 3 / 5 / 10 / 20 (Distribute: 100%).


### Row recursion v2: no pooling of any kind (2026-12-06)

Row recursion v2 (`core/pynl/row_recursion_v2.py` as of 2026-12-06; 41 weights with the fixed ones). No rule pools:
every rule has at most one grounding per head atom, so no neuron's fan-in depends on the row length, the number of rows
or the value range (checked over the whole grounded network on rows of 3 and 20). Row information travels only along
`next`; the logic for Distribute (`seen`, `in1`, `rep`, `dall`) has fixed weights and is exact on 0/1 inputs; the
learned weights only weigh the steps, sums and the Distribute check against each other. The output softmax over values
is the one operation across values. Trained on I-RAVEN-X rows of 3, values 0–50 (6000 puzzles), lr 3e-3, 30 epochs,
the epoch picked on matched over 6000–6299; then scored with no training on puzzles 6300–7299 of each file, the template
rebuilt for each value range with the loaded weights checked identical. Job 12156366, three seeds.

| rows of, values | 3, 0–50 | 4 | 5 | 7 (new) | 10 | 15 (new) | 20 | 3, 0–100 | 10, 0–100 | 20, 0–100 | 3, 0–1000 | 10, 0–1000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| matched / exact / argmax, every seed | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |

- Every rule is 100 in every file at every seed (Arithmetic included), by matched, exact and the argmax over all values.
- The epoch picked is 2 for all three seeds; selection stays at 100 at every evaluation to epoch 30.
- Rows of 7 and 15 were generated for this run (IBM's generator, `--n 7|15 --maxval 50 --nconf 0`, seed 1234), lengths
  never used while designing v2 or diagnosing v1.
- What generalizes here is the structure, not learned content: the rules are written into the template as recursions
  along `next` and as fixed logic, and training only learns how to weigh them. It belongs with the value axis
  (rules given as primitives), not with the learned facet model.

**Comparison: the facet model with values as constants and `plus`, without column averages** (`core/pynl/facet_axis_free.py`;
303,648 weights; it still pools with MAX over a row and AVG over values and rows; widths 32, 64, 128, lr 3e-4, 60 epochs,
the same data and scoring). Job 12156191, three seeds; epochs picked 5, 10 and 5. Not scored on larger values.

| rows of | 3 | 4 | 5 | 10 | 20 |
|---|---|---|---|---|---|
| matched, seeds 0 / 1 / 2 | 100 / 100 / 100 | 63.5 / 73.0 / 53.5 | 69.1 / 61.0 / 52.8 | 66.0 / 50.5 / 49.8 | 67.9 / 52.0 / 57.1 |
| exact | 99.8 / 99.8 / 99.7 | 39.1 / 52.9 / 31.9 | 39.8 / 40.2 / 33.1 | 40.3 / 28.2 / 32.8 | 40.7 / 29.0 / 35.7 |
| Arithmetic exact | 100 / 99.8 / 99.8 | 2.1 / 26.5 / 0.0 | 28.4 / 18.0 / 0.8 | 15.4 / 4.9 / 1.2 | 6.5 / 1.1 / 7.8 |

- Constant stays at 91–100 at every length; Progression 74–100; Distribute 49–92; Arithmetic falls to 0–28.
- So removing the column averages alone is not enough for longer rows: the facet model fits rows of 3 and loses
  Arithmetic and half of Distribute on any other length, while v2 keeps every rule at every length and value range.

### Row recursion v3 on the facet kernel (2026-12-06)

Row recursion v3 (`core/pynl/facet_recursion.py` as of 2026-12-06; 953 learned weights; notes `docs/NOTES_2026-12-06.md`).
A learned check of "panel Q holds value V" (8 channels) reads only local features: the step from the predecessor's value
to V through the facet model's per-offset kernel, the predecessor's own step, whether V is in row 1, whether V repeats,
whether V is the running sum or difference, and whether Q is the first or last panel. The checks are joined along `next`
by an exact AND (ok(Q) = relu(ok(P) + c(Q) − 1)), and the same check is read at every value of the missing panel. No
pooling: every aggregation neuron has one input. Same data, schedule, selection and files as v2. Job 12156802, three
seeds; epochs picked 12, 4 and 12.

| rows, values | 3, 0–50 | 4, 0–50 | 5, 0–50 | 7, 0–50 | 10, 0–50 | 15, 0–50 | 20, 0–50 |
|---|---|---|---|---|---|---|---|
| matched, seeds 0 / 1 / 2 | 95.7 / 99.9 / 99.2 | 95.0 / 96.7 / 88.1 | 94.6 / 90.9 / 84.7 | 93.4 / 75.1 / 82.8 | 85.2 / 75.9 / 71.0 | 73.2 / 68.0 / 55.0 | 58.9 / 62.9 / 47.5 |
| Progression exact, seeds 0 / 1 / 2 | 100 / 100 / 100 | 99.5 / 99.8 / 78.6 | 99.9 / 100 / 74.1 | 99.8 / 99.9 / 74.6 | 99.9 / 88.3 / 74.0 | 85.8 / 83.4 / 49.6 | 63.4 / 76.3 / 32.9 |
| Arithmetic exact, seeds 0 / 1 / 2 | 79.0 / 99.0 / 95.0 | 84.3 / 94.5 / 94.1 | 81.6 / 69.8 / 87.3 | 72.6 / 27.2 / 84.3 | 44.9 / 24.3 / 73.1 | 26.0 / 20.9 / 49.7 | 19.4 / 21.3 / 39.0 |
| argmax, all values, seeds 0 / 1 / 2 | 89.2 / 99.3 / 97.2 | 91.6 / 95.6 / 79.9 | 91.0 / 84.1 / 72.4 | 86.7 / 66.2 / 72.9 | 73.5 / 58.0 / 69.6 | 56.8 / 52.5 / 46.5 | 44.1 / 53.0 / 37.1 |

| rows, values | 3, 0–100 | 10, 0–100 | 20, 0–100 | 3, 0–1000 | 10, 0–1000 |
|---|---|---|---|---|---|
| matched, seeds 0 / 1 / 2 | 96.2 / 100 / 99.2 | 89.0 / 77.1 / 74.7 | 65.2 / 58.9 / 53.1 | 95.4 / 100 / 99.9 | 93.5 / 76.1 / 70.8 |
| Progression exact, seeds 0 / 1 / 2 | 100 / 100 / 100 | 100 / 81.8 / 76.1 | 79.2 / 61.5 / 37.2 | 100 / 100 / 100 | 100 / 77.7 / 73.6 |
| Arithmetic exact, seeds 0 / 1 / 2 | 78.6 / 100 / 97.1 | 59.0 / 19.0 / 79.4 | 18.9 / 18.0 / 39.0 | 74.7 / 100 / 99.6 | 85.2 / 13.4 / 91.0 |
| argmax, all values, seeds 0 / 1 / 2 | 89.5 / 100 / 98.5 | 81.8 / 53.5 / 73.7 | 50.8 / 42.1 / 36.6 | 87.6 / 100 / 99.8 | 92.8 / 48.4 / 75.4 |

- Constant is 100 and Distribute 97.3–100 in every file at every seed: the learned checks and the AND carry them to rows
  of 20 and to values up to 1000.
- Larger values on rows of 3 cost nothing (each seed's 0–100 and 0–1000 scores match its 0–50 ones), as the checks read
  only offsets.
- Longer rows do not hold for Progression and Arithmetic. On rows of 20 at 0–50, Progression exact is 63.4 / 76.3 / 32.9
  and Arithmetic 19.4 / 21.3 / 39.0. Seed 2 already loses Progression on rows of 4 (78.6).
- Rows of 20 at 0–50, matched, mean of three seeds: v3 56.4; facet-axis without column averages 59.0 and v1 88.2 (both
  pool); v2 100 (rules written in).

### Row recursion v4 on the facet kernel (2026-12-07)

Row recursion v4 (`core/pynl/facet_recursion_v4.py` as of 2026-12-06; 1705 learned weights; notes `docs/NOTES_2026-12-06.md`
and `docs/NOTES_2026-12-07.md`). A later version of v3, built after tracing v3's checks on long rows. It has three
changes:
- the check between neighbours has no first or last flag and no running sum, so it is the same at every position;
- a separate end check, which holds the running sum and difference, is read only at the last panel and the missing one;
- both checks are min(1, 1.1 sigmoid), so a pass costs nothing in the AND.

No pooling: every aggregation neuron has one input. Same data, schedule, selection and files as v2 and v3. Job 12157447,
three seeds; epochs picked 28, 22 and 24.

| rows, values | 3, 0–50 | 4, 0–50 | 5, 0–50 | 7, 0–50 | 10, 0–50 | 15, 0–50 | 20, 0–50 |
|---|---|---|---|---|---|---|---|
| matched, seeds 0 / 1 / 2 | 99.7 / 99.9 / 95.9 | 97.7 / 96.4 / 96.1 | 98.3 / 96.0 / 96.5 | 96.7 / 93.7 / 97.0 | 94.6 / 89.2 / 93.5 | 92.0 / 85.3 / 91.4 | 87.0 / 87.2 / 90.0 |
| Progression exact, seeds 0 / 1 / 2 | 97.8 / 100 / 97.8 | 95.8 / 99.9 / 99.3 | 94.4 / 100 / 99.8 | 93.5 / 99.8 / 99.9 | 90.2 / 99.6 / 100 | 84.4 / 99.3 / 99.8 | 75.8 / 99.8 / 99.8 |
| Arithmetic exact, seeds 0 / 1 / 2 | 99.4 / 99.6 / 79.3 | 99.4 / 87.9 / 87.0 | 98.6 / 86.3 / 87.3 | 95.4 / 79.5 / 91.5 | 93.3 / 67.4 / 88.5 | 88.5 / 57.7 / 89.5 | 85.1 / 53.7 / 89.2 |
| argmax, all values, seeds 0 / 1 / 2 | 98.0 / 99.7 / 87.5 | 96.2 / 93.3 / 92.7 | 94.5 / 93.2 / 93.6 | 92.3 / 89.8 / 95.7 | 89.6 / 83.8 / 94.2 | 81.2 / 78.7 / 94.5 | 73.8 / 79.0 / 95.0 |

| rows, values | 3, 0–100 | 10, 0–100 | 20, 0–100 | 3, 0–1000 | 10, 0–1000 |
|---|---|---|---|---|---|
| matched, seeds 0 / 1 / 2 | 99.8 / 100 / 95.7 | 96.5 / 91.6 / 95.4 | 92.4 / 86.5 / 90.3 | 100 / 100 / 84.7 | 99.2 / 96.2 / 79.0 |
| Progression exact, seeds 0 / 1 / 2 | 98.4 / 100 / 99.4 | 95.5 / 99.9 / 100 | 90.3 / 100 / 100 | 100 / 100 / 100 | 99.5 / 100 / 100 |
| Arithmetic exact, seeds 0 / 1 / 2 | 100 / 100 / 79.9 | 95.5 / 72.0 / 92.0 | 89.2 / 61.7 / 92.8 | 100 / 100 / 74.5 | 98.8 / 88.4 / 95.8 |
| argmax, all values, seeds 0 / 1 / 2 | 98.7 / 100 / 89.5 | 94.2 / 86.8 / 96.2 | 87.1 / 81.2 / 96.2 | 100 / 100 / 87.5 | 99.0 / 94.3 / 97.9 |

- Rows of 20 at 0–50, matched, mean of three seeds: v4 88.1, against v3 56.4. That ties v1 (88.2, which pools), without
  any pooling. v2 is 100 (rules written in).
- Constant 100 and Distribute 99.3–100 in every file at every seed.
- Each seed still has one rule that decays with length. In seed 0 it is Progression (97.8 on rows of 3, 75.8 on rows of
  20); in seed 1 it is Arithmetic (99.6, 53.7). Seed 2 holds both (99.8 and 89.2 on rows of 20), but its Arithmetic is
  weaker on rows of 3 (79.3).
- Larger values cost nothing at rows of 3 for seeds 0 and 1 (100 at 0–1000). Seed 2's 0–1000 matched (84.7, 79.0) is
  below its argmax (87.5, 97.9): the softmax is flat over 1001 values, so argmax is the measure there.

**Means of three seeds, matched** (computed 2026-12-07 from the tables of this section for thesis Appendix E.3; ± is
the sample sd):

| template | rows of 3, 0–50 | rows of 10, 0–50 | rows of 20, 0–50 | rows of 10, 0–1000 |
|---|---|---|---|---|
| v1 | 98.6 ± 1.8 | 90.8 ± 8.1 | 88.2 ± 10.2 | – |
| v2 | 100 | 100 | 100 | 100 |
| facet-axis without column averages | 100.0 ± 0.0 | 55.4 ± 9.2 | 59.0 ± 8.1 | – |
| v3 | 98.3 ± 2.3 | 77.4 ± 7.2 | 56.4 ± 8.0 | 80.1 ± 11.9 |
| v4 | 98.5 ± 2.3 | 92.4 ± 2.9 | 88.1 ± 1.7 | 91.5 ± 10.9; argmax 97.1 ± 2.5 |


---

## 18. Control runs of 2026-12-22 (thesis 8.6), predictions in docs/NOTES_2026-12-22.md

**Per-attribute MLP with little data** (`learnvrf_mlp.py`, one MLP per layout, component and attribute; first N puzzles per layout,
50 × 6000 / N epochs; unseen puzzles, matched; the test split not used; jobs 12259540–42):

| puzzles per layout | seeds 0 / 1 / 2 | mean ± sd | for comparison: MLP, GNN A |
|---|---|---|---|
| 300 | 55.81 / 56.31 / 56.37 | **56.2 ± 0.3** | 25.5, 85.5 |
| 1000 | 79.36 / 78.76 / 79.10 | **79.1 ± 0.3** | 47.9, 93.8 |
| 3000 | 90.79 / 90.44 / 90.80 | **90.7 ± 0.2** | 65.4, 95.8 |
| 6000 (12145072) | 94.64 / 94.69 / 94.83 | 94.7 ± 0.1 | 72.4, 95.1 |

**Attribute GNN A on 3×10 without regularisation** (the recipe GNN B had: no dropout, no decay, constant rate, 40,000 steps; jobs
12259543–44; epoch 176 picked at both seeds; 1,595,743 weights; unseen, matched (exact)):

| seed | as generated | rows 1 ↔ 2 | columns 2 ↔ 3 | size ↔ colour | Distribute exact, as generated / rows exchanged | Arithmetic exact |
|---|---|---|---|---|---|---|
| 0 | 96.9 (49.6) | **58.2** (22.1) | 73.1 (24.6) | 97.2 (49.5) | 63.0 / **1.4** | 44.1 |
| 1 | 98.2 (46.8) | **56.1** (21.4) | 69.8 (20.1) | 97.6 (48.5) | 69.6 / **0.8** | 36.8 |

GNN B with the same recipe: 97.9 (45.5) and 98.2 (56.5), unchanged under the row exchange. So the 9.2-point lead of GNN A over GNN B
(95.0 against 85.8, seed 0, regularised) came from the training settings, and the shortcut is there with and without them.

**The facet model with attribute labels on the held-out pair** (jobs 12259546–51, read 2026-12-23; 3 seeds, unseen puzzles): exact size
61.8 ± 6.8 held out against 88.9 ± 0.4 with the pair in training (3,000 per layout); the symmetric facet model has 88.6 ± 1.0 and
89.1 ± 0.7. Matched on the 2,368 puzzles with the pair: 91.7 ± 1.6 against 97.9 ± 0.3. So inside one architecture the labels cost
27 points exact and 6 matched on the unseen pair, and nothing in distribution. Predicted: reference within 2 points of 89.1, held out
35 to 65 exact and 85 to 94 matched; met on average, seeds 0 and 2 lie just above 65 (65.5, 65.9).

**GNN A on the held-out pair, seeds 1 and 2** (jobs 12260376–77): with seed 0, 35.4 ± 8.5 exact on size and 86.7 ± 3.4 matched
(89.5 / 83.0 / 87.8). Predicted 25 to 60 exact (met) and 86 to 93 matched (seed 1 falls below).
In the thesis since 23 December: 6.4, 6.8, 8.3, 8.6, G.4 and Figure 6.2. GNN A with the pair in training (3,000 per layout), seeds 0–2: 86.2 ± 0.4 exact on size.

---

## 17. Adversarial audit diagnostics (2026-12-13)

Three fast zero-training diagnostics run on saved checkpoints and data to resolve open questions from the adversarial thesis review:

1. **7-way I-RAVEN layout linear probe from raw context pixels (Section 4.3).** Closed-form ridge classifier on downsampled 16×16 mean+std pixel grids of the 8 context panels (`train` → `test`, 14,000 puzzles): **13,991 / 14,000 (99.94%)** overall — 100.0% (`2,000 / 2,000`) on `center_single`, `distribute_four`, `left-right`, `up-down`, `in-out`, and `in-out grid`, and **99.55%** (`1,991 / 2,000`) on `distribute_nine`.
2. **Operator split (`+` vs `-`) of `tie12` Arithmetic on I-RAVEN-X 3×3 `0–10` (Section 6.7).** Unseen puzzles `6300–7299` (484 Arithmetic rows: 238 `+`, 224 `-`, 22 `b=0`; zero subtraction rows have $a < b$ on `test 8000–9999`):
   - At 600 puzzles: plain `wrongsym_n3_m10_named_600` **76.2%** total (`+` **70.2%**, `-` **80.8%**); tied `wrongsym_n3_m10_tie12_600` **62.4%** total (`+` **73.5%**, +3.3 pts; `-` **47.3%**, −33.5 pts).
   - At 6,000 puzzles: plain `facet_iravenx_n3_m10` **95.0%** total (`+` **92.9%**, `-` **96.9%**); tied `wrongsym_n3_m10_tie12` **89.9%** total (`+` **89.5%**, `-` **89.3%**).
   - Post-fix `test.json` exacts (`8000–9999`, 2,000 puzzles): plain `99.6% / 97.7%` (6,000) and `95.7% / 82.6%` (600); `tie12` `98.9% / 94.3%` (6,000) and `92.6% / 78.4%` (600); `fold` (`6,000`) `47.2% / 14.3%` with `round(sum)` per-rule exact **21.1% Constant, 40.4% Progression, 9.3% Distribute, 25.8% Arithmetic**.
3. **Cross-row value-overlap audit on `sum` (Sections 3.6.3, 7.4).** On `data/iravenx_twins/sum/`, `P(delta | d3)` is strictly uniform across valid offsets; preferring valid sum offsets appearing in rows 1–2 scores **4.8%** on unseen (507 rows) and **6.7%** on test (1,014 rows), below the 7.92% modal offset ceiling (binomial SE on 507 rows: **1.20** percentage points, so 9.7% is +1.48 SE).

---

## 19. I-RAVEN-IQ v2 and v2.1: do the candidates test the rule? (2026-12-23)

Properties of the datasets first, one solver at the end. v2.1 is the cleaned version of 23 December, 15:35; the first v2.1 was replaced. 42,400 puzzles each (3,000 / 300 / 1,000 / 1,000 per constellation), test split unless noted;
`analysis/verify_iraven_iq_v2.py --name <dataset>` (v2.1: job 12263675), background in `docs/NOTES_2026-12-23.md`.

| check | v2 | v2.1 |
|---|---|---|
| puzzles with exactly one valid candidate, also transposed | 100% | 100% |
| contexts with exactly one answer before the candidates are seen, single-direction / split / boolean (unseen) | 84 / 85 / 90% | **100%**, all rule types |
| duplicate contexts, also up to transposing and flipping | 0 (not checked for flips) | 0 |
| row-column split, solvable along one line direction | 65.0% | **0%** |
| row-column joint, solvable along one line direction | 3.8% | **0%** |
| coupled rules, solvable along one line direction | 24.0% | **0%** |
| global symmetry: the answer is the first panel under half turn / horizontal flip / vertical flip | 100 / 0 / 0% | **33.0 / 33.5 / 33.5%** |
| multi-actor: two actors meet in the answer panel | 15.6% | **50.1%** |
| puzzles per rule type, fewest and most | 429, 1,396 | **1,141, 1,145** |
| the candidates differ in size / in colour | 5.7 / 10.2% | 41.3 / 43.1% |
| closest pair of candidate images at 80×80, RMSE (unseen and test); puzzles below 3.5 | 2.72; 4 | 3.66; 0 |

Learned probes that know no rule (`analysis/iq_v2_shortcuts.py`, gradient-boosted trees trained on train, scored on unseen, chance 12.5%):

| what the trees see | v2 | v2.1 |
|---|---|---|
| the eight candidates alone (8,000 puzzles) | 14.6 | **13.1** |
| the two values of an attribute and how many context panels hold each (6,571 / 5,857) | 42.2 | 37.0 |
| the same and which panel holds which value | 61.3 | 57.8 |

- The standard error of the first row is 0.4 points, so v2.1 is close to chance and may not be exactly at it. The size attribute alone gave the
  right value in 83.7% of v2's cases where it differed (chance 50).
- The last two rows leave out multi-actor and stroke puzzles. They are baselines and not only shortcuts, since a rule does fix how often a value occurs.

**Vision and fixed rules on v2.1** (2026-12-23, job 12263760; `analysis/rule_solver_iq_v2_1.py`, results in `experiments/iq_v2_rules/`). A recognizer (SlotViT, one seed,
job 12263687) reads the objects from the images, and a solver that is given all rules of the generator computes the answer; nothing in the solver is learned. When no
rule explains the readings, it repairs the least certain ones. 8,000 test puzzles, scored once, matched %:

| training puzzles per layout (recognizer only) | panels read right | test | test without repair | unseen | without an answer (test) | weakest rule type (test) |
|---|---|---|---|---|---|---|
| 300 | 99.49 | **97.4** | 95.7 | 97.4 | 2.5 | multi-actor 92.0 |
| 1,000 | 99.98 | **99.8** | 99.7 | 99.8 | 0.2 | stroke overlay 99.6 |
| 3,000 | 100.00 (rounded) | **99.98** | 99.94 | 99.95 | 0.03 | coupled, stroke overlay 99.9 |
| perfect symbols | 100 | 100 | 100 | 100 | 0 | by construction |

- Predicted before the job: at least 99.0 on test at 1,000, 93 to 98 at 300, repair worth less than one point at 1,000. All three met (99.8, 97.4, 0.1).
- Almost every error is a puzzle without an answer, not a wrong answer: 0.2 of the 0.2 points lost at 1,000 and 2.5 of the 2.6 at 300.
- An upper reference for models that learn the rules, not a competitor: the rules are programmed, and every puzzle was generated so that this solver finds one answer.

**Learned models on v2.1** (2026-12-23, jobs 12263685–88, one seed, `python3 analysis/summarize_iq_v2_runs.py --data iraven_iq_v2_1`; test split, matched %, scored once; chance 12.5):

| model | 300 per layout | 1,000 | 3,000 (exact) | 3,000 on v2 |
|---|---|---|---|---|
| slot-facet Transformer, exact symmetries | 14.4 | 38.3 | 71.8 (31.9) | 78.0 |
| the same, 4 times the weights | – | – | **75.7** (33.3) | 74.8 |
| the same from images (recognizer of the same size of training set) | 14.4 | 38.3 | 71.8; 4 times the weights 75.7 | 77.9 |
| labels instead of symmetries | 14.5 | 20.2 | 48.6 (10.1) | 50.9 |
| slot-facet Transformer, variant `pure` | – | – | 42.9 (8.3) | 41.1 |
| component silos | 14.8 | 31.8 | 58.7 (17.3) | 63.4 |
| attribute silos | **38.6** | **56.9** | 74.8 (**36.3**) | about 71 |
| panel mean | 13.6 | 21.0 | 59.9 (10.5) | 61.8 |
| GNN / MLP | 13.1 / 13.1 | 13.4 / 13.6 | 18.3 / 14.8 | 24.6 / 18.6 |
| images: ResNet / panel Transformer / CNN / ViT | 13.2 / 13.2 / – / – | 20.6 / 13.9 / – / 13.1 | 35.5 / 17.9 / 15.8 / 12.5 | 34.4 / 29.0 / 15.9 / about 13 |

Against the predictions: symmetric model 75 to 90 and above 40 exact, **missed** (71.8 and 31.9); at least 15 points above the labelled one, met (23.2); recognizer at least 99.9 at 1,000,
met (99.98); best symbolic model above 45 on multi-actor puzzles, met (47.2 with 4 times the weights); ResNet and panel Transformer below 50 on global symmetry, **missed** by the
ResNet (84.0), met by the other (27.1). Transposing the test puzzles changes nothing for the symmetric models.

**Symmetries of v2.1, without training** (2026-12-23, `analysis/iq_v2_symmetries.py`, 200 unseen puzzles per rule type; `iq_v2_line_symmetry.py`, 1,000 puzzles). Share of puzzles that the
dataset's solver still solves with the transformed answer: transposition 100, any permutation of the shape types 100, reversed sizes 93.8, quarter turn 92.2, half turn 89.6; all others 18 to 79.
Moving a rule from its line direction to another one (rows, columns, diagonals, the two kinds of antidiagonals): 99.0 / 100 / 99.8 / 100 for single direction, moving objects, coupled, sets.
The Transformers tie only rows with columns. Training examples per rule type (3,430): rows and columns 1,726 together, diagonals 856, antidiagonals 850. With all directions tied, each would learn from 3,430.

**Where the learned models fail** (unseen, matched %, 3,000 puzzles per layout):

| | all | single | rows and columns | joint | whole matrix | moving | coupled | sets |
|---|---|---|---|---|---|---|---|---|
| mixed attributes, 4 times the weights | 75.1 | 81.2 | 80.0 | 74.8 | 91.5 | 47.3 | 83.6 | 67.2 |
| separate attributes | 73.7 | 82.1 | 87.1 | 91.2 | 84.8 | 32.0 | 63.4 | 75.2 |
| at least one of the two right | **87.1** | 90.9 | 94.1 | 97.2 | 92.6 | 57.1 | 90.6 | 87.1 |

Separate attributes by direction: rows 69.5, columns 72.0, diagonals 60.1, antidiagonals 50.9. Both wrong by layout: 3 to 7% with single objects, 21 to 27% in the grids. The training loss reaches 0.00 at 75%, so
the models are short of data and not of capacity.
