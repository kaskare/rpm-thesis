# The working conversation with Claude, compacted (6 November to 11 December 2026)

This is a compact record of one long working session, which was compacted 23 times along the way. It goes back to 6
November 2026, the start of the session's transcript; what came before (September and October) is told briefly from
`docs/FINDINGS.md`. Numbers are matched % unless said otherwise; every one is in `docs/RESULTS.md` or the files it
points to. The supervisor's feedback and the meeting transcript are private (`docs/private/`) and are not quoted here.

## The thesis in one paragraph

"What a Symmetry Is Worth: Pricing Inductive Bias in Relational Models of Raven's Matrices", a CTU FEL master's
thesis, due early January 2027. A PyNeuraLogic template sets a model's bias by three choices: what it names (the
structure), what it leaves unnamed (the symmetry, which then holds exactly by the renaming theorem), and which
background relations it adds (knowledge such as `plus`). The facet model, a generative graph model with a node per
attribute of every object, answers 97.0 ± 0.3% of the I-RAVEN test split from labels and 96.8 ± 0.3% end to end
(three seeds), against 93.1% for a vision transformer with six times the weights, and 90% against 16% from 300
puzzles per layout. A PyTorch GNN built to the same design gets 95.8 ± 1.1%, so the credit goes to the design. Counting
orbits prices a symmetry before training: the data it saves and the ceiling it sets. Sum and midpoint, two rules
alike in everything but the shift, test this (midpoint 91.0%, sum 6.2% against a counted ceiling of 7.9%, at 600
puzzles). Inside the main model, values left unnamed plus `plus` solve every rule of I-RAVEN-X with rows of 10 and
carry over to values up to 1,000 without training.

## Before this conversation (September and October, from FINDINGS)

- The benchmark and its tools: RAVEN leaks answers through its candidates and I-RAVEN does not; slots come from the XML
  correctly; the data is clean; a list of PyNeuraLogic pitfalls (isomorphic value compression must be off, chain
  pruning, visible selector atoms).
- Perception and symbolic templates: a ResNet-18 frontend reads nearly every panel; symbolic templates with the rules
  written in reach 98.3% on test.
- The facet model (24–26 October): it generates the missing panel instead of choosing it, 97.3% on unseen I-RAVEN.
  Copy links (98.2%), and the finding that per-panel gates learn a shortcut (Distribute 98.3 → 39.5 when rows 1 and 2
  are exchanged on rows of 10) while content gates do not.
- 27–28 October: the renaming theorem (a template is blind to the constants it does not name), which symmetries the
  data has, the torch baselines (MLP, object GNN, attribute GNNs A and B), and the decision to make symmetry as
  inductive bias the thesis topic. Column roles, the row fold, the value axis (values as constants, a convolution
  along them), and a plain ViT end to end.

## 6–8 November: plus, row lengths stopped, the repository reorganised

- `plus` used by learned rules was built and tested; addition can also be derived from a zero and `next` by recursion,
  with identical outputs. Training on two row lengths did not make the row fold length-independent, and the user
  stopped the row-length work ("stop focusing on different row lengths").
- The repository was reorganised into `core/`, `analysis/`, `data_prep/`, `jobs/`, `notebooks/` and `docs/`, and a
  red-team review of the documents went into `red_team/`.
- A ruthless critique of the project was asked for and given. The user decided that Arithmetic results count only
  when the other rules are mixed in; Arithmetic-only runs are diagnostics.
- The rule twins were built: sum (c = a + b) and midpoint (c = (a + b)/2) are equally symmetric, but only midpoint's
  symmetry lies along the convolution. This became the centre of Chapter 7.

## 13–17 November: the drafts, the test pass, and the ladder of priors

- The abstract and introduction, then Chapters 2 and 4 to 8, were drafted in `docs/thesis/`.
- The test split was scored once per final checkpoint: facet 97.19% from labels, 97.03% end to end; the baselines
  confirmed their validation numbers.
- Three seeds of the twins left the result where it was. A scaling kernel and a rule gate were tried on midpoint,
  with predictions written before the runs; the failure at two seeds turned out to be the row descriptor's, and a
  descriptor that reads the steps fixed it. The ladder of priors (weights per value 5.0%, the shift 59.9%, shift and
  doubling 89.2%, scaling 100% on midpoint at 100 puzzles; the linear form 99.8% with no training) went into Chapter 7.
- A short brief and two explainer pages were written for the supervisor, rewritten in plain English for a proficient
  non-native reader with an ML PhD, and an honest assessment of how interesting the thesis is was given.

## 22–26 November: deepen, not widen; the external review

- The user chose to deepen the existing results instead of opening new ones: seeds for Chapter 6's comparisons, the
  transposed puzzles (every facet model falls from about 97% to 45%, as a perfect row-rule solver would), and the data
  factor counted before the runs (the components' symmetry is worth exactly twice the data, the attributes' two to
  three times, and the runs matched).
- Chapter 3's proofs were written in plain words, the LaTeX was set up with a converter from the Markdown, and the
  chapters were combined into files for listening.
- An external review of the drafts led to: the end-to-end learning curve with the recognizer retrained at each size;
  the I-RAVEN-X test pass of Chapters 6 and 7 (nothing moved beyond sampling error; column roles' Arithmetic 39.6 →
  36.0); a black-box reasoner on the recognizer's labels (19% at 300 puzzles, so the structure, not the labels, carries
  the gap); and a schedule bug in the torch trainer, which turned out to affect only 8 runs. Those were rerun, and the
  133 other reruns were cancelled.
- Commit e076801 pushed the drafts, the LaTeX and the figures.

## 28 November – 3 December: the supervisor's final-phase plan

The supervisor's feedback (private) became plan §4d in `docs/THESIS_PLAN_symmetry.md`, four items in his order:

| item | what was done | result |
|---|---|---|
| 1. value axis and `plus` in the main model | `core/pynl/facet_axis.py`: the facet model with column roles, values as constants, with and without `plus`, three seeds | with `plus` 100.0 (100.0) unseen, 99.98 on test, every rule exact; without, 86.6 with Arithmetic at 10.3 |
| 2. larger values | predictions written first, then the 0–50 checkpoints scored on 0–100 and 0–1000 | with `plus` 100.0 and 99.97; without, three rules stay at 100; every prediction held but one |
| 3. three seeds of the main tables | 14 facet and 38 torch runs, all kept; two disk-full events moved the torch runs to `/mnt/personal` | facet leads GNN B by 1.2 points on test; held-out losses within their spread |
| 4. why the published MLP scores 87.1 against our 73 | the MLP rebuilt in the paper's per-attribute setup | 94.6 ± 0.1 on test: the setup, not the learner, explains the gap |

The meeting of 3 December added the frame (the template language chooses symmetries; GNNs are one instance of it, not
the enemy), a literature comparison from published numbers, and an optional item 5: small to large by recursion
along `next`. Explanatory drawings of the facet model with the value axis went into an artifact.

## 6–7 December: small to large by recursion

- The user's ruling: no averages and no pooling of any kind in the length models; information travels only along
  `next`. Standing goal: one model that carries over both to longer rows and to larger values.
- Row recursion v1 (37 weights, still averaging) reached 88.2 on rows of 20 but failed on Arithmetic at two seeds,
  because long Arithmetic rows are mostly zeros. v2 (41 weights, rules written in) got 100 everywhere, rows of 3 to 20
  and values to 1,000. The facet model without column averages, which still pools, fitted only rows of 3. v3 (learned
  checks with first and last flags) reached 56.4 on rows of 20; a trace showed soft passes accumulating and position
  confounded with context. v4 (1,705 weights: one check at every position, a separate end check, checks that can be
  exactly 1) reached 88.1 ± 1.7 on rows of 20, with one rule per seed still decaying. The user decided to stop at v4.
- A week of dead ends was pruned into `archive/`. The branch `iravenx-pynl` was fast-forwarded into `main` (commit
  4808b33). A matplotlib figure set v4 beside the facet model (`docs/figures/v4_vs_facet_axis.png`).

## 7–11 December: the text brought up to date, and the number check

- The drafts gained what the last two weeks produced: three-seed means in Chapters 5 and 6, a literature table in 5.1
  (checked on arXiv; two "given" cells still from memory), the three-choice frame in 1.2, 3.3, 5.5 and 8.5, the new
  Section 7.9 (knowledge inside the main model) and Appendix E.3 (the recursion). The LaTeX was regenerated.
- `analysis/thesis_number_check.py` was rewritten to look numbers up in context. All 2,552 decimal numbers were placed
  or checked by hand; none was wrong (`docs/thesis/NUMBER_CHECK.md`). Commit 9cb0eff pushed everything to `main`.
- Status on 11 December: about 44,000 words of chapters (roughly 95–100 pages, above the planned 70–80) and 14,000 of
  appendices.

## Decisions and standing rules

| rule | since |
|---|---|
| Symmetry as inductive bias is the topic; deepen results rather than widen | 28 Oct, 22 Nov |
| No more row-length work, reopened only for the optional recursion item | 6 Nov, 3 Dec |
| Arithmetic counts only with the other rules mixed in | 8 Nov |
| Rethink the graph's structure before tuning losses or training | a standing preference |
| Predictions are written down before the runs they predict | November |
| Selection puzzles pick the epoch; unseen puzzles are reported; the test split is scored once per final checkpoint | October |
| No pooling in the length models; stop at v4 | 6–7 Dec |
| Every result goes into RESULTS.md, SYMMETRY_RESULTS.md and the daily notes, with model names and versions | November, 6 Dec |
| Plain, natural English with small tables; "end to end", not "from pixels" | throughout |
| Commit and push only when asked, only to the private `origin`, never to IBM's repository, never `docs/private/` | throughout |

## Where things are

- Thesis text: `docs/thesis/` (Markdown drafts), `thesis_latex/` (generated with `thesis_latex/md2tex.py`).
- Open items for the thesis: `docs/thesis/OPEN_ITEMS.md`; reference checks: `docs/thesis/REFERENCE_CHECKS.md`.
- Results: `docs/RESULTS.md`, `docs/SYMMETRY_RESULTS.md`, `docs/ARITHMETIC.md`; findings in order: `docs/FINDINGS.md`.
- Plan: `docs/THESIS_PLAN_symmetry.md` (§4d is the final phase); daily notes `docs/NOTES_2026-12-*.md`.
- Code map: `docs/CODE_INDEX.md`.

## What is left

- For the user: the assignment PDF from KOS, the title, the declaration and acknowledgements, the items marked CHECK
  in `thesis_latex/main.tex`, an Overleaf compile and its log, and the two sources nobody could read (Raven 1938,
  Carpenter 1990).
- For Claude: an examiner's read of the whole draft, cuts to bring the length down (Chapters 3 and 7 are the longest),
  one line on the rebuilt MLP in Chapter 2, the two literature cells to check, and the listening files rebuilt from
  the final text.
- A draft goes to the supervisor before Christmas; submission is in early January 2027.
