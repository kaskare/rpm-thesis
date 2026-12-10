# Thesis plan: symmetries as inductive bias (2026-10-28)

**Claim.** Building the task's symmetries into the model, rather than leaving them for the data to teach:
1. reduces the training data needed;
2. raises accuracy at a fixed number of weights;
3. generalizes to transformed puzzles and to settings not seen in training.

Expressivity is not a claim: a built-in symmetry removes functions; it never adds any.

## 1. Definitions
A symmetry σ acts on a puzzle and on its answer. A model has σ **built in** when it maps σ(puzzle) to
σ(answer) by construction. In a PyNeuraLogic template this holds when σ only renames constants the template
does not name (theorem, notes §21.2). Which σ the data has: notes §22.

**Three kinds of σ, by what σ does to valid puzzles.** Only the third can cost a built-in model accuracy.
This corrects an earlier claim: tying columns 1 and 2 does *not* make Progression unlearnable.

| kind | σ maps a valid puzzle to | examples | building σ in |
|---|---|---|---|
| data symmetry | a valid puzzle, answer moved along by σ | rows 1 ↔ 2 (I-RAVEN), L-R / U-D components, size ↔ colour (I-RAVEN-X) | free; the data no longer has to teach it |
| out of support | an invalid puzzle (never seen) | columns 1 ↔ 2 for Progression; middle columns for Progression and Distribute; rows 1 ↔ 2 for 3×10 Distribute | costs no representational power and removes shortcuts (§21.5); the needed function may be harder to learn |
| conflicting | a valid puzzle, but the built-in model moves the answer the wrong way | invariance to value reflection, where the data needs equivariance | a hard ceiling, computable from the data |

## 2. Models: graph × symmetry
To credit a gain to symmetry rather than to the facet model's sparser graph, cross the two:

| | all-to-all graph (torch, GPU) | facet graph (PyNeuraLogic) |
|---|---|---|
| **symmetries named** | A. facet-level GNN, absolute labels | C. facet model with the symmetries named, one switch each |
| **symmetries built in** | B. facet-level GNN, relative labels | D. facet model (current) |

- **A and B (new).** These replace the object-level GNN with attribute-level nodes:
  - one node per (object, attribute);
  - one node per panel component for count and occupancy;
  - query nodes for the missing panel.

  All nodes are connected to all others.
  - A names everything: row, column, slot, component and attribute one-hots per node.
  - B has the facet model's symmetries and no more:
    - node flags for "question row", "query" and "component asked for";
    - edge labels for same row, same slot, same attribute and same component;
    - columns stay named, as in the facet model;
    - row index, component and attribute are never named. Weights are shared across attributes, and
      messages are tagged by whether both ends are the same attribute.
- **C.** One switch per symmetry:
  - rows: separate rules for r1 and r2 instead of `full(Rw)`;
  - components: separate rules for k0 and k1;
  - attributes: `--per-attr-weights`, which exists.
- A vs B and C vs D measure the symmetry; A vs C and B vs D measure the graph.
- **References (done):** the object-level MLP and GNN (notes §23).

## 3. Experiments
**E1. Accuracy at the facet model's weight count.**
- Models: A–D plus the references.
- Data: I-RAVEN and I-RAVEN-X 3×10, values 0–50; then values 0–100 and 0–1000.
- Already have (§23): D beats the references at equal weights and at 64×. The capacity sweep shows weights
  alone do not close the gap.
- Running: regularized references (§23.3).

**E2. Training data.**
- Learning curves for A–D and the references, at 300 / 1000 / 3000 / 6000 training puzzles (per layout on
  I-RAVEN).
- Prediction: a built-in data symmetry shifts the curve left, and the gain shrinks with more data. The early
  ablation (§18.3: shared vs separate attribute weights within noise at 2000 puzzles) may hold only at full
  data.

**E3. Generalization.**
- **Transformed test sets.** Apply each data symmetry to the unseen puzzles: rows 1 ↔ 2, swapped components,
  swapped size and colour values. A built-in model answers identically (check numerically, as in §21);
  measure the drop for the others. Existing checkpoints only, no training.
- **Learned vs built in.** Row-swap augmentation on the references (queued, §23.3) against B and D.
- **Transfer across layouts.** For example, train without U-D and test on U-D. First check that the
  position channel allows it: U-D uses slots 16–17, never seen in L-R.

**E4. Predictions from the symmetry analysis.**
- **Operand order for I-RAVEN-X Arithmetic** (§22.4).
  - Arithmetic is symmetric in columns 2..n−1 for plus and minus alike. The same swap is out of support for
    Progression and Distribute, so building it in costs them nothing.
  - Implementation in D:
    - replace the `col(P, c_j)` facts with roles first / middle / last;
    - the middle columns enter `rel` and `ans` through one rule with a panel variable;
    - the facet layers get one weight set per role pair.
  - Run plain and with content copy gates; per-panel gates name panels and would break the symmetry.
  - Prediction: Arithmetic exact rises (now 18.6 plain, 30.2 with copy links at 0–50); the other rules are
    unchanged.
- **Wrong symmetries.**
  - Columns 1 ↔ 2 tied (I-RAVEN), out of support for Progression. Prediction: no ceiling; at most slower
    learning or lower accuracy at a fixed size.
  - Value-reflection invariance: v and max − v get the same code (I-RAVEN-X), which conflicts with the data.
    Prediction: about 50% exact on Constant, Progression and Distribute values; Arithmetic unaffected.
  - *Built 2026-11-08* on I-RAVEN-X 3×3 (cheaper than I-RAVEN, same rows of three): `--columns tie12` and
    `--fold-values` in `core/pynl/bench_hub_grounding.py`, both exact with random weights. The fold's caps from the data:
    54.4 / 56.0 / 55.0 exact (only answers at the middle value survive). Jobs 11978039, 11978041–42, 11978387–88, `jobs/pynl/submit_wrong_symmetry.sh`;
    results in `docs/RESULTS.md` §7. *Done 2026-11-08:* tie12 98.6 (95.1) against 99.2 (92.7), no ceiling; fold 46.6
    (13.4), 50–53% of attribute values exact, just under the caps (FINDINGS 36).

## 4. Order of work
1. E4 operand order for Arithmetic (notes §24): plain run done, Arithmetic exact 18.6 → 40.5%; the rest
   running. E4b, the recursive row fold (§25), is running too, with row-length transfer (E3).
2. E3 transformed test sets on the existing checkpoints.
3. A and B, the facet-level torch GNNs.
4. C, the facet model with symmetries named.
5. E2 learning curves over A–D.
6. E4 wrong symmetries.
7. E3 transfer across layouts, if the feasibility check passes.

## 4b. Plan after the meeting of 5 November 2026
Transcript (local only, git-excluded): `docs/private/meeting_2026-11-05_transcript.md`. In order of work:

**M1. Correct the row-fold claim (now).** The meeting heard that the fold, trained on 3×10, works on 3×100.
Measured (§25): its weights load on any row length (304,712 at rows of 5, 10 and 20), but trained on rows of
10 it matches 53.8 / 55.1% on rows of 5 / 20 and keeps only Constant. Rows of 100 were never run. Tell the
supervisor, with M2 as the plan to make it true.

**M2. Row-length transfer for the fold.** *Parked 2026-11-06 at the user's request, after M2.1 showed no transfer:
no further row-length runs (M2.2 and M2.3 not run); the results so far stay as they are.* The point the supervisor valued most: one
lifted rule unfolds onto rows of any length. It is a hybrid of a relational GNN and a recurrent network,
which fixed-size networks cannot be. Make it measured:
1. **Mixed lengths.** Train the fold, and column roles for comparison, on rows of 5 and 10 together. Test on
   rows of 20. The data exists: `data/iravenx/center_single_shuffle_n_{5,10,20}_maxval_50.json`, 10,000
   puzzles each. Code: `bench_hub_grounding.py` sets the row length once for the whole run (`configure`), so
   the row length must become per puzzle (`puzzle_facts`, `facet_facts`, `load_iravenx`). Prediction: if the
   cause is the single training length, rows of 20 rise well above 55%. The linear toy fold
   (`notebooks/symmetry_briefing.ipynb` §1) sums rows of 20 exactly after training on rows of 3–5.
   *Done 2026-11-06 (jobs 11961921–22, notes §25): no transfer.* Rows of 20: fold 47.7, roles 54.0, against 55.1
   and 50.1 after rows of 10 alone; only Constant carries over.
2. **Warm start.** Start from the 3×10 checkpoint, train on rows of 20, and compare with the same run from
   scratch: does learning 3×10 first make 3×20 cheaper? Needs a flag that loads `template_best.bin` before
   training.
3. **Rows of 100**, only if step 1 transfers. In IBM's generator Progression needs values above 2·(n − 1),
   so rows of 100 need values 0–200 at least. The thermometer codes, and with them the weights, depend on
   the value range, so the 3×10 and 3×20 training sets must be generated at that range too. Arithmetic over
   99 operands below 200 is mostly zeros, so report it apart.

**M3. Reflection as a relation (left-right ↔ up-down).** Suggested in the meeting: rather than sharing
weights by construction, write one reflection relation with the axis as an argument (horizontal,
vertical), so one rule with one set of weights serves both layouts.
- **Today:** the attributes already have this symmetry, because the template names no layout. Trained
  without up-down, the facet model matches 99.1% on it (RESULTS, "Transfer to an unseen layout"). But the
  position channel names its 22 slots (left-right 14–15, up-down 16–17), so exact on the unseen layout is 0.
- **Plan:**
  - write the slots of the two layouts as (axis, first / second);
  - check on random weights that renaming horizontal ↔ vertical leaves the output unchanged (§21.2);
  - rerun the unseen-layout test.
- **Prediction:** exact on up-down rises from 0, and matched stays near 99.

**M4. Arithmetic: numbers as objects (an experiment, then writing).** The supervisor's picture:
- numbers live in the same relational domain as the objects;
- an attribute hops to a number object, which knows `next` and `plus` (1 + 2 = 3);
- information goes from circle to 1, then to 3, and back to the circle, the way a GNN passes messages.

**The value-axis model (§27) has the parts of it:**
- values as constants (the number objects), with the hop `x(P, A, V)`;
- neighbouring values (`off`, which includes next);
- `plus` facts as background knowledge, which Šourek et al. (2021) allow in a template.

**It also has more:** the Arithmetic rule itself, with no weights.
- the running sum along a row (`acc`);
- the check that a complete row's last value (or its first) is the sum of the others (`pchk`, `mchk`);
- the plus and minus answers (`sa`, `ma`).

So its Arithmetic 100 shows that the rule works when given. It does not show that a model learns to use `plus`.

**The new test:**
- **Model:** the value axis with the `plus` facts but without `acc`, `pchk`, `mchk`, `sa` and `ma`. Learned rules pass
  messages from a panel's value through `plus` to other values and back to panels.
- **Compare with:** the value axis without `plus` (Arithmetic 11.1) and with the rule given (100).
- **Prediction:** open.
- *Built 2026-11-05* (`value_axis.py --learned-plus`, notes §27): a learned recurrence whose state at a value
  moves to the next panel through `plus`, adding or taking away that panel's value. The grounding alone nearly
  gives the rule: on 3×10 the + / − paths reach 5.7 values at the end of an Arithmetic question row, always
  including the answer. `--state-next` also lets the state move along `next`, so it reaches most values and the
  weights must find the `plus` steps; that is the real test. Jobs 11962269–72 (3×10 and 3×3). 3×3 done:
  Arithmetic 98.8 (plus steps only) and 99.8 (also along next), written up in `docs/ARITHMETIC.md`. 3×10 done:
  Arithmetic 100 and 88.7, values 0–100 carry over, other row lengths do not. `--peano` derives `plus` from the
  zero and `next` (two rules, no weights); same outputs as the table (2026-11-06), and from scratch on 3×3
  Arithmetic 99.6 and 100 (jobs 11962979–80).

**Writing:** reasoning over entities taken from background knowledge. `plus` is a three-way relation (a
hyperedge), which a GNN on pairwise edges does not have.

**M5. Arithmetic: the math (writing).** Read `docs/READING_LIST_arithmetic_symmetry.md` (Baez, *Torsors Made
Easy*, first), then write the section in plain words:
- Attribute values form an affine line, a torsor of the shifts: differences mean something, the zero does not.
- Constant, Progression and Distribute survive shifting every value, so a convolution along the values
  (shift-equivariant, no origin) expresses them.
- a + b = c does not survive the shift: it needs the zero.

The notebook's checks back each step: the shift test p + q = 1, the convolution's bound, and the moves
(s, t, s + t). Write it only once it is clear.

**M6. Background and scope (writing).**
- Background chapter from geometric deep learning (Bronstein, Bruna, Cohen & Veličković 2021, and the slides
  from the meeting): symmetry groups and equivariance first, then the neurosymbolic version, weight sharing
  in a template as a symmetry (§21.2).
- The core holds without the LLM benchmark (`llm/`): keep it optional.
- Thesis material by theme: the symmetries; the encodings (thermometer codes, values as constants); the
  levels of abstraction (facet model, column roles, row fold, value axis).

**M7. For the next meeting.** A short presentation of the ideas and results, built from the briefing page.

**Order:**
1. M1 now.
2. M2.1, the code change and then the mixed-length run (done, no transfer). M2 parked after it.
3. M3.
4. M4's test (done).
5. M4–M6, writing alongside the runs.
6. M7 before the next meeting.

**End to end with a ViT recognizer** (2026-11-08, user's choice over the ResNet-18 frontend). The black-box ViT's
architecture (`core/baselines/train_baseline.py`: patch embedding, position embeddings, `vit_blocks`) reading one panel
and naming its objects: one query token per universal slot, one shared head for occupancy, type, size and colour
(`core/frontend/train_vit_recognizer.py`, width 64, 325,718 weights, against the black-box ViT 64's 335,038). The same
backbone then appears twice: as a black-box solver (79.1 matched at width 64, 93.4 at 224) and as perception for the facet
model. Mapping to the facet model's input: hard (an object where P(occupied) > 0.5, argmax attributes), and soft
(thermometer bit k = P(value ≥ k), the facet code's own meaning). Candidates go through perception too. Trained on
2000 puzzles per layout (224,000 panels), picked on val 0–299, scored on val 300–1299 and once on test. Jobs
11978381–83 (`jobs/frontend/submit_recognizer.sh`); the facet scoring on perceived panels is still to write.

**Limitations to state in the thesis** (2026-11-08): PyNeuraLogic's memory and time. The largest facet runs peak at
327–344 GB and 15–16 hours on CPU (values 0–1000 with copy links; all seven I-RAVEN layouts with content gates),
where the torch baselines of the same size train on one GPU; grounding keeps every puzzle's network in memory and
training updates one puzzle at a time. Table: `docs/RESULTS.md` §9, "Compute cost".

## 4c. General priors vs generator priors (2026-11-09)
Every prior here was chosen by reading the generator. Sort each one by where it comes from, and price it with the
three kinds of §1 (thesis outline 3.6 and Ch 7, which has the full table and Chollet's quotes):

| prior | kind |
|---|---|
| objects as nodes; the same rule in every row (rows 1 ↔ 2); any attribute can carry any rule; only value differences matter | **general**: what a person brings |
| `plus` (or the zero and `next`) | general on small numbers: Chollet 2019 (§II.1.3, §III.1.2) puts addition and subtraction of small numbers in Core Knowledge, quantities below about 10 in ARC; 3×10 with values 0–50 is past that |
| rules along rows only; the two components of left-right / up-down; the fixed attribute list and value range; middle columns as operands (column roles) | **generator**: read from how RAVEN is built |
| one step per column (row fold); the answer may be a context value (copy links) | mixed |

- **Suggestive pattern:** the general priors carry the largest prices (value shift about 60× the data; `plus` on sum
  4.7 → 97.6 at 100 puzzles), the generator priors smaller ones that mostly vanish at full data.
- **Not priced:** "rules along rows only", in every model. Cheapest test: transpose I-RAVEN's unseen puzzles and score
  the existing checkpoints, no training. Not run; only if the user asks.
- **Claim it supports:** RAVEN-family scores are bought with priors or with data, partly with the generator's own
  structure (Chollet §III.1.3 names this risk for generated tests). Nothing about human tests. How loudly to say it
  in Chapter 1 is the user's choice.

## 4d. Plan after the supervisor's feedback (2026-11-28)

What is left: four last experiments in this order, two more only if time is left, and a text built on one frame. Not
to be done any more: further facet variants (beyond the one in item 1), the ViT, pixels, doubling and scaling. The
feedback itself is in `docs/private/` (git-excluded).

### What already exists, found while planning

| item | what exists | what is missing |
|---|---|---|
| 1. plus in the main model | The value axis with `plus` used by learned rules (`value_axis.py --learned-plus`, job 11962269) gets 100.0 (100.0) on 3×10, values 0–50, Arithmetic exact 100, one seed. But it is a separate test bed: it is also given features in the shape of the rules (counts per value, distinct values, overlap with the question row), and it is compared only with itself. The main model's Arithmetic exact is 18.6 (one run), 20.7 ± 2.2 over three seeds; with column roles 39.6 ± 1.3. | The main model itself with the value axis and `plus`, without the rule-shaped features, three seeds. |
| 2. larger values | That value-axis checkpoint, trained on 0–50, was already scored on 0–100: 99.2 (99.0), Arithmetic 100 (`docs/ARITHMETIC.md`, "On 3×10"). The data for 0–100 and 0–1000 exist (`data/iravenx/`). The facet model cannot transfer as it is: it reads a thermometer code with a weight per bit, and the bits above 50 were never trained. | The same test for item 1's model, with predictions written first, and 0–1000 if the grounding fits. |
| 3. seeds | Three seeds: the facet model on 3×10 (named columns, column roles, row fold), Chapter 6's small-data comparisons, the twins. Two: the MLP and the object GNN at 6000. One: the facet model, GNN A and GNN B on I-RAVEN, the whole learning curve below 6000, the held-out Progression on size, the row swap on 3×10, the ViT. | See item 3. |
| 4. the MLP | The 87.1% is the "predictive" MLP of Hersche et al. (2023, Learn-VRF; arXiv 2401.16024, Appendix A and B), cited in ARLC's Table 2: one MLP per attribute, on one-hot distributions of panel-level attribute values, three hidden layers of 1024 with layer norm, 50 epochs at learning rate 1e-4 and batch 32, one run; each MLP predicts a distribution over its attribute's values, and the eight candidates are scored against it by cross-entropy. Table 2 gives 300k weights, which does not fit three layers of 1024 (see item 4 below). Per layout 97.6 / 87.1 / 61.8 / 99.4 / 99.4 / 98.7 / 65.6. Ours is one MLP over the flat vector of all panels and objects, generating the answer: 72.7 ± 1.2 on test, per layout (seed 0) 94.4 / 46.4 / 38.8 / 91.2 / 87.1 / 95.3 / 61.6. The gap is almost all in the grids (2×2: 87.1 against 46.4). | Answered in part from existing runs (item 4 below). A run in their setup would settle the size question. |
| literature | RESULTS §1 lists ARLC, GPT-4, DeepSeek R1 and the 87.1 MLP; Chapter 5 shows only three pixel solvers (SCL, PredRNet, DRNet). ARLC is trained on 2×2 only and given the attribute labels: checked in `REFERENCE_CHECKS.md` §6 and again today in Table 2's caption, which says the same of PrAE. | A full table in the text, with metric and setting. |

### The experiments, in the supervisor's order

**1. The main model with the value axis and `plus` (3×10, values 0–50, three seeds).**
- *Which model.* The facet model, in PyNeuraLogic, rather than GNN B. Item 2's transfer depends on the grounding,
  `value_axis.py` already has the value axis, `plus` and the learned recurrence in PyNeuraLogic, and a value-axis run
  takes 3–7 h on CPU, so speed is not the bottleneck. GNN B would need a value axis written from scratch in torch.
- *Design* (built 2026-11-28, `core/pynl/facet_axis.py`, jobs `jobs/pynl/submit_facet_axis.sh`). The facet model
  with column roles, written with the value as one more variable. The thermometer input becomes the kernel along
  the values (`off`, one weight vector per offset −2..2). The facets, the role-pair messages along a row, the panel
  summaries, the row relation and the answer are the facet model's at every value; a facet takes messages only at
  the values of its own window, which keeps the grounding to about 26 MB a puzzle. The facet model's context is a
  function of the rows' values, so written with the value it splits into a part at each value (read by the answer
  at the same value) and a part averaged over the values (which tells the rule). The answer is a score per value
  and a softmax. `plus` comes with the learned state of `--learned-plus`. None of the value axis's counts, distinct
  values or overlap. Widths 32, 64, 128 as in the facet run it is compared with: 359k weights with `plus`, 277k
  without (the facet model with column roles: 288k). The number and position channels are left out, since every
  I-RAVEN-X panel holds one object in the centre.
  Risk: without the counts Distribute may fall back to the facet model's 11–23. If it does, counting goes in as one
  more declared background relation, and both versions are reported. It did not: Distribute is 100 at every seed
  without the counts, so no counting relation was added.
- *Runs.* A smoke run, then three seeds at 6000 puzzles, and three seeds of the same model without `plus`, which
  prices the knowledge. Matched and exact per rule on unseen 6300–7299, epoch picked on 6000–6299, one test pass on
  8000–9999 per final checkpoint. Submitted 2026-11-28 at learning rate 3e-4, the facet model's: jobs 12112963
  (plus, seed 0), 12112964 (no plus, seed 0), 12112965 and 12112966 (seed 1), 12112967 and 12112968 (seed 2).
  The smoke run on 500 puzzles (job 12112804) gave 99.3 (99.0) unseen after 5 epochs, per rule
  100 / 100 / 100 / 97.8. With random weights and no `plus` the outputs follow a shift of the values exactly
  (largest difference 1e-16 in all 26–40 puzzles per attribute and shift).
  **Results so far (2026-11-29; RESULTS §15).** Without `plus`, all three seeds finished with their test pass: unseen
  86.6 ± 0.8 matched, per rule 100 / 100 / 100 / 10.3 ± 0.3, test Arithmetic 12.0 ± 0.5. The value shift solves the
  three rules that have it (Distribute 22.9 → 100 over column roles) and Arithmetic falls to the value axis's level
  without `plus` (11.1), so the value axis's split was not the work of its counts. With `plus`, every seed picked
  epoch 5 at 100.0 (100.0) unseen, 100 on every rule. On test it scores 99.98 ± 0.03 (100.0), with 100 on every
  rule at every seed. As in the value axis with `plus` steps only, the grounding nearly gives the rule here. Item 1
  is done.
- *Reported against* the facet model with column roles (39.6 ± 1.3 Arithmetic exact) and named columns (20.7 ± 2.2):
  the same structure, with only the value representation and `plus` changed.
- *Time.* Built and smoke-tested in a day. A run takes about 20 h and 190 GB (0.2 s a puzzle per training pass,
  measured on 20 puzzles), so the six runs at once take about a day. Measured: without `plus` 17.4 h (1 h grounding)
  and 225 GB peak; with `plus` 2.2–3.9 h grounding and 22.8–25.9 h training, 25.6–30.4 h a run, and the same peak.

**2. Larger values: trained on 0–50, tested on 0–100, and on 0–1000 if the grounding fits.**
- *First, from the data:* which steps, offsets and sums occur at 0–100 and 0–1000 that never occur at 0–50. The
  kernel has one weight per offset, and offsets never seen in training have untrained weights.
- *Then the predictions, written and dated before any scoring* (as for the twins). For each rule, which test rows
  are renamings of rows seen in training and so must come out right, which need an unseen offset or step and so have
  no guarantee, and what `plus` guarantees for Arithmetic: a sum up to 100 is computed by the grounding, not by a
  weight.
- *Then score* item 1's checkpoints, no training. At 0–1000 the `plus` table has about 500,000 facts, so a memory
  test comes first. `--peano` derives the same atoms from the zero and `next` by recursion, which keeps the template
  free of any table, though the grounding stays as large.
- *A caution for the text.* The transfer comes from two choices: values left unnamed, and `plus` given. A torch model
  could get the same with a convolution along the values written by hand. So the claim should be that a NeuraLogic
  template states this declaratively, with `plus` even derived by recursion, not that GNNs cannot do it. The same
  holds for the supervisor's remark that only recursion can carry the transfer: the measurement in the first step says how
  much of it the shared kernel already carries.
- *Done 2026-11-29.* The data counts (`analysis/value_range_counts.py`) and the predictions are in
  `docs/ARITHMETIC.md`, "Larger values: predictions", written at 17:04 before any scoring. Progression's steps are the
  same at every range and the kernel's offsets are all trained, so no weight is untrained. Without `plus` the model
  cannot tell gaps larger than 4 apart (exact with random weights, `analysis/stretch_check.py`), so most larger-value
  attributes are renamings of 0–50 ones. Scoring: `jobs/pynl/submit_facet_axis_range.sh` on copies of the six
  checkpoints (`experiments/facet_axis_transfer_ckpts/`).
- *Results, 2026-11-29* (`docs/RESULTS.md` §15, `docs/ARITHMETIC.md`, "Results at 0–100" and "Results at 0–1000").
  Without `plus`: 83.5 (60.3) at 0–100 and 72.2 (56.9) at 0–1000. Constant, Progression and Distribute stay at 100,
  and Arithmetic falls from 10.3 to 6.7 and 0.6. With `plus`: 100.0 (100.0) and 99.97 (100.0), every rule at 100.
  Every prediction held except Arithmetic without `plus` at 0–1000, which came in below the predicted 1–5. Scoring at
  0–1000 with `plus` took 4.2–4.4 h per checkpoint, in four parts, with a peak of about 53 GB. So the caution about untrained weights did not bite
  here: no weight was untrained, and without `plus` the shared kernel carries the transfer by itself for the rules
  that have the value shift. With `plus`, Arithmetic transfers through the grounding of the walk, not through a
  learned table.

**3. Seeds: the main tables in three seeds, matched and exact, the baselines included.** These runs depend on nothing
else, so they can be submitted on the first day and run while item 1 is built.

| table | runs to add | cost |
|---|---|---|
| I-RAVEN, Chapter 5.1 | facet 2, GNN B 2, GNN A 2, object GNN 1, MLP 1, object GNN 16× 2 | facet 14–15 h and up to 420 GB each; torch up to about 10 h each |
| learning curve, Chapter 5.4 (300, 1000, 3000) | facet 6; GNN B, GNN A, object GNN, MLP 6 each | the same number of updates at every size, so about as long as at 6000 |
| held-out Progression on size | facet 2, GNN B 2 | as above |
| 3×10 rows | per-panel gates 2, content gates 2, GNN A 2, GNN B 2 | facet about 5 h and 96 GB each |

About 18 facet runs and 40 torch runs: a few days of queue, mostly the facet runs on I-RAVEN, whose memory limits how
many run at once. Every new checkpoint gets its one test pass, and the tables show mean ± sd for matched and exact.
The ViT stays at one seed (no more ViT runs); only if you want it, two more seeds of the ViT at width 224 and 6000
puzzles, two GPU runs.

*Submitted 2026-11-30*: 14 facet runs and 38 torch runs, seeds 1 and 2, each with the exact settings of its seed-0 run
(checked against that run's `best.json`). Each goes into its own `_s1` or `_s2` folder, so no first run can be
overwritten. Three job scripts gained a seed option for this: `submit_facet_curves.sh` (and `RUN=n6000` for the main run),
`submit_column_roles.sh` (`RUN=copy` and `copy_content`) and `submit_attr_gnn.sh`; `submit_final.sh` takes `SEED` in
place of its table's seed.

| runs | seed 1 | seed 2 |
|---|---|---|
| facet, I-RAVEN at 6000 (`facet_all_w32-64-128_hidden_sK`) | 12122575 | 12122582 |
| facet, held-out Progression on size (`facet_cmp_holdPS_sK`) | 12122576 | 12122583 |
| facet, learning curve at 3000 / 1000 / 300 (`facet_cmp_nN_sK`) | 12122577 / -78 / -79 | 12122584 / -85 / -86 |
| facet, 3×10 copy links with per-panel / content gates (`facet_iravenx_n10_m50_copy[_content]_sK`) | 12122580 / -81 | 12122587 / -88 |
| torch learning curve (MLP, object GNN, GNN A, GNN B at 300, 1000, 3000) and GNN B held out (array tasks 0–3, 6–9, 12–15, 40) | 12122589 | 12122591 |
| GNN A and B, I-RAVEN and 3×10 (`submit_attr_gnn.sh`, tasks 0–3) | 12122590 | 12122592 |
| object GNN 16× (task 19); MLP and object GNN, regularized, I-RAVEN (tasks 12, 13) | 12122594 | 12122593 (tasks 12, 13, 19) |

Task 2 of 12122589 (GNN A at 300 puzzles, seed 1) failed after 7 h: the home file system was briefly full when it
saved its checkpoint. Rerun as 12125588. At about 08:51 on 2026-12-01 the disk was full again, for long enough to stop
even the log writes: GNN A and B on I-RAVEN at seed 1 (12122590 tasks 0 and 1, after 5 h) and GNN B held out at seed 1
(12122589 task 40, after 6 h) failed with empty `best.json` files. Rerun as 12127557 (tasks 0, 1) and 12127558 (task 40).
A third time at about 11:27 it stopped GNN A and B at 3000 puzzles, seed 1 (12122589 tasks 14 and 15, after 9 h), and every queued
task that started in the next few minutes, the reruns included, failed at once because SLURM could not open its log.
The cause is not known: the file system has 30 TB free and `quota` cannot reach it, but the files belong to the group
k13136, which about 30 users share, so a group quota is the likely limit. The 21 torch runs left were resubmitted with
their run directories and logs on `/mnt/personal/kassyask` (`rpm_runs/`, `rpm_logs/`); each run directory under
`experiments/baselines/runs/` is a symlink there, so every tool finds it as before. The partial directories of the dead
runs are in `rpm_failed/`. Jobs 12128968 and 12128977 (learning curve, seed 1, tasks 2, 14, 40; 15), 12128969 (seed 2, tasks 8, 9,
12–15, 40), 12128970 and 12128971 (GNN A and B, seed 1 tasks 0, 1; seed 2 tasks 0–3), 12128972 and 12128973 (final,
seed 2 tasks 12, 13, 19; seed 1 task 19).

*2026-12-01*: the facet runs at 300, 1000 and 3000 puzzles, held out, and the 3×10 copy links are done and in RESULTS
(§1, §3, §4, §5, §14, held-out section). The 3×10 copy-link checkpoints had their test pass (job 12125590). The learning
curve and held-out runs are scored on unseen puzzles, as their seed 0 and Chapter 5.4 are, and the facet curve also end
to end through the recognizer of the same size (jobs 12125596–99, 12125893–94). The two runs at 6000 puzzles were
scored end to end on unseen (jobs 12125983, 12125985), reproduced their records, and then had their test pass (jobs
12127393–94): 96.9 ± 0.4 (68.2 ± 1.1) on unseen, 97.0 ± 0.3 (67.6 ± 1.0) on test, 96.8 ± 0.3 (67.3 ± 1.0) end to end
on test. Every facet run of item 3 is done; the torch runs are still in the queue. The torch 3×10 runs stay on unseen:
`test_eval.py` reads I-RAVEN only, and their seed 0 had no test pass either.

*2026-12-02*: 18 of the 23 torch runs are done, none failed again, and they are in RESULTS (§1, the learning curve, the
held-out section) and SYMMETRY_RESULTS (§7, the held-out rows). Three seeds now: MLP regularized 72.4 ± 1.0 (28.1 ± 2.7)
and object GNN regularized 90.3 ± 0.9 (54.7 ± 1.6) on I-RAVEN; GNN A 96.6 ± 1.4 (34.5 ± 6.4) and GNN B 86.5 ± 2.3
(5.6 ± 3.2) on 3×10; the learning curve at 300 and 1000 for every torch model, and at 3000 for all but GNN B; GNN B held
out 84.7 ± 0.6. Still running: GNN A and B on I-RAVEN, seed 2 (12128971 tasks 0, 1), the object GNN 16×, seeds 1 and 2
(12128973_19, 12128972_19), and GNN B at 3000, seed 1 (12128977). GNN B's I-RAVEN seed 1 is 94.8 (61.5), two points under
its seed 0, so the Chapter 5.1 order of facet and GNN B waits on its seed 2. Test pass of the MLP and object GNN seed 2
and GNN A and B seed 1 (job 12137182, each reproduced its unseen record first): on test over three seeds MLP regularized
73.0 ± 0.9 (27.8 ± 2.6) and object GNN regularized 90.5 ± 1.0 (54.6 ± 1.6); GNN A seed 1 95.77 (64.26), GNN B seed 1
94.64 (61.12). In RESULTS §1's test table.
By 21:00 the last five runs had finished, so every torch run of item 3 is done. Over three seeds on unseen: GNN B 95.8 ± 1.0
(64.7 ± 3.2) and GNN A 95.1 ± 0.6 (62.4 ± 1.5) on I-RAVEN, the object GNN 16× 92.5 ± 2.0 (62.4 ± 2.7), GNN B at 3000
96.1 ± 0.8 (66.8 ± 1.8); the facet model leads GNN B by 1.1 matched and 3.5 exact (seed 0 alone: 0.5 and 1.2). GNN B
loses 2.7 ± 2.4 held out against 3000 puzzles, the facet model 0.5 ± 1.5. Still to come: the test pass of GNN A and B
seed 2 and the object GNN 16× seeds 1 and 2 (job 12140724), and GNN B's 6000 runs scored per rule for the held-out
table (job 12140725). Both done at 22:55, every checkpoint reproduced first: on test over three seeds GNN B 95.8 ± 1.1
(64.5 ± 3.4), GNN A 95.2 ± 0.6 (62.5 ± 1.7), object GNN 16× 92.3 ± 1.8 (62.2 ± 2.7), so the facet model leads GNN B on
test by 1.2 matched and 3.1 exact. Held out against 6000 puzzles GNN B loses 1.6 ± 2.6, the facet model 2.1 ± 1.5.
**Item 3 is complete**: no cell of RESULTS or SYMMETRY_RESULTS is pending. The thesis chapters (5.1, 5.4, the held-out
section, the copy-link exact numbers) still quote seed 0.

Expected times, from the seed-0 runs: facet 2–4 h at 300 and 1000, about 9 h at 3000 and held out, about 12 h at 6000.
Every new checkpoint then gets its one test pass. The end-to-end columns (Chapter 5.1 and 5.4) can be scored on the
new facet checkpoints through the existing recognizers.

**4. The MLP: partly size, partly the attribute structure (answered in part from existing runs, 2026-12-03).** The
feedback asked whether the gap is a different setup or an under-tuned MLP. It is some of both, and the runs of notes
§23.4 and RESULTS §4 already show most of it. The paper was read again for this (arXiv 2401.16024v1, Table 2,
Appendices A and B).
- *Size.* Our MLP was sized to the facet model's weights (264k) on purpose. Regularized, on unseen I-RAVEN puzzles, it
  reaches 72.0 (27.5) at 1× (two seeds), 79.4 (40.4) at 4× and 81.2 (46.1) at 16× (one seed each). So about 9 of the 15
  points between 72.0 and 87.1 come with weights alone. How large the published MLP is remains unclear: Table 2 gives
  300k weights, but Appendices A and B give three hidden layers of 1024 per attribute, and the two 1024 × 1024 matrices
  alone are 2.1M for each attribute. The paper does not say how it counted.
- *Attribute structure.* By layout, our 16× MLP is within 3.3 points of theirs on the four single-object layouts
  (97.5 / 96.1 / 97.9 / 99.3 against 97.6 / 99.4 / 99.4 / 98.7) and 9.1 above on O-IG (74.7 against 65.6). The rest,
  about 6 points of the average, is in the two grids: 57.8 against 87.1 on 2×2 and 45.2 against 61.8 on 3×3. There
  ours must follow each object slot through one flat vector, while each of theirs gets its attribute's value per
  panel: the attribute structure of the ladder's third rung, against our MLP's first.
- *Not the output.* Both predict the answer and pick the candidate closest to the prediction: theirs by cross-entropy
  per attribute, averaged over the attributes; ours by the nearest values (matched).
- *Their setup, rerun (2026-12-03, asked for at the meeting so the two MLPs line up in the text).*
  `core/baselines/learnvrf_mlp.py`, `jobs/baselines/submit_learnvrf_mlp.sh`, job 12145072, three seeds. What the paper
  states is followed as written: one MLP per attribute, 3 × 1024 with layer norm, lr 1e-4, batch 32, 50 epochs, the
  lowest validation loss, cross-entropy against each candidate averaged over the attributes. What it leaves open
  (its code link is dead) is filled as follows. Input: the eight context panels' PMFs. A panel's PMF: the histogram of
  its objects' values; in I-RAVEN a component's objects differ only under Constant, where RAVEN draws each object's
  value at random, so elsewhere it is one-hot. Number: one-hot count. Position: one-hot over the occupied set (PrAE's
  representation, 512 classes in 3×3). One MLP per layout, component and attribute; ReLU, Adam, no weight decay.
  Our splits (train 6000 per layout, selection val 0–299, unseen val 300–1299), the test split once.
  **Result:** 94.7 ± 0.1 unseen and 94.6 ± 0.1 on test (three seeds; per seed unseen 94.64 / 94.69 / 94.83, test
  94.79 / 94.64 / 94.50), with 89.5M weights in 39 MLPs. By layout (unseen): 96.7 / 94.9 / 82.6 / 97.9 / 96.6 / 97.8 /
  96.4, against the published 97.6 / 87.1 / 61.8 / 99.4 / 99.4 / 98.7 / 65.6. So the rebuild does not reproduce 87.1;
  it overshoots it by 7.6 points, all in the grids and O-IG (+7.8, +20.8, +30.8), while the single-object layouts are
  0.9 to 2.8 points below theirs. The paper's unstated choices (how grid panels and position enter) must differ from
  ours; which ones cannot be told without their code. Most MLPs keep an early epoch (3 to 7; size up to 45), as
  expected of 2M weights on 6000 puzzles. Reading: the setup, not the learner, closes the gap. Given each attribute
  per panel and per component, an MLP comes within 2.3 points of the facet model (96.9 ± 0.4 unseen, 97.0 ± 0.3
  test), which stays ahead on 3×3 (88.3 against 82.6) and the single-object layouts, with 1/336 of the weights. The
  decomposition into components and attributes is itself a choice of what to name, made here by hand outside the
  model.

**5. Small to large by recursion (asked for at the meeting of 2026-12-03 as optional; first run 2026-12-06).** Train on
short rows, score on longer ones with no further training. `core/pynl/row_recursion.py`, `jobs/pynl/submit_row_recursion.sh`,
job 12156002, RESULTS §16. A new small template (37 weights), because the facet models name column roles and average
over the middle columns, and fail on other lengths (RESULTS §2). Every row-level computation is one rule applied along
`next` with the same learned weights at each step: a step chain (Constant, Progression), a running sum each way
(Arithmetic) and a value set (Distribute). The question row's last panel is called `q` at every length, so nothing
names n. Trained on rows of 3 (values 0–50, new data from IBM's generator), scored on rows of 3, 4, 5, 10 and 20.
- Constant, Progression and Distribute: 100 at every length, every seed. The traced step recursion sits on its fixed
  point after one step (the same value at every panel), so repeating it changes nothing.
- Arithmetic: seed 1 is 100 at every length; seeds 0 and 2 fall on long rows (rows of 20: 28.0 and 20.9). The sum chain
  itself still reaches the answer with a stable value. What fails is the Distribute evidence: long Arithmetic rows in
  I-RAVEN-X are mostly zeros (the operands of a sum below 50 spread over 19 columns), so most of their values are
  also in row 1 (measured: 7% on rows of 3, 79% on rows of 20, against 100% for Distribute), the share that signals
  Distribute is high, and row 1's values win. That is a change in the data with
  length, not in the recursion, and rows of 3 do not tell the weights how much to trust that share (seed 1 learned
  to trust it less).
- Not done: a Distribute signal that is not fooled by repeated values (the share of equal neighbours, say). It would be a
  change made after seeing the transfer data, so it would have to be reported as a second version.
- *2026-12-06, later.* Decided: the length models take no average and no pooling of any kind. Row recursion v2
  (`core/pynl/row_recursion_v2.py`, job 12156366, three seeds) does everything along `next`: the row's values as a
  walk, the Distribute evidence as an all-or-nothing walk (every value in row 1, none repeated), the two complete rows
  named. It is scored on rows of 3, 4, 5, 7, 10, 15 and 20 at 0–50 (7 and 15 new, never used for the diagnosis) and
  on 0–100 and 0–1000, so it is also the test of one model for both kinds of transfer. Reported apart from v1.
- *Pruned 2026-12-06* (notes of that day, "Pruning the week"; `archive/pruned_2026-12-06/`): the facet model with a
  learned vector per value, facet digits v1, and the scoring of the pooled no-column-average facet model on larger
  values. The no-column-average facet model's own length run (job 12156191) finishes as a comparison only.
- *Result 2026-12-06.* v2 gets 100 on every rule, every file and every seed: rows of 3 to 20 at 0–50, and values up to
  1000 (RESULTS §16). The rules are written in and only their weighting is learned, so in the thesis it goes with the
  value axis as a demonstration that structure carries the transfer. The no-column-average facet model fits rows of 3
  only (55–63 matched on longer rows, Arithmetic 0–28). Item 5 is done.
- *Result 2026-12-07.* The learned versions on the facet kernel: v3 (learned checks with first/last flags) 56.4 matched
  on rows of 20, v4 (the same check at every position, an end check, checks that can be exactly 1) 88.1, three seeds,
  no pooling. Decided: stop at v4. Its remaining decay (one rule per seed) is reported, not chased.

### Only if time is left
- Number and Position by the same recipe: slot atoms with a cyclic `next` over the slots, `plus` on the counts.
  Half of it exists: `core/pynl/value_axis_iraven.py` (job 11932368) has the slots as constants on a ring, the count
  as a fourth attribute and `plus` on it, on all seven I-RAVEN layouts, 99.3 (75.1) at 6000 puzzles. But its rules
  are given (weight-free sums and checks, slot descriptors as facts), and it is not the facet model.
- A-I-RAVEN (Małkiński and Mańdziuk): the regimes with rules on attributes held out from training. Their generator
  has to be run first.

### The text
1. **One frame.** A NeuraLogic template sets a reasoner's inductive bias with three choices: what it names (the
   structure, a node per attribute of each object, much as a GNN), what it leaves unnamed (variables, whose
   symmetries come with the grounding), and which background relations it adds (`plus`, `next`, possibly derived by
   recursion), which give symmetries the data does not. Into Chapter 1's contributions, Chapter 3 and Chapter 8.
   GNN B becomes one more implementation of the same design, and a positive result: the bias carries over. Section
   5.5 ("not the framework") is rewritten in that light.
2. **Orbits as the accounting:** how much data each choice saves, where the ceiling is, what carries over to a larger
   problem. Plain language in the main text, with the temperature example; the group theory (torsors and the like)
   goes into footnotes or the appendix.
3. **Three demonstrations, one per choice,** as the spine of the results:
   - structure: I-RAVEN and data efficiency (Chapter 5);
   - symmetry: Progression on size held out from training, and the shortcut when rows are exchanged on I-RAVEN-X
     (Chapter 6);
   - knowledge: Arithmetic through `plus` on I-RAVEN-X, and the transfer to larger values (Chapter 7, which keeps the
     twins as the worked example of the accounting, then items 1 and 2).
4. **A comparison with the literature,** every number checked against its paper, with the metric (selection among
   eight, our matched, our exact) and the setting (attribute labels or pixels, layouts trained on, whether
   candidates or rule labels are seen):
   - I-RAVEN, from ARLC's Table 2 and the papers themselves: NVSA 88.1, ARLC 92.4 / 92.6 (2×2 only), PrAE 71.1
     (2×2 only), Learn-VRF 79.5, the MLP 87.1, GPT-3 86.5, SCL, and the three pixel solvers already in 5.1. SCL is
     84.3 in ARLC's table and 95.0 in its own paper, so the table says where each number comes from.
   - I-RAVEN-X, from Hersche et al. (2024) and arXiv 2510.17496: ARLC learned and programmed, GPT-4, DeepSeek R1.
5. Then, as planned before: the consistency check of every number, the LaTeX, the listening files.
6. *Status 2026-12-07.* Items 1 to 4 of this list are in the drafts and the LaTeX (notes of 2026-12-07, "The thesis
   text brought up to the final-phase results"): the frame in 1.2, 3.3, 5.5 and 8.5; the three seeds in Chapters 5
   and 6; the knowledge demonstration as Section 7.9; the literature table in 5.1; the recursion as Appendix E.3.
   Left: the consistency check of every number, the listening files, the Overleaf compile.
7. *2026-12-10.* The number check is done (`docs/thesis/NUMBER_CHECK.md`): no wrong number found; the E.3 means went
   into RESULTS §16 and one sentence of 7.10 now says which count it quotes. Left: the listening files, the Overleaf
   compile, and the examiner's read of the whole draft.

### Order
1. First day: submit item 3's runs; start building item 1; set up item 4's run.
2. Item 1: smoke run, then the six runs. While they train: item 2's measurement and predictions, and the literature
   table, which needs no compute.
3. Item 2's scoring, item 4's result.
4. The text: the frame, the three demonstrations, the numbers from items 1–4.
5. The extras, only if time is left.

## 5. Already in the notes
| evidence | where |
|---|---|
| theorem: renaming unnamed constants preserves the model | §21.2 |
| breaking the row symmetry (per-panel gates) let a shortcut in: Distribute 98.3 → 39.5 after a row swap; content gates restore it (94.9) | §21.5, §21.6 |
| which symmetries I-RAVEN and I-RAVEN-X have | §22 |
| facet model vs MLP and all-to-all GNN, equal weights and 4×–64× | §23 |
