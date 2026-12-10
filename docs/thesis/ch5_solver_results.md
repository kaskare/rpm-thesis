# Chapter 5. The solver: accuracy, end to end, and against the baselines (draft, 2026-11-14; three seeds and the literature, 2026-12-07)

Cells are matched % with exact % in brackets. "± sd" is over three seeds; a cell without it is one run.

## 5.1 I-RAVEN, test split

Every model below was scored once on the 14,000 test puzzles, after its checkpoint and all settings were fixed
(Section 4.2). Before its test pass each checkpoint was scored again on the unseen validation puzzles and had to
reproduce its recorded numbers, which all did exactly. The learned relational models and the MLP have three seeds each,
trained with the settings of the first.

| model | weights | given | test, matched (exact) |
|---|---|---|---|
| symbolic template, rules given | 41 | labels, rules, candidates | 98.3 |
| **facet model** | 267k | labels | **97.0 ± 0.3** (67.6 ± 1.0) |
| **facet model, end to end** | 267k + 326k | images | **96.8 ± 0.3** (67.3 ± 1.0) |
| attribute GNN B, the facet model's symmetries | 267k | labels | 95.8 ± 1.1 (64.5 ± 3.4) |
| attribute GNN A, absolute labels | 266k | labels | 95.2 ± 0.6 (62.5 ± 1.7) |
| object GNN, 16 times the weights | 4,258k | labels | 92.3 ± 1.8 (62.2 ± 2.7) |
| object GNN | 265k | labels | 90.5 ± 1.0 (54.6 ± 1.6) |
| MLP | 264k | labels | 73.0 ± 0.9 (27.8 ± 2.6) |
| ViT, width 224 | 3,753k | images of the context | 93.1 (64.4) |
| ViT, width 64 | 335k | images of the context | 78.7 (37.4) |
| ViT, rows 1 and 2 built in, width 224 / 64 | 3,709k / 323k | images of the context | 92.3 (62.4) / 89.8 (54.5) |

The object GNN and the MLP are the regularised versions; without regularisation they reach 87.8 ± 1.1 and 60.8 ± 0.1
(two seeds). The first seed of the facet model, the checkpoint used for the per-layout and end-to-end analyses below,
scores 97.19 (68.35) with labels and 97.03 (68.09) end to end.

Four things can be read from the table.

**The model generates the answers of I-RAVEN without being given the rules or seeing the candidates.** It answers
97.0% of test puzzles, 1.3 points below the template in which the rules are written out.

**Test and validation agree.** The facet model scores 96.9 ± 0.4 on the unseen validation puzzles and 97.0 ± 0.3 on
test; end to end, 96.7 ± 0.4 and 96.8 ± 0.3. No checkpoint in the table moves by more than 0.8 points between the two
splits, and the order of the models is the same. The validation puzzles were looked at for weeks, and this did not
inflate the numbers.

**The order follows the structure given to the model.** A flat vector of all panels gives 73%. Objects as nodes give
91%. One node per attribute of each object gives 95%. The symmetries of rows, components and attributes on top of
that give 96 to 97%. Sixteen times the weights do not make up one step: the large object GNN stays below the small
attribute GNNs at every seed.

**Against black-box vision.** The vision transformer that reads the context images reaches 93.1% with 3.75 million
weights. The facet model behind its recognizer reaches 96.8% with 592 thousand in total, 3.7 points more with a sixth
of the weights. At a comparable size, the transformer with 335k weights reaches 78.7%. The two pipelines are not
given the same supervision: the recognizer is trained on the annotated objects of every panel, while the transformer
gets the annotation of the answer only. What the comparison shows is the value of that intermediate representation
together with the structure built on it, and the next sections separate the two.

**Against published solvers.** Our transformer is a plain one, not an architecture built for these puzzles.
Małkiński and Mańdziuk (2025a) retrained thirteen such architectures under one protocol, on the same 6,000 training
puzzles per layout, each with an auxiliary loss on the puzzle's rules. Three of the strongest, as their authors report
them and as rerun:

| I-RAVEN test, 6,000 training puzzles per layout | reported | rerun under one protocol |
|---|---|---|
| SCL | 95.0 | 83.4 |
| PredRNet | 96.5 | 88.8 |
| DRNet | 97.6 | 90.9 |
| our vision transformer, width 224 | | 93.1 |
| facet model, end to end, three seeds | | 96.8 ± 0.3 |

These models pick one of the eight candidates. Ours generate the answer, and matched accuracy counts it right when the
closest candidate is the answer, so the two scores are close but are not the same task. The rerun models also learn
from the labels of the rules, which ours never see. Within those limits our transformer is a fair stand-in for black-box
vision at this amount of data, not a weak one.

**Against published solvers that are given the attributes.** The closer comparison for the facet model is with
solvers that, like it, read the panels' attribute labels and not the pixels. Their numbers come from other protocols,
and the table says which. "Picks" means the model scores the eight candidates and takes the best, so it sees them;
"generates" means it produces the answer and is then matched against them. The published numbers are I-RAVEN test
accuracy as the papers print them; a dash means the source table does not say.

| I-RAVEN | given | trained on | answer | accuracy | source |
|---|---|---|---|---|---|
| PrAE | pixels; rules given as constraints | 2×2 only | picks | 71.1 ± 2.1 | Camposampiero et al. (2024), Table 2 |
| Learn-VRF | attributes | – | picks | 79.5 ± 4.3 | the same, replicated there |
| SCL | pixels | – | picks | 84.3 ± 1.1 | the same (95.0 in its own paper) |
| GPT-3 | attributes as text | none (prompted) | picks | 86.5 | the same |
| MLP, one per attribute | attributes | – | picks | 87.1 | the same |
| NVSA | pixels, rules programmed | – | picks | 88.1 ± 0.4 | the same |
| ARLC, learned / programmed then trained | attributes | 2×2 only | picks | 92.4 ± 1.5 / 92.6 ± 0.2 | the same |
| MLP in that setup, rebuilt here | attributes per component | all layouts | picks | 94.6 ± 0.1 | ours, test, three seeds |
| **facet model** | attributes | all layouts | generates | **97.0 ± 0.3** | ours, test, three seeds |
| **facet model, end to end** | pixels, through the recognizer | all layouts | generates | **96.8 ± 0.3** | ours, test, three seeds |

Two of these deserve a sentence. ARLC is trained on the 2×2 layout alone and transfers to the other six, which is a
harder setting than ours. And the MLP of the table reaches 87.1 in one MLP per attribute, on the panel-level values of
that attribute, where our MLP over one flat vector of all objects reaches 73.0. We rebuilt that setup from the paper's
description (one MLP of three hidden layers of 1,024 per layout, component and attribute; cross-entropy against each
candidate) and it reaches 94.6 ± 0.1 on our test split with 89.5 million weights, 7.5 points above the published
number. The paper's code is not available, and its unstated choices for the grids must differ from ours, so we do not
claim to reproduce it. What the rebuild does show is that the gap between the two MLPs is the setup and not the
learner: given each attribute of each component apart, an MLP comes within 2.4 points of the facet model, which keeps
its lead on the 3×3 grid (88.3 against 82.6 on unseen puzzles) with 1/336 of the weights. That split into components and
attributes is itself a choice of what to name (Section 5.5), made by hand, outside the model.

On I-RAVEN-X the published numbers are for prompted language models and for ARLC, all given the attribute values,
all picking among candidates. Hersche et al. (2024, Table 5) report on rows of 10 with values below 50, 100 and 1,000:
ARLC learned 95.0, 95.0 and 90.6 (trained at the smallest range and reconfigured for the others), ARLC programmed
100.0, 100.0 and 99.7, GPT-4 82.2, 79.6 and 76.6. Camposampiero et al. (2025, Table 1) add DeepSeek R1 at 84.0 and 82.8
on the two larger ranges. Our numbers on the same kind of puzzles are in Section 5.7 and Chapter 7.

## 5.2 By layout

Matched % on test, the first seed of each model (the spread over seeds is in Appendix D).

| model | centre | 2×2 | 3×3 | left-right | up-down | in-out | in-out grid |
|---|---|---|---|---|---|---|---|
| symbolic template, rules given | 99.9 | 96.0 | 95.5 | 100.0 | 100.0 | 99.9 | 97.3 |
| facet model | 99.6 | 95.0 | 89.1 | 99.8 | 99.7 | 99.8 | 97.5 |
| facet model, end to end | 99.6 | 95.0 | 89.1 | 99.8 | 99.7 | 99.8 | 96.4 |
| attribute GNN B | 99.8 | 95.2 | 85.5 | 100.0 | 99.9 | 99.7 | 97.5 |
| attribute GNN A | 99.9 | 89.5 | 84.4 | 100.0 | 99.9 | 100.0 | 92.0 |
| object GNN, 16× | 99.8 | 88.2 | 74.5 | 99.8 | 99.8 | 99.8 | 92.2 |
| MLP, seed 0 | 94.4 | 46.4 | 38.8 | 91.2 | 87.1 | 95.3 | 61.6 |
| ViT, width 224 | 99.1 | 92.8 | 80.5 | 99.8 | 99.6 | 99.8 | 80.0 |

Every model except the MLP solves the four layouts whose components hold a single object. The differences are in the
grids. The 3×3 grid is the hardest layout for every learned model, the facet model included: it loses 6.4 points
there to the rules-given template, and less than one point on any other layout. The vision transformer loses most on
the 3×3 grid and the in-out grid. Training it on the grid layouts alone, with finer patches or larger images, moved
no grid layout by more than 8 points; it memorised (training loss near zero, selection accuracy 35–42%). The same grid puzzles were learned once
the single-object layouts were added to the training set, so at this amount of data the transformer needs the easy
layouts to find the task at all.

## 5.3 End to end

Replacing the annotation by the recognizer costs 0.16 points on test (97.19 to 97.03), and 0.18 on the validation
puzzles. All of it falls on the in-out grid, the one layout the recognizer misreads; the other six layouts are
unchanged to the puzzle.

| test puzzles | share | matched |
|---|---|---|
| all 16 panels read right | 95.6% | 97.2 |
| at least one panel misread | 4.4% (611 puzzles) | 92.6 |

A misread panel is usually not fatal. The model still matches 92.6% of the puzzles in which the recognizer made an
error, because one wrong value among eight panels moves the generated description a little, and the right candidate
often stays the closest.

For comparison, the rules-given template loses 2.0 points behind an earlier recognizer, a ResNet-18 that reads all
16 panels right in 92.6% of puzzles.

One limit was found here. The facet template has no bias terms and normalises its facet vectors, and value 0 is the
code with no bit on. A code of 10⁻⁶ in place of 0 is therefore rescaled to full size and read as a large value.
The model cannot take graded inputs as it stands, which is why the recognizer's uncertainty is not passed on (Section
4.3). Training the two parts jointly would need this changed first.

## 5.4 By amount of training data

The models were retrained on the first 300, 1,000 and 3,000 puzzles of every layout, with the number of updates kept
the same. These runs were scored on the unseen validation puzzles only. The relational models and the MLP have three seeds
at every size; the vision transformers one, except the small one at 3,000 puzzles (Section 6.2). The relational
models read the annotation. The facet model was also run end to end: the recognizer of Section 4.3 was trained from scratch on the same
first puzzles of every layout, and the facet checkpoint of that size read its panels (at 6,000 puzzles it is the
recognizer of Section 5.3, trained on 2,000).

| training puzzles per layout | facet | facet, end to end | GNN B | GNN A | object GNN | MLP | ViT 224 | ViT 224, rows built in |
|---|---|---|---|---|---|---|---|---|
| 300 | 90.4 ± 0.3 (53.6) | 90.1 ± 0.2 (53.4) | 86.8 ± 1.1 (51.3) | 85.5 ± 1.2 (49.5) | 28.8 ± 0.7 (0.9) | 25.5 ± 0.6 (0.7) | 15.6 (0.2) | 14.6 (0.1) |
| 1,000 | 94.4 ± 0.3 (61.4) | 94.2 ± 0.3 (61.1) | 94.2 ± 0.6 (64.6) | 93.8 ± 0.4 (63.3) | 67.7 ± 1.3 (20.6) | 47.9 ± 0.2 (7.9) | 18.6 (0.2) | 23.8 (0.5) |
| 3,000 | 96.4 ± 0.3 (66.3) | 96.1 ± 0.3 (66.0) | 96.1 ± 0.8 (66.8) | 95.8 ± 0.4 (65.8) | 86.7 ± 0.5 (49.8) | 65.4 ± 1.1 (19.7) | 45.8 (4.5) | 62.0 (13.3) |
| 6,000 | 96.9 ± 0.4 (68.2) | 96.7 ± 0.4 (67.8) | 95.8 ± 1.0 (64.7) | 95.1 ± 0.6 (62.4) | 90.3 ± 0.9 (54.7) | 72.4 ± 1.0 (28.1) | 93.4 (64.4) | 92.1 (62.1) |

Exact is the mean of the three seeds; its spread is in Appendix D. The cells of the first seed, which the
recognizer comparison below uses, are 90.0, 94.1, 96.1 and 97.3 for the facet model with labels and 89.8, 93.9, 95.8
and 97.1 end to end.

**Reading the panels costs little at any size.** End to end the facet model loses 0.2 to 0.3 points at every size and
every seed,
almost all of it on the in-out grid, the layout the recognizer misreads most. Trained on 300 puzzles per layout the
recognizer reads all 16 panels of a puzzle right in 90% of puzzles, and on 3,000 in 96%. Where it misreads a panel the
facet model still answers 78% of those puzzles at 300 and 89% at 3,000.

**The gap is largest when data is scarce.** From 300 puzzles per layout the facet model answers 90% end to end at
every seed and the vision transformer 16%, barely above the 12.5% of guessing. The transformer needs twenty times the puzzles to pass
the facet model's score at 300. This is the comparison the assignment asks for: 4 points at 6,000 puzzles, 74 at 300.

**The labels help only once data is plentiful.** The recognizer is trained on the labelled objects of all 16 panels
of every training puzzle, the transformer on the answer's description alone, so the end-to-end curve removes the
annotation at test time but not its help in training. To separate the two, a black-box reasoner was given the same
perception: the recognizer of each size reads the context panels, and a plain transformer over its slot states
generates the answer (Section 4.6). It has the facet model's labels and none of its structure.

| training puzzles per layout | facet, end to end | recognizer + transformer 64 | recognizer + transformer 224 | the same, recognizer fine-tuned, 64 |
|---|---|---|---|---|
| 300 | 89.8 (53.1) | 18.9 (0.4) | 17.6 (0.3) | 20.4 (0.5) |
| 1,000 | 93.9 (62.4) | 35.9 (1.8) | 32.5 (2.0) | 76.3 (33.4) |
| 3,000 | 95.8 (65.7) | 87.6 (56.0) | 88.8 (60.6) | 90.0 (59.8) |
| 6,000 | 97.1 (68.8) | 91.4 (59.1) | 95.1 (69.9) | – |

With 300 or 1,000 puzzles per layout the labels do not rescue the black box. It memorises the training puzzles and
stays near guessing, as the vision transformer does, 71 and 58 points below the facet model reading the same
recognizer. Training the recognizer along with it lifts 1,000 puzzles to 76%, and does nothing at 300. From 3,000
puzzles the labels carry most of the vision transformer's gap: the reasoner is 6 to 8 points below the facet model at
3,000, and at 6,000, with 14 times the facet model's weights, 2.0 points below in matched and level in exact. These
comparisons use the facet model's first seed, which is within 0.4 points of its mean at every size. What it
still misses is on the 2×2 and 3×3 grids, the layouts with the most objects. It needs about ten times the puzzles to
reach the 90% the facet model gets from 300. Of the 74 points at 300 puzzles, about 4 come with the labels and 71 with
the structure. These runs have one seed each.

**Most of that gap is the representation.** At 300 puzzles the three models on the attribute graph have 86 to 90%
and the object GNN has 29%, with the same labels as input. The step from a node per object to a node per attribute is
worth more than 56 points there. The symmetries are worth 1 to 5 points among the three attribute models: the facet
model leads GNN B by 3.6 points at 300 puzzles, the two are level from 1,000 to 3,000 (GNN B is ahead in exact at
1,000), and the facet model leads again by 1.1 at 6,000. GNN A stays 0.3 to 1.3 points below GNN B at every size. On I-RAVEN, then, the
graph carries the result and the symmetries refine it. Chapter 6 shows where symmetries carry more: on values, and on
what the training data never showed.

## 5.5 The design carries the result, in either framework

Chapter 3 describes the facet model as three choices: what the template names (here a node for every attribute of
every object), what it leaves unnamed (rows 1 and 2, the components, the attributes), and which background relations
it adds. The attribute GNN B is the same design written in PyTorch: the same graph, and node labels that are relative,
so that the same things are left indistinguishable. It reaches 95.8 ± 1.1% on test against the facet model's
97.0 ± 0.3%, and stays within 4 points of it at every amount of data, level at 1,000 and 3,000 puzzles. The facet model's
lead at full data, 1.2 points matched and 3.1 exact over three seeds, is close to the spread of GNN B's seeds (94.6 to
96.8 on test), and by layout it lies almost entirely in the grids. We read this as a positive result for the design
rather than a contest between frameworks: the bias carries over to another implementation, and so the gains reported
in this thesis belong to the three choices and not to PyNeuraLogic. The MLP rebuilt in the setup of Section 5.1 makes
the same point from the other side. Given one network per component and attribute, that is, given the first choice
by hand, a plain MLP comes within 2.4 points.

What the template contributes is of another kind. The symmetries of B had to be engineered into its node labels and
checked one by one. In the template they follow from which constants are left unnamed, one proof covers all of them,
and removing one is a change of a line (Chapter 6). A background relation is one more set of facts, which rules with
weights use like any other (Chapter 7).

## 5.6 Where the facet model fails

**Not on a particular rule.** It matches 97.3% of the validation puzzles that contain an Arithmetic rule and 97.3% of
those that do not. Generating type, size and colour exactly, by the rule the attribute follows:

| | Constant | Progression | Distribute Three | Arithmetic |
|---|---|---|---|---|
| facet model | 83.7 | 89.7 | 88.7 | 83.8 |
| ViT, width 224 | 82.4 | 89.7 | 86.6 | 86.3 |

Constant is the lowest because of the grids, where panels that are not uniform hold noise values (Section 4.1).

**On number and position.** When the number of objects in a grid changes along the row, the model generates the right
count in 44 to 49% of cases and the right positions in 51 to 71%. This is why exact is 68% where matched is 97%: the
candidates rarely differ in these, so matching does not need them. It is also the place where the rules-given
template gains its 6 points on the 3×3 grid. Position rules are set operations and cyclic shifts over slots, and the
facet model's position channel has none of that structure.

## 5.7 I-RAVEN-X

On I-RAVEN-X with rows of 3 and values 0–10 the plain facet model reaches 99.2 (97.0), with 95.0% of Arithmetic values
exact.

With rows of 10 the picture changes, and we report it without a ranking. The plain model reaches 87.4 ± 1.8% matched at
values 0–50 over three seeds and generates 18.4 ± 3.0% of answers exactly; Arithmetic values are exact in 20.7 ± 2.2% of
cases. Variants that build in more raise this: with column roles, 94.2 ± 0.2 (27.6 ± 2.0) and 39.6 ± 1.3% on
Arithmetic, with a fifth of the weights (36.0 ± 2.1% on Arithmetic on the test range, scored once at the end; Appendix
D.6). A torch
attribute GNN B trained for seven times as many epochs without regularisation reaches 97.9 (45.5) and 98.2 (56.5) in
two seeds, level with the best facet variant. These runs differ in training length and recipe, most have one seed,
and the baselines' recipe was tuned on I-RAVEN, so they do not support an order of models, and we give none. What they
do support: no model that has to learn sums generates more than about half of the Arithmetic values exactly on rows of
10, and matching hides this. Rows of 10 are used in the rest of the thesis for experiments inside one model family,
where only one thing changes.

That changes once addition is given as knowledge rather than learned. The facet model with column roles, rewritten so
that each value is a constant and the thermometer code becomes a kernel along the values, and given `plus` facts that
its learned rules may use, answers every unseen puzzle of rows of 10 at values 0–50 and all but one of 6,000 test
puzzles: 100.0 (100.0) at each of three seeds on unseen puzzles, 99.98 ± 0.03 (100.0) on test, with every rule exact
in every case. Trained on
values up to 50, it scores 100.0 on values up to 100 and 99.97 ± 0.06 on values up to 1,000 with no further training.
Without `plus` the same model solves Constant, Progression and Distribute at every range and generates 10% of the sums.
Section 7.9 reports this as the knowledge demonstration and says how much of the rule the given relation contains.
Against the published numbers of Section 5.1 (ARLC learned 95.0, 95.0 and 90.6; GPT-4 82.2, 79.6 and 76.6), the
comparison is between a model given addition and models given other things, and we make no more of it than that.

## 5.8 Cost

The lifted approach has a real cost. PyNeuraLogic grounds every puzzle into its own network and keeps all of them in
memory, and it updates the weights one puzzle at a time, on CPU.

| run | peak memory | time |
|---|---|---|
| facet model with content gates, I-RAVEN, all layouts | 327 GB | 15 h |
| facet model with copy links, rows of 10, values 0–1000 | 344 GB | 16 h |
| value axis with `plus` in learned rules, rows of 10 | 104–161 GB | 3–7 h |
| facet model with values as constants and `plus`, rows of 10 | 225 GB | 26–30 h (2–4 h of it grounding) |

Grounding takes 10 to 165 ms per puzzle and is done once; an epoch over all of I-RAVEN takes about 14 minutes. The
torch baselines of the same size train on one GPU in a few gigabytes. Scoring is cheap by comparison: the whole test
split, with labels and end to end, took 15 minutes and 16 GB.
