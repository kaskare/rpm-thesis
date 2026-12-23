# Chapter 5. How well the model solves the puzzles

This chapter evaluates the facet model and identifies the properties responsible for its performance. We first compare it with our baselines and with published solvers on I-RAVEN (Sections 5.1 and 5.2), then replace the labels by images (Section 5.3) and vary the amount of training data (Section 5.4), which turns out to be the most informative comparison. We then examine the role of the framework (Section 5.5) and the remaining errors (Section 5.6), before turning to the longer puzzles of I-RAVEN-X (Section 5.7) and to the computational cost (Section 5.8).

Results are reported as `matched (exact)` in percent (Section 4.1). Values with ± are the mean and standard deviation over three seeds; values without ± come from a single seed unless stated otherwise.

## 5.1 Results on the test split

Every model in the table was evaluated once on the 14,000 test puzzles, after all design decisions had been made.

| Model | Weights | Input | Test: matched (exact) |
|---|---|---|---|
| Symbolic template (rules given) | 41 | Labels, rules, candidates | 98.3 |
| **Facet model** | 267k | Labels | **97.0 ± 0.3** (67.6 ± 1.0) |
| **Facet model, end to end** | 267k + 326k | Images, via `SlotViT` | **96.8 ± 0.3** (67.3 ± 1.0) |
| Attribute GNN B (exact symmetries) | 267k | Labels | 95.8 ± 1.1 (64.5 ± 3.4) |
| Attribute GNN A (labelled nodes) | 266k | Labels | 95.2 ± 0.6 (62.5 ± 1.7) |
| Object GNN, 16 times larger | 4,258k | Labels | 92.3 ± 1.8 (62.2 ± 2.7) |
| Object GNN | 265k | Labels | 90.5 ± 1.0 (54.6 ± 1.6) |
| MLP | 264k | Labels | 73.0 ± 0.9 (27.8 ± 2.6) |
| ViT, width 224 | 3,753k | Images | 93.1 (64.4) |
| ViT, width 64 | 335k | Images | 78.7 (37.4) |
| ViT with rows built in, width 224 / 64 | 3,709k / 323k | Images | 92.3 (62.4) / 89.8 (54.5) |

The table supports four observations.

1. **The facet model approaches a solver that is given the rules.** Without access to the rules or the candidates, it solves 97.0% of the puzzles, compared with 98.3% for the symbolic template, which has both.
2. **The results generalise from the development data to the test split.** The facet model reaches 96.9 ± 0.4% on the unseen puzzles used during development and 97.0 ± 0.3% on the test split. No model changes by more than 0.8 percentage points, and the ranking is preserved.
3. **Accuracy increases with the granularity of the representation.** At approximately equal size, an MLP on the concatenated context reaches 73.0%, a graph of objects 90.5%, and a graph of individual attributes 95.2%. The two models that also have exact symmetries reach 95.8% and 97.0%, but the difference between GNN A and GNN B lies within the variation between seeds (Section 5.4), and the facet model differs from both in other respects as well. An Object GNN with sixteen times as many parameters remains at 92.3%.
4. **The structured system outperforms the black-box vision model.** End to end, the facet model solves 96.8% of the puzzles with 592k parameters including the recognizer, compared with 93.1% for a ViT with 3.75 million. The comparison is not fully balanced, because the recognizer is trained with object-level supervision and the ViT is not; Section 5.4 addresses this difference.

**Is the ViT an adequate baseline?** It is a general-purpose architecture without any adaptation to these puzzles, which raises the question of whether the comparison is too easy. Published results suggest otherwise. Małkiński and Mańdziuk (2025a) retrained thirteen specialised architectures under a common protocol with the same 6,000 puzzles per layout. These models select among the candidates and are additionally trained on rule labels. Our ViT has neither advantage and still achieves a higher accuracy:

| I-RAVEN test, 6,000 training puzzles per layout | Reported by the authors | Retrained by Małkiński and Mańdziuk (2025a) |
|---|---|---|
| SCL (Wu et al., 2020) | 95.0 | 83.4 |
| PredRNet | 96.5 | 88.8 |
| DRNet | 97.6 | 90.9 |
| Our ViT, width 224 | – | 93.1 |
| Our facet model, end to end | – | **96.8 ± 0.3** |

**Solvers that operate on attributes.** The next table lists published solvers that reason over attribute values. They differ in their input, in the knowledge they are given, and in the layouts used for training. Most *select* a candidate, whereas our models *generate* the panel first.

| I-RAVEN solver | Input and prior knowledge | Trained on | Inference | Test accuracy | Source |
|---|---|---|---|---|---|
| PrAE (Zhang et al., 2021) | Images; rules given | $2 \times 2$ grid | Selection | 71.1 ± 2.1 | Camposampiero et al. (2024), Table 2 |
| Learn-VRF (Hersche et al., 2024b) | Ground-truth attributes | All layouts | Selection | 79.5 ± 4.3 | Camposampiero et al. (2024), Table 2 |
| SCL (Wu et al., 2020) | Images | All layouts | Selection | 84.3 ± 1.1 | Camposampiero et al. (2024), Table 2 |
| GPT-3 | Attributes as text | No training | Selection | 86.5 | Camposampiero et al. (2024), Table 2 |
| Per-attribute MLP (Hersche et al., 2024b) | Ground-truth attributes | All layouts | Selection | 87.1 | Camposampiero et al. (2024), Table 2 |
| NVSA (Hersche et al., 2023) | Images; rules given | All layouts | Selection | 88.1 ± 0.4 | Camposampiero et al. (2024), Table 2 |
| ARLC, learned / programmed and trained | Ground-truth attributes | $2 \times 2$ grid | Selection | 92.4 ± 1.5 / 92.6 ± 0.2 | Camposampiero et al. (2024), Table 2 |
| Per-attribute MLP, rebuilt by us | Ground-truth attributes | All layouts | Generation | 94.6 ± 0.1 | Test split, 3 seeds |
| **Facet model** | Labels | All layouts | Generation | **97.0 ± 0.3** | Test split, 3 seeds |
| **Facet model, end to end** | Images, via `SlotViT` | All layouts | Generation | **96.8 ± 0.3** | Test split, 3 seeds |

Two entries require comment. ARLC is trained only on the $2 \times 2$ grid and then applied to the other six layouts, which is a harder setting than joint training on all seven.

The second is the per-attribute MLP. Hersche et al. (2024b) report 87.1% for an MLP, whereas ours reaches 73.0%, and the reason for this gap is instructive. Our MLP receives the entire context as one vector. Theirs consists of separate MLPs, each restricted to the values of a single attribute. We rebuilt this setup with one network for every layout, component and attribute, 39 networks with 89.5 million parameters in total, and obtained 94.6 ± 0.1% on our test split. Factoring the input by attribute thus improves accuracy by more than 20 points even without a graph, although these networks are also much larger. This corresponds to the first design choice of Section 3.3, implemented outside the network. The facet model performs the same factorisation within a single network with 335 times fewer parameters, and it is still 2.4 points more accurate overall and 5.7 points more accurate on the $3 \times 3$ grid (88.3% against 82.6% on unseen puzzles).

For ten-column I-RAVEN-X, published solvers that select a candidate from ground-truth attributes report the following accuracies for values up to 50, 100 and 1,000: 95.0%, 95.0% and 90.6% for the learned version of ARLC, 100.0%, 100.0% and 99.7% for the version with programmed rules, and 82.2%, 79.6% and 76.6% for GPT-4 (Hersche et al., 2024a, Table 5). DeepSeek R1 reaches 84.0% and 82.8% on the two larger ranges (Camposampiero et al., 2025, Table 1). Our own results on these puzzles follow in Sections 5.7 and 7.9.

## 5.2 Which layouts are hard

Four of the seven layouts have a single object per component. They are easy: every model in the table below exceeds 99% on each of them, except the MLP. The models are separated by the three layouts with grids, for which the table shows the matched test accuracy of the first seed. Appendix D.2 lists all seven layouts.

| Model | $2 \times 2$ grid | $3 \times 3$ grid | Grid inside a figure |
|---|---|---|---|
| Symbolic template (rules given) | 96.0 | 95.5 | 97.3 |
| Facet model (labels) | 95.0 | 89.1 | 97.5 |
| Facet model (end to end) | 95.0 | 89.1 | 96.4 |
| Attribute GNN B | 95.2 | 85.5 | 97.5 |
| Attribute GNN A | 89.5 | 84.4 | 92.0 |
| Object GNN (16 times larger) | 88.2 | 74.5 | 92.2 |
| MLP | 46.4 | 38.8 | 61.6 |
| ViT, width 224 | 92.8 | 80.5 | 80.0 |

The $3 \times 3$ grid is the hardest layout for almost every model, and the only one on which the facet model falls clearly behind the symbolic template (89.1% against 95.5%). Section 5.6 analyses the reason.

The ViT is comparatively weak on the $3 \times 3$ grid and on the grid inside an outer figure. Image resolution may contribute to this, since the ViT processes each panel at $80 \times 80$ pixels and the recognizer at $160 \times 160$. Variants of the ViT with smaller patches or higher resolution, trained on the grid layouts alone, did not close the gap (Appendix G.3). We did not train a ViT at the higher resolution on the full dataset.

## 5.3 From labels to images

Replacing the labels by the output of the recognizer has almost no effect: accuracy changes from 97.0% to 96.8% over three seeds. For the first seed the loss is 0.16 points and is confined to the grid inside an outer figure, the only layout with a noticeable recognition error. On the other six layouts, accuracy is unchanged.

| Test puzzles (first seed) | Share | Accuracy of the facet model |
|---|---|---|
| All 16 panels read without error | 95.6% | 97.2% |
| At least one panel misread (611 puzzles) | 4.4% | 92.6% |

Even when at least one panel is misrecognised, the facet model solves 92.6% of the puzzles. A plausible explanation is that averaging over the two complete rows limits the influence of a single incorrect value.

The current model does not support joint training with the recognizer. Its layers apply $L_2$ normalisation, and the value 0 is encoded as a zero vector. If the recognizer passed on small probabilities instead of exact zeros, normalisation would amplify them to unit length. Joint training would therefore require a different encoding of the value 0.

## 5.4 How much data each model needs

The central question of this chapter is how much training data each model requires. We trained all models from scratch on the first 300, 1,000 or 3,000 puzzles per layout and evaluated them on the 7,000 unseen puzzles. For the PyTorch models, the number of epochs is scaled inversely with the size of the training set, so that all runs perform the same number of gradient updates. The facet model performs fewer updates on small training sets, which, if anything, is to its disadvantage. In the end-to-end setting, the recognizer is trained on the same reduced set of puzzles. Figure 5.1 shows the learning curves.

| Training puzzles per layout | 300 | 1,000 | 3,000 | 6,000 |
|---|---|---|---|---|
| Facet (labels) | 90.4 ± 0.3 (53.6) | 94.4 ± 0.3 (61.4) | 96.4 ± 0.3 (66.3) | 96.9 ± 0.4 (68.2) |
| Facet (end to end) | 90.1 ± 0.2 (53.4) | 94.2 ± 0.3 (61.1) | 96.1 ± 0.3 (66.0) | 96.7 ± 0.4 (67.8) |
| GNN B | 86.8 ± 1.1 (51.3) | 94.2 ± 0.6 (64.6) | 96.1 ± 0.8 (66.8) | 95.8 ± 1.0 (64.7) |
| GNN A | 85.5 ± 1.2 (49.5) | 93.8 ± 0.4 (63.3) | 95.8 ± 0.4 (65.8) | 95.1 ± 0.6 (62.4) |
| Object GNN | 28.8 ± 0.7 (0.9) | 67.7 ± 1.3 (20.6) | 86.7 ± 0.5 (49.8) | 90.3 ± 0.9 (54.7) |
| MLP | 25.5 ± 0.6 (0.7) | 47.9 ± 0.2 (7.9) | 65.4 ± 1.1 (19.7) | 72.4 ± 1.0 (28.1) |
| ViT 224 | 15.6 (0.2) | 18.6 (0.2) | 45.8 (4.5) | 93.4 (64.4) |
| ViT 224 (rows built in) | 14.6 (0.1) | 23.8 (0.5) | 62.0 (13.3) | 92.1 (62.1) |

![**Figure 5.1.** Accuracy and the amount of training data on I-RAVEN. Left: matched accuracy on the 7,000 unseen puzzles for growing training sets (error bars show one standard deviation over three seeds). With 300 puzzles per layout, the facet model reaches 90.1% from images, the ViT 15.6%, and a Transformer behind the same recognizer 18.9%, so object-level supervision alone does not explain the difference (arrow). Right: accuracy on the test split against the number of weights, on a logarithmic scale.](../figures/iraven_learning_curve.png)

With 300 puzzles per layout, the facet model solves 90.1% of the unseen puzzles end to end, whereas the ViT, at 15.6%, remains close to chance. To exceed this level, the ViT requires all 6,000 puzzles per layout, twenty times as many. Recognition is not the bottleneck. Trained on only 300 puzzles per layout, the recognizer reads all sixteen panels correctly in 90% of the puzzles, and its errors never cost the facet model more than 0.3 points.

**Does object-level supervision explain the advantage?** The recognizer is trained on annotated objects in every panel, the ViT only on the representation of the missing panel. To measure the effect of this difference, we provide the same supervision to a model without relational structure: a Transformer on top of the same recognizer. We trained it in two sizes with a frozen recognizer, and the smaller one also with a fine-tuned recognizer. These runs have a single seed, so we compare them with the first seed of the facet model.

| Training puzzles per layout | Facet, end to end | Transformer 64, recognizer fixed | Transformer 224, recognizer fixed | Transformer 64, fine-tuned |
|---|---|---|---|---|
| 300 | 89.8 (53.1) | 18.9 (0.4) | 17.6 (0.3) | 20.4 (0.5) |
| 1,000 | 93.9 (62.4) | 35.9 (1.8) | 32.5 (2.0) | 76.3 (33.4) |
| 3,000 | 95.8 (65.7) | 87.6 (56.0) | 88.8 (60.6) | 90.0 (59.8) |
| 6,000 | 97.1 (68.8) | 91.4 (59.1) | 95.1 (69.9) | – |

With 300 puzzles, the Transformer overfits and reaches 17.6–20.4% on unseen puzzles. Object-level supervision therefore accounts for only 2 to 5 of the 74 points between the ViT and the facet model, and **the remaining 69 to 72 points are due to the relational model as a whole**. The Transformer does benefit from the supervision when more data are available, but it reaches 90% only with 3,000 to 6,000 puzzles per layout, at least ten times as many as the facet model.

**Which property of the relational model is responsible?** The Transformer differs from the facet model in several respects: it has no graph, no separate nodes for attributes, and no built-in symmetry. The label-based baselines separate these factors. At 300 puzzles, the transition from a graph of objects (28.8%) to a graph of attributes (GNN A, 85.5%) contributes **56.7 points**. The Object GNN is also a relational graph and receives the same labels, so a graph alone is not sufficient, and the decisive step is the factorisation of objects into attributes.

Is the factorisation sufficient on its own? The per-attribute MLP of Section 5.1 answers this question, since it factors the input by attribute but has no graph. We trained it on the same reduced training sets, with three seeds each:

| Training puzzles per layout | MLP | Per-attribute MLP | GNN A |
|---|---|---|---|
| 300 | 25.5 ± 0.6 | **56.2 ± 0.3** | 85.5 ± 1.2 |
| 1,000 | 47.9 ± 0.2 | **79.1 ± 0.3** | 93.8 ± 0.4 |
| 3,000 | 65.4 ± 1.1 | **90.7 ± 0.2** | 95.8 ± 0.4 |
| 6,000 | 72.4 ± 1.0 | **94.7 ± 0.1** | 95.1 ± 0.6 |

The answer is no. With 300 puzzles, the per-attribute MLP reaches 56.2 ± 0.3%, 31 points more than the MLP without factorisation, but still 29 points less than GNN A. The difference narrows to 5 points with 3,000 puzzles and to less than one point on the full training set. Factorisation thus explains roughly half of the low-data advantage of the attribute-level GNN over the plain MLP. The other half cannot be attributed to the graph alone, because the per-attribute MLP also differs in a second respect: it uses separate networks for every layout, component and attribute, whereas the GNN shares its weights across all of them. Figure 5.2 summarises the comparison.

![**Figure 5.2.** Matched accuracy with 300 training puzzles per layout. Accuracy rises sharply once the attributes are kept apart. Neighbouring models can differ in more than one respect (see the text). Error bars show one standard deviation over three seeds; the ViT and the Transformer behind the recognizer have a single seed.](../figures/what_closes_gap.png)

**The role of symmetry.** On this benchmark, exact symmetry adds little once the weights are shared. GNN B, whose symmetries are exact, exceeds GNN A by 1.3 points with 300 puzzles and by 0.6 points on the test split (95.8 ± 1.1% against 95.2 ± 0.6%), and both differences are within the variation between seeds. This does not mean that the symmetries are unimportant. I-RAVEN exhibits them so clearly in the training data that a model with shared weights can learn them. Chapter 6 examines situations in which this is not possible: combinations of rule and attribute that never occur in training, and puzzles that the generator never produces.

## 5.5 Does the framework matter?

Attribute GNN B implements the three design choices of the facet model: one node per object and attribute, no absolute identifiers for rows, components and attributes, and the role of each panel within its row as a feature. It is not a reimplementation, however. It uses all-to-all message passing and standard components of modern GNNs, and it is written in PyTorch.

The two models perform similarly. On the test split, GNN B reaches 95.8 ± 1.1% and the facet model 97.0 ± 0.3%, and with 1,000 and 3,000 training puzzles they differ by at most 0.3 points. The remaining difference on the full training set, where the ranges of the seeds overlap, is almost entirely due to the grid layouts.

We regard this as an important result: the inductive bias is a property of the design and transfers between frameworks. The advantage of a template lies elsewhere. For GNN B, we had to devise suitable relative features for each symmetry and to test each of them separately, whereas in the template all symmetries follow from the constants that the rules leave unnamed. The ablations of Chapter 6 amount to changes of a few rules, and the addition facts of Chapter 7 are simply additional facts.

## 5.6 What still goes wrong

The remaining errors of the facet model are not caused by the attribute rules. It solves 97.3% of the puzzles with an Arithmetic rule and 97.3% of those without. The following table lists the exact accuracy on individual attributes by rule, which is similar for all four rules. (The lower value for Constant reflects the random values that it permits within a grid; see Section 4.1.)

| Model | Constant | Progression | Distribute Three | Arithmetic |
|---|---|---|---|---|
| Facet model | 83.7% | 89.7% | 88.7% | 83.8% |
| ViT, width 224 | 82.4% | 89.7% | 86.6% | 86.3% |

The errors are concentrated in the grids. When the number of objects varies along a row, the model predicts the number exactly in only 44–49% of the cases and the occupied positions in 51–71%. This is usually sufficient to identify the correct candidate, since candidates rarely differ in these respects alone, but it accounts for the gap on the $3 \times 3$ grid. The cause is architectural. Position rules are set operations, namely the union or difference of two sets of positions or a cyclic shift by one or two positions, whereas the facet model encodes the positions as 22 independent bits and has no built-in structure for such operations.

## 5.7 Longer rows and larger numbers

I-RAVEN-X tests whether the approach scales to longer rows and larger attribute domains.

**Rows of three** with values from 0 to 10 pose little difficulty. The facet model reaches 99.2% (97.0% exact) on unseen puzzles and 99.6% (97.7% exact) on the test split, and it predicts 95.0% of the Arithmetic answers exactly.

**Rows of ten** with values from 0 to 50 are harder, and here the two metrics diverge. The facet model still reaches 87.4 ± 1.8% matched accuracy but only 18.4 ± 3.0% exact accuracy. The main cause is Arithmetic, a sum of nine operands, on which it is exact in 20.7 ± 2.2% of the cases. Making the model invariant to permutations of the middle columns (*column roles*, Section 6.6) raises matched accuracy to 94.2 ± 0.2% and exact accuracy on Arithmetic to 39.6 ± 1.3% (36.0 ± 2.1% on the test split), with a fifth of the parameters.

Attribute GNN B performs better still when it is trained without regularisation and for seven times as many epochs as the facet model. It reaches 97.9% and 98.2% with two seeds (45.5% and 56.5% exact). We do not rank the frameworks on these puzzles, because the training schedules differ and the regularisation of the PyTorch models was tuned on I-RAVEN. No model without built-in addition, however, solves Arithmetic reliably. The best result is that of the same GNN B, with 45.1% and 54.0% exact accuracy. Matched accuracy conceals this weakness, since an incorrect sum is often still closest to the correct candidate.

The sum of nine operands is nevertheless learnable. When every attribute of every puzzle follows Arithmetic, the same network reaches 98.0% exact accuracy from 1,000 puzzles, without addition facts and without a symmetry of the values (one run; Appendix G.3). Their absence therefore cannot be the only reason why Arithmetic is difficult in the standard setting.

**Addition facts remove the difficulty.** In Section 7.9 we represent the values as unnamed constants in the facet model and supply addition facts. The resulting model solves 99.98 ± 0.03% of the test puzzles and predicts all four rules exactly. Trained on values up to 50, it also solves 100.0% of the puzzles with values up to 100 and 99.97 ± 0.06% with values up to 1,000. Without addition facts, the other three rules remain at 100% and Arithmetic falls to 10.3%. Section 7.6 discusses how such results should be interpreted.

## 5.8 What it costs to run

PyNeuraLogic grounds a separate computation graph for every training puzzle, keeps all graphs in memory, and trains on the CPU with a batch size of one. The resulting cost is considerable:

| Training run | Memory | Time |
|---|---|---|
| Facet model with content gates (I-RAVEN, 42,000 puzzles) | 327 GB | 15 h |
| Facet model with copy links ($3 \times 10$, values `0–1,000`) | 344 GB | 16 h |
| Value-axis model with learned `plus` ($3 \times 10$, values `0–50`) | 104–161 GB | 3–7 h |
| Facet model with unnamed values and `plus` ($3 \times 10$, values `0–50`) | 225 GB | 26–30 h |

One epoch on the full I-RAVEN training set takes about 14 minutes. PyTorch baselines of the same size require a few gigabytes on a single GPU. Inference is inexpensive: evaluating all 14,000 test puzzles, both from labels and end to end, took 15 minutes and 16 GB.
