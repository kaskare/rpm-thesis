# Chapter 5. Solver performance: accuracy, end-to-end perception, and baselines

This chapter asks how well the facet model solves the puzzles, and which of its properties are responsible. We first compare it with our baselines and with published solvers on I-RAVEN (Sections 5.1 and 5.2). We then replace the labels by images (Section 5.3), reduce the amount of training data (Section 5.4), and check whether the framework matters (Section 5.5). The last sections look at the remaining errors (Section 5.6), at the longer puzzles of I-RAVEN-X (Section 5.7), and at the cost in time and memory (Section 5.8).

Results are written as `matched (exact)` in percent (Section 4.1). A value with ± is the mean and standard deviation over three seeds. A value without ± comes from one seed unless the text says otherwise.

## 5.1 I-RAVEN test-split evaluation and literature comparison

Every model in the table was scored once on the 14,000 test puzzles, after all decisions had been made.

| Model | Weights | Reads | Test: matched (exact) |
|---|---|---|---|
| Symbolic template (rules given) | 41 | Labels, rules, candidates | 98.3 |
| **Facet model** | 267k | Labels | **97.0 ± 0.3** (67.6 ± 1.0) |
| **Facet model, end to end** | 267k + 326k | Images, through `SlotViT` | **96.8 ± 0.3** (67.3 ± 1.0) |
| Attribute GNN B (exact symmetries) | 267k | Labels | 95.8 ± 1.1 (64.5 ± 3.4) |
| Attribute GNN A (labelled nodes) | 266k | Labels | 95.2 ± 0.6 (62.5 ± 1.7) |
| Object GNN, 16 times larger | 4,258k | Labels | 92.3 ± 1.8 (62.2 ± 2.7) |
| Object GNN | 265k | Labels | 90.5 ± 1.0 (54.6 ± 1.6) |
| MLP | 264k | Labels | 73.0 ± 0.9 (27.8 ± 2.6) |
| ViT, width 224 | 3,753k | Images | 93.1 (64.4) |
| ViT, width 64 | 335k | Images | 78.7 (37.4) |
| ViT with rows built in, width 224 / 64 | 3,709k / 323k | Images | 92.3 (62.4) / 89.8 (54.5) |

Four things can be read from this table.

1. **The facet model comes close to a solver that knows the rules.** It never sees the rules or the candidates and solves 97.0% of the puzzles. The symbolic template, which is given both, solves 98.3%.
2. **The scores carry over to new puzzles.** The facet model has 96.9 ± 0.4% on the unseen puzzles that we used during development and 97.0 ± 0.3% on the test split. No model moves by more than 0.8 points between the two, and the ranking stays the same.
3. **Finer structure gives higher accuracy.** With about the same number of weights, a model that sees the context as one long vector reaches 73.0%. A graph of objects reaches 90.5%, and a graph of single attributes 95.2%. Exact symmetries bring this to 95.8–97.0%. An Object GNN with sixteen times as many weights still stays at 92.3%.
4. **The structured system is ahead of the black-box vision model.** From images, the facet model solves 96.8% of the puzzles with 592k weights, recognizer included. The ViT solves 93.1% with 3.75 million. The comparison is not quite fair, because the recognizer learns from labelled objects and the ViT does not. Section 5.4 deals with this.

**Is our ViT a fair opponent?** It is a general model, not one designed for these puzzles. Małkiński and Mańdziuk (2025a) retrained thirteen specialised networks under equal conditions, with the same 6,000 puzzles per layout. These networks choose among the candidates, and they are also trained on labels for the rules. Our ViT gets no such help and still scores higher:

| I-RAVEN test, 6,000 training puzzles per layout | Reported by the authors | Retrained by Małkiński and Mańdziuk (2025a) |
|---|---|---|
| SCL (Wu et al., 2020) | 95.0 | 83.4 |
| PredRNet | 96.5 | 88.8 |
| DRNet | 97.6 | 90.9 |
| Our ViT, width 224 | – | 93.1 |
| Our facet model, end to end | – | **96.8 ± 0.3** |

**Solvers that work on attributes.** The next table lists published solvers that reason about attributes. They differ in what they are given and in which layouts they train on. Most *pick* a candidate; ours *generate* the panel first.

| I-RAVEN solver | Input and given knowledge | Trained on | Answers by | Test accuracy | Source |
|---|---|---|---|---|---|
| PrAE (Zhang et al., 2021) | Images; rules given | $2 \times 2$ grid | Picking | 71.1 ± 2.1 | Camposampiero et al. (2024), Table 2 |
| Learn-VRF (Hersche et al., 2024b) | True attributes | All layouts | Picking | 79.5 ± 4.3 | Camposampiero et al. (2024), Table 2 |
| SCL (Wu et al., 2020) | Images | All layouts | Picking | 84.3 ± 1.1 | Camposampiero et al. (2024), Table 2 |
| GPT-3 | Attributes as text | No training | Picking | 86.5 | Camposampiero et al. (2024), Table 2 |
| Per-attribute MLP (Hersche et al., 2024b) | True attributes | All layouts | Picking | 87.1 | Camposampiero et al. (2024), Table 2 |
| NVSA (Hersche et al., 2023) | Images; rules given | All layouts | Picking | 88.1 ± 0.4 | Camposampiero et al. (2024), Table 2 |
| ARLC, learned / programmed and trained | True attributes | $2 \times 2$ grid | Picking | 92.4 ± 1.5 / 92.6 ± 0.2 | Camposampiero et al. (2024), Table 2 |
| Per-attribute MLP, rebuilt by us | True attributes | All layouts | Generating | 94.6 ± 0.1 | Test split, 3 seeds |
| **Facet model** | Labels | All layouts | Generating | **97.0 ± 0.3** | Test split, 3 seeds |
| **Facet model, end to end** | Images, through `SlotViT` | All layouts | Generating | **96.8 ± 0.3** | Test split, 3 seeds |

Two entries need a comment. ARLC trains only on the $2 \times 2$ grid and is then applied to the other six layouts, which is harder than training on all seven as we do.

The other entry is the per-attribute MLP. Hersche et al. (2024b) report 87.1% for an MLP, while ours has 73.0%. The difference lies in the setup. Our MLP reads the whole context as one vector. Theirs consists of many small MLPs, one for each attribute, and each sees only the values of its own attribute. We rebuilt this setup with a separate network for every layout, component and attribute, 39 networks with 89.5 million weights in total, and it reaches 94.6 ± 0.1% on our test split. Splitting the puzzle into attributes before the networks see it thus brings more than 20 points, even without a graph (these networks are also much larger). This is the first design choice of Section 3.3, made outside the network. The facet model makes the same split inside a single network with 335 times fewer weights. It is 2.4 points better overall, and 5.7 points better on the $3 \times 3$ grid (88.3% against 82.6% on unseen puzzles).

For I-RAVEN-X with ten columns, the published solvers that pick a candidate from true attributes reach the following accuracies with values up to 50, 100 and 1,000. The learned version of ARLC has 95.0%, 95.0% and 90.6%, the version with programmed rules 100.0%, 100.0% and 99.7%, and GPT-4 82.2%, 79.6% and 76.6% (Hersche et al., 2024a, Table 5). DeepSeek R1 has 84.0% and 82.8% for the two larger ranges (Camposampiero et al., 2025, Table 1). Our own results on these puzzles follow in Sections 5.7 and 7.9.

## 5.2 Breakdown by spatial layout

The next table shows the matched test accuracy for each layout, for the first seed of each model.

| Model | Centre | $2 \times 2$ grid | $3 \times 3$ grid | Left-right | Up-down | In-out | In-out grid |
|---|---|---|---|---|---|---|---|
| Symbolic template (rules given) | 99.9 | 96.0 | 95.5 | 100.0 | 100.0 | 99.9 | 97.3 |
| Facet model (labels) | 99.6 | 95.0 | 89.1 | 99.8 | 99.7 | 99.8 | 97.5 |
| Facet model (end to end) | 99.6 | 95.0 | 89.1 | 99.8 | 99.7 | 99.8 | 96.4 |
| Attribute GNN B | 99.8 | 95.2 | 85.5 | 100.0 | 99.9 | 99.7 | 97.5 |
| Attribute GNN A | 99.9 | 89.5 | 84.4 | 100.0 | 99.9 | 100.0 | 92.0 |
| Object GNN (16 times larger) | 99.8 | 88.2 | 74.5 | 99.8 | 99.8 | 99.8 | 92.2 |
| MLP | 94.4 | 46.4 | 38.8 | 91.2 | 87.1 | 95.3 | 61.6 |
| ViT, width 224 | 99.1 | 92.8 | 80.5 | 99.8 | 99.6 | 99.8 | 80.0 |

Four layouts have a single object in each component. There, every model except the MLP is above 99%. The differences between the models arise in the grids, and most of all in the $3 \times 3$ grid. This is also the only layout in which the facet model is clearly behind the solver that knows the rules (89.1% against 95.5%). Section 5.6 explains why.

The ViT is weak on the $3 \times 3$ grid and on the grid inside an outer figure. Part of the reason may be the size of its images. It sees each panel at $80 \times 80$ pixels, while the recognizer of the facet model sees $160 \times 160$. We trained versions of the ViT with finer patches or larger images on the grid layouts alone, and they did not solve the problem (Appendix G.3). We did not train a ViT on the full data at the higher resolution.

## 5.3 End-to-end perception and normalisation sensitivity

How much accuracy is lost when the facet model reads images instead of labels? Very little: 97.0% becomes 96.8% over three seeds. For the first seed the loss is 0.16 points, and all of it comes from the grid inside an outer figure, the only layout in which the recognizer makes a noticeable number of errors. On the other six layouts the accuracy does not change at all.

| Test puzzles (first seed) | Share | Accuracy of the facet model |
|---|---|---|
| All 16 panels read without error | 95.6% | 97.2% |
| At least one panel misread (611 puzzles) | 4.4% | 92.6% |

Even when a panel is misread, the facet model still solves 92.6% of the puzzles. A likely reason is that it averages over the two complete rows, so one wrong value does not decide the answer.

The current model cannot be trained jointly with its recognizer. Inside the facet model, vectors are scaled to length one, and the value 0 is represented by a vector of zeros. If the recognizer passed on small probabilities instead of exact zeros, this scaling would turn them into large signals. Joint training would first need a different treatment of the value 0.

## 5.4 Sample efficiency and supervision control

We now come to the main question of the chapter: how much data does each model need? We trained the models from scratch on the first 300, 1,000 or 3,000 puzzles of each layout and scored them on the 7,000 unseen puzzles. The PyTorch models get more epochs when there are fewer puzzles, so that every model makes the same number of updates and none is behind because it was trained for too short a time. The facet model gets fewer updates on small data, which if anything puts it at a disadvantage. For the end-to-end results, the recognizer is trained on the same reduced set of puzzles as the solver.

| Training puzzles per layout | Facet (labels) | Facet (end to end) | GNN B | GNN A | Object GNN | MLP | ViT 224 | ViT 224 (rows built in) |
|---|---|---|---|---|---|---|---|---|
| 300 | 90.4 ± 0.3 (53.6) | 90.1 ± 0.2 (53.4) | 86.8 ± 1.1 (51.3) | 85.5 ± 1.2 (49.5) | 28.8 ± 0.7 (0.9) | 25.5 ± 0.6 (0.7) | 15.6 (0.2) | 14.6 (0.1) |
| 1,000 | 94.4 ± 0.3 (61.4) | 94.2 ± 0.3 (61.1) | 94.2 ± 0.6 (64.6) | 93.8 ± 0.4 (63.3) | 67.7 ± 1.3 (20.6) | 47.9 ± 0.2 (7.9) | 18.6 (0.2) | 23.8 (0.5) |
| 3,000 | 96.4 ± 0.3 (66.3) | 96.1 ± 0.3 (66.0) | 96.1 ± 0.8 (66.8) | 95.8 ± 0.4 (65.8) | 86.7 ± 0.5 (49.8) | 65.4 ± 1.1 (19.7) | 45.8 (4.5) | 62.0 (13.3) |
| 6,000 | 96.9 ± 0.4 (68.2) | 96.7 ± 0.4 (67.8) | 95.8 ± 1.0 (64.7) | 95.1 ± 0.6 (62.4) | 90.3 ± 0.9 (54.7) | 72.4 ± 1.0 (28.1) | 93.4 (64.4) | 92.1 (62.1) |

![**Figure 5.1.** Accuracy and the amount of training data on I-RAVEN. Left: matched accuracy on the 7,000 unseen puzzles for growing training sets (error bars show one standard deviation over three seeds). With 300 puzzles per layout, the facet model reaches 90.1% from images, the ViT 15.6%, and a Transformer behind the same recognizer 18.9%, so object labels alone do not explain the difference (arrow). Right: accuracy on the test split against the number of weights, on a logarithmic scale.](../figures/iraven_learning_curve.png)

With 300 puzzles per layout, the facet model solves 90.1% of the unseen puzzles from images. The ViT solves 15.6%, close to guessing, and it needs all 6,000 puzzles, twenty times as many, to pass this level. The recognizer is not the bottleneck. Trained on only 300 puzzles per layout, it reads all sixteen panels correctly in 90% of the puzzles, and the facet model loses only 0.2–0.3 points through its errors at every size.

**Do the object labels explain the advantage?** The recognizer learns from labelled objects in every panel, and the ViT only from the description of the missing panel. To see how much this matters, we give the same labels to a model without relational structure: a Transformer that reads the output of the same recognizer. We tried two sizes, and we also let the smaller one adjust the recognizer during training ("fine-tuned"). These runs have one seed, so we compare them with the first seed of the facet model.

| Training puzzles per layout | Facet, end to end | Transformer 64, recognizer fixed | Transformer 224, recognizer fixed | Transformer 64, fine-tuned |
|---|---|---|---|---|
| 300 | 89.8 (53.1) | 18.9 (0.4) | 17.6 (0.3) | 20.4 (0.5) |
| 1,000 | 93.9 (62.4) | 35.9 (1.8) | 32.5 (2.0) | 76.3 (33.4) |
| 3,000 | 95.8 (65.7) | 87.6 (56.0) | 88.8 (60.6) | 90.0 (59.8) |
| 6,000 | 97.1 (68.8) | 91.4 (59.1) | 95.1 (69.9) | – |

With 300 puzzles the Transformer learns its training examples by heart and reaches 17.6–20.4% on new ones. The labels therefore explain only 2 to 5 of the 74 points between the ViT and the facet model. **The other 69 to 72 points come from the relational model as a whole.** The labels do help the Transformer when there is more data. It reaches 90% with 3,000 to 6,000 puzzles per layout, ten or more times as many as the facet model needs.

**Which property of the relational model matters?** The Transformer differs from the facet model in several ways at once. It has no graph, no separate nodes for attributes, and no built-in symmetry. The other models in the first table help to separate these. With 300 puzzles, the step from a graph of objects (28.8%) to a graph of single attributes (GNN A, 85.5%) brings **56.7 points**. The Object GNN is a relational graph too, and it reads the same labels. A graph by itself is therefore not enough, and the large step comes from splitting the objects into their attributes. One comparison is missing here. The per-attribute MLP of Section 5.1 has the split but no graph. It reaches 94.6% with all the data, but we did not train it on 300 puzzles. We can therefore not say how much of the gain at 300 puzzles needs a graph at all.

**Exact symmetry adds little on this benchmark** once the weights are shared. GNN B, whose symmetries are exact, is ahead of GNN A by 1.3 points with 300 puzzles and by 0.6 points on the test split (95.8 ± 1.1% against 95.2 ± 0.6%). Both differences are within the variation between seeds. Chapter 6 looks at the situations in which exact symmetry does matter: rules on attributes where they never occurred in training, and puzzles that the generator never makes.

## 5.5 Framework independence: architectural design over software stack

Attribute GNN B makes the same three design choices as the facet model. It has one node for each object and attribute, it leaves rows, components and attributes unnamed, and it is told where a panel stands in its row. It is not a copy. Its messages go between all nodes, and it uses the standard parts of modern GNNs. It is written in PyTorch and not in PyNeuraLogic.

The two models behave alike. On the test split GNN B reaches 95.8 ± 1.1% and the facet model 97.0 ± 0.3%. With 1,000 and 3,000 training puzzles the difference is at most 0.3 points, and the ranges of the seeds overlap on the full data. What remains of the difference comes almost entirely from the grids.

We take this as an important result. What helps is the design, and it can be moved from one framework to another. The advantage of a template lies elsewhere. In GNN B we had to invent suitable relative features for each symmetry and to test each one separately. In the template, all symmetries follow from the names that the rules leave out. The experiments of Chapter 6 are changes of a few rules, and the addition facts of Chapter 7 are simply more facts.

## 5.6 Error analysis: rules versus count and spatial slots

Where does the facet model still fail? The rules themselves are not the problem. It solves 97.3% of the puzzles with an Arithmetic rule and 97.3% of those without. The next table shows how often single attributes are generated exactly, sorted by their rule. All four rules are at a similar level. (Constant looks weak only because it can come with random values inside a grid, which cannot be predicted; see Section 4.1.)

| Model | Constant | Progression | Distribute Three | Arithmetic |
|---|---|---|---|---|
| Facet model | 83.7% | 89.7% | 88.7% | 83.8% |
| ViT, width 224 | 82.4% | 89.7% | 86.6% | 86.3% |

The errors come from the grids. When the number of objects changes along a row, the model gets the number right in only 44–49% of the cases, and the occupied positions in 51–71%. This is usually enough to find the right candidate, because the candidates rarely differ from each other in just these respects, but it explains the gap on the $3 \times 3$ grid. The reason lies in the design. The rules on positions are operations on sets: the union of two sets of places, their difference, or a shift by one or two places. The facet model stores the positions as 22 separate bits and has no built-in structure for such operations.

## 5.7 Evaluation on I-RAVEN-X

I-RAVEN-X asks a different question: does the model still work when the rows are longer and the numbers larger?

**Rows of three** with values from 0 to 10 are easy. The facet model matches 99.2% (97.0% exact) on unseen puzzles and 99.6% (97.7% exact) on the test split. It generates 95.0% of the Arithmetic answers exactly.

**Rows of ten** with values from 0 to 50 are harder, and the two scores tell different stories. The facet model still matches 87.4 ± 1.8%, but it generates only 18.4 ± 3.0% of the panels exactly. The main reason is Arithmetic, a sum of nine numbers, where it is exact in 20.7 ± 2.2% of the cases. Treating the middle columns alike (*column roles*, Section 6.6) raises the matched accuracy to 94.2 ± 0.2% and exact Arithmetic to 39.6 ± 1.3% (36.0 ± 2.1% on the test split), with a fifth of the weights.

Attribute GNN B does better still when it is trained without regularisation and for seven times as many epochs. It matches 97.9% and 98.2% with two seeds (45.5% and 56.5% exact). We do not rank the frameworks on these puzzles, because the training times differ and the regularisation of the PyTorch models was tuned on I-RAVEN. But no model without built-in addition generates Arithmetic reliably here. The best is this GNN B, with 45.1% and 54.0%. The matched accuracy hides this weakness, since a wrong sum often still lies nearest to the right candidate.

**The sum of nine numbers can be learned.** When *every* attribute of every puzzle follows Arithmetic, the same network with the same settings generates **98.0%** of the answers exactly after only 1,000 puzzles (Appendix E.2). These puzzles contain 3,000 Arithmetic rows to complete, about as many as the 2,978 in the normal training set. The two situations differ in two ways. The network does not have to find out which rule applies, and it sees each puzzle 1,750 times instead of at most 425. We did not separate the two effects. But the result shows that ten-column addition can be learned from examples, without addition facts and without a built-in symmetry of the values. The lack of these cannot be the whole reason why Arithmetic is hard on the normal puzzles.

**With addition facts the difficulty disappears.** In Section 7.9 we leave the values unnamed in the facet model and give it addition facts. It then solves 99.98 ± 0.03% of the test puzzles and generates all four rules exactly. The same models, trained on values up to 50, solve 100.0% with values up to 100 and 99.97 ± 0.06% with values up to 1,000. Without the addition facts, the other three rules remain at 100% and Arithmetic falls to 10.3%. This experiment measures what the supplied knowledge is worth. It does not show that a model has discovered addition.

## 5.8 Computational cost

PyNeuraLogic builds a separate network for every training puzzle, keeps all of them in memory, and updates the weights after each puzzle on an ordinary processor. This is expensive:

| Training run | Memory | Time |
|---|---|---|
| Facet model with content gates (I-RAVEN, 42,000 puzzles) | 327 GB | 15 h |
| Facet model with copy links ($3 \times 10$, values `0–1,000`) | 344 GB | 16 h |
| Value-axis model with learned `plus` ($3 \times 10$, values `0–50`) | 104–161 GB | 3–7 h |
| Facet model with unnamed values and `plus` ($3 \times 10$, values `0–50`) | 225 GB | 26–30 h |

One epoch on the full I-RAVEN training set takes about 14 minutes. The PyTorch baselines of the same size need a few gigabytes on one graphics card. Using a trained facet model is cheap: scoring all 14,000 test puzzles, from labels and from images, took 15 minutes and 16 GB.
