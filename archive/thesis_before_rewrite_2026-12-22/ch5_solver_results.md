# Chapter 5. Solver performance: accuracy, end-to-end perception, and baselines

All cells report `matched % (exact %)` unless noted otherwise. Entries formatted as `mean ± sd` summarize three random seeds; entries without `±` correspond to a single seed (or two seeds where explicitly stated).

## 5.1 I-RAVEN test-split evaluation and literature comparison

Every model in our primary comparison was evaluated exactly once on the 14,000-puzzle I-RAVEN test split after all architectural and hyperparameter choices were frozen (Section 4.2). Prior to test evaluation, every checkpoint was re-verified on the unseen validation split and reproduced its logged validation accuracy identically. All learned relational models and MLPs were trained across three independent seeds.

| Model | Parameters | Input / supervision | Test: matched (exact) |
|---|---|---|---|
| Symbolic template (rules given) | 41 | XML labels, rules, candidates | 98.3 |
| **Facet model** | 267k | XML labels | **97.0 ± 0.3** (67.6 ± 1.0) |
| **Facet model, end to end** | 267k + 326k | Panel images (`SlotViT` trained on object labels) | **96.8 ± 0.3** (67.3 ± 1.0) |
| Attribute GNN B (relative symmetries) | 267k | XML labels | 95.8 ± 1.1 (64.5 ± 3.4) |
| Attribute GNN A (absolute labels) | 266k | XML labels | 95.2 ± 0.6 (62.5 ± 1.7) |
| Object GNN (16× capacity) | 4,258k | XML labels | 92.3 ± 1.8 (62.2 ± 2.7) |
| Object GNN | 265k | XML labels | 90.5 ± 1.0 (54.6 ± 1.6) |
| MLP | 264k | XML labels | 73.0 ± 0.9 (27.8 ± 2.6) |
| ViT, width 224 | 3,753k | Context images (target panel label) | 93.1 (64.4) |
| ViT, width 64 | 335k | Context images (target panel label) | 78.7 (37.4) |
| ViT, rows 1 ↔ 2 built in, width 224 / 64 | 3,709k / 323k | Context images (target panel label) | 92.3 (62.4) / 89.8 (54.5) |

The Object GNN and MLP entries reflect their regularised configurations; without regularisation they reach 87.8 ± 1.1% and 60.8 ± 0.1% across two seeds. Seed 0 of the facet model—the checkpoint used for per-layout and end-to-end diagnostic breakdowns below—achieves 97.19% (68.35%) with XML labels and 97.03% (68.09%) end to end.

Four conclusions follow directly from the test table:

1. **Candidate-free generative solving approaches the symbolic rule ceiling.** Without rule supervision or access to candidate panels during inference, the facet model solves 97.0% of I-RAVEN test puzzles—trailing the 41-weight symbolic template with hand-coded rules by only 1.3 percentage points.
2. **Zero validation overfitting.** Across three seeds, the facet model scores 96.9 ± 0.4% on unseen validation puzzles versus 97.0 ± 0.3% on test (and 96.7 ± 0.4% vs. 96.8 ± 0.3% end to end). No checkpoint shifts by more than 0.8 percentage points between validation and test, and model rankings remain identical.
3. **Accuracy tracks structural granularity.** At a matched ~265k parameter budget, flattening context panels into an MLP yields 73.0%; representing objects as graph nodes yields 90.5%; decomposing objects into per-attribute nodes yields 95.2% (GNN A); and enforcing relative symmetries across rows, components, and attributes reaches 95.8–97.0%. Scaling the Object GNN 16-fold to 4.26M parameters (92.3%) still fails to reach the 266k-parameter attribute-level GNNs on any seed.
4. **Comparison with black-box vision.** The width-224 end-to-end ViT achieves 93.1% with 3.75M parameters, whereas the end-to-end facet pipeline (`SlotViT` + facet model) achieves 96.8% with 592k total parameters—3.7 points higher at less than one sixth the parameter count (and 18.1 points above the parameter-matched width-64 ViT at 78.7%). Because `SlotViT` trains on dense panel-level object annotations whereas the end-to-end ViT observes only the answer panel's description, Section 5.4 decouples object supervision from relational structure.

**Comparison with published pixel-level RPM architectures.** Although our baseline ViT is a general-purpose architecture rather than a specialised RPM network, Małkiński and Mańdziuk (2025a) re-evaluated thirteen dedicated visual RPM classifiers under a uniform training protocol on the same 6,000 puzzles per layout (each aided by auxiliary rule-classification supervision):

| I-RAVEN test (6,000 training puzzles / layout) | Originally reported | Standardized rerun (Małkiński and Mańdziuk, 2025a) |
|---|---|---|
| SCL (Wu et al., 2020) | 95.0 | 83.4 |
| PredRNet | 96.5 | 88.8 |
| DRNet | 97.6 | 90.9 |
| Baseline ViT, width 224 (ours, generative) | – | 93.1 |
| Facet model, end to end (ours, 3 seeds, generative) | – | **96.8 ± 0.3** |

Whereas published visual solvers classify directly over all eight candidates and train with auxiliary rule labels, our models generate the missing panel blindly from context images alone. Under comparable training budgets, our width-224 ViT (93.1%) is therefore a strong, well-calibrated visual baseline rather than a strawman.

**Comparison with published neuro-symbolic and attribute-level solvers.** For models operating on symbolic attribute representations or hybrid neuro-symbolic pipelines, published protocols vary in training layouts and candidate access (`picks` denotes candidate-scoring classification; `generates` denotes context-only synthesis followed by nearest-candidate matching):

| I-RAVEN solver | Input / priors | Training layouts | Inference mode | Test accuracy | Source |
|---|---|---|---|---|---|
| PrAE (Zhang et al., 2021) | Pixels; symbolic rules given | $2 \times 2$ only | Picks | 71.1 ± 2.1 | Camposampiero et al. (2024), Table 2 |
| Learn-VRF (Hersche et al., 2024b) | Ground-truth attributes | All layouts | Picks | 79.5 ± 4.3 | Replicated in Camposampiero et al. (2024), Table 2 |
| SCL (Wu et al., 2020) | Pixels | All layouts | Picks | 84.3 ± 1.1 | Camposampiero et al. (2024), Table 2 (95.0 in original) |
| GPT-3 | Attributes as text | Zero-shot prompt | Picks | 86.5 | Camposampiero et al. (2024), Table 2 |
| Per-attribute MLP (Hersche et al., 2024b) | Ground-truth attributes | All layouts | Picks | 87.1 | Camposampiero et al. (2024), Table 2 |
| NVSA (Hersche et al., 2023) | Pixels (ResNet-18); VSA rules programmed | All layouts | Picks | 88.1 ± 0.4 | Camposampiero et al. (2024), Table 2 |
| ARLC, learned / programmed+trained | Ground-truth attributes | $2 \times 2$ only | Picks | 92.4 ± 1.5 / 92.6 ± 0.2 | Camposampiero et al. (2024), Table 2 |
| Rebuilt per-attribute MLP (ours) | Attributes per layout & component | All layouts | Generates (PMF + CE) | 94.6 ± 0.1 | Ours, test split, 3 seeds |
| **Facet model** | XML labels | All layouts | Generates | **97.0 ± 0.3** | Ours, test split, 3 seeds |
| **Facet model, end to end** | Pixels via `SlotViT` | All layouts | Generates | **96.8 ± 0.3** | Ours, test split, 3 seeds |

Two architectural comparisons merit emphasis. First, ARLC trains exclusively on the $2 \times 2$ grid layout and transfers zero-shot across the remaining six layouts—a stricter cross-layout regime than joint seven-layout training. Second, Hersche et al. (2024b) report 87.1% for an MLP baseline, whereas our monolithic MLP scores 73.0%. Inspecting their specification reveals why: rather than feeding all objects and attributes into one flat MLP, their setup instantiates *separate* 3-layer width-1024 MLPs per attribute over panel-level probability mass functions (predicting each attribute's missing-panel PMF from the eight context panels alone and matching candidates post hoc via cross-entropy—the same generative paradigm as the facet model, with cross-entropy replacing Euclidean distance). Rebuilding that exact decomposed setup (`core/baselines/learnvrf_mlp.py`; 39 separate MLPs—one per constellation, component, and attribute—totalling 89.5M parameters) yields 94.6 ± 0.1% on our test split—confirming that the gap between 73.0% and 87.1–94.6% stems entirely from *hand-factoring the puzzle into independent `(layout, component, attribute)` streams outside the network* (the first design choice of Section 3.3). Even with 335× more parameters and per-layout specialization, the decomposed MLP trails the single shared 267k-parameter facet model by 2.4 points overall and by 5.7 points on the $3 \times 3$ grid (82.6% vs. 88.3% on unseen validation).

On 10-column I-RAVEN-X (`0–50`, `0–100`, and `0–1,000`), published candidate-picking benchmarks on ground-truth attributes report 95.0%, 95.0%, and 90.6% for learned ARLC (trained at range 50 and reconfigured for wider ranges), 100.0%, 100.0%, and 99.7% for programmed ARLC, and 82.2%, 79.6%, and 76.6% for GPT-4 (Hersche et al., 2024a, Table 5), with DeepSeek R1 reaching 84.0% and 82.8% at ranges 100 and 1,000 (Camposampiero et al., 2025, Table 1). We compare our generative 10-column models in Section 5.7 and Section 7.9.

## 5.2 Breakdown by spatial layout

Matched test accuracy (%) across the seven I-RAVEN constellations (seed 0; multi-seed spreads appear in Appendix D.2):

| Model | Centre | $2 \times 2$ grid | $3 \times 3$ grid | Left-right | Up-down | In-out | In-out grid |
|---|---|---|---|---|---|---|---|
| Symbolic template (rules given) | 99.9 | 96.0 | 95.5 | 100.0 | 100.0 | 99.9 | 97.3 |
| Facet model (XML labels) | 99.6 | 95.0 | 89.1 | 99.8 | 99.7 | 99.8 | 97.5 |
| Facet model (end to end) | 99.6 | 95.0 | 89.1 | 99.8 | 99.7 | 99.8 | 96.4 |
| Attribute GNN B | 99.8 | 95.2 | 85.5 | 100.0 | 99.9 | 99.7 | 97.5 |
| Attribute GNN A | 99.9 | 89.5 | 84.4 | 100.0 | 99.9 | 100.0 | 92.0 |
| Object GNN (16×) | 99.8 | 88.2 | 74.5 | 99.8 | 99.8 | 99.8 | 92.2 |
| MLP (seed 0) | 94.4 | 46.4 | 38.8 | 91.2 | 87.1 | 95.3 | 61.6 |
| ViT, width 224 | 99.1 | 92.8 | 80.5 | 99.8 | 99.6 | 99.8 | 80.0 |

Every structured model (and the width-224 ViT) saturates above 99% on the four single-object-per-component layouts (`centre`, `left-right`, `up-down`, `in-out`). Architectural separation concentrates entirely in the multi-object grids—above all the $3 \times 3$ grid, where the facet model trails the rules-given ceiling by 6.4 points (89.1% vs. 95.5%) while matching it within 1 point everywhere else. The width-224 ViT drops sharply on both $3 \times 3$ (80.5%) and `in-out grid` (80.0%). Note that our baseline ViT downsamples each panel to $80 \times 80$ pixels ($25$ patches per panel) rather than the $160 \times 160$ resolution ($100$ patches per panel) used by `SlotViT` (Section 4.6), which likely contributes part of its deficit on the finest grid shapes (conversely, the ViT matches its predictions directly against ground-truth XML candidate vectors rather than perceived candidates). Diagnostic runs training the ViT exclusively on the three grid layouts with smaller patch sizes ($8 \times 8$) or higher image resolution ($160 \times 160$) failed to improve any grid layout by more than 8 points, driving training loss near zero while stalling at 35–42% selection accuracy; the ViT solves grid puzzles only when single-object layouts are co-trained alongside them as an implicit curriculum (a full 42,000-puzzle $160 \times 160$ ViT run was not executed).

## 5.3 End-to-end perception and normalisation sensitivity

Replacing ground-truth XML annotations with `SlotViT` predictions reduces test accuracy by just 0.16 percentage points on seed 0 (97.19% to 97.03%; 97.0% to 96.8% across three seeds) and 0.18 points on validation. The entire drop occurs on `in-out grid` (97.5% to 96.4%), the sole layout with non-trivial recognition error; accuracy on all other six layouts is unchanged to the individual puzzle.

| Test puzzle subset (seed 0) | Share of test set | Facet matched accuracy |
|---|---|---|
| All 16 panels recognized without error | 95.6% | 97.2% |
| At least one panel misread (611 puzzles) | 4.4% | 92.6% |

Even when `SlotViT` misreads one or more panels in a puzzle, the facet model still solves 92.6% of those cases, as averaging across context rows dampens isolated single-panel attribute errors before nearest-candidate matching. (By comparison, pairing our earlier ResNet-18 recognizer—92.6% whole-puzzle recognition—with the symbolic rules template incurred a 2.0-point drop.)

This stage also revealed an architectural constraint against joint gradient fine-tuning: because facet layers omit bias terms and apply $L_2$ unit normalisation ($\operatorname{norm}(z) = z / \lVert z \rVert_2$) while value $0$ is encoded as the all-zero thermometer vector, replacing an exact zero vector with small continuous probabilities (e.g. $10^{-6}$) rescales noise to unit norm and corrupts downstream representations. Joint end-to-end training of perception and reasoning would therefore require replacing zero-centred unit normalisation or thermometer zero-padding first.

## 5.4 Sample efficiency and supervision control

To measure data efficiency, all models were retrained from scratch on prefixes of 300, 1,000, and 3,000 puzzles per layout and evaluated on the 7,000 unseen validation puzzles. To guarantee no baseline loses through under-training, PyTorch baselines scale epoch counts strictly inversely ($300 \times 6{,}000 / N$, holding total gradient updates constant across all budgets), whereas PyNeuraLogic facet runs scale epochs more conservatively (`200 / 120 / 80 / 80` epochs at `300 / 1,000 / 3,000 / 6,000` puzzles, i.e., 8× fewer total updates at $N = 300$ than at $N = 6,000$, making the facet model's low-data advantage conservative). Relational models and the MLP use three seeds per budget; for end-to-end evaluation, `SlotViT` was likewise retrained from scratch on the exact same 300, 1,000, or 3,000 training puzzles per layout (using the 2,000-puzzle recognizer at the 6,000 budget; Figure 5.1):

| Training puzzles / layout | Facet (XML) | Facet (end to end) | GNN B | GNN A | Object GNN | MLP | ViT 224 | ViT 224 (rows built in) |
|---|---|---|---|---|---|---|---|---|
| 300 | 90.4 ± 0.3 (53.6) | 90.1 ± 0.2 (53.4) | 86.8 ± 1.1 (51.3) | 85.5 ± 1.2 (49.5) | 28.8 ± 0.7 (0.9) | 25.5 ± 0.6 (0.7) | 15.6 (0.2) | 14.6 (0.1) |
| 1,000 | 94.4 ± 0.3 (61.4) | 94.2 ± 0.3 (61.1) | 94.2 ± 0.6 (64.6) | 93.8 ± 0.4 (63.3) | 67.7 ± 1.3 (20.6) | 47.9 ± 0.2 (7.9) | 18.6 (0.2) | 23.8 (0.5) |
| 3,000 | 96.4 ± 0.3 (66.3) | 96.1 ± 0.3 (66.0) | 96.1 ± 0.8 (66.8) | 95.8 ± 0.4 (65.8) | 86.7 ± 0.5 (49.8) | 65.4 ± 1.1 (19.7) | 45.8 (4.5) | 62.0 (13.3) |
| 6,000 | 96.9 ± 0.4 (68.2) | 96.7 ± 0.4 (67.8) | 95.8 ± 1.0 (64.7) | 95.1 ± 0.6 (62.4) | 90.3 ± 0.9 (54.7) | 72.4 ± 1.0 (28.1) | 93.4 (64.4) | 92.1 (62.1) |

(Bracketed exact values report three-seed means; full spreads appear in Appendix D. Seed-0 trajectories—used for the single-seed supervision control below—run 90.0, 94.1, 96.1, 97.3 with XML labels and 89.8, 93.9, 95.8, 97.1 end to end, within 0.4 points of the three-seed means everywhere.)

![**Figure 5.1.** Sample efficiency and parameter efficiency on I-RAVEN. Left: matched accuracy on 7,000 unseen validation puzzles versus training puzzles per layout (error bars: $\pm 1$ sd over three seeds). At 300 puzzles per layout, the end-to-end facet pipeline (`90.1%`) outperforms both the end-to-end ViT (`15.6%`) and the matched-supervision `Recognizer + Transformer` control (`18.9%`), so object labels alone do not explain the low-data gain. Right: one-shot test accuracy across 14,000 puzzles versus learnable parameter count on a log scale, showing that the 267k-parameter facet model and 592k end-to-end pipeline surpass both the 3.75M-parameter ViT (`93.1%`) and the 89.5M-parameter rebuilt per-attribute MLP (`94.6%`).](../figures/iraven_learning_curve.png)

**Perception degrades gracefully in low-data regimes.** Even when trained on only 300 puzzles per layout, `SlotViT` reads all 16 panels without error on 90% of unseen puzzles (96% at 3,000), and the end-to-end facet pipeline loses only 0.2–0.3 percentage points relative to ground-truth XML labels across all four dataset sizes (solving 78% of partially misread puzzles at 300 examples and 89% at 3,000). Consequently, at 300 puzzles per layout, the end-to-end facet pipeline outperforms the end-to-end ViT by **74.5 percentage points** (90.1% vs. 15.6%); the ViT requires 20× as many training puzzles (6,000 per layout) to surpass the facet model's 300-puzzle accuracy.

**Isolating relational structure from dense object supervision.** Because `SlotViT` receives panel-level object annotations during training whereas the end-to-end ViT receives only answer-panel descriptions, we evaluate our matched supervision control (`Recognizer + Transformer`, Section 4.6), which places an unstructured 6-layer Transformer directly atop the exact same `SlotViT` panel representations at each training budget:

| Training puzzles / layout | Facet, end to end (seed 0) | Recognizer + Transformer 64 (frozen) | Recognizer + Transformer 224 (frozen) | Recognizer + Transformer 64 (fine-tuned) |
|---|---|---|---|---|
| 300 | 89.8 (53.1) | 18.9 (0.4) | 17.6 (0.3) | 20.4 (0.5) |
| 1,000 | 93.9 (62.4) | 35.9 (1.8) | 32.5 (2.0) | 76.3 (33.4) |
| 3,000 | 95.8 (65.7) | 87.6 (56.0) | 88.8 (60.6) | 90.0 (59.8) |
| 6,000 | 97.1 (68.8) | 91.4 (59.1) | 95.1 (69.9) | – |

At 300 puzzles per layout, dense object supervision alone fails to rescue an unstructured reasoner: `Recognizer + Transformer` memorises training examples and scores 17.6–20.4%. Object labels therefore account for only 2–5 points of the 74-point gap, and **the remaining 69–72 points come from the relational reasoner as a whole**. This control does not say which of its properties earns them, because the Transformer differs from the facet model in several ways at once: it has no graph, no separate node for each attribute, and no built-in symmetry. Object supervision begins closing the ViT's deficit from 1,000–3,000 puzzles onward, requiring roughly 10× the training budget (3,000 puzzles fine-tuned, or 6,000 frozen) to reach the 90% threshold achieved by the facet model at 300 puzzles.

**Decomposing structural versus symmetry gains on I-RAVEN.** Within the symbolic-input curves at 300 puzzles, moving from object-level nodes (Object GNN: 28.8%) to per-attribute nodes (Attribute GNN A: 85.5%) contributes **+56.7 percentage points**, whereas adding relative symmetries (GNN B: 86.8%; Facet: 90.4%) adds a further 1.3–4.9 points. The Object GNN is itself a relational graph and reads the same labels, so a graph is not enough by itself: the large step comes from splitting objects into attributes. One control is missing here. A per-attribute MLP, which has the split but no message passing, reaches 94.6% at full data (Section 5.1), but we did not train it on 300 puzzles, so we cannot say how much of the low-data gain needs the graph at all.

Exact symmetry adds little on this benchmark once weights are shared. Attribute GNN B is 1.3 points above Attribute GNN A at 300 puzzles and 0.6 points above it on the test split (95.8 ± 1.1% against 95.2 ± 0.6%), and both differences are within the spread of three seeds. Chapter 6 looks at the cases where exact symmetry does matter: held-out attribute–rule combinations and transformations that the generator never produces.

## 5.5 Framework independence: architectural design over software stack

As framed in Section 3.3, PyTorch Attribute GNN B implements the same three design choices as the PyNeuraLogic facet template—per-attribute object nodes, unnamed/relative row-component-attribute symmetries, and within-row positional alignment indicators—under generic all-to-all message passing with `ReLU`, `LayerNorm`, and I-RAVEN regularisation rather than cloning Equations in Section 4.4 layer-for-layer. Across three seeds on the I-RAVEN test split, GNN B achieves 95.8 ± 1.1% against the facet model's 97.0 ± 0.3%, comes within 0.3 points of it at 1,000 and 3,000 training puzzles (94.2% vs. 94.4%, and 96.1% vs. 96.4%), and overlaps its seed range at full data (GNN B seeds span 94.6–96.8%, with the 1.2-point mean difference confined almost entirely to multi-object grids). Likewise, our rebuilt per-attribute MLP (94.6 ± 0.1%, Section 5.1) shows that at full data the attribute-component decomposition accounts for most of the gain over unstructured baselines.

We interpret this convergence as a central positive result: the inductive bias belongs to the *three structural choices*, independent of whether the network is executed in PyNeuraLogic or PyTorch. What lifted templates contribute is not superior gradient optimisation, but *declarative uniformity*: whereas GNN B required custom relative-feature engineering and bespoke symmetry unit tests, every symmetry in the lifted template follows automatically from omitted constant names under Theorem 3.1, single-line rule edits execute Chapter 6's ablations, and ternary background relations (`plus`) enter as plain facts without hypergraph redesign (Chapter 7).

## 5.6 Error analysis: rules versus count and spatial slots

**Uniform performance across attribute rules.** On unseen I-RAVEN validation puzzles, the facet model achieves identical 97.3% matched accuracy on puzzles containing Arithmetic rules and on puzzles without them. Per-rule exact attribute decoding across type, size, and colour confirms balanced mastery (Constant sits lowest solely because non-uniform grid panels inject random per-object values under Constant; Section 4.1):

| Model | Constant | Progression | Distribute Three | Arithmetic |
|---|---|---|---|---|
| Facet model | 83.7% | 89.7% | 88.7% | 83.8% |
| ViT, width 224 | 82.4% | 89.7% | 86.6% | 86.3% |

**Bottleneck on grid counts and spatial slot operations.** In contrast, whenever object count varies across a grid row, exact count prediction drops to 44–49%, and exact spatial slot occupancy drops to 51–71%. Because I-RAVEN distractors rarely perturb count and slot configuration simultaneously in isolation, approximate predictions still identify the nearest candidate (97% matched vs. 68% exact), but this spatial bottleneck accounts entirely for the 6.4-point deficit relative to the symbolic rules ceiling on the $3 \times 3$ grid. Structurally, I-RAVEN position rules implement discrete set union/difference and cyclic 9-slot shifts, whereas the facet model's `occ` channel applies dense linear projections lacking cyclic or set-algebraic equivariance.

## 5.7 Evaluation on I-RAVEN-X

On 3-column I-RAVEN-X (`0–10`), the plain facet model reaches 99.2% matched (97.0% exact; 99.6% / 97.7% on test), solving 95.0% of Arithmetic attributes exactly.

Scaling to 10-column rows (`3 × 10`, values `0–50`) shows how hard multi-operand addition is for these models. Across three seeds, the named-column facet model reaches 87.4 ± 1.8% matched but only 18.4 ± 3.0% whole-puzzle exact (Arithmetic exact: 20.7 ± 2.2%). Introducing *column roles* (Section 6.6) lifts performance to 94.2 ± 0.2% matched (27.6 ± 2.0% exact) and doubles Arithmetic exact accuracy to 39.6 ± 1.3% on unseen puzzles (36.0 ± 2.1% on the one-shot test split; Appendix D.6) using one fifth the parameters. Similarly, removing regularisation and training PyTorch Attribute GNN B for 7× more epochs reaches 97.9% (45.5%) and 98.2% (56.5%) across two seeds (Appendix E.2). Because PyNeuraLogic and PyTorch runs on $3 \times 10$ used different epoch budgets and regularisation tuned on I-RAVEN, we refrain from ranking frameworks on $3 \times 10$. On these mixed-rule puzzles, no model without built-in addition generates 9-operand Arithmetic reliably. The best is the unregularised GNN B, with 45.1% and 54.0% exact, a deficit masked by nearest-candidate matching.

This is not a limit of the architecture. When every attribute of every puzzle follows Arithmetic, the same network with the same unregularised recipe reaches **98.0% exact** on unseen puzzles after training on only 1,000 of them (Appendix E.2). Those puzzles contain 3,000 Arithmetic rows to complete, about as many as the 2,978 in the mixed training set. The two runs differ in two ways: the Arithmetic-only network never has to recognise the rule, and it saw each training puzzle 1,750 times instead of at most 425. We did not separate the two. The result does show that ten-column addition can be learned from examples without addition facts and without a built-in value symmetry, so the lack of these cannot be the whole reason why Arithmetic is hard in the mixed benchmark.

Supplying addition as background knowledge, together with unnamed values, removes the bottleneck. Rewriting the column-roles facet model with unnamed value constants, a local $\pm 2$ offset kernel, and learned walks over ternary `plus` facts (`facet_axis`, Section 7.9) solves 100.0% (100.0% exact) of unseen $3 \times 10$ puzzles (`0–50`) across all three seeds, and solves all 2,000 test puzzles on two seeds and 1,999 / 2,000 on the third (**99.98 ± 0.03% matched, 100.0% exact** across all four rules). Evaluated zero-shot on wider domains without retraining, the `0–50` checkpoints achieve **100.0% (100.0%)** on `0–100` and **99.97 ± 0.06% (100.0%)** on `0–1,000`. Removing `plus` preserves 100% exact accuracy on Constant, Progression, and Distribute across all three ranges while dropping Arithmetic to 10.3% (`0–50`), 6.7% (`0–100`), and 0.6% (`0–1,000`). As analysed in Section 7.9, this comparison prices explicit arithmetic knowledge rather than claiming arithmetic induction from raw data.

## 5.8 Computational cost

Declarative per-puzzle grounding in PyNeuraLogic carries a substantial memory and wall-clock price: every training puzzle is grounded into a distinct JVM object graph retained in RAM and updated sequentially one sample at a time on CPU.

| Workload | Peak JVM RAM | Wall-clock runtime |
|---|---|---|
| Facet model + content gates (I-RAVEN, 42,000 puzzles) | 327 GB | 15 h |
| Facet model + copy links ($3 \times 10$, values `0–1,000`) | 344 GB | 16 h |
| Value-axis testbed + learned `plus` ($3 \times 10$, values `0–50`) | 104–161 GB | 3–7 h |
| Facet model with unnamed values + `plus` ($3 \times 10$, values `0–50`) | 225 GB | 26–30 h (2–4 h grounding) |

Initial grounding requires 10–165 ms per puzzle once at startup, followed by ~14 minutes per full I-RAVEN training epoch on CPU; by contrast, parameter-matched PyTorch baselines train on a single GPU in a few gigabytes of VRAM. Inference remains lightweight: scoring the full 14,000-puzzle I-RAVEN test split both with XML labels and end to end required 15 minutes and 16 GB of RAM.
