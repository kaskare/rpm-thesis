# Chapter 6. What a symmetry buys and what a wrong one costs

Unless stated otherwise, cells report `matched % (exact %)` on unseen development puzzles, with single-seed values unmarked and three-seed replications reported as `mean ± sd` (full post-hoc test-split confirmations appear in Appendix D.6).

Whereas Chapter 5 compared distinct model families differing across multiple structural dimensions simultaneously, this chapter modifies *one symmetry at a time* within a fixed architecture to test four theoretical predictions from Chapter 3:

1. **Sample-complexity reduction from data symmetries:** Incorporating a valid data symmetry merges equiprobable training orbits, reducing the data required for a given accuracy by a factor governed by the symmetry's effective orbit ratio—yielding large gains in low-data regimes that vanish once training data saturates the domain.
2. **Parameter sharing versus exact invariance in-distribution:** Because empirical risk minimisation over a symmetric data distribution incentivises symmetric predictions, breaking exact invariance via constant labels while preserving full weight sharing should incur zero in-distribution penalty.
3. **Decisive role of exact invariance out-of-support:** Where training data cannot teach the symmetry—on held-out `(attribute, rule)` combinations or out-of-support task symmetries—exact invariance prevents catastrophic transfer drops, blocks generator-address shortcuts, and improves full-data accuracy when rules ignore permuted operand positions.
4. **Extrinsic versus conflicting misspecification:** Imposing an out-of-support symmetry that creates no label collisions imposes at most a finite-sample cost without capping asymptotic accuracy, whereas imposing a conflicting symmetry enforces an unbreakable accuracy ceiling predictable *a priori* from orbit dissent.

## 6.1 Experimental design

Each controlled ablation trains an identical template with a target symmetry built in and with that symmetry removed via the two mechanisms of Section 3.4: *identifying labels* (preserving shared rule weights while adding one-hot constant identifiers) and *separate weights* (duplicating weighted rules per constant, narrowed to match total parameter count so capacity never confounds symmetry, alongside full-width controls). Smaller training budgets receive increased epoch counts (300 epochs at $N = 100\text{--}200$, 200 at $N = 600\text{--}1{,}800$, 120 at $N = 1{,}000$, and 60 at $N = 6{,}000$, matching epochs identically between shared and ablated arms at every budget). Sections 6.2 and 6.3 evaluate two data symmetries and, on the value-axis testbed, the sharing of weights across values:

| Target symmetry | Effective group action | Base template | Dataset |
|---|---|---|---|
| Structural components | $\mathbb{Z}_2$ (order 2) | Facet model (267k) | I-RAVEN `left-right` + `up-down` |
| Object attributes | Size $\leftrightarrow$ colour exact; type across 3 of 4 rules | Facet model, column roles (288k) | I-RAVEN-X $3 \times 10$, values `0–50` |
| Weights shared across values | Translations ($\approx 50$ offsets), not exact because `plus` is given | Value-axis testbed (10.8k vs. 335k) | I-RAVEN-X $3 \times 10$, values `0–50` |

## 6.2 Data symmetries reduce sample complexity predictably

| Symmetry | Training puzzles | Shared weights | Separate weights | Matched gain |
|---|---|---|---|---|
| Components | 100 / layout (3 seeds) | 88.0 ± 1.9 (42.4 ± 3.0) | 73.8 ± 1.4 (19.4 ± 1.4) | **+14.2 ± 1.9** |
| | 1,000 / layout | 99.3 (95.6) | 98.5 (84.5) | +0.8 |
| | 6,000 / layout | 99.9 (97.7) | 100.0 (98.8) | −0.1 |
| Attributes | 600 (3 seeds) | 66.2 ± 2.7 (13.3 ± 2.8) | 52.7 ± 0.7 (3.6 ± 0.0) | **+13.5 ± 2.1** |
| | 6,000 (3 seeds) | 94.2 ± 0.2 (27.6 ± 2.0) | 87.9 ± 1.6 (15.4 ± 2.7) | **+6.3 ± 1.7** |
| Across values (`plus` given) | 100 | 99.0 (97.3) | 38.3 (4.0) | **+60.7** |
| | 600 | 99.9 (99.9) | 92.7 (81.0) | +7.2 |
| | 6,000 | 100.0 (100.0) | 98.4 (97.4) | +1.6 |

(Per-seed paired gains are tightly concentrated: $+12.0$ to $+15.4$ on components; $+11.5$ to $+15.7$ at 600 puzzles and $+4.8$ to $+8.1$ at 6,000 on attributes. Separate weights are matched in parameter count for components and attributes.)

**How to read the last three rows.** They do not price the shift symmetry. Both arms are given the `plus` facts and the testbed's built-in sum checks, and `plus` ties the values to a zero, so even the shared model is not exactly shift-equivariant (Section 3.3). What the ablation removes is the sharing of weights across values. It has one seed, and it cannot match parameter counts, because separate rules for 51 values raise the count from 10.8k to 335k. The exact shift symmetry is measured without `plus` in Section 7.4, where it lifts midpoint from 5.0 ± 0.5% to 60.3 ± 2.7% at 100 puzzles.

In all three experiments **the gain is largest with little data and shrinks as the data grows**. It vanishes by 6,000 puzzles on components ($-0.1$), and falls from $+13.5$ to $+6.3$ points on attributes and from $+60.7$ to $+1.6$ on weights shared across values. The gains in points should not be compared with each other, because the three experiments differ in model, dataset and training size. In particular, they do not show that a larger group gives a larger gain: components, a group of two, gain 14.2 points at 100 puzzles, while attributes, which pool two to three times the data, gain 13.5 at 600. The data multipliers below are the quantity that can be compared. Restoring full hidden widths to the separate-weight component and attribute models (doubling or tripling their parameters) yields virtually identical scores—75.6% on components at 100 puzzles and 52.5% on attributes at 600—confirming that data scarcity, not parameter bottlenecks, drives the deficit.

**Pre-counted sample-efficiency multipliers.** Where shared and separate-weight sub-networks have identical per-branch architecture (full-width separate weights), the exact data multiplier can be counted directly from the generator's rule distribution prior to training. For components, each puzzle emits one sample for `k0` and one identically distributed sample for `k1`; a separate-weight model trained on $2N$ puzzles gives each branch the exact same expected training stream as a shared model trained on $N$ puzzles, predicting an exact **factor of 2** (nearly tautological, serving as a clean check that multi-component weight sharing introduces neither constructive interference nor negative transfer). Attributes provide a non-trivial test: in I-RAVEN-X, size and colour carry all four rules with equal 25% probability, whereas type carries Constant, Progression, and Distribute (33% each) and *never* carries Arithmetic (Appendix B.3). Consequently, sharing weights across attributes multiplies effective training examples by **$2\times$ on Arithmetic** and up to **$3\times$ on non-Arithmetic rules** (an overall multiplier between 2 and 3). Both predictions were written prior to executing the $2\times$ and $3\times$ separate-weight runs:

| Symmetry & puzzle subset | Shared weights | Separate weights (scaled data) | Pre-training prediction | Empirical outcome |
|---|---|---|---|---|
| Components (all puzzles) | 100: **88.0 ± 1.9** | 200: **88.1 ± 0.2** | Equal ($2\times$ factor) | Matched to 0.1 points |
| Attributes (with Arithmetic) | 600: **63.0 ± 2.9** | 1,200: **60.8 ± 1.2** | Equal ($2\times$ factor) | Within 2.2 points (1 sd) |
| Attributes (without Arithmetic) | 600: **68.7 ± 2.8** | 1,200: **64.0 ± 0.8** | Separate behind ($>2\times$) | 4.7 points behind |
| Attributes (all puzzles) | 600: **66.2 ± 2.7** | 1,200: **62.6 ± 0.6**; 1,800: **69.8 ± 0.9** | Bracketed ($2\text{--}3\times$ factor) | Linearly $\approx 2.5\times$ |

Both pre-counted multipliers hold across three seeds, and they repeat on the untouched test split (separate components at 200 puzzles: 88.3 ± 0.6% vs. shared at 100: 88.4 ± 1.3%; shared attributes at 600: 68.3%, bracketed cleanly by separate weights at 1,200: 65.0% and 1,800: 72.3%; Appendix D.6). Within the spread of three seeds, a built-in symmetry saves about as many training examples as it pools (Figure 6.1).

![**Figure 6.1.** Sample-efficiency value of built-in symmetries. Matched accuracy (%) on unseen puzzles versus training set size for the facet model with shared symmetric weights versus separate per-component or per-attribute weights (at both full hidden widths and matched total parameter counts). Removing component or attribute symmetry requires $2\times$ and $2\text{--}3\times$ more training puzzles respectively, matching pre-training orbit counts. Error bars show $\pm 1$ standard deviation across three seeds.](../figures/data_factor.png)

**Verification in non-relational vision models.** Enforcing row-1/row-2 permutation invariance inside our black-box ViT (by pooling complete rows as an unordered set) produces the same intermediate-data boost once the transformer escapes chance: at 3,000 puzzles per layout, row symmetry lifts the width-64 ViT by **+20.0 ± 10.1 points** across three seeds (from 48.2 ± 5.2% to 68.2 ± 5.7%, per-seed gains +8.6 to +28.0) and the width-224 ViT from 45.8% to 62.0%, before vanishing at 6,000 puzzles in the high-capacity model (92.1% vs. 93.4%).

## 6.3 Parameter sharing versus exact invariance

Injecting one-hot constant labels breaks exact invariance at initialisation (random-weight discrepancy ~0.4) while retaining 100% parameter sharing across rule matrices. Evaluated in-distribution, labelled models match their strictly invariant counterparts across every dataset and budget:

| Ablation domain | Training puzzles | Strictly symmetric | Labelled (shared weights) | Separate weights (matched count) |
|---|---|---|---|---|
| Components | 100 (3 seeds) | 88.0 ± 1.9 | 89.5 ± 2.1 | 73.8 ± 1.4 |
| | 1,000 | 99.3 | 99.6 | 98.5 |
| Attributes | 600 (3 seeds) | 66.2 ± 2.7 | 64.8 ± 2.1 | 52.7 ± 0.7 |
| | 6,000 | 94.2 ± 0.2 (3 seeds) | 93.9 | 87.9 ± 1.6 (3 seeds) |

Paired per-seed differences between labelled and strictly symmetric templates average $+1.4 \pm 0.8$ points on components and $-1.3 \pm 0.7$ points on attributes—indistinguishable from seed variance—and trained labelled networks alter their predictions by at most 0.8–1.1 points under component mirroring or size–colour exchange. PyTorch Attribute GNNs A (absolute labels) and B (relative labels) exhibit the exact same parity across the I-RAVEN learning curve (0.3–1.3 points separation; Section 5.4). Because the training distribution itself is symmetric, gradient descent learns approximate invariance on the label weights while reaping the full sample-efficiency benefit of shared rule matrices. Sections 6.4 to 6.6 demonstrate the three regimes where weight sharing alone fails and exact invariance becomes essential.

## 6.4 Out-of-distribution generalisation beyond training support

**Compositional transfer to a held-out `(attribute, rule)` pair.** We removed every puzzle in which *size* follows *Progression* from the I-RAVEN training and selection splits (~4,000 remaining training puzzles per layout) and evaluated exact *size* decoding exclusively on unseen validation puzzles governed by `(Size, Progression)`:

| Model | `(Size, Progression)` held out | `(Size, Progression)` in training (3,000 / layout) |
|---|---|---|
| Facet model (3 seeds) | **88.6 ± 1.0%** | 89.1 ± 0.7% |
| Attribute GNN B, symmetric (3 seeds) | **84.7 ± 0.6%** | 87.4 ± 1.8% |
| Attribute GNN A, labelled (shared weights) | 42.3% | 85.9% |
| Object GNN | 20.6% | 83.2% |
| MLP | 19.7% | 68.0% |
| ViT, width 224 | 18.5% | 48.9% |

Models enforcing exact attribute equivariance cannot distinguish size from colour or type internally; having learned Progression on colour and type, the facet model and Attribute GNN B transfer zero-shot to size with negligible degradation ($-0.5 \pm 1.5$ and $-2.7 \pm 2.4$ points versus 3,000-puzzle full-distribution training, or $-2.1$ and $-1.6$ points versus 6,000 puzzles). By contrast, Attribute GNN A, which shares its message-passing matrices in the same way as B and matches B in-distribution, loses **43.6 points of exact size accuracy** (85.9% to 42.3%). Training data can teach a labelled network to ignore attribute identifiers only on the rule–attribute combinations it contains.

The loss is much smaller in matched accuracy, the main metric of this thesis. On the 2,368 unseen puzzles with this pair, GNN A falls by 7.9 points (97.4% to 89.5%) and GNN B by 0.2 (97.6% to 97.4%), because a wrong size often still leaves the right candidate nearest. Outside the training support, exact equivariance is therefore worth more than 40 points of exact decoding over weight sharing alone, but about 8 points of matched accuracy. This rests on a single held-out run of GNN A. The facet model with attribute labels, which would test the same thing inside one architecture, was not trained on this split.

**Zero-shot transfer to an unseen spatial layout.** When trained on six I-RAVEN layouts omitting `up-down` entirely and evaluated zero-shot on `up-down`, all three per-attribute graph models—including labelled GNN A—transfer seamlessly (Facet: **99.1%**, GNN B: **99.5%**, GNN A: **99.9%** matched), whereas models lacking slot-decoupled attribute nodes fail near chance (Object GNN: 23.6%, ViT 224: 14.0%, MLP: 13.3%; exact decoding is 0% everywhere because output weights for `up-down`'s two dedicated position slots receive zero training gradients). Because GNN A transfers alongside GNN B, unseen-layout transfer belongs to the *factored attribute graph* (Choice 1) rather than exact component symmetry (Choice 2).

**Zero-shot transfer to unseen value magnitudes.** Because the value-axis template assigns zero parameters to specific value constants, checkpoints trained on $3 \times 10$ puzzles over `0–50` execute directly on `0–100`, achieving 100.0% (100.0%) from 6,000 training puzzles and 98.1% (96.8%) from 100 puzzles—whereas per-value models and fixed-length thermometer-code architectures cannot even instantiate uninitialised input dimensions above 50 (see Section 7.9 for full transfer up to `0–1,000` inside the main facet model).

## 6.5 Task symmetries block generator shortcuts

On 10-column I-RAVEN-X, exchanging complete rows 1 and 2 is a *task-valid extrinsic symmetry*: swapping the two context rows leaves the missing value of row 3 unchanged, yet the generator never emits the swapped Distribute configuration because it constructs Distribute rows as fixed-step cyclic shifts of row 1 (Section 3.5). Models lacking built-in row-exchange invariance are therefore free to exploit row-order artifacts specific to the generator.

Gated copy links (Section 4.5) expose this shortcut starkly across three seeds:

| I-RAVEN-X ($3 \times 10$, values `0–50`, 3 seeds) | As generated | Rows 1 and 2 exchanged |
|---|---|---|
| Facet + copy links, **per-panel gates** (panel addresses named) | **97.7 ± 0.6%** | 60.0% / 58.8% / 59.9% |
| Facet + copy links, **content gates** (row symmetry preserved) | 93.7 ± 1.3% | Identical (93.7 ± 1.3%) |
| Plain facet model (row symmetry preserved) | 87.4 ± 1.8% | Identical (87.4 ± 1.8%) |

Assigning each context panel its own gate parameters yields the highest headline benchmark accuracy (97.7% unseen; 96.7 ± 0.5% test)—yet swapping rows 1 and 2 collapses accuracy by **~38 percentage points** on every seed! On puzzles containing a Distribute attribute, matched accuracy plunges from 98.3% to 39.5% and exact Distribute decoding collapses to **1.0–1.2%**. Because cyclic row shifts place the missing third-row element at fixed relative column coordinates in rows 1 and 2, per-panel gates simply memorised *which panel address to copy* rather than inducing the set-completeness rule. Computing copy gates purely from panel content closes that address shortcut, sacrificing 4.0 points on raw generator output (93.7% unseen; 93.7 ± 1.9% test) in exchange for exact invariance under row permutation. (A wiring control routing copy links from an unrelated puzzle's panels gains only +1.9 points versus +12.4 for genuine copy links, confirming that content gates transmit true panel values rather than mere residual capacity.)

PyTorch baselines confirm that this vulnerability occurs specifically in the gap between data symmetries and extrinsic task symmetries:

| Matched accuracy: generated $\to$ rows 1 ↔ 2 swapped | I-RAVEN (data symmetry) | I-RAVEN-X $3 \times 10$ (extrinsic task symmetry) |
|---|---|---|
| Attribute GNN B (row-symmetric) | 96.8% $\to$ identical | 85.8% $\to$ identical |
| Attribute GNN A (row-labelled) | 95.0% $\to$ 95.0% | 95.0% $\to$ **55.5%** (Distribute exact: 59.9% $\to$ 1.0%) |
| Object GNN | 91.3% $\to$ 91.3% | 84.0% $\to$ **52.7%** |
| MLP | 72.8% $\to$ 72.4% | 84.4% $\to$ **47.7%** |
| ViT, width 64 | 79.1% $\to$ 78.9% | 52.9% $\to$ **38.5%** |

On I-RAVEN, where the generator samples rows 1 and 2 symmetrically, every unconstrained baseline learns approximate row invariance automatically. On $3 \times 10$, every model we tested without built-in row invariance collapses under row exchange. This includes Attribute GNN A: its 9.2-point lead over GNN B (95.0% against 85.8%) turns into a deficit of 30 points. The lead itself has two possible sources, the Distribute shortcut and the regularisation. Both models were trained with settings tuned on I-RAVEN, and GNN B reaches 97.9–98.2% without them (Section 5.7), but GNN A was not rerun that way. High in-distribution accuracy on a synthetic benchmark does not distinguish rule induction from generator memorisation; enforcing extrinsic task symmetries closes the shortcut.

## 6.6 Extrinsic operand symmetry improves full-data accuracy

In 10-column I-RAVEN-X Arithmetic, the eight interior columns (`c2`–`c9`) act as commutative summands ($c_{10} = \sum_{j=1}^9 c_j$ or $c_1 = \sum_{j=2}^{10} c_j$), and Distribute answers likewise depend only on the unordered multiset of observed values. However, because the generator samples sequential operands from shrinking residual budgets with column-dependent zero frequencies (Appendix B.2), interior column permutations lie outside the training distribution's support.

Replacing 10 named column indices (`1,411k` parameters) with three *column roles* (`first`, `mid`, `last`; `288k` parameters) builds exact $S_8$ middle-column permutation invariance into the facet template. Prior to running the comparison, we predicted that Arithmetic exact accuracy would rise without degrading directional Progression (since first, last, and mean middle representations suffice to determine linear progressions):

| I-RAVEN-X ($3 \times 10$, values `0–50`, 6,000 puzzles, 3 seeds) | Named columns | Column roles (`first` / `mid` / `last`) |
|---|---|---|
| Matched accuracy | 87.4 ± 1.8% | **94.2 ± 0.2%** |
| Exact: Arithmetic | 20.7 ± 2.2% | **39.6 ± 1.3%** (test: **36.0 ± 2.1%** vs. 20.9 ± 0.5%) |
| Exact: Distribute | 11.3 ± 1.3% | **22.9 ± 0.8%** (test: 21.6% vs. 10.5%) |
| Exact: Progression | 86.0 ± 7.5% | 92.8 ± 1.6% |
| Exact: Constant | 95.8 ± 2.5% | 97.5 ± 2.8% |
| Matched under middle-column swap (`c2` ↔ `c3`) | 71.1 ± 1.0% | Identical (94.2 ± 0.2%) |
| Parameters | 1,411k | 288k |

Column roles deliver the largest full-data symmetry gain in this chapter (**+6.8 ± 1.6 points matched** per seed; 94.3 ± 0.5% vs. 87.1 ± 2.0% on test), nearly doubling exact Arithmetic and Distribute decoding while eliminating the named-column model's 16.3-point drop under `c2` $\leftrightarrow$ `c3` exchange. (Because column roles were selected while monitoring unseen validation puzzles—where all three seeds share the same 507 Arithmetic instances—we foreground the one-shot test gain of $+15.1 \pm 1.8$ points on Arithmetic exact, 36.0% vs. 20.9%, which reflects a 1.4-standard-error regression to the mean.) A parameter-matched control widening column roles to `64 / 144 / 288` (1,390k weights) reaches 94.9% matched, confirming that operand-order invariance—rather than parameter reduction—drives the improvement.

## 6.7 Misspecified symmetries: out-of-support versus conflicting

Finally, we test two deliberately misspecified symmetries built exactly into the facet model on $3 \times 3$ I-RAVEN-X (`0–10`), with predictions logged prior to training:

1. **Task-invalid out-of-support symmetry — Columns 1 and 2 tied (`--columns tie12`).** Rendering $(a, b, c)$ indistinguishable from $(b, a, c)$ is a valid symmetry for Constant, Distribute, and addition ($a + b = c$). On Progression it maps $(a, b, c)$ outside valid grammar without creating label conflicts; on non-negative subtraction ($c = a - b \ge 0$), every valid row satisfies $a \ge b$, so $c = |a - b| = \max(a, b) - \min(a, b)$ remains uniquely determined from the unordered multiset $\{a, b\}$ while changing from a linear function $a - b$ into a piecewise-linear one. *Pre-training prediction:* zero asymptotic ceiling, at most a finite-sample penalty.

| Per-rule exact %: Constant / Progression / Distribute / Arithmetic | 6,000 training puzzles | 600 training puzzles |
|---|---|---|
| Plain facet model (test matched/exact: 99.6% / 97.7% and 95.7% / 82.6%) | 99.6 / 99.5 / 99.3 / 95.0 | 99.6 / 99.3 / 89.2 / 76.2 |
| Columns 1 ↔ 2 tied (test matched/exact: 98.9% / 94.3% and 92.6% / 78.4%) | 99.6 / **100.0** / 96.3 / 89.9 | 99.6 / 99.5 / **94.7** / 62.4 |

As predicted, no accuracy ceiling emerges: at 6,000 puzzles the tied model matches 98.6% unseen (98.9% test, 94.3% exact) and solves 100.0% of Progression instances exactly, while gaining +5.5 points on Distribute at 600 puzzles where the symmetry is valid. Splitting the 484 unseen Arithmetic rows by operator confirms the exact mechanism behind the 13.8-point Arithmetic penalty at 600 puzzles: on commutative addition ($c = a + b$, 238 rows), tying columns 1 and 2 actually *improves* accuracy from **70.2% to 73.5%** (+3.3 points), whereas on non-commutative subtraction ($c = a - b$, 224 rows) it drops accuracy from **80.8% to 47.3%** (−33.5 points), recovering to **89.3%** (versus 96.9% plain; addition 89.5% vs. 92.9%) at 6,000 puzzles.

2. **Conflicting symmetry — Folded values (`--fold-values`, $v \leftrightarrow 10 - v$ invariance).** Crucially, value reflection itself is a valid *equivariance* of Constant, Progression, and Distribute (Section 3.5); the conflict arises because `--fold-values` assigns identical input codes to $v$ and $10 - v$ while training against unfolded output codes, enforcing reflection **invariance** ($f(10 - x) = f(x)$) rather than equivariance. For Constant, Progression, and Distribute, both $x$ and its reflection occur with equal probability and demand distinct answers whenever $y \neq 5$, predicting modal-classification ceilings of **54.4% (Constant), 56.0% (Progression), and 55.0% (Distribute)** (while Arithmetic has no forced reflection cap, raising the pooled theoretical ceiling on `size` and `color`—where 25% of rows are Arithmetic—to ~66%, versus ~55% on `type` which excludes Arithmetic).

| Metric | 600 training puzzles | 6,000 training puzzles |
|---|---|---|
| Plain facet model (matched) | 95.1% | 99.2% |
| Folded-value model (matched; whole-puzzle exact) | 39.7% (14.0%) | 46.6% (13.4%) |
| Folded-value bit-threshold exact (`facet_decode`: type / size / colour) | 57% / 52% / 49% | 52% / 53% / 50% |

Because the facet model trains under **MSE loss** rather than 0–1 classification (Wang et al., 2023a, Theorem 4.8), the Bayes-optimal reflection-invariant thermometer prediction on an equiprobable pair $\{y, 10 - y\}$ is the posterior mean vector (with entries at $0.5$ across middle bits). Summing thermometer bits (`round(sum)`, `facet_rule_eval.py`) therefore predicts the midpoint $5$ on conflicting pairs, collapsing test exact accuracy to **21.1% on Constant, 40.4% on Progression, 9.3% on Distribute, and 25.8% on Arithmetic** (14.3% whole-puzzle exact). Under independent per-bit rounding (`facet_decode`, where IEEE round-to-even snaps $0.5$ to $0$, recovering $\min(y, 10 - y)$ like a modal classifier), per-attribute exact accuracy is 49–57% at 600 puzzles and 50–53% at 6,000, so ten times more data brings no gain.

The predicted ceiling explains this only in part. On type, the scores are at the ceiling of about 55% (57% at 600 puzzles is above it by less than two standard errors). On size and colour they are 49–53%, well below the ceiling of about 66%. There the ceiling is respected, but something else limits the model, and we did not find out what.

## 6.8 Summary

| Action of symmetry on valid puzzles | Theoretical prediction (Chapter 3) | Empirical measurement |
|---|---|---|
| Maps onto equiprobable valid puzzles (data symmetry) | Saves data by effective orbit factor; vanishes at saturation | Components $+14.2$ pts at 100 puzzles and $-0.1$ at 6,000; attributes $+13.5$ pts at 600 and $+6.3$ at 6,000; data multipliers of $2\times$ (components) and $2\text{--}3\times$ (attributes) hold within seed spread |
| Weight sharing only (invariance broken via labels) | Zero loss in-distribution; severe drop out-of-support | Within $\pm 1.4$ pts in-distribution; on held-out `(Size, Progression)`, exact size 42.3% vs. 84.7 ± 0.6% and matched 89.5% vs. 97.4 ± 0.3% (labelled model: one seed) |
| Maps onto valid puzzles outside generator support (task-valid extrinsic) | Zero error on true rule; blocks shortcuts; aids invariant rules | Content gates invariant under row swap (93.7% vs. per-panel shortcut drop 97.7% $\to$ 59.6%); column roles boost Arithmetic exact 20.9% $\to$ 36.0% on test |
| Maps outside valid puzzle grammar (task-invalid extrinsic) | No conflict ceiling; finite-sample cost only | Tied columns 1 ↔ 2 reach 98.6% matched (100% Progression) at 6,000 puzzles; $-3.0$ pts matched at 600 |
| Maps onto valid puzzles with different answers (conflicting) | Accuracy ceiling fixed by orbit dissent | Value reflection gives 49–57% exact per attribute at 600 puzzles and 50–53% at 6,000 (predicted ceilings: about 55% on type, about 66% on size and colour) |

The qualitative predictions of Chapter 3 and its two data multipliers hold on the benchmark, within the limits stated above: the held-out comparison has one labelled run, and the reflection ceiling is reached only on type. Chapter 7 now sharpens the first and last rows of this table into exact point predictions on a single architecture by holding the network fixed and varying only the target rule.
