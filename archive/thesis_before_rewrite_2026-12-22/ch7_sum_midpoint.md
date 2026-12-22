# Chapter 7. One model, two rules: sum and midpoint

Unless noted otherwise, cells report exact accuracy (%) on the tested rule over unseen puzzles (~500 rule instances per evaluation). Core comparisons on *sum* and *midpoint* at 100 and 600 training puzzles—including shared, per-value, `plus`, scaling, and step-reading variants—report `mean ± sd` across three random seeds; 6,000-puzzle cells and auxiliary control rules (*mirror*, *lookup*) represent single runs ($\approx \pm 2.2$ points binomial standard error).

Chapter 6 varied symmetries across distinct models and datasets. This chapter isolates the price of a symmetry cleanly by holding the neural architecture fixed and varying *only* the target rule across two binary operations matched in functional form, table cardinality, and operand symmetry, differing solely under uniform value shifts. Doing so tests whether Arithmetic is the hardest rule on I-RAVEN-X (Section 5.7) because addition is intrinsically complex, because its value table is large, or simply because standard relational architectures lack addition's symmetry group. Sections 7.1 to 7.8 study this question on controlled 3-column value-axis templates, for which the answer is clear; for 10-column rows it remains partly open (Section 7.10). Section 7.9 transplants the resulting design directly into the full facet model on 10-column I-RAVEN-X.

## 7.1 Matched rule twins: sum and midpoint

Consider three-panel rows $(a, b, c)$ over integer values $0\text{--}50$:

| Property | Sum | Midpoint |
|---|---|---|
| Functional definition | $c = a + b$ | $c = (a + b) / 2$ |
| Valid in-range table rows | 1,225 ($a, b \ge 1, a + b \le 50$) | 1,250 ($a \neq b, a + b$ even) |
| Operand commutativity ($a \leftrightarrow b$) | Yes | Yes |
| Uniform shift invariance $(a+s, b+s, c+s)$ | **No** ($p + q = 2$) | **Yes** ($p + q = 1$) |

Both rules are homogeneous linear combinations $c = pa + qb$ over ~1,250 valid triples and commute in their inputs. By Proposition 1 (Section 3.6.1), however, midpoint depends purely on relative differences ($c = b - (b - a)/2$) and survives uniform shifts, whereas sum requires an absolute zero reference—just as Constant, Progression, and Distribute Three on the benchmark preserve shifts while Arithmetic breaks them. Crucially, sum is *not* an asymmetric rule: every linear rule $c = pa + qb$ admits an equally large two-parameter group of valid moves $(a + s_1, b + s_2, c + ps_1 + qs_2)$, including single-operand shifts $(a + s, b, c + s)$ for sum. The twins differ strictly in *which* group they preserve.

**Controlled benchmark construction (`data_prep/rule_twins.py`).** We generated four $3 \times 3$ I-RAVEN-X datasets over values `0–50`, keeping Constant, Progression, and Distribute Three intact alongside standard attribute distributions and splits, while replacing Arithmetic in turn with **sum**, **midpoint**, and two diagnostic controls:
- **Mirror ($c = 2a - b$):** Rearranges midpoint triples so the answer extrapolates *outside* $[a, b]$ (like sum) while retaining shift equivariance ($p + q = 2 - 1 = 1$), testing whether interpolation versus extrapolation confounds midpoint's advantage.
- **Lookup ($b = g(a), c = g(b)$):** Applies a fixed asymmetric non-bijective mapping $g$ over `0–50`, constructed via Weisfeiler–Leman colour refinement to possess a trivial automorphism group (unlike a permutation, which always commutes with its own powers) across a tiny 51-row table.

## 7.2 Value-axis twin models

- **Shared (shift-equivariant on $\mathbb{Z}_{101}$):** The value-axis template (Section 4.5) closed into the prime cyclic ring $\mathbb{Z}_{101}$ (preventing boundary artifacts on `0–50`, outputting a 101-way softmax over `v0`–`v100`) with a full-range offset kernel and no `plus` facts (14,785 parameters; exact shift equivariance verified to $7 \cdot 10^{-17}$ on random weights).
- **Per value (symmetry removed on `[0, 50]`):** Identical rule structure with independent weights duplicated per value constant over the bounded 51-value domain `v0`–`v50` (459,635 parameters; 51-way softmax, zero value symmetry; `--ring` is disabled for `--per-value` in `value_axis.py`).

**Forward pass of the shared ring model.** For a single attribute on a single-object (`center_single`) puzzle with panel value $x_p \in \mathbb{Z}_{101}$, let $v \in \mathbb{Z}_{101}$ index candidate values and $w_k$ ($k \in [-50, 50]$) denote learned offset embeddings. Reading each row $\rho$ across adjacent panel pairs $(p, q)$—with question-row context pair $(p_a, p_b)$, row value-occupancy count $\pi_\rho(v)$, row distinct-value count $\delta_\rho$, and cross-row overlap count $\kappa_\rho$—the grounded template evaluates:

```math
h_p(v) &= w_{v - x_p} && \text{[offset kernel from panel } p\text{]}\\
e_{p,q}(v) &= \tanh\big( M_1 h_p(v) + M_2 h_q(v) \big) && \text{[adjacent pair feature at } v\text{]}\\
d_\rho &= M_4 \operatorname*{mean}_{(p,q) \in \rho} M_3 \sum_{v} e_{p,q}(v) && \text{[pooled row descriptor]}\\
c &= \tanh\Big( N_1 \operatorname*{mean}_{\rho = 1,2} d_\rho + N_2 d_3 + a_1 \operatorname*{mean}_{\rho = 1,2} \delta_\rho + a_2 \delta_3 + a_3 \operatorname*{mean}_{\rho = 1,2} \kappa_\rho + b_1 \Big) && \text{[rule context]}\\
c' &= \tanh(N_3 c + b_2)\\
o(v) &= \tanh\Big( N_4 c' + K_1 h_{p_b}(v) + K_2\, e_{p_a,p_b}(v) + a_4 \sum_{\rho = 1,2} \pi_\rho(v) + a_5\, \pi_3(v) \Big) && \text{[value readout]}\\
P(v) &= \operatorname{softmax}_v \; n^{\top} \tanh\big( N_5\, o(v) + b_3 \big)
```

Training minimises MSE between $P(v)$ and the one-hot target value. Every $v$-dependent term relies exclusively on relative differences $v - x_p$ and point counts $\pi_\rho(v)$, guaranteeing exact shift equivariance $P(v + s) = P(v)$. At the same time, the readout $o(v)$ illustrates Proposition 5 (Section 3.6.3): because $c'$ is pooled over all $v \in \mathbb{Z}_{101}$ and no term computes cross-row offsets $x_{p_a} - x_{p_1}$, $o(v)$ scores values solely by their offsets from the question row $(p_a, p_b)$ (plus occasional exact value collisions $\pi_{1,2}(v)$). Each chapter variant alters a single component of these equations: *per value* indexes $w$ and value matrices by $v$; *learned `plus`* adds a latent state propagated along rows via `plus(U, W, V)` into $c$ and $o(v)$; *doubled/scaled* kernels (Section 7.7) express $v - x_p$ in row-specific step units; and the *step-reading descriptor* adds $\tanh$-projected direct pairwise steps $M_6 \operatorname{mean}_{(p,q)} M_5 w_{x_q - x_p}$ to $d_\rho$.

We compare these templates against the thermometer-code **facet model** (278,088 weights, no value-shift symmetry) and two non-neural baselines: an untrained **memorising table** returning observed training answers `(a, b) -> c`, and the oracle-rule **orbit-counting learner** of Section 3.6.2. Crucially, every trained model here treats discrete values as symbolic constants or bit codes rather than native floating-point scalars; Section 7.8 contrasts them directly with numerical linear regression.

## 7.3 Pre-training orbit predictions

Applying Propositions 2–4 (Section 3.6) yields three quantitative predictions prior to training:

- **Midpoint sample savings:** Shift equivariance collapses midpoint's 1,250 pairs into 50 non-zero even first-difference orbits $b - a \in \{\pm 2, \dots, \pm 50\}$. Observing 100 training puzzles (57 midpoint question rows) covers 32 of 50 orbits, allowing the counting learner to solve **80.0%** of unseen rows (74.8% analytical expectation) and 99.8% at 600 puzzles.
- **Sum conflict ceiling:** Sum's 1,225 rows partition into 97 first-difference orbits within which $c - b = a$ takes distinct values on every row. Up to accidental cross-row value collisions, any question-row shift-equivariant learner is capped at $97 / 1{,}225 = \mathbf{7.9\%}$ exact accuracy regardless of dataset scale (Wang et al., 2023a, Theorem 4.3).
- **Parity without shift symmetry:** Removing shift equivariance leaves ~1,250 independent pairs for both rules; the memorising table confirms identical coverage trajectories on sum (4.7% / 24.1% / 90.7%) and midpoint (5.0% / 21.6% / 90.5%) at 100 / 600 / 6,000 puzzles.

## 7.4 Empirical separation and conflict ceiling

Single-seed exact accuracy (%) across all four rules at `100 / 600 / 6,000` training puzzles:

| Model | Parameters | Sum | Midpoint | Mirror | Lookup |
|---|---|---|---|---|---|
| Shared (shift-equivariant) | 14,785 | 4.7 / 6.9 / 7.1 | **57.4 / 89.3 / 92.7** | 45.3 / 78.3 / 88.1 | 35.9 / 74.3 / 77.7 |
| Per value (no value symmetry) | 459,635 | 4.9 / 19.3 / 69.8 | 5.7 / 17.8 / 75.2 | 4.6 / 15.7 / 63.2 | 53.0 / 97.5 / 97.5 |
| Facet model (600 / 6,000) | 278,088 | 31.2 / 65.5 | 24.0 / 76.6 | 14.7 / 41.9 | 60.3 / 97.1 |
| Memorising learner (untrained) | – | 4.7 / 24.1 / 90.7 | 5.0 / 21.6 / 90.5 | 4.0 / 19.7 / 91.7 | 65.3 / 100 / 100 |
| Orbit-counting learner (shift) | – | 3.6 / 6.3 / 7.3 | 80.0 / 99.8 / 100 | 70.8 / 98.0 / 100 | 82.0 (ceiling) |

Replicating the core sum and midpoint comparison across **three seeds** at 100 and 600 puzzles under a selection rule fixed before the runs (maximum whole-puzzle exact accuracy on selection puzzles) confirms the single-run numbers within 3 points (Figure 7.1):

| Model (3 seeds) | Sum (100) | Sum (600) | Midpoint (100) | Midpoint (600) |
|---|---|---|---|---|
| Shared (shift-equivariant) | 4.5 ± 2.3% | 6.2 ± 0.8% | **60.3 ± 2.7%** | **91.0 ± 3.4%** |
| Per value (no value symmetry) | 4.8 ± 0.6% | 19.4 ± 1.1% | 5.0 ± 0.5% | 18.0 ± 0.9% |

![**Figure 7.1.** Exact rule accuracy (%) on *sum* and *midpoint* versus training set size for the shift-equivariant value-axis convolution (`shared`), the same model augmented with learned `plus` walks, and the unshared `per-value` ablation. Points at 100 and 600 puzzles show three-seed means ($\pm 1$ sd); 6,000 puzzles is one run. The horizontal dashed line marks sum's pre-counted 7.9% conflict ceiling; the dotted curve shows the ideal shift-orbit counting learner.](../figures/twins_sum_midpoint.png)

Viewed as a $2 \times 2$ interaction at `100 / 600` puzzles, symmetry alignment governs performance completely:

| Target rule vs. architecture | Shift built in (`shared`) | No value symmetry (`per value`) |
|---|---|---|
| Rule preserves shift (**midpoint**) | **60.3% / 91.0%** | 5.0% / 18.0% |
| Rule breaks shift (**sum**) | **4.5% / 6.2%** (ceiling: 7.9%) | 4.8% / 19.4% |

1. **Equal difficulty without shift symmetry.** Under `per value` weights, sum and midpoint lie within 1.4 percentage points of each other across three seeds at 100 and 600 puzzles (and within 5.4 points at 6,000), tracking the untrained memorising learner precisely as predicted by permutation-equivariant kernel theory (Mohamadi et al., 2024). Likewise, the thermometer-code facet model shows no systematic preference (leading slightly on sum at 600 puzzles—24.7% vs. 21.8% on test—and on midpoint at 6,000). On *mirror* ($c = 2a - b$), models without shift symmetry score noticeably lower (63.2% vs. 69.8% per value, 41.9% vs. 65.5% facet, 10.2% vs. 26.4% MLP): unlike sum and midpoint, mirror breaks operand commutativity ($a \leftrightarrow b$), opposes argument monotonicity on thermometer codes ($\partial c / \partial a = +2$ vs. $\partial c / \partial b = -1$, doubling encoding error on $a$), and concentrates valid rows strongly around $a = 25$.
2. **Order-of-magnitude divergence under shift equivariance.** With 3% of the parameters and one tenth the training data, `shared` at 600 puzzles (91.0 ± 3.4%) surpasses `per value` at 6,000 puzzles (75.2%), and *mirror* rises alongside midpoint (78.3% at 600, 88.1% at 6,000), confirming that shift invariance—not interpolation between operands—drives the gain. (Mirror plateaus slightly below midpoint under `shared`—88.1% vs. 92.7%—because mirror spans all integer first steps $b - a \in [-25, 25] \setminus \{0\}$, colliding with Progression on both $\pm 1$ and $\pm 2$, i.e. 81 / 503 = 16.1% of unseen rows, whereas even-step midpoint collides only at $\pm 2$, 33 / 505 = 6.5%.)
3. **Sum stays at its conflict ceiling.** The ceiling is a theorem about this architecture (Proposition 4), so the runs could not have refuted it. They check that the implementation has the symmetry it claims, and they show how close training comes to the bound. On sum, `shared` scores 1.8–7.1% across all six seeded runs and 7.1% at 6,000 puzzles. Across all 172 evaluated checkpoints of the nine `shared` sum runs, only 8 exceed 7.9% (peaking at 9.7% in the 6,000-puzzle run whose evaluated epochs average 7.9%), matching $+1.48$ binomial standard errors over 507 unseen sum rows ($\pm 1.20$ percentage points at 7.9%), while the terms that count value overlap across rows ($\kappa_\rho$ and $\pi_{1,2}(v)$ in Section 7.2) carry no information about independent row-3 sums (Section 3.6.3). Relative to `per value` at 6,000 puzzles, the mismatched shift prior costs 62.7 percentage points.
4. **Table-to-orbit ratio governs conflict severity (*lookup* and small-domain Arithmetic).** Despite having zero symmetry, `per value` masters *lookup* from 600 puzzles (97.5%) because its table contains only 51 entries. Crucially, even the shift-equivariant `shared` model reaches **77.7%** on lookup despite 0% shift survival, because over 51 random pairs, distinct first differences $b - a$ nearly identify each row uniquely ($|\text{orbits}|/|\text{table}| \approx 42 / 51 = 82.0\%$ theoretical ceiling). The same ratio explains why shift-equivariant `value_axis` without `plus` scores **70.7%** on $3 \times 3$ `0–10` Arithmetic and **65.7%** on I-RAVEN Arithmetic (where small ranges and ~45% zero operands make $c = b$ whenever $a = 0$), collapsing to 7–11% only once domain size reaches `0–50` ($|\text{table}| \gg |\text{orbits}|$). On these three-panel tables, the sample bottleneck comes from a large table *without* an aligned symmetry.

## 7.5 Orbit-bounded generalisation on unseen steps

Why does `shared` trail the ideal counting learner on midpoint (60.3% / 91.0% / 92.7% versus 80.0% / 99.8% / 100%)? First, unlike the oracle counting learner, the neural network must infer *which* rule governs each row: when a midpoint row exhibits first step $b - a = \pm 2$ (33 of 505 unseen rows), its question row is identical to a step-$\pm 2$ Progression row, and at 6,000 puzzles `shared` misclassifies all 33 while solving 469 / 472 of the remaining rows.

More fundamentally, partitioning the 505 unseen midpoint rows by whether their first-step orbit $b - a$ appeared in any training question row confirms Proposition 11 (Section 3.6.6) across all three seeds:

| Shared model on midpoint (seeds 1 / 2 / 3) | First step $b - a$ observed in training | First step $b - a$ unseen in training |
|---|---|---|
| 100 training puzzles | 71.5% / 77.5% / 77.2% (of 404 rows) | **0% / 0% / 0%** (of 101 rows) |
| 600 training puzzles | 87.3% / 93.3% / 93.1% (of 504 rows) | **0% / 0% / 0%** (of 1 row) |

Across every seed and budget, accuracy on unobserved first-step orbits is identically **zero**. Because each offset vector $w_k$ is parameterised independently without smoothness constraints, the discrete kernel cannot interpolate $c = b - (b - a)/2$ to unseen offsets. Pooling all three seeds by training-orbit multiplicity makes the orbit-by-orbit learning curve explicit:

| Training question rows in test row's orbit | 0 | 1 | 3–4 |
|---|---|---|---|
| Shared model, 100 puzzles (orbit: step $b - a$) | **0 / 303 (0%)** | 422 / 573 (74%) | 172 / 186 (92%) |
| Shared model, 600 puzzles (orbit: step $b - a$) | **0 / 3 (0%)** | 71 / 72 (99%) | 89 / 90 (99%) |
| Per-value model, 100 puzzles (orbit: pair $(a, b)$) | **11 / 1,440 (1%)** | 65 / 75 (87%) | – |

Zero training examples in an orbit yields 0% accuracy (or ~1% for `per value` on its 51-value domain, below the 2.0% uniform-guessing baseline), whereas a *single* observed example suffices to solve 74–99% of unseen instances across the entire orbit.

## 7.6 Reversing the asymmetry via background addition facts

If sum failed solely because uniform convolution lacks sum's symmetry group, supplying ternary addition facts `plus(U, W, V)` ($U + W = V$)—which natively embody operand-output shifts $(u + s) + w = v + s$—and allowing learned rules to propagate latent states across them (19,937 parameters; Section 4.5) should invert the result without harming midpoint:

| Shared ring architecture (3 seeds) | Sum (`100 / 600` puzzles) | Midpoint (`100 / 600` puzzles) |
|---|---|---|
| Without `plus` | 4.5 ± 2.3% / 6.2 ± 0.8% | 60.3 ± 2.7% / 91.0 ± 3.4% |
| With `plus` used by learned rules | **98.2 ± 0.8% / 99.7 ± 0.4%** | 63.9 ± 3.9% / 91.7 ± 1.8% |

Adding `plus` lifts sum from $<7\%$ to **98.2%** at 100 puzzles while leaving midpoint unchanged within seed variance ($+3.6$ and $+0.7$ points). Evaluating the same switch on full mixed-rule I-RAVEN-X benchmarks lifts value-axis Arithmetic exact accuracy from 70.7% to 98.8% on $3 \times 3$ (`0–10`) and from 11.1% to **100.0%** on $3 \times 10$ (`0–50`; 88.7% when competing `next`-step state transitions are also active).

Proposition 8 (Section 3.6.4) quantifies precisely how much prior knowledge `plus` supplies: equivariance under both operand-output shifts restricts a binary predictor to $c = a + b + k$, collapsing 1,225 rows into **one orbit** (whereas 1D shift convolution gave midpoint only one of its two symmetry dimensions, leaving 50 orbits; note that in `value_axis.py`, `plus` facts stay non-wrapping, $u + w \le 100$, acting as local weight sharing on the additive simplex rather than modular addition on $\mathbb{Z}_{101}$). Thus `plus` hands the algebraic operation to the grounder—analogous to programmed-rule and VSA solvers such as PrAE and ARLC—leaving the neural weights to learn rule selection and readout, at an $\mathcal{O}(M^2)$ memory cost in the value range $M$.

## 7.7 Affine scaling, rule ambiguity, and step-reading descriptors

Proposition 11 implies a sharp constructive test: if a network generalises strictly across built-in orbits, adding *multiplicative scaling* $(a, b, c) \mapsto (ka, kb, kc)$ (making both origin and unit conventional, an unordered ring analogue of the positive-scaling interval scale of Stevens, 1946) must unlock unseen first steps strictly within the newly merged orbits. Replacing fixed offsets $V = U + k$ with row-normalised offsets $V = U + k \cdot S$ over $\mathbb{Z}_{101}$—where unit $S$ is an unnamed constant derived from each row's first step $b - a$ (14,785 parameters)—yields two templates (Propositions 6 and 7):

- **Doubled (`--scale pow2`):** $S = 2^{\nu_2(|b - a|)}$ is the largest power of two dividing the centred integer difference $b - a \in [-50, 50]$ (Proposition 6), merging steps sharing an odd core into **26 midpoint orbits** (sum ceiling: **7.2%**; random-weight doubling equivariance holds to $10^{-16}$ on the 68–81% of test puzzles whose doubled steps remain within $[-50, 50]$, and breaks by $\sim 10^{-2}$ where doubling wraps past $\pm 50$). Among the 101 unseen first-step midpoint rows at 100 puzzles, 72 share an odd core observed in training (predicted: *answerable*) and 29 have a novel odd core (predicted: *0% accuracy*).
- **Scaled (`--scale step`):** $S = b - a$ itself over prime ring $\mathbb{Z}_{101}$ (unconditional full affine equivariance $v \mapsto kv + s$ verified to $2 \cdot 10^{-17}$ across 100% of test puzzles, encompassing reflection $k = -1 \equiv 100$ equivariantly—unlike Section 6.7's reflection invariance), collapsing midpoint to **1 orbit** $c = b + g \cdot (b - a)$ (sum ceiling: **1.4%**; all 101 unseen-step rows predicted *answerable*).

**Initial results and the rule-confusion paradox.** Evaluated with the original ring-summed row descriptor $d_\rho$ across three seeds:

| Metric (3 seeds; individual seeds for `scaled`) | Shared (shift) | Doubled ($+s, \times 2^j$) | Scaled ($v \mapsto kv + s$, seeds 1 / 2 / 3) |
|---|---|---|---|
| Midpoint exact, 100 puzzles | 60.3 ± 2.7% | 49.9 ± 5.3% | 19.0% / **100.0%** / 21.0% |
| Midpoint exact, 600 puzzles | 91.0 ± 3.4% | 67.5 ± 2.0% | 29.5% / **100.0%** / 20.2% |
| Sum exact, 100 / 600 puzzles | 4.5% / 6.2% | 3.6% / 4.1% | 2.0% / 2.6% (means) |
| Unseen first steps (100 puzzles): **72 odd-part-seen rows** | 0 / 0 / 0 | **50 / 43 / 39** | 18 / **72** / 19 |
| Unseen first steps (100 puzzles): **29 novel-odd-part rows** | 0 / 0 / 0 | **0 / 0 / 0** | 4 / **29** / 4 |

The orbit-reachability boundary held without exception: `doubled` solved over half of the 72 odd-part-seen rows while scoring `0 / 0 / 0` on the 29 excluded rows, and `scaled` seed 2 solved **100% of all 505 rows** (including all 101 unseen steps) from just 100 puzzles! Yet aggregate accuracy *dropped* on `doubled` and failed on two of three `scaled` seeds. This refuted one of our predictions. We had expected the totals to follow the counting learner, which reaches 94.3% (`doubled`) and 100% (`scaled`) at 100 puzzles, against 80.0% for the shift alone. The count looks at one rule's table, so it did not see that scaling also merges rows of different rules.

Inspecting errors revealed Proposition 7's exact corollary at work. Because I-RAVEN-X Progression steps are always $\pm 1$ or $\pm 2$, step magnitude itself acts as a generator cue separating large-step midpoint rows from Progression. Normalising rows into units of $S$ erases that cue: in `doubled`, all 152 power-of-two midpoint rows look identical to unit-step Progression on the question row (solved: `1 / 11 / 1` at 600 puzzles, while solving `330–340 / 353` of remaining rows); in `scaled`, *all 505 question rows* map to $(0, 1)$, forcing the network to identify the rule exclusively from the two complete context rows!

**Latent probe diagnosis.** Why did `scaled` read the complete rows on seed 2 but fail on seeds 1 and 3? Testing multiplicative sigmoid gating at the answer layer (`--gate`, +1,056 weights) failed completely (`scaled` remained at 20–30% across all seeds; `shared` still missed all 33 step-$\pm 2$ rows). Directly probing the grounded complete-row descriptor $d_1$ (`analysis/twins_probe.py`) across all 24 trained checkpoints exposed the root cause one layer earlier:

| Checkpoint group | Midpoint exact accuracy | Max feature separation $\lVert d_1(\text{midpoint}) - d_1(\text{Progression}) \rVert_\infty$ |
|---|---|---|
| `scaled` seed 2 (100 & 600 puzzles, 2 runs) | 100.0%, 100.0% | **1.4 to 1.5** (scale $[-1, 1]$) |
| `scaled` seeds 1 & 3 + all gated `scaled` runs (10 runs) | 19.0% to 30.5% | **$< 0.0001$** |
| `shared`, plain and gated (12 runs) | 0 / 33 on step-$\pm 2$ rows | **$< 0.0001$** |

In 22 of 24 runs, summing $e_{p,q}(v) = \tanh(M_1 w_{v - x_p} + M_2 w_{v - x_q})$ over every $v \in \mathbb{Z}_{101}$ collapsed $d_\rho$ into a **constant vector** independent of the row's step $x_q - x_p$ (because $\sum_v w_{v - x_p}$ is translation-invariant, leaving step dependence solely in higher-order $\tanh$ curvature; failed `scaled` seeds fell back on accidental cross-row value overlap $\kappa_\rho$, solving 101–107 of 108 overlapping rows and almost none of the rest).

**Architectural repair (`--steps`).** Appending the direct pairwise step embedding $w_{x_q - x_p}$—panel $p$'s kernel evaluated at neighbour $q$'s value, measured in row units $S$ (+2,048 parameters, preserving exact shift and scaling equivariance to $4 \cdot 10^{-17}$)—was predicted prior to training to separate $d_1$ across all runs, lift `scaled` to 100% on every seed, and resolve the Progression-ambiguous rows in `doubled` (152 rows) and `shared` (33 rows):

| Step-reading row descriptor (`--steps`, seeds 1 / 2 / 3) | Midpoint, 100 puzzles | Midpoint, 600 puzzles | Sum, 100 / 600 (ceiling) |
|---|---|---|---|
| Shared (shift only) | 54.9 / 63.4 / 61.4 (**59.9 ± 4.5%**) | 96.0 / 99.4 / 99.4 (**98.3 ± 1.9%**) | 4.0% / 7.6% (7.9%) |
| Doubled ($+s, \times 2^j$) | 90.1 / 91.3 / 86.1 (**89.2 ± 2.7%**) | 99.4 / 99.0 / 99.2 (**99.2 ± 0.2%**) | 3.4% / 5.2% (7.2%) |
| Scaled ($v \mapsto kv + s$) | **100.0 / 100.0 / 100.0%** | **100.0 / 100.0 / 100.0%** | 1.2% / 1.6% (1.4%) |

We wrote down predictions for these 18 runs in the project's lab notes before starting them (they were not registered publicly), and they concern an architecture that was changed after the first version had failed. All of them were met except one, which was missed by a single row: `shared` was predicted to answer none of the 101 unseen-step rows at 100 puzzles, and one seed answered one. In detail, $d_1$ separates midpoint from Progression by $0.9\text{--}2.0$ in every run; `scaled` achieves **100.0%** across all six runs from the first evaluated epoch; at 600 puzzles `shared` solves `33 / 33` step-$\pm 2$ rows on every seed and `doubled` solves `151–152 / 152` power-of-two rows; unseen-step boundaries hold sharply at 100 puzzles (`doubled`: `64–69 / 72` allowed, `0 / 29` excluded; `shared`: `1 / 303` across three seeds, below the 1% expected from guessing); and all three models remain pinned to their theoretical ceilings on sum (7.6% vs. 7.9%, 5.2% vs. 7.2%, and 1.6% vs. 1.4%, where the 1.4% full-table ceiling corresponds to 17 / 1,225 along the $\mathbb{Z}_{101}$ wrap-around line $2a + 3b = 101$, and on the 507 unseen sum rows the non-wrapping Progression ray $b = 2a$ accounts for at most 17 rows).

## 7.8 The five-rung ladder of numerical priors

Capping the hierarchy with Proposition 10 (Section 3.6.5)—reading values directly as real scalars and fitting $c = pa + qb$ per puzzle across its two complete rows via untrained least squares (`analysis/twins_linear_fit.py`)—solves every linear rule zero-shot while failing completely on non-linear rules (every one of the 44 total misses across linear attributes occurs on singular matrices with $a_1 b_2 = a_2 b_1$):

| Dataset (zero training, numerical least squares) | Tested fourth rule | Progression | Constant | Distribute Three |
|---|---|---|---|---|
| Sum puzzles | **99.6%** | 98.7% | 100.0% | 0.0% |
| Midpoint puzzles | **99.8%** | 99.3% | 100.0% | 0.0% |
| Mirror puzzles | **99.8%** | 98.7% | 100.0% | 0.0% |
| Lookup puzzles | **1.7%** | 98.6% | 100.0% | 0.0% |

Placing all five priors onto a single ordinal scale at **100 training puzzles** (using step-reading descriptors on the three equivariant rungs) reveals a clean correspondence between built-in algebraic structure, remaining orbit cardinality, and empirical sample efficiency:

| Built-in numerical prior (Midpoint, 100 puzzles) | Degrees of freedom left to learn | Ideal counting learner | Trained model (3 seeds) |
|---|---|---|---|
| None (symbolic constants, `per value`) | 1,250 pairs | 5.0% | 5.0 ± 0.5% |
| Uniform shift: affine line without origin | 50 step orbits | 80.0% | 59.9 ± 4.5% (98.3% at 600) |
| Uniform shift + power-of-two scaling | 26 odd-core orbits | 94.3% | 89.2 ± 2.7% (99.2% at 600) |
| Full affine scaling ($v \mapsto kv + s$ on $\mathbb{Z}_{101}$): affine ring scale | 1 orbit (1 scalar ratio) | 100.0% | **100.0 ± 0.0%** |
| Linear form $c = pa + qb$ over real numbers | 0 cross-puzzle parameters | – | **99.8%** (untrained) |

And on **sum** at 100 training puzzles:

| Built-in numerical prior (Sum, 100 puzzles) | Degrees of freedom / constraint | Ideal counting learner | Trained model (3 seeds) |
|---|---|---|---|
| None (symbolic constants, `per value`) | 1,225 pairs | 4.7% | 4.8 ± 0.6% |
| Uniform shift (question-row offset readout) | Conflicting (ceiling: 7.9%) | 3.6% | 4.5 ± 2.3% |
| Addition automorphisms (`plus` background facts) | 1 orbit (1 scalar offset) | 100.0% | **98.2 ± 0.8%** |
| Linear form $c = pa + qb$ over real numbers | 0 cross-puzzle parameters | – | **99.6%** (untrained) |

Each rung encodes a stronger algebraic assumption about numbers—from unstructured symbols, to differences, ratios of differences, additive triples, and full real-field linearity—converting prior assumptions directly into saved training examples (Chollet, 2019, pp. 1, 43) while imposing corresponding blind spots on incompatible rules (7.9% for shift on sum; 0% for linear least squares on Distribute Three; Figure 7.2). At the same time, comparing the first versus repaired row descriptors (49.9% and ~20% vs. 89.2% and 100.0% at identical orbit counts) underscores that orbit counts establish *upper bounds* that neural networks attain only when their internal representations preserve orbit separability; the remaining 20-point finite-sample lag on the 50-orbit shift rung at 100 puzzles (59.9% vs. 80.0%, closing to 98.3% at 600) is consistent with packing 50 distinct midpoint step orbits plus Constant and Progression through shared width-32 bottleneck matrices ($d = 32 < 50$) from 1–2 examples per orbit.

![**Figure 7.2.** The five-rung ladder of numerical priors on *midpoint* at 100 training puzzles (Section 7.8). As built-in algebraic structure collapses the number of independent rule orbits from 1,250 pairs down to 50 shift orbits, 26 2-adic doubling orbits, 1 full affine orbit, and 0 cross-puzzle parameters (untrained linear least squares), trained neural accuracy (3-seed means $\pm 1$ sd with step-reading descriptors) rises monotonically alongside the ideal orbit-counting upper bound, while sum's conflict ceiling drops inversely from 7.9% to 1.4% until background `plus` facts reverse it to 98.2%.](../figures/ladder_of_priors.png)

## 7.9 Embedding unnamed values and addition into the single-object facet model

To verify that these findings govern our main relational architecture without any of the value-axis testbed's engineered counts or rule features, we constructed `facet_axis` (`core/pynl/facet_axis.py`, Section 4.5): taking the single-object column-roles facet model on 10-column `center_single` I-RAVEN-X (`0–50`, omitting the `number` and 22-slot `occ` channels needed for multi-object I-RAVEN grids) and replacing thermometer codes with object-indexed unnamed value facts `x(O, A, U)` (keeping distinct objects separate via `obj(P, O)`) linked solely by a bounded local $\pm 2$ offset kernel (`277k` parameters, interior light-cone shift equivariance verified to $1.1 \cdot 10^{-16}$ on puzzles whose values stay $\ge 2$ away from endpoints `0` and `50`), evaluated across three seeds both without and with learned `plus` walks (`359k` parameters; Figure 7.3):

| I-RAVEN-X ($3 \times 10$, values `0–50`, 6,000 puzzles, 3 seeds) | Parameters | Matched (exact) | Exact by rule: Constant / Progression / Distribute / Arithmetic |
|---|---|---|---|
| Column roles, thermometer codes (Section 6.6) | 288k | 94.2 ± 0.2 (27.6 ± 2.0) | 97.5 / 92.8 / 22.9 / 39.6 |
| Facet with unnamed values (shift-equivariant) | 277k | 86.6 ± 0.8 (59.3 ± 0.2) | **100 / 100 / 100** / 10.3 ± 0.3 |
| Facet with unnamed values + `plus` | 359k | **100.0 (100.0)** | **100 / 100 / 100 / 100** |
| Facet with unnamed values + `plus` (**test split**) | 359k | **99.98 ± 0.03 (100.0)** | **100 / 100 / 100 / 100** |

![**Figure 7.3.** Grounded computation graph of `facet_axis` with unnamed value constants and learned `plus` walks on a 3-column I-RAVEN-X Arithmetic attribute (`7 = 3 + 4`, `8 = 3 + 5`, `7 = 5 + ?` $\to$ `2`). Local $\pm 2$ offset kernels (purple) and within-row role messages (blue) operate uniformly at every value; the learned `plus` state walk (orange diamonds) propagates sums and differences along rows into complete-row checks (`ck`) and the question-row answer readout.](../figures/facet_axis_iravenx.png)

Both architectural modifications behave as the rule twins suggest. Leaving values unnamed solves all three shift-invariant rules to **100.0% exact accuracy** on every seed—lifting 10-column Distribute from 22.9% to 100.0% and doubling whole-puzzle exact generation from 27.6% to 59.3%—while clamping 9-operand Arithmetic to 10.3 ± 0.3% (matching the 11.1% of the feature-engineered value-axis model without `plus`, because the $\pm 2$ kernel's finite value light-cone of radius 4 prevents cross-row offset paths of Proposition 5). Supplying `plus` facts then lifts every rule to **100.0% exact accuracy** on both unseen and test splits from the first evaluated checkpoint (epoch 5), with a single candidate-matching tie/miss across 3 × 2,000 test evaluations (99.98 ± 0.03%). Two important caveats govern this `plus` result: first, `facet_axis.py` walks its latent state `st` exclusively along `plus` without competing `--state-next` transitions, so the complete-row check atom `ck(Rw, C, A)` grounds on 100% of Arithmetic rows while failing to ground at all on >95% of Progression and Distribute rows—making `ck`'s mere presence a strong sparse-grounding indicator of Arithmetic (whereas enabling `--state-next` in Section 7.6 tested dense state competition and still achieved 88.7% exact Arithmetic); second, integrating unnamed value axes into multi-object I-RAVEN layouts alongside count and 2D slot axes remains future work (Section 8.7).

**Zero-shot extrapolation to 20× larger value domains.** Because unnamed value constants carry no value-specific weights, checkpoints trained exclusively on values `0–50` can be grounded directly onto `0–100` and `0–1,000`. Prior to scoring, we audited the `0–100` and `0–1,000` datasets (`analysis/value_range_counts.py`, `analysis/stretch_check.py`) and logged per-rule predictions. Because the $\pm 2$ offset kernel connects values only within distance 4, any attribute configuration without `plus` whose inter-value gaps exceed 4 is isomorphic under gap compression to a `0–50` configuration (verified to machine precision on 102 test attributes with random weights)—guaranteeing 100% transfer on Constant and Distribute and covering roughly half of `0–1,000` Progression instances directly, while every local step offset already occurred within `0–50`:

| Checkpoints trained on `0–50` (3 seeds), scored zero-shot on: | `0–50` | `0–100` | `0–1,000` |
|---|---|---|---|
| Without `plus`: matched (exact) | 86.6 (59.3) | 83.5 ± 1.3 (60.3) | 72.2 ± 1.0 (56.9) |
| Without `plus`: Constant / Progression / Distribute exact | 100 / 100 / 100 | **100 / 100 / 100** | **100 / 100 / 100** |
| Without `plus`: Arithmetic exact (*prediction written before scoring*) | 10.3% | 6.7% (*5–9%*) | 0.6% (*1–5%*) |
| With `plus`: matched (exact) | **100.0 (100.0)** | **100.0 (100.0)** | **99.97 ± 0.06 (100.0)** |
| With `plus`: all four rules exact (*prediction written before scoring*) | 100% | **100%** (*$\ge 99\%$*) | **100%** (*$\ge 95\%$*) |

The predictions written before scoring held with one exception: Arithmetic without `plus` at `0–1,000` scored 0.6%, below the predicted 1–5%. (Without `plus`, matched accuracy declines on wider ranges while exact argmax decoding on the other three rules stays at 100%, because it also counts puzzles whose wrong Arithmetic value still lies nearest to the right candidate, and that happens less often over 1,001 values.) Whereas thermometer-code networks cannot execute above value 50 at all, unnamed constants with `plus` carry over to a domain 20 times larger without losing a tenth of a percentage point. The addition facts for the larger range are supplied together with the test puzzles, so what transfers is when and how to use addition, not addition itself. The price of that explicit table is grounding memory (~53 GB and 4 hours per checkpoint at `0–1,000`).

## 7.10 Synthesis, anticipated objections, and methodological limits

**Core takeaway.** Symmetry is neither universally beneficial nor universally harmful; its value belongs to the *(architecture, rule)* pair, and counting orbits bounds it before training. On matched binary rules, one shift-equivariant kernel delivers an order-of-magnitude data reduction on midpoint (collapsing 1,250 rows into 50 orbits) while enforcing a 7.9% ceiling on sum. Supplying addition as `plus` facts collapses sum to one orbit (98.2% from 100 puzzles), leaves midpoint where the shift symmetry had brought it (63.9%), and solves 10-column I-RAVEN-X.

**Anticipated objections.**
- *"Treating values as real numbers makes linear rules trivial."* Indeed—Proposition 10 and Section 7.8 show that per-puzzle least squares solves sum, midpoint, mirror, Progression, and Constant with zero training while scoring 0% on Distribute Three. Our experiments price what symbolic and relational learners pay when algebraic field operations are *not* hard-coded into the representation.
- *"Inability of a shift-equivariant predictor to fit sum is elementary algebra."* Agreed for single-row predictors (Proposition 2). What is non-trivial is (i) demonstrating exact empirical parity between sum and midpoint once shift symmetry is removed, (ii) predicting finite-sample coverage and exact row-by-row zero-generalisation boundaries from orbit counts, and (iii) proving via Proposition 5 that puzzle-wide shift equivariance caps sum *only* because our templates omit cross-row value differences.
- *"Midpoint is synthetic, and shifts/scalings are not closed groups on $[0, 50]$."* Midpoint serves strictly as a controlled minimal probe isolating $p + q = 1$ vs. $p + q = 2$, while Section 7.9 finds the same pattern on unmodified 10-column I-RAVEN-X. Embedding `[0, 50]` into $\mathbb{Z}_{101}$ makes group actions exact without wrap-around collisions on valid triples, while all coverage and ceiling predictions are enumerated directly on the finite `[0, 50]` tables.

**Methodological limits.** One-shot post-hoc evaluation on untouched test indices `8000–9999` (963 midpoint and 1,014 sum rows; Appendix D.6) shifted seeded twin means by at most 3.2 points, preserving every ceiling and ladder ordering (100-puzzle step-reading ladder on test: 59.4%, 88.2%, and 100.0%; single-seed facet sum at 600 puzzles shifted 31.2% $\to$ 24.7%, narrowing its gap to midpoint at 21.8%; 6,000-puzzle shared/per-value runs archived matched-selected checkpoints, verified separately in Appendix D.6). Finally, whole-puzzle exact selection was required on twins because candidate matching saturates near 100% on 3-column matrices, and scaling the 3-column orbit explanation to 10-column Arithmetic remains an analytical extrapolation across a $50^9$-entry table. Appendix E.2 also limits that extrapolation: trained on Arithmetic-only puzzles, Attribute GNN B learns the 10-column rule to 98.0% exact from 1,000 puzzles, with neither addition facts nor a value symmetry. A missing symmetry can therefore not be the whole reason why Arithmetic is hard in the mixed benchmark.
