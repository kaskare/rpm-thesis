# Chapter 7. One model, two rules: sum and midpoint

Chapter 6 used several models and datasets. This chapter takes the opposite approach: it keeps the model fixed and varies only the rule. We compare two rules that agree in every apparent respect, except that one of them is preserved by a shift of all values and the other is not. If the theory of Chapter 3 is correct, a built-in shift symmetry should make the first rule much easier and the second one impossible to learn, and the size of both effects should be predictable.

The experiment also has a practical motivation. Arithmetic is the hardest rule of I-RAVEN-X (Section 5.7), and there are three possible reasons for this. Addition may be intrinsically complex, its table may be too large, or the models may lack a symmetry that addition has. For rows of three, Sections 7.1 to 7.8 give a clear answer. Section 7.9 transfers the results to the facet model and to rows of ten, where part of the question remains open (Section 7.11). Section 7.10 turns from larger values to longer rows.

All values in this chapter are exact accuracies, in percent, on the rule under study, measured on about 500 unseen rows. The main comparisons with 100 and 600 training puzzles have three seeds. Results for 6,000 puzzles and for the two control rules are single runs.

## 7.1 Two rules that differ in one respect

Both rules complete a row $(a, b, c)$ of integers from 0 to 50.

| Property | Sum | Midpoint |
|---|---|---|
| Rule | $c = a + b$ | $c = (a + b) / 2$ |
| Example | $3, 7$ gives $10$ | $3, 7$ gives $5$ |
| Rows in the table | 1,225 | 1,250 |
| Symmetric in $a$ and $b$ | Yes | Yes |
| Preserved by a shift of all values | **No** | **Yes** |

Both rules are linear and symmetric in $a$ and $b$, and their tables have almost the same size, so a model that learned them case by case would find them equally hard. They differ in their behaviour under shifts. Adding 10 to every value turns the midpoint row $3, 7, 5$ into $13, 17, 15$, which is again a valid midpoint row. The sum row $3, 7, 10$ becomes $13, 17, 20$, which is not a valid sum.

It would be incorrect, however, to say that addition has no symmetry. A sum remains valid if one operand and the result are shifted by the same amount. This symmetry group is as large as that of the midpoint, but it is a *different* group. The question of this chapter is therefore not whether a rule has a symmetry, but whether it has the one that is built into the model.

**Datasets.** We generated four variants of I-RAVEN-X with rows of three and values from 0 to 50. Constant, Progression and Distribute Three are unchanged. The fourth rule, normally Arithmetic, is replaced by sum, by midpoint, or by one of two control rules:

- **Mirror**, $c = 2a - b$. Like the sum, it extrapolates beyond the range of $a$ and $b$; like the midpoint, it is preserved by shifts. If the midpoint were easy only because its answer lies between the operands, mirror would be hard.
- **Lookup.** The next value is read from a fixed, irregular table of 51 entries. This rule has no symmetry at all, but its table is small, which isolates the effect of the table size.

## 7.2 The models

We use the value-axis model of Section 4.5 without addition facts, in two versions.

- **Shared.** Values enter only through their pairwise offsets. The model has one weight vector per offset and none for individual values, and the values are embedded in the ring $\mathbb{Z}_{101}$, so it is exactly shift-equivariant. It has 14,785 parameters.
- **Per value.** The rules are identical, but every value has its own copy of the weights. No parameters are shared across values, and the model has no value symmetry. It has 459,635 parameters.

Both versions compute features of adjacent panels in every row and pool them into one vector per row, the *row descriptor*. The descriptors of the two complete rows should identify the rule. Every candidate value is then scored as a function of the rule and of its offsets from the two values in the question row. Appendix G.5 gives the equations.

For comparison we include the facet model with thermometer codes, which has no shift symmetry, and two non-neural references. A *memorising table* stores all training rows and can answer only rows it has observed. The *counting learner* of Section 3.6.2 stores one answer per orbit.

## 7.3 What the counts predict

The counts of Section 3.6 yield three predictions.

- **With the shift symmetry, the midpoint requires few examples.** Its 1,250 rows form 50 orbits, one for each possible step $b - a$. In 100 training puzzles, 32 of the 50 steps occur, which allows the counting learner to solve **80.0%** of the unseen rows, and 99.8% with 600 puzzles.
- **With the shift symmetry, the sum cannot be learned.** Its 1,225 rows form 97 orbits, and the model can be correct on at most one row in each. The ceiling is **7.9%**, regardless of the number of puzzles.
- **Without the symmetry, both rules are equally hard.** Each then consists of about 1,250 independent cases. The memorising table confirms this: with 100, 600 and 6,000 puzzles it solves 4.7%, 24.1% and 90.7% of the sums, and 5.0%, 21.6% and 90.5% of the midpoints.

## 7.4 One symmetry, opposite effects

The following table contains the central result of this chapter, which Figure 7.1 shows for all training set sizes. The model selection criterion, the highest exact accuracy on the selection puzzles, was fixed before the runs.

| Exact accuracy, 3 seeds | Shift symmetry (shared weights) | No symmetry (weights per value) |
|---|---|---|
| Midpoint, 100 puzzles | **60.3 ± 2.7** | 5.0 ± 0.5 |
| Midpoint, 600 puzzles | **91.0 ± 3.4** | 18.0 ± 0.9 |
| Sum, 100 puzzles | 4.5 ± 2.3 (ceiling 7.9) | 4.8 ± 0.6 |
| Sum, 600 puzzles | 6.2 ± 0.8 (ceiling 7.9) | 19.4 ± 1.1 |

![**Figure 7.1.** Exact accuracy on sum and midpoint against the number of training puzzles, for the model with the shift symmetry, for the same model with addition facts, and for the model with separate weights per value. Points at 100 and 600 puzzles are means over three seeds, with one standard deviation; points at 6,000 are single runs. The dashed line is the ceiling of 7.9% for the sum, computed before training. The dotted curve is the counting learner.](../figures/twins_sum_midpoint.png)

A single symmetry makes one rule easy and the other impossible to learn. The next table adds the dependence on the amount of data and the control rules, for single runs with 100, 600 and 6,000 puzzles:

| Model | Sum | Midpoint | Mirror | Lookup |
|---|---|---|---|---|
| Shared (shift symmetry) | 4.7 / 6.9 / 7.1 | **57.4 / 89.3 / 92.7** | 45.3 / 78.3 / 88.1 | 35.9 / 74.3 / 77.7 |
| Per value (no symmetry) | 4.9 / 19.3 / 69.8 | 5.7 / 17.8 / 75.2 | 4.6 / 15.7 / 63.2 | 53.0 / 97.5 / 97.5 |
| Facet model (600 / 6,000 only) | 31.2 / 65.5 | 24.0 / 76.6 | 14.7 / 41.9 | 60.3 / 97.1 |
| Memorising table | 4.7 / 24.1 / 90.7 | 5.0 / 21.6 / 90.5 | 4.0 / 19.7 / 91.7 | 65.3 / 100 / 100 |
| Counting learner (shift) | 3.6 / 6.3 / 7.3 | 80.0 / 99.8 / 100 | 70.8 / 98.0 / 100 | 82.0 (ceiling) |

We draw four conclusions.

1. **Without the symmetry, sum and midpoint are equally hard.** With separate weights per value, they differ by at most 1.4 points at 100 and 600 puzzles and are close to the memorising table, and the facet model shows no clear preference either. For these networks, addition is therefore not intrinsically harder than the midpoint, in agreement with the theory of learners that are equivariant to permutations of the symbols (Mohamadi et al., 2024).
2. **With the symmetry, the rules separate.** The shared model solves more midpoints after 600 puzzles (91.0%) than the per-value model after 6,000 (75.2%), with 3% of its parameters. Mirror improves along with the midpoint, to 78.3% at 600 puzzles, so the advantage is due to the symmetry and not to interpolation between the operands.
3. **The sum remains below its ceiling.** This is expected. Proposition 4 proves the ceiling for predictors that use the question row alone, and the additional information that this model receives from the complete rows raises it only slightly (Appendix G.1). The runs confirm that the implementation has the claimed symmetry and that training approaches the bound: 1.8–7.1% in six runs with 100 or 600 puzzles, and 7.1% with 6,000. The cost of the incorrect symmetry is large. With 6,000 puzzles, separate weights are 62.7 points more accurate. On the sum, the shared model is thus limited by approximation error, whereas the per-value model is limited by estimation error, which decreases with more data.
4. **The difficulty is caused by a large table without a matching symmetry.** Lookup has no symmetry, and yet the per-value model reaches 97.5% from 600 puzzles, because the table has only 51 entries. Even the shared model reaches 77.7%: in such a small table most steps occur only once, so there are few conflicts, and the ceiling is 82%. Small domains make Arithmetic easier in the same way. A shift-equivariant model without addition facts still solves 70.7% of Arithmetic on I-RAVEN-X with values from 0 to 10, and 65.7% on I-RAVEN, but only 7–11% with values up to 50.

## 7.5 Which rows the model can answer

The theory predicts more than an average accuracy. It specifies *which* rows the model can answer. A midpoint row whose step $b - a$ occurred in training belongs to an observed orbit. A row with a new step does not, and the model should fail on it (Section 3.6.4). With 100 puzzles, 404 of the 505 unseen rows have an observed step and 101 a new one:

| Shared model on midpoint, seeds 1 / 2 / 3 | Step observed in training | New step |
|---|---|---|
| 100 training puzzles | 71.5% / 77.5% / 77.2% (of 404 rows) | **0% / 0% / 0%** (of 101 rows) |
| 600 training puzzles | 87.3% / 93.3% / 93.1% (of 504 rows) | **0% / 0% / 0%** (of 1 row) |

Zero out of 101, on all three seeds. Every offset has an independent weight vector, and training never updated those that a new step would require. Figure 7.2 shows the individual rows.

![**Figure 7.2.** Which midpoint rows the trained models answer after 100 puzzles. Every point is an unseen question $(a, b)$ and counts as correct if at least two of three seeds answer it. Left: the shared model answers rows whose step was observed in training (light diagonals) and none with a new step (crosses). Right: the per-value model answers hardly any pair that did not occur in training.](../figures/rows_answered.png)

A single example is usually sufficient to learn an orbit. The next table groups the unseen rows by the number of training rows in their orbit, pooled over the three seeds:

| Training rows in the same orbit | 0 | 1 | 2 | 3–4 | 5–8 | 9 or more |
|---|---|---|---|---|---|---|
| Shared model, 100 puzzles | **0 of 303 (0%)** | 422 of 573 (74%) | 286 of 417 (69%) | 172 of 186 (92%) | 34 of 36 (94%) | – |
| Shared model, 600 puzzles | **0 of 3 (0%)** | 71 of 72 (99%) | 2 of 3 (67%) | 89 of 90 (99%) | 696 of 768 (91%) | 521 of 579 (90%) |
| Per-value model, 100 puzzles | **11 of 1,440 (1%)** | 65 of 75 (87%) | – | – | – | – |

After a single observation, the shared model answers 74–99% of the remaining rows of the orbit. Further observations do not raise this share steadily: at 100 puzzles, it is 69% with two training rows and 92% with three or four. At 600 puzzles, it is lower in the two largest groups only because they contain the rows with a step of $+2$ or $-2$, which are discussed below. For the per-value model, an "orbit" is a single pair $(a, b)$, so an example is informative only about that pair.

The shared model nevertheless remains below the counting learner (60.3% against 80.0% at 100 puzzles, 91.0% against 99.8% at 600). One reason is that the counting learner is given the rule, whereas the network has to infer it. This is difficult for 33 of the 505 rows, whose step is $+2$ or $-2$. Steps of this size also occur in Progression, so the question row alone is ambiguous. With 6,000 puzzles, the model answers all 33 rows as if they were Progressions, and 469 of the other 472 correctly. Section 7.7 returns to this problem.

## 7.6 Giving the model addition

If the sum fails only because the model has the wrong symmetry, supplying what is missing should help. The sum is preserved when one operand and the result are shifted together. This is not a permutation of the values, so it cannot be built in by leaving constants unnamed; the operation has to be supplied as background knowledge (Section 3.6.4). We therefore add the facts `plus(U, W, V)` for all $U + W = V$ and let learned rules propagate information along them.

| Shared model, 3 seeds | Sum, 100 / 600 puzzles | Midpoint, 100 / 600 puzzles |
|---|---|---|
| Without addition facts | 4.5 ± 2.3 / 6.2 ± 0.8 | 60.3 ± 2.7 / 91.0 ± 3.4 |
| With addition facts | **98.2 ± 0.8 / 99.7 ± 0.4** | 63.9 ± 3.9 / 91.7 ± 1.8 |

The result is reversed. The sum, previously impossible to learn, is solved to 98.2% from 100 puzzles, which exceeds the accuracy on the midpoint, while the midpoint itself is unaffected. On the original I-RAVEN-X puzzles, the same change raises exact accuracy on Arithmetic from 70.7% to 98.8% for rows of three with values up to 10, and from 11.1% to 100.0% for rows of ten with values up to 50.

This result has to be interpreted with care. The addition facts supply the operation itself. They reduce its 1,225 cases to a single orbit, and what remains to be learned is *when* to add and how to decode the result, as in solvers with programmed rules such as PrAE and ARLC. The experiment therefore measures the value of this knowledge; it is not evidence that a network discovers addition. The same holds for every result with addition facts in this thesis. The knowledge also has a cost in memory, because the number of facts grows quadratically with the range of values.

## 7.7 A prediction that failed, and why

A stronger symmetry should make the midpoint easier still. We tested two further versions of the shared model, which measure offsets in a unit taken from the row itself (Section 3.6.4). In the *doubled* version, the unit is the largest power of two that divides the step, so that steps such as 6, 12 and 24 become equivalent. In the *scaled* version it is the step itself, so that all midpoint rows form a single orbit. With 100 puzzles, the counting learner reaches 94.3% and 100% with these symmetries, and we expected the trained models to follow. **This prediction failed**, as the upper half of the table shows:

| Midpoint, exact, 3 seeds | Shift only | Doubled | Scaled (seeds 1 / 2 / 3) |
|---|---|---|---|
| First version, 100 puzzles | 60.3 ± 2.7 | 49.9 ± 5.3 | 19.0 / **100.0** / 21.0 |
| First version, 600 puzzles | 91.0 ± 3.4 | 67.5 ± 2.0 | 29.5 / **100.0** / 20.2 |
| Corrected version, 100 puzzles | 59.9 ± 4.5 | 89.2 ± 2.7 | **100.0 / 100.0 / 100.0** |
| Corrected version, 600 puzzles | 98.3 ± 1.9 | 99.2 ± 0.2 | **100.0 / 100.0 / 100.0** |

**The cause.** The count considers one rule at a time, whereas the puzzles mix four. In Progression, the step is always 1 or 2, so a larger step indicates that a row is not a Progression. The scaling symmetry removes this cue by design. All question rows look alike, and the rule has to be inferred from the two complete rows. In most runs, however, the descriptor of a midpoint row was practically identical to that of a Progression row. It sums its features over all possible values, and this sum discards the size of the step (Appendix G.5).

**The correction.** We modified the descriptor so that it represents the steps of a row directly. This preserves all symmetries and adds 2,048 parameters. Before the 18 new runs, we recorded in our lab notes that the scaled model should reach 100% on every seed, and that the other two should solve the rows that they had confused with Progressions. Both predictions were met. The sum stays at or below its ceiling in all versions, within the sampling error (Appendix D.5).

The lesson is that an orbit count is an *upper* bound. It states what a symmetry makes possible. Whether a network attains it depends on whether its representation preserves the distinctions that the task requires.

## 7.8 Five assumptions about numbers

The models of this chapter differ in what they assume about numbers. At the end of the scale, values are treated as real numbers and the rule is assumed to be linear, $c = pa + qb$, so that $p$ and $q$ follow from the two complete rows without any training (Section 3.6.4). The table compares the assumptions with 100 training puzzles, and Figure 7.3 shows the same comparison. The three models with shifts use the corrected descriptor; the model with addition facts is that of Section 7.6.

| Assumption about numbers | Midpoint: unknowns that remain | Midpoint: counting learner | Midpoint: trained model | Sum: trained model |
|---|---|---|---|---|
| None; values are symbols | 1,250 pairs | 5.0% | 5.0 ± 0.5% | 4.8 ± 0.6% |
| Differences are meaningful (shift) | 50 steps | 80.0% | 59.9 ± 4.5% | 4.0 ± 1.8% (ceiling 7.9%) |
| Differences up to doubling | 26 odd parts | 94.3% | 89.2 ± 2.7% | 3.4 ± 0.8% (ceiling 7.2%) |
| Ratios of differences (full scaling) | 1 number | 100.0% | **100.0 ± 0.0%** | 1.2 ± 0.2% (ceiling 1.4%) |
| Values are real numbers and the rule is linear | None | – | **99.8%** (no training) | **99.6%** (no training) |
| *In addition to shifts:* addition is known (`plus` facts) | – | – | 63.9 ± 3.9% | **98.2 ± 0.8%** |

![**Figure 7.3.** Five assumptions about numbers, ordered by strength, and their effect on the midpoint with 100 training puzzles. The stronger the assumption, the fewer cases remain to be learned, from 1,250 pairs to 50, 26 and finally 1 orbit, and the higher the accuracy of the trained models (means over three seeds, with the corrected row descriptor; crosses mark the first version). For the sum, the same assumptions lower the ceiling from 7.9% to 1.4%, until addition facts raise the accuracy to 98.2%.](../figures/ladder_of_priors.png)

Every step replaces training examples by a prior, the exchange described by Chollet (2019, pp. 1, 43), and every prior excludes certain rules. Shift equivariance excludes the sum, and linearity excludes Distribute Three, on which the linear fit solves nothing. With 100 puzzles, the shift-equivariant model remains below the counting learner (59.9% against 80.0%), for a reason that we did not test; with 600 it almost reaches it.

## 7.9 Back to the main model

The experiments so far used a small test model with engineered components. To test whether the findings transfer to our main model and to standard puzzles, we modified the facet model with column roles in a single respect, the representation of values. Instead of thermometer codes, the values are unnamed constants related by offset facts, with offsets of at most 2. The model contains no counts and no other rule-specific features. We trained it without addition facts (277k parameters) and with them (359k parameters), on I-RAVEN-X with rows of ten and values from 0 to 50.

| I-RAVEN-X, rows of ten, values `0–50`, 6,000 puzzles, 3 seeds | Matched (exact) | Exact: Constant / Progression / Distribute / Arithmetic |
|---|---|---|
| Thermometer codes (Section 6.6) | 94.2 ± 0.2 (27.6 ± 2.0) | 97.5 / 92.8 / 22.9 / 39.6 |
| Unnamed values | 86.6 ± 0.8 (59.3 ± 0.2) | **100 / 100 / 100** / 10.3 ± 0.3 |
| Unnamed values and addition facts | **100.0 (100.0)** | **100 / 100 / 100 / 100** |
| The same, on the test split | **99.98 ± 0.03 (100.0)** | **100 / 100 / 100 / 100** |

The pattern of the two rules reappears. Three of the four rules are preserved by shifts, and with unnamed values the model solves them perfectly on every seed; for Distribute, this is an increase from 22.9% to 100%. Arithmetic is not preserved by shifts and drops from 39.6% to 10.3%. With addition facts, it reaches 100% as well.

Two qualifications apply. First, the model receives a strong cue about when to add. The rules that propagate information along the addition facts derive a result for every Arithmetic row, but for less than 5% of the Progression and Distribute rows, so the existence of a result almost identifies the rule. (With a less informative construction, the test model of Section 7.6 still reached 88.7% on Arithmetic.) Second, the model is designed for puzzles with a single object per panel, and its extension to grids is future work (Section 8.7).

**From values up to 50 to values up to 1,000.** Since the model has no parameters for individual values, it can be applied to larger ranges without retraining, provided that the offset and addition facts for these ranges are supplied. We recorded predictions before the evaluation. For Constant and Distribute, the transfer is guaranteed. The model relates only values that are close to each other and cannot distinguish large gaps, so every such puzzle is equivalent, from its perspective, to one with values up to 50. For the other rules, we predicted intervals.

| Trained on values `0–50`, 3 seeds, applied to | `0–50` | `0–100` | `0–1,000` |
|---|---|---|---|
| Without addition facts: matched (exact) | 86.6 (59.3) | 83.5 ± 1.3 (60.3) | 72.2 ± 1.0 (56.9) |
| Without: exact on Constant / Progression / Distribute | 100 / 100 / 100 | **100 / 100 / 100** | **100 / 100 / 100** |
| Without: exact on Arithmetic (*predicted*) | 10.3% | 6.7% (*5–9%*) | 0.6% (*1–5%*) |
| With addition facts: matched (exact) | **100.0 (100.0)** | **100.0 (100.0)** | **99.97 ± 0.06 (100.0)** |
| With: exact on all four rules (*predicted*) | 100% | **100%** (*at least 99%*) | **100%** (*at least 95%*) |

All predictions were confirmed except one: without addition facts, Arithmetic with values up to 1,000 reached 0.6%, below the predicted 1–5%. With the facts for the larger range, the model generalises to values twenty times larger with almost no loss, whereas a model with thermometer codes cannot be applied to them at all, because it has no parameters for values above 50. Figure 7.4 summarises the comparison by rule. The cost is memory, with about 53 GB and four hours for the evaluation of one model on values up to 1,000.

![**Figure 7.4.** Exact accuracy (%) by rule for three representations of the values, on rows of ten. All models were trained on values from 0 to 50 (means over three seeds). Unnamed values solve the three rules that are preserved by shifts, on any range, and fail on Arithmetic, until addition facts are supplied.](../figures/value_tiles.png)

## 7.10 From short rows to long ones

So far, only the values have grown. A second question is whether a model can solve puzzles that are *longer* than those it was trained on. The facet model cannot. On row lengths that did not occur in training, its variants reach only 48–66% (Appendix E.1). A likely cause is that they average over the panels of a row, and such an average behaves differently when the row is longer.

A template offers an alternative, *recursion*. A recursive rule computes the state of a panel from the state of its predecessor:

```
state(Q) :- state(P), next(P, Q), check(P, Q)
```

The rule is unrolled as often as the row requires, always with the same weights. This is again a symmetry, now along the row: the check between two neighbouring panels is the same at every position.

We built two such models for puzzles with a single object per panel. Neither contains an average over panels, rows or values. In the first, the four rules are written into the template, and only their weighting is learned. In the second, the check between neighbouring panels is learned from the relative features of Section 7.9, while the running sum and the running difference of a row are still computed by rules without weights. Both were trained on rows of three with values from 0 to 50 only, and then applied without any further training to 1,000 unseen puzzles of every kind:

| Trained on rows of three, values `0–50`; matched, 3 seeds | Rows of 3 | Rows of 10 | Rows of 20 | Rows of 10, values `0–1,000` |
|---|---|---|---|---|
| Recursion, rules written in | 100 | **100** | **100** | **100** |
| Recursion, checks learned | 98.5 ± 2.3 | **92.4 ± 2.9** | **88.1 ± 1.7** | **91.5 ± 10.9** |
| Facet model with unnamed values and addition facts, with averages | 100.0 | 55.4 ± 9.2 | 59.0 ± 8.1 | – |

With the rules written in, the model solves every puzzle at every length and range. This shows that the recursion is exact, but not that anything about the rules was learned. The second model is the actual test. From rows of three, it learns checks that still solve 88% of the puzzles with rows of twenty, and it transfers to longer rows and larger values at the same time. The model with averages fits the training length perfectly and loses about 40 points on every other length.

The result has three limits. In two of the three seeds, the accuracy on one rule decreases gradually with the length of the row; Arithmetic, for example, falls from 99.6% to 53.7% in one of them. The large spread in the last column is caused by a single seed (79.0%). And the learned model is a revision of an earlier version that we had inspected on long rows, so the long rows influenced its design, although not its weights. Combining the recursion with the facet model for several objects is future work (Section 8.7). Appendix E.2 describes the templates.

## 7.11 What this chapter shows

**Main result.** A symmetry is not beneficial or harmful in itself. What matters is whether the rule shares it, and counting orbits determines in advance how much can be gained or lost. The same shift symmetry reduces the midpoint from 1,250 cases to 50 and limits the sum to 7.9%, while addition facts reduce the sum to a single orbit and leave the midpoint unaffected.

**Three objections** deserve a response.

- *"If values are treated as real numbers, these rules are trivial."* This is correct, as Section 7.8 shows: a linear fit solves all linear rules without training, and fails completely on Distribute Three. We address a different question, namely the cost of treating values as symbols, as relational and symbolic learners do.
- *"It is elementary algebra that a shift-equivariant model cannot learn a sum."* For a model that depends on a single row, this is true (Proposition 4). Three findings are less obvious. Sum and midpoint are equally hard once the symmetry is removed. The count predicts row by row which cases a trained network can answer. And a model that processes the entire puzzle is not bounded by the ceiling in principle (Proposition 5); our models are bounded by it only because they do not compare values across rows.
- *"The midpoint is an artificial rule."* It is an instrument for a controlled comparison. Section 7.9 finds the same pattern for the original rules of I-RAVEN-X.

**Limits.** On the held-out test puzzles, the means of the seeded runs changed by at most 3.2 points, and the order of the models and the ceilings were preserved (Appendix D.6). The counts were derived for rows of three. For rows of ten, the table of sums has on the order of $10^{10}$ entries, and explaining the difficulty of Arithmetic by the same mechanism is an extrapolation. It cannot be the complete explanation either. When Attribute GNN B is trained on Arithmetic alone, it learns the ten-column rule to 98.0% from 1,000 puzzles, without addition facts and without any symmetry of the values (Section 5.7).
