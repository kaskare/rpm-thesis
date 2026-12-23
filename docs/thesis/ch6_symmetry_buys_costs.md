# Chapter 6. What a symmetry buys and what a wrong one costs

Chapter 5 compared complete models that differ in many respects. This chapter changes *one symmetry at a time* within the same model and measures the effect. It tests four hypotheses derived from Chapter 3:

1. **A data symmetry saves training examples** by a factor that can be counted beforehand. The gain is large in the low-data regime and vanishes with sufficient data (Section 6.2).
2. **In distribution, weight sharing is sufficient.** A model with shared weights but without an exact symmetry performs as well as an equivariant one, because it learns the symmetry from the data (Section 6.3).
3. **Out of distribution, the symmetry has to be exact.** Where the training data do not exhibit the symmetry, only a built-in one prevents errors and shortcuts (Sections 6.4 to 6.6).
4. **An incorrect symmetry can be harmless or fatal.** If it affects only puzzles that never occur, it costs additional data at most. If it contradicts the labels, it imposes a ceiling on accuracy (Section 6.7 and Chapter 7).

Unless stated otherwise, results refer to unseen puzzles, and values without ± come from a single seed. Except for the unseen combination of Section 6.4, the same models were later evaluated once on test puzzles, with consistent results (Appendix D.6).

## 6.1 How the experiments are set up

Every experiment compares a model that has a symmetry with a version from which it has been removed in one of the two ways of Section 3.4. *Labels* identify the exchangeable constants but keep all weights shared. *Separate weights* duplicate the rules for each constant, with narrower layers so that the total number of parameters is preserved and model size is not a confounder. Smaller training sets are combined with more epochs, always with the same number for both versions.

We study three cases:

| Shared or exchangeable | Group size | Model | Data |
|---|---|---|---|
| The two components of a layout | 2 | Facet model | I-RAVEN, `left-right` and `up-down` |
| The attributes | Size and colour; type on three of the four rules | Facet model with column roles | I-RAVEN-X, rows of ten, values `0–50` |
| Weights across the values | About 50 shifts, not exact because `plus` is given | Value-axis model | I-RAVEN-X, rows of ten, values `0–50` |

## 6.2 A symmetry saves data by a factor we can count

The table compares shared and separate weights for different training set sizes.

| Shared across | Training puzzles | Shared weights | Separate weights | Gain (matched) |
|---|---|---|---|---|
| Components | 100 per layout (3 seeds) | 88.0 ± 1.9 (42.4 ± 3.0) | 73.8 ± 1.4 (19.4 ± 1.4) | **+14.2 ± 1.9** |
| | 1,000 per layout | 99.3 (95.6) | 98.5 (84.5) | +0.8 |
| | 6,000 per layout | 99.9 (97.7) | 100.0 (98.8) | −0.1 |
| Attributes | 600 (3 seeds) | 66.2 ± 2.7 (13.3 ± 2.8) | 52.7 ± 0.7 (3.6 ± 0.0) | **+13.5 ± 2.1** |
| | 6,000 (3 seeds) | 94.2 ± 0.2 (27.6 ± 2.0) | 87.9 ± 1.6 (15.4 ± 2.7) | **+6.3 ± 1.7** |
| Values (`plus` given) | 100 | 99.0 (97.3) | 38.3 (4.0) | **+60.7** |
| | 600 | 99.9 (99.9) | 92.7 (81.0) | +7.2 |
| | 6,000 | 100.0 (100.0) | 98.4 (97.4) | +1.6 |

In all three cases, **the gain is largest in the low-data regime and decreases as the training set grows**; for the components it has vanished at 6,000 puzzles. The deficit of the separate weights is caused by the lack of data and not by their reduced width, since restoring the full width, with two to three times as many parameters, hardly changes the results (75.6% for components at 100 puzzles, 52.5% for attributes at 600). The three gains should not be compared with each other. They stem from different models, datasets and training set sizes, so the table does not show that a larger group yields a larger gain.

**The last three rows require a separate interpretation,** because they do not measure shift equivariance. Both models in this comparison are given addition facts, which fix the origin of the value axis, so even the version with shared weights is not exactly shift-equivariant. What the ablation removes is the sharing of weights across values. It has a single seed, and the separate version has 335,000 parameters instead of 10,800, because every value requires its own copy. Section 7.4 measures the effect of the exact symmetry, without addition facts.

**The amount of data saved can be counted beforehand.** Gains in accuracy depend on many factors. A more informative quantity is the number of additional puzzles that a model needs to compensate for the missing symmetry, and this number can be predicted.

*Components.* Every puzzle contains two components with the same distribution. With shared weights, both contribute to training the same rules, whereas with separate weights each copy is trained on only one of them. The separate version should therefore require **twice** as many puzzles. This prediction is almost tautological and mainly verifies that sharing causes no interference.

*Attributes.* Here the prediction is not trivial. In I-RAVEN-X, size and colour follow all four rules equally often, whereas type never follows Arithmetic. Weight sharing therefore doubles the number of examples for Arithmetic and triples it for the other rules, so the overall factor should lie **between 2 and 3**. We recorded this prediction before training the separate versions on two and three times as many puzzles.

| Symmetry and puzzles | Shared weights | Separate weights, more data | Predicted | Observed |
|---|---|---|---|---|
| Components, all | 100: **88.0 ± 1.9** | 200: **88.1 ± 0.2** | Equal at twice the data | Equal to 0.1 points |
| Attributes, puzzles with Arithmetic | 600: **63.0 ± 2.9** | 1,200: **60.8 ± 1.2** | Equal at twice the data | 2.2 points behind, within the spread |
| Attributes, puzzles without Arithmetic | 600: **68.7 ± 2.8** | 1,200: **64.0 ± 0.8** | Still behind at twice the data | 4.7 points behind |
| Attributes, all | 600: **66.2 ± 2.7** | 1,200: **62.6 ± 0.6**; 1,800: **69.8 ± 0.9** | Between 2 and 3 times | About 2.5 times |

Both predictions hold, over three seeds and again on the test split. For the attributes, the count is confirmed even at the level of the rules, since puzzles with and without Arithmetic deviate in the predicted direction. Within the precision of these experiments, a symmetry saves as many examples as it connects. Figure 6.1 shows the corresponding learning curves.

![**Figure 6.1.** How much data a symmetry saves. Matched accuracy on unseen puzzles against the size of the training set, for shared weights and for separate weights per component or attribute (at full width and with the same total number of weights). Without the symmetry, the model needs two times as many puzzles for components and two to three times as many for attributes, as counted before training. Error bars show one standard deviation over three seeds.](../figures/data_factor.png)

**The effect is not specific to relational models.** We also built the exchange of rows 1 and 2 into the ViT. With 3,000 puzzles per layout, this improves the small ViT by **20.0 ± 10.1 points** (from 48.2 ± 5.2% to 68.2 ± 5.7%, three seeds) and the large one from 45.8% to 62.0%. With 6,000 puzzles, the large ViT no longer benefits (92.1% against 93.4%).

## 6.3 Shared weights or exact symmetry?

A built-in symmetry has two effects: weights are shared, so that every example trains all cases, and the model is exactly equivariant. Labels make it possible to separate them, because a labelled model shares all weights but can distinguish the components or attributes and is free to treat them differently.

| Exchangeable | Training puzzles | Exact symmetry | Labels, shared weights | Separate weights |
|---|---|---|---|---|
| Components | 100 (3 seeds) | 88.0 ± 1.9 | 89.5 ± 2.1 | 73.8 ± 1.4 |
| | 1,000 | 99.3 | 99.6 | 98.5 |
| Attributes | 600 (3 seeds) | 66.2 ± 2.7 | 64.8 ± 2.1 | 52.7 ± 0.7 |
| | 6,000 | 94.2 ± 0.2 (3 seeds) | 93.9 | 87.9 ± 1.6 (3 seeds) |

The labelled models perform as well as the equivariant ones, with differences of $+1.4 \pm 0.8$ points on components and $-1.3 \pm 0.7$ on attributes that do not exceed the variation between seeds. **The gain of Section 6.2 is thus due to weight sharing.** Moreover, the labelled models have learned the symmetry: exchanging the components or attributes in their input changes accuracy by at most 1.1 points. This is to be expected, since for a symmetric data distribution the optimal predictor is itself symmetric. Attribute GNNs A and B show the same behaviour on I-RAVEN (Section 5.4).

Exact equivariance would therefore be redundant if the training data always exhibited the symmetry. The next three sections examine cases in which they do not.

## 6.4 Cases that training never showed

**An unseen combination of rule and attribute.** We removed all puzzles in which *size* follows *Progression* from the training and selection data, which leaves about 4,000 puzzles per layout. The models still observe Progression on type and colour, and size with other rules. The table reports how often they predict the size exactly in unseen puzzles with the held-out combination, compared with models that were trained on such puzzles.

| Model | Held out | In training (3,000 per layout) |
|---|---|---|
| Facet model, exact symmetry (3 seeds) | **88.6 ± 1.0%** | 89.1 ± 0.7% |
| Facet model, attribute labels (3 seeds) | 61.8 ± 6.8% | 88.9 ± 0.4% |
| Attribute GNN B, exact symmetry (3 seeds) | **84.7 ± 0.6%** | 87.4 ± 1.8% |
| Attribute GNN A, labels (3 seeds) | 35.4 ± 8.5% | 86.2 ± 0.4% |
| Object GNN | 20.6% | 83.2% |
| MLP | 19.7% | 68.0% |
| ViT, width 224 | 18.5% | 48.9% |

The two equivariant models lose almost nothing ($-0.5 \pm 1.5$ and $-2.7 \pm 2.4$ points). By construction, they do not distinguish size from colour or type, so what they learn about Progression on one attribute applies to all. The labelled models share their weights in the same way and perform equally well when the combination occurs in training. Here, however, the labelled facet model loses **27 ± 7 points** and GNN A **51 ± 9 points**. The first of these comparisons is the cleanest, because both versions of the facet model have the same architecture and differ only in the labels. From their training data, the labelled models have learned to treat the attributes alike only for the combinations that occurred. How they treat the missing one is not determined by the data, and the results therefore vary strongly between seeds. Figure 6.2 shows the losses of all models.

![**Figure 6.2.** A combination of rule and attribute that never occurs in training. Left: puzzles with Progression on size were removed; type never follows Arithmetic in I-RAVEN. Right: exact accuracy on size in unseen puzzles with this combination, for models trained with and without such puzzles (means over three seeds for the first four). The facet model with labels and Attribute GNN A share their weights but can distinguish the attributes. Only the two models with exact symmetry transfer the rule almost without loss.](../figures/held_out.png)

In matched accuracy, the main metric of this thesis, the loss is much smaller, because an incorrect size often leaves the correct candidate closest. On the 2,368 unseen puzzles with the held-out combination, the labelled facet model reaches 91.7 ± 1.6% and the equivariant one 97.7 ± 0.1%; for GNN A and GNN B, the values are 86.7 ± 3.4% and 97.4 ± 0.3%. Exact equivariance is thus worth 27 points in the facet model and 49 in the GNN when the size has to be generated, but only 6 and 11 points when a candidate has to be identified.

**An unseen layout.** We trained on six layouts without `up-down` and tested on `up-down`. All three models with one node per attribute transfer without loss (facet model 99.1%, GNN B 99.5%, GNN A 99.9%), whereas the others remain near chance (Object GNN 23.6%, ViT 14.0%, MLP 13.3%). Since GNN A succeeds as well, the transfer is due to the factorisation into attributes and not to exact symmetry. These values are matched accuracies; exact accuracy is zero for all models, because the output weights for the two positions of this layout were never trained.

**Unseen values.** The value-axis model has no parameters for individual values. Trained on values from 0 to 50 and given addition facts, it can therefore be applied to values up to 100, where it solves 100.0% of the puzzles after training on 6,000 puzzles and 98.1% after training on 100. A model with separate weights per value has no parameters for values above 50. Section 7.9 repeats this test with the main model and extends it to values up to 1,000.

## 6.5 How a model learns a shortcut

One of our highest-scoring models on the long rows turned out to have learned the wrong thing. This section explains how, and how a symmetry prevents it.

In I-RAVEN-X with rows of ten, exchanging rows 1 and 2 does not change the answer. The generator, however, never produces the exchanged version of a Distribute puzzle, because it constructs the rows as cyclic shifts with a fixed offset (Section 2.1). A model can exploit this. The missing value of row 3 always occurs at a predictable position in rows 1 and 2, so it is sufficient to learn *where to look*. The rule itself, that every row contains the same values, is not needed.

Copy links provide the means to do so. They were introduced for a good reason: under Constant and Distribute, the answer already occurs in the context, and a copy link passes the value of a context panel directly to the output, weighted by a *gate* between 0 and 1. We compare two ways of computing the gates. With *one gate per panel*, every panel has its own gate parameters, so the panels are named and the symmetry between rows 1 and 2 is lost. With *content-based gates*, the gate depends only on the content of the panel, and the symmetry is preserved. All models are evaluated on the original puzzles and on puzzles with rows 1 and 2 exchanged.

| I-RAVEN-X, rows of ten, values `0–50`, 3 seeds | As generated | Rows 1 and 2 exchanged |
|---|---|---|
| Copy links, **one gate per panel** (panels named) | **97.7 ± 0.6%** | 60.0% / 58.8% / 59.9% |
| Copy links, **content-based gates** (rows exchangeable) | 93.7 ± 1.3% | Unchanged |
| Facet model without copy links (rows exchangeable) | 87.4 ± 1.8% | Unchanged |

With 97.7%, the model with one gate per panel achieves the highest accuracy of the three. But when the first two rows are exchanged, it drops by **about 38 points** on every seed. On puzzles that contain a Distribute rule it drops from 98.3% to 39.5%, and only 1% of the Distribute answers are still exact. It had not learned the rule. It had learned which panel to copy.

Content-based gates exclude this failure, because the exchange of the two rows is a built-in symmetry. The model scores 4 points lower on the original puzzles, but its accuracy is unaffected by the exchange. It still exceeds the model without copy links by 6.3 points, and this gain is genuine: links that copy from an unrelated puzzle provide almost no benefit (Appendix G.4).

The baselines show that such shortcuts arise whenever a valid symmetry is absent from the training data:

| Matched accuracy, as generated and with rows 1 and 2 exchanged | I-RAVEN (the data have the symmetry) | I-RAVEN-X, rows of ten (they do not) |
|---|---|---|
| Attribute GNN B (rows exchangeable) | 96.8%, unchanged | 85.8%, unchanged |
| Attribute GNN A | 95.0%, then 95.0% | 95.0%, then **55.5%** |
| Object GNN | 91.3%, then 91.3% | 84.0%, then **52.7%** |
| MLP | 72.8%, then 72.4% | 84.4%, then **47.7%** |
| ViT, width 64 | 79.1%, then 78.9% | 52.9%, then **38.5%** |

On I-RAVEN the rows are sampled independently, and all models learn from the data that their order is irrelevant. On the long rows, every model without the built-in symmetry deteriorates sharply. Figure 6.3 shows the shortcut and its consequences.

![**Figure 6.3.** A shortcut and how the exchange of two rows exposes it. Top: in all Distribute puzzles of the training set, the missing value occurs at one of two fixed pairs of positions in rows 1 and 2, here in columns 2 and 1. After the exchange, these positions contain other values, although the answer remains the same. Bottom: matched accuracy on the original puzzles and after the exchange. The models in which rows 1 and 2 are exchangeable are unaffected.](../figures/shortcut.png)

GNN A is particularly instructive. With the regularisation tuned on I-RAVEN, it is 9.2 points more accurate than GNN B on the original puzzles and 30 points less accurate after the exchange. It would be natural to attribute its lead to the shortcut. To test this, we retrained GNN A without regularisation, as we had done for GNN B in Section 5.7, with two seeds:

| Trained without regularisation, seeds 0 / 1 | Matched, as generated | Matched, rows 1 and 2 exchanged | Exact on Distribute, as generated | Exact on Distribute, exchanged |
|---|---|---|---|---|
| Attribute GNN A | 96.9 / 98.2 | **58.2 / 56.1** | 63.0 / 69.6 | **1.4 / 0.8** |
| Attribute GNN B (rows exchangeable) | 97.9 / 98.2 | Unchanged | 57.9 / 68.7 | Unchanged |

Without regularisation the lead disappears, so it was an effect of the training settings, which impair GNN B more than GNN A. The shortcut remains. Both models now reach 97–98% on the original puzzles, but when the rows are exchanged, GNN A drops to 58.2% and 56.1%, and almost none of its Distribute answers are exact. On the standard evaluation, the two models are indistinguishable. Only the exchange reveals that one of them has not learned the rule.

High accuracy on generated puzzles therefore does not show that a model has learned the underlying rule. Building in a symmetry that is known to be valid, even if the data do not exhibit it, can exclude such shortcuts.

## 6.6 The order of a sum does not matter

In the previous sections, exact symmetry protected a model outside its training distribution. It can also improve accuracy in distribution and with the full training set.

In rows of ten, Arithmetic means that either the last value is the sum of the nine others, or the first value is the sum of all that follow. In both cases the eight middle values are summands, and their order is irrelevant. The answer to a Distribute puzzle does not depend on the order either. The training data do not exhibit this symmetry clearly, because the values are distributed differently in every column: the share of zeros falls from 79% for the first operand to about 55% for the later ones, and the last operand is never zero.

*Column roles* build it in. Instead of ten named columns, the model distinguishes only three roles, first, middle and last, and is therefore invariant to permutations of the middle columns. We predicted that exact accuracy on Arithmetic would increase and that Progression would not suffer, because the first value, the last value and the mean of the middle values suffice to identify a constant step.

| I-RAVEN-X, rows of ten, values `0–50`, 6,000 puzzles, 3 seeds | Ten named columns | Column roles |
|---|---|---|
| Matched accuracy | 87.4 ± 1.8% | **94.2 ± 0.2%** |
| Exact: Arithmetic | 20.7 ± 2.2% | **39.6 ± 1.3%** (test: **36.0 ± 2.1%** against 20.9 ± 0.5%) |
| Exact: Distribute | 11.3 ± 1.3% | **22.9 ± 0.8%** (test: 21.6% against 10.5%) |
| Exact: Progression | 86.0 ± 7.5% | 92.8 ± 1.6% |
| Exact: Constant | 95.8 ± 2.5% | 97.5 ± 2.8% |
| Matched, with two middle columns exchanged | 71.1 ± 1.0% | Unchanged |
| Weights | 1,411k | 288k |

The prediction was confirmed. Column roles increase matched accuracy by **6.8 ± 1.6 points** and almost double the exact accuracy on Arithmetic and Distribute, with a fifth of the parameters. The model with named columns, in contrast, had not learned the invariance: exchanging two middle columns costs it 16.3 points. The improvement is not explained by the smaller number of parameters, since a wider version with column roles and 1,390k parameters reaches 94.9%. For Arithmetic, the gain on the test split, 15.1 ± 1.8 points, is the more reliable estimate, because the unseen puzzles were inspected when this design was chosen.

## 6.7 What a wrong symmetry costs

Chapter 3 distinguishes two kinds of incorrect symmetry. The first is tested here with the facet model, on I-RAVEN-X with rows of three and values from 0 to 10. We recorded our prediction before training.

**An incorrect symmetry that is never contradicted.** The model identifies columns 1 and 2 and therefore cannot distinguish the row $(a, b, c)$ from $(b, a, c)$. This is incorrect for Progression, which has a direction. But the exchanged rows never occur in the data, so the model is never forced to assign one answer to two different cases. Subtraction, $c = a - b$, also becomes harder, because the model cannot tell minuend and subtrahend apart. The answer remains determined nevertheless: the generator permits no negative values, so the smaller operand is always subtracted from the larger. *We predicted no ceiling, and at most an increased demand for data.*

| Exact accuracy by rule: Constant / Progression / Distribute / Arithmetic | 6,000 training puzzles | 600 training puzzles |
|---|---|---|
| Facet model | 99.6 / 99.5 / 99.3 / 95.0 | 99.6 / 99.3 / 89.2 / 76.2 |
| Columns 1 and 2 identified | 99.6 / **100.0** / 96.3 / 89.9 | 99.6 / 99.5 / **94.7** / 62.4 |

This was confirmed. With 6,000 puzzles, the model still reaches 98.6% matched accuracy and solves every Progression. With 600 puzzles, its accuracy on Arithmetic is 13.8 points lower, and the loss is due entirely to subtraction, which drops from 80.8% to 47.3%. On addition, for which the symmetry is valid, accuracy even increases slightly (from 70.2% to 73.5%), as it does on Distribute.

**An incorrect symmetry that contradicts the labels.** The second kind forces the model to answer some puzzles incorrectly, no matter how much data it has. Chapter 7 studies this case in detail, with the shift of all values and the rule of addition. A further experiment, in which a value $v$ and its reflection $10 - v$ are treated alike, is described in Appendix G.4: exact accuracy stays below the computed ceilings, and ten times more data do not improve it.

## 6.8 Summary

| Relation of the symmetry to the data | Prediction | Result |
|---|---|---|
| Data symmetry | Saves data by a countable factor; no gain with sufficient data | Components: +14.2 points at 100 puzzles, −0.1 at 6,000. Attributes: +13.5 at 600, +6.3 at 6,000. The data factors of 2 and 2–3 hold within the spread of the seeds |
| Weights shared, symmetry not exact | No loss in distribution, a large loss out of distribution | Within ±1.4 points in distribution. On an unseen combination of rule and attribute, exact size 61.8 ± 6.8% against 88.6 ± 1.0% for the facet model and 35.4 ± 8.5% against 84.7 ± 0.6% for the GNN; matched, 6 and 11 points lower |
| Out of support, transformed puzzles valid | No harm; excludes shortcuts; can improve accuracy | Content-based gates are unaffected by exchanged rows (93.7%), one gate per panel drops from 97.7% to about 60%. Column roles raise exact accuracy on Arithmetic from 20.9% to 36.0% on the test split |
| Out of support, transformed puzzles invalid | No ceiling, possibly more data required | Columns 1 and 2 identified: 98.6% matched at 6,000 puzzles, 3.0 points lower at 600 |
| Conflicting | A ceiling independent of the amount of data | Chapter 7: the sum stays below its ceiling of 7.9%, and the facet model with unnamed values reaches 10.3% exact on Arithmetic instead of 39.6% |

The hypotheses derived from Chapter 3 are confirmed on the benchmark. The next chapter examines the first and the last row of the table more closely. It keeps the model fixed, varies only the rule, and compares exact numerical predictions.
