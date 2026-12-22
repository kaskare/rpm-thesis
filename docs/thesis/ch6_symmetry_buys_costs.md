# Chapter 6. What a symmetry buys and what a wrong one costs

Chapter 5 compared whole models that differ in many ways. This chapter changes *one symmetry at a time* in the same model and measures the effect. It tests four expectations that follow from Chapter 3:

1. **A symmetry of the data saves training examples**, by a factor that can be counted beforehand. The gain is large with few examples and disappears when there are enough (Section 6.2).
2. **Within the data, sharing weights is enough.** A model that shares its weights but could break the symmetry does as well as one that cannot, because the data teach it the symmetry (Section 6.3).
3. **Outside the data, the symmetry has to be exact.** Where training cannot teach the symmetry, only a built-in one protects the model from errors and shortcuts (Sections 6.4 to 6.6).
4. **A wrong symmetry may be harmless or fatal.** If it only affects puzzles that never occur, it costs some data at most. If it contradicts the right answers, it sets a ceiling on accuracy (Section 6.7).

Unless stated otherwise, the results are for unseen puzzles, and values without ± come from one seed. The same models were later scored once on test puzzles, with the same outcome (Appendix D.6).

## 6.1 How the experiments are set up

Every experiment compares a model that has a symmetry with a model in which it has been removed, in one of the two ways of Section 3.4. *Labels* tell the exchangeable things apart but keep all weights shared. *Separate weights* give each of them its own copy of the rules, made narrower so that the total number of weights stays the same and a difference cannot come from the size of the model. With fewer training puzzles we train for more epochs, always for the same number in both versions.

Three cases are studied:

| What is shared or exchangeable | Size of the group | Model | Puzzles |
|---|---|---|---|
| The two components of a layout | 2 | Facet model | I-RAVEN, `left-right` and `up-down` |
| The attributes | Size and colour fully; type on three of the four rules | Facet model with column roles | I-RAVEN-X, rows of ten, values `0–50` |
| Weights across the values | About 50 shifts, not exact because `plus` is given | Value-axis model | I-RAVEN-X, rows of ten, values `0–50` |

## 6.2 A symmetry saves data by a factor we can count

**With few puzzles, sharing makes a large difference.** The table compares shared with separate weights at different sizes of the training set.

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

In all three cases **the gain is largest with little data and shrinks as the data grows**; for the components it is gone at 6,000 puzzles. The cause is the lack of data and not the size of the model, since the separate versions hardly improve when they are given their full width, with two to three times as many weights (75.6% for components at 100 puzzles, 52.5% for attributes at 600). The three gains should not be compared with each other, however. They come from different models, puzzles and training sizes, so the table does not show that a larger group gives a larger gain.

**The last three rows need care,** because they do not measure the shift symmetry. Both models in this comparison are given addition facts, which tie the values to a zero, so even the version with shared weights is not exactly equivariant to shifts. What the comparison removes is the sharing of weights across the values. It has a single seed, and the separate version has 335,000 weights instead of 10,800, because every value needs its own copy. Section 7.4 measures the exact shift symmetry, without addition facts.

**The amount of data saved can be counted beforehand.** Points of accuracy depend on many things. A better question is how many more puzzles the model without the symmetry needs to catch up, and to this question we can give an answer before any training.

*Components.* Every puzzle contains two components that are generated in the same way. With shared weights, both train the same rules; with separate weights, each copy sees only one of them. The separate version should therefore need **twice** as many puzzles. This is almost true by definition, so it mainly checks that sharing does no harm.

*Attributes.* Here the prediction can fail. In I-RAVEN-X, size and colour follow all four rules equally often, but type never follows Arithmetic. Sharing weights therefore gives twice as many examples of Arithmetic, and three times as many of the other rules, so overall the factor should lie **between 2 and 3**. We wrote this down before we trained the separate versions on two and three times as many puzzles.

| Symmetry and puzzles | Shared weights | Separate weights, more data | Predicted | Observed |
|---|---|---|---|---|
| Components, all | 100: **88.0 ± 1.9** | 200: **88.1 ± 0.2** | Equal at twice the data | Equal to 0.1 points |
| Attributes, puzzles with Arithmetic | 600: **63.0 ± 2.9** | 1,200: **60.8 ± 1.2** | Equal at twice the data | 2.2 points behind, within the spread |
| Attributes, puzzles without Arithmetic | 600: **68.7 ± 2.8** | 1,200: **64.0 ± 0.8** | Still behind at twice the data | 4.7 points behind |
| Attributes, all | 600: **66.2 ± 2.7** | 1,200: **62.6 ± 0.6**; 1,800: **69.8 ± 0.9** | Between 2 and 3 times | About 2.5 times |

Both predictions hold, over three seeds and again on the test split. For the attributes in particular this was not a foregone conclusion: puzzles with Arithmetic and puzzles without it behave differently, and they do so in the way the count says. Within the accuracy of these experiments, a symmetry saves about as many examples as it connects. Figure 6.1 shows the same as curves.

![**Figure 6.1.** How much data a symmetry saves. Matched accuracy on unseen puzzles against the size of the training set, for shared weights and for separate weights per component or attribute (at full width and with the same total number of weights). Without the symmetry, the model needs two times as many puzzles for components and two to three times as many for attributes, as counted before training. Error bars show one standard deviation over three seeds.](../figures/data_factor.png)

**The effect is not limited to relational models.** We also built the exchange of rows 1 and 2 into the ViT. With 3,000 puzzles per layout this raises the small ViT by **20.0 ± 10.1 points** (from 48.2 ± 5.2% to 68.2 ± 5.7%, three seeds) and the large one from 45.8% to 62.0%. With 6,000 puzzles the large ViT no longer gains (92.1% against 93.4%).

## 6.3 Shared weights or exact symmetry?

Building in a symmetry does two things at once: it shares weights, so that every example trains all cases, and it makes the symmetry exact. Which of the two is responsible for the gain? Labels separate them. A model with labels shares all weights, but it can tell the components or attributes apart, so nothing stops it from treating them differently.

| Exchangeable | Training puzzles | Exact symmetry | Labels, shared weights | Separate weights |
|---|---|---|---|---|
| Components | 100 (3 seeds) | 88.0 ± 1.9 | 89.5 ± 2.1 | 73.8 ± 1.4 |
| | 1,000 | 99.3 | 99.6 | 98.5 |
| Attributes | 600 (3 seeds) | 66.2 ± 2.7 | 64.8 ± 2.1 | 52.7 ± 0.7 |
| | 6,000 | 94.2 ± 0.2 (3 seeds) | 93.9 | 87.9 ± 1.6 (3 seeds) |

The models with labels do as well as the exact ones, since the differences ($+1.4 \pm 0.8$ points on components and $-1.3 \pm 0.7$ on attributes) are no larger than the variation between seeds. **The gain of Section 6.2 thus comes from sharing weights.** What is more, the models with labels have learned the symmetry by themselves. If we exchange the components or the attributes in their input, their accuracy moves by at most 1.1 points. This is what one should expect: the training data are symmetric, so treating the components alike is the best solution, and training finds it. Attribute GNNs A and B show the same picture on I-RAVEN (Section 5.4).

Is exactness then useless? It would be, if the training data always showed the symmetry. The next three sections are about cases in which they do not.

## 6.4 Cases that training never showed

**A rule on an attribute where it was never seen.** We removed from the training and selection puzzles every puzzle in which *size* follows *Progression*, which leaves about 4,000 puzzles per layout. The models still see Progression on type and colour, and they see size with other rules. Can they apply Progression to size? The table shows how often they generate the size exactly in unseen puzzles of this kind. For comparison, it shows models that had such puzzles in training.

| Model | Never seen in training | Seen in training (3,000 per layout) |
|---|---|---|
| Facet model (3 seeds) | **88.6 ± 1.0%** | 89.1 ± 0.7% |
| Attribute GNN B, exact symmetry (3 seeds) | **84.7 ± 0.6%** | 87.4 ± 1.8% |
| Attribute GNN A, labels | 42.3% | 85.9% |
| Object GNN | 20.6% | 83.2% |
| MLP | 19.7% | 68.0% |
| ViT, width 224 | 18.5% | 48.9% |

The two models with an exact symmetry lose almost nothing ($-0.5 \pm 1.5$ and $-2.7 \pm 2.4$ points). To them size, colour and type are the same kind of thing, so what they learned on colour applies to size. GNN A shares its weights in the same way as GNN B and was equally good in Section 6.3, but here it loses **43.6 points**. Its training data had shown it how to treat the attributes alike only for the combinations that occurred.

In matched accuracy, the main score of this thesis, the loss is much smaller, because a wrong size often still leaves the right candidate nearest. On the 2,368 unseen puzzles of this kind, GNN A falls by 7.9 points (from 97.4% to 89.5%) and GNN B by 0.2 (from 97.6% to 97.4%). The exact symmetry is thus worth more than 40 points when the size has to be generated, and about 8 points when a candidate has to be found. GNN A has a single run here, and the cleaner comparison, a facet model with attribute labels trained on the same data, is still missing (Section 8.6).

**A layout that was never seen.** We trained on six layouts without `up-down` and tested on `up-down`. All three models with one node per attribute transfer without loss (facet model 99.1%, GNN B 99.5%, GNN A 99.9%), while the others stay near chance (Object GNN 23.6%, ViT 14.0%, MLP 13.3%). Since GNN A succeeds as well, the credit goes to the structure, a separate node for each attribute, and not to exact symmetry. These numbers are matched accuracies; no model can generate the panels exactly, because the output weights for the two positions of this layout were never trained.

**Values that were never seen.** The value-axis model has no weights for particular values. Trained on values from 0 to 50 (and given addition facts), it can therefore be applied to values up to 100, where it solves 100.0% of the puzzles after training on 6,000 puzzles and 98.1% after training on 100. A model with separate weights for each value has no weights at all for the values above 50. Section 7.9 repeats this test in the main model and goes up to 1,000.

## 6.5 How a model learns a shortcut

This section tells how one of our best-scoring models on the long rows turned out to have learned the wrong thing.

In I-RAVEN-X with rows of ten, rows 1 and 2 can be exchanged without changing the answer. But the generator never produces the exchanged version of a Distribute puzzle, because it builds the rows of such a puzzle by moving the same values along by a fixed number of places (Section 2.1). A model can use this. The missing value of row 3 always stands at a predictable place in rows 1 and 2, so it is enough to learn *where to look*. The rule itself, that every row contains the same values, is not needed.

Copy links give a model the means to do so. We had added them for a good reason: for Constant and Distribute the answer already appears somewhere in the context, and a copy link lets the model pass a value from a context panel directly to the output. A *gate*, a number between 0 and 1, decides how much of each panel is passed. There are two ways to compute it. With *one gate per panel*, each panel has its own gate weights, so the model knows which panel is which, and the symmetry between rows 1 and 2 is lost. With *gates by content*, the gate depends only on what the panel contains, and the symmetry is kept. We tested every model on the puzzles as they are and with rows 1 and 2 exchanged.

| I-RAVEN-X, rows of ten, values `0–50`, 3 seeds | As generated | Rows 1 and 2 exchanged |
|---|---|---|
| Copy links, **one gate per panel** (the model knows the panels by name) | **97.7 ± 0.6%** | 60.0% / 58.8% / 59.9% |
| Copy links, **gates by content** (rows exchangeable) | 93.7 ± 1.3% | Unchanged |
| Facet model without copy links (rows exchangeable) | 87.4 ± 1.8% | Unchanged |

With 97.7%, the model with one gate per panel has the best score. But when the first two rows are exchanged, it falls by **about 38 points** with every seed. In puzzles that contain a Distribute rule it falls from 98.3% to 39.5%, and it then generates only 1% of the Distribute answers exactly. It had not learned the rule. It had learned which panel to copy.

Gates that depend on the content cannot make this mistake, because the exchange of the two rows is built into them. The model with these gates scores 4 points lower than the first one on the original puzzles and does not change at all when the rows are exchanged. It still gains 6.3 points over the model without copy links, and this gain is genuine: links that copy from an unrelated puzzle bring almost nothing (Appendix G.4).

The baselines show that such shortcuts arise whenever a symmetry is true but absent from the data:

| Matched accuracy, as generated and with rows 1 and 2 exchanged | I-RAVEN (the data have the symmetry) | I-RAVEN-X, rows of ten (they do not) |
|---|---|---|
| Attribute GNN B (rows exchangeable) | 96.8%, unchanged | 85.8%, unchanged |
| Attribute GNN A | 95.0%, then 95.0% | 95.0%, then **55.5%** |
| Object GNN | 91.3%, then 91.3% | 84.0%, then **52.7%** |
| MLP | 72.8%, then 72.4% | 84.4%, then **47.7%** |
| ViT, width 64 | 79.1%, then 78.9% | 52.9%, then **38.5%** |

On I-RAVEN the rows are drawn independently, and every model learns from the data that their order does not matter. On the long rows, every model without the built-in symmetry falls sharply. GNN A is a good example: on the puzzles as generated it is 9.2 points ahead of GNN B, and after the exchange it is 30 points behind. Part of that lead may also be due to the regularisation, which was tuned on I-RAVEN and holds GNN B back here (Section 5.7); we did not repeat the runs of GNN A without it.

A high score on generated puzzles thus does not show that a model has learned the rule. A symmetry that we know to be true, even if the data do not show it, can close such a shortcut.

## 6.6 The order of a sum does not matter

So far, exact symmetry protected a model outside its data. It can also raise accuracy on the ordinary puzzles with the full training set.

In rows of ten, Arithmetic means that the last value is the sum of the nine others, or the first value the sum of all that follow. Either way, the eight values in the middle are summands, and their order does not matter. Nor does the order matter for the answer to a Distribute puzzle. The data do not show this symmetry clearly, because the generator draws the summands one after another and gives each place a different distribution.

*Column roles* build it in. Instead of naming all ten columns, the model knows only three roles: first, middle and last. It is no longer told that a panel is in column 4, but only that it is in the middle. We expected exact accuracy on Arithmetic to rise, and Progression not to suffer, because the first value, the last value and the average of the middle are enough to recognise a steady step.

| I-RAVEN-X, rows of ten, values `0–50`, 6,000 puzzles, 3 seeds | Ten named columns | Column roles |
|---|---|---|
| Matched accuracy | 87.4 ± 1.8% | **94.2 ± 0.2%** |
| Exact: Arithmetic | 20.7 ± 2.2% | **39.6 ± 1.3%** (test: **36.0 ± 2.1%** against 20.9 ± 0.5%) |
| Exact: Distribute | 11.3 ± 1.3% | **22.9 ± 0.8%** (test: 21.6% against 10.5%) |
| Exact: Progression | 86.0 ± 7.5% | 92.8 ± 1.6% |
| Exact: Constant | 95.8 ± 2.5% | 97.5 ± 2.8% |
| Matched, with two middle columns exchanged | 71.1 ± 1.0% | Unchanged |
| Weights | 1,411k | 288k |

The expectation was right. Column roles raise the matched accuracy by **6.8 ± 1.6 points** and almost double the exact accuracy on Arithmetic and Distribute, with a fifth of the weights. The model with named columns, in contrast, had not learned that the order is irrelevant: it loses 16.3 points when two middle columns are exchanged. The smaller number of weights is not the reason for the improvement, since a wider version with column roles and 1,390k weights reaches 94.9%. For Arithmetic the gain on the test split, 15.1 ± 1.8 points, is the number to trust, because we had looked at the unseen puzzles when we chose this design.

## 6.7 What a wrong symmetry costs

What does a *wrong* symmetry cost? Chapter 3 distinguishes two kinds. We built one of each into the facet model, on I-RAVEN-X with rows of three and values from 0 to 10, and wrote down our expectations before training.

**A symmetry that is wrong, but never contradicted.** The first model treats columns 1 and 2 alike, so it cannot distinguish the row $(a, b, c)$ from $(b, a, c)$. This is wrong for Progression, where the direction matters. But the exchanged rows never occur in the data, and the model is never forced to give one answer to two different cases. For subtraction, $c = a - b$, it is a handicap, since the model does not know which number is subtracted from which. Even there the answer can be recovered, because the generator allows no negative values, so the smaller number is always subtracted from the larger. *We expected no ceiling, and at most a need for more data.*

| Exact accuracy by rule: Constant / Progression / Distribute / Arithmetic | 6,000 training puzzles | 600 training puzzles |
|---|---|---|
| Normal facet model | 99.6 / 99.5 / 99.3 / 95.0 | 99.6 / 99.3 / 89.2 / 76.2 |
| Columns 1 and 2 treated alike | 99.6 / **100.0** / 96.3 / 89.9 | 99.6 / 99.5 / **94.7** / 62.4 |

This is what happened. With 6,000 puzzles the model still matches 98.6% and solves every Progression. With 600 puzzles it is weaker on Arithmetic, by 13.8 points, and the loss comes entirely from subtraction, where it falls from 80.8% to 47.3%. On addition, where the symmetry is true, it even gains a little (from 70.2% to 73.5%), as it does on Distribute.

**A symmetry that contradicts the answers.** The second model gives the values $v$ and $10 - v$ the same input code, as if the axis of values were folded in the middle. A puzzle and its mirror image then look the same to it, but they have different answers. Both occur equally often, so the model can be right on only about half of them. For Constant, Progression and Distribute we computed ceilings of **54.4%, 56.0% and 55.0%**. Arithmetic has no such ceiling. Since type never follows Arithmetic, the ceiling for type is about 55%. For size and colour, where a quarter of the rows follow Arithmetic, it is about 66%.

| | 600 training puzzles | 6,000 training puzzles |
|---|---|---|
| Normal facet model, matched | 95.1% | 99.2% |
| Model with folded values, matched (exact) | 39.7% (14.0%) | 46.6% (13.4%) |
| Model with folded values, single attributes exact (type / size / colour) | 57% / 52% / 49% | 52% / 53% / 50% |

The ceiling is real: ten times more data do not help. On type, the scores are at the predicted ceiling of about 55%. (The 57% at 600 puzzles is above it by less than two standard errors.) On size and colour they are around 50%, clearly below their ceiling of 66%, so something else holds the model back there, and we did not find out what.

The scores for single attributes use a decoder that rounds each bit on its own. With our usual decoder the model does much worse, 14.3% of the whole panels on the test split, for a reason that is easy to see: when two answers are equally likely, training with the squared error leads to their average, and the average of $v$ and $10 - v$ is 5. Appendix G.4 has the details.

## 6.8 Summary

| What the symmetry does to the puzzles | Expected | Found |
|---|---|---|
| It connects puzzles that are generated equally often | Saves data by a factor that can be counted; no gain with enough data | Components: +14.2 points at 100 puzzles, −0.1 at 6,000. Attributes: +13.5 at 600, +6.3 at 6,000. The data factors of 2 and 2–3 hold within the spread of the seeds |
| Weights are shared, but the symmetry is not exact | No loss within the data, a large loss outside | Within ±1.4 points on the data. On an unseen combination of rule and attribute, exact size 42.3% against 84.7 ± 0.6%, matched 89.5% against 97.4 ± 0.3% (one run of the labelled model) |
| It leads to valid puzzles that are never generated | No harm; blocks shortcuts; can raise accuracy | Gates by content do not react to exchanged rows (93.7%), one gate per panel falls from 97.7% to about 60%. Column roles raise exact Arithmetic from 20.9% to 36.0% on the test split |
| It leads to invalid puzzles | No ceiling, possibly more data needed | Columns 1 and 2 treated alike: 98.6% matched at 6,000 puzzles, 3.0 points lower at 600 |
| It contradicts the answers | A ceiling that no amount of data can lift | Folded values: 49–57% exact per attribute at 600 puzzles, 50–53% at 6,000 (ceilings about 55% on type, 66% on size and colour) |

The expectations of Chapter 3 are confirmed on the benchmark, with two reservations: the comparison on the unseen combination has only one run of the labelled model, and the ceiling is reached only on type. The next chapter studies the first and the last row of the table more closely. It keeps the model fixed, changes only the rule to be learned, and compares exact numbers.
