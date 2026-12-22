# Chapter 7. One model, two rules: sum and midpoint

Chapter 6 used several models and several kinds of puzzles. This chapter does the opposite: it keeps the model fixed and changes only the rule. We take two rules that are alike in every way that seems relevant, except that one of them survives a shift of all values and the other does not. If the theory of Chapter 3 is right, building in the shift symmetry should make the first rule much easier and the second one impossible, and we should be able to say by how much.

There is also a practical reason for the experiment. Arithmetic is the hardest rule of I-RAVEN-X (Section 5.7), and we would like to know why. Is addition complicated? Is its table of cases too large? Or do the models lack a symmetry that addition has? For rows of three, Sections 7.1 to 7.8 give a clear answer. Section 7.9 then takes what we learned to the facet model and to rows of ten, where part of the question remains open (Section 7.10).

The numbers in this chapter are exact accuracies, in percent, on the rule under study, measured on about 500 unseen rows. The main comparisons with 100 and 600 training puzzles have three seeds. Results for 6,000 puzzles, and for the two control rules, come from single runs.

## 7.1 Two rules that differ in one respect

The two rules complete a row $(a, b, c)$ of whole numbers from 0 to 50.

| Property | Sum | Midpoint |
|---|---|---|
| Rule | $c = a + b$ | $c = (a + b) / 2$ |
| Example | $3, 7$ gives $10$ | $3, 7$ gives $5$ |
| Rows in the table | 1,225 | 1,250 |
| Can $a$ and $b$ be exchanged? | Yes | Yes |
| Does a shift of all values keep the rule? | **No** | **Yes** |

Both rules are linear, both treat $a$ and $b$ alike, and their tables have almost the same size. A model that learned them case by case would find one as hard as the other. What sets them apart is a shift. If we add 10 to every value, the midpoint row $3, 7, 5$ becomes $13, 17, 15$, which is again a midpoint row. The sum row $3, 7, 10$ becomes $13, 17, 20$, and this is not a sum.

It would be wrong, though, to say that addition has no symmetry. If one operand and the result grow by the same number, a sum remains a sum. This symmetry is just as large as that of the midpoint; it is only a *different* one. The question of this chapter is therefore not whether a rule has a symmetry, but whether it has the one that is built into the model.

**The puzzles.** We made four versions of I-RAVEN-X with rows of three and values from 0 to 50. Constant, Progression and Distribute Three stay as they are. The fourth rule, normally Arithmetic, is replaced by sum, by midpoint, or by one of two control rules:

- **Mirror**, $c = 2a - b$. Like the sum, it leads outside the range between $a$ and $b$. Like the midpoint, it survives a shift. If the midpoint were easy only because its answer lies between the two given values, mirror would be hard.
- **Lookup.** The next value is read from a fixed, irregular table of 51 entries. The rule has no symmetry at all, but it is small. It shows how much the size of the table matters.

## 7.2 The models

We use the value-axis model of Section 4.5 without addition facts, in two versions.

- **Shared.** The model sees values only through their distances from each other. It has one weight vector for each distance and none for a particular value, so it is exactly equivariant to shifts. The values are placed on a ring of 101 numbers, so that every shift is possible. This version has 14,785 weights.
- **Per value.** The rules are the same, but every value has its own copy of the weights. Nothing is shared between the values, and there is no symmetry. This version has 459,635 weights.

Both versions work in the same way. They look at the pairs of neighbouring panels in each row and summarise the two complete rows in one vector, the *row descriptor*, which should tell them the rule. Then they give every possible answer a score, which depends on the rule and on the distance of this answer from the two values in the question row. Appendix G.5 gives the formulas.

For comparison we use the ordinary facet model, which reads values as thermometer codes and has no shift symmetry. We also use two learners that are not networks. A *memorising table* stores every training row and can answer only rows it has seen. The *counting learner* of Section 3.6.2 stores one answer per orbit.

## 7.3 What the counts predict

Before training, the counts of Section 3.6 give three predictions.

- **With the shift symmetry, the midpoint needs few examples.** Its 1,250 rows fall into 50 orbits, one for each possible step $b - a$. In 100 training puzzles, 32 of the 50 steps occur. The counting learner then solves **80.0%** of the unseen rows, and 99.8% with 600 puzzles.
- **With the shift symmetry, the sum cannot be learned.** Its 1,225 rows fall into 97 orbits, and the model can be right on one row in each. The ceiling is **7.9%**, however many puzzles it sees.
- **Without the symmetry, the two rules are equally hard.** Both then consist of about 1,250 separate cases. The memorising table confirms this. With 100, 600 and 6,000 puzzles it solves 4.7%, 24.1% and 90.7% of the sums, and 5.0%, 21.6% and 90.5% of the midpoints.

## 7.4 One symmetry, opposite effects

The next table shows the central result of this chapter. The selection rule, the highest exact accuracy on the selection puzzles, was fixed before the runs.

| Exact accuracy, 3 seeds | Shift symmetry (shared weights) | No symmetry (weights per value) |
|---|---|---|
| Midpoint, 100 puzzles | **60.3 ± 2.7** | 5.0 ± 0.5 |
| Midpoint, 600 puzzles | **91.0 ± 3.4** | 18.0 ± 0.9 |
| Sum, 100 puzzles | 4.5 ± 2.3 (ceiling 7.9) | 4.8 ± 0.6 |
| Sum, 600 puzzles | 6.2 ± 0.8 (ceiling 7.9) | 19.4 ± 1.1 |

![**Figure 7.1.** Exact accuracy on sum and midpoint against the number of training puzzles, for the model with the shift symmetry, for the same model with addition facts, and for the model with separate weights per value. Points at 100 and 600 puzzles are means over three seeds, with one standard deviation; points at 6,000 are single runs. The dashed line is the ceiling of 7.9% for the sum, computed before training. The dotted curve is the counting learner.](../figures/twins_sum_midpoint.png)

One symmetry, and it makes one rule easy and the other impossible. To see how this depends on the amount of data, and to include the control rules, here are the single runs with 100, 600 and 6,000 puzzles:

| Model | Sum | Midpoint | Mirror | Lookup |
|---|---|---|---|---|
| Shared (shift symmetry) | 4.7 / 6.9 / 7.1 | **57.4 / 89.3 / 92.7** | 45.3 / 78.3 / 88.1 | 35.9 / 74.3 / 77.7 |
| Per value (no symmetry) | 4.9 / 19.3 / 69.8 | 5.7 / 17.8 / 75.2 | 4.6 / 15.7 / 63.2 | 53.0 / 97.5 / 97.5 |
| Facet model (600 / 6,000 only) | 31.2 / 65.5 | 24.0 / 76.6 | 14.7 / 41.9 | 60.3 / 97.1 |
| Memorising table | 4.7 / 24.1 / 90.7 | 5.0 / 21.6 / 90.5 | 4.0 / 19.7 / 91.7 | 65.3 / 100 / 100 |
| Counting learner (shift) | 3.6 / 6.3 / 7.3 | 80.0 / 99.8 / 100 | 70.8 / 98.0 / 100 | 82.0 (ceiling) |

We draw four conclusions.

1. **Without the symmetry, sum and midpoint are equally hard.** With separate weights per value they lie within 1.4 points of each other at 100 and 600 puzzles, close to the memorising table, and the facet model shows no clear preference either. Addition is thus not more complicated for these networks than taking a midpoint, in agreement with the theory for learners that treat numbers as symbols (Mohamadi et al., 2024).
2. **With the symmetry, the rules separate.** The shared model solves more midpoints after 600 puzzles (91.0%) than the per-value model after 6,000 (75.2%), with 3% of its weights. Mirror rises along with the midpoint, to 78.3% at 600 puzzles. The advantage therefore comes from the symmetry and not from the fact that the midpoint lies between the given values.
3. **The sum stays under its ceiling.** This had to happen, because the ceiling is a theorem about this model (Proposition 4). What the runs show is that the implementation has the symmetry we claim, and that training comes close to the bound: 1.8–7.1% in six runs with 100 or 600 puzzles, and 7.1% with 6,000. The price of the wrong symmetry is large. With 6,000 puzzles, separate weights are 62.7 points better.
4. **What hurts is a large table without a fitting symmetry.** Lookup has no symmetry at all, and still the per-value model learns it to 97.5% from 600 puzzles, because its table has only 51 entries. Even the shared model reaches 77.7%: in such a small table most steps occur only once, so there are few conflicts, and the ceiling is 82%. Small numbers help Arithmetic in the same way. On I-RAVEN-X with values from 0 to 10, a shift-equivariant model without addition facts still solves 70.7% of Arithmetic, and on I-RAVEN 65.7%, while with values up to 50 it falls to 7–11%.

## 7.5 Which rows the model can answer

The theory predicts more than an average. It says *which* rows the model can answer. A midpoint row whose step $b - a$ occurred in training belongs to a known orbit. A row with a new step does not, and the model should fail on it (Section 3.6.4). With 100 puzzles, 404 of the 505 unseen rows have a known step and 101 a new one:

| Shared model on midpoint, seeds 1 / 2 / 3 | Step seen in training | Step not seen in training |
|---|---|---|
| 100 training puzzles | 71.5% / 77.5% / 77.2% (of 404 rows) | **0% / 0% / 0%** (of 101 rows) |
| 600 training puzzles | 87.3% / 93.3% / 93.1% (of 504 rows) | **0% / 0% / 0%** (of 1 row) |

Zero out of 101, three times. The model has a separate weight vector for each distance, and training never touched the ones it would need.

How many examples does it take to learn an orbit? Usually one. The table counts how many training rows fell into the orbit of an unseen row, for all three seeds together:

| Training rows in the same orbit | 0 | 1 | 3–4 |
|---|---|---|---|
| Shared model, 100 puzzles | **0 of 303 (0%)** | 422 of 573 (74%) | 172 of 186 (92%) |
| Shared model, 600 puzzles | **0 of 3 (0%)** | 71 of 72 (99%) | 89 of 90 (99%) |
| Per-value model, 100 puzzles | **11 of 1,440 (1%)** | 65 of 75 (87%) | – |

A single example is enough to answer 74–99% of the other rows of its orbit. For the per-value model an "orbit" is a single pair $(a, b)$, so there one example helps with that pair only.

The shared model still stays below the counting learner (60.3% against 80.0% at 100 puzzles, 91.0% against 99.8% at 600). One reason is that the counting learner is told the rule, while the network has to recognise it. This is hard for 33 of the 505 rows. Their step is $+2$ or $-2$, and steps of this size also occur in Progression. From the question row alone, such a row can be either. With 6,000 puzzles the model answers all 33 as if they were Progressions, and gets 469 of the other 472 right. Section 7.7 returns to this problem.

## 7.6 Giving the model addition

If the sum fails only because the model has the wrong symmetry, then giving it the right one should help. The symmetry of addition, in which one operand and the result grow together, comes with addition facts (Section 3.6.4). We therefore add the facts `plus(U, W, V)`, one for every $U + W = V$, and let learned rules pass information along them.

| Shared model, 3 seeds | Sum, 100 / 600 puzzles | Midpoint, 100 / 600 puzzles |
|---|---|---|
| Without addition facts | 4.5 ± 2.3 / 6.2 ± 0.8 | 60.3 ± 2.7 / 91.0 ± 3.4 |
| With addition facts | **98.2 ± 0.8 / 99.7 ± 0.4** | 63.9 ± 3.9 / 91.7 ± 1.8 |

The result reverses. The sum, impossible before, is now solved to 98.2% from 100 puzzles, better than the midpoint, which stays where it was. On the original I-RAVEN-X puzzles the same change raises exact Arithmetic from 70.7% to 98.8% for rows of three with values up to 10, and from 11.1% to 100.0% for rows of ten with values up to 50.

What does this show? The addition facts hand the model the operation itself. Its 1,225 cases shrink to a single orbit, and what is left to learn is *when* to add and how to read off the result, much as in solvers with programmed rules, such as PrAE and ARLC. The experiment therefore measures how much this knowledge is worth, and it is not evidence that a network discovers addition. This holds for every result with addition facts in this thesis. The knowledge also has a price in memory, because the number of facts grows with the square of the range of values.

## 7.7 A prediction that failed, and why

The shift reduces the midpoint to 50 orbits. A stronger symmetry should reduce it further and make it easier still. We tested this with two more versions of the shared model, which measure distances not in units of 1 but in a unit taken from the row itself (Section 3.6.4).

- **Doubled.** The unit is the largest power of two that divides the step $b - a$. Steps with the same odd part now look alike, for example 6, 12 and 24. This leaves 26 orbits. Of the 101 rows with a new step, 72 should become solvable, since their odd part occurred in training, and 29 should not.
- **Scaled.** The unit is the step itself. All midpoint rows now look the same, and there is a single orbit. All 101 rows should become solvable.

We expected the scores to follow the counting learner, which reaches 94.3% (doubled) and 100% (scaled) with 100 puzzles. **This prediction failed:**

| Midpoint, 3 seeds | Shift only | Doubled | Scaled (seeds 1 / 2 / 3) |
|---|---|---|---|
| Exact, 100 puzzles | 60.3 ± 2.7 | 49.9 ± 5.3 | 19.0 / **100.0** / 21.0 |
| Exact, 600 puzzles | 91.0 ± 3.4 | 67.5 ± 2.0 | 29.5 / **100.0** / 20.2 |
| Of the 72 rows that should become solvable | 0 / 0 / 0 | 50 / 43 / 39 | 18 / 72 / 19 |
| Of the 29 rows that only scaling can solve | 0 / 0 / 0 | **0 / 0 / 0** | 4 / 29 / 4 |

In detail, the count was right: the doubled model solves many of the 72 rows and none of the 29. But the overall accuracy went down and not up, and the scaled model solved everything with one seed and almost nothing with the other two.

**What went wrong.** The count looked at one rule at a time, but the puzzles mix four. In Progression the step is always 1 or 2, so a large step is a sign that a row is not a Progression. Scaling removes this sign on purpose, because it makes all steps look alike. To the scaled model every question row looks the same, whether it is a midpoint or a Progression, and only the two complete rows can tell it which rule applies. The information is there. In most runs the model did not use it.

To find out why, we looked inside the trained models. The row descriptor should differ between a midpoint row and a Progression row. In 22 of the 24 runs that we examined it was practically identical (a difference below 0.0001 on a scale from −1 to 1), and the two exceptions were the two successful runs of the scaled model. The cause lies in how the descriptor is computed: it adds up features over all possible values, and this sum loses the size of the step (Appendix G.5). This also explains why our first attempt at a repair had failed. We had added a gate that lets the rule switch parts of the model on and off, but the information about the rule was already lost.

**The repair.** We changed the descriptor so that it reads the steps within a row directly, which keeps all symmetries exact and adds 2,048 weights. Before starting the 18 new runs we wrote our predictions into the lab notes of the project (they were not registered publicly). The scaled model should now reach 100% with every seed, and the other two should solve the rows that they had confused with Progressions.

| With the new descriptor, 3 seeds | Midpoint, 100 puzzles | Midpoint, 600 puzzles | Sum, 100 / 600 puzzles (ceiling) |
|---|---|---|---|
| Shift only | 59.9 ± 4.5 | 98.3 ± 1.9 | 4.0 / 7.6 (7.9) |
| Doubled | 89.2 ± 2.7 | 99.2 ± 0.2 | 3.4 / 5.2 (7.2) |
| Scaled | **100.0 / 100.0 / 100.0** | **100.0 / 100.0 / 100.0** | 1.2 / 1.6 (1.4) |

Now the order is as counted: the stronger the symmetry, the fewer examples are needed. The descriptors of the two rules differ clearly in all 18 runs. At 600 puzzles the shift-only model solves all 33 rows that it used to confuse with Progressions, and the doubled model at least 151 of its 152, while the sum stays at or under its ceiling in all three versions, within the sampling error. We missed one prediction, by a single row. The shift-only model was supposed to solve none of the 101 rows with a new step, and one seed solved one of them, no more than guessing would give.

The lesson is that a count of orbits is an *upper* bound. It says what a symmetry makes possible, and whether a network gets there depends on whether it can still tell apart what it needs to tell apart.

## 7.8 Five assumptions about numbers

The models of this chapter differ in what they assume about numbers. We can now order these assumptions by strength and compare their effect. One more step belongs at the end of the scale. If values are treated as real numbers and the rule is known to be linear, $c = pa + qb$, the two complete rows of a puzzle are enough to compute $p$ and $q$ (Section 3.6.4). No training is needed. Such a fit solves 99.6% of the sums and 99.8% of the midpoints. The few misses are puzzles whose two rows do not determine the numbers. On Distribute Three, which is not a linear rule, it solves nothing.

For the **midpoint** with 100 training puzzles, the scale has five steps:

| What the model assumes about numbers | What is left to learn | Counting learner | Trained model, 3 seeds |
|---|---|---|---|
| Nothing; values are symbols | 1,250 pairs | 5.0% | 5.0 ± 0.5% |
| Differences are meaningful (shift) | 50 steps | 80.0% | 59.9 ± 4.5% (98.3% at 600) |
| Differences up to doubling | 26 odd parts | 94.3% | 89.2 ± 2.7% (99.2% at 600) |
| Ratios of differences (full scaling) | 1 number | 100.0% | **100.0 ± 0.0%** |
| Values are real numbers and the rule is linear | Nothing across puzzles | – | **99.8%** (no training) |

For the **sum**, the order looks different, because not every assumption fits:

| What the model assumes about numbers | What is left to learn | Counting learner | Trained model, 3 seeds |
|---|---|---|---|
| Nothing; values are symbols | 1,225 pairs | 4.7% | 4.8 ± 0.6% |
| Differences are meaningful (shift) | Cannot be learned (ceiling 7.9%) | 3.6% | 4.5 ± 2.3% |
| Addition is known (`plus` facts) | 1 number | 100.0% | **98.2 ± 0.8%** |
| Values are real numbers and the rule is linear | Nothing across puzzles | – | **99.6%** (no training) |

![**Figure 7.2.** Five assumptions about numbers, ordered by strength, and their effect on the midpoint with 100 training puzzles. The stronger the assumption, the fewer cases are left to learn, from 1,250 pairs to 50, 26 and finally 1 orbit, and the higher the accuracy of the trained models (means over three seeds, with the repaired row descriptor; crosses mark the first version). For the sum, the same assumptions lower the ceiling from 7.9% to 1.4%, until addition facts raise the accuracy to 98.2%.](../figures/ladder_of_priors.png)

Every step replaces training examples by an assumption, which is the exchange that Chollet (2019, pp. 1, 43) describes. And every assumption excludes something. The shift rules out the sum, and linearity rules out Distribute Three. The midpoint models with the shift symmetry stay below the counting learner at 100 puzzles (59.9% against 80.0%) and almost reach it at 600. This is plausible. With 100 puzzles there are only one or two examples per orbit, and the model has to press 50 orbits through layers of only 32 numbers. We did not test this explanation separately.

## 7.9 Back to the main model

So far this chapter used a small test model with some ready-made ingredients. Do the findings hold in our main model, on ordinary puzzles? To find out, we took the facet model with column roles and changed only how it sees values. Instead of thermometer codes, the values are now unnamed constants connected by facts about their distance, up to a distance of 2. There are no counts and no other hints about the rules. The model exists without addition facts (277k weights) and with them (359k weights), and we trained both on I-RAVEN-X with rows of ten and values from 0 to 50.

| I-RAVEN-X, rows of ten, values `0–50`, 6,000 puzzles, 3 seeds | Matched (exact) | Exact: Constant / Progression / Distribute / Arithmetic |
|---|---|---|
| Thermometer codes (Section 6.6) | 94.2 ± 0.2 (27.6 ± 2.0) | 97.5 / 92.8 / 22.9 / 39.6 |
| Unnamed values | 86.6 ± 0.8 (59.3 ± 0.2) | **100 / 100 / 100** / 10.3 ± 0.3 |
| Unnamed values and addition facts | **100.0 (100.0)** | **100 / 100 / 100 / 100** |
| The same, on the test split | **99.98 ± 0.03 (100.0)** | **100 / 100 / 100 / 100** |

The pattern is that of the twins. Three of the four rules survive a shift, and with unnamed values the model solves them perfectly with every seed. For Distribute this is a jump from 22.9% to 100%. Arithmetic does not survive a shift, and it falls from 39.6% to 10.3%. The addition facts bring it back to 100%.

Two remarks keep this result in proportion. The model gets a strong hint about when to add: the rules that pass information along the addition facts give a result for every Arithmetic row, but for less than 5% of the Progression and Distribute rows, so the mere fact that there is a result almost gives the rule away. (When we made this less obvious in the test model of Section 7.6, it still reached 88.7% on Arithmetic.) And the model is built for puzzles with one object per panel. Extending it to grids is future work (Section 8.7).

**From values up to 50 to values up to 1,000.** The model has no weights for particular values, so it can be applied to larger ones without retraining. We only have to supply the facts about distances, and about sums, for the larger range. We wrote down predictions before scoring. For Constant and Distribute the transfer is guaranteed. The model connects only values that are close to each other and cannot tell large gaps apart, so every such puzzle looks to it like one with values up to 50. For the other rules we gave ranges.

| Trained on values `0–50`, 3 seeds, applied to | `0–50` | `0–100` | `0–1,000` |
|---|---|---|---|
| Without addition facts: matched (exact) | 86.6 (59.3) | 83.5 ± 1.3 (60.3) | 72.2 ± 1.0 (56.9) |
| Without: exact on Constant / Progression / Distribute | 100 / 100 / 100 | **100 / 100 / 100** | **100 / 100 / 100** |
| Without: exact on Arithmetic (*predicted*) | 10.3% | 6.7% (*5–9%*) | 0.6% (*1–5%*) |
| With addition facts: matched (exact) | **100.0 (100.0)** | **100.0 (100.0)** | **99.97 ± 0.06 (100.0)** |
| With: exact on all four rules (*predicted*) | 100% | **100%** (*at least 99%*) | **100%** (*at least 95%*) |

All predictions held except one: without addition facts, Arithmetic with values up to 1,000 came out at 0.6%, below the predicted 1–5%. With the facts for the larger range, the model carries over to numbers twenty times larger with hardly any loss, whereas a model with thermometer codes cannot be applied to them at all, because it has no weights for values above 50. The price is memory, about 53 GB and four hours to score one model with values up to 1,000.

## 7.10 What this chapter shows

**The main result.** A symmetry is not good or bad in itself. What counts is whether the rule shares it, and counting orbits tells in advance how much can be gained or lost. The same shift symmetry reduces the midpoint from 1,250 cases to 50 and limits the sum to 7.9%, while addition facts reduce the sum to one orbit and leave the midpoint where the shift had brought it.

**Three objections** deserve an answer.

- *"If values are treated as real numbers, these rules are trivial."* That is true, and Section 7.8 shows it. A simple fit solves all linear rules without training, and fails completely on Distribute Three. We ask a different question: what do models pay that treat values as symbols, as relational and symbolic learners do?
- *"It is elementary algebra that a shift-equivariant model cannot learn a sum."* For a model that sees a single row, yes (Proposition 4). Three things are less obvious. Sum and midpoint are equally hard once the symmetry is gone. The count predicts row by row which cases a trained network can answer. And a model that sees the whole puzzle is not bound by the ceiling in principle (Proposition 5). Our models are bound by it only because they do not compare values across rows.
- *"The midpoint is an artificial rule."* It is a tool for a controlled comparison. Section 7.9 finds the same pattern with the original rules of I-RAVEN-X.

**Limits.** On the untouched test puzzles the averages of the seeded runs moved by at most 3.2 points, and the order of the models and the ceilings stayed the same (Appendix D.6). The counts were made for rows of three. For rows of ten, the table of sums has about $50^9$ entries, and explaining the difficulty of Arithmetic there by the same mechanism is an extrapolation. We also know that it cannot be the full explanation. When Attribute GNN B is trained only on Arithmetic, it learns the ten-column rule to 98.0% from 1,000 puzzles, without addition facts and without any symmetry of the values (Section 5.7).
