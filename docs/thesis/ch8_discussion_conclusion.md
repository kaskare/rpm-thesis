# Chapter 8. Discussion and conclusion

## 8.1 Can the value be predicted?

This thesis asked what a built-in symmetry is worth to a relational model, and whether its value can be determined before training. The answer to the second question is a qualified yes. **Counting the orbits of a rule yields bounds** on what a symmetry can contribute, and for our models these bounds were informative.

*If the rule shares the symmetry*, training data are saved. In the low-data regime, weight sharing was worth about 14 points for the components of a layout and for the attributes (Section 6.2), and the shift symmetry was worth 55 points on the midpoint rule (Section 7.4). Since these gains decrease as the training set grows, the additional data that a model requires without the symmetry are a better measure. This factor was 2 for components, where it is almost tautological, and between 2 and 3 for attributes. Both values had been predicted.

*If the rule contradicts the symmetry*, accuracy is bounded by a ceiling that no amount of data can raise (Wang et al., 2023a, Theorem 4.3). On the sum, our models came close to it (Section 7.4). In another experiment, they remained 6 to 15 points below it (Appendix G.4). A ceiling is a limit and not a forecast.

The same qualification applies to the savings. The count describes an ideal learner that keeps all orbits and all rules separable, and our networks did not always do so. When we added a scaling symmetry to the shift, the count predicted an improvement, but the first implementation became worse, because its representation of the complete rows had lost the information that distinguishes two rules. After this had been corrected, the models followed the predicted order (Section 7.7), and even then the shift-equivariant model remained 20 points below the counting learner at 100 puzzles and approached it only at 600. An orbit count predicts what is *possible*. Whether training attains it is a separate question.

## 8.2 The right symmetry, not the most symmetry

Chapter 7 might suggest that addition is hard for neural networks because it has no symmetry. This is not the case. The symmetry group of the sum is as large as that of the midpoint; it is only a different group. Its shifts move one operand together with the result and are not permutations of the values, so they cannot be obtained by leaving constants unnamed. When the model is given addition facts instead, which treat all pairs of operands alike, it learns the sum from 100 puzzles more accurately than it learns the midpoint with the shift symmetry (98.2% against 60.3%).

For the same reason, more symmetry is not always better. Shift equivariance is a natural prior for ordered values, and it allows the model to solve Constant, Progression and Distribute Three perfectly on the long rows of I-RAVEN-X. On Arithmetic, however, it turns a slow learner into one that cannot succeed (10.3% instead of 39.6%; Section 7.9). Every built-in symmetry is a bet that *all* rules of the task respect it. If they do, additional symmetries help further; if a single rule does not, the model fails on that rule. The advantage of our approach is that this bet can be checked on the data before training (Section 3.5).

## 8.3 Sharing weights and being exact

A built-in symmetry has two effects: it shares weights, and it makes the model exactly equivariant. Our ablations with labels separate them.

- **In distribution, weight sharing is what matters.** A labelled model, which shares its weights but could break the symmetry, performs as well as an equivariant one (within 1.4 points; Section 6.3), because it learns the symmetry from symmetric data.
- **Out of distribution, exactness matters.** On a held-out combination of rule and attribute, the labelled versions of the facet model and the GNN lost 27 and 51 points of exact accuracy, while the equivariant versions lost 0.5 and 2.7 points (Section 6.4). Models that could distinguish the two complete rows learned a shortcut and dropped from 97.7% to about 60% when these rows were exchanged (Section 6.5). And invariance to the order of the summands raised exact accuracy on Arithmetic from 20.9% to 36.0% on the test split (Section 6.6).

On I-RAVEN itself, where training and test puzzles follow the same distribution, exact symmetry adds only about one point to shared weights (1.3 points with 300 puzzles, 0.6 on the test split), a difference that three seeds cannot distinguish from zero.

## 8.4 Did we build in the answer?

Our models were designed with full knowledge of the puzzle generators, which raises the question of whether we simply built the solution into them. Chollet (2019) warns that "unlimited priors allow system developers to 'buy' unbounded performance on any given task" (p. 25), and that a benchmark produced by a single program can be reverse-engineered (p. 51). We therefore examined every built-in assumption and classified it as *general*, if people would bring it to any such task, or as *specific* to this generator. As a reference we use Chollet's list of core human knowledge, which includes objects, comparisons, and the addition of small numbers (pp. 26, 49).

| Assumption | Implementation | Classification |
|---|---|---|
| A panel is an unordered set of objects | Objects are unnamed | General |
| The same rule holds in every row | Rows 1 and 2 are unnamed | General |
| Rules apply to all attributes in the same way | Attributes are unnamed | General |
| Differences between values are meaningful | Values are unnamed and related by offset facts | General |
| Integers can be added | `plus` facts up to 50 (or 1,000) | General for small integers; for large ones it exceeds what people retrieve from memory |
| The components of a layout follow the same distribution | Components are unnamed | Specific |
| There are five attributes and a fixed set of positions | Schema of the facts, outputs of `SlotViT` | Specific |
| The middle columns of a row are interchangeable operands | Column roles | Specific |
| Rules act along rows and never along columns | The rules of every model connect panels within rows | Specific |

The largest gains result from general assumptions: from a graph of attributes instead of objects (57 points at 300 puzzles, only part of which is due to the factorisation itself; Section 5.4), from relative values (55 points on the midpoint at 100 puzzles), and from addition facts (sum from 4.5% to 98.2%). The specific assumption about components contributed 14.2 points at 100 puzzles and nothing on the full training set.

One specific assumption, however, is common to *all* our models and to most published ones: **rules act along rows**. A simple test reveals its importance. When the matrix of a puzzle is transposed (Figure 8.1), we would expect a person to solve it equally well. Our models cannot. The facet model, its version with content-based gates, and a version that processes rows recurrently all drop from **95.8–97.4% to about 45%**. A program that knows RAVEN's rules but searches for them only along rows reaches a similar 47.7%. This is not a limit for every solver restricted to rows: one that uses generic relations between the panels of a row still reaches 72.5%, since a Constant attribute, for example, becomes three identical rows when transposed. The accuracies in this thesis therefore measure competence on puzzles from a known generator, which is partly due to assumptions that match it. They do not support conclusions about human intelligence.

![**Figure 8.1.** The puzzle of Figure 2.2 as generated (left) and with its context transposed (right). The missing panel and the candidates stay the same. The rules now run down the columns, and the accuracy of the facet model falls from 97.3% to 45.0%.](../figures/iraven_transposed.png)

## 8.5 What the templates gave us

Formulating the models as logical templates had the following consequences.

1. **No gain in accuracy.** A GNN in PyTorch with the same design is within 1.2 points on the test split and on a par at 1,000 and 3,000 training puzzles (Section 5.5). The three design choices of Section 3.3 can be implemented in any framework.
2. **A uniform specification of symmetries.** In a template, symmetries of objects, rows, attributes and values are all expressed in the same way, by leaving the constants unnamed, and Theorem 3.1 covers every case. The same symmetries can be implemented in PyTorch, but each requires its own construction. In a template, adding or removing one amounts to changing a few rules.
3. **Relations of higher arity.** Facts such as `plus(U, W, V)` can be used directly, whereas a standard GNN needs auxiliary nodes. For addition alone, a tensor framework could perform the same computation much faster as a convolution. The strength of templates is that they treat arbitrary relations uniformly, including irregular ones.
4. **Transfer to larger values.** Because the values are unnamed, a model trained on values from 0 to 50 can be applied to values up to 1,000 once the corresponding facts are supplied, where it reaches 99.97% (Section 7.9).
5. **Recursive rules.** The addition table need not be enumerated. Two rules without weights, $u + 0 = u$ and $u + (w + 1) = (u + w) + 1$, derive it from a zero and a successor relation. The predictions are identical, but grounding takes 22 times longer. Recursion along a row also allows a model to be trained on rows of three and applied to rows of twenty (Section 7.10).
6. **A high computational cost.** A training run on the full benchmark requires up to 344 GB of memory and 15 to 30 hours on CPUs, compared with a few gigabytes on a single GPU in PyTorch (Section 5.8).

## 8.6 Limitations

- **Single-seed results.** The main comparisons use three seeds. The following results do not: the large ViT models, the Transformer behind the recognizer, the ablation of weight sharing across values (Section 6.2), the Object GNN, the MLP and the ViT on the held-out combination (Section 6.4), the test on transposed puzzles, the models with an incorrect symmetry (Section 6.7 and Appendix G.4), and the runs of Chapter 7 with 6,000 puzzles. Our main conclusions rest on effects of 13 points or more and not on differences of one point.
- **An open comparison.** In the low-data regime, we could not separate the contribution of the graph from that of sharing weights across layouts, components and attributes (Section 5.4).
- **Scope of the addition facts.** With `plus` facts, the model learns when to apply a given operation (Section 7.6), and the construction provides a strong cue about which rows follow Arithmetic (Section 7.9). The number of facts, and thus the memory requirement, grows quadratically with the range of values. The model has been tested only on puzzles with a single object per panel.
- **Counts for rows of three.** Applying them to the difficulty of Arithmetic in rows of ten is an extrapolation. It cannot be the complete explanation, because Attribute GNN B learns ten-column addition to 98.0% when trained on this rule alone, without any symmetry of the values (Section 5.7). We also do not rank our models against the PyTorch models on these puzzles, because the training schedules differ.
- **The comparison on images is not fully balanced.** The recognizer is trained with annotations for every object, operates at twice the resolution of the ViT, and receives the layout as an input. It is trained separately from the solver, and the current facet model does not support joint training (Section 5.3). All models assume a known set of attributes.
- **Row lengths.** The facet model does not generalise to row lengths that were not seen in training (Appendix E.1). The recursive models of Section 7.10 do, but they are limited to puzzles with a single object, and part of their structure is written by hand.
- **Use of the unseen puzzles during development.** This concerns all results outside the main comparison. We therefore evaluated the final models once on held-out test puzzles, except those trained without the combination of Section 6.4 and the recursive models of Section 7.10. The findings were confirmed, although some values decreased. Exact accuracy on Arithmetic with column roles, for instance, changed from 39.6% to 36.0% (Appendix D.6).

## 8.7 Future work

1. **Learning a sum under shift equivariance.** Proposition 5 shows that sums can be solved from differences alone if values are compared across rows. A template that permits such comparisons, without the formula being written into it, would show whether a network can discover this solution.
2. **Inferring the direction of the rules.** The rules could quantify over *lines*, which may be rows or columns, so that the direction has to be inferred for every puzzle. This would measure the value of the assumption examined in Section 8.4. The dataset described in Appendix H, whose rules act in several directions, could serve as a test. First results with other models are given there.
3. **Joint training of perception and reasoning.** This requires a different normalisation in the facet model, so that uncertain predictions of the recognizer can be propagated (Section 5.3).
4. **Positions and object counts as unnamed values.** The remaining errors on I-RAVEN are concentrated in the grids (Section 5.6). The 22 positions could be treated like the values in Chapter 7, related by adjacency facts.
5. **Arbitrary row lengths in the full model.** The recursive model of Section 7.10 could be combined with the facet model for several objects and trained on two short row lengths.
6. **Learning the background facts.** We supplied the facts about offsets and sums. Inducing such definitions from examples is an open problem of inductive logic programming.

## 8.8 Conclusion

What is a built-in symmetry worth? It is worth, at most, the cases that it makes one. If a rule respects the symmetry, a single example determines a whole orbit, and a model can save training data up to the size of these orbits. If the rule does not respect it, the same orbits impose a ceiling on accuracy that no training can overcome. Both effects can be counted before training, and in our experiments the counts held: without a symmetry, the networks required two to three times more data, as predicted, and none exceeded its ceiling by more than the sampling error. But a count is a promise of what is possible, not of what will happen. One of our predictions failed because the model could not distinguish two rules, and it came true only after we had understood why.

In distribution, most of the benefit is due to weight sharing. Exact symmetry shows its value where the training data end: on combinations of rule and attribute that never occur together, and on row orders that the generator never produces. There, a model with excellent accuracy can turn out to have learned something else.

In a logical template, building in such knowledge reduces to three choices: which entities are named, which constants are left unnamed, and which facts are supplied. The facet model, designed in this way, solves 97% of the I-RAVEN test puzzles, both from labels and end to end, and needs only 300 training puzzles per layout to solve 90%, where a Vision Transformer six times its size remains close to chance. A GNN in PyTorch with the same design performs similarly, so what matters is the design and not the framework. With unnamed values and supplied addition facts, the model also solves the long rows of I-RAVEN-X and generalises to values twenty times larger than those seen in training. And when the puzzles are transposed, its accuracy falls by half, because nothing in its design allows for rules that act along columns. What a model can do depends on what we build into it, and it is worth knowing beforehand what that will gain and what it will cost.
