# Chapter 8. Discussion and conclusion

## 8.1 Can the value be predicted?

The thesis asked what a built-in symmetry is worth to a relational model, and whether this can be known before training. The answer to the second question is a qualified yes. **Counting the orbits of a rule gives bounds** on what a symmetry can contribute, and for our models these bounds told us most of what we wanted to know.

*When the rule shares the symmetry*, training data are saved. With little data, sharing weights was worth about 14 points for the components of a layout and for the attributes (Section 6.2), and the shift symmetry was worth 55 points on the midpoint rule (Section 7.4). These gains shrink as the training set grows, so a better measure is how much more data a model needs without the symmetry. This factor was 2 for components, where it is almost true by definition, and between 2 and 3 for attributes. Both had been counted in advance.

*When the rule contradicts the symmetry*, there is a ceiling on accuracy that no amount of data can lift (Wang et al., 2023a, Theorem 4.3). On the sum our models came close to it. With folded values they reached it for the type of the objects and stayed well below it for size and colour (Section 6.7), which shows that a ceiling is a limit and not a forecast.

The same is true on the other side. The count describes an ideal learner that keeps all orbits and all rules apart, and our networks did not always do this. When we added a scaling symmetry to the shift, the count promised a better result, and the first version of the model became worse, because its description of the complete rows had lost the information that separates two rules. Only after we had repaired this did the models follow the predicted order (Section 7.7), and even then the model with the shift symmetry stayed 20 points below the counting learner with 100 puzzles and caught up only with 600. The count predicts what is *possible*. Whether training gets there is another matter.

## 8.2 The right symmetry, not the most symmetry

It would be easy to conclude from Chapter 7 that addition is hard for neural networks because it has no symmetry. This is not the case. The sum has a symmetry that is as large as that of the midpoint, only a different one, and when the model is given this symmetry through addition facts, it learns the sum from 100 puzzles better than it learns the midpoint with the shift symmetry (98.2% against 60.3%).

For the same reason, more symmetry is not always better. The shift symmetry is natural for ordered values, and it lets the model solve Constant, Progression and Distribute Three perfectly on the long rows of I-RAVEN-X. On Arithmetic it turns a slow learner into one that cannot succeed (10.3% instead of 39.6%; Section 7.9). Every built-in symmetry is a bet that *all* rules of the task respect it. If they do, further symmetries help further; if a single rule does not, the model fails on this rule. The advantage of our approach is that the bet can be checked on the data before any training (Section 3.5).

## 8.3 Sharing weights and being exact

A built-in symmetry does two things: it shares weights, and it makes the model exactly invariant. Our experiments with labels separate the two.

- **Within the training distribution, sharing weights is what counts.** A model with labels, which shares its weights but could break the symmetry, does as well as an exact one (within 1.4 points; Section 6.3). The symmetric data teach it the rest.
- **Outside the training distribution, exactness counts.** On a combination of rule and attribute that never occurred in training, the labelled graph network lost 43.6 points of exact accuracy in its single run, and 7.9 points of matched accuracy, while the models with an exact symmetry lost 0.5 to 2.7 points of exact accuracy (Section 6.4). Models that could tell the two complete rows apart learned a shortcut and fell from 97.7% to about 60% when these rows were exchanged (Section 6.5). And treating the summands of a long row alike raised exact accuracy on Arithmetic from 20.9% to 36.0% on the test split (Section 6.6).

On I-RAVEN itself, where training and test puzzles follow the same distribution, exact symmetry adds only about one point to shared weights (1.3 points with 300 puzzles, 0.6 on the test split), which three seeds cannot distinguish from zero.

## 8.4 Did we build in the answer?

We designed our models with full knowledge of how the puzzles are generated. Did we simply build the solution into them? The question has to be asked. Chollet (2019) warns that "unlimited priors allow system developers to 'buy' unbounded performance on any given task" (p. 25), and that a benchmark made by a single program can be reverse-engineered (p. 51). We therefore went through everything that is built into our models and asked whether it is *general*, something that people would bring to any such task, or *specific* to this generator. As a yardstick we use Chollet's list of basic human knowledge, which includes objects, comparisons, and the addition of small numbers (pp. 26, 49).

| Assumption | How it enters the model | General or specific? |
|---|---|---|
| A panel is an unordered collection of objects | Objects are unnamed | General |
| The same rule holds in every row | Rows 1 and 2 are unnamed | General |
| Rules work alike on all attributes | Attributes are unnamed | General |
| Differences between values matter | Values are unnamed, with facts about distances | General |
| Whole numbers can be added | `plus` facts up to 50 (or 1,000) | General for small numbers; beyond what people know by heart for large ones |
| The two parts of a layout follow the same distribution | Components are unnamed | Specific |
| There are five attributes and a fixed set of positions | Form of the facts, outputs of `SlotViT` | Specific |
| The middle columns of a row are interchangeable summands | Column roles | Specific |
| Rules run along rows and never along columns | The rules of every model connect panels within rows | Specific |

Our largest gains come from general assumptions: from giving each attribute its own node (57 points at 300 puzzles), from looking at differences between values (55 points on the midpoint at 100 puzzles), and from addition facts (sum from 4.5% to 98.2%). The specific assumption about components gave 14.2 points at 100 puzzles and nothing with all the data.

One specific assumption, however, is present in *all* our models and in most published ones: **rules run along rows**. A simple test shows how much depends on it. We transpose the matrix of a puzzle (Figure 8.1). We would expect a person to solve it just as well. Our models cannot. The facet model, its version with content gates, and a version that reads rows step by step all fall from **95.8–97.4% to about 45%**. A program that knows RAVEN's rules but looks for them only along rows reaches 47.7%, so this is simply what remains for a solver that reads only rows. The accuracies in this thesis measure how well a model handles puzzles from a known generator, partly because we built in what we knew about it. They say nothing about human intelligence.

![**Figure 8.1.** The puzzle of Figure 2.1 as generated (left) and with its context transposed (right). The missing panel and the candidates stay the same. The rules now run down the columns, and the accuracy of the facet model falls from 97.3% to 45.0%.](../figures/iraven_transposed.png)

## 8.5 What the templates gave us

What did we gain by writing our models as logical templates?

1. **Not a higher accuracy.** A graph neural network in PyTorch with the same design comes within 1.2 points on the test split and is level with 1,000 and 3,000 training puzzles (Section 5.5). The three design choices of Section 3.3 can be made in any framework.
2. **One way to state every symmetry.** In a template, a symmetry of objects, rows, attributes or values is always expressed in the same way, by not naming them, and Theorem 3.1 covers all cases. The same symmetries can be built in PyTorch, but each needs its own construction. In a template, adding or removing one means changing a few rules.
3. **Relations between more than two things.** Facts such as `plus(U, W, V)` can be used directly, while an ordinary graph network needs extra nodes for them. For addition alone, a tensor framework could do the same computation much faster as a convolution. The strength of templates is that they can handle any such relation in the same way, including irregular ones.
4. **Transfer to larger values.** Because the values are unnamed, a model trained on values from 0 to 50 can be applied to values up to 1,000, once the facts for these values are supplied. It then reaches 99.97% (Section 7.9).
5. **Recursive rules.** The table of additions does not have to be written out. Two rules without weights, $u + 0 = u$ and $u + (w + 1) = (u + w) + 1$, derive it from the facts "0 is zero" and "this value follows that one". The results are identical, but building the networks takes 22 times longer.
6. **A high computational cost.** A training run on the full benchmark needs up to 344 GB of memory and 15 to 30 hours on CPUs, compared with a few gigabytes on a single GPU in PyTorch (Section 5.8).

## 8.6 Limitations

- **Some results have a single seed.** The main comparisons use three seeds, but the large ViT models, the Transformer behind the recognizer, the comparison of shared and separate weights per value (Section 6.2), all models except the facet model and GNN B on the unseen combination (Section 6.4), the test on transposed puzzles, the models with a wrong symmetry (Section 6.7), and the runs of Chapter 7 with 6,000 puzzles do not. Our main conclusions rest on effects of 13 points or more and not on differences of one point.
- **Three comparisons are missing.** Each would settle a question that we had to leave open. A per-attribute MLP trained on 300 puzzles would show how much of the advantage with little data needs a graph, and how much comes from splitting objects into attributes (Section 5.4). The facet model with attribute labels, trained without the unseen combination, would test exact symmetry inside a single architecture (Section 6.4). Attribute GNN A on the long rows, without the regularisation tuned on I-RAVEN, would show how much of its lead is due to the shortcut (Section 6.5).
- **Addition facts have their limits.** With `plus` facts the model learns when to use a known operation (Section 7.6), and the way the facts are used gives a strong hint about which rows follow Arithmetic (Section 7.9). The number of facts grows with the square of the range of values, and so does the memory. The model has been tested only on puzzles with one object per panel.
- **The counts were made for rows of three.** Using them to explain why Arithmetic is hard in rows of ten is an extrapolation. It cannot be the whole explanation, because Attribute GNN B learns ten-column addition to 98.0% when it is trained on this rule alone, without any symmetry of the values (Section 5.7). We also do not rank our models against the PyTorch models on these puzzles, because their training differed.
- **The comparison from images is not perfectly matched.** The recognizer is trained on labels for every object, sees images at twice the resolution of the ViT, and is told the layout. It is trained separately from the solver, and the present facet model does not allow joint training (Section 5.3). All models assume a known list of attributes.
- **Rows of other lengths.** The facet model does not work on rows of a length that it was not trained on (Appendix E.1). A version without any averaging, which passes information only from one panel to the next, does transfer from rows of 3 to rows of 20. It solves all puzzles if the rules are written in, and 88.1 ± 1.7% if they are learned (Appendix E.3).
- **The unseen puzzles were used during development.** This holds for all results outside the main comparison. We therefore scored the final models once on untouched test puzzles. All findings were confirmed, although some numbers became smaller. Exact Arithmetic with column roles, for instance, fell from 39.6% to 36.0% (Appendix D.6).

## 8.7 Future work

1. **Learning a sum with the shift symmetry.** Proposition 5 shows that a model can solve sums from differences alone if it compares values across rows. A template with such comparisons, but without the formula written into it, would show whether a network can find this solution by itself.
2. **Letting the model find the direction of the rules.** The rules could speak about *lines*, which can be rows or columns, and the model would have to discover the direction in each puzzle. This would measure what the assumption of Section 8.4 is worth.
3. **Training perception and reasoning together.** This needs a different normalisation inside the facet model, so that uncertain predictions of the recognizer can be passed on (Section 5.3).
4. **Positions and numbers of objects as unnamed values.** The remaining errors on I-RAVEN come from the grids (Section 5.6). The 22 positions could be treated like the values in Chapter 7, connected by facts about which places are next to each other.
5. **Rows of any length in the full model.** The step-by-step version of Appendix E.3 could be combined with the facet model for several objects, and trained on two short row lengths.
6. **Learning the background facts.** We supplied the facts about distances and sums. Finding such definitions from examples is an open problem of inductive logic programming.

## 8.8 Conclusion

What is a built-in symmetry worth? It is worth, at most, the cases that it makes one. If a rule respects the symmetry, one example speaks for a whole group of cases, and a model can save training data up to the size of these groups. If the rule does not respect it, the same grouping sets a ceiling on accuracy that no training can lift. Both effects can be counted before training, and in our experiments the counts held: without a symmetry the networks needed two to three times more data, as predicted, and none rose above its ceiling by more than the sampling error. But a count is a promise of what is possible, not of what will happen. One of our predictions failed because the model could not tell two rules apart, and it came true only after we had understood why.

Most of the benefit within the training distribution comes from sharing weights. Exact symmetry shows its value where the training data stop: on a rule and an attribute that were never seen together, and on an order of rows that the generator never produces. There, a model that merely scores well can turn out to have learned something else.

In a logical template, building in such knowledge comes down to three choices: which things are named, which are left unnamed, and which facts are supplied. The facet model, designed in this way, solves 97% of the I-RAVEN test puzzles, from labels and from images, and needs only 300 training puzzles per layout to solve 90%, where a Vision Transformer six times its size hardly gets beyond guessing. A graph network in PyTorch with the same design comes close to it, so what matters is the design and not the framework. With unnamed values and supplied addition facts, the model also solves the long rows of I-RAVEN-X and carries over to values twenty times larger than those in training. And when we transpose the puzzles, its accuracy falls by half, because we never told it that rules might run down the columns. What a model can do depends on what we build into it, and it is worth knowing beforehand what that will gain and what it will cost.
