# Abstract and Chapter 1

## Abstract

Raven's Progressive Matrices are a classic format of IQ tests, in which a matrix of panels has to be completed by inferring the rules that govern its rows. Neural networks can learn procedurally generated versions of this test directly from images, but only from a large number of examples. The sample complexity can be reduced considerably if part of the structure of the task is built into the model. This thesis studies one kind of built-in structure, symmetry, and asks two questions. What is a built-in symmetry worth to a relational model, and can its value be predicted before training?

Our models are lifted relational neural networks, which generalise graph neural networks, implemented in PyNeuraLogic. Each model is a template of weighted logical rules, which is grounded into a separate computation graph for every puzzle. Symmetries arise in a uniform way: the model is equivariant, for every setting of its weights, to any permutation of constants that the rules do not name and that preserves the background facts. Based on this principle we construct the *facet model*, which represents every attribute of every object by its own node and generates the missing panel without access to the answer candidates. On the I-RAVEN benchmark it solves 97% of the test puzzles, both from symbolic labels and end to end behind a separately trained object recognizer, compared with 93% for a Vision Transformer with six times as many parameters. The difference is largest when data are scarce. With 300 training puzzles per layout, the facet model already solves 90% of unseen puzzles, whereas the Vision Transformer remains close to chance. A graph neural network with the same design performs similarly, so the advantage is a property of the design and not of the framework.

To predict the value of a symmetry, we count the *orbits* into which it partitions the instances of a rule. If the rule respects the symmetry, the count predicts how much training data is saved. If it does not, the count yields an upper bound on accuracy. We test both predictions on two rules that differ only in this respect, the sum and the midpoint of two numbers. After 600 training puzzles, the same model solves 91% of the midpoint instances but only 6% of the sums, below the predicted ceiling of 7.9%. On the benchmark, removing the symmetry between attributes increases the required training data by the predicted factor of two to three. An orbit count states what a symmetry makes possible, not what training achieves, and one of our models attained its predicted accuracy only after its architecture had been corrected. When addition is supplied as background knowledge, the ceiling on the sum disappears, and the facet model solves puzzles with rows of ten panels and generalises zero-shot to values twenty times larger than those seen in training. In this setting the model learns when to apply addition, not addition itself.

**Keywords:** Raven's Progressive Matrices, abstract visual reasoning, symmetry, equivariance, inductive bias,
orbit counting, sample efficiency, background knowledge, lifted relational neural networks, PyNeuraLogic

---

## Chapter 1. Introduction

### 1.1 Motivation

Raven's Progressive Matrices are a classic format of IQ tests (Chollet, 2019) and a non-verbal test of abstract reasoning. Each item is a $3 \times 3$ matrix of panels whose last panel is missing. Along every row, the attributes of the depicted figures follow hidden rules: a shape stays constant, a size progresses in equal steps, numbers add up, or the same three values occur in a different order. The test-taker infers the rules from the two complete rows, applies them to the third, and selects the missing panel from eight candidates. The test was introduced by Raven (1938), and the classical analysis of its rules is due to Carpenter et al. (1990).

Procedurally generated versions of the test serve as benchmarks for abstract visual reasoning. The first large datasets were PGM (Barrett et al., 2018) and RAVEN (Zhang et al., 2019a). A RAVEN puzzle is sampled by choosing one of seven spatial layouts and assigning one of four rules to each attribute of the objects (type, size, colour, number and position). Two successors of RAVEN form the experimental setting of this thesis. I-RAVEN (Hu et al., 2021) corrects a severe bias in RAVEN's answer candidates, and I-RAVEN-X (Hersche et al., 2024a) extends the puzzles to rows of up to ten panels and to attributes with up to 1,000 values instead of ten.

Early neural solvers cast the task as classification: given the eight context panels and the eight candidates, they predict the index of the correct candidate (Barrett et al., 2018; Zhuo and Kankanhalli, 2020). Two observations about such black-box models motivate this work.

1. **High accuracy does not imply reasoning.** RAVEN generates each distractor by modifying one attribute of the correct answer. The answer is therefore the candidate that shares the most attribute values with the others, and it can be identified without the context (Hu et al., 2021). In our own check, a classifier restricted to the eight candidates reaches 90–100% on RAVEN and chance level (12.5%) on I-RAVEN. This is an instance of shortcut learning (Geirhos et al., 2020), in which a model exploits a regularity of the generator instead of the rules.
2. **General-purpose models need many examples.** We trained a Vision Transformer (ViT) on I-RAVEN to predict a representation of the missing panel from the eight context images. It solves 16% of unseen puzzles with 300 training puzzles per layout, 19% with 1,000, 46% with 3,000, and 93% only with the full 6,000. The data are not the limitation. Our structured *facet model* (Chapter 4) reaches 90% from the same 300 puzzles per layout, both from symbolic labels and end to end, behind a recognizer trained on the same puzzles.

The second observation is not a criticism of Transformers. General-purpose architectures deliberately encode few assumptions about the task, and they pay for this generality in sample complexity. Expressivity is not the bottleneck: on a compact domain, both multilayer perceptrons (MLPs) and Transformers with positional embeddings are universal approximators (Bronstein et al., 2021; Yun et al., 2020). Learning an arbitrary Lipschitz function of $d$ variables to accuracy $\varepsilon$, however, requires on the order of $\varepsilon^{-d}$ samples, the curse of dimensionality (Bronstein et al., 2021, Section 2.2). Fewer samples suffice only if the hypothesis class is restricted, and symmetry is one such restriction. Self-attention is itself permutation equivariant, but with respect to its input tokens, which in a ViT are image patches. This symmetry carries no information about rows, objects or attributes, and positional embeddings break it.

The gap between 16% and 90% thus measures what task-specific structure is worth when data are scarce. The question is which structural assumptions close it, and what each of them costs when the task violates it.

Chollet (2019) makes a related point about evaluation. Accuracy on a fixed test set conflates learning efficiency with prior knowledge and with the amount of training data, so a meaningful comparison has to account for all three. Throughout this thesis we therefore state the priors built into every model and report accuracy as a function of the training set size.

How much structure a model should contain is a long-standing debate. One position holds that general methods, combined with data and computation, ultimately prevail (Sutton, 2019). The other holds that learning from limited data requires an explicit representation of entities and relations (Lake et al., 2017; Marcus, 2018; Battaglia et al., 2018). Geometric deep learning formalises structural assumptions as *symmetries*, groups of input transformations under which the target function is invariant or equivariant (Bronstein et al., 2021). Theory supports their use. A symmetry shared by the target function reduces the generalisation error (Elesedy and Zaidi, 2021), and in some settings it is equivalent to multiplying the sample size by the order of the group (Sokolić et al., 2017; Bietti et al., 2021; Tahmasebi and Jegelka, 2023).

In practice, however, such priors are usually chosen heuristically and judged post hoc by test accuracy. This leaves two questions open. How many training examples did a symmetry replace? And what would it have cost, had the task violated it? A single score on a single benchmark answers neither, nor does it distinguish a general principle from a trick that happens to fit one generator.

### 1.2 The question and the approach

This thesis asks one question: **what is a built-in symmetry worth to a relational neural model, and can its benefit or its cost be predicted before training?**

A small example illustrates both sides. Suppose that a model has learned to complete the row 3, 4 with 5, because sizes increase by one. If it operates only on the *differences* between values, it also completes 13, 14 with 15, without any further training: one example covers every row with the same step. Now suppose that the rule is addition, so that 3, 4 is completed with 7. The same model completes 13, 14 with 17, since it again adds three to the last value, whereas the correct answer is 27. The assumption that saved data on the first rule makes the second rule impossible to learn. In terms of learning theory, this is the trade-off between estimation and approximation error. A built-in symmetry restricts the hypothesis class and thereby reduces the estimation error, but if the rule violates the symmetry, it introduces an approximation error that no amount of data can remove. Our aim is to compute both effects in advance. Figure 1.1 shows the two cases.

![**Figure 1.1.** One assumption, two rules. The model operates only on differences between values. If the size grows by one, the single example 3, 4, 5 also covers the row 13, 14. If the third number is the sum of the first two, the same assumption leads to 17 instead of 27, and further examples do not help.](../figures/one_assumption.png)

Procedural puzzles are well suited to this question, because their generative process is fully known and every symmetry can be verified on the data. Four examples recur throughout the thesis:

- exchanging the two complete rows leaves the answer unchanged;
- in layouts with two components, such as a left and a right figure, the components can be exchanged;
- in I-RAVEN-X, size and colour follow the same distribution, so their roles can be exchanged;
- shifting all values by a constant preserves three of the four rules but violates Arithmetic, as in the example above.

A built-in symmetry can thus relate to the data in three ways. It may hold in the data distribution, it may map puzzles outside the support of the generator, or it may contradict the labels. Wang et al. (2023a) call these cases *correct*, *extrinsic* and *incorrect* equivariance.

Our models are lifted relational neural networks (Šourek et al., 2018; Šourek et al., 2021), implemented in PyNeuraLogic. Such a model is specified by a *template*, a set of first-order logic rules with learnable weights. A puzzle is described by a set of facts, for example which object belongs to which panel. Grounding the template on these facts yields a computation graph for this puzzle. Its size depends on the number of objects, and its parameters are shared across all puzzles.

The inductive bias of a template results from three design choices, which Section 3.3 states formally:

1. **Named entities (structure).** The template determines which entities are represented by nodes of their own. Instead of encoding an object as a single vector that entangles its shape, size and colour, our solver assigns a node to every *pair* of an object and an attribute, so that rules on different attributes do not interfere.
2. **Unnamed constants (symmetry).** A rule can refer to a particular constant, such as row 1, or quantify over all rows with a variable. In the second case the rows share their weights, and permuting them cannot change the output. The same applies to components, attributes, objects, and even the attribute values themselves.
3. **Background facts (knowledge).** If the values 0 to 50 are unnamed and unrelated, the model has no notion of order, and 5 is no closer to 4 than to 40. Background facts supply such relations. Facts about offsets ($5 = 3 + 2$) make differences available, and facts about sums ($3 + 4 = 7$) supply addition itself. Every added relation contributes knowledge and at the same time restricts the symmetry, because fewer permutations preserve all the facts.

The experimental chapters examine these choices in turn: Chapter 5 the structure, Chapter 6 the symmetries, and Chapter 7 the background knowledge about values. Graph neural networks (GNNs) express the same choices through nodes, edges and node features. We therefore also implement a matching GNN in PyTorch, to verify that our findings are properties of the design and not of the framework.

Our predictions rest on counting orbits. A symmetry group partitions all possible instances of a rule into *orbits*, and an equivariant model has to treat the members of an orbit consistently. If the rule respects the symmetry, one training example determines a whole orbit, and the number of orbits measures how much remains to be learned. If it does not, the model can be correct on only a part of each orbit, which gives an upper bound on its accuracy. For rules on small integers, both quantities can be counted exactly before training.

### 1.3 Contributions

- **A uniform criterion for built-in symmetries, and a solver based on it.** Chapter 3 shows that a template is invariant under every renaming of constants that its rules do not mention, provided that the renaming preserves the facts. This single criterion covers all symmetries in the thesis and can be verified on randomly initialised weights. Chapter 4 applies it to construct the *facet model*, which generates a representation of the missing panel and consults the candidates only at evaluation time. On the 14,000 test puzzles of I-RAVEN it reaches 97.0 ± 0.3% from symbolic labels and 96.8 ± 0.3% end to end, against 93.1% for a ViT with 6.3 times as many parameters. Since our recognizer is trained with object-level supervision that the ViT does not receive, we also train a plain Transformer on the output of the same recognizer. With 300 puzzles per layout it reaches 18.9%, compared with 89.8% for our model.
- **A method for pricing a symmetry before training.** Chapter 3 derives the expected coverage of a rule's orbits for a finite number of training examples and combines it with a known lower bound on the error of incorrect equivariance (Wang et al., 2023a, Theorem 4.3). Together they predict both the data that a symmetry saves and the accuracy ceiling that it imposes. The chapter also states the conditions under which a network can be expected to follow these predictions.
- **Controlled tests of the predictions.** Chapter 7 compares two rules, *sum* and *midpoint*, that agree in all relevant respects except one: only midpoint is preserved when all values are shifted by a constant. With this symmetry built in, a few hundred puzzles suffice to learn midpoint, while sum remains below its predicted ceiling of 7.9%. Without it, the two rules are about equally hard. Not every prediction held at first. A stronger symmetry should have made midpoint easier still, but in our first implementation it made it harder, and the analysis of this failure shows what an orbit count can and cannot promise. Chapter 6 tests the symmetries of the benchmarks themselves. It measures how much additional data a model needs without them, demonstrates how a model with too little symmetry learns a shortcut, and shows when an incorrect symmetry is harmless.
- **Integration of background knowledge into the main model.** Section 7.9 transfers the lessons of Chapter 7 to the facet model, on I-RAVEN-X puzzles with rows of ten. With unnamed values, the model solves three of the four rules perfectly and fails on Arithmetic. With addition facts supplied, it solves all four and generalises zero-shot from values up to 50 to values up to 1,000. Section 7.10 adds a small recursive model that is trained on rows of three and solves 88.1 ± 1.7% of the puzzles with rows of twenty.

### 1.4 Scope

Five remarks delimit our claims.

- **The aim is not the highest score.** We measure what individual symmetries contribute under controlled conditions.
- **The framework confers no advantage in accuracy.** Our symmetric GNN in PyTorch reaches 95.8 ± 1.1% on the I-RAVEN test split, against 97.0 ± 0.3% for the facet model, and the two are on a par at 1,000 and 3,000 training puzzles. What templates offer is a concise and uniform way to specify structure, symmetry and background knowledge.
- **We make no claims about human intelligence.** Procedural puzzles come from a single generator with a fixed set of attributes and with rules that act only along rows. When we transpose the matrix, so that the rules act along columns, the accuracy of every facet model drops from about 97% to 45% (Section 8.4), although this should make little difference to a person. Chapter 8 separates general priors from those that are specific to this generator.
- **Supervision differs between models.** Our recognizer is trained on object annotations, whereas the ViT is trained only on the representation of the missing panel. All tables state the input of each model, and Section 5.4 quantifies the effect of this difference. The ViT is nevertheless a strong baseline: specialised architectures for this task, retrained by Małkiński and Mańdziuk (2025a) with the same amount of data, reach 83.4–90.9%.
- **Most results are averaged over three random seeds.** Some runs, among them the large ViT baselines and several control experiments, have a single seed; Section 8.6 lists them.

### 1.5 Fulfilment of the thesis assignment

The assignment, *Solving IQ tests with Graph Neural Networks*, starts from the observation that black-box models often rely on statistical correlations instead of logical inference. It asks for structured neural architectures that reflect the logic of the task. Its five points are addressed as follows.

1. **Review of IQ tests and abstract visual reasoning, with a focus on Raven's Progressive Matrices.** Section 2.1 compares the main types of tests, from odd-one-out problems to ARC. It then describes Raven's matrices and their procedurally generated versions RAVEN, I-RAVEN and I-RAVEN-X, on which all experiments are based.
2. **Survey of existing methods.** Section 2.5 reviews end-to-end classifiers, object-centric solvers, neuro-symbolic solvers such as PrAE, NVSA and ARLC, and published results of large language models, among them those of Tehlár (2025), a source named in the assignment.
3. **Principles of graph and relational neural networks.** Sections 2.2 and 2.3 introduce both classes of networks. Chapter 3 analyses how structure, symmetry and background knowledge enter a relational model as inductive priors.
4. **A new architecture.** Chapter 4 combines a vision backbone, the recognizer `SlotViT`, with the facet model, in which every attribute of every object has a node of its own. The rules of the template express how objects form panels and rows, and the constants that the rules leave unnamed determine the symmetries. The two parts are trained separately.
5. **Evaluation of accuracy and structural generalisation.** Chapter 5 compares the model with MLPs, other GNNs, Vision Transformers and published solvers, in accuracy and in sample efficiency. Structural generalisation is tested on an unseen combination of rule and attribute and on an unseen layout (Section 6.4), on exchanged rows (Section 6.5), on larger values (Section 7.9), on unseen row lengths (Section 7.10 and Appendix E) and on transposed puzzles (Section 8.4). The last two mark the limits of the main model; a separate recursive model overcomes the first of them.

The facet model is a lifted relational neural network. This class generalises graph neural networks (Section 2.3), and a GNN in PyTorch with the same design performs similarly (Section 5.5), so the findings are not tied to one of the two. Beyond the assignment, Chapters 6 and 7 measure what individual symmetries and background facts contribute, and compare the results with predictions made before training.

### 1.6 Outline

Chapter 2 introduces the benchmarks, graph and lifted relational neural networks, the theory of symmetry in learning, and related solvers. Chapter 3 develops the theory: how a symmetry enters a template, how it can be removed, and how its value can be counted in advance. Chapter 4 defines the task, the data, the object recognizer, the facet model and the baselines. Chapter 5 evaluates the solvers on both benchmarks and measures their sample efficiency. Chapter 6 isolates individual symmetries through ablations and tests a deliberately incorrect one. Chapter 7 compares the rules sum and midpoint, orders several numerical priors by their strength, transfers the result to the main model, and examines longer rows. Chapter 8 discusses the findings, the origin of the built-in priors, and the limitations.

The appendices cover practical pitfalls of PyNeuraLogic (A), data checks (B), the printed templates (C), complete result tables (D), the transfer to other row lengths (E), instructions for reproduction (F), technical details omitted from the main text (G), and a new dataset whose rules act in several directions, with first results (H).

### 1.7 Terminology

The following terms recur in every chapter.

| Term | Meaning | Defined in |
|---|---|---|
| Layout | One of the seven spatial configurations of objects in I-RAVEN | Section 2.1 |
| Matched accuracy | Share of puzzles whose generated panel is nearest to the correct candidate (chance level 12.5%) | Section 4.1 |
| Exact accuracy | Share of puzzles whose generated panel, once decoded, equals the correct answer in every attribute | Section 4.1 |
| Facet model | Our main solver, a graph model with one node per object and attribute | Section 4.4 |
| Attribute GNN A and B | PyTorch counterparts on the same kind of graph; A uses absolute node labels (row, component, attribute), B only relative ones | Section 4.6 |
| Object GNN | A GNN with one node per object | Section 4.6 |
| `SlotViT` | The recognizer that maps a panel image to a list of objects | Section 4.3 |
| Column roles | A variant of the facet model that is invariant to permutations of the middle columns of a long row | Section 6.6 |
| Value-axis model | A small test model in which the attribute values are unnamed constants | Section 4.5 |
| `plus` facts | Ground facts for addition, such as $3 + 4 = 7$, supplied as background knowledge | Section 3.3 |
