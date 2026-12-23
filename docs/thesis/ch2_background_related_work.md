# Chapter 2. Background and related work

This chapter reviews tests of abstract reasoning and introduces the benchmarks (Section 2.1), the two classes of networks used in this thesis (Sections 2.2 and 2.3), and the theory of symmetry in learning (Section 2.4). It then reviews related solvers (Section 2.5) and positions our work among them (Section 2.6).

## 2.1 The puzzles

**Intelligence tests and abstract visual reasoning.** Intelligence tests measure broad cognitive abilities instead of the skill in one particular task (Chollet, 2019), and a single IQ test for people combines several types of problems (Małkiński and Mańdziuk, 2023). Computer models have been built for such problems since the 1960s; Hernández-Orallo et al. (2016) compare about thirty of them. Problems in which an abstract rule has to be found in images are studied under the name *abstract visual reasoning*. Raven's matrices are one of several such tests:

| Test | Task | Answer |
|---|---|---|
| Raven's matrices (Raven, 1938) | Complete a matrix of panels according to the rules of its rows | Chosen among candidates |
| Odd one out (Małkiński and Mańdziuk, 2023) | Find the panel that breaks a pattern shared by all others | Chosen among the panels |
| Visual analogies (Hill et al., 2019) | Recognise a relation in one set of panels and apply it to another | Chosen among candidates |
| Bongard problems (Nie et al., 2020) | Find the rule that separates six images from six others | The rule, or the side of a new image |
| Synthetic visual reasoning test (Fleuret et al., 2011) | Learn a category that is defined by the spatial arrangement of shapes | The category of a new image |
| ARC (Chollet, 2019) | Infer a transformation from about three pairs of input and output grids | The complete output grid |

The tests differ in where their difficulty lies. Generated versions of Raven's matrices contain thousands of puzzles that follow a few recurring rules. In ARC, every task is unique, so a solver has to find a new rule from a few demonstrations. For several years, machines remained far below people on this test. When its successor ARC-AGI-2 appeared in 2025, every task had been solved by at least two human testers, whereas the best model in the report reached 3.0% (Chollet et al., 2025). Large pre-trained models have since closed most of this gap. In December 2026, the best model on the official leaderboard reaches 95.8% (ARC Prize Foundation, 2026). Such a score does not show how much prior knowledge and training data were needed to attain it. This relation is what the thesis studies, on a much smaller scale.

This thesis concentrates on Raven's matrices, as its assignment specifies. They also suit our question better than the other tests. The rules of the generated versions are few and known exactly, so every symmetry can be verified on the data, and its value can be counted before training (Section 3.6). The price is a narrow family of puzzles, whose influence on our results is examined in Section 8.4.

**The original test.** A Raven's Progressive Matrix consists of eight panels arranged in three rows and three columns, with the bottom-right position left empty. The depicted figures follow latent rules along the rows, and the missing panel is selected from eight candidates (Raven, 1938; Carpenter et al., 1990). We refer to the eight given panels as the *context*, to rows 1 and 2 as the *complete rows*, and to row 3 as the *question row*.

**RAVEN.** Zhang et al. (2019a) generate such puzzles procedurally. The generator supports seven spatial *layouts*:

- a single centred figure (`center_single`);
- a $2 \times 2$ grid (`distribute_four`) and a $3 \times 3$ grid (`distribute_nine`), whose positions may be occupied or empty;
- two figures side by side (`left-right`), two figures one above the other (`up-down`), and a figure inside another (`in-out`);
- a $2 \times 2$ grid inside an outer figure (`in-out grid`).

The last four layouts consist of two *components*, such as the left and the right figure, each governed by its own rules. Every object has a *type* (5 shapes), a *size* (6 values) and a *colour* (10 shades of grey). In the grids, the *number* of objects and their *positions* vary as well. Along the rows, each attribute follows one of four rules:

| Rule | Condition on a row $(a, b, c)$ |
|---|---|
| Constant | $a = b = c$ |
| Progression | The value grows or falls by the same step, $\pm 1$ or $\pm 2$, from panel to panel |
| Arithmetic | $c = a + b$ or $c = a - b$ (for positions, the union or the difference of the occupied places) |
| Distribute Three | Every row contains the same three values, in a different order |

The orientation of the objects is sampled at random and serves as a distractor. Figure 2.1 shows the layouts and the rules.

![**Figure 2.1.** The seven layouts and the four rules. Top: one panel from every layout of I-RAVEN. Bottom: one example per rule, showing only the attribute that the rule governs.](../figures/layouts_rules.png)

**I-RAVEN.** RAVEN generates each of its seven incorrect candidates by modifying a single attribute of the correct answer. The answer can therefore be recovered by a majority vote over the candidates, without the context. Hu et al. (2021) identified this flaw and introduced I-RAVEN ("Impartial RAVEN"), which modifies attributes in a balanced way, so that the candidates alone are uninformative. We confirmed both properties with a classifier restricted to the candidates, which scores 90–100% on RAVEN and at chance level (12.5%) on I-RAVEN. We use the standard version of I-RAVEN, with 10,000 puzzles for each of the seven layouts. Figure 2.2 shows an example.

![**Figure 2.2.** An I-RAVEN puzzle with the $2 \times 2$ grid layout (training puzzle 67). The number of objects, their positions and their colour stay constant along each row. The type follows Progression, and the size follows Arithmetic. The correct answer is candidate 2.](../figures/iraven_puzzle.png)

**I-RAVEN-X.** The attribute domains of I-RAVEN are so small that a model can memorise Arithmetic. Hersche et al. (2024a) therefore introduced I-RAVEN-X, which is restricted to the single-object layout and extends it along two axes. Rows can be longer, typically with ten panels, and attributes can take up to 1,000 values. In a row of ten, Arithmetic is a sum of nine operands, and the table of all such sums is far too large to memorise. The puzzles are provided as symbolic attribute triples (type, size, colour) without images, as in Figure 2.3. We use rows of three with values 0–10, and rows of ten with values 0–50, 0–100 and 0–1,000. We denote these datasets by $3 \times 3$ and $3 \times 10$, since every puzzle has three rows.

![**Figure 2.3.** An I-RAVEN-X puzzle with ten panels per row and values from 0 to 50 (training puzzle 3). Each panel is a triple of type, size and colour. The type follows Distribute, the size Arithmetic, and the colour Progression. The correct answer is candidate 4.](../figures/iravenx_puzzle.png)

One property of the generator will matter in Section 6.5. For rows of ten, it constructs the three rows of a Distribute puzzle as cyclic shifts of the same list of values, with a fixed offset from one row to the next. This regularity is not part of the rule, but a model can exploit it.

**Human testing and supervised learning are different tasks.** Human test-takers solve a few dozen hand-crafted items of increasing difficulty, without training. A network is trained on thousands of puzzles from a single generator, with fixed attributes and with rules that act only along rows. The orientation is essential: if the matrix of an I-RAVEN puzzle is transposed, a valid row-wise rule remains in all instances of Distribute Three and in 58% of Constant, but in only 3% of Progression and 1% of Arithmetic. Barrett et al. (2018) emphasise that supervised learning on such puzzles is a different problem from measuring human intelligence. We draw no cognitive conclusions, and Chapter 8 examines which of our assumptions are specific to this generator.

## 2.2 Graph neural networks

A graph neural network (GNN) maintains a state vector for every node of a graph. In each layer, every node aggregates messages from its neighbours with a permutation-invariant operation, such as a sum or a mean, and updates its state with a learned function (Zhou et al., 2020). Since the message and update functions are shared by all nodes, a single model can process graphs of varying size, and it is *permutation equivariant*: permuting the nodes permutes the outputs in the same way (Wu et al., 2021). In the taxonomy of that survey, which separates recurrent, convolutional, autoencoding and spatial-temporal GNNs, the networks in this thesis are convolutional: they stack a fixed number of layers, each with its own weights. Battaglia et al. (2018) describe this as a relational inductive bias, in which entities and their relations matter and the order of their enumeration does not.

The remaining inductive bias is determined by the graph itself: what constitutes a node (an object, or a single attribute of an object), which nodes are connected, and which features the nodes carry. The last choice is central to this thesis. With absolute identifiers, such as one-hot encodings of the row or the attribute, the network can treat rows or attributes differently even though all nodes share their weights. With relative features only, such as membership in the same row, it cannot. Two of our baselines differ in exactly this respect (Section 4.6).

Standard message passing operates on pairs of nodes. A ternary relation such as $u + w = v$ requires auxiliary nodes or a hypergraph.

## 2.3 Lifted relational neural networks

Lifted relational neural networks (LRNNs; Šourek et al., 2018; Šourek et al., 2021) specify a neural architecture through weighted logical rules. A single rule has the form

```
h(X) :- w1 : h(Y), w2 : edge(Y, X)
```

It states that the representation `h` of an entity `X` is computed from the representations of all entities `Y` that have an edge to `X`, with learnable weights `w1` and `w2`. Capitalised symbols are logical *variables*, and lower-case symbols, such as a particular panel `p1`, are *constants*. A set of rules is called a *template*. A training example, or *sample*, is a set of ground *facts*, such as "object `o1` lies in panel `p1`".

**Grounding.** Given the facts of a sample, the framework enumerates all substitutions of constants for the variables under which a rule applies. Each ground instance of a rule contributes one part of a computation graph, and instances that derive the same atom are aggregated by a mean or a sum. The result is a differentiable network that is trained by gradient descent (Šourek et al., 2021, Section 3.2). Different puzzles yield networks of different topology, but the weights belong to the template and are shared by all of them. Figure 2.4 shows one template grounded on two puzzles.

![**Figure 2.4.** One template grounded on two puzzles. The figure shows the size attribute in row 1 with a single layer. The two graphs have different numbers of nodes and edges, but every edge uses one of the matrices of the template: $V$ from an object's attribute to its panel, $W_1, W_2, W_3$ from the panels to the row, and $U_{ab}$ between objects at the same position in columns $a$ and $b$.](../figures/grounding.png)

**Expressivity beyond GNNs.** The rule above corresponds to one layer of a standard GNN (Šourek et al., 2021). Templates extend this scheme in three ways that we use. Predicates can have arbitrary arity, so that `plus(U, W, V)` represents $u + w = v$ directly. Rules without weights can derive new facts before learning begins. And recursive rules unroll along chains of arbitrary length. Conversely, operations such as softmax attention are less convenient to express (Šourek et al., 2021).

**PyNeuraLogic.** We use PyNeuraLogic, the Python interface to the Java framework NeuraLogic. It grounds every training puzzle once and keeps all computation graphs in main memory, and it trains on the CPU. Memory is therefore the dominant cost (Section 5.8).

## 2.4 What symmetry does for learning

**Learning requires assumptions.** Without inductive bias, no learning algorithm can generalise beyond the training examples (Mitchell, 1980), and averaged over all target functions, every algorithm performs equally well on unseen inputs (Wolpert, 1996). Generalisation depends on how well the assumptions of a learner match the task. The debate outlined in Section 1.1, between general methods (Sutton, 2019) and explicit structure (Lake et al., 2017; Marcus, 2018), is about how strong these assumptions should be.

**Invariance and equivariance.** Let $g$ be a transformation of the input. A model $f$ is *invariant* to $g$ if $f(g \cdot x) = f(x)$, and *equivariant* if $f(g \cdot x) = g \cdot f(x)$. Exchanging the two complete rows, for example, should leave the predicted panel unchanged, whereas adding ten to all values should increase the predicted value by ten. We call a symmetry *built in* if it holds for every setting of the weights, and *learned* if a model approximates it only as a result of training.

Many successful architectures are characterised by their built-in symmetries (Bronstein et al., 2021). Convolutions are equivariant to translations, group convolutions to further transformations (Cohen and Welling, 2016), and Deep Sets (Zaheer et al., 2017) and GNNs to permutations. In all these cases, the symmetry is realised by *weight sharing*. For finite permutation groups, a layer is equivariant if and only if its weights are shared in the corresponding pattern (Ravanbakhsh et al., 2017), and convolution is the only linear map that is equivariant to a compact group (Kondor and Trivedi, 2018). Chapter 3 states the counterpart for templates: variables share weights, and the named constants and background facts determine which symmetries remain.

**Benefits of a correct symmetry.** If the target function is itself equivariant, restricting the hypothesis class to equivariant functions reduces its capacity without increasing the approximation error. Several results quantify the gain. Sokolić et al. (2017) show that, under suitable conditions, invariance to $T$ transformations reduces a bound on the generalisation error by a factor of up to $\sqrt{T}$, which corresponds to up to $T$ times as many examples. Elesedy and Zaidi (2021) prove that an equivariant predictor has strictly lower risk and derive the exact gap for linear regression. For kernel methods, Bietti et al. (2021) and Tahmasebi and Jegelka (2023) show that invariance to a finite group $G$ is asymptotically equivalent to a sample that is $|G|$ times larger. These results are bounds or asymptotic statements for continuous functions. Our setting, a finite table of small integers, is simpler, and Chapter 3 can count the gain exactly for a finite sample.

**Costs of an incorrect symmetry.** Wang et al. (2023a), building on Wang et al. (2023b), distinguish three cases for an input $x$ in the support of the data. Equivariance is *correct* if the transformed input is also in the support and its label transforms accordingly, *incorrect* if the transformed input is in the support but has a different label, and *extrinsic* if the transformed input lies outside the support. For incorrect invariance they prove a lower bound on the classification error (Wang et al., 2023a, Theorem 4.3): on every orbit, an invariant classifier can predict only one label, so it errs on all inputs that do not carry the majority label. We apply this result to rules on integers. Extrinsic equivariance does not contradict the data and can either help (Wang et al., 2023b) or harm (Wang et al., 2023a, Section 5). Approximate symmetries have also been studied: Petrache and Trivedi (2023) analyse the resulting trade-off, and others relax the hard constraint into a prior (Finzi et al., 2021; Wang et al., 2022).

**Knowledge beyond symmetry.** Xu et al. (2020) and Xu et al. (2021) show that networks learn an algorithm from fewer examples, and extrapolate it further, if their modules align with its computational steps. We observe the same effect when a model is supplied with addition facts (Chapter 7). Finally, our analysis of value shifts has a counterpart in measurement theory (Stevens, 1946). On an *interval scale*, such as temperature in degrees Celsius, the origin is a convention, so differences are meaningful but sums are not. A combination $c = pa + qb$ is independent of the choice of origin if and only if $p + q = 1$ (Baez, 2009; Gallier, 2011, Lemma 2.2.1). This condition holds for the midpoint of two numbers ($p = q = \tfrac{1}{2}$) but not for their sum ($p = q = 1$).

## 2.5 Earlier solvers

**End-to-end classifiers.** The first neural solvers map all sixteen panels to one of the eight candidates. WReN (Barrett et al., 2018) applies a relation network to pairs of panels. Zhuo and Kankanhalli (2020) stack the panels as input channels of a ResNet. With ImageNet pre-training, this model reaches 86.3% on the original RAVEN, probably aided by the bias in the candidates, and loses 17–19 points on unseen layouts; their unsupervised variant reaches 28.5%. Later architectures incorporate more domain knowledge. CoPINet contrasts the candidates (Zhang et al., 2019b), SRAN processes rows and panels hierarchically (Hu et al., 2021), and SCL shares modules across objects, attributes and relations (Wu et al., 2020). The reported accuracies on I-RAVEN reach 95–98% (Małkiński and Mańdziuk, 2025b). When Małkiński and Mańdziuk (2025a) retrained thirteen such architectures under a common protocol, however, most scored considerably lower: 90.9% for DRNet (reported 97.6%), 88.8% for PredRNet (reported 96.5%), 83.4% for SCL (reported 95.0%) and 59.0% for STSN (reported 95.7%).

**Object-centric solvers.** A second group first extracts objects and then reasons about their relations, as the assignment of this thesis prescribes. Rel-Base attends to object patches (Spratley et al., 2020), MXGNet connects objects across panels in a multiplex graph (Wang et al., 2020), and Slot-Transformer combines slot attention with a Transformer (Mondal et al., 2023). The facet model belongs to this group but differs in two respects: its nodes are individual attributes instead of whole objects, and it generates the missing panel without access to the candidates.

**Neuro-symbolic solvers.** PrAE (Zhang et al., 2021) infers attribute distributions with a neural network, selects among hand-written rules, executes them, and chooses the nearest candidate. Like our models it generates its answer, but it is trained on the choice among candidates and with auxiliary rule labels. ALANS (Zhang et al., 2022) replaces the fixed rules by learned operators. A related line of work encodes attributes in a vector-symbolic architecture (VSA), in which rules become algebraic operations on high-dimensional vectors. NVSA (Hersche et al., 2023) uses programmed rules and reaches 88.1% on I-RAVEN from images. Learn-VRF (Hersche et al., 2024b) learns combinations of such operations and also reports a strong baseline, one MLP per attribute, with 87.1%, which we rebuild in Section 5.1. ARLC (Camposampiero et al., 2024) trains only on the $2 \times 2$ grid and reaches 92.4–92.6% across all seven layouts from ground-truth attributes. Since VSA operations include addition natively, these methods are comparable to our models with addition facts, not to those that have to learn addition from data.

**Language models on Raven's matrices.** Two studies by researchers of IBM Research and ETH Zurich test language models on I-RAVEN and I-RAVEN-X (Hersche et al., 2024a; Camposampiero et al., 2025). The puzzles are given as text that lists the attributes, so that perception plays no role and only the reasoning is measured. The table shows the share of solved puzzles and, in parentheses, the accuracy on attributes that follow Arithmetic, both in percent:

| Model | I-RAVEN, single object | I-RAVEN-X, values up to 100 | I-RAVEN-X, values up to 1,000 |
|---|---|---|---|
| Llama-3 70B | 85.0 (45.0) | 73.0 (2.6) | 74.2 (0.4) |
| GPT-4 | 93.2 (73.6) | 79.6 (25.1) | 76.6 (8.4) |
| OpenAI o3-mini (high) | 92.6 (86.1) | 82.4 (63.5) | 80.6 (60.1) |
| DeepSeek R1 | 80.6 (74.8) | 84.0 (67.7) | 82.8 (65.8) |
| ARLC, learned (not a language model) | 98.4 (99.9) | 95.0 (78.8) | 90.6 (61.6) |

The authors identify Arithmetic as the main weakness of the language models. GPT-4 falls from 73.6% to 8.4% on this rule when rows and values become larger. The reasoning models o3-mini and R1 lose much less, but they are sensitive to uncertain inputs. When irrelevant attributes are added and the values are given as distributions, the accuracy of o3-mini drops from 81.0% to 17.0%, close to the 12.5% reached by guessing (Camposampiero et al., 2025).

From images, the results are considerably worse. In a bachelor's thesis at our faculty, Tehlár (2025) compares specialised solvers with GPT-4o. On variants of I-RAVEN created for that thesis, with additional values and up to four components, NVSA solves 86–88% and SRAN 61–62% of the puzzles. GPT-4o was tested on small sets of 10 to 50 generated puzzles. It solves about 15%, where guessing yields 12.5%, and versions fine-tuned on 50 to 90 puzzles reach between 10% and 28%. The puzzles and models differ from those in the table, so the numbers cannot be compared directly. They nevertheless suggest that reading the image is an obstacle of its own, and our system therefore uses a separate recognizer (Section 4.3). All language models in this section were released between 2023 and early 2025, and newer ones may perform better.

**Learning arithmetic.** The difficulty with Arithmetic is not specific to language models. Networks without a built-in arithmetic operation fail to extrapolate addition beyond their training range (Trask et al., 2018). Small Transformers learn modular addition only after extended training with strong weight decay, a phenomenon known as grokking (Power et al., 2022; Nanda et al., 2023). And learners that are equivariant to permutations of the symbols have to observe a constant fraction of the addition table before they generalise (Mohamadi et al., 2024), a regime that reappears in Chapter 7.

## 2.6 What is different here

This thesis differs from earlier work on these benchmarks in three respects.

1. **We price priors instead of maximising a score.** We vary one symmetry or one set of background facts at a time, measure the effect at several training set sizes, and compare it with a count made before training.
2. **All symmetries are specified in the same way.** Instead of designing an equivariant layer for each transformation, we obtain every symmetry from the constants that the template leaves unnamed and from its background facts. A single theorem covers all cases, and each can be verified on random weights.
3. **Our models are generative.** They are trained to predict the missing panel from the context alone. The candidates are used only at evaluation time, and rule labels are never used.
