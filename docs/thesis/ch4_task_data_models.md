# Chapter 4. Task, data, and models

This chapter describes what the models have to do and how we score them (Section 4.1), the data and the rules we followed in using it (Section 4.2), and the models themselves: the object recognizer (Section 4.3), our main solver (Section 4.4), its variants (Section 4.5), and the baselines (Section 4.6).

## 4.1 Generative panel prediction and evaluation metrics

Most neural solvers for these puzzles learn to choose. They see the eight candidates together with the matrix and are trained to point at the right one. Our models learn to **generate**. They see only the eight panels of the context and output a description of the missing panel. They never see the candidates during training. Only when we score a finished prediction do we compare it with the candidates and take the nearest one. A model of this kind cannot use the shortcut of Section 1.1, because it has no access to the candidates.

**How a panel is described.** The description of a panel is a list of numbers, with one part per attribute. A value such as size 3 is written as a *thermometer code*, a row of bits in which the first three are 1 and the rest are 0. This keeps the order of the values, since nearby values have similar codes. If a panel contains several objects, we average the codes of their types, sizes and colours. The number of objects gets its own thermometer code, and 22 further bits say which positions are occupied (22 is the number of different positions over all seven layouts of I-RAVEN). Together this makes 62 numbers for each component of a panel. In I-RAVEN-X a panel has a single object, so only the three attribute codes remain, but they are longer, with one bit per possible value.

**Training.** The model predicts one component of the missing panel at a time and is trained with the mean squared error between the predicted and the true description.

**Two scores.** We report two accuracies throughout, written as `matched (exact)`, for example `97.0 (67.6)`.

- **Matched accuracy** is the usual score for this benchmark. The prediction counts as right if the right candidate is closer to it than any other, and ties count as wrong. Guessing gives 12.5%. In I-RAVEN even the true description would score only 99.1%, because averaging over the objects of a grid makes some candidates look the same.
- **Exact accuracy** is stricter. We round the generated description to whole values and compare it with the right answer, without looking at the candidates. The prediction counts as right only if every attribute, the number of objects and all their positions agree.

The two scores can differ greatly. With only eight candidates, a rough prediction is often good enough to find the right one. On puzzles with rows of ten, a model can match 85% and generate only 15% exactly. Exact accuracy on I-RAVEN also has a limit that no model can pass. In the grids, Constant can mean that the objects within a panel have different, random values, and nothing in the puzzle predicts these.

When we ask whether a model has understood a rule, we look at the exact accuracy on the attributes that follow this rule, for example "exact accuracy on Arithmetic".

## 4.2 Datasets, splits, and experimental protocol

The table shows how the puzzles are divided.

| Dataset | Training | Choosing the epoch | Unseen puzzles | Test split |
|---|---|---|---|---|
| I-RAVEN (per layout) | 6,000 | 300 | 1,000 (7,000 in total) | 2,000 (14,000 in total) |
| I-RAVEN-X (per dataset) | 6,000 | 300 | 1,000 | 2,000 |

**Four roles.** The model learns from the training puzzles. During training we evaluate it on 300 *selection* puzzles and keep the epoch with the highest matched accuracy there. We then report its accuracy on *unseen* puzzles, which played no part in training or selection. We looked at the unseen puzzles many times while developing the models. The *test split* was therefore kept aside. Every model of the main comparison on I-RAVEN was scored on it once, after all decisions had been made. The final models of the other experiments were later scored once on test puzzles as well, and all conclusions held (Appendix D.6). In Chapter 7 we select the epoch by exact accuracy, because matched accuracy is close to 100% there for all models.

**Repeated runs.** The main models, the experiments with little data, and the comparisons of Chapter 7 with 100 and 600 puzzles are trained with **three random seeds**, and we report the mean and the standard deviation. Some runs, among them the large ViT models and several control experiments, have only one seed. Section 8.6 lists them. Baselines without regularisation have two.

**Checks of the data.** Before building any model we made three checks (Appendix B.4). First, in the inherited code the positions of objects in grid layouts were wrong for about a third of the puzzles, because I-RAVEN lists only the occupied positions. We now read the positions from the coordinates of the objects. Second, no puzzle occurs in more than one split. Third, the candidates alone give nothing away in I-RAVEN (Section 2.1).

## 4.3 Slot-based Vision Transformer object recognizer

The relational models read a list of objects with their position, type, size and colour. In most experiments this list comes from the annotations of the dataset, and we then say that a model works *from labels* (in the tables, "XML labels"). To solve puzzles *end to end*, from images, we first need a recognizer that produces the list.

Our recognizer, `SlotViT`, looks at one panel image of $160 \times 160$ pixels at a time and knows nothing about the rest of the puzzle. It is a small Vision Transformer with 326k weights, built from the same blocks as our ViT baseline, so that neither side has the better vision model. The image is cut into 100 patches. We add 22 learned query vectors, one for each possible position of an object, and every query collects information from all patches. At the end, each query answers four questions about its position: is there an object, and if so, what are its type, size and colour?

The recognizer is trained on labelled panels from the first 2,000 training puzzles of each layout. For the experiments with less data (Section 5.4) it is trained only on the puzzles that the solver gets. It reads almost every panel without a mistake:

| Puzzles | Panels read without any error | Puzzles with all 16 panels read without error |
|---|---|---|
| Unseen (7,000) | 99.35% | 95.69% |
| Test split (14,000) | 99.40% | 95.64% |

Nearly all errors occur in one layout, the grid inside an outer figure, where the small inner shapes are hard to separate (95.56% of its panels are read correctly).

Two remarks on fairness. The recognizer is told which of the seven layouts it is looking at, as in earlier systems of this kind. This gives away very little, since a simple linear classifier on a coarse version of the pixels recognises the layout of 99.94% of the test puzzles. Second, the recognizer and the solver are trained separately. The system works end to end when it is used, but it is not trained end to end.

## 4.4 The facet model

The *facet model* is our main solver. A *facet* is one attribute of one object, for instance "the size of object 3", and each facet has its own node in the graph.

**What the model is given.** The facts of a puzzle say which objects are in which panel, to which component they belong, which panels form a row, and which column a panel is in. Objects at the same position in different panels of a row are connected. Every facet starts with the thermometer code of its value. The facts contain no rule labels, no table of additions, and no candidates.

**What the model computes.** For each attribute, the model works from single objects up to the answer in five steps.

1. *Facets exchange messages.* In two layers, each facet combines its own state with a summary of its panel and with the states of the objects at the same position in the other columns of its row. The messages have a different weight matrix for each pair of columns, so the model knows the direction along the row.
2. *Panels.* The facets of a panel are averaged into one vector, together with the original codes.
3. *Rows.* The three panel vectors of a complete row are combined into a row vector, with one weight matrix per column. It can express, for instance, that the size grew by one.
4. *The rule.* The vectors of the two complete rows are averaged. The result describes what the two rows have in common, and this is the rule.
5. *The answer.* The rule is combined with the two panels of the question row, and the result is decoded into the description of the missing panel.

In formulas, with learnable matrices as capital letters, this is the following. Here $x_{o,a}$ is the code of attribute $a$ of object $o$, $O(p, k)$ are the objects of component $k$ in panel $p$, $c(o)$ is the column of object $o$, and $N_j(o)$ are the objects at the same position in column $j$ of its row. The two complete rows are $\rho_1$ and $\rho_2$, each with panels $p_1, p_2, p_3$. The question row has the panels $p_6$ and $p_7$, and $k^*$ is the component to predict. The numbers on the right refer to the steps above.

```math
f^{0}_{o,a} &= M^{0} x_{o,a} && \text{(1)}\\
s^{\ell}_{p,k,a} &= \operatorname*{mean}_{o \in O(p,k)} M^{\ell} f^{\ell-1}_{o,a}, \qquad \ell = 1, 2 && \text{(1)}\\
f^{\ell}_{o,a} &= \operatorname{norm}\Big( S^{\ell} s^{\ell}_{p(o),k(o),a} + T^{\ell} f^{\ell-1}_{o,a} && \text{(1)}\\
&\qquad\qquad + \sum_{j \ne c(o)} \operatorname*{mean}_{o' \in N_j(o)} U^{\ell}_{c(o)\,j}\, f^{\ell-1}_{o',a} \Big) \\
v_{p,k,a} &= \tanh\Big( A \operatorname*{mean}_{o \in O(p,k)} x_{o,a} + \operatorname*{mean}_{o \in O(p,k)} H f^{2}_{o,a} \Big) && \text{(2)}\\
r_{\rho,k,a} &= \tanh\big( W_1 v_{p_1,k,a} + W_2 v_{p_2,k,a} + W_3 v_{p_3,k,a} \big) && \text{(3)}\\
g_{k,a} &= R\, \tfrac{1}{2} \big( r_{\rho_1,k,a} + r_{\rho_2,k,a} \big) && \text{(4)}\\
q_{k,a} &= \tanh\big( B_1 v_{p_6,k,a} + B_2 v_{p_7,k,a} + B_0\, g_{k,a} \big) && \text{(5)}\\
\hat{y}_{a} &= Q\, q_{k^{*},a} + \beta && \text{(5)}
```

The function $\operatorname{norm}$ is $L_2$ normalisation. The number of objects is treated as a fourth attribute that belongs to the panel. The occupied positions go through steps 2 to 5 in the same way, with matrices of their own. Appendix C prints the complete template, and Appendix G.2 lists the remaining details.

![**Figure 4.1.** The facet model on the puzzle of Figure 2.1. Every object has one node per attribute. Facets exchange messages with a summary of their panel and with objects at the same position in the other columns of their row (matrices $U_{ij}$). The panels of a complete row are combined into a row vector ($W_1, W_2, W_3$), the two row vectors are averaged ($R$), and the result is combined with the two panels of the question row ($B_0, B_1, B_2$).](../figures/facet_graph.png)

With layers of 32, 64 and 128 numbers the model has 266,528 weights. It is trained on all 42,000 training puzzles of I-RAVEN together, for 80 epochs. Figure 4.1 shows its graph for one puzzle.

**Its symmetries.** Objects, complete rows, components and attributes appear in the weighted rules only as variables. By Theorem 3.1 they can be exchanged. We confirmed this on random weights:

| What can be exchanged | Largest difference on random weights |
|---|---|
| Any objects within a panel | 8·10⁻¹⁶ |
| The two complete rows | 3·10⁻¹⁶ |
| The two components | 0 |
| Type, size and colour | 0 |
| The candidates, which the model never sees | 0 |

The columns are named, so they cannot be exchanged (the difference is 0.5 to 1.0). This is intended, since Progression has a direction. The positions within a grid have no built-in symmetry either, because they enter as a vector of 22 bits. In words, the model assumes that a panel is an unordered collection of objects, that all attributes follow rules of the same kind, that the same rule holds in every row, and that objects at the same position belong together.

## 4.5 Controlled model variants

Chapters 6 and 7 change one thing at a time in this model. This section introduces the variants by name. Appendix G.2 gives their numbers of weights and the options that produce them.

- **Labels and separate weights (Sections 6.1 to 6.3).** These remove a symmetry in the two ways of Section 3.4. *Labels* tell the components or the attributes apart while all weights stay shared. *Separate weights* give each component or attribute its own copy of the rules.
- **Copy links (Section 6.5).** For Constant and Distribute the answer already appears somewhere in the context. Copy links let the model pass a value from a context panel directly to the output. A *gate*, a number between 0 and 1, decides how much of each panel is passed. There are two versions. With *per-panel gates*, each panel has its own gate weights, so the model knows which panel is which, and the symmetry between rows 1 and 2 is lost. With *content gates*, the gate depends only on what the panel contains, and the symmetry is kept.
- **Column roles (Section 6.6).** In rows of ten, the ten named columns are replaced by three roles: first, middle and last. The model averages over the eight middle columns and is therefore invariant under their permutations.
- **Two wrong symmetries (Section 6.7).** One version treats columns 1 and 2 alike, although the direction of a row matters. Another gives the values $v$ and $10 - v$ the same code, although they are different answers.
- **The value-axis model (Section 6.2 and Chapter 7).** With thermometer codes, each value uses its own input weights. A model has to learn "2 more than 17" and "2 more than 33" separately. The value-axis model avoids this. It treats the values themselves as unnamed constants, arranged along an axis and connected by facts about their distance. A rule of the form "the state at value $V$ depends on a panel with value $U$ at distance $k$" then has one weight for each distance and none for a particular value. This is a convolution along the values. Without addition facts the model is exactly equivariant to shifts. With them it is not, because addition fixes a zero (Section 3.3). The model also contains some ready-made ingredients, such as running sums and counts of equal values. It is therefore a *test model*. We compare its versions with each other and do not rank it against other solvers.
- **The facet model with unnamed values (Section 7.9).** This brings the central idea of the value-axis model into the facet model with column roles, without the ready-made ingredients. It exists in a version without and a version with addition facts, and is built for puzzles with a single object per panel. In file names it is called `facet_axis`.

## 4.6 PyTorch and symbolic baselines

The neural baselines are written in PyTorch. They learn the same task as the facet model, from the same puzzles, with the same loss, the same selection of the epoch and the same scores. A program checks before every run that both sides compute the same targets (Appendix B.1). On I-RAVEN the baselines have about as many weights as the facet model, roughly 265,000, unless we say otherwise. They differ in how much structure they contain:

| Model | What it reads | What is built in |
|---|---|---|
| **MLP** | All context panels as one long vector | Nothing |
| **Object GNN** | A graph with one node per object, labelled with row, column, position and component | The order of the objects does not matter |
| **Attribute GNN A** | A graph with one node per object and attribute, like the facet model; every node is told its row, column, component, attribute and position | Shared weights for all nodes, but no exact symmetry of rows, components or attributes |
| **Attribute GNN B** | The same kind of graph, but nodes are told only relative facts, such as whether they are in the question row | The same exact symmetries as the facet model |
| **ViT** (width 64 or 224) | The images of the eight context panels, reduced to $80 \times 80$ pixels each | Shared processing of image patches |
| **ViT with rows built in** | The same images | In addition, rows 1 and 2 can be exchanged |
| **Recognizer + Transformer** | The output of `SlotViT` for the eight context panels | Nothing beyond the recognizer itself |

**What the comparisons tell us.** The baselines form a chain in which neighbours differ in one respect. From the Object GNN to Attribute GNN A, the nodes change from objects to single attributes. From GNN A to GNN B, the symmetries become exact, while the weights are shared in both. From GNN B to the facet model, the framework changes. The Recognizer + Transformer has the same access to labelled objects as our end-to-end system but no relational structure. It shows how much of our advantage comes from the labels.

**Training and reference solvers.** The baselines that read labels were tuned: we compared 40 settings of dropout and weight decay for the MLP and the Object GNN and kept the best. The ViT models use common settings for training from scratch. As an upper reference we also use two solvers that are *given* the rules and choose among the candidates: a template with 41 weights that contains RAVEN's four rules, and a program without any weights.

| Model | Objects from | Rules given | Sees candidates | Exact symmetries |
|---|---|---|---|---|
| Symbolic references | Labels | Yes | Yes | – |
| Facet model | Labels or `SlotViT` | No | No | Objects, rows 1 and 2, components, attributes |
| Attribute GNN B | Labels | No | No | Objects, rows 1 and 2, components, attributes |
| Attribute GNN A | Labels | No | No | Objects |
| Object GNN | Labels | No | No | Objects |
| MLP | Labels | No | No | None |
| ViT | Images | No | No | None (rows 1 and 2 in one version) |
| Recognizer + Transformer | `SlotViT` | No | No | None |
