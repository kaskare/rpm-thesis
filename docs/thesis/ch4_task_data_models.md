# Chapter 4. Task, data, and models

This chapter defines the prediction task and its evaluation (Section 4.1), the data and the experimental protocol (Section 4.2), the object recognizer (Section 4.3), the facet model and its variants (Sections 4.4 and 4.5), and the baselines (Section 4.6). Sections 4.1 and 4.4 are sufficient to follow the results; the others can be consulted when needed.

## 4.1 What the models predict, and how we score it

Most neural solvers for these puzzles are discriminative: they receive the eight candidates together with the context and are trained to classify the correct one. Our models are **generative**. They receive only the eight context panels and predict a representation of the missing panel. The candidates do not enter the training objective and are used only at evaluation time, when the nearest one is selected. This excludes the shortcut of Section 1.1 by construction. Figure 4.1 gives an overview of the system.

![**Figure 4.1.** From the context to the answer, for the puzzle of Figure 2.2. The recognizer, or the labels of the dataset, provide the objects of every panel. The facet model predicts the representation of the missing panel, for which the figure shows the correct values: thermometer codes for type, size, colour and number, and one bit per position. The candidates are used only to select the nearest one.](../figures/pipeline.png)

**Panel representation.** Each component of a panel is encoded as a vector with one block per attribute. Values are represented by a *thermometer code*, in which the value $v$ sets the first $v$ bits to 1 and the remaining bits to 0, so that nearby values have similar codes. If a component contains several objects, the codes of their types, sizes and colours are averaged. The number of objects has a thermometer code of its own, and 22 additional bits indicate the occupied positions, one for each position that occurs in the seven layouts of I-RAVEN. This yields 62 dimensions per component. In I-RAVEN-X every panel contains a single object, so only the three attribute codes remain, with one bit per possible value.

**Training objective.** The model predicts one component of the missing panel at a time and minimises the mean squared error to the true representation.

**Evaluation metrics.** We report two accuracies throughout, in the format `matched (exact)`, for example `97.0 (67.6)`.

- **Matched accuracy** corresponds to the standard metric of the benchmark. A prediction is correct if the correct candidate is its unique nearest neighbour among the eight candidates; ties count as errors, and chance level is 12.5%. On I-RAVEN, even the true representation reaches only 99.1%, because averaging over the objects of a grid makes some candidates indistinguishable.
- **Exact accuracy** is stricter and independent of the candidates. The prediction is decoded to discrete values and is correct only if every attribute, the number of objects and all positions agree with the correct answer.

The two metrics can differ substantially. Since the candidate set is sparse, an approximate prediction often suffices to identify the correct candidate, and on puzzles with rows of ten a model can reach 85% matched but only 15% exact accuracy. Exact accuracy on I-RAVEN is also bounded by irreducible noise: in the grids, Constant permits objects within a panel to have different, randomly sampled values, which no model can predict.

To assess whether a model has learned a particular rule, we report the exact accuracy on the attributes governed by this rule, for example "exact accuracy on Arithmetic".

## 4.2 The data and how we use them

The puzzles are divided as follows.

| Dataset | Training | Epoch selection | Unseen puzzles | Test split |
|---|---|---|---|---|
| I-RAVEN (per layout) | 6,000 | 300 | 1,000 (7,000 in total) | 2,000 (14,000 in total) |
| I-RAVEN-X (per dataset) | 6,000 | 300 | 1,000 | 2,000 |

**Model selection and testing.** During training, the model is evaluated on 300 *selection* puzzles, and the epoch with the highest matched accuracy is retained. We then report accuracy on *unseen* puzzles, which are used neither for training nor for selection. Since the unseen puzzles were inspected repeatedly during development, a separate *test split* was held out. Every model of the main comparison on I-RAVEN was evaluated on it once, after all design decisions had been made. The final models of the other experiments were later evaluated once on test puzzles as well, which confirmed the conclusions (Appendix D.6). The exceptions are the unseen combination of Section 6.4 and the recursive models of Section 7.10, which were evaluated on the unseen puzzles only. In Chapter 7 we select the epoch by exact accuracy, because matched accuracy is close to 100% for all models.

**Replication.** The main models, the low-data experiments, and the comparisons of Chapter 7 with 100 and 600 puzzles are trained with **three random seeds**, and we report the mean and the standard deviation. Some runs, among them the large ViT models and several control experiments, have a single seed; Section 8.6 lists them. Unregularised baselines have two.

**Data validation.** Three checks preceded the experiments (Appendix B.4). The first revealed an error in the inherited code, which assigned incorrect positions to the objects in about a third of the grid puzzles, because I-RAVEN lists only the occupied positions. We now derive the positions from the object coordinates. The other two confirmed that no puzzle occurs in more than one split and that the candidates of I-RAVEN are uninformative on their own (Section 2.1).

## 4.3 Reading the images

The relational models operate on symbolic object lists that specify the position, type, size and colour of every object. In most experiments these lists are taken from the annotations of the dataset, and we refer to this setting as *from labels* ("XML labels" in the tables). In the *end-to-end* setting, they are predicted from the images by a separate recognizer.

This recognizer, `SlotViT`, processes one panel image of $160 \times 160$ pixels at a time, without access to the rest of the puzzle. It is a small Vision Transformer with 326k parameters, built from the same blocks as our ViT baseline to ensure comparable visual capacity. The 100 patch tokens of a panel are extended by 22 learned query tokens, one per object position. After the last layer, a linear head predicts for each position whether it is occupied and, if so, the type, size and colour of the object.

The recognizer is trained on annotated panels from the first 2,000 training puzzles of each layout. In the low-data experiments (Section 5.4), it is trained on the same reduced set of puzzles as the solver. Its error rate is low:

| Puzzles | Panels read without any error | Puzzles with all 16 panels read without error |
|---|---|---|
| Unseen (7,000) | 99.35% | 95.69% |
| Test split (14,000) | 99.40% | 95.64% |

Nearly all errors occur in the grid inside an outer figure, whose small inner shapes are difficult to separate (95.56% of these panels are recognised correctly).

Two properties of this setup should be noted. First, the recognizer receives the layout as an input, as in earlier systems of this kind. This provides little additional information, since a linear classifier on coarse pixel statistics identifies the layout of 99.94% of the test puzzles. Second, the system operates end to end only at inference time; recognizer and solver are trained separately.

## 4.4 The facet model

The *facet model* is our main solver. A *facet* is a pair of an object and an attribute, for example the size of a particular object, and every facet is represented by its own node.

**Input.** The facts of a puzzle specify the panel and the component of every object, the row and the column of every panel, and which objects occupy the same position in different panels of a row. Each facet is initialised with the thermometer code of its value. The input contains no rule labels, no arithmetic facts and no candidates.

**Computation.** For each attribute, the model proceeds from individual objects to the answer in five steps.

1. *Message passing between facets.* In two layers, the state of each facet is updated with a summary of its panel and with the states of the objects at the same position in the other columns of its row. Each pair of columns has its own weight matrix, which preserves the direction of the row.
2. *Panel representation.* The facets of a panel are averaged and combined with the averaged input codes.
3. *Row representation.* The three panels of a complete row are combined with one weight matrix per column. The result can express, for instance, that the size increases by one.
4. *Rule representation.* The two complete rows are averaged. The result encodes what they have in common, which is the rule.
5. *Answer.* The rule representation is combined with the two panels of the question row and decoded into the missing panel.

Formally, let $x_{o,a}$ be the code of attribute $a$ of object $o$, $O(p, k)$ the set of objects of component $k$ in panel $p$, $c(o)$ the column of object $o$, and $N_j(o)$ the set of objects at the same position in column $j$ of its row. The complete rows are $\rho_1$ and $\rho_2$, each with panels $p_1, p_2, p_3$, the question row consists of the panels $p_6$ and $p_7$, and $k^*$ is the queried component. Capital letters denote learnable matrices, and the numbers on the right refer to the steps above.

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

Here $\operatorname{norm}$ denotes $L_2$ normalisation. The number of objects is treated as a fourth attribute at the level of the panel, and the occupied positions pass through steps 2 to 5 with separate matrices. Appendix C prints the complete template, and Appendix G.2 lists the remaining details.

![**Figure 4.2.** The facet model on the puzzle of Figure 2.2. Every object has one node per attribute. Facets exchange messages with a summary of their panel and with objects at the same position in the other columns of their row (matrices $U_{ij}$). The panels of a complete row are combined into a row vector ($W_1, W_2, W_3$), the two row vectors are averaged ($R$), and the result is combined with the two panels of the question row ($B_0, B_1, B_2$).](../figures/facet_graph.png)

With layer widths of 32, 64 and 128, the model has 266,528 parameters. It is trained jointly on all 42,000 training puzzles of I-RAVEN for 80 epochs. Figure 4.2 shows its computation graph for one puzzle.

**Built-in symmetries.** Objects, complete rows, components and attributes occur in the weighted rules only as variables, so Theorem 3.1 guarantees equivariance to their permutations. We verified this on random weights:

| Permuted entities | Largest difference on random weights |
|---|---|
| Any objects within a panel | 8·10⁻¹⁶ |
| The two complete rows | 3·10⁻¹⁶ |
| The two components | 0 |
| Type, size and colour | 0 |
| The candidates (not part of the input) | 0 |

The columns are named and cannot be exchanged (the outputs differ by 0.5 to 1.0), as Progression requires. The positions within a grid have no built-in symmetry either, because they are encoded as a vector of 22 bits. In summary, the model assumes that a panel is an unordered set of objects, that all attributes obey the same types of rules, that a rule holds in every row, and that objects at the same position correspond to each other across the panels of a row.

## 4.5 Variants of the model

Chapters 6 and 7 modify the model in one respect at a time. The table gives an overview; each variant is explained in the section that uses it, and Appendix G.2 lists the corresponding options and parameter counts.

| Variant | What changes | Used in |
|---|---|---|
| Labels; separate weights | A symmetry is removed, with or without keeping the weights shared (Section 3.4) | Sections 6.2 to 6.4 |
| Copy links | Values can pass directly from a context panel to the output | Section 6.5 |
| Column roles | The middle columns of a long row are treated alike | Section 6.6 |
| Wrong symmetries | Columns 1 and 2 are treated alike; in a second version, the values $v$ and $10 - v$ | Section 6.7; Appendix G.4 |
| Unnamed values | Values are no longer codes but unnamed constants, with or without addition facts | Section 7.9 |

In addition, Section 6.2 and Chapter 7 use a separate test model. With thermometer codes, every value has its own input weights, so relations such as "2 more than 17" and "2 more than 33" have to be learned separately. The **value-axis model** instead represents the values themselves as unnamed constants, related by offset facts. A rule that conditions the state at value $V$ on a panel with value $U = V - k$ then has one weight vector per offset $k$ and none for individual values, which amounts to a convolution along the value axis. Without addition facts, the model is exactly shift-equivariant; with them it is not, because addition fixes the origin (Section 3.3). The model also contains engineered components, such as running sums and counts of equal values. We therefore compare its variants only with each other and do not rank it against other solvers.

## 4.6 Baselines

The neural baselines are implemented in PyTorch. They are trained on the same task as the facet model, with the same data, loss, model selection and metrics, and an automated check verifies before every run that both implementations compute identical targets (Appendix B.1). Unless stated otherwise, the baselines on I-RAVEN match the size of the facet model, with about 265,000 parameters. They differ in how much structure is built in:

| Model | Input | Built-in structure |
|---|---|---|
| **MLP** | All context panels, concatenated into one vector | None |
| **Object GNN** | Graph with one node per object, with row, column, position and component as node features | Permutation of objects |
| **Attribute GNN A** | Graph with one node per object and attribute, as in the facet model, with *absolute* row, column, component, attribute and position features | Permutation of objects; weights shared across rows, components and attributes, but no exact symmetry |
| **Attribute GNN B** | The same type of graph with *relative* features only, such as membership in the question row | The exact symmetries of the facet model |
| **ViT** (width 64 or 224) | The images of the eight context panels, downsampled to $80 \times 80$ pixels each | Weight sharing across image patches |
| **ViT with rows built in** | The same images | In addition, exchange of rows 1 and 2 |
| **Recognizer + Transformer** | The output of `SlotViT` for the eight context panels | None beyond the recognizer |

**What the comparisons isolate.** The graph-based baselines form a sequence in which consecutive models differ in one respect. From the Object GNN to Attribute GNN A, the nodes change from objects to individual attributes. From GNN A to GNN B, the symmetries become exact, while the weights are shared in both. From GNN B to the facet model, the framework changes. The Recognizer + Transformer baseline receives the same object-level supervision as our end-to-end system but has no relational structure, and thus isolates the effect of the supervision. Figure 4.3 shows the decisive difference between the first three models.

![**Figure 4.3.** What a node represents. The MLP receives a panel as part of a single vector, the Object GNN has one node per object, and Attribute GNN A has one node per object and attribute, as the facet model does. The bars show matched accuracy on unseen puzzles after training on 300 and on 6,000 puzzles per layout (Section 5.4).](../figures/what_is_a_node.png)

**Tuning and reference solvers.** For the baselines trained on labels, dropout and weight decay were selected from a grid of 40 runs with the MLP and the Object GNN. The ViT models use common settings for training from scratch. As an upper reference, we include two solvers that are given the rules and choose among the candidates: a template with 41 weights that encodes RAVEN's four rules, and a deterministic program without learnable parameters.

| Model | Object input | Rules given | Access to candidates | Exact symmetries |
|---|---|---|---|---|
| Symbolic references | Labels | Yes | Yes | – |
| Facet model | Labels or `SlotViT` | No | No | Objects, rows 1 and 2, components, attributes |
| Attribute GNN B | Labels | No | No | Objects, rows 1 and 2, components, attributes |
| Attribute GNN A | Labels | No | No | Objects |
| Object GNN | Labels | No | No | Objects |
| MLP | Labels | No | No | None |
| ViT | Images | No | No | None (rows 1 and 2 in one version) |
| Recognizer + Transformer | `SlotViT` | No | No | None |
