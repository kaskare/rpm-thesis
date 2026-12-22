# Chapter 4. Task, data, and models

Building on the renaming criterion (Section 3.2) and the three-way symmetry taxonomy (Section 3.5), this chapter specifies our generative prediction formulation, dataset protocols, slot-based Vision Transformer object recognizer, lifted facet architectures, and PyTorch and symbolic baselines.

## 4.1 Generative panel prediction and evaluation metrics

Whereas standard neural RPM solvers score the eight candidate panels jointly with the context matrix and train via eight-way cross-entropy classification, every learned solver in this thesis performs **candidate-free generative prediction**: given only the context panels, the network predicts a continuous attribute description of the missing panel. Candidate panels are never observed during training and never enter the loss function; they are consulted exclusively at evaluation time to select the nearest neighbour.

**Target panel representation.** Each panel is encoded per structural component. Within a component, the target vector concatenates: (i) the mean encoding of object *type*, *size*, and *colour* across the component's objects; (ii) the object *count* encoding; and (iii) a binary *slot-occupancy* vector over spatial positions. Discrete scalar values $v \in \{0, \dots, M\}$ use a thermometer code of length $M$, activating the first $v$ bits (and all zeros for $v = 0$). On I-RAVEN, thermometer codes use $M = 10$ bits across the four scalar channels alongside 22 universal spatial slots across all seven layouts, yielding a 62-dimensional vector in $[0, 1]^{62}$ per component. On I-RAVEN-X (`center_single`, single component), thermometer codes use $M \in \{10, 50, 100, 1000\}$ bits per attribute.

**Training objective.** Each training sample queries one component of the missing panel (yielding one sample on single-component layouts and two on two-component layouts), trained via mean squared error (MSE) against the ground-truth component vector.

**Evaluation metrics.** We report two complementary accuracies, formatted throughout as `matched (exact)`, e.g. `97.0 (67.6)`:

- **Matched accuracy (%):** Euclidean distance between the generated panel description and each of the eight candidates is summed across components; the prediction counts as correct if the unique nearest candidate is the ground-truth answer (ties count as incorrect; random guessing yields 12.5%). Matched accuracy directly corresponds to standard eight-way benchmark accuracy. Note that on I-RAVEN, averaging attribute codes within multi-object grids leaves 0.9% of puzzles ambiguous even under ground-truth descriptions (99.1% oracle matching ceiling; 100% on I-RAVEN-X).
- **Exact accuracy (%):** The generated continuous vector is rounded and decoded back into discrete object counts, occupied slots, and attribute values, and compared directly against the ground-truth answer panel without consulting candidates.

Exact accuracy is substantially stricter than matched accuracy for two reasons. First, sparse candidate sets allow an approximate prediction to remain closer to the true answer than to any distractor (on 10-column I-RAVEN-X, models can match 85% of puzzles while generating only 15% of panels exactly). Second, under I-RAVEN's grid Constant rule, when an attribute is non-uniform across objects within a panel, the generator samples per-object values randomly as unlabelled noise that no deterministic model can predict, penalising exact decoding while leaving candidate matching unaffected.

Crucially, generative training makes candidate-set shortcut exploitation—the defect that compromised original RAVEN—architecturally impossible across every dataset.

## 4.2 Datasets, splits, and experimental protocol

| Dataset | Total puzzles | Training split | Epoch selection | Unseen development split | Held-out test split |
|---|---|---|---|---|---|
| I-RAVEN (7 layouts) | 10,000 / layout | `train 0–5999` / layout | `val 0–299` / layout | `val 300–1299` (7,000 total) | `test 0–1999` (14,000 total) |
| I-RAVEN-X (per $n, m$) | 10,000 / file | `0–5999` | `6000–6299` | `6300–7299` (1,000) | `8000–9999` (2,000, scored once) |

**Model selection and one-shot testing.** Models train on the training split (or its prefix of $N$ puzzles per layout for sample-efficiency curves). Checkpoints are selected solely by maximum matched accuracy on the disjoint *selection* puzzles (`val 0–299` per layout on I-RAVEN; `6000–6299` on I-RAVEN-X), except on the rule-twin experiments of Chapter 7 where matched accuracy saturates near 100% and selection uses whole-puzzle exact accuracy instead. Development evaluations report performance on the disjoint *unseen* split. Because development splits were inspected repeatedly across the project, all headline I-RAVEN comparisons in Chapter 5 come from a strict one-shot pass over the 14,000-puzzle test split after freezing all architectures and hyperparameters. Likewise, all 187 final I-RAVEN-X, rule-twin, and component-ablation checkpoints from Chapters 5–7 underwent a single post-hoc audit on untouched test indices `8000–9999` (Appendix D.6), confirming every development conclusion within sampling error.

**Statistical replication.** All primary relational models and MLPs on I-RAVEN (both full-data test evaluations and learning curves at 300, 1,000, 3,000, and 6,000 puzzles), low-data component and attribute symmetry ablations, held-out attribute-rule transfer for the facet model and Attribute GNN B, copy-link variants, 10-column column-role and row-fold models, `facet_axis` knowledge models, rule-twin comparisons at 100 and 600 puzzles, and row-recursion templates (`v1`–`v4`) are trained across **three random seeds**, reported as `mean ± sample sd`. Computationally heavy ViT baselines, the recognizer-plus-Transformer control, the other models on the held-out attribute–rule pair, the ablation of weight sharing across values, and 3-column wrong-symmetry controls use a single seed (with three seeds run for the width-64 ViT row-symmetry test at 3,000 puzzles), while unregularised baseline sweeps use two seeds.

**Pre-training data integrity checks.** Prior to model development, three automated sanity checks (`analysis/sanity_checks.py`, Appendix B.4) verified the data pipeline: (i) *slot geometry fix*—I-RAVEN XML files list only occupied grid positions, causing index-based slot assignment in inherited code to corrupt roughly one third of grid puzzles; deriving canonical slots from bounding-box coordinates restores 100% consistency; (ii) zero puzzle overlap across train, validation, and test splits; and (iii) candidate-only shortcut verification (12.5% chance on I-RAVEN versus 90–100% on RAVEN).

## 4.3 Slot-based Vision Transformer object recognizer

Our relational models consume symbolic panel descriptions listing each present object's canonical spatial slot, type, size, and colour. During controlled architectural comparisons, these inputs come directly from ground-truth annotations (*with XML labels*). For end-to-end visual evaluation on I-RAVEN, symbolic panel descriptions—for context panels and candidate panels alike—are predicted from raw $160 \times 160$ greyscale images by a dedicated panel recognizer (`core/frontend/train_vit_recognizer.py`).

**Architecture and training.** To ensure architectural parity with our black-box visual baseline, the recognizer (`SlotViT`) reuses the exact patch-embedding stem and pre-norm Transformer blocks of our baseline ViT (Section 4.6): depth 6, hidden width 64, $16 \times 16$ pixel patches ($10 \times 10 = 100$ patch tokens per panel), totalling 325,718 parameters. Instead of pooling into a single classification token across an entire matrix, `SlotViT` processes a single panel image in isolation (with no access to row or puzzle context) and appends 22 learned slot query tokens—one per universal spatial slot across all seven I-RAVEN layouts—to the 100 patch tokens prior to the first Transformer block. All 22 slot tokens attend jointly across all patches throughout every block, and a single shared linear head maps each output slot state to 22 logits: binary slot occupancy (1) plus categorical distributions over type (5), size (6), and colour (10). Losses (binary cross-entropy on occupancy and cross-entropy on active attributes) are masked to the valid slots of the panel's layout. For full-data evaluation, `SlotViT` trains on panels from the first 2,000 training puzzles per layout (selecting the checkpoint maximising whole-panel exact recognition on selection puzzles); for end-to-end learning curves (Section 5.4), it retrains from scratch on the exact same 300, 1,000, or 3,000 puzzles per layout supplied to the reasoner.

| Evaluation split | Individual panels read 100% correctly | Complete puzzles (all 16 panels exact) |
|---|---|---|
| Unseen validation (7,000 puzzles) | 99.35% | 95.69% |
| Test split (14,000 puzzles) | 99.40% | 95.64% |

Broken down by layout, panel accuracy reaches 100% on `center_single`, `distribute_four`, `left-right`, and `up-down`, 99.99% on `in-out`, 99.92% on `distribute_nine` ($3 \times 3$), and 95.56% on `in-out grid`, where small inner-grid shapes occasionally overlap visual boundaries.

**Interface to the relational reasoner and layout routing.** At inference time, slots with predicted occupancy probability $> 0.5$ instantiate objects assigned their argmax type, size, and colour. Consistent with prior two-stage I-RAVEN pipelines (such as NVSA and PrAE), layout identity (`cfg`) from dataset metadata masks valid layout slots in `SlotViT` (`train_vit_recognizer.py`) and selects one- versus two-component routing in `facet_e2e_eval.py`. To verify that this metadata dependency carries no hidden reasoning advantage, a closed-form linear ridge classifier trained solely on downsampled $16 \times 16$ mean-and-standard-deviation pixel grids of the eight context panels predicts the 7-way constellation identity on **13,991 / 14,000 test puzzles (99.94%)** (100.0% on six of seven layouts and 99.55% on `distribute_nine`). Passing soft uncertainty codes—setting thermometer bit $k$ to $P(\text{value} > k)$—yielded identical validation accuracy (97.13% under both hard and soft decoding) and exposes a zero-vector normalisation sensitivity in the facet template (Section 5.3), so hard argmax decoding is used throughout. Because `SlotViT` trains on ground-truth panel annotations separately from the reasoner, the combined system operates end to end at inference time rather than under joint end-to-end gradient training.

## 4.4 The facet model

Our primary solver, the *facet model* (`core/pynl/bench_hub_grounding.py --template facet`), is a lifted PyNeuraLogic template grounded dynamically per puzzle into an object-attribute computation graph.

**Relational representation.** A puzzle's fact set specifies context panels `p0`–`p7`, their row and column memberships, each panel's objects and component memberships, a binary `samepos` relation linking objects occupying identical spatial slots across panels within the same row, and—for every object $o$ and attribute $a \in \{\text{type}, \text{size}, \text{colour}\}$—a *facet* node initialised with its 10-bit thermometer code $x_{o,a}$. Neither rule labels, arithmetic tables, nor candidate panels appear in the facts.

**Forward computation.** Let $O(p, k)$ denote the set of objects belonging to component $k$ in panel $p$, $c(p) \in \{1, 2, 3\}$ the column of panel $p$, and $N_j(o)$ the objects occupying the same spatial slot as $o$ in column $j$ of $o$'s row. With learnable weight matrices in uppercase, facet layers $\ell \in \{1, 2\}$, and corresponding PyNeuraLogic predicate names in brackets (full printed rules in Appendix C.2), the grounded network computes:

```math
f^{0}_{o,a} &= M^{0} x_{o,a} && \text{[f0]}\\
s^{\ell}_{p,k,a} &= \operatorname*{mean}_{o \in O(p,k)} M^{\ell} f^{\ell-1}_{o,a} && \text{[pv1, pv2]}\\
f^{\ell}_{o,a} &= \operatorname{norm}\Big( S^{\ell} s^{\ell}_{p(o),k(o),a} + T^{\ell} f^{\ell-1}_{o,a} && \text{[f1, f2]}\\
&\qquad\qquad + \sum_{j \ne c(o)} \operatorname*{mean}_{o' \in N_j(o)} U^{\ell}_{c(o)\,j}\, f^{\ell-1}_{o',a} \Big) \\
v_{p,k,a} &= \tanh\Big( A \operatorname*{mean}_{o \in O(p,k)} x_{o,a} + \operatorname*{mean}_{o \in O(p,k)} H f^{2}_{o,a} \Big) && \text{[pt, vF]}\\
r_{\rho,k,a} &= \tanh\big( W_1 v_{p_1,k,a} + W_2 v_{p_2,k,a} + W_3 v_{p_3,k,a} \big) && \text{[rel]}\\
g_{k,a} &= R\, \tfrac{1}{2} \big( r_{\rho_1,k,a} + r_{\rho_2,k,a} \big) && \text{[ctx]}\\
q_{k,a} &= \tanh\big( B_1 v_{p_6,k,a} + B_2 v_{p_7,k,a} + B_0\, g_{k,a} \big) && \text{[ans]}\\
\hat{y}_{a} &= Q\, q_{k^{*},a} + \beta && \text{[oa]}
```

Here $\operatorname{norm}(z) = z / \lVert z \rVert_2$ normalises non-zero vectors to unit length, $\rho_1$ and $\rho_2$ denote the two complete rows $(p_1, p_2, p_3)$, $(p_6, p_7)$ are the two context panels of the question row, and $k^*$ is the queried component. Object count (`number`) enters at the panel level as a fourth attribute via $v_{p,k,\text{number}} = A x_{p,k,\text{number}}$ without per-object facets, while spatial slot occupancy (`occ`, the sum of one-hot object slot vectors within $(p, k)$) passes through a parallel row-reasoning stream (`vP`, `relp`, `ctxp`, `ansp`, `op`) with independent matrices. All five decoded blocks concatenate into a 62-logit output passed through an elementwise sigmoid under MSE loss. (Although the template declares `tanh` on single-rule predicates such as `f0` and `ctx`, PyNeuraLogic's default chain pruning omits unary activations on single-rule groundings; Appendix A.2 documents this behaviour, and the equations above reflect the exact executed graph.)

With layer widths $32 \to 64 \to 128$, the I-RAVEN facet template contains 266,528 learnable parameters. Training uses native per-puzzle Adam ($\text{lr} = 3 \cdot 10^{-4}$) for 80 epochs across all 42,000 I-RAVEN training puzzles jointly (seed-0 selection picks epoch 55). Figure 4.1 depicts the grounded computation graph on a $2 \times 2$ grid puzzle.

![**Figure 4.1.** Grounded computation graph of the facet model on the puzzle of Figure 2.1. Every object instantiates one facet node per attribute, exchanging messages with its panel summary and with same-slot objects in other columns of its row via column-pair matrices $U_{ij}$. Complete rows aggregate panels via column matrices $W_1, W_2, W_3$, pool symmetrically through shared matrix $R$, and combine with question-row panels $(3, 1)$ and $(3, 2)$ via $B_0, B_1, B_2$. Spatial slot indices remain vector attributes rather than graph nodes.](../figures/facet_graph.png)

**Built-in symmetries and structural priors.** Because objects, complete rows, components, and attributes appear in weighted rules solely as logical variables, Theorem 3.1 guarantees exact invariance or equivariance under five transformations (verified numerically at random initialisation):

| Unnamed entity | Resulting built-in symmetry | Max random-weight discrepancy |
|---|---|---|
| Objects (`O`) | Arbitrary permutation of objects within any panel | 8·10⁻¹⁶ |
| Complete rows (`Rw`) | Exchange of context rows 1 and 2 | 3·10⁻¹⁶ |
| Components (`C`) | Exchange of components `k0` $\leftrightarrow$ `k1` (attribute channels) | 0 |
| Attributes (`A`) | Permutation of type, size, and colour (with output blocks) | 0 |
| Candidates | Arbitrary permutation of answer candidates (unobserved) | 0 |

Conversely, naming column constants `c1, c2, c3` intentionally breaks column-exchange invariance (random-weight discrepancy $0.5\text{--}1.0$) to preserve directional progressions, while dense projection of the 22-slot occupancy vector means spatial grid reflections must be learned rather than guaranteed. Summarised as domain priors, the template assumes that panels are unordered sets of objects, attributes evolve via shared relational mechanisms along ordered rows, ordered values map smoothly via thermometer codes, identical rules govern all rows of a puzzle, and same-slot objects correspond across columns.

## 4.5 Controlled model variants

Chapters 6 and 7 modify one structural or relational choice at a time relative to the base template:

- **Symmetry-breaking ablations (`labels` and `separate weights`, Sections 6.1–6.3).** As derived in Section 3.4, `--label-components` and `--label-attributes` inject fixed one-hot constant identifiers (+320 or +512 weights) while retaining shared rule matrices, whereas `--per-comp-weights` and `--per-attr-weights` duplicate every rule per constant, evaluated both at full layer widths and narrowed to match the symmetric parameter count (265,532 and 288,214 weights).
- **Gated copy links (Section 6.5; Appendix C.5).** To support identity and permutation rules (Constant and Distribute) whose answers appear verbatim in context panels, `--copy-links` adds sigmoid-gated skip connections from context panel codes directly to output logits (initialised closed with gate bias $-6$). *Per-panel gates* assign independent gate weights to each named panel `p0`–`p7` (breaking row-1/row-2 symmetry), whereas *content gates* (`--copy-gates content`) compute gate activations from panel features with weights shared across complete rows (preserving exact row-exchange invariance).
- **Column roles (Section 6.6; Appendix C.4).** On 10-column I-RAVEN-X, `--columns roles` replaces named columns `c1`–`c10` (1,411k weights) with three role predicates (`first`, `mid`, `last`; 288k weights), averaging across all eight middle columns and enforcing exact $S_8$ operand-order invariance.
- **Deliberately misspecified symmetries (Section 6.7).** On $3 \times 3$ I-RAVEN-X (`0–10`), `--columns tie12` ties columns 1 and 2 symmetrically (an out-of-support symmetry breaking Progression direction), while `--fold-values` assigns identical input codes to $v$ and $10 - v$ (a conflicting reflection symmetry).
- **The value-axis testbed (Section 6.2 and Chapter 7).** Under thermometer codes, distinct value levels bind to distinct input weights, forcing `"2 above 17"` and `"2 above 33"` to be learned separately. In `core/pynl/value_axis.py`—scoped to single-object (`center_single`) I-RAVEN-X puzzles, where each panel contains exactly one object so indicator facts `x(P, A, U)` (value `1.0` at the observed value `U`, omitted otherwise) can index panels `P` directly without colliding across objects—discrete values `v0`–`v50` become unnamed logical constants linked by signed offset facts `off(U, V, k)` ($V = U + k$), turning rules of the form `h(P, A, V) :- x(P, A, U), off(U, V, k)` into exact 1D value convolutions that can run zero-shot on wider domains ($0\text{--}100$). Without `plus` facts the model is exactly equivariant to uniform shifts ($10^{-16}$ random-weight discrepancy); with them it is not, because `plus` ties the values to a zero (Section 3.3). Because the full value-axis solver also includes domain-engineered rule primitives (running sums via `plus(U, W, V)`, distinct-value counts, and last-panel offsets), it serves strictly as an internal controlled testbed compared only against its own ablations: per-value separate weights (`--per-value`, 335k vs. 10.8k weights), learned walks over `plus` facts without engineered sums (`--learned-plus`), and unit-scaled ring kernels (`--scale pow2|step`, Section 7.7).
- **Unnamed value constants inside the main facet model (`facet_axis`, Section 7.9).** `core/pynl/facet_axis.py` transplants *only* unnamed value constants and a local $\pm 2$ offset kernel into the column-roles facet architecture—retaining object-indexed indicator facts `x(O, A, U)` linked to panels via `obj(P, O)` so multiple objects in a panel never collide, while omitting the multi-object `number` and 22-slot `occ` streams on single-object `center_single` I-RAVEN-X—with zero hand-crafted counts or rule features, evaluating every facet layer, role message, row summary, and softmax value readout uniformly across values, both without `plus` (277k weights, strictly shift-equivariant) and with learned `plus` walks (359k weights).

## 4.6 PyTorch and symbolic baselines

To ensure strictly fair architectural comparisons, all neural baselines (`core/baselines/train_baseline.py`) train in PyTorch on the exact same generative 62-output MSE task, splits, selection protocol, and evaluation metrics as the facet model—enforced at startup by an automated assertion verifying target and decoded-answer equivalence to $10^{-6}$ against PyNeuraLogic's data pipeline (Appendix B.1)—and are sized to match the facet model's ~265k parameter budget on I-RAVEN:

| Model | Input representation | Built-in parameter sharing / symmetries |
|---|---|---|
| **MLP** | Concatenated vector of all 8 context panels $\times$ 22 slots (occupancy + 3 codes) | None |
| **Object GNN** | All-to-all message passing over object nodes labelled with row, column, slot, and component | Object permutation invariance |
| **Attribute GNN A** | Message passing on the facet model's `(object, attribute)` graph with absolute row, column, component, attribute, and slot labels | Object permutation invariance (shared weights, broken symmetry via labels) |
| **Attribute GNN B** | All-to-all message passing over the queried component's `(object, attribute)` graph using purely *relative* labels (complete vs. question row, 3-bit column role `first`/`mid`/`last`, no absolute component/attribute IDs) | Full facet symmetries: objects, rows $1 \leftrightarrow 2$, components, attributes |
| **ViT (width 64 / 224)** | All 8 context panel images downsampled to $80 \times 80$ pixels ($5 \times 5 = 25$ patches of $16 \times 16$ per panel; 200 tokens total), tiled into one image grid (335k / 3,753k weights); matched against ground-truth XML candidate vectors | Spatial patch-filter sharing |
| **ViT (rows built in)** | Same $80 \times 80$-panel visual backbone, pooling complete-row representations as an unordered set (323k / 3,709k) | Spatial patches + rows $1 \leftrightarrow 2$ |
| **Recognizer + Transformer** | Frozen or fine-tuned `SlotViT` panel recognizer ($160 \times 160$ pixels; Section 4.3) feeding a 6-layer Transformer over $8 \times 22$ unmasked slot states (width 64: 309k reasoner + 326k recognizer; width 224: 3,661k) | Panel-level patch sharing only (supervision control) |

**Isolating granularity, symmetry, and framework.** Attribute GNNs A and B form a controlled bridge between our unstructured baselines and PyNeuraLogic: comparing the Object GNN against Attribute GNN A isolates *graph granularity* (object nodes vs. object-attribute nodes); comparing A against B isolates *exact symmetry* (absolute vs. relative node identifiers at identical weight sharing); and comparing B against the PyNeuraLogic facet model isolates *implementation framework*. Similarly, the Recognizer + Transformer baseline receives the exact same dense object supervision and test-time `SlotViT` predictions as the end-to-end facet pipeline while removing relational graph structure.

**Optimisation and reference ceilings.** Symbolic-input PyTorch baselines train with AdamW for 300 epochs using regularisation selected on a 40-run MLP/Object-GNN validation grid (weight decay 0.5, cosine learning-rate decay, gradient clipping, plus LayerNorm in the MLP; unregularised counterparts and $4\times\text{--}64\times$ capacity sweeps are also reported). ViT baselines use standard from-scratch Transformer hyperparameters ($\text{lr} = 5 \cdot 10^{-4}$, weight decay 0.05, warmup + cosine decay, dropout 0.1; Appendix F.3 documents an 8-run gradient-accumulation scheduler bug discovered and rerun cleanly). Finally, two *rules-given symbolic references* establish the upper performance ceiling on I-RAVEN when rule definitions and candidates are supplied explicitly: a 41-weight PyNeuraLogic template encoding RAVEN's four logical rules (`core/pynl/pynl_symbolic.py`) and a zero-parameter deterministic Python solver (`core/pynl/rpm_reference_solvers.py`).

| Model family | Object inputs | Rules given | Sees candidates | Exact built-in puzzle symmetries |
|---|---|---|---|---|
| Symbolic references | XML labels (or ResNet-18) | Yes | Yes | – |
| Facet model | XML labels or `SlotViT` | No | No | Objects, rows $1 \leftrightarrow 2$, components, attributes |
| Attribute GNN B | XML labels | No | No | Objects, rows $1 \leftrightarrow 2$, components, attributes |
| Attribute GNN A | XML labels | No | No | Objects |
| Object GNN | XML labels | No | No | Objects |
| MLP | XML labels | No | No | None |
| ViT | Context pixels (target labels) | No | No | Patch projection only (+ rows $1 \leftrightarrow 2$ in row-set variant) |
| Recognizer + Transformer | `SlotViT` (trained on object labels) | No | No | None beyond panel-level `SlotViT` |
