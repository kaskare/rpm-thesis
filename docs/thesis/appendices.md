# Appendices

These eight appendices document: (A) silent PyNeuraLogic execution and cluster pitfalls encountered during development; (B) automated data and cross-framework verification checks; (C) exact printed PyNeuraLogic templates for the facet architecture and its primary variants; (D) complete numerical result tables across validation and one-shot test splits; (E) the failure of models with pooling to transfer to other row lengths, followed by no-pooling `next`-chain recursion (`v1`–`v4`); (F) commands, SLURM scripts, and archive structure required to reproduce every experiment; (G) technical details that the main text leaves out; and (H) the I-RAVEN-Weave dataset with first results.

Reporting conventions match the main text: cells display `matched % (exact %)`, evaluating unseen validation splits (`val 300–1299` per layout on I-RAVEN; `6300–7299` on I-RAVEN-X) unless marked *test* (`test 0–1999` on I-RAVEN; `8000–9999` on I-RAVEN-X), with epochs always selected on disjoint selection splits (`val 0–299` or `6000–6299`).

## Appendix A. PyNeuraLogic pitfalls

All lifted models in this thesis run on PyNeuraLogic 0.9.2 atop the Java Virtual Machine (JVM) on CPU nodes. Five subtle framework and cluster behaviours caused silent training or grounding failures without informative error messages; each is documented below with its symptom, root cause, and code-level fix, followed by smaller API traps in Section A.6.

### A.1 Isomorphic value compression must be disabled for native training

**Symptom.** In symbolic templates with fixed logical rules and learnable rule weights (Section 5.1), native training accuracy collapsed and certain candidate scores remained completely stationary throughout training without raising warnings.

**Cause.** PyNeuraLogic's default `Settings(iso_value_compression=True)` merges grounded neurons whose *initial forward activations* are numerically identical—an inference-time graph-compression pass. Under uniform weight initialisation, a candidate's initial score can coincide numerically with a constant unit fact, causing the compressor to merge the candidate's output neuron permanently into the constant fact neuron and freeze it across all subsequent gradient updates.

**Fix.** Every native PyNeuraLogic build call explicitly disables isomorphic value compression (`core/pynl/bench_hub_grounding.py`, `value_axis.py`, `facet_axis.py`, `pynl_symbolic.py`, `facet_stream.py`, and evaluation scripts):

```python
model.build(Settings(optimizer=Adam(lr=args.lr), error_function=MSE(), iso_value_compression=False))
```

(PyNeuraLogic's PyTorch module wrapper `neuralogic.nn.torch_function.NeuraLogic` already disables this flag internally, explaining why the defect arises exclusively during native JVM training.)

### A.2 Chain pruning strips unary activations from single-rule ground atoms

**Symptom.** Declaring an elementwise nonlinearity on a predicate, such as `(R.rel / 3) | tanh`, silently executes as an identity transformation whenever that ground atom receives input from only a single grounded rule neuron.

**Cause.** Default `chain_pruning=True` contracts any non-query atom neuron in the grounded computation graph that has in-degree 1 from rule neurons, discarding its attached activation function. Crucially, pruning operates on the *grounded* graph rather than template syntax: a predicate defined by two template rules of which only one grounds on a specific puzzle—or a single rule aggregated across multiple variable bindings (which still feeds the head atom through one aggregation neuron)—loses its activation. Controlled verification on minimal toy templates confirmed that `tanh` is dropped whenever `chain_pruning=True` sees a single incoming rule neuron and preserved once the linear sum is split across two groundable rules.

**Fix.** Because disabling chain pruning globally degraded runtime without improving early architectures, our templates retain `chain_pruning=True` and explicitly split critical nonlinear sums across two always-grounding rules. In the facet template (Appendix C.2), `rel`, `ans`, `relp`, and `ansp` split their three-term sums across two rules so their `tanh` nonlinearities survive—preventing everything above `vF` from collapsing into a single linear projection incapable of conditioning question-row combinations on complete-row context. Copy gates (`gate`) and row-fold recurrences (`acc`) use the same two-rule split to preserve `sigmoid` and `tanh`. Conversely, single-rule atoms (`f0`, `pv1`, `pv2`, `ctx`, `vP`, `ctxp`, and `vF` on `number`, whose facet branch does not ground) execute linearly in all reported experiments, matching the exact equations printed in Section 4.4.

### A.3 Unweighted body selector atoms inject +1.0 unless marked hidden

**Symptom.** Early seven-layout facet runs lagged severely on $2 \times 2$ and $3 \times 3$ grids despite performing well on `in-out grid`, predicting fixed default slot patterns insensitive to spatial object translations.

**Cause.** Under LRNN semantics, an unweighted body atom contributes its numeric truth value (`1.0`) additively to the rule body's sum. Writing structural grounding selectors as visible atoms (reproducible via `--visible-selectors`),

```
occ(P, C) :- obj(P, O), ocomp(O, C), pos(O). [transformation=identity, aggregation=sum]
```

added `1.0 + 1.0 = 2.0` to *every* entry of the 22-slot vector `pos(O)` per object, drowning out one-hot slot positions behind object-count offsets (whereas mean-aggregated attribute rules merely absorbed a harmless constant shift).

**Fix.** All purely structural grounding predicates (`obj`, `ocomp`, `samepos`, `col`, `row`, `row3`, `full`, `qcomp`) are declared hidden via `R.hidden.obj(...)` (rendered with a leading `*` in Appendix C; safe from PyNeuraLogic 0.9.2 onward), lifting three-grid matched accuracy immediately from 76.9% to 92.4%. Only the scalar bias fact `puzzle(G)` remains visible and weighted.

### A.4 Pinning the Java runtime and isolating site-packages on compute nodes

**Symptom.** SLURM batch jobs that launch cleanly on the cluster login node crash immediately on `amd` compute nodes with JPype's `JVMNotFoundException` or import conflicting user-installed Python packages.

**Cause.** `ml load Java/21` silently leaves `JAVA_HOME` unset on `amd` compute nodes, and `~/.local/lib/python3.11/site-packages` shadows the `pynl` conda environment.

**Fix.** Every PyNeuraLogic SLURM script explicitly pins `JAVA_HOME` and disables user site-packages:

```bash
source /mnt/appl/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh && conda activate pynl
export PYTHONNOUSERSITE=1 JAVA_HOME=/mnt/appl/software/Java/21.0.8 && export PATH=$JAVA_HOME/bin:$PATH
```

### A.5 JVM grounding heap scaling

**Symptom.** Large multi-layout or wide-range runs terminate with `OutOfMemoryError` during dataset grounding prior to epoch 1 (e.g. $3 \times 10$ `0–1,000` exceeding 180 GB), and interactive Jupyter kernels are killed on shared login nodes.

**Cause.** Native PyNeuraLogic grounds every training puzzle into an explicit Java object graph and retains the full grounded dataset in JVM heap memory across epochs, updating parameters sequentially one puzzle at a time without mini-batch tensorisation (up to 12 MB per grounded wide puzzle, or 26 MB in `facet_axis`).

**Fix.** Scripts configure the JVM heap ceiling explicitly via `neuralogic.set_max_memory_size(...)` (`--jvm-gb`) paired with matching SLURM memory allocations:

| Workload | Requested / peak RAM | Wall-clock time |
|---|---|---|
| Facet + copy links, I-RAVEN-X $3 \times 10$, `0–1,000` (5,426k weights) | 420 GB / 344 GB | 16.3 h |
| Facet + content gates, I-RAVEN, all 7 layouts | 420 GB / 327 GB | 15.0 h |
| Row fold, I-RAVEN-X $3 \times 10$, `0–50` | 160 GB / 71 GB | 5.0 h |

Multi-checkpoint evaluation jobs spawn a fresh Python/JVM process per checkpoint; and notebooks execute exclusively on compute nodes via `sbatch ... jupyter nbconvert --execute`.

### A.6 Additional API constraints

- **Weighted embedding facts:** Learnable constant embeddings must be declared as weighted facts; unweighted declarations fail to ground silently and report missing query atoms.
- **Unique sample query atoms:** Distinct samples sharing an identical query atom name are silently merged by the dataset builder; every sample must bind a unique puzzle/component query identifier `G`.
- **Single `build_dataset` invocation:** `model.build_dataset(...)` may be called only once per built model instance.
- **Grounder-ordered concatenation:** `Aggregation.CONCAT` orders inputs according to the grounder's internal constant discovery order rather than lexical or rule order.
- **Additive rule heads:** Multiple rules sharing the same head predicate sum their outputs prior to head activation.
- **Zero-vector discontinuity under `Transformation.NORM`:** Unit $L_2$ normalisation maps `0 -> 0` while rescaling any non-zero vector (such as `1e-6`) to norm `1.0`. Because value `0` uses an all-zero thermometer vector in bias-free facet layers, continuous perceptual probabilities near zero flip latent directions unless thresholded cleanly (Section 5.3).

---

## Appendix B. Data and baseline verification checks

### B.1 Cross-environment target and parameter equivalence

Because PyTorch baselines execute in a separate GPU environment (`nvsa`, Python 3.7, PyTorch 1.11) without PyNeuraLogic installed, `data_prep/prepare_baseline_data.py` exports parsed puzzles, split indices, exact PyNeuraLogic template parameter counts, and two reference arrays computed directly by `bench_hub_grounding.py` on the first 20 puzzles of every split: `check_target` (62-float ground-truth component targets) and `check_spec` (decoded integer occupancy and attribute-value histograms).

At startup, `core/baselines/train_baseline.py` recomputes targets and decoded specifications independently from the exported arrays and aborts unless targets match within $10^{-6}$, decoded answers match identically, and instantiated PyTorch parameter counts match their target sizing (verified across all 102 PyTorch checkpoints). One generator edge case is handled explicitly: I-RAVEN-X's Distribute rule occasionally draws the upper boundary value $m$ inclusive (11 values on `0–10`, 51 on `0–50`), one unit beyond nominal $m$-bit codes. While thermometer codes remain distinct so candidate matching is never affected, an early array-indexing overflow in the exact decoder wrote boundary value $m$ into the adjacent attribute's count slot, artificially capping I-RAVEN-X exact scores at 95.6% ($3 \times 3$) and 98.4% ($3 \times 10$). Fixing this decoder on 8 November 2026 and rescoring saved checkpoints raised $3 \times 3$ plain facet exact accuracy from 92.7% to 97.0% while shifting $3 \times 10$ cells by $\le 0.6$ points (candidate matching, epoch selection, and per-rule exact scores were unaffected). Finally, `core/baselines/test_eval.py` verifies puzzle-alignment parity between image and label archives and requires exact reproduction of logged validation scores prior to running the single test pass.

### B.2 Generator transformation mechanics

Complementing the empirical rule-survival table in Section 3.5 (`analysis/dataset_symmetry_check.py`), direct inspection of the I-RAVEN and I-RAVEN-X generator code explains why each transformation is a data symmetry, an extrinsic task symmetry, or a conflict:

- **Context row exchange (`r1` $\leftrightarrow$ `r2`).** In I-RAVEN and 3-column I-RAVEN-X, rows are sampled independently from shared rule parameters and Distribute Three chooses cyclic shift direction ($\pm 1$) equiprobably, making row exchange an exact data symmetry (modulo a minor rejection-sampling pass on I-RAVEN colour Arithmetic ensuring `+` and `-` remain distinguishable). On 10-column I-RAVEN-X, however, the generator constructs Distribute rows by rotating row 1 cyclically by a fixed step; swapping rows 1 and 2 destroys that constant-step progression across rows (0% generator probability) while leaving the missing multiset value in row 3 unchanged—creating the task-valid extrinsic gap exploited by address-based shortcuts in Section 6.5.
- **Column permutations.** Permuting columns destroys directional Progression everywhere. On Arithmetic, addition is commutative across columns 1 and 2 ($3 \times 3$, ~50–55% survival corresponding to `+` instances) and across all eight middle columns `c2`–`c9` ($3 \times 10$, 100% survival for both `+` and `-`), yet the operands of I-RAVEN-X are distributed differently in every column (zeros fall from 79% in the first operand to about 55% in the later ones, and the last operand is never zero), making middle-column permutation an extrinsic task symmetry (Section 6.6).
- **Value reflection ($v \mapsto v_{\max} - v$).** Equality (Constant, Distribute) and constant-step order (Progression) survive reflection with reflected answers, creating direct label conflicts, whereas zero-anchored Arithmetic breaks completely (0% survival).
- **Full row reversal and spatial grid symmetries.** Reversing all columns maps Progression step $d \mapsto -d$ and addition to subtraction, but moves the blank cell out of the final column (applicable only to masked any-cell completion models, and invalid for non-invertible slot set union). On multi-object grids, Position Progression steps cyclically in row-major reading order, surviving only cycle-preserving grid automorphisms ($180^\circ$ rotation on $3 \times 3$; horizontal/vertical flips and $180^\circ$ rotation on $2 \times 2$), whereas set-based position rules survive arbitrary slot permutations.
- **Attributes, components, and nuisance orientation.** In I-RAVEN-X, size and colour share identical sampling functions and uniform rule priors (exact data symmetry), whereas type excludes Arithmetic (Section B.3); in I-RAVEN, domain sizes differ across type (5), size (6), and colour (10), and size Arithmetic includes a $+1$ index offset. Paired `left-right` and `up-down` components follow identical distributions (exact data symmetry), whereas `in-out` outer shapes are constrained to be large and white (task symmetry only). Finally, object `Angle` is purely random noise and omitted from symbolic facts, guaranteeing exact orientation invariance.

### B.3 Attribute–rule frequencies in I-RAVEN-X

Counting rule assignments across I-RAVEN-X training puzzles `0–5999` (`3 × 10`, `0–50`) confirms that `size` and `colour` each draw Constant, Progression, Distribute, and Arithmetic with uniform ~25% probability, whereas `type` never carries Arithmetic and draws each of the remaining three rules with ~33.3% probability. Consequently, weight sharing across `(type, size, colour)` pools 2 attributes per puzzle on Arithmetic and 3 attributes per puzzle on non-Arithmetic rules—yielding the exact $2\times$ and $2\text{--}3\times$ sample multipliers verified empirically in Section 6.2.

### B.4 Pre-training data sanity suite

Three automated checks with negative controls (`analysis/sanity_checks.py`) preceded all experiments: (i) bounding-box canonical slot extraction (`core/gnn/data.py`), repairing the XML list-index bug that rendered ~33% of multi-object grid puzzles unsolvable; (ii) hash verification confirming zero duplicate puzzles across splits and uniform 12.5% target-index balance; and (iii) pixel-to-XML consistency alongside candidate-only classifier baselines (confirming 12.5% chance on I-RAVEN vs. 90–100% shortcut exploitation on RAVEN).

---

## Appendix C. The facet template

Printed directly from `core/pynl/bench_hub_grounding.py` in the main I-RAVEN configuration (widths `32, 64, 128`, 10-bit thermometer codes, 22 slots, 266,528 learnable parameters) via:

```bash
python3 -c "import sys; sys.path.insert(0, 'core/pynl'); import bench_hub_grounding as B; \
print(B.build_facet_template(32, 2, widths=[32, 64, 128]))"
```

### C.1 Syntax summary

- `h(X, Y) :- b1, b2.` defines a Horn rule with uppercase logical variables and lowercase constants.
- `{m, n} b(...)` left-multiplies $n$-vector atom `b` by a learnable $m \times n$ matrix; unweighted visible atoms add their raw value.
- `*b(...)` denotes a hidden grounding selector atom that constrains variable bindings without contributing numerically to the sum (Appendix A.3).
- `[aggregation=avg|sum]` specifies how multiple variable groundings sharing a head atom are pooled (`avg` is the library default); multiple distinct rules sharing a head predicate are summed.
- `h/k [transformation=tanh|norm|sigmoid|identity]` sets the activation on $k$-ary predicate `h` (active whenever more than one rule neuron feeds the grounded atom under chain pruning; Appendix A.2).
- `[combination=concat|elproduct]` replaces additive body combination with vector concatenation or Hadamard product.

Per-puzzle input facts comprise: `fv(O, A)` (10-bit thermometer code of object `O` on attribute `A`), `nm(P, C)` (10-bit object-count code for component `C` in panel `P`), `pos(O)` (22-bit one-hot slot of `O`), structural memberships `obj(P, O)` and `ocomp(O, C)`, within-row slot alignment `samepos(O1, O)`, column markers `col(P, c1|c2|c3)`, complete-row triples `row(Rw, P1, P2, P3)` with `full(Rw)`, question-row context pair `row3(P1, P2)`, target component selector `qcomp(G, C)`, and unit bias fact `puzzle(G) = 1.0`.

### C.2 Main I-RAVEN facet template

```
f0(O, A) :- {32, 10} fv(O, A).
f0/2 [transformation=tanh]
pv1(P, C, A) :- *obj(P, O), *ocomp(O, C), {64, 32} f0(O, A). [aggregation=avg]
f1(O, A) :- *obj(P, O), *ocomp(O, C), {64, 64} pv1(P, C, A).
f1(O, A) :- *samepos(O1, O), *obj(P, O), *col(P, c1), *obj(Q, O1), *col(Q, c2), {64, 32} f0(O1, A). [aggregation=avg]
f1(O, A) :- *samepos(O1, O), *obj(P, O), *col(P, c1), *obj(Q, O1), *col(Q, c3), {64, 32} f0(O1, A). [aggregation=avg]
f1(O, A) :- *samepos(O1, O), *obj(P, O), *col(P, c2), *obj(Q, O1), *col(Q, c1), {64, 32} f0(O1, A). [aggregation=avg]
f1(O, A) :- *samepos(O1, O), *obj(P, O), *col(P, c2), *obj(Q, O1), *col(Q, c3), {64, 32} f0(O1, A). [aggregation=avg]
f1(O, A) :- *samepos(O1, O), *obj(P, O), *col(P, c3), *obj(Q, O1), *col(Q, c1), {64, 32} f0(O1, A). [aggregation=avg]
f1(O, A) :- *samepos(O1, O), *obj(P, O), *col(P, c3), *obj(Q, O1), *col(Q, c2), {64, 32} f0(O1, A). [aggregation=avg]
pv1/3 [transformation=tanh]
f1(O, A) :- {64, 32} f0(O, A).
f1/2 [transformation=norm]
pv2(P, C, A) :- *obj(P, O), *ocomp(O, C), {128, 64} f1(O, A). [aggregation=avg]
f2(O, A) :- *obj(P, O), *ocomp(O, C), {128, 128} pv2(P, C, A).
f2(O, A) :- *samepos(O1, O), *obj(P, O), *col(P, c1), *obj(Q, O1), *col(Q, c2), {128, 64} f1(O1, A). [aggregation=avg]
f2(O, A) :- *samepos(O1, O), *obj(P, O), *col(P, c1), *obj(Q, O1), *col(Q, c3), {128, 64} f1(O1, A). [aggregation=avg]
f2(O, A) :- *samepos(O1, O), *obj(P, O), *col(P, c2), *obj(Q, O1), *col(Q, c1), {128, 64} f1(O1, A). [aggregation=avg]
f2(O, A) :- *samepos(O1, O), *obj(P, O), *col(P, c2), *obj(Q, O1), *col(Q, c3), {128, 64} f1(O1, A). [aggregation=avg]
f2(O, A) :- *samepos(O1, O), *obj(P, O), *col(P, c3), *obj(Q, O1), *col(Q, c1), {128, 64} f1(O1, A). [aggregation=avg]
f2(O, A) :- *samepos(O1, O), *obj(P, O), *col(P, c3), *obj(Q, O1), *col(Q, c2), {128, 64} f1(O1, A). [aggregation=avg]
pv2/3 [transformation=tanh]
f2(O, A) :- {128, 64} f1(O, A).
f2/2 [transformation=norm]
pt(P, C, A) :- *obj(P, O), *ocomp(O, C), fv(O, A). [transformation=identity, aggregation=avg]
pt(P, C, number) :- nm(P, C). [transformation=identity]
pt/3 [transformation=identity]
vF(P, C, A) :- {128, 10} pt(P, C, A).
vF(P, C, A) :- *obj(P, O), *ocomp(O, C), {128, 128} f2(O, A). [aggregation=avg]
vF/3 [transformation=tanh]
rel(Rw, C, A) :- *row(Rw, P1, P2, P3), {128, 128} vF(P1, C, A), {128, 128} vF(P2, C, A).
rel(Rw, C, A) :- *row(Rw, P1, P2, P3), {128, 128} vF(P3, C, A).
ctx(C, A) :- *full(Rw), {128, 128} rel(Rw, C, A). [aggregation=avg]
ans(C, A) :- *row3(P1, P2), {128, 128} vF(P1, C, A), {128, 128} vF(P2, C, A).
ans(C, A) :- {128, 128} ctx(C, A).
oa(G, A) :- {10, 1} puzzle(G), *qcomp(G, C), {10, 128} ans(C, A).
rel/3 [transformation=tanh]
ctx/2 [transformation=tanh]
ans/2 [transformation=tanh]
oa/2 [transformation=identity]
occ(P, C) :- *obj(P, O), *ocomp(O, C), pos(O). [transformation=identity, aggregation=sum]
occ/2 [transformation=identity]
vP(P, C) :- {32, 22} occ(P, C).
vP/2 [transformation=tanh]
relp(Rw, C) :- *row(Rw, P1, P2, P3), {64, 32} vP(P1, C), {64, 32} vP(P2, C).
relp(Rw, C) :- *row(Rw, P1, P2, P3), {64, 32} vP(P3, C).
relp/2 [transformation=tanh]
ctxp(C) :- *full(Rw), {64, 64} relp(Rw, C). [aggregation=avg]
ctxp/1 [transformation=tanh]
ansp(C) :- *row3(P1, P2), {128, 32} vP(P1, C), {128, 32} vP(P2, C).
ansp(C) :- {128, 64} ctxp(C).
ansp/1 [transformation=tanh]
op(G) :- {22, 1} puzzle(G), *qcomp(G, C), {22, 128} ansp(C).
op/1 [transformation=identity]
out(G) :- oa(G, type), oa(G, size), oa(G, color), oa(G, number), op(G). [transformation=identity, combination=concat]
out/1 [transformation=sigmoid]
```

### C.3 Rule-by-rule walkthrough

- **Facet message passing (`f0` $\to$ `f1` $\to$ `f2`):** `f0(O, A)` embeds each object's 10-bit attribute code into $\mathbb{R}^{32}$ using a single matrix shared across all attributes `A`. At layer 1 (`32 -> 64`), `pv1(P, C, A)` averages facet states within panel-component `(P, C)`, and `f1(O, A)` sums (i) that panel summary, (ii) six ordered column-pair messages across `samepos` partners in the same row, and (iii) a residual projection, followed by unit $L_2$ normalisation (`norm`). Layer 2 (`pv2`, `f2`) repeats the identical block from width 64 to 128.
- **Panel-component summaries (`pt`, `vF`):** `pt(P, C, A)` computes the unweighted mean thermometer code across objects in `(P, C)` (matching the target format directly; for `number`, `nm(P, C)` provides the count code), and `vF` combines a linear projection of `pt` with the mean of `f2` under `tanh`.
- **Row induction and answer decoding (`rel`, `ctx`, `ans`, `oa`):** `rel` combines the three column embeddings of each complete row (split across two rules to retain `tanh`; Appendix A.2); `ctx` averages `rel` across complete rows `full(Rw)`; `ans` combines question-row panels `row3(P1, P2)` with `ctx` under `tanh`; and `oa` projects to 10 output logits with a per-bit threshold bias from `puzzle(G)`.
- **Parallel position stream (`occ` $\to$ `op`) and concatenation (`out`):** `occ` sums one-hot object slots per component and processes them through parallel row layers (`vP`, `relp`, `ctxp`, `ansp`, `op`) into 22 slot logits, concatenated with the four scalar attribute blocks under an output `sigmoid`. Because no rule names an object, complete row, component, or `(type, size, colour)` inside the reasoning layers (only `out` orders output blocks and `pt` binds `number`), Theorem 3.1 guarantees all symmetries listed in Section 4.4.

### C.4 Column roles and row fold (I-RAVEN-X)

Replacing named column indices with `col(P, first|mid|last)` yields **column roles** (Section 6.6), pooling all eight interior columns identically to enforce $S_8$ operand-order invariance across arbitrary row lengths:

```
f1(O, A) :- *samepos(O1, O), *obj(P, O), *col(P, first), *obj(Q, O1), *col(Q, mid), {64, 32} f0(O1, A). [aggregation=avg]
    (plus the remaining five ordered role pairs in f1 and f2)
rel(Rw, C, A) :- *full(Rw), *inrow(P, Rw), *col(P, first), {128, 128} vF(P, C, A). [aggregation=avg]
rel(Rw, C, A) :- *full(Rw), *inrow(P, Rw), *col(P, mid), {128, 128} vF(P, C, A). [aggregation=avg]
rel(Rw, C, A) :- *full(Rw), *inrow(P, Rw), *col(P, last), {128, 128} vF(P, C, A). [aggregation=avg]
ans(C, A) :- *inrow(P, r3), *col(P, first), {128, 128} vF(P, C, A). [aggregation=avg]
ans(C, A) :- *inrow(P, r3), *col(P, mid), {128, 128} vF(P, C, A). [aggregation=avg]
```

The **row fold** (Appendix E.1) retains role-based `f1`/`f2` messages but replaces `rel` and `ans` pooling with a recurrent state `acc` unrolled along `next(P, Q)` up to the question row's final context panel `qlast(P)` (trading operand commutativity for step-by-step translation invariance):

```
acc(P, C, A) :- *col(P, first), {128, 128} vF(P, C, A).
acc(Q, C, A) :- *next(P, Q), {128, 128} acc(P, C, A).
acc(Q, C, A) :- *next(P, Q), {128, 128} vF(Q, C, A).
rel(Rw, C, A) :- *full(Rw), *inrow(P, Rw), *col(P, last), {128, 128} acc(P, C, A).
rel(Rw, C, A) :- *full(Rw), *inrow(P, Rw), *col(P, first), {128, 128} vF(P, C, A).
ans(C, A) :- *qlast(P), {128, 128} acc(P, C, A).
acc/3 [transformation=tanh]
```

### C.5 Content-gated copy links

Content-gated copy links (Section 6.5) append direct gated skip connections from $\pm 4$-scaled context panel codes `pc(P, C, A)` into `oa(G, A)`, computing sigmoid gates via Hadamard products of `ans(C, A)` and `vF(P, C, A)` initialised at bias `-6.0` with panel `P` left unnamed so complete rows remain strictly interchangeable (unlike per-panel gates `gate(p0, C, A)`, which name panel addresses):

```
gate(P, C, A) :- {10, 128} ans(C, A), {10, 128} vF(P, C, A), *inrow(P, Rw), *full(Rw). [combination=elproduct]
gate(P, C, A) :- [-6.0, -6.0, -6.0, -6.0, -6.0, -6.0, -6.0, -6.0, -6.0, -6.0] puzzle(G), *qcomp(G, C), *pc(P, C, A), *inrow(P, Rw), *full(Rw).
gate(P, C, A) :- {10, 128} ans(C, A), {10, 128} vF(P, C, A), *inrow(P, r3). [combination=elproduct]
gate(P, C, A) :- [-6.0, -6.0, -6.0, -6.0, -6.0, -6.0, -6.0, -6.0, -6.0, -6.0] puzzle(G), *qcomp(G, C), *pc(P, C, A), *inrow(P, r3).
copy(C, A) :- gate(P, C, A), pc(P, C, A). [combination=elproduct, aggregation=sum]
oa(G, A) :- *qcomp(G, C), copy(C, A).
gate/3 [transformation=sigmoid]
copy/2 [transformation=identity]
```

---

## Appendix D. Complete experimental tables

Condensed directly from `docs/RESULTS.md` (§1, §3, §7, §11, §14–§16) with all numerical values preserved identically. Parameter counts list datasets in column order for evaluated cells.

### D.1 Master development table across datasets

Unseen development puzzles, `matched (exact)` (I-RAVEN-X exact scores reflect the post-2026-11-08 fixed decoder except `0–100` and `0–1,000` named/copy runs, which can rise by at most 0.4 and 0.1 points):

| Model | Parameters | I-RAVEN | $3 \times 3$, `0–10` | $3 \times 10$, `0–50` | $3 \times 10$, `0–100` | $3 \times 10$, `0–1000` |
|---|---|---|---|---|---|---|
| **Facet model (PyNeuraLogic)** | | | | | | |
| Facet, named columns (60–80 ep) | 267k / 267k / 1,411k / 1,425k / 1,685k | 97.3 (69.1); 3 seeds 96.9 ± 0.4 (68.2 ± 1.1) | **99.2** (97.0) | 85.4 (15.0) | 84.9 (6.4) | 81.2 (0.0) |
| Facet, end to end (`SlotViT`) | 267k + 326k recognizer | 97.1 (68.8); 3 seeds 96.7 ± 0.4 (67.8 ± 1.1) | – | – | – | – |
| Facet, 150 epochs | 267k / 1,411k / 1,425k / 1,685k | 97.4 (69.3) | – | 89.1 (23.8) | 86.3 (6.5) | 85.4 (0.1) |
| + copy links, per-panel gates | 277k / 277k / 1,598k / 1,799k / 5,426k | **98.2** (**72.1**) | 99.8 (99.3) | 97.8 (60.6); 3 seeds 97.7 ± 0.6 (56.2 ± 4.9) | **96.2** (30.8) | **94.3** (15.0) |
| + copy links, content gates | 272k / 272k / 1,436k | 97.4 (68.7) | 99.8 (98.5) | 94.9 (52.3); 3 seeds 93.7 ± 1.3 (44.1 ± 7.3) | – | – |
| Column roles | 288k | (= named at 3 cols) | – | 94.1 (29.2) | – | – |
| Column roles + content gates | 314k | – | – | 96.3 (43.7) | – | – |
| Column roles, wide (`64/144/288`) | 1,390k | – | – | 94.9 (28.6) | – | – |
| Row fold | 283k / 283k / 305k | 95.8 (63.0) | 99.6 (98.9) | 92.2 (28.0) | – | – |
| Row fold + content gates | 330k | – | – | 93.7 (35.0) | – | – |
| Column roles, unnamed values (Section 7.9, 3 seeds) | 277k | – | – | 86.6 ± 0.8 (59.3 ± 0.2) | 83.5 ± 1.3 (60.3 ± 0.3), trained `0–50` | 72.2 ± 1.0 (56.9 ± 0.2), trained `0–50` |
| Unnamed values + `plus` (Section 7.9, 3 seeds) | 359k | – | – | **100.0** (**100.0**) | **100.0** (**100.0**), trained `0–50` | 99.97 ± 0.06 (**100.0**), trained `0–50` |
| **Symbolic references (rules given)** | | | | | | |
| Symbolic template, rules (PyNeuraLogic) | 41 | **98.33** *test*; end to end 96.31 | – | – | – | – |
| Symbolic template, primitives | 94 | 97.55 *test*; end to end 95.71 | – | – | – | – |
| Python reference solver, rules | 0 | 97.78 *test*; end to end 95.74 | – | – | – | – |
| Python reference solver, primitives | 0 | 96.42 *test*; end to end 94.73 | – | – | – | – |
| **PyTorch baselines (same task & metrics)** | | | | | | |
| MLP, unregularised (2 seeds) | 264k / 267k / 1,597k / 1,802k / 5,383k | 60.6 ± 0.8 (17.1) | 92.8 ± 0.2 (64.8) | 83.5 ± 0.4 (3.9) | 80.0 ± 2.3 (0.5) | 74.3 ± 3.2 (0.0) |
| Object GNN, unregularised (2 seeds) | 265k / 265k / 1,593k / 1,798k / 5,430k | 87.2 ± 1.1 (51.5) | 92.0 ± 0.4 (58.5) | 71.6 ± 0.1 (1.2) | 64.7 ± 5.4 (0.0) | 54.1 ± 3.1 (0.0) |
| MLP, regularised | 264k / 266k / 1,599k / 1,803k / 5,384k | 72.4 ± 1.0 (28.1 ± 2.7), 3 seeds | 95.1 ± 0.4 (74.3) | 84.5 ± 0.1 (2.7) | 76.3 ± 1.4 (0.1) | 73.8 ± 0.2 (0.0) |
| Object GNN, regularised | 265k / 265k / 1,593k / 1,798k / 5,430k | 90.3 ± 0.9 (54.7 ± 1.6), 3 seeds | 93.9 ± 0.2 (67.7) | 85.3 ± 1.9 (4.2) | 76.8 ± 2.1 (0.2) | 55.1 ± 1.0 (0.0) |
| Best object-level baseline (selection) | 4,258k / 267k / 25,556k / 1,802k / 5,383k | 93.8 (63.7), GNN 16×; 3 seeds 92.5 ± 2.0 (62.4 ± 2.7) | 92.8 (64.8), MLP | 86.4 (2.1), MLP 16× | 80.0 (0.5), MLP | 74.3 (0.0), MLP |
| Attribute GNN A (absolute labels) | 266k / 1,596k | 95.0 (62.5); 3 seeds 95.1 ± 0.6 (62.4 ± 1.5) | – | 95.0 (27.7); 3 seeds 96.6 ± 1.4 (34.5 ± 6.4) | – | – |
| Attribute GNN B (relative symmetries) | 267k / 1,599k | 96.8 (67.9); 3 seeds 95.8 ± 1.0 (64.7 ± 3.2) | – | 85.8 (3.5); 3 seeds 86.5 ± 2.3 (5.6 ± 3.2) | – | – |
| Rebuilt per-attribute MLP (Generates: PMF + CE) | 89,476k | 94.7 ± 0.1, 3 seeds; *test* 94.6 ± 0.1 | – | – | – | – |
| **Black-box vision, end to end** | | | | | | |
| ViT, width 64 | 335k / 335k / 428k | 79.1 (37.6) | 35.4 (2.6) | 52.9 (0.0) | – | – |
| ViT, width 224 | 3,753k / 3,753k / 4,079k | 93.4 (64.4) | 47.5 (5.6) | 45.3 (0.2) | – | – |
| ViT, rows 1 ↔ 2 built in, width 224 | 3,709k / 3,709k / 3,919k | 92.1 (62.1) | 44.0 (5.6) | 46.0 (0.1) | – | – |
| **Published benchmarks (candidate-picking)** | | | | | | |
| ARLC, learned (trained $2 \times 2$ only) | – | 92.6 | 98.4 | 95.0 | 95.0 | 90.6 |
| ARLC, programmed | – | – | 97.2 | 100 | 100 | 99.7 |
| GPT-4 | – | – | 93.2 | 82.2 | 79.6 | 76.6 |
| DeepSeek R1 | – | – | – | – | 84.0 | 82.8 |

**Internal value-axis testbed** (includes engineered rule primitives; compared strictly across its own rows, Section 4.5):

| Value-axis variant (6,000 puzzles) | Parameters | I-RAVEN | $3 \times 3$, `0–10` | $3 \times 10$, `0–50` | $3 \times 10$, `0–100` (trained `0–50`) |
|---|---|---|---|---|---|
| Full value-axis (`plus` + rule checks) | 18.0k (I-RAVEN), 10.8k | 99.3 (75.1) | 99.8 (99.7) | 100.0 (100.0) | 100.0 (100.0) |
| Without `plus` | 17.8k (I-RAVEN), 10.7k | 94.2 (59.0) | 94.4 (86.3) | 84.0 (59.6) | 78.9 (60.5) |
| Learned `plus` walks (no built-in sums) | 15.8k | – | 99.6 (99.4) | 100.0 (100.0) | 99.2 (99.0) |

### D.2 I-RAVEN one-shot test split

Evaluated once on `test 0–1999` across all seven layouts (14,000 puzzles) after exact validation verification. Seed-0 per-layout matched accuracies appear in the table, followed by three-seed test means below:

| Model (seed 0 unless marked) | Parameters | Validation | **Test** | Centre | $2 \times 2$ | $3 \times 3$ | L-R | U-D | In-out | In-out grid |
|---|---|---|---|---|---|---|---|---|---|---|
| Symbolic template (rules given) | 41 | – | **98.33** | 99.9 | 96.0 | 95.5 | 100.0 | 100.0 | 99.9 | 97.3 |
| Facet, XML labels | 267k | 97.31 (69.09) | **97.19** (68.35) | 99.6 | 95.0 | 89.1 | 99.8 | 99.7 | 99.8 | 97.5 |
| Facet, end to end (`SlotViT`) | 267k + 326k | 97.13 (68.79) | **97.03** (68.09) | 99.6 | 95.0 | 89.1 | 99.8 | 99.7 | 99.8 | 96.4 |
| Attribute GNN B (symmetric) | 267k | 96.76 (67.94) | **96.79** (67.84) | 99.8 | 95.2 | 85.5 | 100.0 | 99.9 | 99.7 | 97.5 |
| Attribute GNN A (labelled) | 266k | 95.03 (62.53) | **95.09** (62.51) | 99.9 | 89.5 | 84.4 | 100.0 | 99.9 | 100.0 | 92.0 |
| Object GNN, regularised, 16× | 4,258k | 93.79 (63.66) | **93.44** (63.66) | 99.8 | 88.2 | 74.5 | 99.8 | 99.8 | 99.8 | 92.2 |
| Object GNN, regularised, seed 0 | 265k | 91.31 (56.51) | 91.71 (56.43) | 99.2 | 82.1 | 73.0 | 99.3 | 98.9 | 99.7 | 89.8 |
| Object GNN, regularised, seed 1 | 265k | 89.66 (53.71) | 89.98 (53.84) | 99.4 | 80.4 | 71.8 | 99.0 | 98.7 | 99.5 | 81.0 |
| MLP, regularised, seed 0 | 264k | 72.81 (29.94) | 73.55 (29.59) | 94.4 | 46.4 | 38.8 | 91.2 | 87.1 | 95.3 | 61.6 |
| MLP, regularised, seed 1 | 264k | 71.29 (25.07) | 71.89 (24.81) | 91.0 | 46.9 | 37.4 | 84.7 | 84.3 | 95.0 | 64.0 |
| ViT, width 224, end to end | 3,753k | 93.40 (64.39) | **93.10** (64.36) | 99.1 | 92.8 | 80.5 | 99.8 | 99.6 | 99.8 | 80.0 |
| ViT, rows 1 ↔ 2 built in, width 224 | 3,709k | 92.07 (62.14) | 92.26 (62.40) | 99.5 | 88.8 | 77.8 | 99.9 | 99.7 | 99.7 | 80.5 |
| ViT, width 64, end to end | 335k | 79.09 (37.61) | 78.69 (37.36) | 89.3 | 57.2 | 55.4 | 95.8 | 95.6 | 89.9 | 67.7 |
| ViT, rows 1 ↔ 2 built in, width 64 | 323k | 89.43 (55.30) | 89.79 (54.52) | 98.7 | 79.7 | 71.3 | 99.2 | 99.0 | 99.0 | 81.6 |

**Three-seed test means** (seeds 1 and 2 scored once on 2 December 2026): Facet XML **97.0 ± 0.3** (67.6 ± 1.0); Facet end to end **96.8 ± 0.3** (67.3 ± 1.0); Attribute GNN B **95.8 ± 1.1** (64.5 ± 3.4); Attribute GNN A **95.2 ± 0.6** (62.5 ± 1.7); Object GNN 16× **92.3 ± 1.8** (62.2 ± 2.7); Object GNN regularised **90.5 ± 1.0** (54.6 ± 1.6); MLP regularised **73.0 ± 0.9** (27.8 ± 2.6). Two-seed unregularised test means: Object GNN 87.75 ± 1.1 (52.0), MLP 60.8 ± 0.1 (17.1).

### D.3 Transformed and transposed puzzle robustness

Matched accuracy (%) on I-RAVEN-X $3 \times 10$ (`0–50`) under answer-preserving puzzle transformations:

| Model ($3 \times 10$, values `0–50`) | As generated | Rows 1 ↔ 2 swapped | Middle cols 2 ↔ 3 swapped | Size ↔ colour swapped |
|---|---|---|---|---|
| Facet, named columns | 85.4 | 85.4 (identical) | 70.2 | Identical (built in) |
| + copy links, per-panel gates | 97.8 | ≈60.0 (Distribute: 98.3 $\to$ 39.5) | – | – |
| + copy links, content gates | 94.9 | 94.9 (identical) | 74.9 | – |
| Column roles ($\pm$ content gates) | 94.1 / 96.3 | Identical | Identical | Identical |
| Column roles, wide ($\pm$ content gates) | 94.9 / 93.1 | Identical | Identical | – |
| Row fold ($\pm$ content gates) | 92.2 / 93.7 | Identical | 91.7 / 93.1 | – |
| Attribute GNN B (symmetric) | 85.8 | Identical | Identical | Identical |
| Attribute GNN A (labelled) | 95.0 | 55.5 (Distribute exact: 59.9 $\to$ 1.0) | 82.0 | 95.0 |
| Object GNN, regularised (seed 0) | 84.0 | 52.7 | 71.6 | 85.0 |
| MLP, regularised (seed 0) | 84.4 | 47.7 | 63.9 | 83.5 |
| ViT, width 64 | 52.9 | 38.5 | 47.3 | – |
| ViT, width 224 | 45.3 | 39.2 | 45.6 | – |
| ViT, rows 1 ↔ 2 built in, width 224 | 46.0 | 45.9 (1 / 1,000 float tie) | 46.0 | – |

On I-RAVEN (where row and component exchanges are data symmetries), unconstrained models remain invariant within $\le 0.4$ points: GNN A scores `95.0 / 95.0 / 95.0` (as is / rows swapped / mirrored), Object GNN `91.3 / 91.3 / 91.1`, MLP `72.8 / 72.4 / 73.0`, ViT 224 `93.4 / 93.4`, and ViT 64 `79.1 / 78.9`.

**Transposed I-RAVEN context matrices** (zero-shot evaluation, Section 8.4):

| Model | As generated | Transposed | Transposed exact by rule: Constant / Progression / Distribute / Arithmetic |
|---|---|---|---|
| Facet model | 97.3 (69.1) | 45.0 (3.9) | 39.6 / 39.8 / 82.1 / 13.0 (as generated: 83.7 / 89.7 / 88.7 / 83.8) |
| Facet + content-gated copy links | 97.4 (68.7) | 45.1 (3.7) | 40.4 / 38.3 / 81.8 / 13.3 |
| Row fold | 95.8 (63.0) | 45.1 (4.1) | 39.3 / 41.4 / 81.4 / 13.8 |
| Deterministic Python oracle: RAVEN row rules | 97.8 | 47.7 | – |
| Deterministic Python oracle: generic row primitives | 96.3 | 72.5 | – |

### D.4 Symmetry ablations, multi-seed replications, and sample multipliers

**Initial single-seed ablation grid** (component parameters: `266,528` shared, `533,056` full-width separate, `265,532` matched separate, `+320` labels; attribute parameters: `288,328` shared, `932,190` full-width separate, `288,214` matched separate, `+512` labels):

| Domain | Training puzzles | Shared (symmetric) | Labelled (shared weights) | Separate (same widths) | Separate (matched count) |
|---|---|---|---|---|---|
| I-RAVEN L-R + U-D (components) | 100 / layout | **86.6** (40.4) | 87.3 (41.3) | 75.6 (22.2) | 74.6 (19.6) |
| | 1,000 / layout | **99.3** (95.6) | 99.6 (95.7) | 97.9 (84.5) | 98.5 (84.5) |
| | 6,000 / layout | 99.9 (97.7) | 99.8 (98.7) | 100.0 (97.8) | 100.0 (98.8) |
| I-RAVEN-X $3 \times 10$ roles (attributes) | 600 | **66.3** (16.4) | 64.6 (14.2) | 52.5 (4.1) | 53.0 (3.6) |
| | 6,000 | **94.1** (29.2) | 93.9 (28.6) | 90.5 (17.8) | 88.1 (17.6) |

**Three-seed replications of deciding ablation cells** (`s0 / s1 / s2: mean ± sd (exact)`):

| Domain & budget | Shared (symmetric) | Labelled (shared weights) | Separate (matched count) | Per-seed paired gain |
|---|---|---|---|---|
| Components, 100 | 86.6 / 87.3 / 90.2: **88.0 ± 1.9** (42.4 ± 3.0) | 87.3 / 89.5 / 91.6: 89.5 ± 2.1 (44.6 ± 3.2) | 74.6 / 72.2 / 74.8: 73.8 ± 1.4 (19.4 ± 1.4) | 12.0 / 15.1 / 15.4: **+14.2 ± 1.9** |
| Attributes, 600 | 66.3 / 68.8 / 63.4: **66.2 ± 2.7** (13.3 ± 2.8) | 64.6 / 67.0 / 62.9: 64.8 ± 2.1 (13.8 ± 0.3) | 53.0 / 53.1 / 51.9: 52.7 ± 0.7 (3.6 ± 0.0) | 13.3 / 15.7 / 11.5: **+13.5 ± 2.1** |
| Attributes, 6,000 | 94.1 / 94.2 / 94.4: **94.2 ± 0.2** (27.6 ± 2.0) | 93.9 (1 run) | 88.1 / 89.4 / 86.3: 87.9 ± 1.6 (15.4 ± 2.7) | 6.0 / 4.8 / 8.1: **+6.3 ± 1.7** |

**Three-seed $3 \times 10$ facet variants** (6,000 puzzles, values `0–50`, per-rule exact %):

| Variant | Matched (`s0 / s1 / s2`) | Mean ± sd (exact) | Constant | Progression | Distribute | Arithmetic | Cols 2 ↔ 3 swapped |
|---|---|---|---|---|---|---|---|
| Named columns | 85.4 / 88.4 / 88.5 | 87.4 ± 1.8 (18.4 ± 3.0) | 95.8 ± 2.5 | 86.0 ± 7.5 | 11.3 ± 1.3 | 20.7 ± 2.2 | 71.1 ± 1.0 |
| Column roles | 94.1 / 94.2 / 94.4 | **94.2 ± 0.2** (27.6 ± 2.0) | 97.5 ± 2.8 | 92.8 ± 1.6 | 22.9 ± 0.8 | **39.6 ± 1.3** | Identical |
| Row fold | 92.2 / 91.1 / 91.5 | 91.6 ± 0.6 (26.7 ± 1.1) | 99.8 ± 0.2 | **97.2 ± 1.7** | 15.6 ± 0.5 | 32.4 ± 4.6 | 91.2 ± 0.5 |

(Paired gains of column roles over named columns: matched $+6.8 \pm 1.6$, Arithmetic $+18.9 \pm 3.4$, Distribute $+11.6 \pm 0.7$, Progression $+6.8 \pm 8.9$; row fold over column roles on Progression: $+4.4 \pm 0.9$ across all seeds.)

**Pre-counted data multipliers** (full-width separate weights, 3 seeds):
- *Components:* separate at 200 puzzles scores `87.9 / 88.0 / 88.2` = **88.1 ± 0.2%** (42.2 ± 2.7% exact) vs. shared at 100 puzzles **88.0 ± 1.9%** (42.4 ± 3.0%).
- *Attributes:*

| Separate weights (full width, seeds 1–3) | Matched overall | With Arithmetic (444) | Without Arithmetic (556) | Whole-puzzle exact | Arithmetic exact |
|---|---|---|---|---|---|
| 1,200 puzzles ($2\times$) | 61.9 / 63.0 / 62.8: **62.6 ± 0.6** | 60.1 / 62.2 / 60.1: 60.8 ± 1.2 | 63.3 / 63.7 / 64.9: 64.0 ± 0.8 | 9.3 ± 0.9 | 8.6 ± 1.4 |
| 1,800 puzzles ($3\times$) | 69.1 / 70.8 / 69.6: **69.8 ± 0.9** | 68.7 / 70.5 / 70.3: 69.8 ± 1.0 | 69.4 / 71.0 / 69.1: 69.8 ± 1.0 | 13.2 ± 1.1 | 11.4 ± 1.4 |
| Shared reference, 600 puzzles ($1\times$) | 66.2 ± 2.7 | 63.0 ± 2.9 | 68.7 ± 2.8 | 13.3 ± 2.8 | 7.8 ± 1.0 |

**Weights shared across values, on the value-axis testbed** ($3 \times 10$, `0–50`, `plus` given to both models, one seed; not a test of exact shift equivariance, Section 6.2): `100 / 600 / 6,000` puzzles yield **99.0 (97.3) / 99.9 (99.9) / 100.0 (100.0)** shared (10.8k) versus **38.3 (4.0) / 92.7 (81.0) / 98.4 (97.4)** per-value (335k).

### D.5 Rule twins (`3 × 3`, values `0–50`)

Single-seed exact accuracy (%) on the tested rule at `100 / 600 / 6,000` puzzles:

| Model | Parameters | Sum | Midpoint | Mirror | Lookup |
|---|---|---|---|---|---|
| Shared, shift-equivariant | 14,785 | 4.7 / 6.9 / 7.1 | 57.4 / 89.3 / 92.7 | 45.3 / 78.3 / 88.1 | 35.9 / 74.3 / 77.7 |
| Per value | 459,635 | 4.9 / 19.3 / 69.8 | 5.7 / 17.8 / 75.2 | 4.6 / 15.7 / 63.2 | 53.0 / 97.5 / 97.5 |
| Facet (600 / 6,000) | 278,088 | 31.2 / 65.5 | 24.0 / 76.6 | 14.7 / 41.9 | 60.3 / 97.1 |
| PyTorch MLP (2-seed mean) | 277,828 | 2.7 / 3.0 / 26.4 | 4.8 / 5.9 / 21.7 | 2.9 / 2.9 / 10.2 | 2.8 / 5.6 / 17.7 |
| Memorising observed pairs | – | 4.7 / 24.1 / 90.7 | 5.0 / 21.6 / 90.5 | 4.0 / 19.7 / 91.7 | 65.3 / 100 / 100 |
| Shared + learned `plus` (100 / 600) | 19,937 | **97.6 / 99.8** | 70.5 / 91.5 | – | – |

**Three-seed core twin table** (whole-puzzle exact selection):
- `Shared`: Sum **4.5 ± 2.3 / 6.2 ± 0.8**, Midpoint **60.3 ± 2.7 / 91.0 ± 3.4**.
- `Per value`: Sum **4.8 ± 0.6 / 19.4 ± 1.1**, Midpoint **5.0 ± 0.5 / 18.0 ± 0.9**.
- `Shared + learned plus`: Sum **98.2 ± 0.8 / 99.7 ± 0.4**, Midpoint **63.9 ± 3.9 / 91.7 ± 1.8**.

**Scaling, answer-layer gating, and step-reading descriptors on midpoint** (exact %, seeds `1 / 2 / 3 (mean ± sd)`):

| Variant | 100 training puzzles | 600 training puzzles |
|---|---|---|
| Shared | 57.2 / 62.0 / 61.8 (60.3 ± 2.7) | 87.1 / 93.1 / 92.9 (91.0 ± 3.4) |
| Shared + rule gate | 72.5 / 65.7 / 61.6 | 90.3 / 88.1 / 92.5 |
| Shared + step-reading descriptor | 54.9 / 63.4 / 61.4 (59.9 ± 4.5) | **96.0 / 99.4 / 99.4** (98.3 ± 1.9) |
| Doubled | 55.6 / 48.7 / 45.3 (49.9 ± 5.3) | 65.5 / 69.5 / 67.5 (67.5 ± 2.0) |
| Doubled + step-reading descriptor | **90.1 / 91.3 / 86.1** (89.2 ± 2.7) | **99.4 / 99.0 / 99.2** (99.2 ± 0.2) |
| Scaled | 19.0 / 100.0 / 21.0 | 29.5 / 100.0 / 20.2 |
| Scaled + rule gate | 23.2 / 20.2 / 24.0 | 20.2 / 20.2 / 30.5 |
| Scaled + step-reading descriptor | **100.0 / 100.0 / 100.0** | **100.0 / 100.0 / 100.0** |
| Orbit-counting learners (`shared, doubled, scaled`) | 80.0, 94.3, 100 | 99.8, 99.8, 100 |

**Step-reading descriptors on sum** (confirming invariance of conflict ceilings):

| Variant (`s1 / s2 / s3 (mean ± sd)`) | 100 puzzles | 600 puzzles | Theoretical ceiling |
|---|---|---|---|
| Shared + step-reading descriptor | 4.9 / 2.0 / 5.1 (4.0 ± 1.8) | 8.1 / 6.7 / 8.1 (7.6 ± 0.8) | 7.9 |
| Doubled + step-reading descriptor | 4.3 / 3.0 / 3.0 (3.4 ± 0.8) | 5.9 / 4.5 / 5.1 (5.2 ± 0.7) | 7.2 |
| Scaled + step-reading descriptor | 1.4 / 1.2 / 1.0 (1.2 ± 0.2) | 2.4 / 1.0 / 1.6 (1.6 ± 0.7) | 1.4 |
| Means without step-reading (`shared, doubled, scaled`) | 4.5, 3.6, 2.0 | 6.2, 4.1, 2.6 | – |

### D.6 Post-hoc one-shot test pass across Chapters 5 to 7

All 187 final checkpoints underlying Chapters 5–7 were evaluated once on untouched test puzzles (`8000–9999` on I-RAVEN-X and twins, 2,000 puzzles/file; I-RAVEN `test 0–1999` on `left-right` + `up-down` for components):

**Chapter 6 symmetry ablations & multipliers:**

| Domain & budget | Arm | Unseen development | One-shot test |
|---|---|---|---|
| Components, 100 | Shared, symmetric | 88.0 ± 1.9 (42.4) | 88.4 ± 1.3 (40.6) |
| | Separate weights, matched count | 73.8 ± 1.4 (19.4) | 72.9 ± 1.0 (19.1) |
| | Paired gain per seed | +14.2 ± 1.9 | **+15.5 ± 0.9** |
| Components, 200 | Separate weights, same widths | 88.1 ± 0.2 (42.2) | **88.3 ± 0.6** (41.1) |
| Attributes, 600 | Shared, symmetric | 66.2 ± 2.7 (13.3) | 68.3 ± 2.9 (13.2) |
| | Separate weights, matched count | 52.7 ± 0.7 (3.6) | 55.4 ± 0.8 (3.7) |
| | Paired gain per seed | +13.5 ± 2.1 | **+12.9 ± 3.6** |
| Attributes, 1,200 / 1,800 | Separate weights, same widths | 62.6 ± 0.6 / 69.8 ± 0.9 | 65.0 ± 0.1 / 72.3 ± 1.0 |
| Attributes, 6,000 | Shared, symmetric | 94.2 ± 0.2 (27.6) | 94.3 ± 0.5 (28.6) |
| | Separate weights, matched count | 87.9 ± 1.6 (15.4) | 89.2 ± 0.8 (17.2) |
| | Paired gain per seed | +6.3 ± 1.7 | **+5.2 ± 1.3** |
| Value axis, 100 / 600 | Shared across values | 99.0 (97.3) / 99.9 (99.9) | 98.8 (97.5) / 100.0 (100.0) |
| | Per-value weights | 38.3 (4.0) / 92.7 (81.0) | 38.2 (4.6) / 94.3 (80.5) |

(On the 888 test puzzles with Arithmetic vs. 1,112 without, separate-weight attributes trail by 1.6 points at $2\times$ and lead by 7.7 at $3\times$ on Arithmetic, while trailing by 4.6 at $2\times$ and leading by 1.1 at $3\times$ without Arithmetic; labelled vs. symmetric test differences are $+0.5 \pm 0.7$ on components and $-1.3 \pm 2.2$ on attributes.)

**I-RAVEN-X facet variants:**

| Variant | Unseen development | One-shot test |
|---|---|---|
| Named columns, $3 \times 3$, `0–10` | 99.2 (97.0) | 99.6 (97.7) |
| Named columns, $3 \times 10$, `0–50` (3 seeds) | 87.4 ± 1.8 (18.4); Arithmetic 20.7 ± 2.2 | 87.1 ± 2.0 (18.6); Arithmetic 20.9 ± 0.5 |
| Column roles (3 seeds) | 94.2 ± 0.2 (27.6); Arithmetic 39.6 ± 1.3 | 94.3 ± 0.5 (28.6); Arithmetic **36.0 ± 2.1** |
| Row fold (3 seeds) | 91.6 ± 0.6 (26.7); Progression 97.2 ± 1.7 | 91.4 ± 0.4 (26.9); Progression 97.9 ± 1.0 |
| Copy links, per-panel gates (`0–50` / `100` / `1000`, seed 0) | 97.8 (60.6) / 96.2 (30.8) / 94.3 (15.0) | 96.5 (61.5) / 97.0 (31.6) / 95.4 (16.6) |
| Copy links, content gates (`0–50`, seed 0) | 94.9 (52.3) | 95.8 (51.5) |
| Columns 1 ↔ 2 tied, $3 \times 3$ (`6,000 / 600`) | 98.6 (95.1) / 92.1 (79.2) | 98.8 (94.2) / 92.6 (78.4) |
| Folded values $v \leftrightarrow 10 - v$ (`6,000 / 600`) | 46.6 (13.4) / 39.7 (14.0) | 47.1 (14.2) / 42.8 (16.6) |

**Chapter 7 rule twins (`unseen -> test`, 963 midpoint and 1,014 sum test rows):**

| Variant | Sum (100) | Sum (600) | Midpoint (100) | Midpoint (600) |
|---|---|---|---|---|
| Shared (shift) | 4.5 $\to$ 3.4 | 6.2 $\to$ 5.6 | 60.3 $\to$ 57.8 | 91.0 $\to$ 89.6 |
| Per value | 4.8 $\to$ 4.4 | 19.4 $\to$ 17.1 | 5.0 $\to$ 5.6 | 18.0 $\to$ 19.0 |
| Shared + learned `plus` | 98.2 $\to$ 97.6 | 99.7 $\to$ 99.0 | 63.9 $\to$ 61.5 | 91.7 $\to$ 91.0 |
| Doubled | 3.6 $\to$ 3.2 | 4.1 $\to$ 3.6 | 49.9 $\to$ 48.0 | 67.5 $\to$ 66.2 |
| Scaled (`s1 / s2 / s3`) | 3.2/0.8/2.0 $\to$ 2.1/1.3/0.9 | 3.4/1.0/3.4 $\to$ 2.0/1.2/2.0 | 19.0/100/21.0 $\to$ 19.1/100/21.2 | 29.5/100/20.2 $\to$ 29.7/100/21.0 |
| Shared + step-reading | 4.0 $\to$ 3.6 | 7.6 $\to$ 6.6 | 59.9 $\to$ 59.4 | 98.3 $\to$ 97.4 |
| Doubled + step-reading | 3.4 $\to$ 2.2 | 5.2 $\to$ 4.0 | 89.2 $\to$ 88.2 | 99.2 $\to$ 99.1 |
| Scaled + step-reading | 1.2 $\to$ 1.3 | 1.6 $\to$ 1.2 | 100 $\to$ 100 | 100 $\to$ 100 |
| Facet, 1 run (`600 / 6,000`) | – | 31.2 $\to$ **24.7** / 65.5 $\to$ 64.4 | – | 24.0 $\to$ 21.8 / 76.6 $\to$ 78.0 |

(At 6,000 puzzles, saved matched-selected checkpoints shift `7.5 -> 8.4` on shared sum—within $\pm 0.85$ binomial error of 7.9%—`92.9 -> 91.0` on shared midpoint, `53.5 -> 51.6` on per-value sum, and `75.2 -> 73.8` on per-value midpoint.)

---

## Appendix E. Transfer to other row lengths

### E.1 Pooled column-role and row-fold templates do not extrapolate across row lengths

Because neither column roles (`288,328` parameters) nor the recurrent row fold (`304,712` parameters; Appendix C.4) reference explicit column indices, checkpoints trained on 10-column I-RAVEN-X (`0–50`) execute directly on puzzles of row length 5 or 20 (generated with IBM's upstream `iravenx_task.py --n 5|20 --maxval 50 --nconf 0`, seed 1234). When single-length training failed to transfer, we tested whether several lengths would help by co-training on 6,000 puzzles each of row lengths 5 and 10:

| Model | Rows of 5 | Rows of 10 | Rows of 20 |
|---|---|---|---|
| Column roles | 65.6 (4.0) | 94.1 (29.2), *trained* | 50.1 (4.6) |
| Column roles + content gates | 66.3 (5.2) | 96.3 (43.7), *trained* | 49.2 (4.6) |
| Row fold | 53.8 (0.4) | 92.2 (28.0), *trained* | 55.1 (5.9) |
| Row fold + content gates | 61.0 (8.1) | 93.7 (35.0), *trained* | 60.5 (10.1) |
| Row fold (co-trained on rows of 5 & 10) | 87.9 (7.4), *trained* | 90.4 (23.3), *trained* | 47.7 (4.1) |
| Column roles (co-trained on rows of 5 & 10) | 79.3 (14.2), *trained* | 93.6 (27.3), *trained* | 54.0 (7.9) |

Across every untrained length, matched accuracy stalls at 47.7–66.3% and only Constant transfers: even after co-training on lengths 5 and 10, exact rule decoding on rows of 20 (`Constant / Progression / Distribute / Arithmetic`) drops to `99.7 / 2.9 / 11.3 / 4.7` for the fold and `98.3 / 38.6 / 5.8 / 3.9` for roles (collapsing the fold's 99.2% trained-length Progression to 2.9%). Parameter sharing across steps makes length extrapolation *syntactically possible* without making recurrent states *length-invariant*: readouts calibrate to the state distribution after the trained step count, compounded by $\tanh$ saturation across 19 steps and length-dependent generator initial-value distributions (while mean pooling over `mid` remains sensitive to operand count). On 3-column I-RAVEN, the row fold also trails the plain facet model (`95.8 (63.0)` vs. `97.3 (69.1)`).

### E.2 Zero-shot row-length and value-range transfer via no-pooling recursion

**Design principle.** Why did Appendix E.1 fail while recursive logic should generalise across arbitrary chain lengths? Pooling operators (`avg`, `sum`, `max`) alter neuron fan-in or activation distributions as row length $n$ grows. We therefore designed templates trained exclusively on single-object (`center_single`) **3-column** I-RAVEN-X (`0–50`, 6,000 puzzles—where each panel contains one object so facts `x(P, A, V)` index panels directly; extending to multi-object layouts would require object-indexed facts `x(O, A, V)` as in `facet_axis`) and evaluated zero-shot across row lengths `3, 4, 5, 7, 10, 15, 20` and value ranges up to `0–1,000` (with lengths 7 and 15 generated only *after* architecture freeze), enforcing strict **zero pooling**: every non-output rule has at most one grounding per head atom, and information propagates strictly left-to-right along `next(P, Q)` to terminal blank `q`:

- **`v1` (37 weights, partial pooling):** Propagates step chains and bidirectional running sums along `next`, but still averages row-1 value-membership share for Distribute (failing on long Arithmetic rows because 19-operand sums below 50 contain 74% zeros, raising row-1 value overlap from 7% on rows of 3 to 79% on rows of 20 and triggering false Distribute predictions on two of three seeds).
- **`v2` (41 weights, zero pooling, rules written in):** Replaces Distribute's average with an exact all-or-nothing `next`-walk (`seen`, `dall`: every value in row 1, no repeats); only rule-combination weights are learned.
- **`facet_axis` without column averages (303,648 weights, pooled comparison):** Removes named column roles from Section 7.9's `facet_axis` + `plus` model while retaining row `max` and value/row `avg` pooling.
- **`v3` (953 weights, zero pooling, learned checks):** Replaces programmed rules with an 8-channel learned local compatibility check at `(Q, V)` reading the facet offset kernel from predecessor `P`, `P`'s step, row-1 membership, repeats, running sum/difference, and binary first/last panel flags, chained via exact Łukasiewicz conjunction $\operatorname{ok}(Q) = \operatorname{ReLU}(\operatorname{ok}(P) + c(Q) - 1)$.
- **`v4` (1,705 weights, zero pooling, translation-invariant checks):** Informed by tracing `v3` on long rows, `v4` removes first/last flags and running sums from the interior neighbour check (enforcing strict step-translation symmetry along `next`), moves running sum/difference verification to a dedicated terminal check at the final panel, and applies saturating gates $\min(1, 1.1\sigma(\cdot))$ so passing steps suffer zero multiplicative decay across 19 conjunctions (note that `facet_recursion_v4.py` retains unweighted deductive recurrences for `seen`, running sum `sp`, and running difference `sm`, and explicitly names `"r1"` when reading row-1 membership, breaking `r1` $\leftrightarrow$ `r2` symmetry).

![**Figure E.1.** Architectural comparison between Section 7.9's pooled `facet_axis` model (left, 358,944 weights, averaging across middle columns and values—tying representations to trained row length) and `row_recursion_v4` (right, 1,705 weights, zero pooling, applying one shared local compatibility check sequentially along `next` with exact Łukasiewicz conjunctions).](../figures/v4_vs_facet_axis.png)

| Template (trained on rows of 3, `0–50`, 3 seeds) | Parameters | Pooling | Rows of 3 | Rows of 10 | Rows of 20 | Rows of 10, `0–1,000` |
|---|---|---|---|---|---|---|
| `v1` | 37 | Row average | 98.6 ± 1.8 | 90.8 ± 8.1 | 88.2 ± 10.2 | – |
| `v2` (rules written in) | 41 | **None** | **100** | **100** | **100** | **100** |
| `facet_axis` without column averages | 303,648 | `max` + `avg` | 100.0 | 55.4 ± 9.2 | 59.0 ± 8.1 | – |
| `v3` (learned checks, endpoint flags) | 953 | **None** | 98.3 ± 2.3 | 77.4 ± 7.2 | 56.4 ± 8.0 | 80.1 ± 11.9 |
| `v4` (learned position-invariant checks) | 1,705 | **None** | 98.5 ± 2.3 | **92.4 ± 2.9** | **88.1 ± 1.7** | **91.5 ± 10.9** (argmax **97.1 ± 2.5**) |

Eliminating pooling while enforcing translation symmetry along `next` unlocks simultaneous length and value extrapolation: `v2` achieves **100.0%** across every rule, row length (3 to 20, including held-out 7 and 15), value range (`0–50` to `0–1,000`), metric, and seed, while `facet_axis` with pooling collapses immediately off length 3 (55–59% matched, 0–28% Arithmetic exact). Among learned local-check templates, removing endpoint flags and soft-AND decay lifts 20-column matched accuracy by **+31.7 points** from `v3` (56.4%) to `v4` (**88.1 ± 1.7%**; Constant 100% and Distribute 99.3–100% everywhere, and 97.1 ± 2.5% argmax on 10-column `0–1,000` where flat 1,001-way softmax dilutes Euclidean candidate matching on seed 2). Because 3-column training rows (`c1 -> c2 -> c3`) contain only a single non-terminal transition (`c1 -> c2`, where `c1` lacks a predecessor step) and never supervise consecutive interior `n`-checks ($j \ge 3$) independently of the terminal check at `c3`, length-3 training structurally under-identifies 19-step dynamics; one rule per seed still decays gradually with length (seed 0 Progression: $97.8\% \to 75.8\%$; seed 1 Arithmetic: $99.6\% \to 53.7\%$; seed 2 holds 99.8% and 89.2% on rows of 20 from a 79.3% 3-column Arithmetic baseline), at which point row-recursion exploration was concluded.

---

## Appendix F. Reproducibility guide

### F.1 Software environments and cluster execution

- **PyNeuraLogic (`pynl` conda env):** Python 3.11, `neuralogic 0.9.2`, CPU-only SLURM partitions (`amd`, `amdlong`, `amdfast`), pinned Java 21 runtime and `PYTHONNOUSERSITE=1` (Appendix A.4), `iso_value_compression=False` (Appendix A.1).
- **PyTorch baselines & perception (`nvsa` conda env):** Python 3.7, `torch 1.11.0+cu113`, GPU partitions (`amdgpu`, `amdgpufast`).
- All scripts execute from the repository root so relative `data/` and `experiments/` paths resolve uniformly.

### F.2 Script and SLURM job mapping for all reported results

| Thesis result | Primary script(s) | SLURM submission script |
|---|---|---|
| Main I-RAVEN facet model (Chapter 5) | `core/pynl/bench_hub_grounding.py --template facet --constellation all --widths 32,64,128 --lr 3e-4 --n 6000 --n-sel 300 --n-val 1000 --n-train-eval 300 --train-epochs 80 --eval-every 5 --save-dir experiments/facet_all_w32-64-128_hidden --jvm-gb 300` | `sbatch --wrap` (job 11882029); 150-ep & fold: `jobs/pynl/submit_facet_long.sh` |
| End-to-end `SlotViT` + facet & test pass | `data_prep/prepare_recognizer_data.py`, `core/frontend/train_vit_recognizer.py`, `core/pynl/facet_e2e_eval.py` | `jobs/frontend/submit_recognizer.sh`, `jobs/pynl/submit_facet_e2e.sh` (`SPLIT=test` once) |
| I-RAVEN-X facet, copy links, content gates | `bench_hub_grounding.py --iravenx FILE --copy-links [--copy-gates content]`, `core/pynl/facet_rule_eval.py` | `jobs/pynl/submit_fill_table.sh`, `submit_facet_long.sh`, `submit_rescore_exact.sh` |
| Column roles, row fold, seeds, mixed lengths | `bench_hub_grounding.py --columns roles|fold --seed S` | `jobs/pynl/submit_column_roles.sh` |
| Symmetry ablations & sample multipliers (Chapter 6) | `bench_hub_grounding.py --label-components|attributes`, `--per-comp|attr-weights`, `analysis/seeds_summary.py` | `jobs/pynl/submit_symmetry_ablation.sh` |
| Learning curves, unseen layout, held-out pair | `bench_hub_grounding.py`, `core/baselines/train_baseline.py` | `jobs/pynl/submit_facet_curves.sh`, `jobs/baselines/submit_curves.sh` |
| Wrong-symmetry controls (Section 6.7, Appendix G.4) | `bench_hub_grounding.py --columns tie12`, `--fold-values`, `facet_rule_eval.py`; ceilings: `analysis/fold_ceilings.py` | `jobs/pynl/submit_wrong_symmetry.sh` |
| Transformed & transposed matrices (Appendix D.3) | `facet_rule_eval.py`, `core/pynl/rpm_reference_solvers.py --transpose`, `train_baseline.py --eval-only` | `jobs/pynl/submit_transpose.sh` |
| Zero-training model & dataset symmetry audits | `core/pynl/facet_symmetry_check.py`, `analysis/dataset_symmetry_check.py` | Direct CLI execution from repo root |
| PyTorch baselines & capacity/reg grids | `data_prep/prepare_baseline_data.py`, `prepare_baseline_images.py`, `core/baselines/train_baseline.py`, `analysis/summarize_baselines.py` | `jobs/baselines/submit_baselines.sh`, `submit_sweep.sh`, `submit_regularized.sh`, `submit_final.sh`, `submit_attr_gnn.sh`, `submit_vit.sh` |
| End-to-end learning curve & `rec-tf` control | `train_vit_recognizer.py --per-layout N`, `train_baseline.py --arch rec-tf --recognizer DIR [--finetune]` | `jobs/frontend/submit_recognizer.sh`, `jobs/baselines/submit_rec_tf.sh` |
| One-shot test passes (Appendix D.2, Appendix D.6) | `core/baselines/test_eval.py`, `facet_rule_eval.py --test`, `value_axis.py --eval --eval-start 8000`, `analysis/test_pass_summary.py` | `jobs/baselines/submit_test_once.sh`, `jobs/pynl/submit_test_pass.sh` |
| Symbolic templates & ResNet-18 pipeline | `core/pynl/pynl_symbolic.py`, `rpm_symbolic.py`, `rpm_reference_solvers.py`, `pynl_symbolic_e2e.py`, `pixel_pipeline.py` | `jobs/pynl/submit_symbolic*.sh`, `submit_pixels.sh` |
| Value-axis testbed (Section 4.5, Appendix D.1) | `core/pynl/value_axis.py`, `value_axis_iraven.py` | `jobs/pynl/submit_value_axis.sh`, `submit_value_axis_iraven.sh` |
| Rule twins, probes, orbits, linear fit (Chapter 7) | `data_prep/rule_twins.py`, `value_axis.py --ring --kernel --pair [--scale|--gate|--steps]`, `analysis/twins_seeds.py`, `twins_probe.py`, `rule_orbits.py`, `twins_linear_fit.py`, `pricing_checks.py` | `jobs/pynl/submit_rule_twins.sh`, `submit_twins_dump.sh`, `jobs/baselines/submit_twins.sh` |
| `facet_axis` & zero-shot value ranges (Section 7.9) | `core/pynl/facet_axis.py`, `analysis/value_range_counts.py`, `stretch_check.py` | `jobs/pynl/submit_facet_axis.sh`, `submit_facet_axis_range.sh` |
| Rebuilt Learn-VRF per-attribute MLP (Section 5.1) | `core/baselines/learnvrf_mlp.py` | `jobs/baselines/submit_learnvrf_mlp.sh` |
| No-pooling row recursion `v1`–`v4` (Appendix E.2) | `core/pynl/row_recursion.py`, `row_recursion_v2.py`, `facet_axis_free.py`, `facet_recursion.py`, `facet_recursion_v4.py` | `jobs/pynl/submit_row_recursion*.sh`, `submit_facet_axis_free.sh`, `submit_facet_recursion*.sh` |
| GNN B on puzzles with Arithmetic only (Section 5.7, Appendix G.3) | `data_prep/arith_big_data.py`, `core/baselines/train_baseline.py` | `jobs/baselines/submit_grok_small.sh` |
| I-RAVEN-Weave, first results (Appendix H.4) | `core/baselines/train_iq_v2.py`, `train_vision_v2.py`, `core/frontend/train_slot_vit_v2.py`, `analysis/rule_solver_iq_v2_1.py`, `summarize_iq_v2_runs.py` | `jobs/baselines/submit_iq_v2_track1.sh`, `submit_iq_v2_track2_vision.sh`, `jobs/frontend/submit_iq_v2_track3_e2e.sh`, `submit_iq_rule_solver.sh` |
| I-RAVEN-Weave dataset (Appendix H; `iraven_iq_v2_1` in the code) | `data_prep/generate_iraven_iq_v2_1.py`, `render_iraven_iq_v2.py`, `analysis/verify_iraven_iq_v2.py`, `iq_v2_shortcuts.py`, `weave_figure.py` | `jobs/baselines/submit_build_iraven_iq_v2_1.sh` |
| Pre-training sanity checks & notebooks | `analysis/sanity_checks.py`, `notebooks/*.ipynb` | Direct CLI; `jobs/pynl/submit_notebook.sh` |

### F.3 Reproducibility notes and historical bug audit

- **Random seeds:** Early exploratory single-seed PyNeuraLogic runs pre-dated `--seed` logging and reproduce within the 3-seed standard deviations reported in Appendix D; all seeded replications and PyTorch runs record explicit seeds in `best.json`.
- **ViT cosine-scheduler fix:** Between 2 and 23 November 2026, adding gradient accumulation (`--accum`) to `train_baseline.py` inadvertently overwrote the cosine scheduler's step counter with batch loss, causing post-warmup learning rates to oscillate on the 8 ViT runs executed during that window (marked by an `accum` key in `best.json`: 10-column ViT 224 $\pm$ row symmetry, two fine-grid diagnostic ViTs, and seeds 1–2 of 3,000-puzzle ViT $\pm$ row symmetry). All 8 runs were re-executed cleanly (improving by 2–11 points, with corrected values reported everywhere; `--schedule alternating` reproduces the historical bug, while 99 pre-November runs were re-verified unaffected).
- **Checkpoint serialization and one-shot test locks:** PyNeuraLogic checkpoints store `template_best.bin` + `best.json` (rebuilding templates from saved CLI arguments); PyTorch checkpoints store `model_best.pt` + `best.json`. Evaluation scripts (`test_eval.py`, `facet_rule_eval.py --test`) refuse to overwrite existing `test.json` files to enforce one-shot test discipline.

### F.4 Repository and archive contents

The attached software archive includes all source code, job scripts, notebooks, and documentation—`core/`, `analysis/`, `data_prep/`, `jobs/`, `notebooks/`, `docs/` (including executed HTML notebooks, result ledgers, and Markdown/LaTeX thesis sources), `thesis_latex/`, `llm/`, and `archive/` (superseded exploratory models)—while excluding multi-hundred-gigabyte `data/`, `experiments/`, and `log/` directories, which regenerate deterministically from I-RAVEN / IBM's upstream `iravenx_task.py` generator (Hersche et al., 2024a; seed `1234` for custom row lengths) and the scripts in Section F.2.

---

## Appendix G. Technical details behind the main text

The main text leaves out details that a first reading does not need. They are collected here in the order of the chapters.

### G.1 Details for Chapter 3

**Output in a fixed order (Section 3.2).** The last rule of a template writes its results into a vector in a fixed order, for example type, size, colour. This rule names the attributes, so Theorem 3.1 does not apply to it. We therefore apply the theorem to all rules before it. The last step has no weights and only arranges the results and applies a sigmoid or a softmax, and both commute with a change of order. An exchange of two attributes thus exchanges the two parts of the output vector and does nothing else. The theorem also excludes aggregations that depend on the order of their inputs (`Aggregation.CONCAT`; Appendix A.6). The removal of single-rule activations described in Appendix A.2 depends only on the shape of the graph, which a renaming does not change.

**Checks on random weights (Section 3.2).** The scripts are `core/pynl/facet_symmetry_check.py` and the options `--check-shift` and `--check-scale` of `core/pynl/value_axis.py`. When a symmetry is removed, the outputs differ as follows: with labels, 0.37 for exchanged components and 0.41 for exchanged type and colour; with separate weights, 0.78 for components and 0.90 for attributes; with one copy gate per panel, 0.99 for exchanged rows, against $4.4 \cdot 10^{-16}$ with gates by content.

**Interval and ring (Sections 3.3 and 3.7).** On an interval from 0 to $M$ with distances up to $K$, a value near an end has fewer neighbours than one in the middle. The shift symmetry then holds for all puzzles whose values stay at least $K$ away from both ends. On a ring of 101 values every shift is a symmetry. Since $a + b \le 100$ for all values up to 50, sums do not wrap around, and $2c = a + b$ on the ring means the same as $c = (a + b)/2$. The `plus` facts are not taken modulo 101; they contain only sums $u + w \le 100$. The unit of the doubled model is computed from the ordinary integer step, so doubling is exact as long as the doubled step stays within $[-50, 50]$.

**The counting learner (Section 3.6.2).** It is given the rule of each row and stores, for every orbit, the most frequent offset among the training question rows. One hundred training puzzles are expected to contain 50 midpoint question rows; the actual training set contains 57, and all numbers in the table use the actual counts. (With 50 rows, the expected coverage under the shift symmetry would be 71.1%.) The scripts are `analysis/pricing_checks.py` and `analysis/rule_orbits.py`.

**Ties (Proposition 2).** Our models output a probability for every possible value and answer with the most probable one. If several values are equally probable, a fixed rule for breaking ties is not equivariant, and a random choice among $m$ tied values is right with probability at most $1/m$. Neither can exceed the ceiling of Proposition 4.

**The three ceilings for the sum (Proposition 4).** The table contains the pairs with $a, b \ge 1$ and $a + b \le 50$. Their differences $b - a$ take the 97 values from $-48$ to $48$. With doubling, at most 88 rows can be right (7.2%). With full scaling on the ring, the best single number is $t = 41$, which is right on the 17 rows with $2a + 3b = 101$ (1.4%); the best number without wrapping around, $t = 2$, is right on the 16 rows with $b = 2a$. Pairs with $a = b$ are mapped to $a$ and are always wrong.

**Why the ceiling applies to our models (Proposition 5).** Formally the value-axis model is equivariant to a shift of the whole puzzle, so Proposition 5 allows it to escape the ceiling. Its rules, however, score a possible answer only through its distance from the two values of the question row, through a vector that summarises the complete rows without reference to particular values, and through counts of how often the value occurs in the puzzle. No rule computes the distance between values of different rows. The counts help little. A predictor that prefers sums whose offsets occur in the complete rows is right on 4.8% of the unseen rows and 6.7% of the test rows, and in a simulation the best use of the occurrences that we found is right on 8.4% of the table instead of 7.9% (`analysis/occurrence_ceiling.py`). The ceiling is therefore exact for predictors that use the question row alone and approximate for our models.

**Every transformation and its case (Section 3.5).**

| Transformation | Case | Why | Tested in |
|---|---|---|---|
| Order of the objects in a panel; order of the candidates | Data symmetry | The order in a list has no meaning | All models |
| Components of `left-right` and `up-down` | Data symmetry | Both are generated in the same way | Sections 6.2, 6.3 |
| Size and colour (I-RAVEN-X) | Data symmetry | Both are generated in the same way | Sections 6.2, 6.3 |
| Type and size or colour | Out of support (valid without Arithmetic) | Different numbers of values; type never follows Arithmetic | Section 6.4 |
| Rows 1 and 2 (rows of three) | Data symmetry | The rows are drawn independently | Sections 6.2, 6.5 |
| Rows 1 and 2 (rows of ten) | Out of support, still valid | Distribute rows are shifted copies of row 1 | Section 6.5 |
| Middle columns (rows of ten) | Out of support, valid for Arithmetic and Distribute answers | The order in a sum does not matter, but the values are distributed differently in every column | Section 6.6 |
| Columns 1 and 2 (rows of three) | Out of support, not valid for Progression | The step loses its direction | Section 6.7 |
| Values $v$ and $v_{\max} - v$ treated as equal | Conflicting | The reflected puzzle occurs and has the reflected answer | Appendix G.4 |
| Shift of all values | Data symmetry for Constant, Progression, Distribute and midpoint; conflicting for a sum | The sum of two shifted numbers is not the shifted sum | Chapter 7 |

**Propositions 6 to 11 (Section 3.6.4).**

**Proposition 6 (Shift and doubling).** Write every step $d = b - a$ as an odd number times a power of two, $d = m \cdot 2^j$. A model that is equivariant to shifts, and that measures every row in units of $2^j$, treats all steps with the same odd part $m$ alike. For the midpoint this leaves **26 orbits**. A step that never occurred in training can then be answered exactly when a step with the same odd part did.

For example, a model that has seen the step 6 can also answer the steps 12 and 24, since all of them have the odd part 3. It cannot answer the step 10, whose odd part is 5.

**Proposition 7 (Shift and full scaling).** A predictor that is equivariant to all shifts and all scalings has the form $f(a, b) = a + t(b - a)$ with a single number $t$, for all $a \ne b$.

*Proof.* Every pair with $a \neq b$ can be obtained from $(0, 1)$ by a scaling with $b - a$ and a shift by $a$. The answer for $(0, 1)$ therefore fixes all others, and $t = f(0, 1)$. $\blacksquare$

One number is left to learn. It is $t = \tfrac{1}{2}$ for the midpoint, $t = 2$ for Progression and $t = -1$ for mirror. But this strong symmetry has a side effect. Because every pair looks like $(0, 1)$ to the model, the question row no longer shows how large the step is, and nothing in it distinguishes a midpoint row from a Progression row. The model has to learn from the two complete rows which rule applies. Section 7.7 shows that this can fail.

**Proposition 8 (Operand shifts).** A predictor that is equivariant to both operand shifts has the form $f(a, b) = a + b + k$ with a single number $k$.

*Proof.* Shift the first operand by $-a$ and the second by $-b$. Then $f(0, 0) = f(a, b) - a - b$. $\blacksquare$

This symmetry fits the sum as well as full scaling fits the midpoint. It is not an instance of Theorem 3.1, because an operand shift moves a value in one column and leaves the same value unchanged in another, so it is not a renaming of constants. The `plus` facts supply the operation directly: a rule that reaches a candidate only through them has the form of Proposition 8 by construction.

**Proposition 9 (One orbit).** If the symmetry of a model connects all inputs, its answer on one input fixes its answer on all others.

The number of orbits thus measures how much of a rule remains to be learned from data, and how much has already been supplied by the design.

**Proposition 10 (Values as real numbers).** Suppose that a model treats values as real numbers and knows that the rule has the form $c = pa + qb$. Then two complete rows with $a_1 b_2 \neq a_2 b_1$ determine $p$ and $q$, and no training on other puzzles is needed.

This is the far end of the scale. Linear rules are difficult only for models that treat the values as symbols. A model that is given ordinary arithmetic on real numbers can solve them from a single puzzle.

**Proposition 11 (Orbits not seen in training).** If a model has a separate free parameter for every orbit, training says nothing about orbits that do not occur in the training data.

The models of Chapter 7 have a separate weight vector for every distance between two values, and nothing connects the vector for one distance with that for the next. We therefore expect them to do no better than guessing, about 1%, on every row whose orbit was not seen in training. Section 7.5 checks this row by row.

**Units in Proposition 6.** On the ring of 101 values, the powers of two generate all non-zero numbers. Scaling by powers of two on the ring would therefore be the same as full scaling. To obtain a step in between, we take the power of two from the ordinary integer difference. The midpoint has the even steps from $\pm 2$ to $\pm 50$, whose odd parts are the 13 odd numbers up to 25, with either sign. This gives 26 orbits.

**Constant rows in Proposition 7.** The proposition concerns pairs with $a \ne b$. A pair $(a, a)$ is unchanged by every scaling around $a$, so the model must answer $a$. On the ring, the number $t$ of the midpoint is 51, the inverse of 2.

**The source of each result (Section 3.8).**

| Result | What is known, and what we add | Reference |
|---|---|---|
| Theorem 3.1 | Known for relational models and for permutations of nodes; we use it as one test for symmetries of rows, components, attributes, columns and values | Šourek et al. (2021); Ravanbakhsh et al. (2017) |
| Proposition 1 | Classical fact of affine geometry | Stevens (1946); Baez (2009); Gallier (2011) |
| Propositions 2, 6–9 | Elementary consequences of the definitions | Reem (2017) |
| Proposition 3 | Gains in sample size are known for kernel methods in the limit, and as bounds in general. **We add** the exact count for finite tables with orbits of different sizes, and its comparison with trained networks | Bietti et al. (2021); Tahmasebi and Jegelka (2023); Sokolić et al. (2017); Elesedy and Zaidi (2021); Sannai et al. (2021) |
| Proposition 4 | A lower bound for invariant classifiers; we apply it to the offsets of a rule on numbers | Wang et al. (2023a) |
| Proposition 5 | The difference between incorrect and extrinsic equivariance is known. **We add** the explicit formula and its consequence for our templates | Wang et al. (2023a); Wang et al. (2023b) |
| Proposition 10 | Addition is native to numerical and vector-symbolic models | Hersche et al. (2023); Camposampiero et al. (2024) |
| Proposition 11 | Related to work on how networks behave outside their training data | Abbe et al. (2023); Boix-Adserà et al. (2024) |

### G.2 Details for Chapter 4

**Encoding (Section 4.1).** On I-RAVEN, each of the four codes (type, size, colour, number) has 10 bits, which with 22 position bits gives 62 numbers per component. On I-RAVEN-X the codes have 10, 50, 100 or 1,000 bits.

**Recognizer (Section 4.3).** `SlotViT` has six Transformer blocks of width 64 and 325,718 weights. It cuts the image into $10 \times 10$ patches of $16 \times 16$ pixels. One shared linear layer turns the state of each of the 22 queries into 22 outputs: one for the presence of an object and 5, 6 and 10 for type, size and colour. The loss covers only the positions that exist in the layout of the panel, and attributes only where an object is present. An object is reported when its probability exceeds 0.5. The share of panels read without error is 100% on `center_single`, `distribute_four`, `left-right` and `up-down`, 99.99% on `in-out`, 99.92% on the $3 \times 3$ grid, and 95.56% on `in-out grid`. The epoch is chosen by the share of panels read without error on the selection puzzles.

**Knowledge of the layout.** The layout is used to select the valid positions and the number of components. The linear classifier that recovers it from the pixels is a ridge regression on the mean and standard deviation of $16 \times 16$ cells of the eight context panels. It is right on 13,991 of 14,000 test puzzles, on all puzzles of six layouts and on 99.55% of the $3 \times 3$ grids. Passing the recognizer's probabilities instead of its decisions gave the same accuracy on validation puzzles (97.13%).

**Facet model (Section 4.4).** It is trained with Adam (learning rate $3 \cdot 10^{-4}$), one puzzle at a time. The first seed selected epoch 55 of 80. The vector of occupied positions is the sum of the 22-bit position codes of the objects. In the printed template some rules declare a $\tanh$ that PyNeuraLogic removes during grounding (Appendix A.2). The equations in Section 4.4 show what is actually computed.

**Variants (Section 4.5).** All options belong to `core/pynl/bench_hub_grounding.py` unless another file is named.

| Variant | Option | Weights |
|---|---|---|
| Labels for components / attributes | `--label-components` / `--label-attributes` | 266,848 / 288,840 |
| Separate weights, same total | `--per-comp-weights` / `--per-attr-weights`, narrower layers | 265,532 / 288,214 |
| Copy links with one gate per panel | `--copy-links` | See Appendix D.1 |
| Copy links with gates by content | `--copy-links --copy-gates content` | See Appendix D.1 |
| Named columns, rows of ten | `--columns named` | 1,411k |
| Column roles | `--columns roles` | 288k |
| Columns 1 and 2 alike | `--columns tie12` | See Appendix D |
| Folded values | `--fold-values` | See Appendix G.4 |
| Value-axis model, shared / per value, `plus` given | `core/pynl/value_axis.py`, `--per-value` | 10.8k / 335k |
| Value-axis model, learned use of `plus` | `core/pynl/value_axis.py --learned-plus` | 19,937 on the ring |
| Doubled / scaled unit | `core/pynl/value_axis.py --scale pow2` / `step` | 14,785 |
| Facet model with unnamed values, without / with `plus` | `core/pynl/facet_axis.py` | 277k / 359k |

The gates of the copy links start almost closed (bias $-6$).

**Baselines (Section 4.6).** The models that read labels are trained with AdamW for 300 epochs, with weight decay 0.5, a cosine schedule and clipped gradients. The MLP also uses LayerNorm. Settings were chosen among 40 runs of the MLP and the Object GNN. Models with 4 to 64 times as many weights and models without regularisation are listed in Appendix D. The ViT uses learning rate $5 \cdot 10^{-4}$, weight decay 0.05, dropout 0.1, and warm-up followed by cosine decay; it sees 25 patches per panel, 200 in total. Its versions have 335k and 3,753k weights, and with rows built in 323k and 3,709k. The Transformer behind the recognizer has six layers and reads $8 \times 22$ position states (309k and 3,661k weights, plus 326k in the recognizer). GNN B connects all nodes of the component to be predicted. Its nodes know whether they belong to a complete row or to the question row, and whether their panel is first, middle or last. An error in the learning-rate schedule affected eight ViT runs, which were repeated (Appendix F.3).

### G.3 Details for Chapter 5

**Test pass (Section 5.1).** Before the test, every saved model was scored again on the unseen validation puzzles and reproduced its recorded accuracy exactly. Without regularisation, the Object GNN reaches 87.8 ± 1.1% and the MLP 60.8 ± 0.1% on the test split (two seeds). The first seed of the facet model, used for the breakdowns, has 97.19% (68.35%) from labels and 97.03% (68.09%) from images.

**Rebuilt per-attribute MLP (Section 5.1).** Each of the 39 networks has three hidden layers of width 1,024. It reads the distribution of the values of its attribute in each context panel and predicts the distribution for the missing panel. The candidate with the lowest cross-entropy is chosen. The script is `core/baselines/learnvrf_mlp.py`. On reduced training sets (Section 5.4) the number of epochs is $50 \times 6{,}000 / N$, which keeps the number of updates constant, and the test split is not used. The three seeds reach 55.8, 56.3 and 56.4% of the unseen puzzles with 300 puzzles per layout, 79.4, 78.8 and 79.1% with 1,000, and 90.8, 90.4 and 90.8% with 3,000.

**ViT on the grid layouts (Section 5.2).** We trained the ViT on the three grid layouts alone, with patches of $8 \times 8$ pixels and with images of $160 \times 160$ pixels. No layout improved by more than 8 points. The training loss went almost to zero while the accuracy on the selection puzzles stayed at 35–42%. The ViT learns the grids only when it is trained on the simpler layouts at the same time.

**Training lengths (Section 5.4).** The PyTorch models train for $300 \times 6{,}000 / N$ epochs on $N$ puzzles per layout, which keeps the number of updates constant. The facet model trains for 200, 120, 80 and 80 epochs at 300, 1,000, 3,000 and 6,000 puzzles, which is 8 times fewer updates at 300 than at 6,000. At 6,000 puzzles the end-to-end system uses the recognizer trained on 2,000 puzzles per layout. The first seed of the facet model has 90.0, 94.1, 96.1 and 97.3% from labels at the four sizes.

**Recognizer with little data (Section 5.4).** Trained on 3,000 puzzles per layout, the recognizer reads all sixteen panels correctly in 96% of the unseen puzzles. Of the puzzles with a misread panel, the facet model solves 78% when both are trained on 300 puzzles, and 89% at 3,000. An earlier recognizer based on ResNet-18, which read 92.6% of the puzzles without error, cost the symbolic template 2.0 points.

**Joint training (Section 5.3).** The layers of the facet model have no bias, and $\operatorname{norm}$ maps the zero vector to itself. An input of $10^{-6}$ in place of 0 is scaled up to length one and changes the direction of the state.

**GNN B without regularisation (Section 5.7).** The network is trained without dropout and weight decay, at a constant learning rate, for 40,000 steps. Compared with the regularised settings tuned on I-RAVEN, this raises its exact accuracy on Arithmetic in rows of ten from 22.7% to 45.1% and 54.0% (two seeds). The same recipe on 1,000 puzzles in which every attribute follows Arithmetic gives 98.0% (one seed). These puzzles contain 3,000 Arithmetic question rows, about as many as the 2,978 in the standard training set. The two settings differ in two respects: the network does not have to infer which rule applies, and it processes each puzzle 1,750 times instead of at most 425. We did not separate these effects.

**Cost (Section 5.8).** Grounding takes 10–165 ms per puzzle, once at the start of a run. For the facet model with unnamed values and `plus` this adds up to 2–4 hours.

### G.4 Details for Chapter 6

**Training lengths (Section 6.1).** The models train for 300 epochs with 100 or 200 puzzles, 200 with 600 to 1,800, 120 with 1,000, and 60 with 6,000.

**Gains per seed (Section 6.2).** The gain from shared weights lies between 12.0 and 15.4 points for components at 100 puzzles, between 11.5 and 15.7 for attributes at 600, and between 4.8 and 8.1 for attributes at 6,000. On the test split, separate weights for components reach 88.3 ± 0.6% with 200 puzzles, against 88.4 ± 1.3% for shared weights with 100. For attributes, shared weights with 600 puzzles reach 68.3%, between 65.0% and 72.3% for separate weights with 1,200 and 1,800. For the ViT with rows built in, the gains of the three seeds at 3,000 puzzles range from 8.6 to 28.0 points.

**The unseen combination (Section 6.4).** Compared with training on all 6,000 puzzles per layout, the facet model loses 2.1 points of exact size and GNN B 1.6. The single seeds of the labelled models give 65.5, 53.9 and 65.9% (facet model, `--label-attributes`) and 42.3, 26.0 and 38.0% (GNN A). In matched accuracy on the same puzzles, the labelled facet model falls from 97.9 ± 0.3% to 91.7 ± 1.6% and GNN A from 97.4 ± 0.1% to 86.7 ± 3.4%. This experiment uses the unseen puzzles only and was not repeated on the test split.

**Copy links (Section 6.5).** On the test split the model with one gate per panel reaches 96.7 ± 0.5% and the one with gates by content 93.7 ± 1.9%. When the links copy the values of an unrelated puzzle, they improve the model by 1.9 points, against 12.4 points for genuine links (one seed). For GNN A, exact Distribute falls from 59.9% to 1.0% when rows 1 and 2 are exchanged. Trained without regularisation, with the settings of GNN B in Appendix G.3, GNN A reaches 96.9% (49.6%) and 98.2% (46.8%) with two seeds, and 58.2% (22.1%) and 56.1% (21.4%) with rows 1 and 2 exchanged. Its exact accuracy on Arithmetic is 44.1% and 36.8%.

**Column roles (Section 6.6).** On the test split the model with column roles matches 94.3 ± 0.5% and the one with named columns 87.1 ± 2.0%.

**Columns 1 and 2 treated alike (Section 6.7).** On the test split this model matches 98.9% (94.3% exact) with 6,000 puzzles and 92.6% (78.4%) with 600; the normal model has 99.6% (97.7%) and 95.7% (82.6%). The unseen puzzles contain 238 additions and 224 subtractions that can be told apart. With 6,000 puzzles, subtraction recovers to 89.3% (96.9% in the normal model) and addition is at 89.5% (92.9%).

**Folded values (Section 6.7).** This version of the facet model assigns the same input code to the values $v$ and $10 - v$, as if the value axis were folded in the middle (I-RAVEN-X, rows of three, values from 0 to 10, one seed). A puzzle and its reflection then have identical inputs but different answers. If both occur equally often, the model can be correct on only half of them. Arithmetic is affected as well, although the reflection of a sum is not a sum: the rows $0 + 3 = 3$ and $0 + 7 = 7$ have the same folded inputs. The ceilings lie above one half, because the value 5 is its own reflection and because some reflections never occur. The value 10, for example, is generated only under Distribute.

We computed the ceilings by enumerating the rows of every rule and choosing, for each folded context, the most probable answer (`analysis/fold_ceilings.py`); for Arithmetic, the frequencies of the rows are taken from the data. They are 60.0% for Constant, 74.1% for Progression, 54.5% for Distribute and 68.6% for Arithmetic. Averaged over the rules, this is 62.9% for type, which never follows Arithmetic, and 64.3% for size and colour. The ceilings that we recorded before training were 54–56% for the first three rules and none for Arithmetic. That count was incorrect, and the values given here replace it.

| | 600 training puzzles | 6,000 training puzzles |
|---|---|---|
| Facet model, matched | 95.1% | 99.2% |
| Folded values, matched (exact) | 39.7% (14.0%) | 46.6% (13.4%) |
| Folded values, individual attributes, exact (type / size / colour) | 57% / 52% / 49% | 52% / 53% / 50% |

The ceilings are respected, and ten times more data yield no improvement in the exact values. All three attributes remain 6 to 15 points below their ceilings, so another factor limits the model as well, which we did not identify.

The values for individual attributes are obtained with a decoder that rounds each bit independently. Our standard decoder adds up the bits and rounds, which is much less accurate here, with 14.3% of the complete panels on the test split. The reason is the training objective. The squared error is smallest at the average of the possible answers (Wang et al., 2023a, Theorem 4.8), and for the equally likely answers $v$ and $10 - v$ this average is 5. The ceilings hold for every decoder.

### G.5 Details for Chapter 7

**The lookup rule (Section 7.1).** The next value is $b = g(a)$ and $c = g(b)$ for a fixed function $g$ on 0–50. We chose $g$ so that no exchange of values leaves the rule unchanged, and checked this by colour refinement.

**The value-axis model (Section 7.2).** For one attribute, let $x_p$ be the value in panel $p$, $v$ a possible answer, and $w_k$ the weight vector for distance $k$. Let $(p, q)$ be neighbouring panels of row $\rho$, and $(p_a, p_b)$ the two panels of the question row. Three counts are used as well: $\pi_\rho(v)$, how often $v$ occurs in row $\rho$; $\delta_\rho$, the number of different values in the row; and $\kappa_\rho$, the number of values it shares with the question row. The shared model computes

```math
h_p(v) &= w_{v - x_p}\\
e_{p,q}(v) &= \tanh\big( M_1 h_p(v) + M_2 h_q(v) \big)\\
d_\rho &= M_4 \operatorname*{mean}_{(p,q) \in \rho} M_3 \sum_{v} e_{p,q}(v)\\
c &= \tanh\Big( N_1 \operatorname*{mean}_{\rho = 1,2} d_\rho + N_2 d_3 + a_1 \operatorname*{mean}_{\rho = 1,2} \delta_\rho + a_2 \delta_3 + a_3 \operatorname*{mean}_{\rho = 1,2} \kappa_\rho + b_1 \Big)\\
c' &= \tanh(N_3 c + b_2)\\
o(v) &= \tanh\Big( N_4 c' + K_1 h_{p_b}(v) + K_2\, e_{p_a,p_b}(v) + a_4 \sum_{\rho = 1,2} \pi_\rho(v) + a_5\, \pi_3(v) \Big)\\
P(v) &= \operatorname{softmax}_v \; n^{\top} \tanh\big( N_5\, o(v) + b_3 \big)
```

The lines give the state of the value $v$ as seen from panel $p$, the state of two neighbouring panels, the row descriptor, the rule (two lines), the state of the answer $v$, and its probability. The model is trained with the squared error between $P$ and the one-hot vector of the right value. Everything that depends on $v$ is a distance or a count, so a shift of all values shifts $P$. The per-value model uses the 51 values without the ring and gives $w$ and the matrices an index for the value. With addition facts, a state is passed along the rows through `plus(U, W, V)` and enters $c$ and $o(v)$. The doubled and scaled models measure $v - x_p$ in the unit of the row. The repaired descriptor adds the term $M_6 \operatorname{mean}_{(p,q)} M_5 w_{x_q - x_p}$ to $d_\rho$.

**The ceiling in the runs (Section 7.4).** Over all 172 evaluated epochs of the nine shared runs on the sum, 8 lie above 7.9%, the highest at 9.7%. With 507 rows the standard error at 7.9% is 1.2 points. Mirror stays slightly below the midpoint in the shared model because its steps can also be $\pm 1$, so more of its rows look like a Progression (81 of 503, against 33 of 505).

**Exactness of the stronger symmetries (Section 7.7).** The scaled model is equivariant to every shift and scaling on all test puzzles, with a largest difference of $2 \cdot 10^{-17}$. The doubled model is equivariant to doubling on the 68–81% of puzzles in which the doubled steps stay within $\pm 50$, and not on the others.

**The look inside the models (Section 7.7).** The table gives the largest difference between the mean row descriptor of a midpoint row and that of a Progression row, over all features (`analysis/twins_probe.py`).

| Trained models | Exact on midpoint | Largest difference |
|---|---|---|
| Scaled, seed 2 (100 and 600 puzzles) | 100.0%, 100.0% | 1.4 to 1.5 |
| Scaled, seeds 1 and 3, and all scaled models with a gate (10 runs) | 19.0% to 30.5% | Below 0.0001 |
| Shared, with and without a gate (12 runs) | 0 of 33 rows with step $\pm 2$ | Below 0.0001 |
| With the repaired descriptor (18 runs) | Section 7.7 | 0.9 to 2.0 |

The first descriptor adds $e_{p,q}(v)$ over all values of the ring. Since the sum of $w_{v - x_p}$ over all $v$ is the same for every $x_p$, the step can survive only through the curvature of the $\tanh$. In the failed runs of the scaled model, the network fell back on values that rows happen to share. It solved 101–107 of the 108 rows where this helps and almost none of the others. With the first descriptor and 600 puzzles, the doubled model solved 1, 11 and 1 of the 152 rows that look like a Progression in its unit, and 330–340 of the other 353. The gate mentioned in Section 7.7 multiplies the features of the answer by a function of the rule (1,056 weights). With it the scaled model stayed at 20–30%.

**The linear fit (Section 7.8).** The script is `analysis/twins_linear_fit.py`. The fit also solves 98.6–99.3% of Progression and all of Constant. All its misses on linear rules are puzzles in which the two complete rows do not determine $p$ and $q$.

**The facet model with unnamed values (Section 7.9).** Figure G.1 shows its graph for one attribute. With distances up to 2 and two layers, a value can influence others up to a distance of 4. For values at least 2 away from both ends of the range, a shift changes the output by at most $1.1 \cdot 10^{-16}$. The model with `plus` was at 100% from the first evaluation (epoch 5). In the test with larger values, a puzzle whose gaps exceed 4 can be compressed to one with values up to 50 without changing the computation, which we confirmed on 102 attributes with random weights. This covers all of Constant and Distribute and about half of Progression with values up to 1,000.

![**Figure G.1.** The facet model with unnamed values and addition facts on an Arithmetic attribute with rows of three (`7 = 3 + 4`, `8 = 3 + 5`, `7 = 5 + ?`, so the answer is `2`). Facts about distances (purple) and messages within a row (blue) work in the same way at every value. Information that is passed along the addition facts (orange) carries sums and differences along the row to a check of the complete rows and to the answer.](../figures/facet_axis_iravenx.png)

---

## Appendix H. The I-RAVEN-Weave dataset

In all puzzles used in this thesis, the rules act along the rows (Section 8.4). I-RAVEN-Weave is a dataset that we constructed without this restriction. The name refers to its rules, which run through the matrix in several directions, like the threads of a fabric. This appendix describes the puzzles, their construction, the checks of the data, and first results. The conclusions of the main text do not depend on it.

### H.1 The puzzles

A puzzle has the format of I-RAVEN: eight context panels, eight candidates, and one of the seven spatial layouts of Section 2.1. An eighth layout consists of line drawings, composed of twelve possible line segments. The objects have a type, a size and a colour, with the same numbers of values as in I-RAVEN, a position, and two further attributes: an *angle*, in steps of 45°, and a *mirror image*. In I-RAVEN the angle is a distractor. Here it follows rules, and the five shapes are asymmetric, so that all 16 combinations of angle and mirror image look different.

Every puzzle belongs to one of seven rule types, which are equally frequent:

| Rule type | Description |
|---|---|
| Single direction | All attributes follow rules along the same direction: rows, columns, or diagonals that continue at the opposite edge |
| Rows and columns | Some attributes follow rules along the rows, the others along the columns |
| Joint | The value of an attribute combines one contribution of its row and one of its column, so that neither direction explains it alone |
| Whole matrix | Panels are reflections or half turns of the panels on the opposite side of the matrix |
| Moving objects | Two or three objects move and turn independently of each other. Objects that meet cover each other or cancel out |
| Coupled | One attribute controls another. For example, the colour determines by how much the object turns next |
| Set operations | The third panel contains the union, the intersection or the symmetric difference of the positions or lines in the first two |

Along a line, size and colour follow the rules of I-RAVEN, a cyclic progression, or a reflection of the value range. The angle changes by a fixed turn or by a reflection, among others. The type has no natural order. It is therefore either constant or follows Distribute Three. Figure H.1 shows four examples.

![**Figure H.1.** Four puzzles of I-RAVEN-Weave, with the correct candidate framed. (a) Every row contains the same three types, and the size grows by one step from panel to panel, with the smallest size following the largest. Down the columns, the colour alternates between a light and a dark shade. (b) In every row, the third panel is the first one reflected top to bottom. In every column, it is the first one turned by 180°. (c) Each of the three objects moves by its own rule, and two objects that meet cancel out, as in the first row. (d) Down every column, the third panel contains the lines that occur in exactly one of the first two.](../figures/iraven_weave.png)

### H.2 Construction

**One answer per context.** For every generated context, a solver tries all rules of the dataset and collects the panels that they allow as an answer. A puzzle is accepted only if this set contains the correct panel and no other. The context alone therefore determines the answer, which is important for models that generate the missing panel without access to the candidates.

**Candidates.** In most puzzles, the candidates combine two values for each of three properties, so that each value occurs four times and the candidates are balanced, as in I-RAVEN. The properties are chosen such that the rule type is tested: if the rules act along rows and columns, for example, at least one of the three depends on the rows and another on the columns. For rules on the whole matrix, the candidates are the eight images of the first panel under quarter turns and reflections. For moving objects, two objects meet in the answer panel in half of the puzzles, and four of the incorrect candidates then follow the other rule for collisions.

**Rows and columns are interchangeable.** The generator treats both directions alike. If the context of a puzzle is transposed, the result is again a valid puzzle with the same answer, in contrast to I-RAVEN (Section 8.4).

**Size.** The dataset contains 24,000 puzzles for training, 2,400 for model selection, 8,000 for validation and 8,000 for testing, distributed evenly over the eight layouts. Moving objects and set operations require several positions and occur in three and four layouts, respectively. Every puzzle is available as symbolic attribute values and as images of $160 \times 160$ pixels per panel.

### H.3 Checks

| Check | Result |
|---|---|
| Test puzzles whose context allows exactly one answer | 100% |
| Test puzzles with the same single correct candidate after transposition | 100% |
| Puzzles of the types rows and columns, joint, and coupled that can be solved along a single direction (test) | 0% |
| Contexts that occur more than once in the dataset, also up to transposition, reflection and half turns | 0 |
| Accuracy of a classifier restricted to the candidates (validation) | 13.1% (chance 12.5%) |
| The same with the number of context panels that contain each value | 37.0% |
| The same with the positions of these panels | 57.8% |

The classifiers are gradient-boosted trees without any knowledge of the rules. The last two are evaluated on the 5,857 validation puzzles without moving objects and line drawings. They do not measure shortcuts alone, because a rule also determines how often a value occurs. Rather, they provide a baseline that a model should exceed clearly before its accuracy is attributed to the inference of rules.

Two limitations remain. The rules were designed by us, so the dataset measures competence on puzzles from another known generator, and it has not yet been solved by human participants, so its difficulty for people is unknown.

### H.4 First results

Every score in this section comes from a single run and was computed once on the 8,000 test puzzles. The facet model has not been applied to the dataset, because its template connects panels only along the rows and has no attributes for the angle and the mirror image. The learned solvers are small Transformers with about 261,000 weights. They read the symbolic attribute values and, like the facet model, predict the missing panel without access to the candidates. We compare three versions:

- **Mixed attributes, transposition built in.** Every attribute of every object can attend to every other. Pairs of panels that are exchanged by a transposition of the matrix share their weights, so exchanging rows and columns cannot change the answer.
- **Mixed attributes, labelled panels.** The same, but every panel and every component has an identity of its own, and the model can distinguish rows from columns.
- **Separate attributes, transposition built in.** The first version with one restriction: attention between different attributes and between different components is blocked. The number of weights is the same.

| Matched accuracy on the test split (chance 12.5%) | 300 training puzzles per layout | 1,000 | 3,000 |
|---|---|---|---|
| Mixed attributes, transposition built in | 14.4% | 38.3% | 71.8% |
| Mixed attributes, labelled panels | 14.5% | 20.2% | 48.6% |
| Separate attributes, transposition built in | **38.6%** | **56.9%** | **74.8%** |
| GNN on objects / MLP | 13.1% / 13.1% | 13.4% / 13.6% | 18.3% / 14.8% |
| ResNet on images, trained to select a candidate | 13.2% | 20.6% | 35.5% |
| Recognizer and programmed rules, from images | 97.4% | 99.8% | 99.98% |

**The images can be read reliably.** The last row combines a recognizer similar to `SlotViT` with the solver of Section H.2, which knows all rules. It is an upper reference and not a competitor, because every puzzle was accepted only if this solver finds exactly one answer. The learned solver loses nothing behind the same recognizer (71.8% at 3,000 puzzles).

**A symmetry of the data helps.** Since the generator treats rows and columns alike, transposition is a data symmetry here. Building it in raises the accuracy by 18 points with 1,000 puzzles and by 23 with 3,000. With 300 puzzles, both versions remain near chance.

**Separate attributes help with little data, but not for every rule.** With 300 puzzles, the version with separate attributes is the only learned solver clearly above chance. With 3,000 puzzles, its advantage is small on average and depends on the rule type:

| Rule type (3,000 puzzles per layout) | Mixed attributes | Separate attributes |
|---|---|---|
| Single direction | 80.0% | **81.8%** |
| Rows and columns | 76.9% | **88.3%** |
| Joint | 69.0% | **92.6%** |
| Whole matrix | **89.0%** | 85.4% |
| Moving objects | **45.1%** | 36.9% |
| Coupled | **82.7%** | 63.5% |
| Set operations | 59.8% | **75.1%** |

The version with separate attributes is behind on coupled rules, in which one attribute controls another, and on moving objects. The assumption that attributes can be treated separately is thus subject to the same trade-off as the symmetries in the main text: it saves data where it holds and costs accuracy where it does not.

**Limits.** We had recorded predictions for these runs, and two of them were not met. The version with mixed attributes and built-in transposition was expected to reach at least 75% matched (71.8%) and 40% exact (31.9%), and the ResNet was expected to stay below 50% on rules for the whole matrix, where it reached 84.0%. The scores should also be read against the 57.8% that a classifier without any knowledge of the rules reaches on a part of the puzzles (Section H.3). None of the learned solvers generates the complete panel exactly in more than 36.3% of the puzzles.
