# Chapter 3. Symmetry in a lifted template

This chapter develops the theoretical foundation of the thesis in two parts. Sections 3.1 to 3.4 establish how symmetries enter a lifted relational template, why they hold identically across all parameter assignments, how background relations narrow the resulting symmetry group, and how an individual symmetry can be removed either with or without preserving parameter sharing. Section 3.5 classifies transformations by their effect on procedurally generated puzzles, while Sections 3.6 and 3.7 derive pre-training orbit counts that predict both the sample complexity saved by an aligned symmetry and the accuracy ceiling imposed by a conflicting one.

The mathematical proofs are deliberately elementary; the contribution of the chapter lies in connecting every formal statement either to a zero-training numerical symmetry check or to an exact finite-table orbit prediction tested empirically in Chapters 6 and 7.

## 3.1 Templates, samples, and renamings

Following Section 2.3, let a lifted *template* $T$ be a finite set of weighted first-order rules. Rule arguments are typically logical variables, though rules may also reference specific domain constants—for example, `col(P, "c1")` restricts `P` to panels in the first column. We refer to all constants appearing explicitly in $T$ as its *named constants*.

A *sample* is a finite set of ground facts $F$ representing one puzzle (or one structural component of a puzzle; Section 4.4). We partition $F$ into two subsets:

- **Puzzle facts**, encoding the observations of a specific matrix: which objects reside in each panel, their component memberships, and their attribute encodings.
- **Background facts**, encoding the structural frame shared across every puzzle in a dataset: row memberships, which rows are complete, column indices or roles, and—in value-axis templates (Section 4.5)—relational structure over attribute values such as offsets or sums.

Grounding $T$ on $F$ produces an acyclic computation graph in which every derived ground atom $a$ evaluates to a real vector (or scalar), denoted $\mathrm{val}_F(a)$.

A *renaming* $\sigma$ is a bijection on the universe of constants, extended naturally to ground atoms by replacing each constant argument $c$ with $\sigma(c)$ and to fact sets pointwise, $\sigma(F) = \{\sigma(f) : f \in F\}$, preserving every numeric fact value ($\mathrm{val}_{\sigma(F)}(\sigma(f)) = \mathrm{val}_F(f)$). A domain transformation $g$ of a puzzle *is represented by a renaming* if there exists a bijection $\sigma$ mapping the puzzle's complete fact set $F$ onto the transformed puzzle's fact set (including identical numeric values on renamed facts). For instance, swapping context rows 1 and 2 corresponds to permuting their panel identifiers together with row constants `r1` and `r2`; mirroring a `left-right` puzzle swaps component constants `k0` and `k1`; and exchanging size and colour permutes their attribute constants. Conversely, translating an object across grid slots alters numeric entries inside a fixed 22-dimensional occupancy vector rather than permuting symbolic constants, and attaching fixed constant identifier vectors (`cid(k0) = [1, 0]`, `cid(k1) = [0, 1]`) breaks fact-value preservation under $k_0 \leftrightarrow k_1$ (`Section 3.4`).

As defined in Section 2.4, a symmetry $g$ is *built into* a model when $f(g \cdot x) = g \cdot f(x)$ holds for every parameter assignment. In practice, a PyNeuraLogic template splits into two parts, $T = T_{\text{core}} \cup T_{\text{pack}}$: a relational reasoning core $T_{\text{core}}$ producing pre-serialization output atoms (such as `oa(G, A)` per attribute or `s(A, V)` per value) using only symmetric multiset aggregations, followed by a weight-free canonical serialization rule $T_{\text{pack}}$ that packs those atoms into a fixed vector (`Combination.CONCAT`) and applies an elementwise `sigmoid` or `softmax`. Although $T_{\text{pack}}$ names the ordered output slots (e.g. `type, size, color` or `v0..vM`), elementwise `sigmoid` and `softmax` commute with coordinate permutations ($\operatorname{softmax}(\pi z) = \pi \operatorname{softmax}(z)$). Equivariance of $T_{\text{core}}$ under a renaming $\sigma$ therefore guarantees exact invariance (when output query atoms are fixed by $\sigma$, as under row exchange) or coordinate-permutation equivariance (when output atoms are indexed by moved constants, as under attribute or value shifts) for the full packed network output.

## 3.2 The renaming theorem

**Theorem 3.1 (Renaming invariance).** Let $T_{\text{core}}$ be a lifted template whose rule aggregations depend only on the multiset of incoming ground rule-body values (excluding order-dependent aggregations such as `Aggregation.CONCAT`; Appendix A.6), and let $\sigma$ be a renaming of constants that fixes every named constant occurring in $T_{\text{core}}$. Then for every ground atom $a$ of $T_{\text{core}}$ and every assignment of rule weights,

```math
\mathrm{val}_{\sigma(F)}(\sigma(a)) = \mathrm{val}_F(a).
```

*Proof.* Consider any rule $r \in T_{\text{core}}$ grounded via variable substitution $\theta$. Because $\sigma$ fixes every constant explicitly written in $r$, applying $\sigma$ to the ground rule $r\theta$ yields $r(\sigma \circ \theta)$, which is another valid grounding of the same template rule $r$. Its body atoms are derivable from $\sigma(F)$ if and only if those of $r\theta$ are derivable from $F$. Since $\sigma^{-1}$ likewise fixes all named constants of $T_{\text{core}}$, composition with $\sigma$ establishes a weight-preserving graph isomorphism between the ground computation graphs of $T_{\text{core}}$ over $F$ and over $\sigma(F)$ (which also preserves grounded in-degrees, so PyNeuraLogic's `chain_pruning` pass in Appendix A.2 acts identically on $a$ and $\sigma(a)$). Because every aggregation operator depends only on the multiset of incoming rule-body values sharing head $a$, and fixed-arity body combinations preserve argument order term by term, $\sigma$ maps incoming evaluations at $a$ bijectively onto those at $\sigma(a)$. On base facts $f \in F$, $\mathrm{val}_{\sigma(F)}(\sigma(f)) = \mathrm{val}_F(f)$ holds by definition. Structural induction over the topological depth of the acyclic ground graph extends the identity to every atom $a$. $\blacksquare$

A puzzle transformation $g$ is therefore guaranteed to be an exact built-in symmetry of the full model $T = T_{\text{core}} \cup T_{\text{pack}}$ whenever two sufficient conditions hold:

1. **Fact-level closure:** $g$ acts on the sample's full fact set $F$ (including background facts and numeric fact values) as a constant bijection $\sigma$.
2. **Unnamed core action:** $T_{\text{core}}$ names no constant moved by $\sigma$ (and $T_{\text{pack}}$ applies only an $S_k$-equivariant elementwise readout across the permuted output coordinates).

These conditions are sufficient rather than necessary (distinct named rules could share identical numerical weights by coincidence), and naming a constant permits—rather than forces—asymmetry, though random parameter initialisation breaks symmetry immediately in practice. Structurally, Theorem 3.1 generalises GNN node-permutation equivariance from homogeneous graph vertices to arbitrary typed entities—rows, components, attributes, columns, or discrete attribute values—governed uniformly by which constants remain unnamed.

**Zero-training numerical verification.** Every built-in symmetry claimed in this thesis was verified numerically prior to training (`core/pynl/facet_symmetry_check.py`, and `--check-shift` / `--check-scale` in `core/pynl/value_axis.py`) by evaluating randomly initialised templates across multiple random draws on unseen puzzles before and after transformation. Wherever Theorem 3.1 applies, maximum output discrepancies lie between $0$ and $10^{-15}$ (floating-point summation rounding). Wherever a rule names a moved constant, outputs shift by 0.37 to 1.0.

## 3.3 The three design choices and symmetry-group selection

Theorem 3.1 organises lifted relational design—and the empirical structure of this thesis—around three explicit choices:

1. **What the template names (structure):** which entities and structural slots receive distinct predicates or named constants. Our facet model instantiates one node per `(object, attribute)` pair, establishing the representational granularity evaluated in Chapter 5.
2. **What the template leaves unnamed (symmetry):** which domain constants appear exclusively through quantified variables, automatically enforcing permutation invariance or equivariance across those constants (evaluated in Chapter 6).
3. **Which background relations the template supplies (knowledge):** relational facts such as `next`, `off`, or `plus` that link unnamed constants. Background relations simultaneously restrict the symmetry group of unnamed constants and inject domain operations that need not be learned from scratch (evaluated in Chapter 7).

A tensor or graph neural network makes analogous choices via graph connectivity, omitted positional/type features, and edge relations; lifted templates express all three in one declarative language where Theorem 3.1 certifies the resulting group.

Specifically, the symmetry group guaranteed by Theorem 3.1 is the automorphism group of the background facts fixing all named constants: every bijection $\sigma$ satisfying $\sigma(c) = c$ for named constants $c$ and $\sigma(F_{\text{bg}}) = F_{\text{bg}}$. Leaving constants unnamed starts from the full symmetric group over those constants; adding background relations intersects that group with the automorphisms of the added predicates:

- **Complete rows (`full(r1)`, `full(r2)`).** Both complete context rows carry identical unary markers while the third row is named explicitly (`inrow(P, "r3")`), enforcing exact invariance under row exchange `r1` $\leftrightarrow$ `r2` while keeping the question row distinct.
- **Named columns versus column roles (`col`).** On 3-column matrices, naming `"c1"`, `"c2"`, and `"c3"` prevents column permutations, preserving directional Progression rules. On 10-column I-RAVEN-X matrices, replacing indices with *column roles* (`"first"`, `"mid"`, `"last"`) assigns identical background facts to all eight interior columns, building in the $S_8$ operand-permutation symmetry of multi-column addition and subtraction.
- **Directed adjacency (`next(P, Q)`).** Representing rows as directed chains prevents row reversal (which maps `next` to its transpose) while avoiding absolute column indices (Appendix C.4 and Appendix E).
- **Value-axis offsets (`off(U, V, k)` for $V = U + k$).** Treating attribute values as unnamed constants linked only by signed offsets restricts the full permutation group over values to uniform translations $v \mapsto v + s$. On a cyclic ring $\mathbb{Z}_{2M+1}$, translation is a global automorphism of $F_{\text{bg}}$; on a bounded interval $[0, M]$ without wrap-around (`facet_axis.py` and non-ring `value_axis.py`), boundary values carry fewer offset neighbours than interior values, so shift equivariance holds strictly as a *local receptive-field (light-cone) invariance* on interior configurations ($\min v \ge K, \max v + K \le M$).
- **Ternary addition (`plus(U, W, V)` for $U + W = V$).** Because $(u + s) + (w + s) \neq (u + w) + s$, adding `plus` facts breaks uniform value-shift equivariance and replaces it with addition's native automorphisms, such as joint operand-sum shifts $(u + s, w, v + s)$.

| Background facts | Surviving constant bijection | Built in | Max random-weight discrepancy |
|---|---|---|---|
| `full(Rw)` | Exchange of context rows 1 and 2 | Yes | 3·10⁻¹⁶ |
| `col(P, c)` (named indices) | Column exchanges | No | 0.46 to 0.96 (columns 1 ↔ 2) |
| `col(P, "mid")` (column roles) | Any permutation of middle columns | Yes | 4.4·10⁻¹⁶ (named: 0.38) |
| `off(U, V, k)` | Uniform shift of all values | Yes | 3·10⁻¹⁷ |
| `off` and `plus` | Joint shift of one operand and sum | Uniform shift broken | 0 on 94–97% of puzzles; up to 2.8·10⁻³ where sums change |

Symmetries across distinct layouts could likewise be declared relationally—for instance, encoding component correspondences across `left-right` and `up-down` via a background reflection relation while leaving layout identifiers unnamed—though within-puzzle variable sharing suffices for all experiments in this thesis.

## 3.4 Two mechanisms for breaking a symmetry

To isolate what a built-in symmetry contributes empirically (Chapter 6), we remove individual symmetries from a template by violating either Condition 1 or Condition 2 of Theorem 3.1:

- **Condition 1 violation — Identifying labels (parameter sharing preserved).** We keep the template rules unchanged (all rule matrices remain shared), but attach fixed one-hot identifier facts to the exchangeable constants—`cid(k0) = [1, 0]`, `cid(k1) = [0, 1]` for components, or one-hot `aid(A)` vectors for attributes—fed into panel summaries. Permuting components or attributes moves puzzle objects without moving their fixed identifier vectors, breaking fact-level isomorphism (random-weight discrepancy: 0.37 for mirroring components, 0.41 for swapping type and colour) while adding minimal parameters (+320 on 266,528 weights for components; +512 on 288,328 for attributes). Every training example continues to update every shared rule matrix.
- **Condition 2 violation — Separate parameters (sharing and invariance both removed).** We duplicate every weighted rule once per component or once per attribute with explicit constant names in the rule heads and bodies. Distinct constants now route through independent weight matrices (random-weight discrepancy: 0.78 for components, 0.90 for attributes). Because duplicating rules at fixed hidden width multiplies parameter count by 2× (components) or 3.2× (attributes), Chapter 6 evaluates both width-matched and parameter-matched (narrowed) separate-weight ablations.

Comparing the symmetric template against both its *labelled* and *separate-weight* counterparts cleanly separates the sample-efficiency gain of **parameter sharing** from the out-of-distribution guarantee of **exact invariance** (Sections 6.3 and 6.4).

Symmetries can also be broken inadvertently by naming structural addresses. In Section 6.5, assigning per-panel gate rules `gate("p3", ...)` names individual context panels, breaking row-1/row-2 invariance (random-weight discrepancy: 0.99) and allowing the trained network to memorise generator-specific panel addresses; computing gates purely from panel content restores exact row invariance ($4.4 \cdot 10^{-16}$).

## 3.5 A generator-centric taxonomy of symmetries

Whether an architectural symmetry improves or degrades learning depends on how the transformation $g$ acts on valid puzzle–answer pairs $(x, y)$ under the benchmark generator's distribution $p(x)$ (matching the pointwise framework of Wang et al., 2023a):

- **Data symmetry (correct equivariance).** The transformed instance $g \cdot x$ is a valid puzzle with answer $g \cdot y$ and is generated with equal probability, $p(g \cdot x) = p(x) > 0$. Building $g$ in merges equiprobable training orbits without approximation error, directly reducing sample complexity (Section 3.6.2).
- **Out-of-support symmetry (extrinsic equivariance).** The generator assigns zero probability to transformed instances, $p(g \cdot x) = 0$. Within synthetic RPMs, two subcases matter:
  1. *Task-valid extrinsic symmetry:* $g \cdot x$ remains a logically valid puzzle with true answer $g \cdot y$, even though the generator's sampling script never emits it (e.g. swapping rows 1 and 2 on 10-column Distribute puzzles, or permuting interior sum operands). Enforcing $g$ incurs zero approximation error on the true rule while blocking generator-specific shortcuts (Section 6.5) and can improve full-data accuracy when rules ignore the permuted order (Section 6.6).
  2. *Task-invalid extrinsic symmetry:* $g \cdot x$ violates the rule grammar altogether (e.g. swapping columns 1 and 2 on a Progression row). Because $g \cdot x$ never appears at test time, no conflict ceiling is forced, though representing directional rules symmetrically may require extra capacity or samples (Section 6.7).
- **Conflicting symmetry (incorrect equivariance).** Both $x$ and $g \cdot x$ occur in the generator's support ($p(x), p(g \cdot x) > 0$), yet the true answer for $g \cdot x$ differs from $g \cdot y$. An equivariant model is forced to err on at least part of every conflicting orbit, imposing an irreducible error floor regardless of training set size (Section 3.6.3).

Because Wang et al.'s classification applies pointwise, a single transformation—such as uniform value shifting—can act as a data symmetry on Constant, Progression, and Distribute Three while acting as a conflicting symmetry on row-level Arithmetic.

Empirical rule-survival rates measured directly on generated datasets (`analysis/dataset_symmetry_check.py`) confirm these categories. The table below lists the percentage of attribute instances that continue to satisfy a valid rule of the same family after each transformation, ordered as **Constant / Progression / Arithmetic / Distribute**:

| Puzzle transformation | I-RAVEN | I-RAVEN-X ($3 \times 3$) | I-RAVEN-X ($3 \times 10$) |
|---|---|---|---|
| Exchange context rows 1 and 2 | 100 / 100 / 100 / 100 | 100 / 100 / 100 / 100 | 100 / 100 / 100 / **0** |
| Exchange columns 1 and 2 | 100 / **0** / 51 / 100 | 100 / **0** / 55 / 100 | 100 / **0** / 50 / **0** |
| Exchange two middle columns (2 and 3) | – | – | 100 / **0** / 100 / **0** |
| Value reflection ($v \mapsto v_{\max} - v$) | 100 / 100 / **0** / 100 | 100 / 100 / **0** / 100 | 100 / 100 / **0** / 100 |
| Context matrix transposition | 58 / 3 / 1 / 100 | – | – |

Accordingly, every symmetry built into, ablated from, or deliberately mis-specified in our experiments falls cleanly into one of these regimes:

| Transformation | Regime | Generative mechanism | Evaluated in |
|---|---|---|---|
| Intra-panel object order; candidate order | Data symmetry | Arbitrary listing order carries no semantics | All models |
| Components of `left-right` and `up-down` | Data symmetry | Identical sampling distributions and rule frequencies | Sections 6.2, 6.3 |
| Size $\leftrightarrow$ colour (I-RAVEN-X) | Data symmetry | Drawn independently from identical ranges and rule priors | Sections 6.2, 6.3 |
| Type $\leftrightarrow$ size/colour | Out of support (valid away from Arithmetic) | Different domain cardinalities in I-RAVEN (5, 6, 10); type never carries Arithmetic | Section 6.4 |
| Rows 1 $\leftrightarrow$ 2 (I-RAVEN; $3 \times 3$) | Data symmetry | Rows sampled independently under shared rule parameters | Sections 6.2, 6.5 |
| Rows 1 $\leftrightarrow$ 2 ($3 \times 10$) | Out of support (task-valid) | Distribute rows are constant-step cyclic shifts of row 1; swapping breaks the shift pattern without altering the missing value | Section 6.5 |
| Middle columns ($3 \times 10$ column roles) | Out of support (valid for Arithmetic and Distribute answers) | Addition is commutative, whereas the generator samples operands sequentially with position-dependent zero rates | Section 6.6 |
| Columns 1 $\leftrightarrow$ 2 tied ($3 \times 3$) | Out of support (task-invalid on Progression) | Reversing columns 1 and 2 destroys Progression monotonicity without creating conflicting labels | Section 6.7 |
| Value reflection ($v \leftrightarrow v_{\max} - v$ folded to **invariance**) | Conflicting (reflection itself is a valid *equivariance* of Constant, Progression, and Distribute, but `--fold-values` forces $f(v_{\max}-x) = f(x)$) | Constant, Progression, and Distribute instances remain valid with reflected answers $v_{\max} - y \neq y$ (while Arithmetic has no forced cap) | Section 6.7 |
| Uniform value shift ($v \mapsto v + s$) | Data symmetry (on $\mathbb{Z}_{101}$) for Constant, Progression, Distribute, midpoint; conflicting for question-row sum/Arithmetic | Shifting a sum question row $(a, b) \mapsto (a+s, b+s)$ yields another valid question requiring $a+b+2s \neq (a+b)+s$ | Sections 6.2, 7.3–7.9 |

## 3.6 Pricing symmetries via rule-table orbits

To obtain exact pre-training predictions, we analyse the simplest setting where rule orbits can be enumerated completely: predicting the third entry $c$ of a three-panel row $(a, b, c)$ over integer values $0\text{--}50$ from the question-row pair $(a, b) \mapsto f(a, b)$. Where division or modular wrap-around is required, operations are defined over the prime residue ring $\mathbb{Z}_{101}$ used by our ring-convolution templates, in which every non-zero step admits unique division by 2 and arbitrary invertible scaling.

We consider three algebraic transformations (*moves*) on triples $(a, b, c)$:
- **Uniform shift:** $(a, b, c) \mapsto (a + s, b + s, c + s)$;
- **Uniform scaling:** $(a, b, c) \mapsto (ka, kb, kc)$ for $k \neq 0$;
- **Operand-output shift:** $(a, b, c) \mapsto (a + s, b, c + s)$ or $(a, b + s, c + s)$.

A rule *preserves* a move if applying the move maps valid rule triples to valid rule triples; a predictor $f$ *is equivariant to* a move if transforming its inputs transforms $f(a, b)$ identically (e.g. $f(a + s, b + s) = f(a, b) + s$). The *orbit* of $(a, b)$ is the equivalence class of inputs reachable from $(a, b)$ under the model's built-in moves.

### 3.6.1 Algebraic invariances of linear binary rules

**Proposition 1.** A linear rule $c = pa + qb$ preserves uniform shifts if and only if $p + q = 1$. Every homogeneous linear rule preserves uniform scaling. Addition ($c = a + b$) preserves operand-output shifts, whereas midpoint ($c = (a + b)/2$) does not.

*Proof.* Under a uniform shift by $s$, the target shifts to $c + s$ while the rule evaluates to $p(a + s) + q(b + s) = c + (p + q)s$; equality holds for all $s$ if and only if $p + q = 1$. Thus midpoint ($\tfrac{1}{2} + \tfrac{1}{2} = 1$), mirror ($c = 2a - b$, $2 - 1 = 1$), Progression ($c = 2b - a$, $-1 + 2 = 1$), and Constant ($c = b$, $0 + 1 = 1$) preserve shifts, whereas sum ($1 + 1 = 2$) does not. Homogeneity $p(ka) + q(kb) = k(pa + qb) = kc$ holds for all $(p, q)$. Finally, shifting $a \mapsto a + s$ shifts $a + b$ by $s$ (matching $c + s$) but shifts $(a + b)/2$ by $s/2 \neq s$. $\blacksquare$

Enumerating all in-range image triples across our finite $0\text{--}50$ benchmark tables (`analysis/pricing_checks.py`) confirms Proposition 1 directly (the 3% boundary drop for sum under operand-output shifts reflects triples mapped onto $a = 0$, which the generator excludes from sum's table):

| Rule (table size) | Uniform shift | Scaling ($k \in \{2, 3, 5\}$) | Operand-output shift |
|---|---|---|---|
| Sum (1,225 rows) | 0 / 30,325 | 465 / 465 | 39,200 / 40,425 |
| Midpoint (1,250 rows) | 40,400 / 40,400 | 490 / 490 | 0 / 51,450 |
| Mirror (1,250 rows) | 40,400 / 40,400 | 490 / 490 | 0 / 51,450 |

### 3.6.2 Shift-equivariant learners and expected orbit coverage

**Proposition 2.** Any predictor $f(a, b)$ equivariant to uniform shifts takes the form $f(a, b) = b + g(b - a)$ for an unconstrained single-argument function $g$ indexed solely by the first difference $d = b - a$.

*Proof.* Shift equivariance with $s = -a$ requires $f(0, b - a) = f(a, b) - a$, so $f(a, b) = a + f(0, b - a) = b + g(b - a)$ where $g(d) = f(0, d) - d$. Every input pair sharing first step $d = b - a$ lies in a single orbit controlled by one scalar degree of freedom $g(d)$. $\blacksquare$

*Distributional outputs and tie-breaking.* Our neural value-axis models output a shift-equivariant probability vector $P(v + s \mid a + s, b + s) = P(v \mid a, b)$ and predict $\hat{c} = \arg\max_v P(v \mid a, b)$. Proposition 2 governs $\arg\max_v P$ whenever the maximizing value is unique; if an input admits exact ties (for example at uniform initialisation, or whenever a non-trivial input stabilizer $g \cdot x = x$ forces equal probabilities across multiple outputs), deterministic tie-breaking breaks equivariance while equivariant randomized tie-breaking earns at most $1/|\arg\max|$ expected accuracy and therefore cannot exceed the conflict ceilings of Proposition 4.

**Proposition 3 (Expected sample coverage).** For any rule that preserves the learner's symmetry group, observing a single training row from orbit $o$ determines the exact prediction for every row in $o$. If $n$ training rows are sampled independently from a rule table in which orbit $o$ has probability mass $P(o)$, the expected fraction of unseen test rows falling into observed orbits is

```math
\mathbb{E}[\text{coverage}(n)] = \sum_{o} P(o)\,\bigl(1 - (1 - P(o))^n\bigr).
```

*Proof.* By Proposition 2 (or its analogue for any group action preserved by the target rule), all rows in orbit $o$ share a single invariant offset parameter $g^*(o)$, which one observed instance fixes uniquely. Under i.i.d. sampling with orbit mass $P(o)$, orbit $o$ remains unobserved after $n$ draws with probability $(1 - P(o))^n$, and a fresh test draw falls into an observed orbit with probability $\sum_o P(o)(1 - (1 - P(o))^n)$. $\blacksquare$

Evaluating Proposition 3 on midpoint's uniform 1,250-row table prior to any neural training—where 100 and 600 multi-rule training puzzles yield realized question-row counts $n = 57$ (expected $\mathbb{E}[n] = 50$, giving $71.1\%$ prior expectation) and $n = 311$ respectively—quantifies the theoretical sample savings across symmetry groups (`analysis/pricing_checks.py` and `analysis/rule_orbits.py`, where the *counting learner* records one majority-vote offset per orbit given oracle rule identity and question-row supervision):

| Built-in symmetry | Table orbits | 100 puzzles: expected / counting learner | 600 puzzles: expected / counting learner | Question rows for 90% coverage |
|---|---|---|---|---|
| None (one parameter per pair $(a, b)$) | 1,250 | 4.5% / 5.0% | 22.0% / 21.6% | 2,878 |
| Uniform shift ($+s$) | 50 | 74.8% / 80.0% | 98.7% / 99.8% | 107 |
| Uniform shift + doubling ($+s, \times 2^j$) | 26 | 90.5% / 94.3% | 99.3% / 99.8% | 55 |
| Uniform shift + full scaling ($v \mapsto kv + s$) | 1 | 100.0% / 100.0% | 100.0% / 100.0% | 1 |

Proposition 3 predicts the empirical counting learner within sampling variance and shows that shift equivariance alone shrinks the sample budget required for 90% midpoint coverage by a factor of $27\times$ (from 2,878 question rows to 107). Chapter 7 compares trained relational neural networks directly against these theoretical upper bounds.

### 3.6.3 Conflict ceilings and architectural scope

**Proposition 4 (Conflict ceiling).** On a rule whose target offsets $c - b$ vary injectively across every member of each orbit, any shift-equivariant question-row predictor (Proposition 2) can answer at most one row per orbit correctly. On sum's uniform 1,225-row zero-free table ($a, b \ge 1, a + b \le 50$), which spans 97 distinct first differences $b - a \in [-48, 48]$, maximum achievable expected accuracy is $97 / 1{,}225 = \mathbf{7.9\%}$ (and $88 / 1{,}225 = 7.2\%$ when combined with integer 2-adic doubling, or $17 / 1{,}225 = 1.4\%$ under full $\mathbb{Z}_{101}$ affine scaling—where the 25 diagonal pairs $a = b$ are stabilized to $f(a,a)=a \neq 2a$ and the 17 hits arise along the modular wrap-around line $2a + 3b = 101$ at multiplier $t = 41 \bmod 101$, compared with 16 hits along the non-wrapping ray $b = 2a$).

*Proof.* Sum requires $c = b + a$, so $b + g(b - a) = b + a$ holds if and only if $g(d) = a$. Within any fixed first-difference orbit $d = b - a$, distinct pairs $(a, a + d)$ have distinct $a$, so any choice of $g(d)$ matches at most one pair. More generally, rewriting shift-equivariant prediction of $c$ as shift-*invariant* classification of the relative offset $y_{\text{rel}} = c - b$ reduces the maximum accuracy over any orbit distribution directly to the modal-label upper bound $1 - \text{total dissent}$ of Wang et al. (2023a, Theorem 4.3). Note that the severity of this ceiling scales with the ratio $|\text{orbits}| / |\text{table}|$: on smaller domains or skewed zero-heavy operand distributions (such as $3 \times 3$ I-RAVEN-X `0–10`, where ~45% of operands are zero, or 51-row `lookup`), the ratio rises sharply and lifts the ceiling accordingly (Section 7.4). $\blacksquare$

**Proposition 5 (Question-row versus puzzle-wide shift equivariance).** A predictor that observes all three rows of a $3 \times 3$ matrix and is equivariant only to a *simultaneous* shift of all panels is **not** capped at 7.9% on sum.

*Proof.* Define the puzzle-wide estimator from complete row 1 $(a_1, b_1, c_1)$ and question row 3 $(a_3, b_3)$:

```math
\hat{c}_3 = b_3 + (c_1 - b_1) + (a_3 - a_1).
```

Adding $s$ to every panel leaves $(c_1 - b_1)$ and $(a_3 - a_1)$ invariant while shifting $b_3 \mapsto b_3 + s$, so $\hat{c}_3$ is strictly equivariant to puzzle-wide shifts. On any valid sum puzzle, $c_1 - b_1 = a_1$, yielding $\hat{c}_3 = b_3 + a_1 + a_3 - a_1 = a_3 + b_3$ identically (verified on 507 / 507 unseen sum puzzles in `analysis/pricing_checks.py`). Intuitively, a complete sum row anchors the absolute origin $0$ via $a_1 = c_1 - b_1$, which cross-row differences can transfer to the question row. $\blacksquare$

Proposition 5 clarifies why the 7.9% ceiling applies to our shift-equivariant value-axis template in Chapter 7: while the template's formal symmetry is puzzle-wide shift equivariance (making shifted sum matrices *extrinsic* single-point orbits on which Wang et al.'s bound vanishes), its scoring rules evaluate each candidate value $V$ exclusively through $V$'s offsets from the question row's panels $(a_3, b_3)$, a value-independent context vector pooled over complete rows, and additive cross-row value-occupancy counts $\pi_\rho(V)$. Because no rule computes cross-row value offsets such as $a_3 - a_1$, and because rows 1 and 2 are sampled independently of row 3 (so preferring valid sum offsets appearing in rows 1–2 yields only 4.8% on unseen rows and 6.7% on test, strictly below the 7.9% modal offset), the network acts as a single-row predictor governed by Proposition 4.

### 3.6.4 Scaling, operand shifts, and transitive actions

**Proposition 6 (Integer 2-adic doubling equivariance).** Over the prime ring $\mathbb{Z}_{101}$, $2$ is a primitive root ($\mathrm{ord}_{101}(2) = 100$, so $\langle 2 \rangle = \mathbb{Z}_{101}^*$); true modular powers-of-two scaling on $\mathbb{Z}_{101}$ would therefore collapse all $a \neq b$ into a single orbit identical to Proposition 7. To construct an intermediate rung, we instead factor each centred signed integer difference $d = b - a \in [-50, 50] \subset \mathbb{Z}$ uniquely as $d = m \cdot 2^j$ with $m$ odd ($j = \nu_2(|d|) \ge 0$) and normalise row offsets by the 2-adic unit $S = 2^j$ (embedded into $\mathbb{Z}_{101}$ only so unit-step offsets do not truncate at `[0, 50]` endpoints). A predictor equivariant to shifts and this integer 2-adic scaling satisfies $g(2d) = 2g(d)$ whenever $|2d| \le 50$, leaving one free scalar per odd core $m$ (collapsing midpoint's 50 non-zero even steps into **26 orbits**). Consequently, an unseen first step $d$ becomes predictable if and only if a training row exhibited the same odd core $m$.

**Proposition 7 (Full affine equivariance and question-row ambiguity).** On $\mathbb{Z}_{101}$, a predictor equivariant to the full affine group $v \mapsto kv + s$ ($k \in \mathbb{Z}_{101}^*$) computes $f(a, b) = a + t(b - a)$ for a single scalar $t = f(0, 1)$ across all $a \neq b$ ($t = \tfrac{1}{2} \equiv 51$ for midpoint, $t = 2$ for Progression, $t = -1 \equiv 100$ for mirror), while every constant pair $(a, a)$ is stabilized by all 100 maps $v \mapsto k(v - a) + a$, forcing $f(a, a) = a$.

*Proof.* Every pair $(a, b)$ with $a \neq b$ is the image of $(0, 1)$ under $v \mapsto (b - a)v + a$, fixing $f(a, b) = (b - a)f(0, 1) + a$. $\blacksquare$

Proposition 7 carries a crucial structural corollary tested in Section 7.7: because full scaling maps every distinct question-row pair $(a, b)$ to the same canonical representative $(0, 1)$, the question row alone contains zero information about step magnitude and therefore cannot distinguish midpoint from constant-step Progression ($\pm 1, \pm 2$). An affine-equivariant solver can separate rules *only* if its complete-row descriptor preserves intra-row step ratios.

**Proposition 8 (Addition's native automorphisms).** A predictor equivariant to both operand-output shifts $(a + s, b, c + s)$ and $(a, b + t, c + t)$ computes $f(a, b) = a + b + k$ for a single constant $k = f(0, 0)$.

*Proof.* Shifting the first argument by $-a$ and the second by $-b$ gives $f(0, 0) = f(a, b) - a - b$. $\blacksquare$

**Proposition 9 (Transitive symmetry reduces learning to a single constant).** Whenever a model's built-in symmetry group acts transitively on the input domain (producing a single orbit, as in Propositions 7 and 8), the entire predictor is fixed up to its output on one canonical input. Orbit cardinality thus measures how much of the target rule remains to be learned from data versus how much has already been supplied as structural or relational knowledge.

### 3.6.5 Numerical representations and zero-shot linear solving

**Proposition 10 (Zero-shot linear identification).** If attribute values are treated directly as real numbers rather than symbolic constants and the rule class is restricted to $c = pa + qb$, two linearly independent complete rows $(a_1, b_1, c_1)$ and $(a_2, b_2, c_2)$ ($a_1 b_2 \neq a_2 b_1$) uniquely determine $(p, q)$ via $2 \times 2$ linear solving (or minimum-norm least squares) with zero cross-puzzle training.

This proposition establishes the upper boundary of our prior-pricing scale (Section 7.8): difficulty on linear arithmetic rules is strictly a property of models that treat values as discrete symbols without pre-wired algebraic field operations.

### 3.6.6 Out-of-orbit generalisation bounds

**Proposition 11 (Unreached orbits).** In any hypothesis class parameterised independently across orbits—one unconstrained parameter $g(o)$ per orbit $o$—the empirical loss on training data depends exclusively on $\{g(o) : o \text{ observed in training}\}$, leaving predictions on unobserved orbits completely unconstrained by the data.

In our value-axis convolution templates, each discrete offset $k$ possesses an independent weight vector $w_k$ with no smoothness prior tying $w_k$ to $w_{k+1}$. Apart from shared downstream readout projections, Proposition 11 predicts near-zero accuracy (random guessing at $1/101 \approx 1\%$) on any test row whose orbit never appeared during training—a sharp, row-by-row falsifiable prediction verified in Section 7.5.

## 3.7 The prior-pricing hierarchy and theoretical scope

Taken together, Propositions 2, 6, 7, 8, and 10 order relational priors along a single quantitative axis—from 1,250 uncoupled value pairs down to 50 shift orbits, 26 shift-plus-doubling orbits, 1 full-scaling or `plus` orbit, and 0 cross-puzzle parameters under numerical linear regression. At each rung, the orbit count predicts both sample efficiency on compatible rules and conflict ceilings on incompatible ones.

### 3.7.1 Scope and unproved conditions

Four boundaries separate these analytical counts from guaranteed neural-network accuracies:

1. **Orbit separability and hidden-width bottlenecks.** Proposition 3 gives the accuracy of an idealised learner that stores one independent prediction per orbit and perfectly identifies which rule governs a puzzle. A neural network attains this bound only if its latent representations separate distinct rules and orbits without interference. As Section 7.7 demonstrates, pooling pairwise value features over the entire ring $\mathbb{Z}_{101}$ collapses complete-row descriptors to a constant vector, dropping an affine-equivariant model from 100% to ~20% until step-reading features restore separability. Even after that repair, the 50-orbit shift model trails the ideal counting learner by 20 points at 100 puzzles (59.9% vs. 80.0%) before closing the gap at 600 puzzles (98.3% vs. 99.8%)—consistent with packing 50 independent midpoint offset orbits (plus Constant and Progression) through shared width-32 bottleneck matrices ($d = 32 < 50$ orbits) under only 1–2 observations per orbit.
2. **Uncoupled discrete kernels.** Proposition 11 applies to discrete offset kernels with independent per-offset parameters. Architectures with continuous positional encodings or smooth convolutional filters tie nearby offsets and could interpolate across unseen steps.
3. **Architectural mediation of the sum ceiling.** As shown in Proposition 5, the 7.9% sum ceiling stems jointly from shift equivariance and reading candidate scores solely via within-row offsets (and in Section 7.9's bounded-interval `facet_axis` model without `plus`, from the $\pm 2$ kernel's finite value light-cone of radius 4 preventing arbitrary cross-row differences).
4. **Finite value intervals versus the cyclic ring $\mathbb{Z}_{101}$.** On the bounded integer range $0\text{--}50$, shifts and scalings do not form a closed group because transformed values exit $[0, 50]$. Our ring templates embed $0\text{--}50$ into prime ring $\mathbb{Z}_{101}$, where $a + b \le 100$ prevents modular wrap-around on valid sum and midpoint triples ($2c = a + b$ in $\mathbb{Z}_{101}$ coincides identically with integer division $(a + b)/2$), while `doubled` (`--scale pow2`) applies integer 2-adic scaling on $[-50, 50] \subset \mathbb{Z}$ (exact whenever doubled steps stay in $[-50, 50]$) and `plus` facts in Section 7.6 remain non-wrapping ($u + w \le 100$). All orbit counts and ceilings in Section 3.6 are computed directly on the finite $0\text{--}50$ benchmark tables, while exact scaling equivariance acts as an extrinsic symmetry relative to the bounded generator.

## 3.8 Summary of theoretical novelty and attribution

To distinguish established results from our specific contributions, the table below records the provenance of each theoretical component:

| Component | Literature standing and attribution | Reference |
|---|---|---|
| Theorem 3.1 (Renaming) | Lifted-logic instance of relational isomorphism / permutation equivariance; adapted here as a uniform zero-training test across entity, row, role, and value symmetries | Šourek et al. (2021); Ravanbakhsh et al. (2017) |
| Proposition 1 | Classical affine geometry: origin-independent combinations satisfy $\sum_i p_i = 1$ | Stevens (1946); Baez (2009); Gallier (2011) |
| Propositions 2, 6–9 | Elementary functional equations over cyclic rings and transitive group actions | Reem (2017) |
| Proposition 3 (Coverage) | Asymptotic $|G|$-fold sample-complexity gains are known for invariant kernel regression; strict risk gains and quotient covering bounds hold more generally. **Added here:** exact finite-sample orbit coverage on uneven discrete rule tables, tested against counting learners and neural templates | Bietti et al. (2021); Tahmasebi and Jegelka (2023); Sokolić et al. (2017); Elesedy and Zaidi (2021); Sannai et al. (2021) |
| Proposition 4 (Ceiling) | Invariant classification lower bound (Theorem 4.3), applied here to relative shift offsets $c - b$ on discrete rule tables | Wang et al. (2023a) |
| Proposition 5 | Distinction between incorrect single-row equivariance and extrinsic puzzle-wide equivariance, with explicit difference-only construction and template rule audit (**added here**) | Wang et al. (2023a); Wang et al. (2023b) |
| Proposition 10 | Algebraic addition native to numeric / VSA representations | Hersche et al. (2023); Camposampiero et al. (2024) |
| Proposition 11 | Out-of-support neural behaviour connects to minimum-degree Boolean interpolation and failure of MLP reasoning on unseen symbols | Abbe et al. (2023); Boix-Adserà et al. (2024) |
