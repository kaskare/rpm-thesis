# Chapter 3. Symmetry in a lifted template

This chapter develops the theory of the thesis by answering four questions. Under which conditions does a template have a symmetry (Sections 3.1 to 3.3)? How can a symmetry be removed, so that its effect can be measured (Section 3.4)? When does a symmetry agree with the data, and when does it contradict them (Section 3.5)? And how can its value be computed before training (Sections 3.6 and 3.7)?

The proofs are elementary, and most of the underlying ideas are known; Section 3.8 states which parts come from the literature. Our contribution is the connection to practice. Every statement about a symmetry can be verified on an untrained model, and every count yields a number that Chapters 6 and 7 compare with experiments.

## 3.1 Templates and renamings

Recall from Section 2.3 that a *template* $T$ is a set of weighted rules and that a *sample* is a set of facts $F$ describing one puzzle. Most rules contain only variables, but some refer to a particular constant. The atom `col(P, "c1")`, for instance, restricts a rule to panels in the first column. The constants that occur in the rules are the *named constants* of the template.

The facts of a sample are of two kinds. *Puzzle facts* describe the individual puzzle: which objects are in which panel, to which component they belong, and which attribute values they have. *Background facts* are common to all puzzles: which panels form a row, which rows are complete, which panel is in which column, and, in some models, how the attribute values are related, for example that $7 = 5 + 2$.

Grounding the template on the facts yields a computation graph in which every derived atom $a$, such as the representation of row `r1` for the attribute size, is assigned a vector. We denote this value by $\mathrm{val}_F(a)$.

The central notion is a *renaming*, a bijection $\sigma$ on the set of constants. Applied to a set of facts, it changes the constants and leaves all numerical values as they are. Many transformations of a puzzle are renamings. Exchanging the two complete rows corresponds to exchanging `r1` and `r2` together with the identifiers of their panels. Mirroring a puzzle with a left and a right figure exchanges the component constants `k0` and `k1`, and exchanging size and colour permutes the corresponding attribute constants.

Not every transformation is a renaming. If the position of an object is encoded numerically in a vector, moving the object changes a number and not a constant. The same holds if each component carries a fixed identifier vector, such as $[1, 0]$ for `k0` and $[0, 1]$ for `k1`. Exchanging the constants would then also require exchanging the vectors, but these are part of the facts and remain in place. Section 3.4 uses this construction to break a symmetry on purpose.

## 3.2 The renaming theorem

The following theorem says that a template cannot notice a renaming of constants that its rules do not mention.

**Theorem 3.1 (Renaming invariance).** Let $T$ be a template in which all contributions to the same atom are combined by a permutation-invariant aggregation, such as a sum or a mean. Let $\sigma$ be a renaming that fixes every named constant of $T$. Then for every atom $a$ and every choice of the weights,

```math
\mathrm{val}_{\sigma(F)}(\sigma(a)) = \mathrm{val}_F(a).
```

*Proof.* Consider a rule of $T$ and a substitution of constants for its variables under which the rule applies to $F$. Composing the substitution with $\sigma$ yields a substitution under which the same rule applies to $\sigma(F)$, because $\sigma$ fixes the constants that are written in the rule. The inverse renaming gives the converse. The two computation graphs are therefore isomorphic, and corresponding parts stem from the same rule and use the same weights. The values of the facts agree, since a renaming does not change numerical values. By induction over the depth of the graph, corresponding atoms receive the same incoming values up to their order, and since the aggregation is permutation invariant, they have the same value. $\blacksquare$

In practice, the theorem provides a simple criterion. A transformation of a puzzle is a built-in symmetry of the model if two conditions hold:

1. **It is a renaming of the facts.** The facts of the transformed puzzle, including the background facts and all numerical values, are those of the original puzzle with constants renamed.
2. **The rules do not name the constants it moves.**

If the renaming maps the output atom to itself, as for the exchange of the two complete rows, the model is invariant. If it permutes the output atoms, as for an exchange of two attributes, the model is equivariant. (The final step of our templates writes the outputs into a vector in a fixed order. Appendix G.1 shows that this preserves the symmetry.)

The conditions are sufficient but not necessary. A template that names two rows could assign them equal weights by coincidence, although random initialisation excludes this in practice and training need not produce it.

Theorem 3.1 generalises the permutation equivariance of GNNs from the nodes of a graph to every type of entity that can be a constant: rows, components, attributes, columns, or the attribute values themselves.

**Verification without training.** We verified every built-in symmetry of this thesis numerically, by comparing the outputs of randomly initialised models on a puzzle and on its transformed version. Where the theorem applies, the largest difference lies between $0$ and $10^{-15}$, which is floating-point error. Where a rule names a constant that is moved, the outputs differ by 0.37 to 1.0.

## 3.3 Three design choices

The three design choices of Section 1.2 can now be stated precisely.

1. **What the template names (structure).** The named constants and predicates determine which entities have nodes of their own and which positions are treated differently. The facet model has one node for each pair of an object and an attribute. Chapter 5 evaluates this choice.
2. **What the template leaves unnamed (symmetry).** Constants that occur only through variables can be permuted. Chapter 6 evaluates this choice.
3. **Which background facts it is given (knowledge).** Background facts relate the unnamed constants to each other. They supply knowledge that would otherwise have to be learned, and they restrict the symmetry. Chapter 7 evaluates this choice.

Background facts restrict the symmetry because a renaming is a symmetry only if it maps the set of background facts to itself. Without any facts about a group of constants, every permutation of them qualifies, and each additional relation can only reduce this set. The symmetry group guaranteed by Theorem 3.1 is thus the group of automorphisms of the background facts that fix the named constants. Five kinds of background facts are used in this thesis:

- **Complete rows, `full(Rw)`.** Both complete rows carry the same predicate, whereas the question row is named. The complete rows can be exchanged, and the question row remains distinct.
- **Columns, `col(P, c)`.** If every column has its own constant, no two columns can be exchanged, as Progression requires, since it has a direction. In rows of ten, a panel can instead be assigned one of three *roles*: first, middle or last. The eight middle columns then have identical facts and can be permuted, which suits the operands of a sum.
- **Adjacency, `next(P, Q)`.** Panel `Q` follows panel `P`. This relation gives a row a direction without absolute column indices.
- **Offsets, `off(U, V, k)`.** The values satisfy $V = U + k$. Offsets relate otherwise unnamed values by their differences, and the only renamings that preserve all differences are shifts by a constant.
- **Sums, `plus(U, W, V)`.** The values satisfy $U + W = V$. A uniform shift violates this relation, since $(u + s) + (w + s) \neq (u + w) + s$, but shifting one operand and the sum by the same amount preserves it. Such a shift is not a renaming, however, because it would move a value in one argument and leave the same value unchanged in another. The `plus` facts therefore supply knowledge, and not a symmetry in the sense of Theorem 3.1 (Section 3.6.4).

The following table summarises the effect of these facts and the differences measured on random weights. A difference on the order of $10^{-16}$ means that the symmetry is exact.

| Background facts | Transformation | Built in? | Largest difference on random weights |
|---|---|---|---|
| `full(Rw)` | Exchange of rows 1 and 2 | Yes | 3·10⁻¹⁶ |
| `col(P, c)` with named columns | Exchange of columns | No | 0.46 to 0.96 (columns 1 and 2) |
| `col(P, "mid")`, column roles | Exchange of middle columns | Yes | 4.4·10⁻¹⁶ (0.38 with named columns) |
| `off(U, V, k)` | Shift of all values | Yes | 3·10⁻¹⁷ |
| `off` and `plus` together | Shift of all values | No | 0 on 94–97% of puzzles; up to 2.8·10⁻³ where sums change |

Shifts require one qualification. The values are bounded by 0 and 50, so a value near the boundary has fewer neighbours than one in the interior, and a shift can leave the range. We handle this in two ways. Some of our models embed the values in the ring $\mathbb{Z}_{101}$, on which every shift is a bijection and the symmetry is exact. The others retain the interval, on which the symmetry holds as long as the values are sufficiently far from the boundary (Appendix G.1).

## 3.4 Two ways to remove a symmetry

To measure the contribution of a symmetry, we compare a model that has it with one that does not. Each of the two conditions in Section 3.2 provides a way to remove it.

- **Labels violate the first condition.** The rules remain unchanged, and a fact is added that identifies each constant, for example the vector $[1, 0]$ for the left component and $[0, 1]$ for the right one. The model can now distinguish the components, so the symmetry is no longer exact, but all weights are still shared and every training example updates all of them. Labels add very few parameters (320 to 266,528 for components, 512 to 288,328 for attributes).
- **Separate weights violate the second condition.** Every rule is duplicated, once per constant, with the constant named in it, so that the left and the right component have their own parameters. This removes both the exact symmetry and the weight sharing. Duplication multiplies the number of parameters by 2 for components and by 3.2 for attributes, so we also train narrower versions with the original number of parameters.

Comparing the three versions separates two effects that usually occur together: the benefit of *weight sharing* and the benefit of *exact equivariance*. Sections 6.3 and 6.4 show that they serve different purposes. Figure 3.1 contrasts the three versions.

![**Figure 3.1.** A symmetry and two ways to remove it, for the left and the right component of a panel. Left: both components are processed with the same weights $W$, and nothing distinguishes them. Middle: a label identifies each component, but the weights remain shared. Right: each component has weights of its own.](../figures/remove_symmetry.png)

A symmetry can also be lost inadvertently. In Section 6.5, a model has one gate per context panel, and every gate names its panel. This suffices to break the symmetry between rows 1 and 2, and the trained model exploits it as a shortcut.

## 3.5 When a symmetry fits the puzzles

Whether a built-in symmetry helps or harms depends on how the transformation $g$ acts on the distribution of generated puzzles. Following Wang et al. (2023a), we distinguish three cases.

- **Data symmetry (correct equivariance).** The transformed puzzle is generated with the same probability, and its answer is the transformed answer. The symmetry excludes no correct solution, and examples in the same orbit are informative about each other, which reduces the required training data (Section 3.6.2).
- **Out-of-support symmetry (extrinsic equivariance).** The transformed puzzle is never generated. Two subcases matter here.
  1. *The transformed puzzle is still valid.* If rows 1 and 2 of a Distribute puzzle with ten columns are exchanged, the missing value is unchanged, but the generator never produces such a puzzle. Imposing this symmetry is correct and prevents the model from relying on regularities of the generator (Section 6.5). It can also improve accuracy (Section 6.6).
  2. *The transformed puzzle is invalid.* If columns 1 and 2 of a Progression row are exchanged, the result follows no rule. Since such rows never occur, the symmetry does not force an error, but it may increase the required training data (Section 6.7).
- **Conflicting symmetry (incorrect equivariance).** The transformed puzzle is generated, but its answer is not the transformed answer. An equivariant model must then err on some of the puzzles, regardless of the amount of training data (Section 3.6.3).

The same transformation can belong to different cases for different rules. Shifting all values is a data symmetry for Constant, Progression and Distribute Three, and conflicts with Arithmetic. Figure 3.2 illustrates the three cases.

![**Figure 3.2.** Three relations between a symmetry and the data, with the answer marked. Exchanging rows 1 and 2 yields another generated puzzle with the same answer. Exchanging columns 1 and 2 of a Progression yields rows that are never generated. If 10 is added to all values of a sum, the question 14, 15 is generated with the answer 29, but a shift-equivariant model has to answer 19.](../figures/three_cases.png)

We verified this classification empirically by applying each transformation to the generated puzzles and measuring how often a row still follows a rule of the same type. The table lists these percentages in the order **Constant / Progression / Arithmetic / Distribute**.

| Transformation | I-RAVEN | I-RAVEN-X ($3 \times 3$) | I-RAVEN-X ($3 \times 10$) |
|---|---|---|---|
| Exchange rows 1 and 2 | 100 / 100 / 100 / 100 | 100 / 100 / 100 / 100 | 100 / 100 / 100 / **0** |
| Exchange columns 1 and 2 | 100 / **0** / 51 / 100 | 100 / **0** / 55 / 100 | 100 / **0** / 50 / **0** |
| Exchange middle columns 2 and 3 | – | – | 100 / **0** / 100 / **0** |
| Reflect the values ($v \mapsto v_{\max} - v$) | 100 / 100 / **0** / 100 | 100 / 100 / **0** / 100 | 100 / 100 / **0** / 100 |
| Transpose the context | 58 / 3 / 1 / 100 | – | – |

On this basis, every symmetry that we build in, remove or distort in the later chapters is assigned to one of the three cases. Appendix G.1 lists them all.

## 3.6 Counting what a symmetry is worth

We now derive the counts, in the simplest setting that exhibits both effects: a row of three integers $(a, b, c)$ between 0 and 50, in which a rule determines $c$ from $a$ and $b$. The valid rows of a rule form a finite table, and the model has to predict $c$ from the pair $(a, b)$.

Three transformations of a row are relevant:

- a **shift** adds a constant to all three values, $(a + s, b + s, c + s)$;
- a **scaling** multiplies all three values by a constant, $(ka, kb, kc)$;
- an **operand shift** adds a constant to one operand and to the result, $(a + s, b, c + s)$ or $(a, b + s, c + s)$.

A rule *preserves* a transformation if it maps valid rows to valid rows. The *orbit* of a pair $(a, b)$ is the set of all pairs to which the symmetry group of the model maps it. The predictions of an equivariant model on one pair determine its predictions on the entire orbit.

Consider the pairs $(1, 3)$, $(2, 4)$ and $(3, 5)$, which belong to one orbit under shifts. A shift-equivariant model that completes $(1, 3)$ with the midpoint 2 also completes $(2, 4)$ with 3 and $(3, 5)$ with 4. All three answers are correct, although a single example was sufficient. If the rule is a sum, the correct answers are 4, 6 and 8. A model that has learned to answer 4 on the first pair adds one to the larger operand and therefore answers 5 and 6 on the others. It is correct on one pair of the orbit and wrong on the rest. Figure 3.3 shows the same effect on the complete tables of the two rules. The remainder of this section turns this observation into numbers.

![**Figure 3.3.** What a shift-equivariant model learns from one training row. Every cell is a question $(a, b)$ in the table of a rule, and the cells on a diagonal have the same step $b - a$ and form one orbit. For the midpoint, the row 10, 24, 17 determines the correct answer for all 37 rows of its orbit. For the sum, the row 10, 24, 34 determines the answers in the same way, but 17 of the 18 are incorrect.](../figures/orbits.png)

### 3.6.1 Which rules survive a shift

**Proposition 1.** A linear rule $c = pa + qb$ preserves shifts if and only if $p + q = 1$. Every such rule preserves scaling. Addition, $c = a + b$, preserves operand shifts, and the midpoint, $c = (a + b)/2$, does not.

*Proof.* Shifting $a$ and $b$ by $s$ changes the result to $p(a + s) + q(b + s) = c + (p + q)s$, which equals $c + s$ for all $s$ if and only if $p + q = 1$. Scaling both operands by $k$ scales the result by $k$. Shifting only $a$ by $s$ shifts the sum by $s$ but the midpoint by $s/2$. $\blacksquare$

The midpoint ($\tfrac{1}{2} + \tfrac{1}{2} = 1$), Progression ($c = 2b - a$) and Constant ($c = b$) thus preserve shifts, whereas the sum ($1 + 1 = 2$) does not. The table below confirms this by enumeration: it lists how many transformed rows are valid, out of all those that remain within 0–50. The rule *mirror*, $c = 2a - b$, serves as a control in Chapter 7.

| Rule (rows in its table) | Shift | Scaling by 2, 3 or 5 | Operand shift |
|---|---|---|---|
| Sum (1,225) | 0 / 30,325 | 465 / 465 | 39,200 / 40,425 |
| Midpoint (1,250) | 40,400 / 40,400 | 490 / 490 | 0 / 51,450 |
| Mirror (1,250) | 40,400 / 40,400 | 490 / 490 | 0 / 51,450 |

(The sum loses 3% of the operand shifts because its table contains no rows with $a = 0$.)

### 3.6.2 What a fitting symmetry saves

**Proposition 2.** A shift-equivariant predictor $f(a, b)$ has the form $f(a, b) = b + g(b - a)$ for some function $g$ of the difference alone.

*Proof.* Applying equivariance to the shift by $-a$ gives $f(0, b - a) = f(a, b) - a$, so $f(a, b) = a + f(0, b - a)$. With $d = b - a$ and $g(d) = f(0, d) - d$, this equals $b + g(b - a)$. $\blacksquare$

Such a model depends only on the step $b - a$. There is one orbit per step and one unknown value $g$ per orbit, which leaves the question of how many examples are needed to observe the orbits.

**Proposition 3 (Expected coverage).** Suppose that the rule preserves the symmetry, so that one training row determines the predictions on its entire orbit. If $n$ training rows are drawn independently and orbit $o$ has probability $P(o)$, the expected fraction of new rows whose orbit was observed in training is

```math
\mathbb{E}[\text{coverage}(n)] = \sum_{o} P(o)\,\bigl(1 - (1 - P(o))^n\bigr).
```

*Proof.* Orbit $o$ is missed by all $n$ rows with probability $(1 - P(o))^n$, and a new row belongs to it with probability $P(o)$. $\blacksquare$

We evaluate the formula for the midpoint. The puzzles of Chapter 7 mix four rules, so 100 training puzzles contain 57 midpoint question rows and 600 contain 311. The table compares the expected coverage with the accuracy of a *counting learner* on the actual puzzles. This non-neural reference is given the rule of every row and stores one answer for each observed orbit. The table also includes two stronger symmetries, which Section 3.6.4 introduces.

| Built-in symmetry | Orbits | 100 puzzles: expected / counting learner | 600 puzzles: expected / counting learner | Rows needed for 90% |
|---|---|---|---|---|
| None (all pairs independent) | 1,250 | 4.5% / 5.0% | 22.0% / 21.6% | 2,878 |
| Shift | 50 | 74.8% / 80.0% | 98.7% / 99.8% | 107 |
| Shift and doubling | 26 | 90.5% / 94.3% | 99.3% / 99.8% | 55 |
| Shift and full scaling | 1 | 100.0% / 100.0% | 100.0% / 100.0% | 1 |

The formula agrees with the counting learner. Shift equivariance alone reduces the number of rows required for 90% coverage from 2,878 to 107, a factor of 27. Chapter 7 compares trained networks with these values. Figure 3.4 shows the counts on the table of the rule.

![**Figure 3.4.** What 100 training puzzles determine under four built-in symmetries. The same 57 training rows of the midpoint (black) determine a larger part of its table (blue) the stronger the symmetry is. The percentages are the accuracies of the counting learner on the unseen rows.](../figures/coverage.png)

### 3.6.3 What a conflicting symmetry costs

**Proposition 4 (Conflict ceiling).** Suppose that the correct offsets $c - b$ are pairwise distinct within every orbit. Then a shift-equivariant predictor is correct on at most one row per orbit. The table of the sum contains 1,225 rows in 97 orbits, so its accuracy is at most $97 / 1{,}225 = \mathbf{7.9\%}$.

*Proof.* By Proposition 2, the predictor adds the same value $g(d)$ to $b$ for all rows with step $d$. For a sum, the correct offset is $a$. Rows with the same step have distinct values of $a$, so $g(d)$ is correct for at most one of them. $\blacksquare$

This is a special case of the bound of Wang et al. (2023a, Theorem 4.3), applied to the offset $c - b$. Stronger symmetries lower the ceiling further, to 7.2% with doubling (88 rows) and to 1.4% with full scaling (17 rows). The ceiling depends on the ratio of the number of orbits to the size of the table and is therefore higher for small tables, a case that reappears in Section 7.4.

Proposition 4 concerns predictors that depend on the question row alone. A model that processes the entire puzzle can exceed the ceiling, even if it is equivariant to a simultaneous shift of all panels.

**Proposition 5 (Puzzle-wide shifts).** A predictor that depends on all three rows and is equivariant only to a shift of the entire puzzle is **not** bounded by 7.9% on the sum.

*Proof.* Let $(a_1, b_1, c_1)$ be a complete row and $(a_3, b_3)$ the question row, and define

```math
\hat{c}_3 = b_3 + (c_1 - b_1) + (a_3 - a_1).
```

Shifting all values by $s$ leaves both differences unchanged and shifts $b_3$ by $s$, so the predictor is equivariant. In a sum puzzle $c_1 - b_1 = a_1$, so the prediction equals $b_3 + a_3$, which is always correct. (We confirmed this on 507 of 507 sum puzzles.) $\blacksquare$

The construction works because a complete row of a sum reveals the position of the origin: $c_1 - b_1$ equals $a_1$. A model that computes offsets between the question row and a complete row can exploit this. The models of Chapter 7 do not compute such offsets. They score a candidate value only by its offsets from the two values in the question row and use the complete rows only to infer the rule. For these models the ceiling of 7.9% applies, as a joint consequence of the symmetry and the architecture. It is not strict, because the models also observe how often a candidate value occurs in the complete rows, but this information raises it only slightly (Appendix G.1).

### 3.6.4 Stronger assumptions about numbers

Shift equivariance is one assumption about numbers. Stronger ones can be analysed in the same way. Appendix G.1 states them as Propositions 6 to 11, with proofs; here we summarise their content.

- **Doubling.** If every row is measured in units of the largest power of two that divides its step, steps with the same odd part, such as 6, 12 and 24, become equivalent, and the 50 orbits of the midpoint are reduced to 26. A model that has observed the step 6 can answer the step 24, but not the step 10.
- **Full scaling.** If every row is measured in units of the step itself, all steps become equivalent, and a linear rule is determined by a single unknown number, which is $\tfrac{1}{2}$ for the midpoint and 2 for Progression. This has a side effect: the question row no longer indicates the size of the step, so it cannot distinguish a midpoint row from a Progression row, and the rule must be inferred from the two complete rows. Section 7.7 shows that this can fail.
- **Addition facts.** The `plus` facts are not a symmetry of this kind. A sum is preserved if one operand and the result are shifted together, but this shift is not a permutation of the values, so Theorem 3.1 does not cover it. The facts supply the operation itself: a rule that reaches a candidate only through `plus` treats all pairs of operands alike, which reduces the sum to a single unknown number as well.
- **Real numbers.** At the extreme, a model that treats values as real numbers and assumes a linear rule can compute the rule from the two complete rows of a single puzzle, without any training.

All these models share one property. If the parameters of different orbits are independent, the training data do not constrain the predictions on orbits that were not observed, and accuracy on those rows should be at chance level. Section 7.5 verifies this row by row.

## 3.7 When the counts apply

The counts describe an ideal learner, and a neural network matches them only under certain conditions. The most important one is that **the network can distinguish the orbits and the rules**. The counting learner is given the rule and stores a separate answer for every orbit, whereas a network has to infer the rule and must keep the orbits separable in its internal representation. Section 7.7 presents a network that fails for exactly this reason: its summary of the complete rows had lost the information that distinguishes two rules, and accuracy dropped from 100% to about 20%.

The remaining conditions concern the architecture. Our models learn an independent weight vector for every offset between values, so they cannot interpolate to unobserved offsets, as a model with smooth functions of the offset could. They score a candidate value only by its offsets from the question row, and the ceiling on the sum holds only for such models (Proposition 5). Finally, the integers from 0 to 50 are not closed under shifts and scalings. We therefore evaluate all counts on the actual tables from 0 to 50, and the models that require an exact symmetry embed the values in the ring $\mathbb{Z}_{101}$, on which no sum of two values wraps around (Appendix G.1).

## 3.8 What is known and what is new

Little in this chapter is new mathematics. The renaming theorem is known for relational models and for permutations of nodes (Šourek et al., 2021; Ravanbakhsh et al., 2017), the characterisation of shift-preserving rules is a classical fact of affine geometry (Stevens, 1946; Baez, 2009; Gallier, 2011), and the ceiling is an instance of a published lower bound (Wang et al., 2023a). We add three elements. The theorem serves as a single criterion for symmetries of rows, components, attributes, columns and values. The savings in training data are computed exactly, for finite tables with orbits of unequal size, and compared with trained networks. And Proposition 5 shows under which conditions the ceiling can be exceeded, and why our models do not exceed it. Appendix G.1 gives the source of every result.
