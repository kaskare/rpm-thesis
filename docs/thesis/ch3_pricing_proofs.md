# Chapter 3. Symmetry in a lifted template

This chapter contains the theory of the thesis. It answers four questions, one after the other. When does a template have a symmetry (Sections 3.1 to 3.3)? How can a symmetry be removed, so that its effect can be measured (Section 3.4)? When does a symmetry fit the puzzles, and when does it contradict them (Section 3.5)? And how can its value be counted before training (Sections 3.6 and 3.7)?

The proofs are elementary, and most of the ideas behind them are known. Section 3.8 says which parts come from the literature. What we add is the connection to practice. Every statement about a symmetry can be checked on an untrained model, and every count gives a number that Chapters 6 and 7 compare with experiments.

## 3.1 Templates, samples, and renamings

Recall from Section 2.3 that a *template* $T$ is a list of weighted rules, and that a *sample* is a list of facts $F$ about one puzzle. Most rules speak only about variables. Some also mention a particular constant. The atom `col(P, "c1")`, for instance, restricts a rule to panels in the first column. We call the constants that appear in the rules the *named constants* of the template.

The facts of a sample are of two kinds. *Puzzle facts* describe the puzzle at hand: which objects are in which panel, to which component they belong, and what their attributes are. *Background facts* are the same for every puzzle: which panels form a row, which rows are complete, which panel is in which column, and in some models how the values are related, for example that 7 is two more than 5.

Grounding the template on the facts gives a computation graph. Every derived statement $a$, such as "the state of row `r1` for the attribute size", has a value in it, a vector of numbers. We write this value as $\mathrm{val}_F(a)$.

The central notion is a *renaming*. A renaming $\sigma$ is a bijection on the set of constants. Applied to the facts, it changes the names and leaves all numbers as they are. Many transformations of a puzzle are renamings. To exchange the two complete rows, we exchange the names `r1` and `r2` together with the names of their panels. To mirror a puzzle with a left and a right figure, we exchange the names of its two components, `k0` and `k1`. To exchange size and colour, we exchange the names of these attributes.

Not every transformation is a renaming. If the position of an object is stored as numbers in a vector, moving the object changes numbers and not names. The same is true if we give each component a fixed label, such as the vector $[1, 0]$ for `k0` and $[0, 1]$ for `k1`. Exchanging the two names would then have to exchange the labels as well, but the labels are part of the facts and stay where they are. Section 3.4 uses this to break a symmetry on purpose.

## 3.2 The renaming theorem

The following theorem says that a template cannot notice a renaming of constants that its rules do not mention.

**Theorem 3.1 (Renaming invariance).** Let $T$ be a template in which all contributions that reach the same statement are combined in a way that does not depend on their order, such as a sum or a mean. Let $\sigma$ be a renaming that leaves every named constant of $T$ unchanged. Then for every statement $a$ and every choice of the weights,

```math
\mathrm{val}_{\sigma(F)}(\sigma(a)) = \mathrm{val}_F(a).
```

*Proof.* Take any rule of $T$ and any way of replacing its variables by constants that makes the rule apply to the facts $F$. If we rename these constants by $\sigma$, we get a replacement that makes the same rule apply to the renamed facts $\sigma(F)$, because the constants written in the rule itself are unchanged. The same argument with the inverse renaming goes back. So the two computation graphs have the same shape, and matching parts come from the same rule and use the same weights. The input values agree, because a renaming does not change numbers. Going through the graph from the inputs upwards, every value is computed by the same rules, with the same weights, from the same incoming values. Since the order of these values does not matter, the results agree at every step. $\blacksquare$

In practice the theorem gives a simple test. A transformation of a puzzle is a built-in symmetry of the model if two conditions hold:

1. **It is a renaming of the facts.** The transformed puzzle has the same facts as the original one, with constants renamed. This includes the background facts and all numbers.
2. **The rules do not name what it moves.** No constant that the renaming changes is mentioned in the template.

For the exchange of the two complete rows, the output is the same statement before and after, so the model is invariant. For an exchange of two attributes, the outputs for the two attributes trade places, so the model is equivariant. (The final step of our templates writes the results into a vector in a fixed order. Appendix G.1 explains why this does not disturb the symmetry.)

The conditions are sufficient but not necessary. A template that names two rows could by coincidence have equal weights for them. With random initial weights this does not happen, and training does not have to produce it.

The theorem extends a familiar fact. A GNN does not depend on how its nodes are numbered. In a template the same holds for anything that can be a constant: rows, components, attributes, columns, or the values themselves.

**Checking a symmetry without training.** We verified every built-in symmetry of this thesis numerically. We gave a model random weights, computed its output for a puzzle and for the transformed puzzle, and compared the two. Where the theorem applies, the largest difference is between $0$ and $10^{-15}$, which is rounding error. Where a rule names something that is moved, the outputs differ by 0.37 to 1.0.

## 3.3 The three design choices and symmetry-group selection

The three choices of Section 1.2 can now be stated precisely.

1. **What the template names (structure).** This decides which things have their own nodes and which places are treated differently. Our facet model has one node for each pair of an object and an attribute. Chapter 5 tests this choice.
2. **What the template leaves unnamed (symmetry).** Constants that appear only through variables can be exchanged freely. Chapter 6 tests this choice.
3. **Which background facts the template is given (knowledge).** Facts connect the unnamed constants with each other. They supply knowledge that would otherwise have to be learned, and they also restrict the symmetry. Chapter 7 tests this choice.

Why do facts restrict the symmetry? A renaming is a symmetry only if it turns the background facts into the same set of facts. If nothing is said about a group of constants, every exchange among them qualifies. Each new fact can only reduce the number of exchanges that qualify. The symmetries that the theorem guarantees are therefore the renamings that keep all background facts true and leave the named constants alone. In algebraic terms, they are the automorphisms of the background facts that fix the named constants. Five kinds of background facts matter in this thesis:

- **Complete rows, `full(Rw)`.** Both complete rows carry the same mark, and the question row is named. The two complete rows can be exchanged, and the question row remains special.
- **Columns, `col(P, c)`.** If every column has its own name, no two columns can be exchanged. This is needed for Progression, where the direction matters. In rows of ten we can instead give a panel only a *role*: first, middle, or last. The eight middle columns then have identical facts and can be exchanged freely, which suits a sum.
- **Neighbours, `next(P, Q)`.** This fact says that panel `Q` follows panel `P`. It gives a row a direction without numbering its columns.
- **Distances, `off(U, V, k)`.** This fact says that $V = U + k$. It relates the values, which are otherwise unnamed, by their differences. The only renamings that keep all differences are shifts, which add the same number to every value.
- **Sums, `plus(U, W, V)`.** This fact says that $U + W = V$. A shift of all values breaks it, since $(u + s) + (w + s)$ is not $(u + w) + s$. Another change keeps it: if one operand grows by $s$, the sum grows by $s$ as well.

The table shows what each kind of fact does to the symmetry, and what we measured on random weights. A difference around $10^{-16}$ means that the symmetry holds exactly.

| Background facts | Transformation | Built in? | Largest difference on random weights |
|---|---|---|---|
| `full(Rw)` | Exchange of rows 1 and 2 | Yes | 3·10⁻¹⁶ |
| `col(P, c)` with a name per column | Exchange of columns | No | 0.46 to 0.96 (columns 1 and 2) |
| `col(P, "mid")`, column roles | Exchange of middle columns | Yes | 4.4·10⁻¹⁶ (0.38 with a name per column) |
| `off(U, V, k)` | Shift of all values | Yes | 3·10⁻¹⁷ |
| `off` and `plus` together | Shift of all values | No | 0 on 94–97% of puzzles; up to 2.8·10⁻³ where sums change |

One restriction applies to shifts. Our values end at 0 and at 50, so a value near the end has fewer neighbours than one in the middle, and a shift can push a value out of the range. There are two ways to deal with this. Some of our models place the values on a ring of 101 numbers, where every shift is possible and the symmetry is exact. The others keep the interval, and there the symmetry holds as long as the values stay far enough from the ends (Appendix G.1).

## 3.4 Two mechanisms for breaking a symmetry

To measure what a symmetry contributes, we compare a model that has it with one that does not. Section 3.2 gave two conditions for a symmetry, so there are two ways to remove it.

- **Labels: break the first condition.** We leave the rules as they are and add a fact that identifies each constant, for example the vector $[1, 0]$ for the left component and $[0, 1]$ for the right one. The model can now tell them apart, so the symmetry is no longer exact. All weights are still shared, and every training example still updates all of them. Labels add very few weights (320 on top of 266,528 for components, 512 on top of 288,328 for attributes).
- **Separate weights: break the second condition.** We write every rule once per constant, with the constant named in it, so that the left and the right component get their own weights. Now both the exact symmetry and the sharing of weights are gone. The copies double the number of weights for components and multiply it by 3.2 for attributes. We therefore also train versions with narrower layers, which have as many weights as the original.

Comparing the three versions separates two effects that usually come together: the benefit of *sharing weights*, and the benefit of an *exact symmetry*. Sections 6.3 and 6.4 show that they do different things.

A symmetry can also be lost by accident. In Section 6.5 we give a model one switch per context panel, and each switch names its panel. This is enough to break the symmetry between rows 1 and 2, and the trained model uses the opening to learn a shortcut.

## 3.5 A generator-centric taxonomy of symmetries

A built-in symmetry can help or harm. Which of the two happens depends on what the transformation $g$ does to the puzzles that the generator makes. Following Wang et al. (2023a), we distinguish three cases.

- **Data symmetry: the transformation fits.** The transformed puzzle is also generated, equally often, and its answer is the transformed answer. Building in the symmetry loses nothing, and examples that the symmetry connects count for each other. This saves training data (Section 3.6.2).
- **Out-of-support symmetry: the transformed puzzle never occurs.** There are two versions of this case.
  1. *The transformed puzzle would still be valid.* If we exchange the first two rows of a Distribute puzzle with ten columns, the missing value stays the same, but the generator never makes such a puzzle. Building in this symmetry is correct, and it prevents the model from relying on habits of the generator (Section 6.5). It can also raise accuracy (Section 6.6).
  2. *The transformed puzzle would not be valid.* If we exchange the first two columns of a Progression row, the result follows no rule. Since such rows never occur, the model is not forced into an error, but it may need more examples (Section 6.7).
- **Conflicting symmetry: the transformation contradicts the answers.** The transformed puzzle occurs, but its right answer is not the transformed answer. A model with this symmetry must be wrong on some of the puzzles, however much data it sees (Section 3.6.3).

The same transformation can fall into different cases for different rules. Adding a number to every value fits Constant, Progression and Distribute Three, and conflicts with Arithmetic.

We did not rely on theory alone for this classification. We applied each transformation to the generated puzzles and counted how often a row still follows a rule of the same kind. The table gives these percentages in the order **Constant / Progression / Arithmetic / Distribute**.

| Transformation | I-RAVEN | I-RAVEN-X ($3 \times 3$) | I-RAVEN-X ($3 \times 10$) |
|---|---|---|---|
| Exchange rows 1 and 2 | 100 / 100 / 100 / 100 | 100 / 100 / 100 / 100 | 100 / 100 / 100 / **0** |
| Exchange columns 1 and 2 | 100 / **0** / 51 / 100 | 100 / **0** / 55 / 100 | 100 / **0** / 50 / **0** |
| Exchange middle columns 2 and 3 | – | – | 100 / **0** / 100 / **0** |
| Reflect the values ($v \mapsto v_{\max} - v$) | 100 / 100 / **0** / 100 | 100 / 100 / **0** / 100 | 100 / 100 / **0** / 100 |
| Transpose the context | 58 / 3 / 1 / 100 | – | – |

With these counts, every symmetry that we build in, remove or distort in the later chapters can be placed in one of the three cases:

| Transformation | Case | Why | Tested in |
|---|---|---|---|
| Order of the objects in a panel; order of the candidates | Data symmetry | The order in a list has no meaning | All models |
| Components of `left-right` and `up-down` | Data symmetry | Both are generated in the same way | Sections 6.2, 6.3 |
| Size and colour (I-RAVEN-X) | Data symmetry | Both are generated in the same way | Sections 6.2, 6.3 |
| Type and size or colour | Out of support (valid without Arithmetic) | Different numbers of values; type never follows Arithmetic | Section 6.4 |
| Rows 1 and 2 (rows of three) | Data symmetry | The rows are drawn independently | Sections 6.2, 6.5 |
| Rows 1 and 2 (rows of ten) | Out of support, still valid | Distribute rows are shifted copies of row 1 | Section 6.5 |
| Middle columns (rows of ten) | Out of support, valid for Arithmetic and Distribute answers | The order in a sum does not matter, but the generator draws the operands one after another | Section 6.6 |
| Columns 1 and 2 (rows of three) | Out of support, not valid for Progression | The step loses its direction | Section 6.7 |
| Values $v$ and $v_{\max} - v$ treated as equal | Conflicting | The reflected puzzle occurs and has the reflected answer | Section 6.7 |
| Shift of all values | Data symmetry for Constant, Progression, Distribute and midpoint; conflicting for a sum | The sum of two shifted numbers is not the shifted sum | Chapter 7 |

## 3.6 Pricing symmetries via rule-table orbits

We now come to the counting. We study the simplest case that shows both effects: a row of three whole numbers $(a, b, c)$ between 0 and 50, in which $c$ follows from $a$ and $b$ by a rule. All valid rows of a rule form a finite table, and the model has to predict $c$ from the pair $(a, b)$.

Three transformations of a row are important:

- a **shift** adds the same number to all three values, $(a + s, b + s, c + s)$;
- a **scaling** multiplies all three by the same number, $(ka, kb, kc)$;
- an **operand shift** adds a number to one operand and to the result, $(a + s, b, c + s)$ or $(a, b + s, c + s)$.

A rule *preserves* a transformation if valid rows stay valid. A model is *equivariant* to it if its answer changes along with the input. The *orbit* of a pair $(a, b)$ is the set of all pairs that the transformations of the model can turn it into. A model must treat all pairs of an orbit in the same way.

Consider the pairs $(1, 3)$, $(2, 4)$ and $(3, 5)$. A shift turns each into the others, so they lie in one orbit. A shift-equivariant model that completes $(1, 3)$ by 2, the midpoint, will complete $(2, 4)$ by 3 and $(3, 5)$ by 4. All three answers are right, although it needed only one example. If the rule is a sum, the right answers are 4, 6 and 8. A model that has learned to answer 4 for the first pair adds one to the larger number, so it will answer 5 and 6 for the others. It is right on one pair of the orbit and wrong on the others. The rest of this section turns this observation into numbers.

### 3.6.1 Algebraic invariances of linear binary rules

**Proposition 1.** A linear rule $c = pa + qb$ preserves shifts if and only if $p + q = 1$. Every such rule preserves scaling. Addition, $c = a + b$, preserves operand shifts, and the midpoint, $c = (a + b)/2$, does not.

*Proof.* If $a$ and $b$ grow by $s$, the rule gives $p(a + s) + q(b + s) = c + (p + q)s$. This equals $c + s$ for every $s$ exactly when $p + q = 1$. Scaling both inputs by $k$ scales the result by $k$. If only $a$ grows by $s$, the sum grows by $s$, but the midpoint grows by $s/2$. $\blacksquare$

So the midpoint ($\tfrac{1}{2} + \tfrac{1}{2} = 1$), Progression ($c = 2b - a$) and Constant ($c = b$) preserve shifts, and the sum ($1 + 1 = 2$) does not. We checked this on the tables themselves. The numbers below count how many transformed rows are valid, out of all those that stay within 0–50. The rule *mirror*, $c = 2a - b$, will serve as a control in Chapter 7.

| Rule (rows in its table) | Shift | Scaling by 2, 3 or 5 | Operand shift |
|---|---|---|---|
| Sum (1,225) | 0 / 30,325 | 465 / 465 | 39,200 / 40,425 |
| Midpoint (1,250) | 40,400 / 40,400 | 490 / 490 | 0 / 51,450 |
| Mirror (1,250) | 40,400 / 40,400 | 490 / 490 | 0 / 51,450 |

(The sum misses 3% of the operand shifts because its table contains no rows with $a = 0$.)

### 3.6.2 Shift-equivariant learners and expected orbit coverage

**Proposition 2.** A predictor $f(a, b)$ that is equivariant to shifts has the form $f(a, b) = b + g(b - a)$, where $g$ is some function of the difference alone.

*Proof.* Shift both inputs by $-a$. Equivariance gives $f(0, b - a) = f(a, b) - a$, so $f(a, b) = a + f(0, b - a)$. With $d = b - a$ and $g(d) = f(0, d) - d$ this is $b + g(b - a)$. $\blacksquare$

Such a model sees only the step from $a$ to $b$. There is one orbit for each step, and one unknown number $g$ for each orbit. How many examples does it take to meet the orbits?

**Proposition 3 (Expected coverage).** Suppose that the rule preserves the symmetry, so that one training row of an orbit fixes the answer for the whole orbit. If $n$ training rows are drawn independently and orbit $o$ has probability $P(o)$, the expected share of new rows that fall into an orbit seen in training is

```math
\mathbb{E}[\text{coverage}(n)] = \sum_{o} P(o)\,\bigl(1 - (1 - P(o))^n\bigr).
```

*Proof.* An orbit is missed by all $n$ rows with probability $(1 - P(o))^n$, and a new row falls into it with probability $P(o)$. $\blacksquare$

We apply the formula to the midpoint. The puzzles of Chapter 7 mix four rules, so 100 training puzzles contain 57 midpoint rows to complete, and 600 contain 311. The table gives the expected coverage. It also gives the score of a *counting learner* on the actual puzzles. This is a simple program, not a network. It is told the rule, and it remembers one answer for every orbit it has seen. Two stronger symmetries, explained in Section 3.6.4, are listed as well.

| Built-in symmetry | Orbits | 100 puzzles: expected / counting learner | 600 puzzles: expected / counting learner | Rows needed for 90% |
|---|---|---|---|---|
| None (every pair on its own) | 1,250 | 4.5% / 5.0% | 22.0% / 21.6% | 2,878 |
| Shift | 50 | 74.8% / 80.0% | 98.7% / 99.8% | 107 |
| Shift and doubling | 26 | 90.5% / 94.3% | 99.3% / 99.8% | 55 |
| Shift and full scaling | 1 | 100.0% / 100.0% | 100.0% / 100.0% | 1 |

The formula agrees with the counting learner. The shift alone reduces the number of rows needed for 90% coverage from 2,878 to 107, a factor of 27. Chapter 7 compares trained networks with these numbers.

### 3.6.3 Conflict ceilings and architectural scope

**Proposition 4 (Conflict ceiling).** Suppose that within every orbit the right offsets $c - b$ are all different. Then a shift-equivariant predictor is right on at most one row of each orbit. The table of the sum has 1,225 rows in 97 orbits, so its accuracy is at most $97 / 1{,}225 = \mathbf{7.9\%}$.

*Proof.* By Proposition 2 the predictor adds the same number $g(d)$ to $b$ for all rows with the same step $d$. For a sum, the number to add is $a$. Rows with the same step have different values of $a$, so $g(d)$ is right for at most one of them. $\blacksquare$

This is a special case of the bound of Wang et al. (2023a, Theorem 4.3), applied to the offset $c - b$. With stronger symmetries the ceiling falls further, to 7.2% with doubling (88 rows) and to 1.4% with full scaling (17 rows). The ceiling depends on the number of orbits compared with the size of the table. For small tables the two are closer and the ceiling is higher, a case that returns in Section 7.4.

The proposition is about a model that predicts from the question row alone. A model that sees the whole puzzle can escape it, even if it is equivariant to a shift of all panels at once.

**Proposition 5 (A shift of the whole puzzle).** A predictor that reads all three rows, and is equivariant only to a shift of the whole puzzle, is **not** limited to 7.9% on the sum.

*Proof.* Let $(a_1, b_1, c_1)$ be a complete row and $(a_3, b_3)$ the question row, and predict

```math
\hat{c}_3 = b_3 + (c_1 - b_1) + (a_3 - a_1).
```

If every value grows by $s$, both differences stay the same and $b_3$ grows by $s$, so the prediction grows by $s$. In a sum puzzle $c_1 - b_1 = a_1$, so the prediction equals $b_3 + a_3$, which is always right. (We confirmed this on 507 of 507 sum puzzles.) $\blacksquare$

The idea behind this formula is that a complete row of a sum reveals where zero is, because $c_1 - b_1$ equals $a_1$. A model that measures the distance from the question row to a complete row can use this information. The models of Chapter 7 do not measure such distances. They judge a possible answer only by its distance from the two values in the question row, and they read the complete rows only to find out which rule applies. For them the ceiling of 7.9% holds, and it comes from the symmetry together with this design. Appendix G.1 gives the details.

### 3.6.4 Scaling, operand shifts, and transitive actions

Shifts are one kind of assumption about numbers. The next propositions add stronger ones.

**Proposition 6 (Shift and doubling).** Write every step $d = b - a$ as an odd number times a power of two, $d = m \cdot 2^j$. A model that is equivariant to shifts, and that measures every row in units of $2^j$, treats all steps with the same odd part $m$ alike. For the midpoint this leaves **26 orbits**. A step that never occurred in training can then be answered exactly when a step with the same odd part did.

For example, a model that has seen the step 6 can also answer the steps 12 and 24, since all of them have the odd part 3. It cannot answer the step 10, whose odd part is 5.

**Proposition 7 (Shift and full scaling).** A predictor that is equivariant to all shifts and all scalings has the form $f(a, b) = a + t(b - a)$ with a single number $t$, for all $a \ne b$.

*Proof.* Every pair with $a \neq b$ can be obtained from $(0, 1)$ by a scaling with $b - a$ and a shift by $a$. The answer for $(0, 1)$ therefore fixes all others, and $t = f(0, 1)$. $\blacksquare$

One number is left to learn. It is $t = \tfrac{1}{2}$ for the midpoint, $t = 2$ for Progression and $t = -1$ for mirror. But this strong symmetry has a side effect. Because every pair looks like $(0, 1)$ to the model, the question row no longer shows how large the step is, and nothing in it distinguishes a midpoint row from a Progression row. The model has to learn from the two complete rows which rule applies. Section 7.7 shows that this can fail.

**Proposition 8 (Operand shifts).** A predictor that is equivariant to both operand shifts has the form $f(a, b) = a + b + k$ with a single number $k$.

*Proof.* Shift the first operand by $-a$ and the second by $-b$. Then $f(0, 0) = f(a, b) - a - b$. $\blacksquare$

This is the symmetry that the `plus` facts provide. It fits the sum as well as full scaling fits the midpoint.

**Proposition 9 (One orbit).** If the symmetry of a model connects all inputs, its answer on one input fixes its answer on all others.

The number of orbits thus measures how much of a rule remains to be learned from data, and how much has already been supplied by the design.

### 3.6.5 Numerical representations and zero-shot linear solving

**Proposition 10 (Values as real numbers).** Suppose that a model treats values as real numbers and knows that the rule has the form $c = pa + qb$. Then two complete rows with $a_1 b_2 \neq a_2 b_1$ determine $p$ and $q$, and no training on other puzzles is needed.

This is the far end of the scale. Linear rules are difficult only for models that treat the values as symbols. A model that is given ordinary arithmetic on real numbers can solve them from a single puzzle.

### 3.6.6 Out-of-orbit generalisation bounds

**Proposition 11 (Orbits not seen in training).** If a model has a separate free parameter for every orbit, training says nothing about orbits that do not occur in the training data.

The models of Chapter 7 have a separate weight vector for every distance between two values, and nothing connects the vector for one distance with that for the next. We therefore expect them to do no better than guessing, about 1%, on every row whose orbit was not seen in training. Section 7.5 checks this row by row.

## 3.7 The prior-pricing hierarchy and theoretical scope

Together, the propositions order the assumptions about numbers by strength. Without any assumption, the midpoint rule consists of 1,250 separate cases. With shifts there are 50 orbits, with shifts and doubling 26, and with full scaling only one. Addition facts reduce the sum to one orbit in the same way. And a model that computes with real numbers needs no training examples at all. At each step the count predicts how fast a fitting rule can be learned, and how high the accuracy on a conflicting rule can be.

### 3.7.1 Scope and unproved conditions

The counts describe an ideal learner. Four conditions decide whether a real network behaves like it.

1. **The network must be able to tell the orbits and the rules apart.** The counting learner is told which rule applies, and it stores a separate answer for every orbit. A network has to find the rule by itself, and its internal vectors must keep the orbits distinct. In Section 7.7 a network fails for exactly this reason: a summary of the complete rows lost the information that separates two rules, and accuracy fell from 100% to about 20%. After this was repaired, the model with the shift symmetry still stayed 20 points below the counting learner with 100 puzzles (59.9% against 80.0%). With 600 puzzles the gap closed (98.3% against 99.8%).
2. **Distances must have separate weights.** Proposition 11 applies because our models learn each distance on its own. A model with smooth functions of the distance could fill in steps that it has not seen.
3. **The ceiling on the sum depends on the design.** As Proposition 5 shows, it holds for models that judge an answer only by its distance from the question row.
4. **The values are limited.** The numbers from 0 to 50 are not closed under shifts and scalings, since the results can leave the range. All our counts are made on the actual tables from 0 to 50. The models that need an exact symmetry place the values on a ring of 101 numbers. This ring is large enough that no sum of two values wraps around (Appendix G.1).

## 3.8 Summary of theoretical novelty and attribution

The table states for each result what is known and what we add.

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
