# Chapter 2. Background and related work

This chapter gives the background that the rest of the thesis relies on. It describes the puzzles (Section 2.1), the two kinds of networks we use (Sections 2.2 and 2.3), and what is known about symmetry in learning (Section 2.4). It then reviews earlier solvers (Section 2.5) and says where our work differs (Section 2.6).

## 2.1 Raven's Progressive Matrices and synthetic benchmarks

**The original test.** A Raven's Progressive Matrix shows eight panels in three rows and three columns, with the bottom right place empty. The figures follow hidden rules along the rows, and the test-taker picks the missing panel from eight candidates (Raven, 1938; Carpenter et al., 1990). We call the eight visible panels the *context*. Rows 1 and 2 are the *complete rows*, and row 3, with the gap, is the *question row*.

**RAVEN.** Zhang et al. (2019a) wrote a program that generates such puzzles. It has seven spatial *layouts*:

- a single figure in the centre (`center_single`);
- a $2 \times 2$ grid (`distribute_four`) and a $3 \times 3$ grid (`distribute_nine`), whose places can be filled or empty;
- two figures side by side (`left-right`), two figures one above the other (`up-down`), and a figure inside another (`in-out`);
- a $2 \times 2$ grid inside an outer figure (`in-out grid`).

The last four layouts consist of two *components*, for example the left figure and the right figure, and each component follows its own rules. Every object has a *type* (one of 5 shapes), a *size* (6 values) and a *colour* (10 shades of grey). In the grids, the *number* of objects and their *positions* vary as well. Along the rows, each attribute follows one of four rules:

| Rule | Condition on a row $(a, b, c)$ |
|---|---|
| Constant | $a = b = c$ |
| Progression | The value grows or falls by the same step, $\pm 1$ or $\pm 2$, from panel to panel |
| Arithmetic | $c = a + b$ or $c = a - b$ (for positions, the union or the difference of the occupied places) |
| Distribute Three | Every row contains the same three values, in a different order |

Objects are also rotated at random. The rotation follows no rule and only serves as a distraction.

**I-RAVEN.** RAVEN has a flaw. Each of its seven wrong candidates is made by changing one attribute of the right answer, so the right answer can be found by a vote among the candidates, without looking at the matrix. Hu et al. (2021) discovered this and published I-RAVEN ("Impartial RAVEN"), which changes the attributes in a balanced way so that the candidates alone give nothing away. We confirmed both facts with a classifier that sees only the candidates: it scores 90–100% on RAVEN and 12.5%, pure chance, on I-RAVEN. We use the standard version of I-RAVEN, with 10,000 puzzles for each of the seven layouts. Figure 2.1 shows an example.

![**Figure 2.1.** An I-RAVEN puzzle with the $2 \times 2$ grid layout (training puzzle 67). The number of objects, their positions and their colour stay constant along each row. The type follows Progression, and the size follows Arithmetic. The right answer is candidate 2.](../figures/iraven_puzzle.png)

**I-RAVEN-X.** The values in I-RAVEN are few and small, so a model can learn Arithmetic by heart. Hersche et al. (2024a) therefore built I-RAVEN-X, which keeps only the layout with a single object and extends it in two directions. The rows can be longer, usually ten panels, and the attributes can take many more values, up to 1,000. In a row of ten, Arithmetic means a sum of nine numbers. The table of all such sums is far too large to memorise. I-RAVEN-X has no images. Its puzzles are lists of numbers, one triple of type, size and colour for each panel, as in Figure 2.2. We use rows of three with values 0–10, and rows of ten with values 0–50, 0–100 and 0–1,000. We write these as $3 \times 3$ and $3 \times 10$, since every puzzle has three rows.

![**Figure 2.2.** An I-RAVEN-X puzzle with ten panels per row and values from 0 to 50 (training puzzle 3). Each panel is a triple of type, size and colour. The type follows Distribute, the size Arithmetic, and the colour Progression. The right answer is candidate 4.](../figures/iravenx_puzzle.png)

One detail of the generator will matter in Section 6.5. For rows of ten it makes the three rows of a Distribute puzzle by shifting the same list of values by a fixed number of places from one row to the next. A model can exploit this regularity, although it is not part of the rule.

**Human test and generated test are different tasks.** People solve a few dozen hand-made items of rising difficulty, without training. A network trains on thousands of puzzles from the same program, with fixed attributes and with rules that run only along the rows. The direction matters. If we turn the matrix of an I-RAVEN puzzle so that its rows become columns, a valid rule along the rows remains in all cases of Distribute Three and in 58% of Constant, but in only 3% of Progression and 1% of Arithmetic. Barrett et al. (2018) stress that learning such puzzles from examples is a different problem from measuring human intelligence. We draw no conclusions about human reasoning, and Chapter 8 discusses which of our assumptions fit only this generator.

## 2.2 Graph neural networks

A graph neural network (GNN) keeps a vector of numbers, its state, for every node of a graph. In each layer every node collects messages from its neighbours, adds or averages them, and updates its own state with a learned function (Zhou et al., 2020). All nodes use the same learned functions. Two useful properties follow. The network can process graphs of any size, so one model handles puzzles with one object or with nine. And the numbering of the nodes does not matter: if we number them differently, the results are renumbered in the same way and are otherwise unchanged. Battaglia et al. (2018) describe this as the assumption that entities and their relations matter, and that the order in which they are listed does not.

Everything else is up to the designer. What is a node: a whole object, or one attribute of an object? Which nodes are connected? And what does each node know about itself? The last question is important for this thesis. If a node is told "I am in row 1" or "I am a size", the network can treat rows or attributes differently, although all nodes still share their weights. If it is told only relative facts, such as "this node is in my row", the network cannot make the difference. Two of our baselines differ in exactly this point (Section 4.6).

Standard GNNs pass messages between pairs of nodes. A relation between three things, such as $u + w = v$, needs an extra node or a more general kind of graph.

## 2.3 Lifted relational neural networks

Lifted relational neural networks (LRNNs; Šourek et al., 2018; Šourek et al., 2021) describe a network by logical rules with weights. Here is a single rule:

```
h(X) :- w1 : h(Y), w2 : edge(Y, X)
```

It says that the state `h` of a thing `X` is computed from the states of all things `Y` that have an edge to `X`, with learnable weights `w1` and `w2`. Capital letters are *variables* and can stand for anything. Names in lower case, such as a particular panel `p1`, are *constants*. A list of rules is called a *template*. The data for one example, a *sample*, is a list of *facts* about constants, such as "object `o1` lies in panel `p1`".

**From rules to a network.** The framework takes the facts of one sample and finds every way to replace the variables of a rule by constants so that the rule applies. This step is called *grounding*. Every such replacement becomes a small piece of a computation graph, and the pieces are joined wherever they speak about the same thing. If several replacements lead to the same result, their contributions are averaged or summed. The outcome is an ordinary neural network that can be trained by gradient descent (Šourek et al., 2021, Section 3.2). Different puzzles give networks of different shape, but all of them use the weights of the same template. Figure 2.3 shows one template and the two networks it gives for two puzzles.

![**Figure 2.3.** One template grounded on two puzzles. The figure shows the size attribute in row 1 with a single layer. The two graphs have different numbers of nodes and edges, but every edge uses one of the matrices of the template: $V$ from an object's attribute to its panel, $W_1, W_2, W_3$ from the panels to the row, and $U_{ab}$ between objects at the same position in columns $a$ and $b$.](../figures/grounding.png)

**What templates add to GNNs.** The rule above is one layer of a standard GNN (Šourek et al., 2021). Templates go further in three ways that we use. A fact can relate any number of things, so `plus(U, W, V)` for $u + w = v$ needs no special construction. Rules without weights can derive new facts before learning starts. And rules can refer to themselves, so that a computation runs along a chain of any length. Some operations of modern networks, such as attention with a softmax, are on the other hand less convenient to write (Šourek et al., 2021).

**PyNeuraLogic.** We use PyNeuraLogic, the Python interface to the Java framework NeuraLogic. It grounds every training puzzle once and keeps all the resulting networks in memory, on ordinary processors and not on graphics cards. Memory is therefore the main cost (Section 5.8).

## 2.4 Symmetry as inductive bias

**Learning needs assumptions.** Without any assumption about the solution, no method can say anything about cases it has not seen (Mitchell, 1980). Averaged over all conceivable tasks, every method is equally good on unseen cases (Wolpert, 1996). A learner does well only when its assumptions fit the task. The disagreement described in Section 1.1, between general methods (Sutton, 2019) and explicit structure (Lake et al., 2017; Marcus, 2018), is about how many assumptions one should make.

**Invariance and equivariance.** A symmetry is a transformation $g$ of the input for which we know what happens to the answer. A model $f$ is *invariant* to $g$ if the output does not change, $f(g \cdot x) = f(x)$. An example is the exchange of the two complete rows, which leaves the missing panel as it is. The model is *equivariant* if the output changes in the corresponding way, $f(g \cdot x) = g \cdot f(x)$. If all values grow by ten, for instance, the predicted value grows by ten as well. We say that a symmetry is *built in* if this holds for every setting of the weights, and *learned* if a model comes close to it only through training.

Many successful networks can be described by their built-in symmetries (Bronstein et al., 2021). Convolutions respect shifts of an image, group convolutions respect further transformations (Cohen and Welling, 2016), and Deep Sets (Zaheer et al., 2017) and GNNs respect changes of order. In all these cases the symmetry comes from *sharing weights*. For exchanges of a finite number of things, a layer is equivariant exactly when its weights are shared in the matching pattern (Ravanbakhsh et al., 2017), and convolution is the only linear operation that respects a compact group (Kondor and Trivedi, 2018). Chapter 3 states the counterpart for templates: variables share weights, and the names and facts that remain decide which symmetries survive.

**What a fitting symmetry gives.** A symmetry that the task really has rules out wrong solutions and no right ones. Several results measure the gain. Sokolić et al. (2017) show that under suitable conditions a classifier that is invariant to $T$ transformations can have an error bound smaller by a factor of up to $\sqrt{T}$, as if it had seen up to $T$ times as many examples. Elesedy and Zaidi (2021) prove that an equivariant predictor has a strictly smaller risk, and compute the difference for linear regression. For kernel methods, Bietti et al. (2021) and Tahmasebi and Jegelka (2023) show that a finite group $G$ acts like a training set that is $|G|$ times larger, in the limit of much data. These results are bounds or limits for continuous functions. Our setting is simpler, a finite table of small numbers, so in Chapter 3 we can count the gain exactly for a given number of examples.

**What a wrong symmetry costs.** Wang et al. (2023a), building on Wang et al. (2023b), distinguish three cases for an input $x$ that occurs in the data. The equivariance is *correct* if the transformed input also occurs and its right answer is the transformed answer. It is *incorrect* if the transformed input occurs but has another answer. It is *extrinsic* if the transformed input never occurs. For the incorrect case they prove a lower bound on the error of any invariant classifier (Wang et al., 2023a, Theorem 4.3). Among the inputs that the symmetry treats as one, the classifier can give only one answer, so it fails on all inputs whose answer is not the most frequent one. We apply this result to rules on numbers. Extrinsic equivariance contradicts no data. It may help (Wang et al., 2023b) or harm (Wang et al., 2023a, Section 5). There is also work on symmetries that hold only approximately: Petrache and Trivedi (2023) analyse the trade-off, and others replace the strict constraint by a preference (Finzi et al., 2021; Wang et al., 2022).

**Knowledge beyond symmetry.** Xu et al. (2020) and Xu et al. (2021) show that networks learn an algorithm from fewer examples, and extend it further, when their parts match the steps of that algorithm. We see the same effect when we supply a model with addition facts (Chapter 7). Finally, our analysis of value shifts has a counterpart in the theory of measurement (Stevens, 1946). On an *interval scale*, such as temperature in degrees Celsius, the zero is a convention. Differences between two temperatures are meaningful, but their sum is not. A combination $c = pa + qb$ is independent of the choice of zero exactly when $p + q = 1$ (Baez, 2009; Gallier, 2011, Lemma 2.2.1). This holds for the midpoint of two numbers ($p = q = \tfrac{1}{2}$) and not for their sum ($p = q = 1$).

## 2.5 Neural and neuro-symbolic RPM solvers

**From images to a choice.** The first neural solvers take all sixteen panels and output one of the eight candidates. WReN (Barrett et al., 2018) compares pairs of panels. Zhuo and Kankanhalli (2020), the reference named in the assignment of this thesis, stack all panels into one image with sixteen channels and classify it with a ResNet. With pre-training this reaches 86.3% on the original RAVEN, where the flaw in the candidates probably helps, and it loses 17–19 points on layouts it has not seen. Their variant without labels reaches 28.5%. Later networks contain more knowledge about the task. CoPINet contrasts the candidates (Zhang et al., 2019b), SRAN works through rows and panels in stages (Hu et al., 2021), and SCL shares modules between objects, attributes and relations (Wu et al., 2020). Their authors report 95–98% on I-RAVEN (Małkiński and Mańdziuk, 2025b). When Małkiński and Mańdziuk (2025a) retrained thirteen such networks under equal conditions, most scored much lower: 90.9% for DRNet (reported 97.6%), 88.8% for PredRNet (reported 96.5%), 83.4% for SCL (reported 95.0%) and 59.0% for STSN (reported 95.7%).

**Objects first, then relations.** A second group of solvers finds the objects first and reasons about them afterwards, as the assignment of this thesis asks. Rel-Base attends to patches of objects (Spratley et al., 2020), MXGNet connects objects across panels in a graph (Wang et al., 2020), and Slot-Transformer combines object slots with a Transformer (Mondal et al., 2023). Our facet model belongs to this group but differs in two ways. Its nodes are single attributes of objects and not whole objects, and it generates the missing panel without looking at the candidates.

**Neural perception with symbolic rules.** PrAE (Zhang et al., 2021) reads the attributes with a network, chooses among rules that are programmed by hand, applies them, and picks the nearest candidate. It also generates its answer, but it is trained on the choice among the candidates and with rule labels. ALANS (Zhang et al., 2022) learns the operators in place of the fixed rules. A related line encodes attributes as very long vectors on which rules become algebraic operations. NVSA (Hersche et al., 2023) uses programmed rules and reaches 88.1% on I-RAVEN from images. Learn-VRF (Hersche et al., 2024b) learns combinations of such operations and also reports a strong simple baseline, one small network per attribute, with 87.1%. We rebuild that baseline in Section 5.1. ARLC (Camposampiero et al., 2024) trains only on the $2 \times 2$ grid and reaches 92.4–92.6% over all seven layouts, from true attribute values. These vector operations contain addition from the start. In this respect the methods resemble our models with addition facts, and not our models that have to find addition by themselves.

**Language models and arithmetic.** Large language models can solve the puzzles when the attributes are given as text, but Arithmetic with large numbers is hard for them. Hersche et al. (2024a) report 93.2% for GPT-4 on the simplest I-RAVEN layout and 76.6–82.2% on ten-column I-RAVEN-X. On Arithmetic alone, with values up to 50, it falls to 30.4%, where the learned version of ARLC has 81.6%. Camposampiero et al. (2025) report 84.0% and 82.8% for DeepSeek R1 with values up to 100 and 1,000. The difficulty is a general one. Networks without a built-in operation for addition do not extend it beyond the numbers they were trained on (Trask et al., 2018). Small Transformers learn addition modulo a number only after very long training with strong regularisation (Power et al., 2022; Nanda et al., 2023). And learners that treat numbers as mere symbols must see a fixed share of the whole addition table before they generalise (Mohamadi et al., 2024). We meet this last situation in Chapter 7.

## 2.6 Positioning of this work

Our work differs from earlier work on these puzzles in three ways.

1. **We price assumptions instead of maximising a score.** We change one symmetry or one set of facts at a time, measure the effect at several sizes of the training set, and compare it with a count made before training.
2. **We state all symmetries in the same way.** We do not design a special layer for each transformation. In a template, every symmetry follows from what the rules leave unnamed and from the facts that are supplied. One theorem covers all cases, and each can be checked on random weights.
3. **Our models never choose among candidates.** They are trained to describe the missing panel from the context alone. The candidates are used only to score the finished prediction, and the models never see rule labels.
