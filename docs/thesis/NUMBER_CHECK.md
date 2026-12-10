# The number check of the thesis drafts (10 December 2026)

`python3 analysis/thesis_number_check.py` looks up every decimal number of the abstract, the chapters and the
appendices in context: a number counts as placed only if one line of a source holds it together with another number
of the same draft line, or with two of the words around it. Looking numbers up alone proves little, since 88% of all
one-decimal values from 0 to 100 occur somewhere in the results files.

**Result after the fixes below:** 2,425 numbers placed in the results files (RESULTS, SYMMETRY_RESULTS, ARITHMETIC),
47 only in the other records (FINDINGS, the lab notes, the daily notes, REFERENCE_CHECKS), 22 explained as arithmetic
on their paragraph, and 58 unplaced. Every one of the 47 and the 58 was then looked at by hand. None was wrong. Two
changes were made.

## Changed

| where | what | why |
|---|---|---|
| Appendix E.3, the table of row recursion | the means of three seeds were added to RESULTS §16 | they were computed for the thesis and stood in no results file |
| Section 7.10, "What it shows" | "59.9% against the count's 74.8%" became "against the 74.8% the count expects" | 74.8 is the count's expected accuracy; the counting learner on the actual puzzles reaches 80.0, the number of the ladder in 7.8. Section 3.6.2 gives both; the sentence now says which it means. |

## Unplaced, checked by hand

**Not results.** These are section numbers in the "used in" column of Section 3.5's second table (6.2, 7.3, 7.6),
guessing at 12.5% (abstract, 4.1, 5.4, 6.4), the value 1.0 of an unweighted atom (A.3), and the gate values of the
template excerpt in C.5.

**In the results files, but the context test missed them.**

| draft | number | source |
|---|---|---|
| abstract, 1.3, 5.1 | 93.1, ViT on test | RESULTS §1, test table (93.10) |
| abstract, 1.3, 7.6 | 98.2, sum with `plus` at 100 puzzles | ARITHMETIC, three seeds (98.2 ± 0.8) |
| abstract | 99.98, `plus` on test | RESULTS §15 |
| 3.7, 7.8 | 99.8 and 99.6, the linear fit | ARITHMETIC, "Values read as numbers"; RESULTS §11 |
| 4.3 | 97.13, both mappings | RESULTS §8 |
| 5.1 | 78.7, ViT 64 on test | RESULTS §1 (78.69) |
| 5.1 | 73.0, MLP on test, three seeds | RESULTS §1 |
| 5.1 | 88.3 against 82.6 on the 3×3 grid | RESULTS §4: facet three seeds, MLP in the published setup |
| 5.2 | 6.4 points on the 3×3 grid | 95.5 − 89.1, RESULTS §1 test table and §4 |
| 5.3 | 4.4% (611 puzzles) | RESULTS §8: 95.64% read right |
| 5.4 | 97.1, seed 0 end to end | RESULTS §8 |
| 5.4 | within 0.4 points of the mean | 90.0 / 94.1 / 96.1 / 97.3 against 90.4 / 94.4 / 96.4 / 96.9 |
| 6.2 | 98.4 and 99.0, the value shift | RESULTS §1, value axis rows |
| 6.2 | 69.8 against 68.7, the data factor | SYMMETRY_RESULTS §2 |
| 6.2 | 48.2, small ViT at 3,000 | RESULTS, rows 1 ↔ 2 built into the ViT (48.2 ± 5.2) |
| 6.6 | 21.6 against 10.5, Distribute on test | RESULTS §14 |
| 6.8 | 42.3, GNN A held out | RESULTS, held-out table |
| 7.4 | within 1.4 points; 7.1 and 1.8 | ARITHMETIC, the seeded table (4.8 / 19.4 against 5.0 / 18.0; sum seeds) |
| 7.6 | 3.6 and 0.7 | 63.9 − 60.3 and 91.7 − 91.0 |
| 7.6 | 70.7 and 98.8, the value axis on Arithmetic | FINDINGS 25; RESULTS §1 notes ("`plus` steps only") |
| 7.8 | 4.7, counting learner on sum | ARITHMETIC, plain memorising 4.7 / 24.1 / 90.7 |
| 7.10 | up to 3.9 | ARITHMETIC (63.9 ± 3.9) |
| 8.1, 8.5 | 7.9 and 1.2 | the ceiling; 97.0 − 95.8 |
| A.5 | 5.0 h | RESULTS §9 |
| D.3 | 95.0, GNN A unchanged | RESULTS §3 |
| E.1, E.2 | 47.7, 61.7 | RESULTS §2; RESULTS §12 (GNN B 16× at 16,000 steps) |
| E.3 | 55.4, 59.0, 56.4, 79.0 and the other means | RESULTS §16, means added today |

**Only in the other records.** The published numbers (Chapter 2's SCL, PredRNet, DRNet, STSN; Section 5.1's
literature table; Zhuo and Kankanhalli's 28.5) are in REFERENCE_CHECKS. The random-weight checks of 3.3 and 3.4 (0.37,
0.41, 0.78, 0.90, 0.99, 0.38, and 0.46 to 0.96, whose two ends come from two tables of the lab notes, §24 and §21.3)
and the 3.2 times the weights of separate attributes are in the lab notes. The history in Appendices A and B (76.9 →
92.4 with hidden atoms; the scorer capped at 95.6 and 98.4) is in FINDINGS. The gains of Chapter 8 (+14.2, +13.5,
+6.3) are in FINDINGS and SYMMETRY_RESULTS with their seeds.

## What the check cannot see

It looks only at decimal numbers. Integers (puzzle counts, weight counts, "61 points", "19%") are not checked, and a
number placed in context can still be quoted for the wrong thing. The numbers added on 7 December (three seeds,
Section 7.9, Appendix E.3) were also compared by hand with RESULTS while they were written.
