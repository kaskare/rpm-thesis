#!/usr/bin/env python3
"""List the decimal numbers in the thesis drafts that the results files do not account for.

    python3 analysis/thesis_number_check.py [--out FILE] [--all] [ch6 ...]   # optional: drafts whose name contains ch6

Every decimal number in the thesis text of docs/thesis/ (abstract, chapters, appendices; reference lists and any
"Notes for you" section left out) is looked for in context. A number alone proves little: one-decimal values between
0 and 100 occur so often in the results files that 88% of them can be found somewhere. So a number counts as placed
in a source only if a single line of that source holds it together with

  - another number of the same line of the draft (a mean with its sd, matched with exact, two seeds), or
  - at least two of the distinctive words around it in the draft (model, rule or dataset names and the like).

A number "holds" if it occurs as written or a number with more decimals rounds to it (97.19 for 97.2). The sources
come in two tiers: the results files (docs/RESULTS.md, SYMMETRY_RESULTS.md, ARITHMETIC.md), then the other written
records (FINDINGS.md, PYNEURALOGIC_NOTES.md, the daily notes, and, for published numbers, thesis/REFERENCE_CHECKS.md).
What neither places is tested for arithmetic on its paragraph: a difference, sum or ratio of two numbers there, or the
mean of a run of three (seed lists). Section, table, figure and appendix references, versions, arXiv ids, powers of
ten and code are skipped. Integers are not checked: most are counts the setup fixes.

The report lists the numbers placed only in the notes and those placed nowhere, with line and context, to be checked
by hand. It decides nothing: a number placed in context can still be quoted for the wrong thing.

This replaces the first version of 2026-11-23, which looked each number up alone in one pool of sources.
"""
import argparse, glob, itertools, os, re
from decimal import Decimal, ROUND_HALF_UP

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DRAFTS = ["abstract_introduction", "ch2_background_related_work", "ch3_pricing_proofs", "ch4_task_data_models",
          "ch5_solver_results", "ch6_symmetry_buys_costs", "ch7_sum_midpoint", "ch8_discussion_conclusion",
          "appendices"]
TIER1 = ["docs/RESULTS.md", "docs/SYMMETRY_RESULTS.md", "docs/ARITHMETIC.md"]
TIER2 = ["docs/FINDINGS.md", "docs/PYNEURALOGIC_NOTES.md", "docs/thesis/REFERENCE_CHECKS.md"] + \
        sorted(os.path.relpath(p, ROOT) for p in glob.glob(os.path.join(ROOT, "docs", "NOTES_*.md")))

NUM = re.compile(r"(?<![\w.·^])−?\d{1,3}(?:,\d{3})*\.\d+(?![\w.]*\d)")   # 97.2, 0.4, 1,234.5; not 1.2.3
SKIP = [
    r"\b(?:Sections?|Chapters?|Figures?|Tables?|Appendix|Appendices|§§?|Theorem|Lemma|Proposition|Definition|"
    r"Statements?|Corollary|notes|items?|FINDINGS)\s*[A-F]?\.?\d+(?:\.\d+)*"
    r"(?:(?:, | and | or | to |–)[A-F]?\.?\d+(?:\.\d+)*)*",
    r"\b[A-F]\.\d+\b",                               # D.6
    r"\b\d{4}\.\d{4,5}(?:v\d)?\b",                   # arXiv ids
    r"\b\d+\.\d+\.\d+\b",                            # versions
    r"\b(?:Python|torch|Java|neuralogic)\s*/?\d+(?:\.\d+)*",
    r"\d+(?:\.\d+)?\s*[·x×]\s*10[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+",   # 4.4·10⁻¹⁶
    r"\b\d+(?:\.\d+)?e-\d+\b",
    r"`[^`]*`",                                      # code
    r"\]\([^)]*\)",                                  # link targets
]
STOP = set("""about above after again against along among another answer answers around based because before being
below between built cannot chapter column columns could different does doing during each either every exact first
following found from given gives having higher however input inputs into itself later least lower matched model models
more most much number numbers other otherwise their there these those three through under unseen until value values
which while whose within without would puzzle puzzles training trained point points seeds seed section table where
when whole shows shown still since against compared same only than then them they this that with what also just over
same""".split())


def clean(text):
    for pat in SKIP:
        text = re.sub(pat, lambda m: " " * len(m.group(0)), text)   # keep the offsets
    return text


def numbers(text):
    """The decimal numbers of a text as (string, Decimal, offset), references and the like removed."""
    return [(m.group(0), Decimal(m.group(0).replace("−", "-").replace(",", "")), m.start())
            for m in NUM.finditer(clean(text))]


def places(d):
    return max(0, -d.as_tuple().exponent)


def keys(d):
    """The strings a source number stands for: itself, and its roundings to fewer decimals."""
    d = d.copy_abs()
    out = {str(d)}
    for p in range(places(d)):
        out.add(str(d.quantize(Decimal(1).scaleb(-p), rounding=ROUND_HALF_UP)))
    return out


def words(text):
    return {w for w in re.findall(r"[A-Za-z][A-Za-z\-]{3,}", text.lower()) if w not in STOP}


class Source:
    """The lines of a set of files, indexed by the numbers each holds."""

    def __init__(self, paths):
        self.lines, self.by_key = [], {}
        for p in paths:
            with open(os.path.join(ROOT, p), encoding="utf-8") as f:
                for k, line in enumerate(f, 1):
                    nums = numbers(line)
                    if not nums:
                        continue
                    ks = set().union(*(keys(d) for _, d, _ in nums))
                    i = len(self.lines)
                    self.lines.append((p, k, ks, words(line)))
                    for key in ks:
                        self.by_key.setdefault(key, []).append(i)

    def place(self, d, others, near):
        """A source line holding d with another number of the draft line, or with two words near it."""
        best = None
        for i in self.by_key.get(str(d.copy_abs()), []):
            p, k, ks, ws = self.lines[i]
            if any(str(o.copy_abs()) in ks for o in others):
                return f"{p}:{k}"
            if best is None and len(near & ws) >= 2:
                best = f"{p}:{k}"
        return best


def arithmetic(d, para):
    """Explain d from two numbers of its paragraph, or as the mean of a run of three."""
    unit = Decimal(1).scaleb(-places(d))
    tol = unit / 2 + Decimal("0.051")                # the parts are themselves rounded
    vals = [v for v in para if v != d]
    for a, b in itertools.permutations(vals, 2):
        if abs((a - b).copy_abs() - d.copy_abs()) <= tol:
            return f"{a} − {b}"
        if a > 0 and b > 0 and abs(a + b - d) <= tol:
            return f"{a} + {b}"
        if b != 0 and abs(a / b - d) <= unit / 2 + Decimal("0.02"):
            return f"{a} / {b}"
    for i in range(len(vals) - 2):
        if abs(sum(vals[i:i + 3]) / 3 - d) <= unit / 2 + Decimal("0.001"):
            return f"mean of {vals[i]}, {vals[i + 1]}, {vals[i + 2]}"
    return None


def thesis_text(text):
    """The text without reference lists, "Notes for you" sections and code blocks; their lines are blanked, so the
    line numbers hold."""
    out, skip, code = [], False, False
    for line in text.split("\n"):
        if line.startswith("## "):
            skip = line.startswith("## References") or line.startswith("## Notes for you")
        if line.lstrip().startswith("```"):
            code = not code
            out.append("")
            continue
        out.append("" if skip or code else line)
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="write the report here as well")
    ap.add_argument("--all", action="store_true", help="also list what arithmetic explains")
    ap.add_argument("only", nargs="*", help="check only the drafts whose name contains one of these")
    a = ap.parse_args()
    s1, s2 = Source(TIER1), Source(TIER2)
    counts = dict(results=0, notes=0, arithmetic=0, unplaced=0)
    out = []
    for name in DRAFTS:
        if a.only and not any(o in name for o in a.only):
            continue
        text = thesis_text(open(os.path.join(ROOT, "docs", "thesis", name + ".md"), encoding="utf-8").read())
        out.append(f"\n## {name}.md")
        start = 1
        for block in re.split(r"\n(?=\s*\n)", text):
            block_lines = block.split("\n")
            if not block.lstrip().startswith("#"):
                allnums = numbers(block)                     # cleaned as a whole: references may span lines
                para = [d for _, d, _ in allnums]
                cl = clean(block)
                bylines = {}
                for s, d, off in allnums:
                    bylines.setdefault(block.count("\n", 0, off), []).append((s, d, off))
                for j, nums in sorted(bylines.items()):
                    line = block_lines[j]
                    for s, d, off in nums:
                        others = [o for _, o, _ in nums if o != d]
                        near = words(cl[max(0, off - 90): off + 60])
                        ctx = line.strip()
                        i = ctx.find(s)
                        ctx = ctx[max(0, i - 80): i + len(s) + 40]
                        where = f"{name}.md:{start + j}"
                        if s1.place(d, others, near):
                            counts["results"] += 1
                        elif (src := s2.place(d, others, near)):
                            counts["notes"] += 1
                            out.append(f"- {where}  **{s}**  only in {src}  …{ctx}…")
                        elif (why := arithmetic(d, para)):
                            counts["arithmetic"] += 1
                            if a.all:
                                out.append(f"- {where}  **{s}**  = {why}  …{ctx}…")
                        else:
                            counts["unplaced"] += 1
                            out.append(f"- {where}  **{s}**  UNPLACED  …{ctx}…")
            start += len(block_lines)
    head = (f"# Numbers in the thesis drafts\n\nPlaced in the results files: {counts['results']}. Only in the notes: "
            f"{counts['notes']}. Arithmetic on the paragraph: {counts['arithmetic']}. Unplaced: {counts['unplaced']}.")
    report = head + "\n" + "\n".join(out) + "\n"
    print(report)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(report)


if __name__ == "__main__":
    main()
