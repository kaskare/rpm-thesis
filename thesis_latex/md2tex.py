#!/usr/bin/env python3
"""Turn the thesis drafts in docs/thesis/ (Markdown) into LaTeX chapters for the ctuThesis2 class.

    python3 thesis_latex/md2tex.py            # writes thesis_latex/chapters/*.tex and thesis_latex/abstract-english.tex
    python3 thesis_latex/md2tex.py --check    # writes nothing; exit code 1 if the LaTeX differs from what the drafts give
    python3 thesis_latex/md2tex.py --force    # overwrite edits made in the LaTeX itself

Edits made in the LaTeX (they arrive from Overleaf through sync_overleaf.sh) are not overwritten: if a file is no longer what this
script last wrote (.md2tex_state.json) and the drafts would give something else, nothing is written and the differences are
shown. Carry them into the drafts and run it again.

What it converts:
- headings: "Chapter N. Title" and "N.M Title" become \\chapter and \\section with labels ch:N and sec:N.M;
  "Appendix X. Title" becomes an appendix chapter with label app:X;
- paragraphs, bold and italic, `code`, lists (nested by indentation), pipe tables (booktabs; tabularx where the
  text is long, xltabular where the table is long), fenced code (fvextra's Verbatim with line breaking);
- images "![**Figure N.M.** caption](../figures/name.png)" become figures with label fig:name;
- citations "Name et al. (2021)", "(Name, 2021; Other, 2020)", "Name (2019, pp. 1 and 43)" become natbib commands,
  through the table CITES below;
- references "Section 6.2", "Chapter 3", "Figure 2.1", "Appendix E" become \\ref.
Reference lists in the drafts are dropped: the bibliography comes from references.bib.

Unicode symbols (±, →, ≈, σ, superscript and subscript digits, ...) are left in the text and declared in main.tex,
so they work in verbatim text too. After a run, check the output by hand: the converter is meant to save typing,
not to be right about every corner of Markdown.
"""
import difflib, hashlib, json, os, re, sys

SRC = "docs/thesis"
OUT = "thesis_latex"
CHAPTERS = ["abstract_introduction", "ch2_background_related_work", "ch3_pricing_proofs", "ch4_task_data_models",
            "ch5_solver_results", "ch6_symmetry_buys_costs", "ch7_sum_midpoint", "ch8_discussion_conclusion"]

CITES = {
    ("Abbe et al.", "2023"): "abbe2023generalization", ("Baez", "2009"): "baez2009torsors",
    ("Barrett et al.", "2018"): "barrett2018measuring", ("Battaglia et al.", "2018"): "battaglia2018relational",
    ("Bietti et al.", "2021"): "bietti2021sample", ("Boix-Adserà et al.", "2024"): "boixadsera2024when",
    ("Bronstein et al.", "2021"): "bronstein2021geometric", ("Camposampiero et al.", "2024"): "camposampiero2024towards",
    ("Camposampiero et al.", "2025"): "camposampiero2025iravenx",
    ("Carpenter et al.", "1990"): "carpenter1990what", ("Chollet", "2019"): "chollet2019measure",
    ("Chollet et al.", "2025"): "chollet2025arcagi2", ("Fleuret et al.", "2011"): "fleuret2011comparing",
    ("Hernández-Orallo et al.", "2016"): "hernandezorallo2016computer", ("Hill et al.", "2019"): "hill2019learning",
    ("Małkiński and Mańdziuk", "2023"): "malkinski2023review", ("Nie et al.", "2020"): "nie2020bongard",
    ("ARC Prize Foundation", "2026"): "arcprize2026leaderboard",
    ("Cohen and Welling", "2016"): "cohen2016group", ("Elesedy and Zaidi", "2021"): "elesedy2021provably",
    ("Finzi et al.", "2021"): "finzi2021residual", ("Gallier", "2011"): "gallier2011geometric",
    ("Geirhos et al.", "2020"): "geirhos2020shortcut", ("Hersche et al.", "2023"): "hersche2023neuro",
    ("Hersche et al.", "2024"): "hersche2024towards", ("Hersche et al.", "2024a"): "hersche2024towards",
    ("Hersche et al.", "2024b"): "hersche2024probabilistic", ("Hu et al.", "2021"): "hu2021stratified",
    ("Kondor and Trivedi", "2018"): "kondor2018generalization", ("Lake et al.", "2017"): "lake2017building",
    ("Liu et al.", "2023"): "liu2023omnigrok", ("Marcus", "2018"): "marcus2018deep",
    ("Małkiński and Mańdziuk", "2025a"): "malkinski2025airaven", ("Małkiński and Mańdziuk", "2025b"): "malkinski2025deep",
    ("Mitchell", "1980"): "mitchell1980need", ("Mohamadi et al.", "2024"): "mohamadi2024why",
    ("Mondal et al.", "2023"): "mondal2023learning", ("Nanda et al.", "2023"): "nanda2023progress",
    ("Petrache and Trivedi", "2023"): "petrache2023approximation", ("Power et al.", "2022"): "power2022grokking",
    ("Ravanbakhsh et al.", "2017"): "ravanbakhsh2017equivariance", ("Raven", "1938"): "raven1938progressive",
    ("Reem", "2017"): "reem2017remarks", ("Sannai et al.", "2021"): "sannai2021improved",
    ("Sokolić et al.", "2017"): "sokolic2017generalization", ("Spratley et al.", "2020"): "spratley2020closer",
    ("Stevens", "1946"): "stevens1946theory", ("Sutton", "2019"): "sutton2019bitter",
    ("Tahmasebi and Jegelka", "2023"): "tahmasebi2023exact", ("Tehlár", "2025"): "tehlar2025solving", ("Trask et al.", "2018"): "trask2018neural",
    ("Varma et al.", "2023"): "varma2023explaining", ("Wang et al.", "2020"): "wang2020abstract",
    ("Wang et al.", "2022"): "wang2022approximately", ("Wang et al.", "2023a"): "wang2023general",
    ("Wang et al.", "2023b"): "wang2023surprising", ("Wolpert", "1996"): "wolpert1996lack",
    ("Wu et al.", "2020"): "wu2020scattering", ("Wu et al.", "2021"): "wu2021comprehensive", ("Xu et al.", "2020"): "xu2020what", ("Xu et al.", "2021"): "xu2021how",
    ("Yun et al.", "2020"): "yun2020transformers", ("Zaheer et al.", "2017"): "zaheer2017deep", ("Zhang et al.", "2019a"): "zhang2019raven",
    ("Zhang et al.", "2019b"): "zhang2019learning", ("Zhang et al.", "2021"): "zhang2021abstract",
    ("Zhang et al.", "2022"): "zhang2022learning", ("Zhou et al.", "2020"): "zhou2020graph",
    ("Zhuo and Kankanhalli", "2020"): "zhuo2020solving", ("Šourek et al.", "2018"): "sourek2018lifted",
    ("Šourek et al.", "2021"): "sourek2021beyond",
}
NAME = r"(?:ARC Prize Foundation|[A-ZŠŁ][\w'\-]+(?: (?:and|&) [A-ZŠŁ][\w\-]+| et al\.)?)"
EXTRA = r"(?:Section|Sections|Theorem|Lemma|Table|Proposition|Chapter|Definition|p\.|pp\.)[^;)]*"
POST = {}  # exact replacements in the LaTeX output, per chapter file: the places the converter cannot know
FIGS = {}            # "2.1" -> "iraven_puzzle", filled from the image lines before conversion
missing = set()


# ------------------------------------------------------------------------------------------------- inline text
class Protect:
    """Placeholders for LaTeX produced before escaping, so escaping leaves it alone."""

    def __init__(self):
        self.items = []

    def __call__(self, latex):
        self.items.append(latex)
        return f"\x00{len(self.items) - 1}\x00"

    def restore(self, s):
        while "\x00" in s:
            s = re.sub("\x00(\\d+)\x00", lambda m: self.items[int(m.group(1))], s)
        return s


def esc(s):
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
           "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(rep.get(c, c) for c in s)


def cite_key(name, year):
    k = CITES.get((name, year))
    if k is None:
        missing.add((name, year))
    return k


def refs(s, P):
    def secs(m):
        nums = re.findall(r"\d+(?:\.\d+)+", m.group(2))
        out = m.group(2)
        for n in sorted(set(nums), key=len, reverse=True):
            out = re.sub(rf"(?<![\d.]){re.escape(n)}(?![\d.]*\d)", P(rf"\ref{{sec:{n}}}"), out)
        return m.group(1) + P("~") + out
    s = re.sub(r"\b(Sections?) (\d+(?:\.\d+)+(?:(?:, | and | or | to |–)\d+(?:\.\d+)+)*)", secs, s)

    def chaps(m):
        out = re.sub(r"\d+", lambda n: P(rf"\ref{{ch:{n.group(0)}}}"), m.group(2))
        return m.group(1) + P("~") + out
    s = re.sub(r"\b(Chapters?) (\d+(?:(?:, | and | to |–)\d+)*)(?![\d.]*\d)", chaps, s)

    def figs(m):
        nums = re.findall(r"(?:[A-H]|\d+)\.\d+", m.group(2))
        out = m.group(2)
        for n in nums:
            out = out.replace(n, P(rf"\ref{{fig:{FIGS.get(n, n)}}}"), 1)
        return m.group(1) + P("~") + out
    s = re.sub(r"\b(Figures?) ((?:[A-H]|\d+)\.\d+(?: and (?:[A-H]|\d+)\.\d+)?)", figs, s)
    s = re.sub(r"\bAppendix ([A-H])\.(\d+)\b", lambda m: P("Appendix~") + P(rf"\ref{{sec:{m.group(1)}.{m.group(2)}}}"), s)
    s = re.sub(r"\bAppendix ([A-H])\b", lambda m: P("Appendix~") + P(rf"\ref{{app:{m.group(1)}}}"), s)
    return s


def cites(s, P):
    def narrative_multi(m):
        k1, k2 = cite_key(m.group(1), m.group(2)), cite_key(m.group(1), m.group(3))
        if not (k1 and k2):
            return m.group(0)
        return P(rf"\citet{{{k1},{k2}}}")
    s = re.sub(rf"({NAME}) \((\d{{4}}[a-z]?), (\d{{4}}[a-z]?)\)", narrative_multi, s)

    def narrative(m):
        k = cite_key(m.group(1), m.group(2))
        if not k:
            return m.group(0)
        extra = m.group(3)[2:] if m.group(3) else ""
        return P(rf"\citet[{esc(extra)}]{{{k}}}" if extra else rf"\citet{{{k}}}")
    s = re.sub(rf"({NAME}) \((\d{{4}}[a-z]?)((?:, {EXTRA})?)\)", narrative, s)

    def inline_multi(m):
        k1, k2 = cite_key(m.group(1), m.group(2)), cite_key(m.group(1), m.group(3))
        if not (k1 and k2):
            return m.group(0)
        return P(rf"\citealp{{{k1},{k2}}}")
    s = re.sub(rf"({NAME}),? (\d{{4}}[a-z]?), (\d{{4}}[a-z]?)\b", inline_multi, s)

    def inline_(m):
        k = cite_key(m.group(1), m.group(2))
        if not k:
            return m.group(0)
        extra = m.group(3)[2:] if m.group(3) else ""
        return P(rf"\citealp[{esc(extra)}]{{{k}}}" if extra else rf"\citealp{{{k}}}")
    s = re.sub(rf"({NAME}),? (\d{{4}}[a-z]?)\b((?:, {EXTRA})?)", inline_, s)
    return s


def code_span(text):
    out = esc(text)
    if len(text) >= 18 and ("/" in text or "_" in text):
        out = out.replace("/", r"/\allowbreak{}").replace(r"\_", r"\_\allowbreak{}")
    return r"\texttt{" + out + "}"


def normalize_bibtex_cites(s):
    """Convert internal \\citealp markers into numeric natbib/BibTeX \\cite commands."""
    # Merge adjacent bare \citealp{...}; \citealp{...} into a single \citealp{k1,k2}
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"\\citealp\{([^}]+)\};\s*\\citealp\{([^}]+)\}", r"\\citealp{\1,\2}", s)
    # Parenthesized standalone citation(s) with optional note -> ~\cite[...]{...}
    s = re.sub(r"\s*\(\\citealp(\[[^\]]*\])?\{([^}]+)\}\)", r"~\\cite\1{\2}", s)
    # Parenthesized pair where the second has an optional note (e.g. Baez; Gallier, Lemma 2.2.1)
    s = re.sub(
        r"\s*\(\\citealp\{([^}]+)\};\s*\\citealp(\[[^\]]*\])\{([^}]+)\}\)",
        r"~\\cite{\1}, \\cite\2{\3}",
        s,
    )
    # Any remaining \citealp (inside mixed parens like "(LRNNs; ...)" or "of ...") -> \cite
    s = s.replace(r"\citealp", r"\cite")
    return s


def inline(s):
    P = Protect()
    s = re.sub(r"`([^`]+)`", lambda m: P(code_span(m.group(1))), s)
    s = re.sub(r"\$([^$\n]+?)\$", lambda m: P("$" + m.group(1) + "$"), s)           # inline LaTeX math, as written
    s = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", lambda m: m.group(1) + " " + P(r"\url{" + m.group(2) + "}"), s)
    s = cites(s, P)
    s = refs(s, P)
    s = esc(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)
    s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\\emph{\1}", s)
    s = re.sub(r'(^|(?<=[\s(\[{\x00–—/]))"', "``", s)
    s = s.replace('"', "''")
    s = s.replace("§", r"\S{}")
    return normalize_bibtex_cites(P.restore(s))


# --------------------------------------------------------------------------------------------------- blocks
def split_table_row(line):
    """Split a Markdown pipe-table row on '|' outside inline code (`...`) and math ($...$)."""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    cells, buf, in_code, in_math = [], [], False, False
    for ch in s:
        if ch == "`" and not in_math:
            in_code = not in_code
            buf.append(ch)
        elif ch == "$" and not in_code:
            in_math = not in_math
            buf.append(ch)
        elif ch == "|" and not in_code and not in_math:
            cells.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    cells.append("".join(buf).strip())
    return cells


def plain_width(cell):
    s = re.sub(r"\*\*|\*|`|\$", "", cell)
    s = s.replace("\\times", "x").replace("\\leftrightarrow", "<->").replace("\\to", "->")
    return len(s.strip())


def table(lines):
    rows = [split_table_row(l) for l in lines]
    rows = [r for r in rows if not all(re.fullmatch(r":?-{2,}:?", c) for c in r if c)]
    n = max(len(r) for r in rows)
    rows = [r + [""] * (n - len(r)) for r in rows]
    width = [max(plain_width(r[j]) for r in rows) for j in range(n)]
    cells = [[inline(c) for c in r] for r in rows]
    body = [" & ".join(r) + r" \\" for r in cells]
    head, rest = body[0], body[1:]

    # Choose font size and tabcolsep so every table fits 150 mm without crushing X/Y columns
    total_chars = sum(width)
    if len(rows) > 16:
        spec = "@{}" + "".join("Y" if w > 18 else "l" for w in width) + "@{}"
        if "Y" not in spec:
            spec = "@{}" + "Y" * n + "@{}"
        return ["", r"{\footnotesize\setlength{\tabcolsep}{3.5pt}", rf"\begin{{xltabular}}{{\linewidth}}{{{spec}}}",
                r"\toprule", head, r"\midrule", r"\endhead"] + rest + [r"\bottomrule", r"\end{xltabular}}", ""]

    if n <= 5 and total_chars <= 74:
        spec = "@{}" + "l" * n + "@{}"
        return ["", r"\begin{center}\small", rf"\begin{{tabular}}{{{spec}}}", r"\toprule", head, r"\midrule"] + rest + \
               [r"\bottomrule", r"\end{tabular}", r"\end{center}", ""]

    # Estimate natural width in mm for fixed 'l' columns at \small (1.75 mm/ch, 4.2 mm gap)
    size_cmd, tabsep, ch_mm, gap_mm = r"\small", "", 1.75, 4.2
    if n >= 8 or total_chars > 105:
        size_cmd, tabsep, ch_mm, gap_mm = r"\scriptsize", r"\setlength{\tabcolsep}{3pt}", 1.25, 2.2
    elif n >= 6 or total_chars > 82:
        size_cmd, tabsep, ch_mm, gap_mm = r"\footnotesize", r"\setlength{\tabcolsep}{4pt}", 1.50, 2.9

    # Assign 'l' only to genuinely short columns (and keep fixed width <= 95 mm so Y columns always have generous width)
    is_y = [w > 16 for w in width]
    if not any(is_y):
        is_y = [True] * n
    # While fixed 'l' columns + gaps would leave < 24 mm per Y column, convert the widest 'l' column to 'Y'
    while True:
        fixed_mm = sum(width[j] * ch_mm for j in range(n) if not is_y[j]) + (n - 1) * gap_mm
        y_cnt = sum(is_y)
        rem_y = (150.0 - fixed_mm) / y_cnt if y_cnt else 0.0
        if rem_y >= 22.0 or all(is_y):
            break
        widest_l = max((j for j in range(n) if not is_y[j]), key=lambda j: width[j])
        is_y[widest_l] = True

    spec = "@{}" + "".join("Y" if y else "l" for y in is_y) + "@{}"
    # If even with all Y columns at \scriptsize the table has >= 9 dense columns, use \resizebox on a clean tabular
    if n >= 9 and sum(width) * ch_mm + (n - 1) * gap_mm > 152.0:
        pure_spec = "@{}" + "l" * n + "@{}"
        return ["", r"\begin{center}" + tabsep,
                r"\resizebox{\linewidth}{!}{%",
                rf"\begin{{tabular}}{{{pure_spec}}}", r"\toprule", head, r"\midrule"] + rest + \
               [r"\bottomrule", r"\end{tabular}}", r"\end{center}", ""]

    return ["", r"\begin{center}" + size_cmd + tabsep, rf"\begin{{tabularx}}{{\linewidth}}{{{spec}}}", r"\toprule",
            head, r"\midrule"] + rest + [r"\bottomrule", r"\end{tabularx}", r"\end{center}", ""]


def listing(lines):
    """Nested itemize/enumerate from list lines; continuation lines are joined to their item."""
    items = []                                    # (indent, kind, start_num, text)
    for l in lines:
        m = re.match(r"^(\s*)(-|\d+\.) (.*)$", l)
        if m:
            is_num = m.group(2)[0].isdigit()
            start_num = int(m.group(2)[:-1]) if is_num else None
            items.append([len(m.group(1)), "enumerate" if is_num else "itemize", start_num, m.group(3)])
        else:
            items[-1][3] += " " + l.strip()
    out, stack = [], []
    for ind, kind, start_num, text in items:
        while stack and ind < stack[-1][0]:
            out.append(rf"\end{{{stack.pop()[1]}}}")
        if not stack or ind > stack[-1][0]:
            stack.append((ind, kind))
            out.append(rf"\begin{{{kind}}}")
            if kind == "enumerate" and start_num is not None and start_num > 1:
                counter = ["enumi", "enumii", "enumiii", "enumiv"][min(len(stack) - 1, 3)]
                out.append(rf"\setcounter{{{counter}}}{{{start_num - 1}}}")
        out.append(r"\item " + inline(text))
    while stack:
        out.append(rf"\end{{{stack.pop()[1]}}}")
    return [""] + out + [""]


def figure(line):
    m = re.match(r"!\[\*\*Figure ((?:[A-H]|\d+)\.\d+)\.\*\* (.*)\]\(\.\./figures/([\w\-]+)\.png\)\s*$", line)
    num, cap, name = m.groups()
    short = cap.split(". ", 1)[0].rstrip(".")
    cap_cmd = rf"\caption[{{{inline(short)}}}]{{{inline(cap)}}}" if ". " in cap else rf"\caption{{{inline(cap)}}}"
    return ["", r"\begin{figure}[tbp]", r"\centering", rf"\includegraphics[width=\linewidth]{{figures/{name}}}",
            rf"{cap_cmd}\label{{fig:{name}}}", r"\end{figure}", ""]


def heading(line, appendix):
    level = len(line) - len(line.lstrip("#"))
    text = re.sub(r"\s*\(draft, [^)]*\)\s*$", "", line[level:].strip())
    m = re.match(r"Chapter (\d+)\. (.*)", text)
    if m:
        return [rf"\chapter{{{inline(m.group(2))}}}\label{{ch:{m.group(1)}}}", ""]
    m = re.match(r"Appendix ([A-H])\. (.*)", text)
    if m:
        return [rf"\chapter{{{inline(m.group(2))}}}\label{{app:{m.group(1)}}}", ""]
    m = re.match(r"([A-H]|\d+)((?:\.\d+)+) (.*)", text)
    if m:
        num = m.group(1) + m.group(2)
        cmd = {1: "section", 2: "subsection", 3: "subsubsection"}[num.count(".")]
        return [rf"\{cmd}{{{inline(m.group(3))}}}\label{{sec:{num}}}", ""]
    return [rf"\section*{{{inline(text)}}}", ""]


REFLINE = re.compile(r"^- [A-ZŠŁ][\w\-' ]+, [A-Z][\w.\- ]*[.,].*\(\d{4}[a-z]?\)")


def convert(md, appendix=False):
    lines = md.split("\n")
    out, i, skip = [], 0, False
    while i < len(lines):
        l = lines[i]
        if l.startswith("#"):
            skip = bool(re.match(r"#+ (References|Appendices)", l))
            if not skip:
                out += heading(l, appendix)
            i += 1
            continue
        if skip:
            i += 1
            continue
        if l.startswith("```"):
            j = i + 1
            while not lines[j].startswith("```"):
                j += 1
            if l.strip() == "```math":                  # LaTeX math, passed through as written (GitHub renders it too)
                out += ["", r"\begin{align*}"] + lines[i + 1:j] + [r"\end{align*}", ""]
                i = j + 1
                continue
            out += ["", r"\begin{Verbatim}[fontsize=\small,breaklines]"] + lines[i + 1:j] + [r"\end{Verbatim}", ""]
            i = j + 1
            continue
        if l.startswith("|"):
            j = i
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            out += table(lines[i:j])
            i = j
            continue
        if l.startswith("!["):
            out += figure(l)
            i += 1
            continue
        if re.match(r"^\s*(-|\d+\.) ", l):
            j = i
            while j < len(lines) and lines[j].strip() and (re.match(r"^\s*(-|\d+\.) ", lines[j]) or
                                                          lines[j].startswith(" ")):
                j += 1
            block = [x for x in lines[i:j]]
            if all(REFLINE.match(x) or x.startswith(" ") for x in block):
                i = j
                continue
            out += listing(block)
            i = j
            continue
        if l.strip() in ("", "---"):
            out.append("")
            i += 1
            continue
        j = i
        while j < len(lines) and lines[j].strip() and not re.match(r"^(#|```|\||!\[|\s*(-|\d+\.) |---$)", lines[j]):
            j += 1
        out.append(inline(" ".join(x.strip() for x in lines[i:j])))
        out.append("")
        i = j
    text = "\n".join(out)
    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_all(files, mode):
    """files: {path below OUT: text}. mode: write, check or force. Returns the exit code."""
    state_path = os.path.join(OUT, ".md2tex_state.json")
    state = json.load(open(state_path)) if os.path.exists(state_path) else {}
    disk = {}
    for f in files:
        p = os.path.join(OUT, f)
        disk[f] = open(p, encoding="utf-8").read() if os.path.exists(p) else None
    differ = [f for f in files if disk[f] != files[f]]
    if mode == "check":
        print("the LaTeX is what the drafts give" if not differ else "the LaTeX differs from the drafts: " + ", ".join(differ))
        return int(bool(differ))
    edited = [f for f in differ if disk[f] is not None and state.get(f) != sha(disk[f])]
    if edited and mode != "force":
        for f in edited:
            print("".join(difflib.unified_diff(files[f].splitlines(True), disk[f].splitlines(True), "from the drafts: " + f,
                                               "in the LaTeX: " + f, n=0)))
        print("NOTHING WRITTEN. These files were edited in the LaTeX, and the drafts give something else: " + ", ".join(edited)
              + ".\nCarry the edits into docs/thesis/ and run this again (--force overwrites them).")
        return 1
    os.makedirs(os.path.join(OUT, "chapters"), exist_ok=True)
    for f, text in files.items():
        open(os.path.join(OUT, f), "w", encoding="utf-8").write(text)
    json.dump({f: sha(text) for f, text in files.items()}, open(state_path, "w"), indent=1, sort_keys=True)
    return 0


def main():
    mode = {"--check": "check", "--force": "force"}.get(sys.argv[1] if len(sys.argv) > 1 else "", "write")
    files = {}
    srcs = {n: open(os.path.join(SRC, n + ".md"), encoding="utf-8").read() for n in CHAPTERS + ["appendices"]}
    for s in srcs.values():
        for num, name in re.findall(r"!\[\*\*Figure ((?:[A-H]|\d+)\.\d+)\.\*\*.*?\]\(\.\./figures/([\w\-]+)\.png\)", s):
            FIGS[num] = name
    intro = srcs["abstract_introduction"]
    a = intro.index("## Abstract")
    b = intro.index("## Chapter 1.")
    abstract = intro[a:b].split("\n", 1)[1]
    kw = re.search(r"\*\*Keywords:\*\*\s*(.*?)(?:\n\s*\n|$)", abstract, flags=re.S)
    abstract = abstract[:kw.start()].strip() if kw else abstract
    files["abstract-english.tex"] = convert(abstract)
    if kw:
        files["keywords-english.txt"] = " ".join(kw.group(1).split()) + "\n"
    srcs["abstract_introduction"] = intro[b:].replace("## Chapter 1.", "# Chapter 1.", 1).replace("\n### ", "\n## ")
    for k, n in enumerate(CHAPTERS, 1):
        tex = convert(srcs[n])
        for old, new in POST.get(f"ch{k}.tex", []):
            if old not in tex:
                print(f"ch{k}.tex: hand fix not applied, text not found: {old[:50]!r}")
            tex = tex.replace(old, new)
        files[f"chapters/ch{k}.tex"] = tex
    files["chapters/appendices.tex"] = convert(srcs["appendices"], True)
    code = write_all(files, mode)
    if mode != "check":
        if missing:
            print("citations not in CITES (left as text):", sorted(missing))
        print("figures:", FIGS)
    return code


if __name__ == "__main__":
    sys.exit(main())
