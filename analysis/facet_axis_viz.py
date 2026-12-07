#!/usr/bin/env python3
"""Pictures of the facet model with the values as constants and plus (core/pynl/facet_axis.py), one attribute of
one component, drawn from the network PyNeuraLogic grounds for one puzzle (facet_viz.ground_graph). Every node and
edge drawn is in the grounding. Layers that sit at the same place are merged: an object's facets f0, f1, f2 and its
panel's summaries pt, pv1, pv2, vF at one value are one node; ans and s at one value are one node.

Two steps, because matplotlib is not in the pynl environment:

    python3 analysis/facet_axis_viz.py ground    # pynl env: ground both puzzles -> experiments/facet_axis_viz/*.json
    python3 analysis/facet_axis_viz.py draw      # base Anaconda: -> docs/figures/facet_axis_iravenx.{pdf,png},
                                                 #                   docs/figures/facet_axis_lr.{pdf,png}

The puzzles: I-RAVEN-X rows of three, values 0-10, training puzzle 9 (size: Arithmetic, c1 = c2 + c3), and I-RAVEN
left-right, training puzzle 2 (size: Progression on the left, Distribute Three on the right). The model was trained
and scored on I-RAVEN-X rows of ten, values 0-50, and never on I-RAVEN; the drawings use the same template on smaller
puzzles so that they fit on a page. On I-RAVEN the facet model is grounded once per component of the answer
(bench_hub_grounding: one sample per component, qcomp), so left-right is two networks with the same weights.
"""
import json, os, sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTDIR = os.path.join(REPO, "experiments", "facet_axis_viz")
FIGDIR = os.path.join(REPO, "docs", "figures")
IRAVENX = "data/iravenx/center_single_shuffle_n_3_maxval_10.json"
PUZZLE_X = 9
LR = ("left_center_single_right_center_single", 2, "train")
ATTR = "size"


# ------------------------------------------------------------------------------------------------------- ground
def ground():
    sys.path.insert(0, os.path.join(REPO, "core", "pynl"))
    sys.path.insert(0, os.path.join(REPO, "analysis"))
    os.chdir(REPO)
    from neuralogic.logging import clear_handlers
    clear_handlers()
    import bench_hub_grounding as B, value_axis as VA, facet_axis as FA, facet_viz as FV
    from neuralogic.core import R
    os.makedirs(OUTDIR, exist_ok=True)

    def run(name, pz, y, cfg, maxval, units, rules):
        out = {"panels": [[{a: o[a] for a in ("pos",) + FA.ATTRS} for o in p] for p in pz], "answer": y,
               "cfg": cfg, "maxval": maxval, "rules": rules, "graphs": {}}
        for k, facts in units:
            m = FA.build_axis_template([2, 2, 2], maxval, plus=True)    # the widths change no node or edge
            edges = FV.ground_graph(m, facts, "g", out_len=len(FA.ATTRS) * (maxval + 1))
            out["graphs"][k] = sorted(edges)
            print(f"{name} {k}: {len(edges)} edges")
        json.dump(out, open(os.path.join(OUTDIR, f"{name}.json"), "w"))

    pz, y, cfg = B.load_iravenx(IRAVENX, PUZZLE_X, 1)[0]
    maxval = VA.maxval_of(IRAVENX)
    B.configure(n_cols=3, maxval=maxval)
    rules = json.load(open(IRAVENX))[str(PUZZLE_X)]["rules"][0]
    run("iravenx", pz, y, cfg, maxval, [("k0", FA.axis_facts(pz, "g"))], {"k0": rules})

    B.configure(n_cols=3)                                                # I-RAVEN's 3x3 matrices
    cfg, idx, split = LR
    pz, y, cfg = B.load("data/I-RAVEN-10000", [cfg], split, idx, 1)[0]
    units = []
    for k in B.comps(cfg):                                               # one sample per component, as in training
        facts = B.puzzle_facts(pz, "g", col_roles=True, fold=True) + [R.qcomp("g", k)]
        for p in range(B.N_CTX):
            for i, o in enumerate(pz[p]):
                oid = f"p{p}o{i}"
                facts.append(R.ocomp(oid, B.comp_of(cfg, o["pos"])))
                facts += [R.x(oid, a, f"v{o[a]}") for a in FA.ATTRS]
        units.append((k, facts))
    xml = open(os.path.join("data/I-RAVEN-10000", cfg, f"RAVEN_{idx}_{split}.xml")).read()
    import re
    found = re.findall(r'<Rule name="([^"]+)" attr="([^"]+)"', xml)     # four rules per component, in order
    rules = {f"k{c}": {a: r for r, a in found[4 * c:4 * c + 4]} for c in range(2)}
    run("lr", pz, y, cfg, 9, units, rules)                               # values: type 0-4, size 0-5, colour 0-9


# --------------------------------------------------------------------------------------------------------- draw
def _parse(atom):
    return atom[:atom.find("(")], atom[atom.find("(") + 1:-1].split(", ")


def _node(atom, attr):
    """The drawing node of a ground atom, or None (another attribute, or the query)."""
    pred, a = _parse(atom)
    if attr not in a:
        return None
    v = lambda s: int(s[1:])
    if pred == "x" or pred[0] == "f":                                   # x(O, A, U), f_k(O, A, V)
        return ("fac", a[0][:a[0].find("o")], v(a[2]))
    if pred in ("pt", "vF") or pred.startswith("pv"):                   # (P, C, A, V)
        return ("fac", a[0], v(a[3]))
    if pred == "relv":
        return ("row", a[0], v(a[3]))
    if pred in ("rel", "ck"):
        return (pred, a[0])
    if pred == "ctx":
        return ("ctx",)
    if pred == "st":
        return ("st", a[0], v(a[3]))
    if pred in ("ans", "s"):
        return ("ans", v(a[-1]))
    if pred == "dist":
        return ("dist",)
    return None


PURPLE, BLUE, GREEN, ORANGE = "#534AB7", "#378ADD", "#1D9E75", "#D85A30"
INK, INK2, MUTED, LIGHT, FAINT = "#111111", "#444444", "#777777", "#b4b4b4", "#e6e6e6"


def draw_component(ax, g, k, x0, panels, maxval, answer, title):
    """One component's network for ATTR, with the value axis running left to right from x0."""
    from matplotlib.patches import FancyArrowPatch, Circle, Rectangle, Polygon
    nodes, edges = set(), set()
    for a, b in g:
        na, nb = _node(a, ATTR), _node(b, ATTR)
        for n in (na, nb):
            if n:
                nodes.add(n)
        if na and nb and na != nb:
            edges.add((na, nb))
    own = {}                                                             # the panel's own value (an x fact)
    for a, _ in g:
        pred, args = _parse(a)
        if pred == "x" and args[1] == ATTR:
            own[args[0][:args[0].find("o")]] = int(args[2][1:])

    # lanes, top to bottom
    lane, y = {}, 0.0
    rows = (("r1", (0, 1, 2)), ("r2", (3, 4, 5)), ("r3", (6, 7)))
    for rw, ps in rows:
        for p in ps:
            lane[f"p{p}"] = y
            y -= 1.0
        if rw != "r3":
            lane[rw] = y - 0.1
            y -= 1.5
    lane["ans"] = y - 0.5
    X = lambda v: x0 + v
    XR = X(maxval) + 1.4                                                 # value-free: rel, ck
    XC = XR + 1.5                                                        # ctx, dist

    def pos(n):
        kind = n[0]
        if kind == "fac":
            return X(n[2]), lane[n[1]]
        if kind == "st":
            return X(n[2]) + 0.0, lane[n[1]] + 0.36
        if kind == "row":
            return X(n[2]), lane[n[1]]
        if kind == "ans":
            return X(n[1]), lane["ans"]
        if kind == "rel":
            return XR, lane[n[1]] + 0.22
        if kind == "ck":
            return XR, lane[n[1]] - 0.34
        if kind == "ctx":
            return XC, (lane["r1"] + lane["r2"]) / 2
        if kind == "dist":
            return XC, lane["ans"]

    # value guides and the axis
    ytop, ybot = lane["p0"] + 0.85, lane["ans"] - 0.45
    for v in range(maxval + 1):
        ax.plot([X(v), X(v)], [ybot, ytop - 0.25], color=FAINT, lw=0.6, zorder=0)
        ax.text(X(v), ytop, str(v), ha="center", va="bottom", fontsize=7, color=MUTED)
    ax.text(X(maxval / 2), ytop + 0.45, f"value of {ATTR}", ha="center", va="bottom", fontsize=7, color=MUTED)
    ax.text(XR, ytop, "pooled over\nthe values", ha="center", va="bottom", fontsize=6.5, color=MUTED)
    ax.text((x0 + XC) / 2, ytop + 1.15, title, ha="center", va="bottom", fontsize=9, color=INK, fontweight="bold")

    def line(a, b, color, lw=0.8, alpha=1.0, rad=0.0, arrow=False, z=1, ls="-"):
        ax.add_patch(FancyArrowPatch(pos(a), pos(b), connectionstyle=f"arc3,rad={rad}", color=color, lw=lw,
                                     alpha=alpha, arrowstyle="-|>,head_length=3,head_width=1.6" if arrow else "-",
                                     shrinkA=3.5, shrinkB=3.5, zorder=z, linestyle=ls))

    msgs = set()
    for a, b in edges:
        ka, kb = a[0], b[0]
        if ka == "fac" and kb == "fac" and a[1] == b[1]:                 # the kernel: a value to its window
            line(a, b, PURPLE, lw=0.7, alpha=0.75, rad=-0.45 if b[2] > a[2] else 0.45, z=2)
        elif ka == "fac" and kb == "fac":                                # same value, other column of the row
            msgs.add(tuple(sorted((a, b))))
        elif ka == "fac" and kb == "row":
            line(a, b, GREEN, lw=0.6, alpha=0.55)
        elif kb == "rel":
            line(a, b, LIGHT, lw=0.4, alpha=0.6)
        elif ka in ("rel", "ck") and kb == "ctx":
            line(a, b, GREEN, lw=0.9, arrow=True, z=3)
        elif ka == "ctx" and kb == "ans":
            line(a, b, FAINT, lw=0.5, z=0)
        elif kb == "ans" and ka in ("row", "fac"):
            # the rows' relation and the question row's panels at V feed the answer at V: these run straight down
            # the value's guide line and would cross other panels' lanes, so they are left to the guide (legend)
            continue
        elif ka == "st" and kb == "st":
            line(a, b, ORANGE, lw=1.4, arrow=True, z=4)
        elif ka == "st" and kb in ("ck", "ans"):
            line(a, b, ORANGE, lw=1.0, arrow=True, z=4, ls=(0, (3, 2)))
        elif kb == "dist":
            line(a, b, FAINT, lw=0.4, z=0)
    for a, b in msgs:
        d = abs(lane[a[1]] - lane[b[1]])
        line(a, b, BLUE, lw=0.8, alpha=0.85, rad=0.55 if d > 1.5 else 0.35, z=2)

    for n in nodes:
        x, yy = pos(n)
        kind = n[0]
        if kind == "fac":
            mine = own.get(n[1]) == n[2]
            ax.add_patch(Circle((x, yy), 0.17 if mine else 0.12, facecolor=INK if mine else "white",
                                edgecolor=INK if mine else INK2, lw=0.8, zorder=5))
        elif kind == "row":
            ax.add_patch(Circle((x, yy), 0.12, facecolor=GREEN, edgecolor="white", lw=0.5, zorder=5))
        elif kind == "st":
            ax.add_patch(Polygon([(x, yy + 0.16), (x + 0.14, yy), (x, yy - 0.16), (x - 0.14, yy)],
                                 facecolor=ORANGE, edgecolor="white", lw=0.5, zorder=6))
        elif kind == "ans":
            ax.add_patch(Circle((x, yy), 0.13, facecolor="white", edgecolor=ORANGE, lw=1.0, zorder=5))
        else:
            s = 0.2
            ax.add_patch(Rectangle((x - s, yy - s), 2 * s, 2 * s, facecolor=GREEN if kind != "ck" else ORANGE,
                                   edgecolor="white", lw=0.5, zorder=5))
            lab = {"rel": f"rel({n[1] if len(n) > 1 else ''})", "ck": f"ck({n[1] if len(n) > 1 else ''})",
                   "ctx": "ctx", "dist": "softmax\nover values"}[kind]
            ax.text(x + 0.3, yy, lab, ha="left", va="center", fontsize=6.5, color=INK2)

    # the true answer, marked under its value
    ax.add_patch(Circle((X(answer), lane["ans"]), 0.24, facecolor="none", edgecolor=ORANGE, lw=1.4, zorder=6))
    ax.text(X(answer), lane["ans"] - 0.38, f"answer {answer}", ha="center", va="top", fontsize=7, color=ORANGE)
    return lane, own


def draw():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    os.chdir(REPO)
    sys.path.insert(0, os.path.join(REPO, "analysis"))
    import thesis_figures as TF                          # RAVEN's panels, drawn from the XML as in the thesis figures
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42})
    os.makedirs(FIGDIR, exist_ok=True)

    def inch_axes(fig, x, y, w, h):
        """Axes whose data coordinates are inches, placed at (x, y) inches from the figure's lower left corner."""
        W, H = fig.get_size_inches()
        a = fig.add_axes([x / W, y / H, w / W, h / H])
        a.set_xlim(0, w)
        a.set_ylim(0, h)
        a.set_aspect("equal")
        a.axis("off")
        return a

    def graph_axes(fig, bottom, top):
        W, H = fig.get_size_inches()
        return fig.add_axes([0.01, bottom / H, 0.98, (top - bottom) / H])

    def finish(ax, lane, xmax):
        ax.set_xlim(-4.2, xmax)
        ax.set_ylim(lane["ans"] - 1.0, lane["p0"] + 2.6)
        ax.set_aspect("equal")
        ax.axis("off")

    def labels(ax, lane, own, x):
        for p in range(8):
            r, c = divmod(p, 3)
            ax.text(x, lane[f"p{p}"], f"panel ({r + 1},{c + 1})   {ATTR} {own[f'p{p}']}", ha="right",
                    va="center", fontsize=7, color=INK2)
        for rw, name in (("r1", "row 1"), ("r2", "row 2")):
            ax.text(x, lane[rw], f"{name}, at each value", ha="right", va="center", fontsize=7, color=GREEN)
        ax.text(x, lane["ans"], "answer, at each value", ha="right", va="center", fontsize=7, color=ORANGE)

    def legend(fig, extra, width):
        import textwrap
        text = ("Top: the puzzle, the answer in a heavy frame. Below: the network the model grounds for it, for "
                "size. Black dot: the panel's own value. White dots: the panel's facets at the values the kernel "
                "reaches (offsets −2 to 2), one dot per value for all layers. Purple: the kernel. Blue: messages "
                "between the columns of a row, only at the same value, one weight set per pair of column roles "
                "(first, middle, last). Green dots: the row relation at each value; green squares: pooled over the "
                "values (rel, ctx). Orange diamonds and arrows: the row's state walking along plus (a step adds the "
                "next panel's value or takes it away); only the states that reach a check or the answer are in the "
                "network. ck: the state before a complete row's last panel, read at that panel's value. The answer "
                "at each value reads, at the same value, the question row's panels and both rows' green dots (along "
                "the grey value lines, not drawn), and ctx (the faint fan). " + extra)
        fig.text(0.02, 0.008, "\n".join(textwrap.wrap(text, width)), ha="left", va="bottom", fontsize=6.8,
                 color=INK2)

    def arithmetic_line(rows):
        """I-RAVEN-X Arithmetic, written out: the first or the last panel is the sum of the others."""
        if all(r[0] == sum(r[1:]) for r in rows[:2]):
            return ", ".join(f"{r[0]} = {' + '.join(map(str, r[1:]))}" for r in rows[:2]) + \
                f", {rows[2][0]} = {rows[2][1]} + ?"
        return ", ".join(f"{' + '.join(map(str, r[:-1]))} = {r[-1]}" for r in rows[:2]) + \
            f", {' + '.join(map(str, rows[2]))} = ?"

    def draw_values(ax, d, h):
        """I-RAVEN-X has no images: its puzzles are values. The context as a 3x3 grid of cells (type, size,
        colour), the drawn attribute in orange, and the eight candidates."""
        P, answer, rules = d["panels"], d["answer"], d["rules"]["k0"]
        cw, ch, cg, rg, lh = 0.5, 0.48, 0.04, 0.07, 0.13
        x0, top = 0.95, h - 0.3
        attrs = ("type", "size", "color")
        name = lambda a: {"color": "colour"}.get(a, a)

        def cell(x, y, o, heavy=False):
            ax.add_patch(Rectangle((x, y), cw, ch, fill=False, ec=INK, lw=2.0 if heavy else 0.6))
            if o is None:
                ax.text(x + cw / 2, y + ch / 2, "?", ha="center", va="center", fontsize=13, color=INK2)
                return
            for j, a in enumerate(attrs):
                hi = a == ATTR
                ax.text(x + cw / 2, y + ch - 0.1 - j * lh, str(o[a]), ha="center", va="center", fontsize=7,
                        color=ORANGE if hi else INK, fontweight="bold" if hi else "normal")

        ax.text(x0 + 1.5 * cw + cg, h - 0.04, "context", ha="center", va="top", fontsize=7.5, color=INK2)
        for r in range(3):
            y = top - (r + 1) * ch - r * rg
            ax.text(0.05, y + ch / 2, f"row {r + 1}", ha="left", va="center", fontsize=7.5)
            for j, a in enumerate(attrs):
                ax.text(x0 - 0.05, y + ch - 0.1 - j * lh, name(a), ha="right", va="center", fontsize=6,
                        color=ORANGE if a == ATTR else INK2)
            for c in range(3):
                i = 3 * r + c
                cell(x0 + c * (cw + cg), y, P[i][0] if i < 8 else None)
        cx0 = x0 + 3 * (cw + cg) + 0.55
        yc = top - 2 * ch - rg
        ax.text(cx0 + 4 * (cw + cg) - cg / 2, h - 0.04, "candidates", ha="center", va="top", fontsize=7.5,
                color=INK2)
        for k in range(8):
            x = cx0 + k * (cw + cg)
            cell(x, yc, P[8 + k][0], heavy=(k == answer))
            ax.text(x + cw / 2, yc - 0.03, f"{k + 1}" + (" answer" if k == answer else ""), ha="center", va="top",
                    fontsize=6.5, color=INK if k == answer else INK2, fontweight="bold" if k == answer else "normal")
        rl = "; ".join(f"{name(a)}: {rules[a.capitalize()].replace('_', ' ')}" for a in attrs)
        sizes = [[P[i][0][ATTR] for i in range(3 * r, min(3 * r + 3, 8))] for r in range(3)]
        ax.text(cx0, yc - 0.3, f"Rules: {rl}.\nSize, row by row: {arithmetic_line(sizes)}", ha="left", va="top",
                fontsize=7, color=INK2, linespacing=1.5)

    # I-RAVEN-X
    d = json.load(open(os.path.join(OUTDIR, "iravenx.json")))
    W, H, strip, foot = 8.2, 9.2, 2.0, 0.95
    fig = plt.figure(figsize=(W, H))
    draw_values(inch_axes(fig, 0.0, H - strip - 0.05, W, strip), d, strip)
    ax = graph_axes(fig, foot, H - strip - 0.1)
    rule = d["rules"]["k0"][ATTR.capitalize()]
    lane, own = draw_component(ax, d["graphs"]["k0"], "k0", 0.0, d["panels"], d["maxval"],
                               d["panels"][8 + d["answer"]][0][ATTR],
                               f"I-RAVEN-X, rows of three, values 0–10 (training puzzle {PUZZLE_X}): {ATTR}, "
                               f"{rule}, c1 = c2 + c3")
    labels(ax, lane, own, -0.6)
    finish(ax, lane, d["maxval"] + 4.6)
    legend(fig, "Type and colour have their own copies of this graph, with the same weights. I-RAVEN-X has no "
                "images: a puzzle is its values.", 150)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGDIR, f"facet_axis_iravenx.{ext}"), dpi=200, facecolor="white")
    plt.close(fig)

    # I-RAVEN left-right: two networks, one per component of the answer
    d = json.load(open(os.path.join(OUTDIR, "lr.json")))
    cfg, idx, split = LR
    panels, rules, answer = TF.read_iraven(cfg, idx, split)
    assert answer == d["answer"]
    W, H, strip, foot = 14.5, 9.4, 2.7, 0.72
    fig = plt.figure(figsize=(W, H))
    pz = inch_axes(fig, 0.0, H - strip - 0.05, W, strip)
    s, gap, mx0 = 0.74, 0.05, 1.3
    pz.text(mx0 + 1.5 * s + gap, strip - 0.02, "context", ha="center", va="top", fontsize=7.5, color=INK2)
    TF.draw_matrix(pz, panels, cfg, mx0, strip - 0.24, s, gap)
    cs, cgap = 0.62, 0.1
    cx0 = mx0 + 3 * s + 2 * gap + 0.8
    pz.text(cx0 + 2 * cs + 1.5 * cgap, strip - 0.02, "candidates", ha="center", va="top", fontsize=7.5, color=INK2)
    TF.draw_candidates(pz, panels, cfg, answer, cx0, strip - 0.3, cs, cgap)
    rx = cx0 + 4 * (cs + cgap) + 0.7
    by = lambda c: ", ".join(f"{TF.ATTR_NAMES[a]} {TF.RULE_NAMES.get(n, n)}" for n, a in rules[c])
    comp = lambda c: [[o for o in p if o["comp"] == c] for p in panels]
    row_text = lambda c: " / ".join(", ".join(str(comp(c)[i][0][ATTR]) for i in range(3 * r, min(3 * r + 3, 8)))
                                    + (", ?" if r == 2 else "") for r in range(3))
    pz.text(rx, strip - 0.3, "Rules along the rows, one set per component:\n"
                             f"left: {by(0)}\nright: {by(1)}\n\n"
                             f"Drawn below: size. Left, row by row: {row_text(0)}.\n"
                             f"Right, row by row: {row_text(1)}.", ha="left", va="top", fontsize=7.5, color=INK2,
            linespacing=1.6)
    ax = graph_axes(fig, foot, H - strip - 0.1)
    side = {"k0": ("left", 14), "k1": ("right", 15)}
    x0 = 0.0
    for k in ("k0", "k1"):
        name, slot = side[k]
        comp_k = [[o for o in p if o["pos"] == slot] for p in d["panels"]]
        ans = comp_k[8 + d["answer"]][0][ATTR]
        rule = d["rules"][k][ATTR.capitalize()].replace("_", " ")
        lane, own = draw_component(ax, d["graphs"][k], k, x0, comp_k, d["maxval"], ans,
                                   f"{name} component, one network: {ATTR}, {rule}")
        labels(ax, lane, own, x0 - 0.6)
        x0 += d["maxval"] + 4.6 + 4.4
    finish(ax, lane, x0 - 4.4)
    legend(fig, f"I-RAVEN left-right, training puzzle {LR[1]}; values 0–9 (size uses 0–5). The model was never "
                "trained on I-RAVEN: the template is the same. The two components are two networks with the same "
                "weights; nothing joins them.", 260)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGDIR, f"facet_axis_lr.{ext}"), dpi=200, facecolor="white")
    plt.close(fig)
    print(f"wrote {FIGDIR}/facet_axis_iravenx and facet_axis_lr (.pdf, .png)")


if __name__ == "__main__":
    {"ground": ground, "draw": draw}[sys.argv[1]]()
