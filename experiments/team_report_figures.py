"""Draw the charts in docs/RESEARCH_STATUS.md and the README. No GPU, about 5 seconds.

  python -m experiments.team_report_figures

Search scores and times are computed from the stored records. The raw GPU records behind the other charts are not
in Git, so those numbers are typed in below, each with the section it comes from.

One color meaning in every chart: blue is what we pursue or use by default, orange uses Bigger Bird v3's sparse
attention, gray is everything else.
"""

import gzip
import json
from collections import defaultdict
from math import floor, log10
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as Shape

from experiments.search.score_archive import load

OUT = Path(__file__).resolve().parents[1] / "docs/figures/report"
BOOK = Path(__file__).parent / "prefill/results/g4_babilong_128k_scores.json"
LOOP = Path(__file__).parent / "search/results/reason_pilot.json.gz"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8c8c8c"
INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
INSTALLED = {f.name for f in fontManager.ttflist}
plt.rcParams["font.family"] = [f for f in ("Arial", "Liberation Sans", "DejaVu Sans") if f in INSTALLED]

# One name per method, the same as in the report.
MAIN, ONE, CHECK = "Search + Re-read", "Search + Re-read, no second search", "Embedding search + check"
ONLY, BIRD, FULL = "Search only, no re-read", "Bigger Bird v3", "Full attention"

# docs/BUDGET_RD.md C.3 (niah_multikey_1). Mean seconds to read the prompt, one B200, same prompts for both.
LENGTHS = [130_886, 261_653, 523_538, 989_581, 2_019_503, 4_038_617]
READ_FULL = [5.95, 18.10, 65.65, 228.95, 931.54, 3630.36]
READ_BIRD = [4.15, 7.85, 15.65, 30.71, 60.40, 122.5]
# Right answers for full attention, Bigger Bird v3 alone and Bigger Bird v3 + Re-read, on the same prompts.
# One needle: experiments/prefill/RESULTS.md. Real questions: experiments/exp_20_sota_long_context/RESULTS.md (47.4% and
# 46.4% of 481). LongMemEval, BABILong and four needles: docs/BUDGET_RD.md H.2, G.2 + G.4, C.3 + G.3.
SPARSE = [
    (("One needle", "128K tokens"), 30, (28, 30, None)),
    (("Real questions", "up to 120K tokens"), 481, (228, 223, None)),
    (("LongMemEval", "115K tokens"), 90, (44, 44, 53)),
    (("BABILong", "128K tokens"), 160, (58, 41, 77)),
    (("Four needles", "1M tokens"), 8, (8, 7, None)),
    (("Four needles", "4M tokens"), 16, (3, 9, 16)),
]
# docs/BUDGET_RD.md F.2 and F.3. Full attention, the same eight prompts of about 1M tokens. Right answers of 8.
DILUTION = [
    ("Changed for every token", [
        ("Nothing changed", 8, ""), ("Distances × 4", 8, "Distance alone does no harm"), ("Filler × 2", 8, ""),
        ("Filler × 4", 7, ""), ("Filler × 8", 1, "Enough filler breaks full attention"),
        ("Filler × 4 and distances × 4", 5, "Both together do more damage")]),
    ("Changed for one group of tokens", [
        ("Filler × 8, only for the question's tokens", 7, "Reading the question is not the problem"),
        ("Filler × 8, only for the document's tokens", 0, "The damage is done reading the document")]),
]
# experiments/DECODE_SPEED_SUMMARY.md, "All arms". ms per generated token, one H100, the same 14 prompts per length.
DECODE = [
    ("Plain decoding, one token per pass", (6.76, 11.85, 18.67), GRAY),
    ("Speculative, model drafts for itself", (4.96, 6.88, 9.58), GRAY),
    ("Speculative, trained drafter only", (2.89, 5.10, 8.64), GRAY),
    ("Speculative, drafter + suffix lookup", (2.69, 4.74, 8.43), BLUE),
]


def canvas(h, w=900, pad=18):
    """One axes over the whole figure, in CSS pixels from the top left, inside a margin. Saved at twice that size."""
    fig = plt.figure(figsize=((w + 2 * pad) / 96, (h + 2 * pad) / 96), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(-pad, w + pad), ylim=(h + pad, -pad))
    ax.axis("off")
    return fig, ax


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=192, metadata={"Software": None})
    plt.close(fig)


def text(ax, x, y, s, size=13, color=INK, bold=False, ha="left", va="center"):
    return ax.text(x, y, s, fontsize=size * 0.75, color=color, weight="bold" if bold else "normal", ha=ha, va=va,
                   linespacing=1.35)


def bar(ax, x, y, w, color, h=18):
    """A bar centered on y: square at the baseline, rounded at the data end."""
    r, k = min(4, w), 0.45
    top, low, end = y - h / 2, y + h / 2, x + w
    pts = [(x, top), (end - r, top), (end - r * k, top), (end, top + r * k), (end, top + r), (end, low - r),
           (end, low - r * k), (end - r * k, low), (end - r, low), (x, low), (x, top)]
    M, L, C = Shape.MOVETO, Shape.LINETO, Shape.CURVE4
    ax.add_patch(PathPatch(Shape(pts, [M, L, C, C, C, L, C, C, C, L, Shape.CLOSEPOLY]), fc=color, lw=0))


def baseline(ax, x, top, low):
    ax.plot([x, x], [top, low], color=AXIS, lw=0.75, solid_capstyle="butt")


def legend(ax, x, y, items):
    for color, label in items:
        ax.add_patch(FancyBboxPatch((x + 1.5, y - 4.5), 9, 9, boxstyle="round,pad=0,rounding_size=2", fc=color, lw=0))
        t = text(ax, x + 17, y, label, 12.5, SOFT)
        ax.figure.canvas.draw()
        x = ax.transData.inverted().transform(t.get_window_extent())[1][0] + 22


def fixed(v, digits=1):
    """Round half up, so 27.5 and 32.5 are treated alike."""
    return f"{floor(v * 10 ** digits + 0.5 + 1e-9) / 10 ** digits:,.{digits}f}"


# ---- stored search records -------------------------------------------------------------------------------------------

def merged(*runs):
    """{prompt: {method: record}} over several runs of the same prompts."""
    scores, out = load(), defaultdict(dict)
    for run in runs:
        for r in scores[run]:
            for arm, rec in r["arms"].items():
                out[r["name"].replace("4194304_", "")].setdefault(arm, {**rec, "task": r["task"]})
    return out


def result(prompts, arm):
    """(score out of 100 with tasks weighted equally, mean seconds, prompts)."""
    by = defaultdict(list)
    for p in prompts:
        by[p[arm]["task"]].append(p[arm]["score"])
    seconds = [p[arm]["seconds"] for p in prompts if p[arm].get("seconds") is not None]
    return 100 * mean(map(mean, by.values())), mean(seconds) if seconds else None, len(prompts)


def shared(prompts, arms):
    return [p for p in prompts.values() if all(a in p for a in arms)]


# ---- charts ----------------------------------------------------------------------------------------------------------

def scaling():
    search = [(131_072, "f_bl128"), (1_048_576, "f_bl1m"), (4_194_304, "f_bl4m")]
    search = [(n, result(list(merged(run).values()), "prf16k_u2k")[1]) for n, run in search]
    fig, ax = canvas(392)
    text(ax, 0, 8, "Time per prompt as the prompt gets longer", 15, bold=True)
    text(ax, 0, 30, "One B200 GPU, the same 8B model. Both axes are logarithmic.", 12.5, SOFT)
    x0, x1, y0, y1 = 52, 646, 362, 58

    def at(n, s):
        a, b = log10(120_000), log10(4_300_000)
        c, d = log10(0.6), log10(5_000)
        return x0 + (log10(n) - a) / (b - a) * (x1 - x0), y0 - (log10(s) - c) / (d - c) * (y0 - y1)

    for s, label in [(1, "1 s"), (10, "10 s"), (60, "1 min"), (600, "10 min"), (3600, "1 hour")]:
        y = at(1e6, s)[1]
        ax.plot([x0, x1], [y, y], color=GRID, lw=0.75)
        text(ax, x0 - 10, y, label, 12.5, SOFT, ha="right")
    ax.plot([x0, x1], [y0, y0], color=AXIS, lw=0.75)
    for n, label in zip(LENGTHS, ["128K", "256K", "512K", "1M", "2M", "4M tokens"]):
        text(ax, at(n, 1)[0], y0 + 18, label, 12.5, SOFT, ha="center")

    def growth(points):
        """Time factor per doubling of the prompt, from 1M to 4M tokens."""
        (n1, s1), (n4, s4) = [p for p in points if p[0] > 9e5][0], points[-1]
        return 2 ** (log10(s4 / s1) / log10(n4 / n1))

    lines = [(FULL, GRAY, list(zip(LENGTHS, READ_FULL)), "reads the prompt in 3,630 s"),
             (BIRD, ORANGE, list(zip(LENGTHS, READ_BIRD)), "reads the prompt in 123 s"),
             (MAIN, BLUE, search, f"searches, reads, answers in {search[-1][1]:.1f} s")]
    for name, color, points, note in lines:
        xy = [at(*p) for p in points]
        ax.plot(*zip(*xy), color=color, lw=1.5, solid_joinstyle="round", zorder=3)
        for x, y in xy:
            ax.add_patch(Circle((x, y), 6.5, fc="white", lw=0, zorder=4))
            ax.add_patch(Circle((x, y), 4.5, fc=color, lw=0, zorder=5))
        x, y = xy[-1]
        text(ax, x1 + 16, y - 17, name, 13.5, bold=True)
        text(ax, x1 + 16, y + 1, note, 12.5, SOFT)
        text(ax, x1 + 16, y + 18, f"{growth(points):.1f}× the time per doubling", 12.5, SOFT)
    save(fig, "scaling")


def pipeline():
    # Mean seconds on the 104 RULER prompts at 4M: experiments/dual_memory/results/stage_u_20261230, arm "r".
    cards = [
        ("1  Index", "all 4M tokens", "#f3f3f3",
         "BM25 over sentences, plus\nembeddings of 64-token\nchunks. Does not depend\non the question."),
        ("2  Search twice", "picks 16,384", "#f3f3f3",
         "First with the question,\nthen with 5 new words taken\nfrom the best hits.\n"),
        ("3  First read", "keeps 2,048", "#e4effb",
         "The 8B model reads the\n16,384 tokens. Its own\nattention then ranks the\n64-token chunks."),
        ("4  Second read", "answers", "#e4effb",
         "The 8B model reads only\nthe 2,048 kept tokens and\nwrites the answer.\n"),
    ]
    fig, ax = canvas(244)
    w, gap, h = 201, 32, 172
    for i, (step, big, tint, body) in enumerate(cards):
        x = i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 0), w, h, boxstyle="round,pad=0,rounding_size=8", fc=tint, lw=0))
        text(ax, x + 16, 24, step, 13.5, SOFT)
        text(ax, x + 16, 54, big, 20, bold=True)
        text(ax, x + 16, 79, body, 13, va="top")
        if i:
            ax.add_patch(FancyArrowPatch((x - gap + 6, h / 2), (x - 6, h / 2), arrowstyle="-|>", mutation_scale=9,
                                         lw=1.1, color=SOFT, shrinkA=0, shrinkB=0))
    for x, end, seconds in ((0, 2 * w + gap, "8.8 s to build and search the index"),
                            (2 * (w + gap), 3 * w + 2 * gap, "0.3 s"), (3 * (w + gap), 4 * w + 3 * gap, "0.3 s")):
        ax.plot([x, end], [h + 12, h + 12], color=AXIS, lw=0.75)
        text(ax, (x + end) / 2, h + 28, seconds, 13.5, bold=True, ha="center")
    text(ax, 0, 236, "Gray: search only. Blue: the 8B model reads, with full attention. "
         "Times: mean of 104 prompts of 4M tokens, one B200.", 12.5, SOFT)
    save(fig, "search_reread")


def pattern():
    fig, ax = canvas(294)
    size, top = 212, 30

    def frame(x, title, note):
        text(ax, x, 8, title, 15, bold=True)
        ax.add_patch(Rectangle((x, top), size, size, fc="#f5f5f5", lw=0))
        text(ax, x, top + size + 18, note, 13)

    frame(0, FULL, "At 4M tokens: 2.0 million comparisons per token")
    ax.add_patch(Polygon([(0, top), (0, top + size), (size, top + size)], fc=GRAY, lw=0))
    x, low = 330, top + size
    frame(x, f"{BIRD} (sparse attention)", "At any length: 16,960 comparisons per token")
    band, tail, edge, thin = 26, 10, 6, 3
    ax.add_patch(Polygon([(x, top), (x, top + band), (x + size - band, low), (x + size, low)], fc=ORANGE, lw=0))
    ax.add_patch(Polygon([(x, top), (x, low), (x + edge, low), (x + edge, top + edge)], fc=ORANGE, lw=0))
    ax.add_patch(Polygon([(x, low), (x, low - tail), (x + size - tail, low - tail), (x + size, low)], fc=ORANGE, lw=0))
    for c in (31, 58, 82, 116, 141):
        ax.add_patch(Rectangle((x + c, top + c + thin), thin, size - c - thin, fc=ORANGE, lw=0))
    key = [((x + edge / 2, top + 118), "The first 64 tokens"),
           ((x + 92, top + 92 + band / 2), "The previous 16,384 tokens"),
           ((x + 82 + thin / 2, top + 156), "512 positions the question attends to most"),
           ((x + 132, low - tail / 2), "The last 256 tokens attend to everything")]
    for k, ((a, b), label) in enumerate(key):
        for u, v in ((a, b), (x + size + 34, top + 52 + 36 * k)):
            ax.add_patch(Circle((u, v), 9.5, fc="white", ec=INK, lw=0.8, zorder=5))
            text(ax, u, v + 0.5, str(k + 1), 12, bold=True, ha="center").set_zorder(6)
        text(ax, x + size + 52, top + 52 + 36 * k, label, 13)
    text(ax, x + size + 24, top + 16, "What each token attends to", 13, SOFT)
    text(ax, 0, 286, "Each row is a token, each column an earlier token it can attend to. Not to scale.", 12.5, SOFT)
    save(fig, "attention_pattern")


def grid(name, colors, columns, rows, note, left, step, full, most=100, digits=1):
    """Small bar charts side by side. columns: heading lines of each. rows: (label, color, one value or None each)."""
    top = 36 + 18 * len(columns[0])
    fig, ax = canvas(top + 34 * len(rows) + 26)
    legend(ax, 0, 6, colors)
    for j, heading in enumerate(columns):
        x = left + j * step
        for i, line in enumerate(heading):
            text(ax, x, 38 + 18 * i, line, 12.5 if i else 13.5, SOFT if i else INK, bold=not i)
        for i, (label, color, values) in enumerate(rows):
            y, v = top + 16 + 34 * i, values[j]
            if not j:
                text(ax, left - 14, y, label, 13, ha="right", bold=color == BLUE)
            if v is None:
                text(ax, x + 6, y, "not run", 12.5, SOFT)
            else:
                bar(ax, x, y, full * v / most, color)
                text(ax, x + full * v / most + 6, y, fixed(v, digits), 13, bold=color == BLUE)
        baseline(ax, x, top, top + 34 * len(rows) - 2)
    text(ax, left, top + 34 * len(rows) + 14, note, 12.5, SOFT)
    save(fig, name)


def sparse():
    # The stored answers must agree with the totals above. G.2's 78 BABILong prompts are only in the log: 25, 18, 40.
    arms, lme, book = ("dense", "fixed", "z16k_2k"), load()["f_lme"], json.loads(BOOK.read_text())["rows"]
    assert SPARSE[2][1:] == (len(lme), tuple(sum(r["arms"][a]["score"] for r in lme) for a in arms))
    assert SPARSE[3][1:] == (78 + len(book), tuple(k + sum(r[a] for r in book) for a, k in zip(arms, (25, 18, 40))))
    labels = [(FULL, GRAY), (f"{BIRD} alone", ORANGE), (f"{BIRD} + Re-read", ORANGE)]
    rows = [(label, color, [None if right[i] is None else 100 * right[i] / n for _, n, right in SPARSE])
            for i, (label, color) in enumerate(labels)]
    grid("sparse_vs_full", [(ORANGE, "Uses Bigger Bird v3"), (GRAY, "Baseline")],
         [(*heading, f"{n} prompts") for heading, n, _ in SPARSE], rows, "Percent of prompts answered right",
         186, 121, 58)


def accuracy():
    tests = [("BABILong", "128K tokens", "f_bl128"), ("BABILong", "1M tokens", "f_bl1m"),
             ("BABILong", "4M tokens", "f_bl4m"), ("LongMemEval", "115K tokens", "f_lme"),
             ("RULER", "4M tokens", "f_ruler4m")]
    arms = [(MAIN, "prf16k_u2k", BLUE), (ONE, "ke16k_u2k", GRAY), (ONLY, "ke2k", GRAY), (CHECK, "ec2k", GRAY),
            (FULL, "dense", GRAY)]
    prompts = [list(merged(run).values()) for *_, run in tests]

    def score(ps, test, arm):
        if not all(arm in p for p in ps):
            return None
        # LongMemEval is a plain share of its 90 questions. The others weight their tasks equally.
        return 100 * mean(p[arm]["score"] for p in ps) if test == "LongMemEval" else result(ps, arm)[0]

    rows = [(label, color, [score(ps, t[0], arm) for ps, t in zip(prompts, tests)]) for label, arm, color in arms]
    grid("accuracy", [(BLUE, "Main method"), (GRAY, "Baselines and variants")],
         [(name, length, f"{len(ps)} prompts") for ps, (name, length, _) in zip(prompts, tests)], rows,
         "Score out of 100", 242, 134, 78)


def loop():
    with gzip.open(LOOP, "rt") as f:
        rows = json.load(f)["rows"]
    tests = [("BABILong", "128K tokens", "babilong", 131072), ("BABILong", "1M tokens", "babilong", 1048576),
             ("RULER", "1M tokens", "ruler", None), ("LongBench v2", "up to 3.3M tokens", "lbv2", None), ("All", "", None, None)]
    groups = [[r for r in rows if kind in (None, r["kind"]) and where in (None, r["where"])] for *_, kind, where in tests]
    seconds = {a: mean(r["arms"][a]["seconds"] for r in rows) for a in ("main", "loop1", "loop2")}
    names = [(MAIN, "main", BLUE), ("One round of the loop", "loop1", GRAY), ("Two rounds of the loop", "loop2", GRAY)]
    grid("loop_pilot", [(BLUE, "Main method"), (GRAY, "With the loop")],
         [(name, length, f"{len(g)} questions") for (name, length, *_), g in zip(tests, groups)],
         [(f"{label}, {fixed(seconds[a])} s", color, [100 * mean(r["arms"][a]["score"] for r in g) for g in groups])
          for label, a, color in names], "Score out of 100. Seconds are the mean per question", 232, 134, 78)


def tradeoff():
    ruler = merged("f_ruler4m", "i_ruler4m")
    arms = ["prf16k_u2k", "ke16k_u2k", "ec2k", "c2k_s", "z16k_2k", "fixed"]
    ruler = shared(ruler, arms)
    book = shared(merged("f_bl1m", "f_ezoom1m", "gem_bl1m"), ["prf16k_u2k", "ke16k_u2k", "ec2k", "e_u2k", "gem2k_f"])
    names = {"prf16k_u2k": (MAIN, BLUE), "ke16k_u2k": (ONE, GRAY), "ec2k": (CHECK, GRAY),
             "c2k_s": (f"{BIRD} + check", ORANGE), "z16k_2k": (f"{BIRD} + Re-read", ORANGE),
             "fixed": (f"{BIRD} alone", ORANGE), "e_u2k": (f"Embedding cut + {BIRD} + Re-read", ORANGE),
             "gem2k_f": ("GemFilter (published), best setting", GRAY)}
    blocks = [("BABILong, 1M tokens", "facts spread through books, 40 prompts", book,
               ["prf16k_u2k", "e_u2k", "ke16k_u2k", "ec2k", "gem2k_f"], "229 just to read"),
              ("RULER, 4M tokens", "12 of its 13 tasks, 24 prompts", ruler, arms, "3,630 just to read")]
    fig, ax = canvas(560)
    legend(ax, 0, 6, [(BLUE, "Main method"), (ORANGE, "Uses Bigger Bird v3"), (GRAY, "Baselines and variants")])
    left, mid, full = 292, 600, 220
    y = 44
    for title, note, prompts, chosen, alone in blocks:
        text(ax, 0, y, title, 14, bold=True)
        text(ax, 0, y + 19, note, 12.5, SOFT)
        text(ax, left, y + 19, "Score out of 100", 12.5, SOFT)
        text(ax, mid, y + 19, "Seconds per question", 12.5, SOFT)
        y += 50
        start = y - 16
        rows = sorted(((result(prompts, a), a) for a in chosen), key=lambda r: (-round(r[0][0], 1), r[0][1]))
        for (score, seconds, _), arm in rows:
            label, color = names[arm]
            text(ax, left - 14, y, label, 13, ha="right", bold=arm == "prf16k_u2k")
            for x, v, most in ((left, score, 100), (mid, seconds, 130)):
                bar(ax, x, y, full * v / most, color)
                text(ax, x + full * v / most + 6, y, fixed(v), 13, bold=arm == "prf16k_u2k")
            y += 31
        text(ax, left - 14, y, FULL, 13, ha="right")
        text(ax, left + 6, y, "not run", 12.5, SOFT)
        text(ax, mid + 6, y, alone, 12.5, SOFT)
        for x in (left, mid):
            baseline(ax, x, start, y + 14)
        y += 56
    save(fig, "accuracy_and_time")
    return {"book": len(book), "ruler": len(ruler), "tasks": len({p["fixed"]["task"] for p in ruler})}


def dilution():
    fig, ax = canvas(318)
    text(ax, 0, 8, "Full attention, the same eight 1M-token prompts", 15, bold=True)
    for k, (fc, label) in enumerate([(GRAY, "right"), ("white", "wrong")]):
        ax.add_patch(Circle((400 + 72 * k, 8), 5.5, fc=fc, ec=GRAY, lw=1.1))
        text(ax, 411 + 72 * k, 8, label, 12.5, SOFT)
    y = 42
    for group, rows in DILUTION:
        text(ax, 0, y, group, 12.5, SOFT)
        y += 27
        for label, right, note in rows:
            text(ax, 0, y, label, 13.5)
            for k in range(8):
                ax.add_patch(Circle((322 + 25 * k, y), 7.5, fc=GRAY if k < right else "white", ec=GRAY, lw=1.1))
            text(ax, 530, y, f"{right} of 8", 13.5, bold=True)
            text(ax, 592, y, note, 13, SOFT)
            y += 27
        y += 12
    save(fig, "attention_dilution")


def decoding():
    grid("decoding", [(BLUE, "Our default"), (GRAY, "Baselines and variants")],
         [(f"{length} tokens in the prompt",) for length in ("128K", "512K", "1M")],
         [(label, color, ms) for label, ms, color in DECODE], "Milliseconds per generated token",
         288, 208, 146, 18.67, 2)


if __name__ == "__main__":
    for chart in (scaling, pipeline, pattern, sparse, accuracy, loop, tradeoff, dilution, decoding):
        print(chart.__name__, chart() or "")
    print("wrote", OUT)
