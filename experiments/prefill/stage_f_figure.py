"""Stage F figure: what breaks dense retrieval at extreme length (PNG).

  python -m experiments.prefill.stage_f_figure <results dir> <out.png>

The 8 F.1-F.3 multikey prompts (~1M tokens, tags rope1_* / rope2_* / rope3_*), dense attention under each
manipulation. Left: the gold value's log-probability at the value position (teacher forced), one dot per prompt,
filled when the value is right; the line marks the median, k/8 counts the right answers. Right: attention mass on the
gold needle from the row that predicts the value (mean over heads and layers 16-31), one dot per prompt.
"""
import json
import sys
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
RIGHT, WRONG = "#3d3d3d", "#f47230"
GROUPS = [
    ("1M prompt as is", [("dense", "dense attention")]),
    ("4M-scale positions", [("dense_s2", "distances x2"), ("dense_s4", "distances x4")]),
    ("4M-scale filler mass", [("dense_dil2", "far filler x2"), ("dense_dil4", "far filler x4"),
                              ("dense_dil8", "far filler x8")]),
    ("Both, as in a real 4M prompt", [("dense_s4_dil4", "distances x4 + filler x4")]),
    ("Where x8 filler does the damage", [("dense_dil8_ctx", "context rows only"),
                                         ("dense_dil8_q", "question rows only")]),
]


def load(d):
    rows = {}
    for prefix in ("rope1_", "rope2_", "rope3_"):
        for f in sorted(Path(d).glob(f"{prefix}*.json")):
            for r in json.loads(f.read_text())["rows"]:
                if r.get("needles"):
                    rows.setdefault(r["idx"], {"needles": r["needles"], "results": {}})["results"].update(r["results"])
    return [rows[i] for i in sorted(rows)]


def series(rows, arm):
    out = []
    for r in rows:
        f = r["results"][arm]["forced"]
        qi = next(j for j, nd in enumerate(r["needles"]) if nd["query"])
        out.append((f["gold_value_logp"], bool(f["value_correct"]), mean(x[qi] for x in f["probe"][16:])))
    return out


def main():
    rows = load(sys.argv[1])
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.6, 6.4), dpi=200, facecolor=SURFACE, sharey=True,
                                 gridspec_kw={"width_ratios": [1.55, 1], "wspace": 0.08})
    fig.subplots_adjust(left=0.27, right=0.975, top=0.82, bottom=0.15)
    fig.text(0.02, 0.955, "Dense attention fails when the context is diluted, not when positions are stretched",
             fontsize=12.5, color=INK, fontweight="bold")
    fig.text(0.02, 0.918, "UltraLong-4M, dense, 8 multi-needle prompts of ~1M tokens. Far filler x D = every key >16K "
             "back (not sink or needle) weighted D x,", fontsize=8.3, color=INK2)
    fig.text(0.02, 0.893, "exactly as D copies of it: the filler mass of a D x longer prompt. Distances x S = 4M-scale "
             "RoPE positions on the same tokens.", fontsize=8.3, color=INK2)
    y, ticks, labels, heads = 0.0, [], [], []
    for gname, arms in GROUPS:
        heads.append((y, gname))
        y -= 0.75
        for arm, label in arms:
            s = series(rows, arm)
            ok = sum(c for _, c, _ in s)
            for axis, vals in ((ax, [lp for lp, _, _ in s]), (bx, [m for _, _, m in s])):
                for v, (_, c, _) in zip(vals, s):
                    axis.scatter([v], [y], s=34, zorder=3, facecolors=RIGHT if c else SURFACE,
                                 edgecolors=RIGHT if c else WRONG, linewidths=1.4)
                med = median(vals)
                axis.plot([med, med], [y - 0.32, y + 0.32], color=INK, linewidth=2, zorder=4, solid_capstyle="butt")
            ax.annotate(f"{ok}/8", (0.35, y), xycoords=("data", "data"), ha="left", va="center", fontsize=8.5,
                        color=INK, fontweight="bold" if ok <= 1 else "normal")
            ticks.append(y)
            labels.append(label)
            y -= 1.0
        y -= 0.35
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=8.5, color=INK)
    for yy, g in heads:
        ax.annotate(g, (0, yy), xycoords=("figure fraction", "data"), xytext=(14, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=8.5, color=INK2, fontweight="bold")
    ax.set_ylim(y + 0.6, 0.45)
    ax.axvline(-4.57, color=WRONG, linewidth=1, linestyle=(0, (3, 3)), zorder=1)
    ax.annotate("real 4M prompts, dense: median -4.57, 3/16 right (C.5)", (-4.57, heads[0][0]), xytext=(5, 0),
                textcoords="offset points", ha="left", va="center", fontsize=7.2, color=INK2)
    ax.set_xlim(-7.6, 0.9)
    ax.set_xticks([-7, -6, -5, -4, -3, -2, -1, 0])
    ax.set_xlabel("log p of the gold value (0 = certain)", color=INK2, fontsize=8.5)
    bx.set_xlim(0, 0.058)
    bx.set_xticks([0, 0.01, 0.02, 0.03, 0.04, 0.05])
    bx.set_xlabel("attention on the gold needle at the answer\n(mean over heads, layers 16-31)", color=INK2,
                  fontsize=8.5)
    for axis in (ax, bx):
        axis.tick_params(colors=INK2, labelsize=8, length=0)
        axis.grid(True, axis="x", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color("#bdbdbd")
    bx.tick_params(axis="y", length=0)
    h1 = ax.scatter([], [], s=34, facecolors=RIGHT, edgecolors=RIGHT, label="right value")
    h2 = ax.scatter([], [], s=34, facecolors=SURFACE, edgecolors=WRONG, linewidths=1.4, label="wrong needle")
    h3, = ax.plot([], [], color=INK, linewidth=2, label="median")
    fig.legend(handles=[h1, h2, h3], loc="upper left", bbox_to_anchor=(0.265, 0.875), ncol=3, frameon=False,
               fontsize=8, labelcolor=INK, handlelength=1.2, columnspacing=1.6)
    fig.text(0.02, 0.035, "Each dot is one prompt; all rows are the same 8 prompts, teacher-forced with the same answer "
             "text. x8 on the context rows only vs the question rows only: 0/8 vs 7/8\n(paired exact p = 0.016; the "
             "gold log p is lower on 8 of 8). The question row's own softmax is untouched in 'context rows only', yet "
             "its attention on the needle drops 3.4x.", fontsize=7.2, color=INK2, linespacing=1.5)
    fig.savefig(sys.argv[2], facecolor=SURFACE)
    print(sys.argv[2])


if __name__ == "__main__":
    main()
