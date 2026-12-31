"""Stage C figure 2: multi-needle answer accuracy vs context length, dense vs Bigger Bird on the same prompts (PNG).

  python -m experiments.prefill.stage_c_accuracy <results dir> <out.png> [--note "..."]

Grouped bars per length bucket (1M, 2M, 4M): dense (teacher-forced value check, see stage_c_report.value_correct),
fixed v3 + eviction and sqrt(n) + eviction (greedy decode, exact). Only prompts that have all three are counted, so
every bar in a group is over the same prompts; each bar is labelled k/n.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.prefill.stage_c_report import bucket, load, value_correct

TAGS = (["c5_short", "c1_1m_2m", "c3_4m_a", "c3_4m_b", "c4_4m_s2", "c4_4m_s5"]
        + [f"f3_mk_dense_{k}" for k in range(2, 8)] + [f"g1_4m_{k}" for k in range(8, 16)]
        + ["g2_1m", "g3_2m_a", "g3_2m_b"])
LENGTHS = ["1M", "2M", "4M"]
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
SERIES = [("dense", "Dense attention", "#8c8c8c"), ("v3_evict", "Bigger Bird, fixed budget", "#257de0"),
          ("v3sqrt_evict", "Bigger Bird, √n budget", "#f47230")]


def counts(rows):
    """{length: {arm: (correct, n)}} over prompts where dense (forced) and both sparse arms ran."""
    out = {}
    for name in LENGTHS:
        rs = [r for r in rows if bucket(r["tokens"]) == name and "forced" in r["results"].get("dense", {})
              and all("exact" in r["results"].get(a, {}) for a in ("v3_evict", "v3sqrt_evict"))]
        if not rs:
            continue
        out[name] = {"dense": (sum(value_correct(r["results"]["dense"]["forced"]) for r in rs), len(rs))}
        for arm in ("v3_evict", "v3sqrt_evict"):
            out[name][arm] = (sum(bool(r["results"][arm]["exact"]) for r in rs), len(rs))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results")
    p.add_argument("out")
    p.add_argument("--note", default="")
    p.add_argument("--title", default="Multi-needle answers vs context length")
    a = p.parse_args()
    rows = load([Path(a.results) / f"{t}.json" for t in TAGS if (Path(a.results) / f"{t}.json").exists()])
    c = counts(rows)
    for name, v in c.items():
        print(name, {k: f"{x}/{n}" for k, (x, n) in v.items()})

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=200, facecolor=SURFACE)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.74, bottom=0.2)
    fig.text(0.09, 0.93, a.title, fontsize=12.5,
             color=INK, fontweight="bold")
    fig.text(0.09, 0.875, "Multi-needle retrieval (4 needles, ask for one), same prompts for all three. "
             "UltraLong-4M, one B200.", fontsize=8.5, color=INK2)
    names = list(c)
    width, gap = 0.26, 0.02
    for i, (arm, label, color) in enumerate(SERIES):
        xs = [j + (i - 1) * (width + gap) for j in range(len(names))]
        ys = [100 * c[n][arm][0] / c[n][arm][1] for n in names]
        ax.bar(xs, ys, width=width, color=color, label=label, zorder=3)
        for x, y, n in zip(xs, ys, names):
            k, m = c[n][arm]
            ax.annotate(f"{k}/{m}", (x, y), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                        fontsize=8, color=INK)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([f"{n}\n({c[n]['dense'][1]} prompts)" for n in names], fontsize=8.5, color=INK2)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("correct answers", color=INK2, fontsize=8.5)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    fig.legend(loc="upper left", bbox_to_anchor=(0.085, 0.855), ncol=3, frameon=False, fontsize=8, labelcolor=INK,
               handlelength=1.2, columnspacing=1.6)
    if a.note:
        fig.text(0.09, 0.03, a.note, fontsize=7.2, color=INK2, linespacing=1.5)
    fig.savefig(a.out, facecolor=SURFACE)
    print(a.out)


if __name__ == "__main__":
    main()
