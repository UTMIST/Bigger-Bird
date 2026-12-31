"""Stage C figure: prefill time, decode speed and KV-cache size vs context length (dense vs Bigger Bird), PNG.

  python -m experiments.prefill.stage_c_chart <results dir> <out.png> [--note "..."]

Reads the lean-prefill runs (multikey tags) through experiments.prefill.stage_c_report. Dense decode comes from stage B
(b1_scale: full-cache CUDA-graph decode, same architecture, 1M checkpoint); beyond ~1.2M the dense KV cache does not
fit on one B200, so dense decode has no point there.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

from experiments.prefill.stage_c_report import load, summarize

TAGS = ["c5_short", "c1_1m_2m", "c3_4m_a", "c3_4m_b", "c4_4m_s2", "c4_4m_s5"] + [f"f3_mk_dense_{k}" for k in range(2, 8)]
DENSE_DECODE = {131072: 11.7, 262144: 16.3, 524288: 25.1, 989549: 41.2}     # stage B, ms/token, B200
KV_BYTES_PER_TOKEN = 2 * 32 * 8 * 128 * 2                                  # K+V, 32 layers, 8 KV heads, d 128, BF16
B200_GB = 191.5
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
DENSE, V3, SQRT = "#8c8c8c", "#257de0", "#f47230"
XT = [131072, 262144, 524288, 1048576, 2097152, 4194304]
XL = ["128K", "256K", "512K", "1M", "2M", "4M"]


def style(ax, title, ylabel):
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(XT))
    ax.set_xticklabels(XL)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(100000, 6.2e6)
    ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="semibold", pad=8)
    ax.set_ylabel(ylabel, color=INK2, fontsize=8.5)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.set_facecolor(SURFACE)


def line(ax, x, y, color, dashed=False):
    ax.plot(x, y, color=color, linewidth=2, linestyle=(0, (4, 2.5)) if dashed else "-", solid_capstyle="round",
            zorder=3)
    ax.scatter(x, y, s=22, color=color, edgecolor=SURFACE, linewidth=1.2, zorder=4)


def label(ax, x, y, text, color_dot, dy=0, ha="left"):
    ax.annotate(text, (x, y), xytext=(6 if ha == "left" else -6, dy), textcoords="offset points", fontsize=8,
                color=INK, va="center", ha=ha, zorder=5,
                bbox=dict(boxstyle="round,pad=0.15", fc=SURFACE, ec="none", alpha=0.85))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results")
    p.add_argument("out")
    p.add_argument("--note", default="")
    a = p.parse_args()
    s = summarize(load([Path(a.results) / f"{t}.json" for t in TAGS if (Path(a.results) / f"{t}.json").exists()]))
    names = [k for k in s if "dense_prefill_s" in s[k]]
    n = [s[k]["tokens"] for k in names]
    dense = [s[k]["dense_prefill_s"] for k in names]
    v3 = [s[k]["v3_evict"]["prefill_s"] for k in names]
    sq = [s[k]["v3sqrt_evict"]["prefill_s"] for k in names]

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), dpi=200, facecolor=SURFACE)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.7, bottom=0.22, wspace=0.3)
    fig.text(0.055, 0.93, "Bigger Bird: 4M-token prompts on one GPU, no training", fontsize=15, color=INK,
             fontweight="bold")
    fig.text(0.055, 0.865, "Llama-3.1-Nemotron-8B-UltraLong-4M on one NVIDIA B200. Dense = single-pass FlashAttention-class "
             "(cuDNN) prefill; Bigger Bird = sparse prefill + KV eviction.", fontsize=9, color=INK2)

    ax = axes[0]
    style(ax, "Prefill time", "seconds (log scale)")
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([1, 10, 60, 600, 3600]))
    ax.set_yticklabels(["1 s", "10 s", "1 min", "10 min", "1 h"])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylim(2, 9000)
    line(ax, n, dense, DENSE, dashed=True)
    line(ax, n, sq, SQRT)
    line(ax, n, v3, V3)
    last = names[-1]
    label(ax, n[-1], dense[-1], f"Dense {dense[-1] / 60:.0f} min", DENSE, ha="right", dy=8)
    rows = [("At 4M, same prompts:", None, None),
            (f"Dense  {dense[-1] / 60:.0f} min", DENSE, (0, (4, 2.5))),
            (f"√n  {sq[-1] / 60:.1f} min  ({s[last]['v3sqrt_evict']['speedup']:.0f}× faster)", SQRT, "-"),
            (f"Fixed  {v3[-1] / 60:.1f} min  ({s[last]['v3_evict']['speedup']:.0f}× faster)", V3, "-")]
    for i, (txt, color, ls) in enumerate(rows):
        y = 0.27 - 0.075 * i
        if color:
            ax.plot([0.5, 0.56], [y, y], transform=ax.transAxes, color=color, linewidth=2, linestyle=ls)
        ax.text(0.58 if color else 0.5, y, txt, transform=ax.transAxes, va="center", fontsize=8,
                color=INK if color else INK2)

    ax = axes[1]
    style(ax, "Decode speed", "ms per generated token")
    ax.set_ylim(0, 48)
    dx, dy = list(DENSE_DECODE), list(DENSE_DECODE.values())
    line(ax, dx, dy, DENSE, dashed=True)
    for x in (2019850, 4038621):
        ax.scatter([x], [44], marker="x", s=30, color=DENSE, linewidth=1.6, zorder=4)
    ax.annotate("dense KV cache does not\nfit on one GPU", (2.8e6, 44), xytext=(0, -22), textcoords="offset points",
                ha="center", va="top", fontsize=7.5, color=INK2)
    dv3 = [s[k]["v3_evict"]["decode_ms"] for k in s]
    dsq = [s[k]["v3sqrt_evict"]["decode_ms"] for k in s]
    nn = [s[k]["tokens"] for k in s]
    line(ax, nn, dsq, SQRT)
    line(ax, nn, dv3, V3)
    label(ax, dx[-1], dy[-1], f"Dense {dy[-1]:.0f} ms", DENSE)
    label(ax, nn[-1], dsq[-1], f"√n {dsq[-1]:.1f} ms", SQRT, dy=7, ha="right")
    label(ax, nn[-1], dv3[-1], f"Fixed {dv3[-1]:.1f} ms", V3, dy=-8, ha="right")

    ax = axes[2]
    style(ax, "KV cache for decoding", "GB (log scale)")
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([1, 10, 100, 1000]))
    ax.set_yticklabels(["1 GB", "10 GB", "100 GB", "1 TB"])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylim(1.5, 1500)
    kd = [x * KV_BYTES_PER_TOKEN / 1e9 for x in nn]
    kv3 = [s[k]["v3_evict"]["cache"] * KV_BYTES_PER_TOKEN / 1e9 for k in s]
    ksq = [s[k]["v3sqrt_evict"]["cache"] * KV_BYTES_PER_TOKEN / 1e9 for k in s]
    ax.axhline(B200_GB, color="#bdbdbd", linewidth=1, linestyle=(0, (1, 2)), zorder=2)
    ax.annotate("one B200 (192 GB)", (1.15e5, B200_GB), xytext=(0, 4), textcoords="offset points", fontsize=7.5,
                color=INK2)
    line(ax, nn, kd, DENSE, dashed=True)
    line(ax, nn, ksq, SQRT)
    line(ax, nn, kv3, V3)
    label(ax, nn[-1], kd[-1], f"Dense {kd[-1]:.0f} GB", DENSE, ha="right", dy=8)
    label(ax, nn[-1], ksq[-1], f"√n {ksq[-1]:.0f} GB", SQRT, ha="right", dy=7)
    label(ax, nn[-1], kv3[-1], f"Fixed {kv3[-1]:.1f} GB", V3, ha="right", dy=-8)

    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=c, linewidth=2, linestyle=ls, marker="o", markersize=4, markeredgecolor=SURFACE)
               for c, ls in ((DENSE, (0, (4, 2.5))), (V3, "-"), (SQRT, "-"))]
    fig.legend(handles, ["Dense attention", "Bigger Bird, fixed budget (17K keys / query)",
                         "Bigger Bird, √n budget (17K at 128K → 96K at 4M)"],
               loc="upper left", bbox_to_anchor=(0.05, 0.835), ncol=3, frameon=False, fontsize=8.5,
               labelcolor=INK, handlelength=2.6, columnspacing=2.2)
    if a.note:
        fig.text(0.055, 0.035, a.note, fontsize=7.8, color=INK2, linespacing=1.5)
    fig.savefig(a.out, facecolor=SURFACE)
    print(a.out)


if __name__ == "__main__":
    main()
