"""Where does one decode forward's time go? Per-kernel GPU time of one target step on the head-sorted FP8 model.

For each context length: one prefill on a synthetic val prompt, then for duo_direct and dense_direct
  * graph_ms: one CUDA-graph replay of the step (what the decoder actually pays),
  * kernel_ms: the summed GPU time of the step's kernels, measured eagerly under torch.profiler and grouped
    into gemm / attention / kv_write / norm_rope / other,
so graph_ms - kernel_ms is the gap/launch overhead left inside the graph, and the gemm group can be compared
with the FP8 weight bytes streamed per step.
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import torch

from experiments.exp_21_kascade.common import load_model, load_tok
from experiments.exp_32_trained_sparse.bench_and_eval import ATTN
from experiments.exp_32_trained_sparse.bench_prefix import TOKENS_PER_TARGET
from experiments.exp_32_trained_sparse.decoder import Exp32Decoder
from experiments.exp_32_trained_sparse.prefix_attend import prefix_mask, sort_kv_heads
from experiments.exp_32_trained_sparse.synth_data import build_synthetic_prompt

GROUPS = [
    ("attention", r"causal|decode|head_selective|stream|attend|flash|combine|split"),
    ("kv_write", r"quant_write|encode"),
    ("gemm", r"linear|gemm|matmul|mm_|scaled_mm|cutlass|sm90|fp8|gate_up"),
    ("norm_rope", r"rms|norm|rope|cos|sin"),
]


def group_of(name):
    for g, pat in GROUPS:
        if re.search(pat, name, re.I):
            return g
    return "other"


@torch.inference_mode()
def graph_ms(dec, mode, iters=20):
    saved = dec._save()
    dec.capture(mode)
    g = dec.graphs[mode]
    g.replay()
    dec._restore(saved)
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    dec._restore(saved)
    return e0.elapsed_time(e1) / iters


@torch.inference_mode()
def kernel_breakdown(dec, mode, iters=5):
    from torch.profiler import ProfilerActivity, profile

    saved = dec._save()
    fn = dec._fn(mode)
    fn()
    dec._restore(saved)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            fn()
            dec._restore(saved)
        torch.cuda.synchronize()
    per_kernel = defaultdict(lambda: [0.0, 0])
    for ev in prof.events():
        if ev.device_type == torch.autograd.DeviceType.CUDA:
            per_kernel[ev.name][0] += ev.device_time / 1000.0
            per_kernel[ev.name][1] += 1
    # the restore copies are not part of the step
    rest = {k: v for k, v in per_kernel.items() if not re.search(r"copy|Memcpy|memcpy", k)}
    groups = defaultdict(float)
    for k, (ms, _) in rest.items():
        groups[group_of(k)] += ms / iters
    top = sorted(rest.items(), key=lambda kv: -kv[1][0])[:25]
    return {"kernel_ms": round(sum(groups.values()), 3),
            "groups_ms": {k: round(v, 3) for k, v in sorted(groups.items(), key=lambda kv: -kv[1])},
            "launches_per_step": sum(n for _, (_, n) in rest.items()) // iters,
            "top": [{"name": k[:120], "ms": round(ms / iters, 4), "calls": n // iters} for k, (ms, n) in top]}


def fp8_weight_bytes(dec):
    tot = 0
    for fw in dec.fw:
        for name in ("w_qkv", "w_o", "w_g", "w_u", "w_d"):
            w = getattr(fw, name, None)
            if w is not None:
                tot += w.numel() * w.element_size()
    tot += dec.w_lm.numel() * dec.w_lm.element_size()
    return tot


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gates", required=True)
    ap.add_argument("--lens", type=int, nargs="+", default=[8192, 131072])
    ap.add_argument("--frac", type=float, default=0.15625)
    ap.add_argument("--out", default="/scratch/dwjj/results/exp_32/prof_floor.json")
    a = ap.parse_args(argv)

    from bigger_bird.attention import attention as rd
    from bigger_bird.runtime.fp8 import install_fp8

    alpha = torch.load(a.gates, map_location="cpu")["alpha"]
    tok = load_tok(__import__("experiments.exp_21_kascade.common", fromlist=["MODEL"]).MODEL)
    model = load_model()
    sorted_alpha, _ = sort_kv_heads(model, alpha)
    install_fp8(model)
    rd.install(model, "vs", **ATTN)
    report = {"gpu": torch.cuda.get_device_name(0), "frac": a.frac, "lengths": {}}
    for target in a.lens:
        item = build_synthetic_prompt(tok, int(target * TOKENS_PER_TARGET), seed=88800 + target // 1024, n_facts=4,
                                      split="val")
        ids = torch.tensor(item["prompt_ids"], dtype=torch.long, device="cuda")[None]
        dec, _ = Exp32Decoder.from_prefill(model, ids, 128, bits=4, head_dense=prefix_mask(sorted_alpha, a.frac),
                                           attn="prefix")
        wb = fp8_weight_bytes(dec)
        rec = {"tokens": int(ids.shape[1]), "fp8_weight_gb": round(wb / 1e9, 3),
               "weight_floor_ms_at_3.0TBps": round(wb / 3.0e9, 3)}
        for mode in ("duo_direct", "dense_direct"):
            r = kernel_breakdown(dec, mode)
            r["graph_ms"] = round(graph_ms(dec, mode), 3)
            r["gap_ms"] = round(r["graph_ms"] - r["kernel_ms"], 3)
            rec[mode] = r
            print(f"N={rec['tokens']} {mode}: graph {r['graph_ms']} ms, kernels {r['kernel_ms']} ms "
                  f"({r['launches_per_step']} launches) {r['groups_ms']}", flush=True)
            for t in r["top"][:12]:
                print(f"    {t['ms']:8.4f} ms x{t['calls']:<4d} {t['name']}", flush=True)
        report["lengths"][str(target)] = rec
        del dec
        torch.cuda.empty_cache()
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(report, indent=1))
    print(f"Saved {a.out}", flush=True)


if __name__ == "__main__":
    main()
