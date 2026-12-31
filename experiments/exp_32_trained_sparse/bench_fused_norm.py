"""H100 microbench: RMSNorm fused into the split-K FP8 GEMV prologue (fp8_gemv norm=...) vs rms_rows + the GEMV.

Shapes are Nemotron-8B's: input_layernorm -> qkv (6144 x 4096), post_attention_layernorm -> gate_up (2 x 14336 x
4096), final norm -> lm_head (128256 x 4096). Times are CUDA-graph replays at T = 1 / 4 / 16; also row invariance of
the fused path over T = 1..16, its agreement with the unfused path (fraction of bit-equal outputs; they differ only
by the sum-of-squares reduction order), and the projected saving per forward: 32 x (qkv + gate_up) + lm_head.

  python -m experiments.exp_32_trained_sparse.bench_fused_norm --out /scratch/dwjj/results/exp_32/fused_norm.json
"""
import argparse
import json
from pathlib import Path

import torch

from experiments.exp_32_trained_sparse.bench_fp8_gemv import graph_us, make_w

H, INTER, NQ, NKV, D, VOCAB, LAYERS = 4096, 14336, 32, 8, 128, 128256, 32


@torch.inference_mode()
def main(argv=None):
    from experiments.exp_25_self_spec.fp8_rows import rms_rows
    from experiments.exp_32_trained_sparse.fp8_gemv import TP, SplitKCounters, fp8_gate_up_silu, fp8_linear
    ap = argparse.ArgumentParser()
    ap.add_argument("--ts", type=int, nargs="+", default=[1, 4, 16])
    ap.add_argument("--out", default="/scratch/dwjj/results/exp_32/fused_norm.json")
    a = ap.parse_args(argv)
    dev = torch.device("cuda")
    cnt = SplitKCounters(dev)

    class Norm(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter((torch.rand(H, device=dev) + 0.5).to(torch.bfloat16), requires_grad=False)
            self.variance_epsilon = 1e-5

    nm = Norm()
    norm = (nm.weight, nm.variance_epsilon)
    wq, sq = make_w((NQ + 2 * NKV) * D, H, dev, 1)
    wg, sg = make_w(INTER, H, dev, 2)
    wu, su = make_w(INTER, H, dev, 3)
    wl, sl = make_w(VOCAB, H, dev, 4)
    ops = {
        "qkv": (lambda x: fp8_linear(rms_rows(nm, x), wq, sq, counters=cnt),
                lambda x: fp8_linear(x, wq, sq, counters=cnt, norm=norm), LAYERS),
        "gate_up": (lambda x: fp8_gate_up_silu(rms_rows(nm, x), wg, sg, wu, su, counters=cnt),
                    lambda x: fp8_gate_up_silu(x, wg, sg, wu, su, counters=cnt, norm=norm), LAYERS),
        "lm_head": (lambda x: fp8_linear(rms_rows(nm, x), wl, sl, counters=cnt),
                    lambda x: fp8_linear(x, wl, sl, counters=cnt, norm=norm), 1),
    }
    rep = {"gpu": torch.cuda.get_device_name(0), "ops": {}}
    xs = (torch.randn(TP, H, device=dev) * 3).to(torch.bfloat16)
    for name, (unf, fus, per) in ops.items():
        rec = {"per_forward": per, "unfused_us": {}, "fused_us": {}, "rms_alone_us": {}}
        for t in a.ts:
            x = xs[:t].contiguous()
            rec["rms_alone_us"][t] = round(graph_us(lambda: rms_rows(nm, x), iters=200), 2)
            rec["unfused_us"][t] = round(graph_us(lambda: unf(x), iters=200), 2)
            rec["fused_us"][t] = round(graph_us(lambda: fus(x), iters=200), 2)
        full = fus(xs)
        rec["row_invariant"] = all(torch.equal(fus(xs[:t].contiguous()), full[:t]) for t in range(1, TP + 1))
        u = unf(xs)
        rec["bit_equal_frac_vs_unfused"] = round((full == u).float().mean().item(), 4)
        rec["max_abs_diff_vs_unfused"] = (full.float() - u.float()).abs().max().item()
        rep["ops"][name] = rec
        print(name, rec, flush=True)
    rep["saved_per_forward_ms"] = {
        t: round(sum(r["per_forward"] * (r["unfused_us"][t] - r["fused_us"][t]) for r in rep["ops"].values()) / 1000,
                 3) for t in a.ts}
    rep["rms_launch_cost_per_forward_ms"] = {
        t: round(sum(r["per_forward"] * r["rms_alone_us"][t] for r in rep["ops"].values()) / 1000, 3) for t in a.ts}
    print("saved per forward (ms):", rep["saved_per_forward_ms"], " rms kernels alone:",
          rep["rms_launch_cost_per_forward_ms"], flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
