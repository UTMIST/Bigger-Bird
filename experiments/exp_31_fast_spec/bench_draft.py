"""Draft-step cost per configuration (FP8 vs INT4 drafter linears, fused vs unfused attention glue) on Nemotron-8B.

python -m experiments.exp_31_fast_spec.bench_draft --n 32768 --out experiments/exp_31_fast_spec/results/draft_bench.json
Graph-timed: draft (1 row), draft_hier4 (4 rows, as hier_k = 4), plain. Plus per-linear W4 vs FP8 at T = 1 / 4.
"""
import argparse
import gc
import json

import torch


def _time(fn, iters=50):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g):
        fn()
    g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / iters


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32768)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from experiments.exp_21_kascade.common import load_model
    from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder
    from experiments.exp_31_fast_spec.fused_rows import fused_gate_up_silu, fused_linear
    from experiments.exp_31_fast_spec.w4_rows import W4DraftLayer, w4_gate_up_silu, w4_linear
    from bigger_bird.runtime.fp8 import install_fp8

    model = load_model()
    install_fp8(model)
    torch.manual_seed(0)
    ids = torch.randint(1000, 30000, (1, a.n), device="cuda")
    rep = {"n": a.n, "gpu": torch.cuda.get_device_name(0), "configs": {}, "linears": {}}
    for name, di, glue in (("fp8_unfused", None, False), ("fp8_fused", None, True),
                           ("int4mlp_fused", "mlp", True), ("int4all_fused", "all", True)):
        dec, _ = FastSpecDecoder.from_prefill(
            model, ids, 64, gammas=(15,), k_ws=16, sink=128, window=256, ema_decay=0.85, rb=64, read_kernel="wg",
            tile_mode="v8", draft_int4=di, fused_draft_glue=glue)
        saved = dec._save()
        chain = dec.token.view(1).repeat(4)

        def d4():
            dec._forward(chain, is_draft=True, harvest=False)

        r = {"draft": round(_time(lambda: (dec._step_draft(), dec._restore(saved))), 3),
             "draft_hier4": round(_time(lambda: (d4(), dec._restore(saved))), 3),
             "restore_only": round(_time(lambda: dec._restore(saved)), 3)}
        if di:
            r["int4_gb"] = round((sum(w.nbytes for w in dec.dw) + dec.w4_lm.nbytes) / 1e9, 3)
        if name == "fp8_fused":
            fw = dec.fw[0]
            w4 = W4DraftLayer(fw)
            for t in (1, 4):
                x = torch.randn(t, 4096, device="cuda", dtype=torch.bfloat16)
                xm = torch.randn(t, 14336, device="cuda", dtype=torch.bfloat16)
                res = torch.randn(t, 4096, device="cuda", dtype=torch.bfloat16)
                rep["linears"][f"T{t}"] = {
                    "qkv_fp8": _time(lambda: fused_linear(x, fw.w_qkv, fw.s_qkv)) * 1e3,
                    "qkv_w4": _time(lambda: w4_linear(x, w4.qkv)) * 1e3,
                    "o_fp8": _time(lambda: fused_linear(x, fw.w_o, fw.s_o, res=res)) * 1e3,
                    "o_w4": _time(lambda: w4_linear(x, w4.o, res=res)) * 1e3,
                    "gu_fp8": _time(lambda: fused_gate_up_silu(x, fw.w_g, fw.s_g, fw.w_u, fw.s_u)) * 1e3,
                    "gu_w4": _time(lambda: w4_gate_up_silu(x, w4.g, w4.u)) * 1e3,
                    "down_fp8": _time(lambda: fused_linear(xm, fw.w_d, fw.s_d, res=res)) * 1e3,
                    "down_w4": _time(lambda: w4_linear(xm, w4.d, res=res)) * 1e3,
                }
                print(f"linears T={t} (us):", {k: round(v, 1) for k, v in rep["linears"][f"T{t}"].items()}, flush=True)
            del w4
        rep["configs"][name] = r
        print(name, r, flush=True)
        dec.graphs.clear()
        del dec, saved
        gc.collect()
        torch.cuda.empty_cache()
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=1)


if __name__ == "__main__":
    main()
