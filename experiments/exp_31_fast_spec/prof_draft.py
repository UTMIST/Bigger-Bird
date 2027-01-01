"""Per-kernel GPU time of one FastSpecDecoder draft step and one plain step (torch.profiler, eager, no graph).

python -m experiments.exp_31_fast_spec.prof_draft [n_tokens] [read_kernel]
"""
import sys

import torch
from torch.profiler import ProfilerActivity, profile


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 32768
    rk = sys.argv[2] if len(sys.argv) > 2 else "wg"
    from experiments.exp_21_kascade.common import load_model
    from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder
    from bigger_bird.runtime.fp8 import install_fp8

    model = load_model()
    install_fp8(model)
    torch.manual_seed(0)
    ids = torch.randint(1000, 30000, (1, n), device="cuda")
    dec, _ = FastSpecDecoder.from_prefill(
        model, ids, 128, gammas=(7, 11), k_ws=16, sink=128, window=256, ema_decay=0.85, rb=64, skip_mlp=(),
        skip_layer=(), fp8_draft_head=True, residual_tail=True, read_kernel=rk, tile_mode="v8")
    print("graph-timed parts:", dec.time_parts([7, 11], iters=20), flush=True)
    saved = dec._save()
    for name, fn in (("draft", dec._step_draft), ("plain", lambda: dec._step_plain(harvest=False))):
        for _ in range(3):
            fn()
            dec._restore(saved)
        torch.cuda.synchronize()
        reps = 5
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(reps):
                fn()
                dec._restore(saved)
            torch.cuda.synchronize()
        rows = {}
        for e in prof.key_averages():
            us = e.device_time_total / reps
            if us > 0:
                rows[e.key] = (us, e.count / reps)
        tot = sum(u for u, _ in rows.values())
        print(f"\n=== {name}: {tot / 1000:.3f} ms GPU kernel time per step (restore included) ===")
        for k, (us, c) in sorted(rows.items(), key=lambda kv: -kv[1][0])[:25]:
            print(f"{us:9.1f} us  x{c:5.0f}  {k[:110]}")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
