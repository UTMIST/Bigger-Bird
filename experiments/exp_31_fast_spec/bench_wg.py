"""Exp 31 step 2 microbench: wg_read (single-pass wgmma, T <= 16) vs fast_read v8 per-layer attention time.

python -m experiments.exp_31_fast_spec.bench_wg --ns 131072 524288 1048576 --ts 1 4 5 8 9 12 13 16 --out x.json
"""
import argparse
import gc
import json
from pathlib import Path

import torch


def _time_fn(fn, warmup=4, iters=15):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000.0 / iters


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", type=int, nargs="+", default=[131072, 524288, 1048576])
    ap.add_argument("--ts", type=int, nargs="+", default=[1, 4, 5, 8, 9, 12, 13, 16])
    ap.add_argument("--no-v8", action="store_true")
    ap.add_argument("--plain-only", action="store_true", help="time only the plain wg read (WG_READ_ONLY_PLAIN builds)")
    ap.add_argument("--paths", type=int, default=0, help="also time a chain(T-1-paths) + `paths` leaf-sibling tree")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from bigger_bird.attention.turbo_kv import TurboQuantizer
    from experiments.exp_31_fast_spec.wg_read import wg_causal_decode, paths_from_parents
    if not a.no_v8:
        from experiments.exp_25_self_spec.fast_read import fast_causal_decode

    hk, h, d = 8, 32, 128
    scale = d ** -0.5
    quant = TurboQuantizer(d, 4, "cuda", seed=0)
    rot = quant.rot.float().contiguous()
    res = {"gpu": torch.cuda.get_device_name(0), "us": {}}
    for n in a.ns:
        cap = n + 32
        kc = torch.randint(0, 256, (hk, cap, d // 2), dtype=torch.uint8, device="cuda")
        vc = torch.randint(0, 256, (hk, cap, d // 2), dtype=torch.uint8, device="cuda")
        kn = (torch.rand(hk, cap, device="cuda") + 0.5).half()
        vn = (torch.rand(hk, cap, device="cuda") + 0.5).half()
        length = torch.tensor([n], dtype=torch.int64, device="cuda")
        nblk = (cap + 127) // 128
        blk_max = torch.empty(16, hk, nblk, dtype=torch.float32, device="cuda")
        mb = hk * n * (d + 4) / 1e6
        row = {}
        for t in a.ts:
            qq = torch.randn(t, h, d, device="cuda", dtype=torch.bfloat16)
            r = {"wg": round(_time_fn(lambda: wg_causal_decode(qq, kc, kn, vc, vn, quant.c_list, rot, scale=scale,
                                                                length=length)), 1)}
            if not a.plain_only:
                r["wg_harv_lse"] = round(_time_fn(lambda: wg_causal_decode(
                    qq, kc, kn, vc, vn, quant.c_list, rot, scale=scale, length=length, harvest=True,
                    blk_max=blk_max[:t], return_lse=True)), 1)
            if a.paths and t > a.paths + 1:
                g = t - 1 - a.paths
                parents = list(range(-1, g)) + [max(0, g - 1 - 2 * k) for k in range(a.paths)]
                pi = paths_from_parents(parents, "cuda")
                r[f"wg_paths{a.paths}_harv"] = round(_time_fn(lambda: wg_causal_decode(
                    qq, kc, kn, vc, vn, quant.c_list, rot, scale=scale, length=length, harvest=True,
                    blk_max=blk_max[:t], return_lse=True, paths=pi)), 1)
            if not a.no_v8:
                r["v8"] = round(_time_fn(lambda: fast_causal_decode(qq, kc, kn, vc, vn, quant.c_list, rot,
                                                                     scale=scale, length=length, tile_mode="v8")), 1)
            r["wg_gb_s"] = round(mb * 1e6 / (r["wg"] * 1e-6) / 1e9, 1)
            row[f"T{t}"] = r
            print(f"N={n} ({mb:.0f} MB/layer) T={t:2d}: {r}", flush=True)
        res["us"][str(n)] = row
        del kc, vc, kn, vn, blk_max
        gc.collect()
        torch.cuda.empty_cache()
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
