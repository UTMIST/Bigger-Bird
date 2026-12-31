"""Kernel microbenchmark of one decode step, per kernel, stock vs fused (Llama-8B shapes, one layer).

Every kernel (or stock op group) is captured alone in a CUDA graph of `reps` launches and replayed; the reported
time is the minimum over `trials` (the GPU may be shared, e.g. with a desktop). Bandwidth = bytes the kernel must
read or write / time; `peak` is a measured streaming-read bandwidth.

Stock = bigger_bird.attention.graph_decode.StaticDecoder's ops: HF RMSNorm, q/k/v/o and MLP nn.Linear (cuBLAS) or FP8Linear,
HF RoPE, index_copy into the cache, bigger_bird/kernels/bigger_bird_decode (dense mode) + its PyTorch merge, lm_head + argmax.

  python -m experiments.exp_22_decode_speed.bench_kernels --n 32832,131072 [--fp8] [--tune]
"""
import argparse
import itertools
import json

import torch
import torch.nn.functional as F
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from experiments.exp_22_decode_speed import fused_kernels as fk
from experiments.exp_22_decode_speed.bench_step import bandwidth_gbs, make_decoder
from experiments.exp_22_decode_speed.fused_decode import FusedDecoder
from experiments.exp_22_decode_speed.model_slice import load_slice
from bigger_bird.kernels.bigger_bird_decode import bigger_bird_decode


def graph_time(fn, reps=20, trials=5):
    """Min over trials of the mean time per call (ms) of `fn` replayed from a CUDA graph of `reps` calls."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    best = float("inf")
    for _ in range(trials):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        e0.record()
        g.replay()
        e1.record()
        torch.cuda.synchronize()
        best = min(best, e0.elapsed_time(e1) / reps)
    del g
    return best


def nbytes(*ts):
    return sum(t.numel() * t.element_size() for t in ts if t is not None)


def fused_ops(dec, n):
    w = dec.w[0]
    fp8 = w["qkv_s"] is not None
    g = dec.h // dec.hk
    kv_bytes = n * dec.hk * dec.d * 2 * dec.k[0].element_size()
    return {
        "qkv_rope (norm+qkv+rope+cache write)": (lambda: fk.qkv_rope(
            dec.hbuf, w["ln1"], w["qkv"], w["qkv_s"], dec.inv_freq, dec.position, dec.length, dec.qbuf, dec.k[0],
            dec.v[0], nq=dec.h, nkv=dec.hk, d=dec.d, eps=dec.eps, rot_scale=dec.rot_scale, fp8=fp8),
            nbytes(w["qkv"], w["qkv_s"])),
        "attention (partial+merge)": (lambda: fk.attention(
            dec.qbuf, dec.k[0], dec.v[0], dec.length, dec.pm, dec.pl, dec.po, dec.obuf, splits=dec.splits,
            split_len=dec.split_len, groups=g, scale=w["scaling"]), kv_bytes),
        "o_proj + residual": (lambda: fk.gemv_residual(dec.obuf, w["o"], w["o_s"], dec.hbuf, "o", fp8=fp8),
                              nbytes(w["o"], w["o_s"])),
        "norm + gate/up + silu*mul": (lambda: fk.gate_up(dec.hbuf, w["ln2"], w["gu"], w["gu_s"], dec.act,
                                                         eps=dec.eps, fp8=fp8), nbytes(w["gu"], w["gu_s"])),
        "down + residual": (lambda: fk.gemv_residual(dec.act, w["dn"], w["dn_s"], dec.hbuf, "down", fp8=fp8),
                            nbytes(w["dn"], w["dn_s"])),
        "head: norm + lm_head + argmax": (lambda: fk.head_argmax(dec.hbuf, dec.norm_w, dec.head_w, dec.pv, dec.pi,
                                                                 eps=dec.eps), nbytes(dec.head_w)),
        "finish (argmax, state, embed)": (lambda: fk.finish(dec.pv, dec.pi, dec.embed_w, dec.hbuf, dec.out,
                                                            dec.token, dec.position, dec.length, dec.step_i), 0),
    }


def stock_ops(dec, model, n):
    layer = model.model.layers[0]
    attn = layer.self_attn
    base = getattr(attn, "_rd_base", attn)
    h = dec.model.model.embed_tokens(dec.token)
    st = {}

    def qkv():
        x = layer.input_layernorm(h)
        cos, sin = dec.model.model.rotary_emb(h, dec.position[None])
        q = base.q_proj(x).view(1, 1, dec.h, dec.d).transpose(1, 2)
        k = base.k_proj(x).view(1, 1, dec.hk, dec.d).transpose(1, 2)
        v = base.v_proj(x).view(1, 1, dec.hk, dec.d).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        slot = dec.length.clone()
        dec.k[0].index_copy_(1, slot, k[0])
        dec.v[0].index_copy_(1, slot, v[0])
        st["q"] = q

    qkv()

    def att():
        st["o"] = bigger_bird_decode(st["q"][0, :, 0], dec.k[0], dec.v[0], dec.no_routes, front=0,
                                     window=dec.capacity, scale=attn.scaling, n=dec.length)

    att()

    def o():
        st["h"] = h + base.o_proj(st["o"].reshape(1, 1, -1))

    o()

    def mlp():
        st["h2"] = st["h"] + layer.mlp(layer.post_attention_layernorm(st["h"]))

    def head():
        logits = dec.model.lm_head(dec.model.model.norm(h))
        st["t"] = logits[0, -1].argmax()

    lin_bytes = lambda *ms: sum(nbytes(*[t for t in [*m.parameters(), *m.buffers()]]) for m in ms)
    kv_bytes = n * dec.hk * dec.d * 2 * dec.k[0].element_size()
    return {
        "qkv_rope (norm+qkv+rope+cache write)": (qkv, lin_bytes(base.q_proj, base.k_proj, base.v_proj)),
        "attention (partial+merge)": (att, kv_bytes),
        "o_proj + residual": (o, lin_bytes(base.o_proj)),
        "MLP (norm + gate/up/down + residual)": (mlp, lin_bytes(layer.mlp)),
        "head: norm + lm_head + argmax": (head, nbytes(dec.model.lm_head.weight)),
    }


def tune(dec, n, peak):
    """Grid-search Launch block sizes per kernel (min-of-trials time); prints the best per kernel."""
    space = {
        "qkv": dict(BH=[8, 16, 32], BK=[256, 512, 1024], num_warps=[2, 4, 8]),
        "o": dict(BN=[4, 8, 16, 32], BK=[256, 512, 1024], num_warps=[2, 4, 8]),
        "gate_up": dict(BN=[4, 8, 16, 32], BK=[256, 512, 1024], num_warps=[2, 4, 8]),
        "down": dict(BN=[4, 8, 16, 32], BK=[256, 512, 1024], num_warps=[2, 4, 8]),
        "head": dict(BN=[16, 32, 64], BK=[256, 512, 1024], num_warps=[4, 8]),
        "attn": dict(BN=[32, 64, 128], num_warps=[4, 8], num_stages=[2, 3, 4], programs_per_sm=[2, 4, 8]),
    }
    names = {"qkv": "qkv_rope (norm+qkv+rope+cache write)", "o": "o_proj + residual",
             "gate_up": "norm + gate/up + silu*mul", "down": "down + residual",
             "head": "head: norm + lm_head + argmax", "attn": "attention (partial+merge)"}
    best_all = {}
    for kern, grid in space.items():
        default = dict(getattr(fk.Launch, kern))
        best = (float("inf"), None)
        for vals in itertools.product(*grid.values()):
            cfg = dict(zip(grid.keys(), vals))
            setattr(fk.Launch, kern, {**default, **cfg})
            if kern == "attn":
                dec.splits, dec.split_len = fk.attn_splits(dec.capacity, dec.hk, dec.hbuf.device)
                g = dec.h // dec.hk
                dec.pm = torch.empty(dec.hk * dec.splits * g, device="cuda")
                dec.pl = torch.empty_like(dec.pm)
                dec.po = torch.empty(dec.hk * dec.splits * g, dec.d, device="cuda")
            if kern == "head":
                hp = -(-dec.head_w.shape[0] // cfg["BN"])
                dec.pv = torch.empty(hp, device="cuda")
                dec.pi = torch.empty(hp, device="cuda", dtype=torch.int32)
            fn, b = fused_ops(dec, n)[names[kern]]
            try:
                t = graph_time(fn, reps=10, trials=3)
            except Exception as e:      # noqa: BLE001  (e.g. too many registers / shared memory)
                print(f"  {kern} {cfg}: failed ({type(e).__name__})")
                continue
            if t < best[0]:
                best = (t, cfg)
        setattr(fk.Launch, kern, {**default, **best[1]})
        b = fused_ops(dec, n)[names[kern]][1]
        print(f"tuned {kern:8s} {best[1]}  {best[0] * 1e3:7.1f} us  {b / best[0] / 1e6:6.0f} GB/s "
              f"({b / best[0] / 1e6 / peak:.0%} of peak)", flush=True)
        best_all[kern] = {"cfg": best[1], "us": best[0] * 1e3}
    # restore buffers for the final config
    dec.splits, dec.split_len = fk.attn_splits(dec.capacity, dec.hk, dec.hbuf.device)
    return best_all


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--n", default="32832,131072")
    p.add_argument("--fp8", action="store_true")
    p.add_argument("--tune", action="store_true")
    p.add_argument("--random", action="store_true")
    p.add_argument("--out", default="")
    a = p.parse_args(argv)
    peak = bandwidth_gbs()
    print(f"{torch.cuda.get_device_name()}: streaming read {peak:.0f} GB/s", flush=True)
    model = load_slice(1, random=a.random)
    if a.fp8:
        from bigger_bird.runtime.fp8 import install_fp8
        install_fp8(model)
    res = {"gpu": torch.cuda.get_device_name(), "peak_gbs": peak, "fp8": a.fp8, "rows": []}
    for n in map(int, a.n.split(",")):
        stock = make_decoder(model, n)
        fused = make_decoder(model, n, FusedDecoder)
        with torch.inference_mode():
            if a.tune:
                res["tuned"] = tune(fused, n, peak)
                fused = make_decoder(model, n, FusedDecoder)
            for label, dec, ops in (("stock", stock, stock_ops(stock, model, n)),
                                    ("fused", fused, fused_ops(fused, n))):
                saved = dec._state()
                tot = 0.0
                for name, (fn, b) in ops.items():
                    t = graph_time(fn)
                    dec._restore(saved)
                    tot += t if not name.startswith(("head", "finish")) else 0
                    gbs = b / t / 1e6 if b else 0
                    res["rows"].append({"n": n, "impl": label, "op": name, "us": t * 1e3, "bytes": b, "gbs": gbs})
                    print(f"n={n:>7} {label:5s} {name:40s} {t * 1e3:8.1f} us" +
                          (f"  {gbs:5.0f} GB/s ({gbs / peak:4.0%})" if b else ""), flush=True)
                print(f"n={n:>7} {label:5s} {'= one layer':40s} {tot * 1e3:8.1f} us", flush=True)
        del stock, fused
        torch.cuda.empty_cache()
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
