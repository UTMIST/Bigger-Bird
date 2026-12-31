"""Exp 33: H100 cost of one draft round (CUDA graph) and of the target's 16-row verify at each context length.

Draft round (runtime.DraftRuntime, the same code the e2e decoder runs) = advance (fc + layer over the a + 1 newly
verified rows, written into the drafter's ring KV of `window` slots) + depth-1 logits + (D - 1) tree steps of k rows +
top-T selection (or a greedy chain of D tokens). Weights BF16 (torch linears) or FP8 per-row scaled through exp 31's
row-invariant fused kernels (fused_linear / fused_gate_up_silu, <= 16 rows).
The cost does not depend on the target's context length (the drafter never reads the target's cache).

Verify = the tapped target forward (taps.py) with T rows on a synthetic (random-code, no prefill) 4-bit TurboKV cache
of the full length, CUDA graph, per read kernel ('wg' sm_90a single pass, 'cuda' = exp 25 fast_read v8).

  python -m experiments.exp_33_long_drafter.bench_draft --drafter PATH --lengths 8192 32768 131072 524288 1048576 \
      --out R/bench.json
"""
import argparse
import gc
import json
import time
from pathlib import Path

import torch
from experiments.exp_33_long_drafter.drafter import LongDrafter, load_target_embedding

TARGET = "/scratch/dwjj/models/Llama-3.1-Nemotron-8B-UltraLong-1M-Instruct"


class DraftRound:
    """One static-shape draft round on the real runtime (runtime.DraftRuntime): advance over `n_adv` verified rows
    (fc + layer, ring KV write) then an EAGLE-3 dynamic tree (k, D, T) or, with k = 0, a greedy chain of D tokens."""

    def __init__(self, m, window, k, depth, total, fp8, n_adv=6, fused=False):
        from experiments.exp_33_long_drafter.runtime import DraftRuntime
        if fused:
            from experiments.exp_33_long_drafter.fused_round import FusedDraftRuntime as DraftRuntime
        self.rt = DraftRuntime(m, window, fp8=fp8, max_rows=16)
        self.k, self.D, self.T, self.n_adv = k, depth, total, n_adv
        dev = m.fc.weight.device
        self.rt.n.fill_(window + 7)
        self.rt.slot_pos.copy_(torch.arange(window, device=dev) + 7)          # a full ring
        self.taps = torch.randn(n_adv, 3, m.cfg.target_hidden_size, dtype=torch.bfloat16, device=dev)
        self.adv_ids = torch.randint(0, 32000, (n_adv,), device=dev)
        self.valid = torch.full((1,), n_adv, dtype=torch.long, device=dev)
        self.out = torch.zeros(max(total, depth), dtype=torch.long, device=dev)

    def advance(self):
        self.rt.advance(self.taps, self.adv_ids, self.valid)
        self.rt.n.sub_(self.valid)                 # keep the timing loop stationary

    def run(self):
        self.rt.advance(self.taps, self.adv_ids, self.valid)
        if self.k == 0:
            t = self.rt.chain(self.D)
            self.out[:self.D].copy_(t)
        else:
            t, _, _ = self.rt.tree(self.k, self.D, self.T)
            self.out[:self.T].copy_(t)
        self.rt.n.sub_(self.valid)


class DFlashRound:
    """One DFlash round, BF16 torch, CUDA graph: context features of the n_adv newly accepted rows (fc + hidden_norm)
    -> their K / V in each layer's ring of `window` cached context rows, then the 10-token block forward over 5 layers
    (attention to the ring + the block), lm_head on the 9 draft positions, argmax."""

    def __init__(self, m, window, n_adv=6):
        from experiments.exp_33_long_drafter.dflash_sim import _rope
        self.m, self.W, self.n_adv, self.rope = m, window, n_adv, _rope
        dev, dt = m.fc.weight.device, m.fc.weight.dtype
        L, nkv, hd = len(m.layers), m.nkv, m.hd
        self.Kc = torch.randn(L, window, nkv, hd, device=dev, dtype=dt)
        self.Vc = torch.randn(L, window, nkv, hd, device=dev, dtype=dt)
        self.taps = torch.randn(n_adv, 5 * m.cfg["hidden_size"], device=dev, dtype=dt)
        self.n = torch.full((1,), window + 7, dtype=torch.long, device=dev)
        self.ar = torch.arange(max(n_adv, m.block), device=dev)
        self.root = torch.ones(1, dtype=torch.long, device=dev)
        self.out = torch.zeros(m.block - 1, dtype=torch.long, device=dev)

    def run(self):
        m, B = self.m, self.m.block
        nh, nkv, hd, g = m.nh, m.nkv, m.hd, m.nh // m.nkv
        ctx = m.hidden_norm(m.fc(self.taps))
        cpos = self.n + self.ar[:self.n_adv]
        slots = cpos % self.W
        toks = torch.cat([self.root, torch.full((B - 1,), m.mask_id, dtype=torch.long, device=self.root.device)])
        x = torch.nn.functional.embedding(toks, m._embed.weight)
        bpos = self.n + self.n_adv + self.ar[:B]
        for i, L in enumerate(m.layers):
            a = L.self_attn
            kn = self.rope(a.k_norm(a.k_proj(ctx).view(-1, nkv, hd)), cpos, m.theta)
            self.Kc[i].index_copy_(0, slots, kn)
            self.Vc[i].index_copy_(0, slots, a.v_proj(ctx).view(-1, nkv, hd))
            h = L.input_layernorm(x)
            q = self.rope(a.q_norm(a.q_proj(h).view(B, nh, hd)), bpos, m.theta)
            kb = self.rope(a.k_norm(a.k_proj(h).view(B, nkv, hd)), bpos, m.theta)
            vb = a.v_proj(h).view(B, nkv, hd)
            k = torch.cat([self.Kc[i], kb]).repeat_interleave(g, 1).transpose(0, 1)
            v = torch.cat([self.Vc[i], vb]).repeat_interleave(g, 1).transpose(0, 1)
            o = torch.nn.functional.scaled_dot_product_attention(q.transpose(0, 1), k, v)
            x = x + a.o_proj(o.transpose(0, 1).reshape(B, nh * hd))
            hm = L.post_attention_layernorm(x)
            x = x + L.mlp.down_proj(torch.nn.functional.silu(L.mlp.gate_proj(hm)) * L.mlp.up_proj(hm))
        self.out.copy_(m._lm_head(m.norm(x)[1:]).argmax(-1))


@torch.inference_mode()
def bench_dflash(path, target, windows):
    from experiments.exp_33_long_drafter.dflash_sim import DFlashDrafter, load_lm_head
    embed = load_target_embedding(target, device="cuda")
    m = DFlashDrafter.load(path, embed, load_lm_head(target, device="cuda"), device="cuda")
    out = []
    for W in windows:
        r = DFlashRound(m, W)
        out.append({"fp8": False, "window": W, "block": m.block, "round_ms": time_graph(r.run)})
        print(out[-1], flush=True)
        del r
    del m
    return out


def time_graph(fn, iters=50):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    g.replay()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(3):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(iters):
            g.replay()
        e1.record()
        torch.cuda.synchronize()
        best = min(best, e0.elapsed_time(e1) / iters)
    del g
    return round(best, 4)


@torch.inference_mode()
def bench_draft(m, configs, windows, fused=(False,), fp8s=(False, True)):
    out = []
    for fu in fused:
        for fp8 in fp8s:
            for W in windows:
                for k, D, T in configs:
                    r = DraftRound(m, W, k, D, T, fp8, fused=fu)
                    ms = time_graph(r.run)
                    adv = time_graph(r.advance)
                    out.append({"fp8": fp8, "fused": fu, "window": W, "k": k, "D": D, "T": T, "round_ms": ms,
                                "advance_ms": adv, "kind": "chain" if k == 0 else "tree"})
                    print(out[-1], flush=True)
                    del r
    return out


@torch.inference_mode()
def bench_verify(lengths, rows, kernels, model=None):
    """Tapped 16-row verify on SYNTHETIC KV (no prefill): random 4-bit codes and norms in a TurboKV cache of the full
    length. The read kernels' cost depends only on the length (every code tile is read), not on the values."""
    from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder
    from experiments.exp_33_long_drafter.taps import tapped_forward
    from bigger_bird.runtime.fp8 import install_fp8
    from bigger_bird.attention.turbo_kv import TurboKVCache
    if model is None:
        from experiments.exp_21_kascade.common import load_model
        model = load_model()
        install_fp8(model)
    res = []
    g = torch.Generator(device="cuda").manual_seed(0)
    for L in lengths:
        cap = L + 64
        cache = TurboKVCache(model, cap, 4)
        for lay in cache.layers:
            lay.kc.random_(0, 256, generator=g)
            lay.vc.random_(0, 256, generator=g)
            lay.kn.uniform_(5.0, 15.0, generator=g)
            lay.vn.uniform_(0.5, 2.0, generator=g)
        bufs = ([x.kc for x in cache.layers], [x.kn for x in cache.layers],
                [x.vc for x in cache.layers], [x.vn for x in cache.layers])
        for rk in kernels:
            try:
                dec = FastSpecDecoder(model, cap, cache.layers[0].q, buffers=bufs, gammas=(15,), k_ws=16,
                                      read_kernel=rk, tile_mode="v8" if rk == "cuda" else "auto")
            except Exception as e:
                print(f"decoder {rk} failed: {type(e).__name__}: {e}", flush=True)
                continue
            dec.length.fill_(L)
            dec.position.fill_(L)
            dec.token.fill_(1)
            for T in rows:
                toks = torch.full((T,), 1, dtype=torch.long, device="cuda")
                try:
                    ms = time_graph(lambda: tapped_forward(dec, toks), iters=10)
                except Exception as e:                       # kernel not available on this build
                    ms = None
                    print(f"verify {rk} T={T} failed: {type(e).__name__}: {e}", flush=True)
                res.append({"L": L, "read_kernel": rk, "T": T, "ms": ms, "synthetic_kv": True})
                print(res[-1], flush=True)
            dec.graphs.clear()
            del dec
        del cache, bufs
        gc.collect()
        torch.cuda.empty_cache()
    return res


def _wall(fn, iters=50):
    """Host wall ms per call, synchronizing after each (rounds are host-separated in generate anyway)."""
    import time
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
            torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - t0) * 1000 / iters)
    return round(best, 4)


def _graph(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g


@torch.inference_mode()
def bench_adaptive(m, k, total, depths, fp8=True, window=1024, d_max=15):
    """Adaptive-depth round (fused_round.AdaptiveTree, per-level graphs + host flag reads) forced to stop at depth D
    vs the fixed fused round graph of the same depth: wall ms per round (advance + tree, one sync per round) for
    both, so the difference is the per-level host check overhead."""
    from experiments.exp_33_long_drafter.fused_round import AdaptiveTree
    out = []
    for D in depths:
        r = DraftRound(m, window, k, D, total, fp8, fused=True)
        g_fix = _graph(r.run)
        g_adv = _graph(r.advance)
        ad = AdaptiveTree(r.rt, k, d_max, total, 0.2, force_depth=D)
        fixed_ms = _wall(g_fix.replay)
        adapt_ms = _wall(lambda: (g_adv.replay(), ad.draft()))
        out.append({"fp8": fp8, "window": window, "k": k, "T": total, "D": D, "d_max": d_max,
                    "fixed_graph_ms": time_graph(r.run), "fixed_wall_ms": fixed_ms, "adaptive_wall_ms": adapt_ms,
                    "overhead_ms": round(adapt_ms - fixed_ms, 4)})
        print(out[-1], flush=True)
        del r, g_fix, g_adv, ad
    return out


@torch.inference_mode()
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--drafter", required=True)
    ap.add_argument("--target", default=TARGET)
    ap.add_argument("--configs", default="0,3,3;0,5,5;0,7,7;1,8,8;4,6,15;4,8,15;4,10,15;8,6,15;8,8,15;2,12,15",
                    help="k,D,T;... (k = 0: greedy chain of D tokens)")
    ap.add_argument("--windows", default="1024,2048")
    ap.add_argument("--lengths", type=int, nargs="*", default=[8192, 32768, 131072, 524288, 1048576])
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 4, 6, 8, 12, 16])
    ap.add_argument("--kernels", default="wg,cuda")
    ap.add_argument("--dflash", default="")
    ap.add_argument("--fused", default="0", help="comma list of 0 / 1: reference runtime.py and / or fused_round.py")
    ap.add_argument("--fp8", default="0,1")
    ap.add_argument("--adaptive", default="", help="k,T,D1/D2/...;... adaptive-depth overhead vs fixed (fused, last "
                                                   "--fp8 value, first window)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    embed = load_target_embedding(a.target, device="cuda")
    m = LongDrafter.from_eagle(a.drafter, embed=embed, device="cuda", dtype=torch.bfloat16)
    cfgs = [tuple(int(x) for x in c.split(",")) for c in a.configs.split(";") if c]
    rep = {"gpu": torch.cuda.get_device_name(),
           "draft": bench_draft(m, cfgs, [int(w) for w in a.windows.split(",")],
                                fused=[bool(int(x)) for x in a.fused.split(",")],
                                fp8s=[bool(int(x)) for x in a.fp8.split(",")])}
    if a.adaptive:
        rep["adaptive"] = []
        for c in a.adaptive.split(";"):
            k, T, ds = c.split(",")
            rep["adaptive"] += bench_adaptive(m, int(k), int(T), [int(x) for x in ds.split("/")],
                                              fp8=bool(int(a.fp8.split(",")[-1])),
                                              window=int(a.windows.split(",")[0]))
    del m, embed
    if a.dflash:
        rep["dflash"] = bench_dflash(a.dflash, a.target, [int(w) for w in a.windows.split(",")])
    gc.collect()
    torch.cuda.empty_cache()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    if a.lengths:
        rep["verify"] = bench_verify(a.lengths, a.rows, a.kernels.split(","))
    Path(a.out).write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
