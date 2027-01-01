"""H100 kernel microbenchmarks and real Nemotron-8B 128K/1M probes for exp 31:
1. Single-pass multi_row_verify (RB=32, 64, harvest=False/True) vs exp 25 causal_kernel at T=1..16, n=128K/512K/1M.
2. 1-kernel ws_attend vs exp 24 landmark attention, and head_selective_attend vs dense.
3. Real Nemotron-8B (FP8, 4-bit TurboKV) acceptance probes at 128K and 1M:
   - Verify-harvested working-set KV (B=512, 1024, 2048, refreshed every R steps) vs Sink+Window only.
   - Training-free MLP-skipping & full-layer skipping sensitivity & acceptance (gamma=2..15).
   - Retrieval-head sensitivity calibration + held-out 1M planted-fact accuracy vs % dense KV heads.
"""
import argparse
import gc
import json
import math
import time
from pathlib import Path

import torch
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from experiments.exp_25_self_spec.causal_kernel import causal_decode
from experiments.exp_25_self_spec.fp8_rows import linear as _linear, mlp as _mlp, rms_rows
from experiments.exp_23_turbo_tree.kernel import quant_tree
from experiments.exp_31_fast_spec.verify_kernel import (
    HARVEST_BLK,
    harvest_topk_blocks,
    head_selective_attend,
    multi_row_verify,
    ws_attend,
)
from bigger_bird.attention.turbo_kv import TurboKVCache, TurboQuantizer


def _bench_graph(fn, warmup=3, iters=15):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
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
    ms = e0.elapsed_time(e1) / iters
    del g
    return ms * 1000.0  # us


@torch.inference_mode()
def run_kernel_bench(ns=(131072, 524288, 1048576)):
    dev = "cuda"
    hk, h, d = 8, 32, 128
    scale = 1.0 / math.sqrt(d)
    quant = TurboQuantizer(d, 4, dev, seed=0)
    rot = quant.rot.float().contiguous().to(dev)
    max_n = max(ns) + 32
    kc = torch.randint(0, 256, (hk, max_n, d // 2), dtype=torch.uint8, device=dev)
    kn = torch.ones((hk, max_n), dtype=torch.float16, device=dev)
    vc = torch.randint(0, 256, (hk, max_n, d // 2), dtype=torch.uint8, device=dev)
    vn = torch.ones((hk, max_n), dtype=torch.float16, device=dev)
    results = []

    for n in ns:
        cap = n + 32
        kc_s, kn_s, vc_s, vn_s = kc[:, :cap], kn[:, :cap], vc[:, :cap], vn[:, :cap]
        L_t = torch.tensor([n], dtype=torch.long, device=dev)
        mb = (n * hk * 132) / 1e6
        nblk = (cap + HARVEST_BLK - 1) // HARVEST_BLK
        bmax_buf = torch.empty((16, hk, nblk), dtype=torch.float32, device=dev)
        row = {"n": n, "MB": round(mb, 2), "verify": {}, "ws": {}, "head_selective": {}}

        for T in (1, 4, 5, 8, 12, 16):
            q = torch.randn(T, h, d, dtype=torch.bfloat16, device=dev)
            us_old = _bench_graph(lambda: causal_decode(q, kc_s, kn_s, vc_s, vn_s, quant.c_list, rot, scale=scale, length=L_t))
            us_rb64 = _bench_graph(lambda: multi_row_verify(q, kc_s, kn_s, vc_s, vn_s, quant.c_list, rot, scale=scale, length=L_t, rb=64, harvest=False))
            us_rb64_h = _bench_graph(lambda: multi_row_verify(q, kc_s, kn_s, vc_s, vn_s, quant.c_list, rot, scale=scale, length=L_t, rb=64, harvest=True, blk_max=bmax_buf[:T]))
            entry = {
                "causal_us": round(us_old, 2),
                "rb64_us": round(us_rb64, 2),
                "rb64_harvest_us": round(us_rb64_h, 2),
                "speedup": round(us_old / us_rb64, 3),
                "rb64_GBps": round(mb / (us_rb64 / 1e3), 1),
            }
            if T <= 8:
                us_rb32 = _bench_graph(lambda: multi_row_verify(q, kc_s, kn_s, vc_s, vn_s, quant.c_list, rot, scale=scale, length=L_t, rb=32, harvest=False))
                entry["rb32_us"] = round(us_rb32, 2)
            row["verify"][str(T)] = entry
            print(f"[kernel n={n} T={T:2d}] causal={us_old:7.1f}us  rb64={us_rb64:7.1f}us ({us_old/us_rb64:.2f}x, {mb/(us_rb64/1e3):.0f} GB/s)  +harvest={us_rb64_h:7.1f}us", flush=True)

        # Bit-identity verification at this n (T=16 vs T=1 at row 0 and row 15)
        q16 = torch.randn(16, h, d, dtype=torch.bfloat16, device=dev)
        o16 = multi_row_verify(q16, kc_s, kn_s, vc_s, vn_s, quant.c_list, rot, scale=scale, length=L_t, rb=64)
        o1_0 = multi_row_verify(q16[:1], kc_s, kn_s, vc_s, vn_s, quant.c_list, rot, scale=scale, length=L_t, rb=64)
        o1_15 = multi_row_verify(q16[15:16], kc_s, kn_s, vc_s, vn_s, quant.c_list, rot, scale=scale, length=L_t + 15, rb=64)
        row["bit_diff_row0"] = float((o16[0] - o1_0[0]).abs().max())
        row["bit_diff_row15"] = float((o16[15] - o1_15[0]).abs().max())

        # Working-set draft attention benchmark
        for k_ws in (0, 8, 16, 32):
            ws_b = torch.arange(2, 2 + max(k_ws, 1), dtype=torch.int32, device=dev)[None].expand(hk, -1).contiguous()
            ws_arg = ws_b if k_ws > 0 else torch.empty((hk, 0), dtype=torch.int32, device=dev)
            row["ws"][str(k_ws)] = {}
            for T in (1, 4, 8, 16):
                q = torch.randn(T, h, d, dtype=torch.bfloat16, device=dev)
                us_ws = _bench_graph(lambda: ws_attend(q, kc_s, kn_s, vc_s, vn_s, ws_arg, quant.c_list, rot, scale=scale, length=L_t, sink=128, window=256, blk_size=HARVEST_BLK))
                row["ws"][str(k_ws)][str(T)] = round(us_ws, 2)
            print(f"[ws     n={n} k_ws={k_ws:2d} ({k_ws*128:4d} tok)] T1={row['ws'][str(k_ws)]['1']:.1f}us T4={row['ws'][str(k_ws)]['4']:.1f}us T16={row['ws'][str(k_ws)]['16']:.1f}us", flush=True)

        # Head-selective sparse attention benchmark (0/8, 1/8, 2/8, 4/8, 8/8 dense heads)
        from experiments.exp_31_fast_spec.verify_kernel import split_head_ids
        ws_16 = torch.arange(2, 18, dtype=torch.int32, device=dev)[None].expand(hk, -1).contiguous()
        for n_dense in (0, 1, 2, 4, 8):
            hd = torch.tensor([1 if i < n_dense else 0 for i in range(hk)], dtype=torch.int32, device=dev)
            d_ids, s_ids = split_head_ids(hd)
            q1 = torch.randn(1, h, d, dtype=torch.bfloat16, device=dev)
            q16 = torch.randn(16, h, d, dtype=torch.bfloat16, device=dev)
            u1 = _bench_graph(lambda: head_selective_attend(q1, kc_s, kn_s, vc_s, vn_s, ws_16, hd, quant.c_list, rot, scale=scale, length=L_t, rb=64, dense_ids=d_ids, sparse_ids=s_ids))
            u16 = _bench_graph(lambda: head_selective_attend(q16, kc_s, kn_s, vc_s, vn_s, ws_16, hd, quant.c_list, rot, scale=scale, length=L_t, rb=64, dense_ids=d_ids, sparse_ids=s_ids))
            row["head_selective"][f"{n_dense}/{hk}"] = {"T1_us": round(u1, 2), "T16_us": round(u16, 2)}
            print(f"[headsp n={n} dense={n_dense}/{hk}] T1={u1:.1f}us  T16={u16:.1f}us", flush=True)

        results.append(row)
    del kc, kn, vc, vn
    gc.collect()
    torch.cuda.empty_cache()
    return results


# ------------------------------------------------------------------------------------------------ Nemotron-8B probes
class ProbeRunner:
    """Lightweight eager runner over a prefilled 4-bit TurboKV cache for measuring exact agreement,
    layer/MLP skipping sensitivity, working-set acceptance, and retrieval-head calibration on real 128K/1M prompts."""

    def __init__(self, model, cache, n_prompt):
        self.model = model
        self.layers = model.model.layers
        self.L = len(self.layers)
        cfg = model.config
        self.hk, self.h = cfg.num_key_value_heads, cfg.num_attention_heads
        self.d = cfg.hidden_size // self.h
        self.dev = model.lm_head.weight.device
        self.quant = cache.layers[0].q
        self.kc = [x.kc for x in cache.layers]
        self.kn = [x.kn for x in cache.layers]
        self.vc = [x.vc for x in cache.layers]
        self.vn = [x.vn for x in cache.layers]
        self.rot = self.quant.rot.float().contiguous().to(self.dev)
        self.edges = self.quant.edges.float().contiguous().to(self.dev)
        self.cb = self.quant.c.float().contiguous().to(self.dev)
        self.n_prompt = n_prompt
        self.cap = self.kc[0].shape[1]
        self.nblk = (self.cap + HARVEST_BLK - 1) // HARVEST_BLK
        self.scaling = [1.0 / math.sqrt(self.d)] * self.L
        self.blk_codes = torch.zeros(2, self.hk, 1, self.d // 2, dtype=torch.uint8, device=self.dev)
        self.blk_norms = torch.zeros(2, self.hk, 1, dtype=torch.float16, device=self.dev)
        self.blk_yr = torch.zeros(2, self.hk, 1, self.d, dtype=torch.float32, device=self.dev)

    @torch.inference_mode()
    def step_dense(self, tok_id, pos, write=True, harvest=False):
        """One dense 4-bit forward at slot=pos; returns (logits [V], bmax [L, hk, nblk] if harvest else None)."""
        model = self.model.model
        toks = torch.tensor([[tok_id]], dtype=torch.long, device=self.dev)
        pos_t = torch.tensor([[pos]], dtype=torch.long, device=self.dev)
        slot_t = torch.tensor([pos], dtype=torch.long, device=self.dev)
        len_t = torch.tensor([pos], dtype=torch.long, device=self.dev)
        h = model.embed_tokens(toks)
        cos, sin = model.rotary_emb(h, pos_t)
        bmax_all = torch.empty((self.L, self.hk, self.nblk), dtype=torch.float32, device=self.dev) if harvest else None
        for i, layer in enumerate(self.layers):
            base = getattr(layer.self_attn, "_rd_base", layer.self_attn)
            x = rms_rows(layer.input_layernorm, h)
            q = _linear(base.q_proj, x, True).view(1, 1, self.h, self.d).transpose(1, 2)
            k = _linear(base.k_proj, x, True).view(1, 1, self.hk, self.d).transpose(1, 2)
            v = _linear(base.v_proj, x, True).view(1, 1, self.hk, self.d).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            if write:
                quant_tree(k[0].contiguous(), v[0].contiguous(), self.rot, self.edges, self.cb,
                           self.blk_codes, self.blk_norms, self.blk_yr)
                self.kc[i].index_copy_(1, slot_t, self.blk_codes[0])
                self.kn[i].index_copy_(1, slot_t, self.blk_norms[0])
                self.vc[i].index_copy_(1, slot_t, self.blk_codes[1])
                self.vn[i].index_copy_(1, slot_t, self.blk_norms[1])
            qt = q[0].transpose(0, 1)  # [1, H, d]
            if harvest:
                bm = bmax_all[i:i + 1]  # [1, hk, nblk]
                o = multi_row_verify(qt, self.kc[i], self.kn[i], self.vc[i], self.vn[i],
                                     self.quant.c_list, self.rot, scale=self.scaling[i], length=len_t,
                                     rb=64, harvest=True, blk_max=bm)
            else:
                o = multi_row_verify(qt, self.kc[i], self.kn[i], self.vc[i], self.vn[i],
                                     self.quant.c_list, self.rot, scale=self.scaling[i], length=len_t,
                                     rb=64, harvest=False)
            h = h + _linear(base.o_proj, o.reshape(1, 1, -1), True)
            h = h + _mlp(layer.mlp, rms_rows(layer.post_attention_layernorm, h), True)
        logits = _linear(self.model.lm_head, rms_rows(model.norm, h), True)[0, 0].float()
        return logits, bmax_all

    @torch.inference_mode()
    def step_sparse(self, tok_id, pos, *, ws_blocks=None, head_dense=None, skip_mlp=(), skip_layer=(),
                    sink=128, window=256, write=False):
        """Sparse / sublayer-skipped forward at slot=pos (read-only by default if cache already has ground truth)."""
        model = self.model.model
        toks = torch.tensor([[tok_id]], dtype=torch.long, device=self.dev)
        pos_t = torch.tensor([[pos]], dtype=torch.long, device=self.dev)
        slot_t = torch.tensor([pos], dtype=torch.long, device=self.dev)
        len_t = torch.tensor([pos], dtype=torch.long, device=self.dev)
        h = model.embed_tokens(toks)
        cos, sin = model.rotary_emb(h, pos_t)
        skip_mlp_s = set(skip_mlp)
        skip_layer_s = set(skip_layer)
        for i, layer in enumerate(self.layers):
            if i in skip_layer_s:
                continue
            base = getattr(layer.self_attn, "_rd_base", layer.self_attn)
            x = rms_rows(layer.input_layernorm, h)
            q = _linear(base.q_proj, x, True).view(1, 1, self.h, self.d).transpose(1, 2)
            k = _linear(base.k_proj, x, True).view(1, 1, self.hk, self.d).transpose(1, 2)
            v = _linear(base.v_proj, x, True).view(1, 1, self.hk, self.d).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            if write:
                quant_tree(k[0].contiguous(), v[0].contiguous(), self.rot, self.edges, self.cb,
                           self.blk_codes, self.blk_norms, self.blk_yr)
                self.kc[i].index_copy_(1, slot_t, self.blk_codes[0])
                self.kn[i].index_copy_(1, slot_t, self.blk_norms[0])
                self.vc[i].index_copy_(1, slot_t, self.blk_codes[1])
                self.vn[i].index_copy_(1, slot_t, self.blk_norms[1])
            qt = q[0].transpose(0, 1)  # [1, H, d]
            ws_i = ws_blocks[i] if ws_blocks is not None else None
            if head_dense is not None:
                o = head_selective_attend(qt, self.kc[i], self.kn[i], self.vc[i], self.vn[i], ws_i,
                                          head_dense[i], self.quant.c_list, self.rot, scale=self.scaling[i],
                                          length=len_t, sink=sink, window=window, blk_size=HARVEST_BLK, rb=64)
            else:
                o = ws_attend(qt, self.kc[i], self.kn[i], self.vc[i], self.vn[i], ws_i,
                              self.quant.c_list, self.rot, scale=self.scaling[i], length=len_t,
                              sink=sink, window=window, blk_size=HARVEST_BLK)
            h = h + _linear(base.o_proj, o.reshape(1, 1, -1), True)
            if i not in skip_mlp_s:
                h = h + _mlp(layer.mlp, rms_rows(layer.post_attention_layernorm, h), True)
        logits = _linear(self.model.lm_head, rms_rows(model.norm, h), True)[0, 0].float()
        return logits


def sim_chain(agree_list, gammas=(2, 4, 6, 8, 12, 15)):
    """Exact greedy chain simulation from per-step boolean top-1 agreement list."""
    n = len(agree_list)
    out = {}
    for g in gammas:
        pos = 0
        rounds = 0
        while pos < n:
            acc = 0
            while acc < g and pos + acc < n and agree_list[pos + acc]:
                acc += 1
            pos += acc + 1
            rounds += 1
        out[str(g)] = round(n / max(rounds, 1), 3)
    return out


@torch.inference_mode()
def run_acceptance_and_sensitivity_probe(model, tok, target_len=131072, n_gen=96, prompt_cache_dir=None):
    """Run one prefill on a real Nemotron-8B prompt at target_len, generate n_gen dense greedy tokens while
    harvesting exact block-maxes, then evaluate:
      1) Working-set draft acceptance (k_ws = 0, 4, 8, 16, refresh every R=8 steps, with/without EMA)
      2) Training-free MLP-skip and full-layer-skip sensitivity & acceptance
    """
    from experiments.exp_25_self_spec.bench_turbo_self_spec import PREFILL_ATTN, build_prompts
    from bigger_bird.attention import attention as rd

    prompts = build_prompts(tok, target_len, 1, 4.0, prompt_cache_dir or "experiments/exp_25_self_spec/results/prompts")
    ids = prompts[0].to(torch.long).to(model.lm_head.weight.device)[None]
    n = ids.shape[1]
    if n > 140000 and not getattr(model, "_exp31_vs_installed", False):
        rd.install(model, "vs", **PREFILL_ATTN)
        model._exp31_vs_installed = True
    cap = n + n_gen + 32
    cache = TurboKVCache(model, cap, 4, stage_on_cpu=n > 262144)
    pos = torch.arange(n, device=ids.device)[None]
    t0 = time.perf_counter()
    out = model(input_ids=ids, position_ids=pos, past_key_values=cache, use_cache=True, logits_to_keep=1)
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t0
    first_tok = int(out.logits[0, -1].argmax())
    del out
    cache.after_prefill()
    print(f"[probe n={n}] prefill={prefill_s:.1f}s first_tok={first_tok}", flush=True)

    runner = ProbeRunner(model, cache, n)
    # 1. Generate dense reference trace & harvest block-maxes at every step (stored on CPU to save VRAM)
    trace = [first_tok]
    bmax_trace = []
    cur = first_tok
    for s in range(n_gen):
        logits, bm = runner.step_dense(cur, n + s, write=True, harvest=True)
        nxt = int(logits.argmax())
        trace.append(nxt)
        bmax_trace.append(bm.half().cpu())  # [L, hk, nblk] fp16 on CPU
        cur = nxt
    print(f"[probe n={n}] generated {n_gen} ref tokens: {tok.decode(trace[:40])!r}", flush=True)

    # 2. Evaluate working-set draft views (teacher-forced on exact dense prefix; refresh WS every R steps!)
    ws_results = {}
    for name, k_ws, refresh, ema in [
        ("sink128+win256 (k=0)", 0, 1, 0.0),
        ("ws k=4 (512 tok) refresh=8", 4, 8, 0.0),
        ("ws k=8 (1024 tok) refresh=8", 8, 8, 0.0),
        ("ws k=8 (1024 tok) refresh=8 ema=0.85", 8, 8, 0.85),
        ("ws k=16 (2048 tok) refresh=8", 16, 8, 0.0),
        ("ws k=16 (2048 tok) refresh=8 ema=0.85", 16, 8, 0.85),
        ("ws k=16 (2048 tok) refresh=16 ema=0.85", 16, 16, 0.85),
    ]:
        agree1, agree2 = [], []
        ws_cur = None
        ema_scores = None
        for s in range(n_gen):
            if k_ws > 0 and (s % refresh == 0):
                # Use block-max harvested from the PREVIOUS verified token (s-1, or s=0's own first verify)
                src = bmax_trace[max(s - 1, 0)].float().to(runner.dev)
                if ema > 0 and ema_scores is not None:
                    ema_scores = torch.maximum(ema_scores * ema, src)
                else:
                    ema_scores = src
                ws_cur = harvest_topk_blocks(ema_scores, n + s, k_ws, sink=128, window=256, blk_size=HARVEST_BLK)
            logits = runner.step_sparse(trace[s], n + s, ws_blocks=ws_cur, sink=128, window=256)
            top2 = logits.topk(2).indices.tolist()
            tgt = trace[s + 1]
            agree1.append(top2[0] == tgt)
            agree2.append(tgt in top2)
        a1 = sum(agree1) / len(agree1)
        a2 = sum(agree2) / len(agree2)
        chains = sim_chain(agree1)
        ws_results[name] = {"top1": round(a1, 4), "top2": round(a2, 4), "chain": chains}
        print(f"  [{name:40s}] top1={a1:.3f} top2={a2:.3f} chains={chains}", flush=True)

    # 3. Calibrate training-free MLP-skip & layer-skip sensitivity on first 4 positions (leave-one-out KL/logit shift!)
    # Use ws k=16 at step 0
    ws0 = harvest_topk_blocks(bmax_trace[0].float().to(runner.dev), n, 16, sink=128, window=256, blk_size=HARVEST_BLK)
    cal_pos = [0, 8, 16, 24]
    ref_cal = [runner.step_sparse(trace[s], n + s, ws_blocks=ws0, sink=128, window=256) for s in cal_pos]
    mlp_sens, layer_sens = [], []
    for li in range(runner.L):
        # Never skip layer 0 or layer 31 (embedding/output boundary)
        if li in (0, runner.L - 1):
            mlp_sens.append((1e9, li))
            layer_sens.append((1e9, li))
            continue
        dm = sum((runner.step_sparse(trace[s], n + s, ws_blocks=ws0, skip_mlp=(li,)) - ref_cal[k]).abs().mean().item()
                 for k, s in enumerate(cal_pos)) / len(cal_pos)
        dl = sum((runner.step_sparse(trace[s], n + s, ws_blocks=ws0, skip_layer=(li,)) - ref_cal[k]).abs().mean().item()
                 for k, s in enumerate(cal_pos)) / len(cal_pos)
        mlp_sens.append((dm, li))
        layer_sens.append((dl, li))
    mlp_order = [li for _, li in sorted(mlp_sens)]
    layer_order = [li for _, li in sorted(layer_sens)]
    print(f"  MLP skip order (least sensitive first): {mlp_order[:20]}", flush=True)
    print(f"  Layer skip order (least sensitive first): {layer_order[:16]}", flush=True)

    # Evaluate MLP-skip & layer-skip combined with WS k=16 (refresh=8, ema=0.85)
    skip_results = {}
    for label, sm, sl in [
        ("ws16 + skip 4 MLPs", mlp_order[:4], ()),
        ("ws16 + skip 8 MLPs", mlp_order[:8], ()),
        ("ws16 + skip 12 MLPs", mlp_order[:12], ()),
        ("ws16 + skip 16 MLPs", mlp_order[:16], ()),
        ("ws16 + skip 20 MLPs", mlp_order[:20], ()),
        ("ws16 + skip 4 layers", (), layer_order[:4]),
        ("ws16 + skip 8 layers", (), layer_order[:8]),
        ("ws16 + skip 12 layers", (), layer_order[:12]),
    ]:
        agree1, agree2 = [], []
        ema_scores = None
        ws_cur = None
        for s in range(n_gen):
            if s % 8 == 0:
                src = bmax_trace[max(s - 1, 0)].float().to(runner.dev)
                ema_scores = src if ema_scores is None else torch.maximum(ema_scores * 0.85, src)
                ws_cur = harvest_topk_blocks(ema_scores, n + s, 16, sink=128, window=256, blk_size=HARVEST_BLK)
            logits = runner.step_sparse(trace[s], n + s, ws_blocks=ws_cur, skip_mlp=sm, skip_layer=sl)
            top2 = logits.topk(2).indices.tolist()
            tgt = trace[s + 1]
            agree1.append(top2[0] == tgt)
            agree2.append(tgt in top2)
        a1, a2 = sum(agree1) / len(agree1), sum(agree2) / len(agree2)
        chains = sim_chain(agree1)
        skip_results[label] = {"top1": round(a1, 4), "top2": round(a2, 4), "chain": chains,
                               "skipped_mlps": list(sm), "skipped_layers": list(sl)}
        print(f"  [{label:28s}] top1={a1:.3f} top2={a2:.3f} chains={chains}", flush=True)

    del cache, runner, bmax_trace
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "n": n, "prefill_s": round(prefill_s, 2), "n_gen": n_gen,
        "ws": ws_results, "skip": skip_results,
        "mlp_order": mlp_order, "layer_order": layer_order,
    }


@torch.inference_mode()
def run_retrieval_head_probe(model, tok, target_bytes=4848732, n_cal=1, n_eval=3):
    """Prototype B probe on REAL 1M planted-fact prompts (eval_facts.py task):
    1) Calibrate per-(layer, kv_head) retrieval scores on `n_cal` 1M prompt (4 planted facts at 15/35/55/80%):
       score(layer, kv_head) = mean over the 4 facts of (blk_max at fact's block - median blk_max).
    2) Evaluate held-out `n_eval` 1M prompts (4*n_eval facts + n_eval needles) keeping only top P% of KV heads
       dense 1M (P = 100%, 35%, 25%, 20%, 15%, 10%, 0%), with non-dense heads using sink+window(512)+WS(1024).
    """
    from experiments.exp_21_kascade.eval_facts import ATTN, OUT as FACTS_OUT, hit
    from experiments.exp_21_kascade.eval_decode import turn_suffix
    from bigger_bird.attention import attention as rd

    if not getattr(model, "_exp31_vs_installed", False):
        rd.install(model, "vs", **ATTN)
        model._exp31_vs_installed = True

    gc_eos = model.generation_config.eos_token_id
    eos = {tok.eos_token_id, *([gc_eos] if isinstance(gc_eos, int) else (gc_eos or []))}
    pt_path = FACTS_OUT / f"prompts_mk1_{target_bytes}_5_25_10.pt"
    rows = torch.load(pt_path)
    dev = model.lm_head.weight.device

    # Step 1: Calibration on prompt 0
    cal_row = rows[0]
    cal_facts = cal_row["facts"]
    cal_ids = cal_row["facts_ids"].long()[None].to(dev)
    n0 = cal_ids.shape[1]
    cache = TurboKVCache(model, n0 + 512, 4, stage_on_cpu=n0 > 262144)
    pos = torch.arange(n0, device=dev)[None]
    out = model(input_ids=cal_ids, position_ids=pos, past_key_values=cache, use_cache=True, logits_to_keep=1)
    first_tok = int(out.logits[0, -1].argmax())
    del out
    cache.after_prefill()
    runner = ProbeRunner(model, cache, n0)

    # Locate approximate block index of each planted fact via depth * n0 // HARVEST_BLK (+- 8 blocks window)
    head_scores = torch.zeros(runner.L, runner.hk, dtype=torch.float32, device=dev)
    cur_pos = n0
    last_tok = first_tok
    for depth, question, answer in cal_facts:
        end_turn, suffix = turn_suffix(tok, question)
        q_ids = ([] if last_tok in eos else tok(end_turn, add_special_tokens=False)["input_ids"]) + \
                tok(suffix, add_special_tokens=False)["input_ids"]
        for qi in q_ids[:-1]:
            runner.step_dense(qi, cur_pos, write=True, harvest=False)
            cur_pos += 1
        # Harvest on the final ":" token of the question (the exact query that retrieves the fact!)
        logits, bm = runner.step_dense(q_ids[-1], cur_pos, write=True, harvest=True)
        cur_pos += 1
        last_tok = int(logits.argmax())
        # Measure margin of blocks near depth*n0 over the global median
        est_blk = int(depth * n0) // HARVEST_BLK
        lo_b = max(1, est_blk - 16)
        hi_b = min(n0 // HARVEST_BLK - 4, est_blk + 16)
        med = bm[:, :, 1:n0 // HARVEST_BLK - 4].median(dim=-1).values
        peak = bm[:, :, lo_b:hi_b].amax(dim=-1)
        head_scores += (peak - med)
    head_scores /= len(cal_facts)
    flat_scores = head_scores.view(-1)
    order = torch.argsort(flat_scores, descending=True).tolist()
    print(f"[head_cal n={n0}] top-16 retrieval heads (layer,kv): {[(idx // runner.hk, idx % runner.hk) for idx in order[:16]]}", flush=True)
    print(f"[head_cal] top score={flat_scores[order[0]]:.2f}, p20={flat_scores[order[51]]:.2f}, median={flat_scores[order[128]]:.2f}", flush=True)
    del cache, runner
    gc.collect()
    torch.cuda.empty_cache()

    # Step 2: Held-out evaluation across dense head fractions
    fracs = [1.0, 0.35, 0.25, 0.20, 0.15, 0.10, 0.0]
    acc = {str(f): {"facts_hit": 0, "facts_tot": 0, "needle_hit": 0, "needle_tot": 0} for f in fracs}
    for j in range(n_eval):
        row = rows[n_cal + j]
        facts = row["facts"]
        ids = row["facts_ids"].long()[None].to(dev)
        n = ids.shape[1]
        cache = TurboKVCache(model, n + 512, 4, stage_on_cpu=n > 262144)
        pos = torch.arange(n, device=dev)[None]
        out = model(input_ids=ids, position_ids=pos, past_key_values=cache, use_cache=True, logits_to_keep=1)
        first_tok = int(out.logits[0, -1].argmax())
        del out
        cache.after_prefill()
        runner = ProbeRunner(model, cache, n)
        # Note: evaluate each frac starting from the exact same prefilled cache!
        for f in fracs:
            k_dense = int(round(f * runner.L * runner.hk))
            hd = torch.zeros(runner.L * runner.hk, dtype=torch.int32, device=dev)
            if k_dense > 0:
                hd[order[:k_dense]] = 1
            hd = hd.view(runner.L, runner.hk)
            cur_pos = n
            # Answer needle (16 tokens max)
            ans_toks = [first_tok]
            tok_in = first_tok
            for _ in range(15):
                if tok_in in eos:
                    break
                if f == 1.0:
                    logits, _ = runner.step_dense(tok_in, cur_pos, write=True, harvest=False)
                else:
                    logits = runner.step_sparse(tok_in, cur_pos, ws_blocks=None, head_dense=hd, sink=128, window=512, write=True)
                tok_in = int(logits.argmax())
                ans_toks.append(tok_in)
                cur_pos += 1
            n_out = tok.decode(ans_toks)
            acc[str(f)]["needle_tot"] += 1
            acc[str(f)]["needle_hit"] += int(hit(n_out, str(row["answer"])))
            last_tok = ans_toks[-1]
            # Answer 4 follow-up facts
            for depth, question, answer in facts:
                end_turn, suffix = turn_suffix(tok, question)
                q_ids = ([] if last_tok in eos else tok(end_turn, add_special_tokens=False)["input_ids"]) + \
                        tok(suffix, add_special_tokens=False)["input_ids"]
                for qi in q_ids:
                    if f == 1.0:
                        logits, _ = runner.step_dense(qi, cur_pos, write=True, harvest=False)
                    else:
                        logits = runner.step_sparse(qi, cur_pos, ws_blocks=None, head_dense=hd, sink=128, window=512, write=True)
                    cur_pos += 1
                f_toks = [int(logits.argmax())]
                tok_in = f_toks[0]
                for _ in range(18):
                    if tok_in in eos:
                        break
                    if f == 1.0:
                        logits, _ = runner.step_dense(tok_in, cur_pos, write=True, harvest=False)
                    else:
                        logits = runner.step_sparse(tok_in, cur_pos, ws_blocks=None, head_dense=hd, sink=128, window=512, write=True)
                    tok_in = int(logits.argmax())
                    f_toks.append(tok_in)
                    cur_pos += 1
                f_out = tok.decode(f_toks)
                acc[str(f)]["facts_tot"] += 1
                acc[str(f)]["facts_hit"] += int(hit(f_out, answer))
                last_tok = f_toks[-1]
        print(f"[head_eval prompt {j+1}/{n_eval} n={n}] " + " ".join(
            f"p={f}:{acc[str(f)]['facts_hit']}/{acc[str(f)]['facts_tot']}" for f in fracs), flush=True)
        del cache, runner
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "head_order": [(idx // 8, idx % 8) for idx in order],
        "top_scores": [round(float(flat_scores[i]), 3) for i in order[:32]],
        "accuracy": acc,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-model", action="store_true")
    ap.add_argument("--probe-lens", type=int, nargs="+", default=[131072, 1048576])
    ap.add_argument("--n-gen", type=int, default=64)
    ap.add_argument("--head-eval", type=int, default=3)
    ap.add_argument("--head-bytes", type=int, default=4848732)
    a = ap.parse_args()

    report = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
    report["kernels"] = run_kernel_bench()

    if not a.skip_model:
        from experiments.exp_21_kascade.common import load_model, load_tok
        from bigger_bird.runtime.fp8 import install_fp8
        tok = load_tok()
        model = load_model()
        install_fp8(model)
        report["probes"] = []
        for plen in a.probe_lens:
            report["probes"].append(run_acceptance_and_sensitivity_probe(model, tok, target_len=plen, n_gen=a.n_gen))
        if a.head_eval > 0:
            report["retrieval_heads"] = run_retrieval_head_probe(model, tok, target_bytes=a.head_bytes, n_cal=1, n_eval=a.head_eval)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(report, f, indent=1)
    print(f"Saved report to {a.out}", flush=True)


if __name__ == "__main__":
    main()
