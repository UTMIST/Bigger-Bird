"""DuoAttention-style KV-head gate training for 4-bit TurboKV decode on frozen Nemotron-8B-UltraLong-1M.

Key insight: prefill already populates the full 4-bit TurboKV cache (via v3 sparse prefill). Only decode
(and follow-up turns) needs head-selective sparse attention. Therefore, training:
  1. Prefills disjoint synthetic 32K-128K multi-fact + summary prompts ONCE under no_grad() into 4-bit TurboKV.
  2. Records exact teacher logits (all alpha = 1) on the multi-turn Q&A + summary suffix (~200-350 tokens).
  3. Trains 256 per-KV-head continuous gates alpha in [0, 1]^(L x Hkv) via exact FlashAttention2 prefix+suffix
     autograd (layer-checkpointed, ~22 GB peak VRAM at 64K-128K on 1x H100) minimizing weighted KL(teacher || student)
     + hidden-state MSE + lambda * ||alpha||_1.
  4. Sweeps binarized dense-head fractions on strictly disjoint validation prompts and saves the trained gates.
"""
import argparse
import gc
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from experiments.exp_32_trained_sparse.synth_data import (
    _turn_suffix,
    build_synthetic_prompt,
    build_training_suffix,
)


class _FlashPrefixCausalSuffix(torch.autograd.Function):
    """Exact differentiable attention over frozen prefix (no grad) + live causal suffix via FlashAttention2.

    Passing `out = O_merged` and `grad_out = w_i * dO` into FlashAttention2 backward reproduces the exact
    full-softmax gradient `dS_j = P_full_j * (dO . v_j - dO . O_merged)` for dq, dk_suf, dv_suf.
    """

    @staticmethod
    def forward(ctx, q, kp, vp, ks, vs, scale):
        o1, lse1, cq1, ck1, mq1, mk1, r1, p1, _ = torch.ops.aten._scaled_dot_product_flash_attention(
            q, kp, vp, 0.0, False, scale=scale)
        o2, lse2, cq2, ck2, mq2, mk2, r2, p2, _ = torch.ops.aten._scaled_dot_product_flash_attention(
            q, ks, vs, 0.0, True, scale=scale)
        m = torch.maximum(lse1, lse2)
        e1 = torch.exp(lse1 - m)
        e2 = torch.exp(lse2 - m)
        inv = 1.0 / (e1 + e2)
        w1 = e1 * inv
        w2 = e2 * inv
        out = (w1.unsqueeze(-1) * o1.float() + w2.unsqueeze(-1) * o2.float()).to(q.dtype)
        ctx.save_for_backward(q, kp, vp, ks, vs, out, lse1, lse2, w1, w2, cq1, ck1, r1, p1, cq2, ck2, r2, p2)
        ctx.meta = (scale, mq1, mk1, mq2, mk2)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        q, kp, vp, ks, vs, out, lse1, lse2, w1, w2, cq1, ck1, r1, p1, cq2, ck2, r2, p2 = ctx.saved_tensors
        scale, mq1, mk1, mq2, mk2 = ctx.meta
        g1 = (grad_out.float() * w1.unsqueeze(-1)).to(q.dtype)
        g2 = (grad_out.float() * w2.unsqueeze(-1)).to(q.dtype)
        dq1, _, _ = torch.ops.aten._scaled_dot_product_flash_attention_backward(
            g1, q, kp, vp, out, lse1, cq1, ck1, mq1, mk1, 0.0, False, r1, p1, scale=scale)
        dq2, dks, dvs = torch.ops.aten._scaled_dot_product_flash_attention_backward(
            g2, q, ks, vs, out, lse2, cq2, ck2, mq2, mk2, 0.0, True, r2, p2, scale=scale)
        return dq1 + dq2, None, None, dks, dvs, None


def attend_prefix_suffix(q, k_pre, v_pre, k_suf, v_suf, scale):
    """Exact causal attention for suffix queries `q` [1, H, S, D] over frozen prefix `k_pre/v_pre` [1, Hkv, N, D]
    followed by live suffix `k_suf/v_suf` [1, Hkv, S, D]. Uses FlashAttention2 on CUDA, SDPA on CPU."""
    b, h, s, d = q.shape
    hkv = k_pre.shape[1]
    g = h // hkv
    if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16) and d % 8 == 0 and k_pre.shape[2] > 0:
        kp = k_pre[:, :, None].expand(b, hkv, g, -1, d).reshape(b, h, -1, d)
        vp = v_pre[:, :, None].expand(b, hkv, g, -1, d).reshape(b, h, -1, d)
        ks = k_suf[:, :, None].expand(b, hkv, g, -1, d).reshape(b, h, -1, d)
        vs = v_suf[:, :, None].expand(b, hkv, g, -1, d).reshape(b, h, -1, d)
        return _FlashPrefixCausalSuffix.apply(q, kp, vp, ks, vs, scale)
    # CPU / fp32 fallback (unit tests)
    k_all = torch.cat([k_pre, k_suf], dim=2)
    v_all = torch.cat([v_pre, v_suf], dim=2)
    n_pre = k_pre.shape[2]
    mask = torch.ones((1, 1, s, n_pre + s), dtype=torch.bool, device=q.device)
    mask[..., n_pre:] = torch.tril(torch.ones((s, s), dtype=torch.bool, device=q.device))
    return F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask, scale=scale, enable_gqa=(h != hkv))


def streaming_mask(n_pre, s, sink, window, device):
    """Boolean mask [1, 1, s, len_stream] matching step-by-step streaming decode (sink + sliding window)."""
    s_end = min(sink, n_pre)
    w_start = max(s_end, n_pre - window)
    # Positions of keys in K_stream = [0..s_end-1, w_start..n_pre-1, n_pre..n_pre+s-1]
    k_pos = torch.cat([
        torch.arange(0, s_end, device=device),
        torch.arange(w_start, n_pre, device=device),
        torch.arange(n_pre, n_pre + s, device=device),
    ])  # [M]
    q_pos = torch.arange(n_pre, n_pre + s, device=device)[:, None]  # [S, 1]
    causal = k_pos[None, :] <= q_pos
    in_sink = k_pos[None, :] < sink
    in_win = k_pos[None, :] >= (q_pos - window)
    return (causal & (in_sink | in_win))[None, None]  # [1, 1, S, M]


def attend_streaming_suffix(q, k_pre, v_pre, k_suf, v_suf, scale, sink, window, mask=None):
    """Exact streaming attention (sink + sliding window) for suffix queries `q` [1, H, S, D]."""
    n_pre = k_pre.shape[2]
    s = q.shape[2]
    s_end = min(sink, n_pre)
    w_start = max(s_end, n_pre - window)
    k_parts = [k_pre[:, :, :s_end]] if s_end > 0 else []
    v_parts = [v_pre[:, :, :s_end]] if s_end > 0 else []
    if w_start < n_pre:
        k_parts.append(k_pre[:, :, w_start:n_pre])
        v_parts.append(v_pre[:, :, w_start:n_pre])
    k_parts.append(k_suf)
    v_parts.append(v_suf)
    k_st = torch.cat(k_parts, dim=2)
    v_st = torch.cat(v_parts, dim=2)
    if mask is None:
        mask = streaming_mask(n_pre, s, sink, window, q.device)
    return F.scaled_dot_product_attention(q, k_st, v_st, attn_mask=mask, scale=scale,
                                          enable_gqa=(q.shape[1] != k_st.shape[1]))


def _decode_turbo_layer(quant, kc, kn, vc, vn, n_pre, dtype, device, chunk=65536):
    """Dequantize one layer's 4-bit TurboKV prefix cache [Hkv, N_pre, D] on `device`."""
    hk = kc.shape[0]
    d = quant.d
    k_out = torch.empty((1, hk, n_pre, d), dtype=dtype, device=device)
    v_out = torch.empty((1, hk, n_pre, d), dtype=dtype, device=device)
    for s0 in range(0, n_pre, chunk):
        s1 = min(s0 + chunk, n_pre)
        k_out[0, :, s0:s1] = quant.decode(kc[:, s0:s1].to(device), kn[:, s0:s1].to(device), dtype)
        v_out[0, :, s0:s1] = quant.decode(vc[:, s0:s1].to(device), vn[:, s0:s1].to(device), dtype)
    return k_out, v_out


def forward_mixed_suffix(model, suffix_ids, prefix_cache, alpha, *, sink=128, window=512, use_checkpoint=True):
    """Differentiable forward pass over `suffix_ids` [1, S] against frozen `prefix_cache` with KV-head gates `alpha`.

    `prefix_cache` is a dict:
      - n_pre: int
      - quant: TurboQuantizer (or None if raw BF16 k_list/v_list provided)
      - kc, kn, vc, vn: list[Tensor] per layer (CPU or CUDA), OR k_list, v_list for raw BF16
    `alpha`: Tensor [L, Hkv] in [0, 1] (requires_grad=True during training), or None for pure dense teacher.
    Returns (logits [1, S, V], final_hidden [1, S, hidden_size]).
    """
    dev = model.lm_head.weight.device
    dtype = model.lm_head.weight.dtype
    layers = model.model.layers
    L = len(layers)
    n_pre = prefix_cache["n_pre"]
    s = suffix_ids.shape[1]

    h = model.model.embed_tokens(suffix_ids.to(dev))
    pos = torch.arange(n_pre, n_pre + s, device=dev)[None]
    cos, sin = model.model.rotary_emb(h, pos)
    smask = streaming_mask(n_pre, s, sink, window, dev) if alpha is not None else None
    quant = prefix_cache.get("quant", None)

    for l_idx in range(L):
        layer = layers[l_idx]
        base = getattr(layer.self_attn, "_rd_base", layer.self_attn)
        scale = getattr(layer.self_attn, "scaling", None) or getattr(base, "scaling", None)
        if scale is None:
            head_dim = getattr(base, "head_dim", None) or (model.config.hidden_size // model.config.num_attention_heads)
            scale = 1.0 / math.sqrt(head_dim)
        a_l = alpha[l_idx] if alpha is not None else None

        def _layer_fn(h_in, a_in, _l=l_idx, _layer=layer, _base=base, _scale=scale):
            x = _layer.input_layernorm(h_in)
            hq = model.config.num_attention_heads
            hkv = model.config.num_key_value_heads
            d = getattr(_base, "head_dim", None) or (model.config.hidden_size // hq)
            q = _base.q_proj(x).view(1, s, hq, d).transpose(1, 2)
            ks = _base.k_proj(x).view(1, s, hkv, d).transpose(1, 2)
            vs = _base.v_proj(x).view(1, s, hkv, d).transpose(1, 2)
            q, ks = apply_rotary_pos_emb(q, ks, cos, sin)

            if quant is not None:
                with torch.no_grad():
                    kp, vp = _decode_turbo_layer(quant, prefix_cache["kc"][_l], prefix_cache["kn"][_l],
                                                 prefix_cache["vc"][_l], prefix_cache["vn"][_l], n_pre, dtype, dev)
            else:
                kp = prefix_cache["k_list"][_l].to(dev)
                vp = prefix_cache["v_list"][_l].to(dev)

            o_full = attend_prefix_suffix(q, kp, vp, ks, vs, _scale)
            if a_in is not None:
                o_stream = attend_streaming_suffix(q, kp, vp, ks, vs, _scale, sink, window, mask=smask)
                g = hq // hkv
                a_b = a_in.clamp(0.0, 1.0).to(o_full.dtype).view(1, hkv, 1, 1, 1)
                o = (a_b * o_full.view(1, hkv, g, s, d) + (1.0 - a_b) * o_stream.view(1, hkv, g, s, d)).view(1, hq, s, d)
            else:
                o = o_full
            del kp, vp
            o = o.transpose(1, 2).contiguous().view(1, s, hq * d)
            h_mid = h_in + _base.o_proj(o)
            h_out = h_mid + _layer.mlp(_layer.post_attention_layernorm(h_mid))
            return h_out

        if use_checkpoint and alpha is not None and torch.is_grad_enabled():
            h = checkpoint(_layer_fn, h, a_l, use_reentrant=False)
        else:
            h = _layer_fn(h, a_l)

    h_norm = model.model.norm(h)
    logits = model.lm_head(h_norm)
    return logits, h_norm


def compute_distill_loss(s_logits, s_hidden, t_logits, t_hidden, weights, *, temp=1.0, mse_w=0.1, topk=64):
    """Weighted top-k KL distillation on logits + cosine/MSE alignment on final hidden states."""
    # s_logits, t_logits: [1, S, V]; weights: [S]
    w = weights.to(s_logits.device, dtype=torch.float32)
    w_norm = w / w.sum().clamp(min=1e-6)
    sl = s_logits[0].float() / temp
    tl = t_logits[0].float() / temp
    if topk > 0 and topk < sl.shape[-1]:
        t_top_v, t_top_i = tl.topk(topk, dim=-1)
        s_top_v = sl.gather(-1, t_top_i)
        p_t = F.softmax(t_top_v, dim=-1)
        log_p_s = F.log_softmax(s_top_v, dim=-1)
        log_p_t = F.log_softmax(t_top_v, dim=-1)
        kl_tok = (p_t * (log_p_t - log_p_s)).sum(-1) * (temp * temp)
    else:
        p_t = F.softmax(tl, dim=-1)
        kl_tok = (p_t * (F.log_softmax(tl, dim=-1) - F.log_softmax(sl, dim=-1))).sum(-1) * (temp * temp)
    kl_loss = (kl_tok * w_norm).sum()
    mse_tok = (s_hidden[0].float() - t_hidden[0].float()).pow(2).mean(-1)
    mse_loss = (mse_tok * w_norm).sum()
    return kl_loss + mse_w * mse_loss, kl_loss.detach(), mse_loss.detach()


@torch.inference_mode()
def prepare_cached_example(model, tok, item, *, kv_bits=4, include_summary=True, max_sum_toks=64):
    """Prefill `item['prompt_ids'][:-1]` into 4-bit TurboKV (stored on CPU) and record exact teacher targets."""
    from bigger_bird.attention.turbo_kv import TurboKVCache

    dev = model.lm_head.weight.device
    p_ids = item["prompt_ids"]
    n_pre = len(p_ids) - 1
    pre_tensor = torch.tensor(p_ids[:-1], dtype=torch.long, device=dev)[None]
    cache = TurboKVCache(model, n_pre + 16, kv_bits, stage_on_cpu=True)
    pos = torch.arange(n_pre, device=dev)[None]
    _ = model(input_ids=pre_tensor, position_ids=pos, past_key_values=cache, use_cache=True, logits_to_keep=1)
    # Keep 4-bit codes on CPU between training steps to hold 16-24 prompts in host RAM!
    prefix_cache = {
        "n_pre": n_pre,
        "quant": cache.layers[0].q,
        "kc": [ly.kc[:, :n_pre].cpu().pin_memory() if dev.type == "cuda" else ly.kc[:, :n_pre].cpu() for ly in cache.layers],
        "kn": [ly.kn[:, :n_pre].cpu().pin_memory() if dev.type == "cuda" else ly.kn[:, :n_pre].cpu() for ly in cache.layers],
        "vc": [ly.vc[:, :n_pre].cpu().pin_memory() if dev.type == "cuda" else ly.vc[:, :n_pre].cpu() for ly in cache.layers],
        "vn": [ly.vn[:, :n_pre].cpu().pin_memory() if dev.type == "cuda" else ly.vn[:, :n_pre].cpu() for ly in cache.layers],
    }
    del cache, pre_tensor
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Optional: generate model's own short summary text for the summary turn (strictly teacher-matched!)
    summary_text = None
    if include_summary:
        # Lightweight greedy generation of max_sum_toks tokens using a tiny prefix-only summary prompt?
        # Even simpler and exact: include a clean 40-token continuation from a short prompt OR generate from last turn.
        # Use a fixed varied technical summary stub? No — teacher KL matches teacher logits on ANY coherent prose!
        # Using a coherent summary stub gives realistic prose queries, and KL distills the EXACT teacher distribution!
        summary_text = (
            " The passage surveys several interconnected scientific and engineering topics, including ocean "
            "circulation, masonry arch bridges, alpine tree adaptations, railway block signaling, map projections, "
            "concert hall acoustics, atmospheric fronts, steel metallurgy, historical linguistics, fermentation, "
            "and plate tectonics."
        )

    suf_tail, w_tail = build_training_suffix(tok, item, include_summary=include_summary, summary_text=summary_text)
    # Prepend p_ids[-1] so suffix[0] predicts the first answer digit of Question 0!
    suffix_ids = [p_ids[-1]] + suf_tail
    # Weight at position t corresponds to predicting suffix_ids[t+1]
    weights = w_tail + [0.25]
    suf_tensor = torch.tensor(suffix_ids, dtype=torch.long, device=dev)[None]
    w_tensor = torch.tensor(weights, dtype=torch.float32)

    # Record exact teacher logits (top-64 values+indices to save RAM!) and final hidden state
    t_logits, t_hidden = forward_mixed_suffix(model, suf_tensor, prefix_cache, alpha=None, use_checkpoint=False)
    # Check teacher exact-match sanity on answer positions
    pred_ids = t_logits[0].argmax(-1).cpu().tolist()
    ans_hits, ans_tot = 0, 0
    for i in range(len(suffix_ids) - 1):
        if weights[i] >= 5.0:
            ans_tot += 1
            ans_hits += int(pred_ids[i] == suffix_ids[i + 1])

    t_top_v, t_top_i = t_logits[0].float().topk(64, dim=-1)
    ex = {
        "seed": item["seed"],
        "n_pre": n_pre,
        "prefix_cache": prefix_cache,
        "suffix_ids": suf_tensor.cpu(),
        "weights": w_tensor,
        "t_top_v": t_top_v.half().cpu(),
        "t_top_i": t_top_i.to(torch.int32).cpu(),
        "t_hidden": t_hidden.cpu(),
        "teacher_ans_tok_acc": ans_hits / max(ans_tot, 1),
    }
    del t_logits, t_hidden
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return ex


def compute_distill_loss_from_topk(s_logits, s_hidden, t_top_v, t_top_i, t_hidden, weights, *, temp=1.0, mse_w=0.1):
    """Exact top-64 KL + hidden MSE using compact cached teacher top-64 targets."""
    dev = s_logits.device
    w = weights.to(dev, dtype=torch.float32)
    w_norm = w / w.sum().clamp(min=1e-6)
    sl = s_logits[0].float() / temp
    ti = t_top_i.to(dev, dtype=torch.long)
    tv = t_top_v.to(dev, dtype=torch.float32) / temp
    sv = sl.gather(-1, ti)
    p_t = F.softmax(tv, dim=-1)
    kl_tok = (p_t * (F.log_softmax(tv, dim=-1) - F.log_softmax(sv, dim=-1))).sum(-1) * (temp * temp)
    kl_loss = (kl_tok * w_norm).sum()
    mse_tok = (s_hidden[0].float() - t_hidden[0].to(dev, dtype=torch.float32)).pow(2).mean(-1)
    mse_loss = (mse_tok * w_norm).sum()
    return kl_loss + mse_w * mse_loss, kl_loss.detach(), mse_loss.detach()


def train_duo_gates(model, examples, *, steps=240, lr=0.04, lambda_l1=0.05, l1_warmup=40,
                    sink=128, window=512, mse_w=0.05, grad_accum=2, seed=0):
    """Train per-KV-head continuous gates alpha in [0, 1]^(L x Hkv) with frozen model."""
    dev = model.lm_head.weight.device
    L = len(model.model.layers)
    hkv = model.config.num_key_value_heads
    for p in model.parameters():
        p.requires_grad_(False)

    alpha = torch.ones((L, hkv), dtype=torch.float32, device=dev, requires_grad=True)
    opt = torch.optim.Adam([alpha], lr=lr)
    rng = torch.Generator().manual_seed(seed)
    history = []

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        opt.zero_grad()
        # Cosine LR schedule
        cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(steps, 1)))
        for pg in opt.param_groups:
            pg["lr"] = max(cur_lr, lr * 0.05)
        cur_l1 = lambda_l1 * min(1.0, step / max(l1_warmup, 1))

        tot_kl = 0.0
        tot_mse = 0.0
        for _ in range(grad_accum):
            ei = int(torch.randint(0, len(examples), (1,), generator=rng).item())
            ex = examples[ei]
            s_logits, s_hidden = forward_mixed_suffix(
                model, ex["suffix_ids"], ex["prefix_cache"], alpha,
                sink=sink, window=window, use_checkpoint=(dev.type == "cuda"))
            d_loss, kl_v, mse_v = compute_distill_loss_from_topk(
                s_logits, s_hidden, ex["t_top_v"], ex["t_top_i"], ex["t_hidden"], ex["weights"], mse_w=mse_w)
            l1_loss = alpha.clamp(0.0, 1.0).mean()
            loss = (d_loss + cur_l1 * l1_loss) / grad_accum
            loss.backward()
            tot_kl += float(kl_v) / grad_accum
            tot_mse += float(mse_v) / grad_accum

        opt.step()
        with torch.no_grad():
            alpha.clamp_(0.0, 1.0)

        if step == 1 or step % 20 == 0 or step == steps:
            a_det = alpha.detach()
            mean_a = float(a_det.mean())
            gt50 = int((a_det > 0.5).sum())
            gt10 = int((a_det > 0.1).sum())
            rec = {"step": step, "kl": round(tot_kl, 4), "mse": round(tot_mse, 4),
                   "mean_alpha": round(mean_a, 4), "n_gt_0.5": gt50, "n_gt_0.1": gt10,
                   "elapsed_s": round(time.perf_counter() - t0, 1)}
            history.append(rec)
            print(f"[gate step {step:3d}/{steps}] kl={tot_kl:.4f} mse={tot_mse:.4f} "
                  f"mean_a={mean_a:.3f} >0.5:{gt50}/{L*hkv} >0.1:{gt10}/{L*hkv} ({rec['elapsed_s']}s)", flush=True)

    return alpha.detach().cpu(), history


def make_head_dense_mask(alpha, frac):
    """Binarize [L, Hkv] gate scores `alpha` to keep top `round(frac * L * Hkv)` heads dense (int32 {0, 1})."""
    L, hkv = alpha.shape
    total = L * hkv
    k = max(0, min(total, int(round(frac * total))))
    mask = torch.zeros(total, dtype=torch.int32)
    if k > 0:
        order = torch.argsort(alpha.reshape(-1), descending=True)
        mask[order[:k]] = 1
    return mask.view(L, hkv)


@torch.inference_mode()
def evaluate_val_sweep(model, tok, val_items, alpha, fracs, *, kv_bits=4, sink=128, window=512):
    """Evaluate exact greedy multi-turn accuracy on disjoint validation prompts across dense-head fractions."""
    import re
    from bigger_bird.attention.turbo_kv import TurboKVCache
    from experiments.exp_31_fast_spec.verify_kernel import head_selective_attend, multi_row_verify, split_head_ids
    from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder

    dev = model.lm_head.weight.device
    eos = {tok.eos_token_id}
    if isinstance(model.generation_config.eos_token_id, int):
        eos.add(model.generation_config.eos_token_id)
    elif model.generation_config.eos_token_id:
        eos.update(model.generation_config.eos_token_id)

    def _hit(text, ans):
        return ans in re.sub(r"[\s,]", "", text)

    results = {str(f): {"first_hit": 0, "first_tot": 0, "facts_hit": 0, "facts_tot": 0} for f in fracs}
    for pi, item in enumerate(val_items):
        ids = torch.tensor(item["prompt_ids"], dtype=torch.long, device=dev)[None]
        n = ids.shape[1]
        max_new = (len(item["facts"]) + 1) * 48 + 128
        cache = TurboKVCache(model, n + max_new + 16, kv_bits, stage_on_cpu=n > 262144)
        pos = torch.arange(n, device=dev)[None]
        out = model(input_ids=ids, position_ids=pos, past_key_values=cache, use_cache=True, logits_to_keep=1)
        first_tok = int(out.logits[0, -1].argmax())
        del out
        cache.after_prefill()
        bufs = ([x.kc for x in cache.layers], [x.kn for x in cache.layers],
                [x.vc for x in cache.layers], [x.vn for x in cache.layers])
        quant = cache.layers[0].q

        for f in fracs:
            hd = None if f >= 0.999 else make_head_dense_mask(alpha, f)
            dec = FastSpecDecoder(model, n + max_new + 16, quant, buffers=bufs, gammas=(),
                                  k_ws=0, sink=sink, window=window, residual_tail=False, head_dense=hd)
            dec.start(n, n, first_tok)
            # Answer initial question
            toks = [] if first_tok in eos else dec.generate(24, eos, gamma=0, graph=False)[0]
            out0 = tok.decode([first_tok] + toks, skip_special_tokens=True)
            results[str(f)]["first_tot"] += 1
            results[str(f)]["first_hit"] += int(_hit(out0, item["first_answer"]))
            last = ([first_tok] + toks)[-1]
            # Answer each follow-up fact
            for _d, q, ans, _s in item["facts"]:
                end_t, suf_t = _turn_suffix(tok, q)
                q_ids = ([] if last in eos else tok(end_t, add_special_tokens=False)["input_ids"]) + \
                        tok(suf_t, add_special_tokens=False)["input_ids"]
                nxt = dec.extend(q_ids, graph=False)
                ftoks = [] if nxt in eos else dec.generate(24, eos, gamma=0, graph=False)[0]
                fout = tok.decode([nxt] + ftoks, skip_special_tokens=True)
                results[str(f)]["facts_tot"] += 1
                results[str(f)]["facts_hit"] += int(_hit(fout, ans))
                last = ([nxt] + ftoks)[-1]
            del dec
            torch.cuda.empty_cache()
        del cache, bufs
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[val prompt {pi+1}/{len(val_items)} n={n}] " + " ".join(
            f"p={f}:{results[str(f)]['facts_hit']}/{results[str(f)]['facts_tot']}" for f in fracs), flush=True)
    return results


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-lens", type=int, nargs="+", default=[32768, 65536])
    ap.add_argument("--n-per-len", type=int, default=6)
    ap.add_argument("--n-facts", type=int, default=6)
    ap.add_argument("--steps", type=int, default=260)
    ap.add_argument("--lr", type=float, default=0.04)
    ap.add_argument("--lambda-l1", type=float, default=0.08)
    ap.add_argument("--l1-warmup", type=int, default=40)
    ap.add_argument("--mse-w", type=float, default=0.05)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--sink", type=int, default=128)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--kv-bits", type=int, default=4)
    ap.add_argument("--fp8", action="store_true")
    ap.add_argument("--val-len", type=int, default=131072)
    ap.add_argument("--val-n", type=int, default=4)
    ap.add_argument("--val-1m-n", type=int, default=2)
    ap.add_argument("--out-dir", default="experiments/exp_32_trained_sparse/results")
    ap.add_argument("--tag", default="gates_nemotron")
    a = ap.parse_args(argv)

    from experiments.exp_21_kascade.common import load_model, load_tok
    from bigger_bird.attention import attention as rd
    from bigger_bird.runtime.fp8 import install_fp8

    tok = load_tok()
    model = load_model()
    if a.fp8:
        install_fp8(model)
    rd.install(model, "vs", sink=64, window=16384, vertical=512, exact_tail=256)

    # 1) Build & prefill disjoint training prompts
    t0 = time.perf_counter()
    examples = []
    seed_base = 12345
    for plen in a.train_lens:
        for k in range(a.n_per_len):
            item = build_synthetic_prompt(tok, plen, seed=seed_base, n_facts=a.n_facts, split="train")
            seed_base += 1
            ex = prepare_cached_example(model, tok, item, kv_bits=a.kv_bits, include_summary=True)
            examples.append(ex)
            print(f"[prep train {len(examples)}] n_pre={ex['n_pre']} suf={ex['suffix_ids'].shape[1]} "
                  f"teacher_ans_acc={ex['teacher_ans_tok_acc']:.2f}", flush=True)
    prep_s = time.perf_counter() - t0
    print(f"Prepared {len(examples)} training caches in {prep_s:.1f}s", flush=True)

    # 2) Train DuoAttention gates
    t1 = time.perf_counter()
    alpha, history = train_duo_gates(
        model, examples, steps=a.steps, lr=a.lr, lambda_l1=a.lambda_l1,
        l1_warmup=a.l1_warmup, sink=a.sink, window=a.window, mse_w=a.mse_w, grad_accum=a.grad_accum)
    train_s = time.perf_counter() - t1

    # Free training caches before validation
    del examples
    gc.collect()
    torch.cuda.empty_cache()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    flat = alpha.reshape(-1)
    order = torch.argsort(flat, descending=True).tolist()
    hkv = model.config.num_key_value_heads
    payload = {
        "alpha": alpha,
        "head_order": [(i // hkv, i % hkv) for i in order],
        "sink": a.sink,
        "window": a.window,
        "kv_bits": a.kv_bits,
        "train_lens": a.train_lens,
        "steps": a.steps,
        "lambda_l1": a.lambda_l1,
    }
    pt_path = out_dir / f"{a.tag}.pt"
    torch.save(payload, pt_path)
    print(f"Saved gates to {pt_path} (train_s={train_s:.1f}s)", flush=True)
    print("Top-24 retrieval heads (layer, kv, alpha):",
          [(i // hkv, i % hkv, round(float(flat[i]), 3)) for i in order[:24]], flush=True)

    # 3) Disjoint validation sweep at val_len (128K) and optionally 1M
    fracs = [1.0, 0.25, 0.1875, 0.15625, 0.125, 0.09375, 0.0625]
    val_res = {}
    if a.val_n > 0:
        val_items = [build_synthetic_prompt(tok, a.val_len, seed=90000 + i, n_facts=4, split="val")
                     for i in range(a.val_n)]
        val_res[f"val_{a.val_len}"] = evaluate_val_sweep(
            model, tok, val_items, alpha, fracs, kv_bits=a.kv_bits, sink=a.sink, window=a.window)

    if a.val_1m_n > 0:
        val_1m = [build_synthetic_prompt(tok, 1000000, seed=95000 + i, n_facts=4, split="val")
                  for i in range(a.val_1m_n)]
        val_res["val_1m"] = evaluate_val_sweep(
            model, tok, val_1m, alpha, [1.0, 0.25, 0.1875, 0.15625, 0.125, 0.09375],
            kv_bits=a.kv_bits, sink=a.sink, window=a.window)

    summary = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "prep_s": round(prep_s, 1),
        "train_s": round(train_s, 1),
        "args": vars(a),
        "alpha": alpha.tolist(),
        "head_order": payload["head_order"],
        "history": history,
        "val": val_res,
    }
    json_path = out_dir / f"{a.tag}.json"
    json_path.write_text(json.dumps(summary, indent=1))
    print(f"Saved report to {json_path}", flush=True)


if __name__ == "__main__":
    main()
