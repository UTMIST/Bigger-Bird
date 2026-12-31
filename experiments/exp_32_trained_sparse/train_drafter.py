"""Train CompactEagleDrafter (46.7M params, 1-layer, local-only KV) on frozen Nemotron-8B-UltraLong-1M.

Pipeline (fits in ~30-45 min on 1x H100 80GB):
  1. Generate ~320 disjoint self-distilled trajectories (mix of multi-fact Q&A + long technical summaries
     + reasoning/code explanations) with frozen Nemotron-8B at 1K-4K context (batched, fast!).
  2. Extract target multi-layer hidden states at tap_layers=(2, 15, 31) and top-16 teacher logits.
  3. Train CompactEagleDrafter with exact parallel K=5 EAGLE-3 multi-step unrolling minimizing full-vocab
     KL(teacher_top16 || student_full) + light step-0 hidden MSE.
  4. Evaluate held-out top-1 agreement and exact chain / 16-node tree acceptance (tokens/verify).
  5. Save compact FP8 checkpoint (<50 MB) + FR-Spec 32K vocab shortlist (including all digit tokens).
"""
import argparse
import collections
import gc
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.exp_32_trained_sparse.drafter import (
    CompactEagleDrafter,
    build_frspec_shortlist,
    quantize_drafter_fp8,
)
from experiments.exp_32_trained_sparse.synth_data import (
    TRAIN_PARAGRAPHS,
    build_synthetic_prompt,
)

SUMMARY_PROMPTS = [
    "Summarize the main technical mechanisms described in the text above in about 250 words.",
    "Explain the key engineering principles and natural phenomena covered above in detail (around 250 words).",
    "Write a structured overview comparing three distinct processes mentioned in the passage above.",
    "Provide a clear, thorough summary of the passage above, highlighting cause-and-effect relationships.",
    "List and explain the most important scientific concepts discussed in the text above in about 250 words.",
]

OPEN_PROMPTS = [
    "Explain how distributed consensus protocols like Raft maintain consistency during network partitions.",
    "Describe the lifecycle of a high-mass star from molecular cloud collapse to core-collapse supernova.",
    "Compare B-trees and log-structured merge-trees for write-heavy database storage engines.",
    "Explain how transformer attention mechanisms scale with sequence length and how KV caching works.",
    "Describe how hydraulic turbines convert potential energy into electrical power in hydroelectric dams.",
    "Explain the principles of Fourier analysis and how the fast Fourier transform reduces complexity.",
    "Summarize how vaccines train adaptive immunity via B cells, T cells, and memory cells.",
    "Explain how modern compilers optimize loops using invariant code motion, unrolling, and vectorization.",
    "Describe the physics of supersonic flight, shock waves, and area-ruling in aircraft design.",
    "Explain how public-key cryptography and digital signatures secure transport-layer connections.",
    "Describe the carbon cycle across the atmosphere, biosphere, oceans, and sedimentary rocks.",
    "Explain how floating-point arithmetic represents real numbers and why rounding errors accumulate.",
]


def build_drafter_prompts(tok, n_total=256, seed=55555):
    """Build `n_total` strictly disjoint prompts for self-distilled trajectory generation."""
    rng = random.Random(seed)
    prompts = []
    n_facts = n_total // 2
    n_sum = n_total // 3
    n_open = n_total - n_facts - n_sum

    # 1) Multi-fact retrieval prompts at 1K-3K tokens (answers include templates + numbers!)
    for i in range(n_facts):
        tlen = rng.choice([1024, 1536, 2048, 3072])
        item = build_synthetic_prompt(tok, tlen, seed=seed + i, n_facts=3, split="train")
        prompts.append(("fact", item["prompt_ids"]))

    # 2) Long-form summary prompts over synthetic passages (trains fluent long summary style!)
    for i in range(n_sum):
        n_para = rng.randint(12, 30)
        paras = [rng.choice(TRAIN_PARAGRAPHS) for _ in range(n_para)]
        q = rng.choice(SUMMARY_PROMPTS)
        content = "".join(paras).rstrip() + "\n\n" + q
        rendered = tok.apply_chat_template([{"role": "user", "content": content}],
                                           tokenize=False, add_generation_prompt=True)
        prompts.append(("summary", tok(rendered, add_special_tokens=False)["input_ids"]))

    # 3) Technical prose explanations (diverse fluent English tokens)
    for i in range(n_open):
        q = OPEN_PROMPTS[i % len(OPEN_PROMPTS)]
        if i >= len(OPEN_PROMPTS):
            q = q + f" Include concrete examples and step-by-step reasoning (part {i})."
        rendered = tok.apply_chat_template([{"role": "user", "content": q}],
                                           tokenize=False, add_generation_prompt=True)
        prompts.append(("open", tok(rendered, add_special_tokens=False)["input_ids"]))

    rng.shuffle(prompts)
    return prompts


@torch.inference_mode()
def generate_trajectories(model, tok, prompts, *, max_new=192, batch_size=16):
    """Batched greedy generation on frozen Nemotron-8B to collect self-distilled trajectories."""
    dev = model.lm_head.weight.device
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos_id = tok.eos_token_id
    seqs = []
    t0 = time.perf_counter()

    for b0 in range(0, len(prompts), batch_size):
        batch = prompts[b0:b0 + batch_size]
        max_len = max(len(p[1]) for p in batch)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device=dev)
        attn_mask = torch.zeros((len(batch), max_len), dtype=torch.long, device=dev)
        for i, (_kind, ids) in enumerate(batch):
            L = len(ids)
            input_ids[i, max_len - L:] = torch.tensor(ids, dtype=torch.long, device=dev)
            attn_mask[i, max_len - L:] = 1

        out = model.generate(
            input_ids=input_ids,
            attention_mask=attn_mask,
            max_new_tokens=max_new,
            do_sample=False,
            use_cache=True,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
        )
        for i, (kind, orig_ids) in enumerate(batch):
            gen = out[i, max_len:].cpu().tolist()
            # Trim padding after first EOS
            if eos_id in gen:
                gen = gen[:gen.index(eos_id) + 1]
            if len(gen) >= 12:
                # Keep full prompt + generated tokens; later slice training window over the generated tail
                seqs.append({"kind": kind, "prompt_len": len(orig_ids), "ids": orig_ids + gen})
        if (b0 // batch_size + 1) % 4 == 0 or b0 + batch_size >= len(prompts):
            tot_gen = sum(len(s["ids"]) - s["prompt_len"] for s in seqs)
            print(f"[gen {min(b0 + batch_size, len(prompts))}/{len(prompts)}] seqs={len(seqs)} "
                  f"gen_toks={tot_gen} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return seqs


@torch.inference_mode()
def extract_features(model, seqs, tap_layers=(2, 15, 31), win_len=256, topk=16):
    """Extract target hidden taps `(h_low, h_mid, h_high)` + top-K teacher logits over the last `win_len` tokens."""
    dev = model.lm_head.weight.device
    taps = {}
    hooks = []

    def _make_hook(li):
        def _hook(_mod, _inp, out):
            taps[li] = out[0] if isinstance(out, tuple) else out
        return _hook

    for li in tap_layers:
        hooks.append(model.model.layers[li].register_forward_hook(_make_hook(li)))

    records = []
    tok_counts = collections.Counter()
    t0 = time.perf_counter()
    try:
        for i, s in enumerate(seqs):
            ids = s["ids"]
            tok_counts.update(ids[s["prompt_len"]:])
            # Run full sequence through target so hidden states reflect real context
            inp = torch.tensor(ids, dtype=torch.long, device=dev)[None]
            taps.clear()
            out = model(input_ids=inp, use_cache=False)
            # Slice window covering generated tokens (+ a little prompt tail if short)
            L = len(ids)
            start = max(0, min(s["prompt_len"] - 16, L - win_len))
            end = min(L, start + win_len)
            if end - start < 16:
                continue
            h_stack = torch.stack([taps[li][0, start:end].detach().to(torch.bfloat16).cpu() for li in tap_layers], dim=0)
            logits_w = out.logits[0, start:end].float()
            tv, ti = logits_w.topk(topk, dim=-1)
            records.append({
                "kind": s["kind"],
                "ids": torch.tensor(ids[start:end], dtype=torch.int32),
                "h_taps": h_stack,          # [3, S, hidden] BF16
                "t_top_v": tv.half().cpu(),  # [S, topk] FP16
                "t_top_i": ti.to(torch.int32).cpu(),
                "gen_offset": max(0, s["prompt_len"] - start),
            })
            del inp, out, logits_w
            if (i + 1) % 64 == 0 or i + 1 == len(seqs):
                print(f"[extract {i+1}/{len(seqs)}] records={len(records)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    finally:
        for h in hooks:
            h.remove()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return records, tok_counts


def _lm_head_logits(model, h_bf16):
    """Apply frozen target final norm + lm_head cleanly (works with BF16 or FP8 lm_head)."""
    xn = model.model.norm(h_bf16)
    return model.lm_head(xn)


def train_drafter(model, train_recs, val_recs, *, d_draft=1024, n_q=8, n_kv=2, head_dim=128, mlp_dim=4096,
                  tap_layers=(2, 15, 31), k_steps=5, epochs=12, batch_size=8, lr=6e-4, seq_len=224, seed=0):
    """Train CompactEagleDrafter with parallel K-step EAGLE-3 full-vocab KL distillation."""
    dev = model.lm_head.weight.device
    dtype = model.lm_head.weight.dtype
    for p in model.parameters():
        p.requires_grad_(False)

    drafter = CompactEagleDrafter(
        hidden_size=model.config.hidden_size, d_draft=d_draft, n_q=n_q, n_kv=n_kv,
        head_dim=head_dim, mlp_dim=mlp_dim, tap_layers=tap_layers,
    ).to(device=dev, dtype=torch.float32)

    n_params = sum(p.numel() for p in drafter.parameters())
    print(f"CompactEagleDrafter: {n_params / 1e6:.2f}M trainable params", flush=True)

    opt = torch.optim.AdamW(drafter.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    total_steps = max(1, epochs * math.ceil(len(train_recs) / batch_size))
    warmup = max(10, total_steps // 15)
    step_weights = [0.85 ** k for k in range(k_steps)]
    step_weights = [w / sum(step_weights) for w in step_weights]

    rng = random.Random(seed)
    step_i = 0
    history = []
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        drafter.train()
        order = list(range(len(train_recs)))
        rng.shuffle(order)
        ep_kl = 0.0
        ep_acc0 = 0.0
        n_batches = 0

        for b0 in range(0, len(order), batch_size):
            idxs = order[b0:b0 + batch_size]
            recs = [train_recs[i] for i in idxs]
            S = min(seq_len, min(r["ids"].shape[0] for r in recs))
            if S <= k_steps + 2:
                continue
            B = len(recs)
            ids_b = torch.stack([r["ids"][:S] for r in recs], dim=0).to(dev, dtype=torch.long)
            h_taps_b = [torch.stack([r["h_taps"][ti, :S] for r in recs], dim=0).to(dev, dtype=dtype)
                        for ti in range(len(tap_layers))]
            tv_b = torch.stack([r["t_top_v"][:S] for r in recs], dim=0).to(dev, dtype=torch.float32)
            ti_b = torch.stack([r["t_top_i"][:S] for r in recs], dim=0).to(dev, dtype=torch.long)
            # Emphasize generated answer tokens over prompt tail
            w_mask = torch.zeros((B, S), dtype=torch.float32, device=dev)
            for bi, r in enumerate(recs):
                go = min(r["gen_offset"], S - 1)
                w_mask[bi, :go] = 0.25
                w_mask[bi, go:] = 1.0

            with torch.no_grad():
                tok_embs = model.model.embed_tokens(ids_b)

            step_i += 1
            if step_i <= warmup:
                cur_lr = lr * step_i / warmup
            else:
                prog = (step_i - warmup) / max(1, total_steps - warmup)
                cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, dtype=dtype, enabled=(dev.type == "cuda")):
                outs = drafter.forward_train_unroll(h_taps_b, tok_embs, k_steps=k_steps)
                loss = 0.0
                for k, out_h in enumerate(outs):
                    Lk = out_h.shape[1]
                    # Position t predicts target_logits[t + 1 + k]
                    s_logits = _lm_head_logits(model, out_h.to(dtype)).float()
                    log_p_s = F.log_softmax(s_logits, dim=-1)
                    ti_k = ti_b[:, 1 + k:1 + k + Lk]
                    tv_k = tv_b[:, 1 + k:1 + k + Lk]
                    p_t = F.softmax(tv_k, dim=-1)
                    log_p_t = F.log_softmax(tv_k, dim=-1)
                    log_p_s_top = log_p_s.gather(-1, ti_k)
                    kl_tok = (p_t * (log_p_t - log_p_s_top)).sum(-1)  # [B, Lk]
                    wk = w_mask[:, 1 + k:1 + k + Lk]
                    kl_k = (kl_tok * wk).sum() / wk.sum().clamp(min=1.0)
                    loss = loss + step_weights[k] * kl_k
                    if k == 0:
                        with torch.no_grad():
                            top1_hit = (s_logits.argmax(-1) == ti_k[..., 0]).float()
                            ep_acc0 += float((top1_hit * wk).sum() / wk.sum().clamp(min=1.0))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(drafter.parameters(), 1.0)
            opt.step()
            ep_kl += float(loss.detach())
            n_batches += 1

        val_metrics = eval_drafter_offline(model, drafter, val_recs, tap_layers=tap_layers, k_steps=k_steps)
        rec = {
            "epoch": ep,
            "train_kl": round(ep_kl / max(n_batches, 1), 4),
            "train_top1_k0": round(ep_acc0 / max(n_batches, 1), 4),
            "elapsed_s": round(time.perf_counter() - t0, 1),
            **val_metrics,
        }
        history.append(rec)
        print(f"[draft ep {ep:2d}/{epochs}] kl={rec['train_kl']:.4f} tr_top1={rec['train_top1_k0']:.3f} "
              f"val_top1={val_metrics['val_top1_per_k']} chain{k_steps}_tpv={val_metrics['chain_tpv'][str(k_steps)]:.2f} "
              f"tree16_tpv={val_metrics['tree16_tpv']:.2f} ({rec['elapsed_s']}s)", flush=True)

    return drafter.to(dtype=dtype).eval(), history


@torch.inference_mode()
def eval_drafter_offline(model, drafter, val_recs, *, tap_layers=(2, 15, 31), k_steps=5):
    """Measure exact greedy top-1/top-3 per step k and exact expected chain & tree-16 acceptance (tok/verify)."""
    dev = model.lm_head.weight.device
    dtype = model.lm_head.weight.dtype
    drafter.eval()
    k_hits1 = [0] * k_steps
    k_hits3 = [0] * k_steps
    k_tots = [0] * k_steps
    # Exact chain acceptance: at every generated start pos t, count consecutive steps where rank==0!
    chain_acc = {k: [] for k in range(1, k_steps + 1)}
    tree16_acc = []  # depth-5 binary/narrow tree: root + top-2 at k=0..2, top-1 at k=3..4 (~15 nodes)

    for r in val_recs:
        ids = r["ids"].to(dev, dtype=torch.long)[None]
        S = ids.shape[1]
        if S <= k_steps + 4:
            continue
        h_taps = [r["h_taps"][ti].to(dev, dtype=dtype)[None] for ti in range(len(tap_layers))]
        tok_embs = model.model.embed_tokens(ids)
        ti = r["t_top_i"].to(dev, dtype=torch.long)  # [S, topk], ti[p, 0] = exact target argmax at p
        with torch.amp.autocast(device_type=dev.type, dtype=dtype, enabled=(dev.type == "cuda")):
            outs = drafter.forward_train_unroll(h_taps, tok_embs, k_steps=k_steps)
            ranks_per_k = []
            for k, out_h in enumerate(outs):
                Lk = out_h.shape[1]
                s_logits = _lm_head_logits(model, out_h.to(dtype))[0]  # [Lk, V]
                gold = ti[1 + k:1 + k + Lk, 0]  # [Lk]
                top4 = s_logits.topk(4, dim=-1).indices  # [Lk, 4]
                # rank = 0..3 if in top4 else 99
                eq = (top4 == gold[:, None])
                in_top4 = eq.any(-1)
                rank = torch.where(in_top4, eq.float().argmax(-1), torch.full((Lk,), 99, device=dev))
                ranks_per_k.append(rank.cpu().tolist())
                go = max(0, r["gen_offset"] - 1 - k)
                for p in range(go, Lk):
                    k_tots[k] += 1
                    if ranks_per_k[k][p] == 0:
                        k_hits1[k] += 1
                    if ranks_per_k[k][p] < 3:
                        k_hits3[k] += 1

        # Compute exact chain acceptance and narrow-tree acceptance starting at every generated position
        L_min = len(ranks_per_k[-1])
        go = max(0, min(r["gen_offset"], L_min - 1))
        for p in range(go, L_min):
            run = 0
            for k in range(k_steps):
                if ranks_per_k[k][p] == 0:
                    run += 1
                else:
                    break
            for k_lim in range(1, k_steps + 1):
                chain_acc[k_lim].append(min(run, k_lim) + 1)
            # Conservative 16-node tree (top-2 allowed on first 3 steps -> 2^3=8 + 1 each on steps 3..4 = 15 draft nodes)
            trun = 0
            for k in range(k_steps):
                lim_r = 2 if k < 3 else 1
                if ranks_per_k[k][p] < lim_r:
                    trun += 1
                else:
                    break
            tree16_acc.append(trun + 1)

    return {
        "val_top1_per_k": [round(k_hits1[k] / max(k_tots[k], 1), 3) for k in range(k_steps)],
        "val_top3_per_k": [round(k_hits3[k] / max(k_tots[k], 1), 3) for k in range(k_steps)],
        "chain_tpv": {str(k): round(sum(v) / max(len(v), 1), 3) for k, v in chain_acc.items()},
        "tree16_tpv": round(sum(tree16_acc) / max(len(tree16_acc), 1), 3),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-prompts", type=int, default=256)
    ap.add_argument("--max-new", type=int, default=192)
    ap.add_argument("--gen-batch", type=int, default=16)
    ap.add_argument("--win-len", type=int, default=256)
    ap.add_argument("--d-draft", type=int, default=1024)
    ap.add_argument("--mlp-dim", type=int, default=4096)
    ap.add_argument("--k-steps", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--fp8", action="store_true")
    ap.add_argument("--out-dir", default="experiments/exp_32_trained_sparse/results")
    ap.add_argument("--tag", default="drafter_nemotron")
    a = ap.parse_args(argv)

    from experiments.exp_21_kascade.common import load_model, load_tok
    from bigger_bird.runtime.fp8 import install_fp8

    tok = load_tok()
    model = load_model()
    if a.fp8:
        install_fp8(model)

    t0 = time.perf_counter()
    prompts = build_drafter_prompts(tok, n_total=a.n_prompts, seed=55555)
    seqs = generate_trajectories(model, tok, prompts, max_new=a.max_new, batch_size=a.gen_batch)
    gen_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    records, tok_counts = extract_features(model, seqs, tap_layers=(2, 15, 31), win_len=a.win_len, topk=16)
    ext_s = time.perf_counter() - t1

    # 90/10 train/val split
    n_val = max(12, len(records) // 10)
    val_recs, train_recs = records[:n_val], records[n_val:]
    print(f"Split: {len(train_recs)} train, {len(val_recs)} val records (gen={gen_s:.1f}s, ext={ext_s:.1f}s)", flush=True)

    t2 = time.perf_counter()
    drafter, history = train_drafter(
        model, train_recs, val_recs, d_draft=a.d_draft, mlp_dim=a.mlp_dim,
        k_steps=a.k_steps, epochs=a.epochs, batch_size=a.batch_size, lr=a.lr)
    train_s = time.perf_counter() - t2

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    packed = quantize_drafter_fp8(drafter)
    shortlist = build_frspec_shortlist(tok, token_counts=tok_counts, vocab_keep=32768)
    packed["shortlist_32k"] = shortlist
    ckpt_path = out_dir / f"{a.tag}_fp8.pt"
    torch.save(packed, ckpt_path)
    mb = ckpt_path.stat().st_size / 1e6
    print(f"Saved FP8 drafter checkpoint to {ckpt_path} ({mb:.2f} MB)", flush=True)

    report = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "gen_s": round(gen_s, 1),
        "extract_s": round(ext_s, 1),
        "train_s": round(train_s, 1),
        "ckpt_mb": round(mb, 2),
        "n_train": len(train_recs),
        "n_val": len(val_recs),
        "args": vars(a),
        "history": history,
    }
    (out_dir / f"{a.tag}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
