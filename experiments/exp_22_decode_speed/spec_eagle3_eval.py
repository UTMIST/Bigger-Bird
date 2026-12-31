"""GPU acceptance benchmark: EAGLE-3 vs Token Recycling + prompt lookup vs Hybrid across 8K / 32K / 128K contexts.

Why this measurement comes first:
  OWL (arXiv 2510.07535) measured the Llama-3.1-8B EAGLE-3 drafter at only 1.28 tokens/step on 4K-64K inputs
  because the drafter was trained on 2K windows (while short-context re-runs get 2.8-4.7). Before spending GPU
  engineering time writing custom Triton kernels for EAGLE-3 or switching defaults, run this script to measure
  real acceptance on DeepSeek-R1-Distill-Llama-8B at 8K, 32K, and 128K (plus optional short sanity prompts).

Arms compared on identical prompts (lossless greedy verification):
  tr_pld   Existing exp 22 model-free drafter (Token Recycling + prompt lookup)
  eagle    Pretrained EAGLE-3 alone (yuhuili/EAGLE3-DeepSeek-R1-Distill-LLaMA-8B)
  hybrid   EAGLE-3 + Token Recycling + prompt lookup merged into one deduplicated trie (<= 64 nodes)

Example (Modal H100):
  modal run bigger_bird/runtime/app.py --module experiments.exp_22_decode_speed.spec_eagle3_eval \\
      --args "--lengths 8k,32k,128k --include-short --n-docs 3 --max-new 256 --v3 --evict --out /vol/results/exp_22_decode_speed/eagle3_accept.json"

Example (local GPU):
  SCRATCH=~/scratch BB_QUANT=nf4 python -m experiments.exp_22_decode_speed.spec_eagle3_eval \\
      --lengths 8k --include-short --n-docs 2 --max-new 256 --out experiments/exp_22_decode_speed/results/eagle3_accept.json
"""
import argparse
import json
import os
import time
from pathlib import Path

import torch

from experiments.exp_22_decode_speed.eagle3 import Eagle3Drafter, hybrid_tree_generate

# RULER haystack byte sizes that land near 8K / 32K / 128K R1 tokens (~4 bytes/token).
LENGTH_BYTES = {
    "4k": 16384,
    "8k": 32768,
    "16k": 65536,
    "32k": 131072,
    "64k": 261000,
    "128k": 512000,
}

DEFAULT_EAGLE_REPO = "yuhuili/EAGLE3-DeepSeek-R1-Distill-LLaMA-8B"


def _parse_lengths(spec: str):
    out = []
    for raw in spec.split(","):
        tok = raw.strip().lower()
        if not tok:
            continue
        if tok in LENGTH_BYTES:
            out.append((tok, LENGTH_BYTES[tok]))
        elif tok.isdigit():
            n = int(tok)
            # Treat values <= 131072 that are standard powers of 2 as target token counts (~4 bytes/token)
            key = f"{n // 1024}k" if n % 1024 == 0 else str(n)
            out.append((key, LENGTH_BYTES.get(key, min(512000, n * 4))))
        else:
            raise ValueError(f"Unrecognized length {raw!r}; expected e.g. 8k,32k,128k")
    return out


def _encode_prompt(tok, text: str) -> torch.Tensor:
    return tok.apply_chat_template(
        [{"role": "user", "content": text}],
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )["input_ids"]


def _maybe_install_v3(model, use_v3: bool, use_evict: bool):
    if not use_v3:
        return
    from bigger_bird.attention import attention as rd
    cfg = dict(sink=64, window=16384, vertical=512, exact_tail=256)
    if use_evict:
        cfg.update(kv_evict=True, evict_pool=8, evict_keep=16384)
    rd.install(model, "vs", **cfg)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Measure EAGLE-3 vs TR+PLD vs Hybrid acceptance at 8K/32K/128K.")
    ap.add_argument("--eagle-model", default=DEFAULT_EAGLE_REPO,
                    help="Local path or HF repo id for the EAGLE-3 checkpoint.")
    ap.add_argument("--lengths", default="8k,32k,128k",
                    help="Comma-separated context lengths (e.g. 8k,32k,128k).")
    ap.add_argument("--include-short", action="store_true",
                    help="Also run short math/code sanity prompts from gen_traces.PROMPTS.")
    ap.add_argument("--n-docs", type=int, default=3, help="Prompts per long-context length bucket.")
    ap.add_argument("--max-new", type=int, default=256, help="Tokens to generate per prompt.")
    ap.add_argument("--eagle-tokens", type=int, default=16, help="EAGLE-3 draft budget (excluding root).")
    ap.add_argument("--eagle-depth", type=int, default=5, help="EAGLE-3 draft rollout depth.")
    ap.add_argument("--eagle-top-k", type=int, default=8, help="EAGLE-3 beam width per rollout depth.")
    ap.add_argument("--eagle-max-kv", type=int, default=0,
                    help="Optional sliding KV cap for the EAGLE-3 drafter (0 = full KV).")
    ap.add_argument("--tr-size", type=int, default=15, help="Token Recycling template size.")
    ap.add_argument("--pld", type=int, default=8, help="Prompt-lookup chain length.")
    ap.add_argument("--max-nodes", type=int, default=40, help="Max total nodes in the hybrid tree (<= 64).")
    ap.add_argument("--arms", default="tr_pld,eagle,hybrid",
                    help="Comma-separated arms to evaluate from {tr_pld,eagle,hybrid}.")
    ap.add_argument("--v3", action="store_true", help="Install frozen Bigger Bird v3 sparse prefill attention.")
    ap.add_argument("--evict", action="store_true", help="Enable v3 KV eviction (requires --v3).")
    ap.add_argument("--verify-lossless", action="store_true",
                    help="Assert all arms emit identical greedy token sequences on each prompt.")
    ap.add_argument("--out", default="", help="Output JSON path.")
    a = ap.parse_args(argv)

    from experiments.exp_21_kascade.common import MODEL, ON_MODAL, load_model, load_tok
    from experiments.exp_22_decode_speed.gen_traces import PROMPTS, doc_prompts

    if not a.out:
        base = Path("/vol/results/exp_22_decode_speed") if ON_MODAL else Path(__file__).parent / "results"
        a.out = str(base / "eagle3_accept.json")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)

    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    for arm in arms:
        if arm not in ("tr_pld", "eagle", "hybrid"):
            raise ValueError(f"Unknown arm {arm!r}")

    tok = load_tok(MODEL)
    model = load_model(MODEL)
    _maybe_install_v3(model, a.v3, a.evict)

    target_dev = next(model.parameters()).device
    target_dtype = model.lm_head.weight.dtype
    eagle = None
    if any(arm in ("eagle", "hybrid") for arm in arms):
        eagle = Eagle3Drafter.from_pretrained(
            a.eagle_model,
            embed_tokens=model.model.embed_tokens,
            device=target_dev,
            dtype=target_dtype,
            max_kv_len=a.eagle_max_kv or None,
        )

    eos = {tok.eos_token_id, 128001, 128009}
    buckets = []
    if a.include_short:
        buckets.append(("short", PROMPTS[:4]))
    for label, nbytes in _parse_lengths(a.lengths):
        buckets.append((label, doc_prompts(tok, n_docs=a.n_docs, nbytes=nbytes)))

    runs = []
    for bucket, prompt_list in buckets:
        # Maintain one persistent Token Recycling table per (bucket, arm) so arms stay independent
        tr_tables = {arm: {} for arm in arms}
        for p_idx, (kind, text) in enumerate(prompt_list):
            ids = _encode_prompt(tok, text)
            prompt_tokens = int(ids.shape[1])
            ref_tokens = None
            for arm in arms:
                t0 = time.perf_counter()
                if arm == "tr_pld":
                    res = hybrid_tree_generate(
                        model, ids, a.max_new,
                        eagle=None, tr_size=a.tr_size, pld_len=a.pld,
                        max_nodes=1 + a.tr_size + a.pld, eos=eos, tr_table=tr_tables[arm],
                    )
                elif arm == "eagle":
                    res = hybrid_tree_generate(
                        model, ids, a.max_new,
                        eagle=eagle, eagle_tokens=a.eagle_tokens, eagle_depth=a.eagle_depth,
                        eagle_top_k=a.eagle_top_k, tr_size=0, pld_len=0,
                        max_nodes=1 + a.eagle_tokens, eos=eos, tr_table=tr_tables[arm],
                    )
                else:
                    res = hybrid_tree_generate(
                        model, ids, a.max_new,
                        eagle=eagle, eagle_tokens=a.eagle_tokens, eagle_depth=a.eagle_depth,
                        eagle_top_k=a.eagle_top_k, tr_size=a.tr_size, pld_len=a.pld,
                        max_nodes=a.max_nodes, eos=eos, tr_table=tr_tables[arm],
                    )
                elapsed = time.perf_counter() - t0
                if ref_tokens is None:
                    ref_tokens = res["tokens"]
                elif a.verify_lossless and res["tokens"] != ref_tokens:
                    first_diff = next(
                        (j for j, (x, y) in enumerate(zip(ref_tokens, res["tokens"])) if x != y),
                        min(len(ref_tokens), len(res["tokens"])),
                    )
                    raise AssertionError(
                        f"Greedy mismatch at bucket={bucket} prompt={p_idx} arm={arm} pos={first_diff}"
                    )
                row = {
                    "bucket": bucket,
                    "prompt_idx": p_idx,
                    "kind": kind,
                    "prompt_tokens": prompt_tokens,
                    "arm": arm,
                    "decode_tokens": res["decode_tokens"],
                    "steps": res["steps"],
                    "tokens_per_step": res["tokens_per_step"],
                    "avg_tree_nodes": res["avg_tree_nodes"],
                    "accepted_by_source": res["accepted_by_source"],
                    "elapsed_s": elapsed,
                    "matches_first_arm": res["tokens"] == ref_tokens,
                }
                runs.append(row)
                print(
                    f"[{bucket:5s} #{p_idx} {prompt_tokens:6d} tok] {arm:6s}: "
                    f"{res['tokens_per_step']:.2f} tok/step ({res['decode_tokens']} tok / {res['steps']} steps, "
                    f"avg {res['avg_tree_nodes']:.1f} nodes, acc={res['accepted_by_source']}, "
                    f"match={row['matches_first_arm']}, {elapsed:.1f}s)",
                    flush=True,
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            payload = {
                "model": MODEL,
                "eagle_model": a.eagle_model,
                "config": vars(a),
                "runs": runs,
            }
            with open(a.out, "w") as f:
                json.dump(payload, f, indent=2)

    print("\n=== Summary (tokens / verify step) ===")
    for bucket, _ in buckets:
        parts = []
        for arm in arms:
            rs = [r for r in runs if r["bucket"] == bucket and r["arm"] == arm]
            tot_tok = sum(r["decode_tokens"] for r in rs)
            tot_steps = sum(r["steps"] for r in rs)
            tps = tot_tok / tot_steps if tot_steps else 0.0
            parts.append(f"{arm}={tps:.2f}")
        print(f"  {bucket:6s}: " + "  ".join(parts))


if __name__ == "__main__":
    main()
