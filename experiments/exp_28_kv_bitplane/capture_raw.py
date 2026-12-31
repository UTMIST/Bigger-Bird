"""Capture real post-RoPE queries and the unquantized (FP16) KV cache of the 1B stand-in on a 32K needle prompt.

Exp 24's captures keep only 4-bit codes; the 2-bit / 3-bit / FP16 comparisons here need the raw K / V. Same model,
prompt builder and recorder as experiments/exp_24_landmark_sparse/capture.py (Llama-3.2-1B-Instruct, 16 layers,
8 KV heads, head_dim 64, needle at `--depth` + 3 distractor facts). Saves K / V as FP16 [layers, Hk, n, d] and the
queries of the last `--tail` prompt positions plus `--gen` greedy decode steps.

  python -m experiments.exp_28_kv_bitplane.capture_raw --tokens 32768 --depth 0.5 --seed 2 --out <dir>
"""
import argparse
import os
import time

import torch
from transformers import AttentionInterface, AutoTokenizer, DynamicCache, LlamaForCausalLM
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

from experiments.exp_24_landmark_sparse.capture import Recorder, build_prompt, model_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=32768)
    ap.add_argument("--depth", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tail", type=int, default=4)
    ap.add_argument("--gen", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rec = Recorder()
    AttentionInterface.register("capture", rec)
    AttentionMaskInterface.register("capture", sdpa_mask)
    path = model_path()
    tok = AutoTokenizer.from_pretrained(path)
    model = LlamaForCausalLM.from_pretrained(path, dtype=torch.float16 if a.device != "cpu" else torch.float32,
                                             attn_implementation="capture").to(a.device).eval()
    ids, span, answer, question, _ = build_prompt(tok, a.tokens, a.depth, a.seed)
    n = len(ids)
    cache = DynamicCache()
    t0 = time.time()
    with torch.inference_mode():
        for s in range(0, n, a.chunk):
            rec.on, rec.tail = s + a.chunk >= n, a.tail
            out = model(input_ids=ids[None, s:s + a.chunk].to(a.device), past_key_values=cache, use_cache=True,
                        logits_to_keep=1)
        gen, positions = [], list(range(n - a.tail, n))
        nxt = int(out.logits[0, -1].argmax())
        rec.tail = 1
        for i in range(a.gen):
            gen.append(nxt)
            positions.append(n + i)
            out = model(input_ids=torch.tensor([[nxt]], device=a.device), past_key_values=cache, use_cache=True)
            nxt = int(out.logits[0, -1].argmax())
    text = tok.decode(gen, skip_special_tokens=True)
    print(f"{n} tokens, {time.time() - t0:.0f}s, answer {answer}, generated {text!r}", flush=True)
    layers = sorted(rec.k)
    res = {"tokens": n, "depth": a.depth, "seed": a.seed, "needle": span, "answer": answer, "generated": text,
           "positions": positions,
           "k": torch.stack([rec.k[i].half().cpu() for i in layers]),
           "v": torch.stack([rec.v[i].half().cpu() for i in layers]),
           "q": torch.stack([torch.cat(rec.q[i], 1).half() for i in layers])}
    os.makedirs(a.out, exist_ok=True)
    f = os.path.join(a.out, f"raw_{n // 1024}k_d{int(a.depth * 100)}_s{a.seed}.pt")
    torch.save(res, f)
    print("saved", f, tuple(res["k"].shape), tuple(res["q"].shape))


if __name__ == "__main__":
    main()
