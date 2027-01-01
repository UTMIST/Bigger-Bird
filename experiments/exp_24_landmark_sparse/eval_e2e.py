"""End-to-end check on a small Llama: greedy answers with sparse decode over the 4-bit cache (CPU / Apple MPS).

A CPU-scale stand-in for experiments/exp_21_kascade/eval_facts.py: prefill is exact (as the TurboKV arm), then
every decode step, including the follow-up question tokens fed one at a time, attends through `SparseDecode`:
the layer's cache is quantized with bigger_bird/attention/turbo_kv's 4-bit quantizer, chunk summaries are built once after
prefill, and each step selects tokens with landmark.select (later tokens stay in the window). Questions: the
prompt's needle, then the three distractor facts as follow-up turns. Arms: exact fp16 attention, dense 4-bit, and
sparse configs. Model runs on MPS, attention for the decode steps on the CPU in fp32 (the exact arm too).

  python -m experiments.exp_24_landmark_sparse.eval_e2e          # 10 prompts of 32K tokens, all arms
"""
import argparse
import json
import os
import re
import time

import torch
from transformers import AttentionInterface, AutoTokenizer, DynamicCache, LlamaForCausalLM
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

from experiments.exp_24_landmark_sparse.capture import MODEL, build_prompt, model_path
from experiments.exp_24_landmark_sparse.landmark import (attend_tail, build_summaries, select, step_bytes,
                                                         value_means)
from experiments.exp_24_landmark_sparse.quant import compress, quantizer

SINK, WINDOW = 64, 256
ARMS = {
    "fp16 dense (exact)": {"variant": "exact"},
    "4-bit dense": {"variant": "all"},
    "oracle top-1024 tokens (full scan)": dict(variant="oracle_token", C=1, budget=1024),
    "mean-fp8 C=32 B=1024 rescore x4": dict(variant="mean", store="fp8", C=32, budget=1024, rescore=4),
    "mean-fp8 C=32 B=1024 rescore x4 +tail": dict(variant="mean", store="fp8", C=32, budget=1024, rescore=4, tail=True),
    "mean-fp8 C=32 B=512 rescore x4 +tail": dict(variant="mean", store="fp8", C=32, budget=512, rescore=4, tail=True),
    "mean C=64 B=1024 rescore x4": dict(variant="mean", C=64, budget=1024, rescore=4),
    "bound C=64 B=1024 rescore x4": dict(variant="bound", C=64, budget=1024, rescore=4),
    "lowrank-r2 C=64 B=1024 rescore x4": dict(variant="lowrank", rank=2, C=64, budget=1024, rescore=4),
    "lowrank-r2 C=64 B=1024 rescore x4 +tail": dict(variant="lowrank", rank=2, C=64, budget=1024, rescore=4, tail=True),
    "mean C=64 B=1024 (no rescore)": dict(variant="mean", C=64, budget=1024),
    "control: sink + window only (B=0)": dict(variant="mean", C=64, budget=0),
}


class SparseDecode:
    """Attention function: exact SDPA for prefill (and the fp16 arm); sparse 4-bit attention for decode steps."""

    def __init__(self, quant):
        self.quant, self.cfg, self.layers = quant, None, {}

    def reset(self, cfg, n0):
        self.cfg = cfg
        for st in self.layers.values():
            st["n"] = n0

    def load(self, cache, cap):
        """Quantize the prefilled cache of every layer (fp32 rotated copies, room for `cap` tokens)."""
        for i, layer in enumerate(cache.layers):
            k, v = layer.keys[0].float().cpu(), layer.values[0].float().cpu()
            hk, n, d = k.shape
            yk = torch.zeros(hk, cap, d)
            yv = torch.zeros(hk, cap, d)
            yk[:, :n], yv[:, :n] = compress(self.quant, k)[2], compress(self.quant, v)[2]
            self.layers[i] = {"yk": yk, "yv": yv, "n": n, "n0": n, "summ": {}}

    def _summ(self, st, key, build):
        if key not in st["summ"]:
            st["summ"][key] = build()
        return st["summ"][key]

    def __call__(self, module, query, key, value, attention_mask, **kw):
        if self.cfg is None or query.shape[2] != 1:
            return sdpa_attention_forward(module, query, key, value, attention_mask, **kw)
        st = self.layers[module.layer_idx]
        n = key.shape[2]
        if n > st["n"]:                                                          # quantize the new tokens
            new = slice(st["n"], n)
            st["yk"][:, new] = compress(self.quant, key[0, :, new].float().cpu())[2]
            st["yv"][:, new] = compress(self.quant, value[0, :, new].float().cpu())[2]
            st["n"] = n
        h, d = query.shape[1], query.shape[-1]
        if self.cfg["variant"] == "exact":                  # unquantized cache, fp32 on the CPU (MPS fp16 SDPA
            k, v = key[0].float().cpu(), value[0].float().cpu()            # gave NaNs at 32K with empty_cache)
            qq = query[0, :, 0].float().cpu().view(k.shape[0], h // k.shape[0], d)
            p = torch.softmax((kw.get("scaling") or d ** -0.5) * torch.einsum("hgd,hnd->hgn", qq, k), -1)
            out = torch.einsum("hgn,hnd->hgd", p, v).reshape(h, d).to(query.device, query.dtype)
            return out.view(1, 1, h, d), None
        yk, yv, n0 = st["yk"], st["yv"], st["n0"]
        hk = yk.shape[0]
        q = (query[0, :, 0].float().cpu() @ self.quant.rot).view(hk, h // hk, d)
        scale = kw.get("scaling") or d ** -0.5
        c = self.cfg
        logits = scale * torch.einsum("hgd,hnd->hgn", q, yk[:, :n])
        if c["variant"] == "all":
            keep = torch.ones(hk, n, dtype=torch.bool)
            s = None
        else:
            s = None if c["variant"].startswith("oracle") else self._summ(
                st, (c["C"], c.get("rank", 0), c.get("store", "fp16")),
                lambda: build_summaries(yk[:, :n0], c["C"], rank=c.get("rank", 0), store=c.get("store", "fp16")))
            keep = select(q, yk, n, s, variant=c["variant"], budget=c["budget"], sink=SINK, window=WINDOW,
                          scale=scale, rescore=c.get("rescore", 1), C=c["C"], logits=logits)
        if c.get("tail"):
            vm = self._summ(st, ("v", c["C"], c.get("store", "fp16")),
                            lambda: value_means(yv[:, :n0], c["C"], store=c.get("store", "fp16")))
            out = attend_tail(q, yk, yv, keep, s, vm, scale=scale, logits=logits)
        else:
            p = torch.softmax(logits.masked_fill(~keep[:, None], -float("inf")), -1)
            out = torch.einsum("hgn,hnd->hgd", p, yv[:, :n])
        out = (out.reshape(h, d) @ self.quant.rot.T).to(query.device, query.dtype)
        return out.view(1, 1, h, d), None


def hit(text, answer):
    return answer in re.sub(r"[\s,]", "", text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", nargs="+", default=[f"32768:{dd}:{i + 1}" for i, dd in
                                                     enumerate((0.15, 0.5, 0.85, 0.3, 0.65, 0.1, 0.4, 0.6, 0.75, 0.9))],
                    help="tokens:depth:seed")
    ap.add_argument("--arms", nargs="*", help="subset of arm names")
    ap.add_argument("--max-new", type=int, default=12)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--out", default="experiments/exp_24_landmark_sparse/results/e2e.json")
    a = ap.parse_args()
    arms = {k: v for k, v in ARMS.items() if not a.arms or k in a.arms}

    path = model_path()
    tok = AutoTokenizer.from_pretrained(path)
    attn = SparseDecode(quantizer(64))
    AttentionInterface.register("exp24_sparse", attn)
    AttentionMaskInterface.register("exp24_sparse", sdpa_mask)
    model = LlamaForCausalLM.from_pretrained(path, dtype=torch.float16 if a.device != "cpu" else torch.float32,
                                             attn_implementation="exp24_sparse").to(a.device).eval()
    eos = {tok.eos_token_id, *tok.convert_tokens_to_ids(["<|eot_id|>", "<|eom_id|>"])}
    results = []

    def step(cache, t):
        out = model(input_ids=torch.tensor([[t]], device=a.device), past_key_values=cache, use_cache=True)
        nxt = int(out.logits[0, -1].argmax())
        if a.device == "mps":           # the cache grows by one token per step; without this the MPS allocator
            torch.mps.empty_cache()     # keeps every slightly smaller freed block (45 GB after ~500 steps at 32K)
        return nxt

    for spec in a.prompts:
        tokens, depth, seed = spec.split(":")
        ids, span, answer, question, follow = build_prompt(tok, int(tokens), float(depth), int(seed))
        n0 = len(ids)
        cache = DynamicCache()
        attn.cfg = None
        t0 = time.time()
        with torch.inference_mode():
            for s in range(0, n0, 1024):
                out = model(input_ids=ids[None, s:s + 1024].to(a.device), past_key_values=cache, use_cache=True,
                            logits_to_keep=1)
            first = int(out.logits[0, -1].argmax())
            attn.load(cache, n0 + 512)
        print(f"prompt {spec}: {n0} tokens, prefill {time.time() - t0:.0f}s", flush=True)
        for arm, cfg in arms.items():
            t1 = time.time()
            cache.crop(n0)
            attn.reset(cfg, n0)
            qa = [(question, answer)] + follow
            turns, nxt = [], first
            with torch.inference_mode():
                for j, (qq, ans) in enumerate(qa):
                    if j:                                                      # follow-up turn, fed token by token
                        suffix = (f"<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{qq}<|eot_id|>"
                                  "<|start_header_id|>assistant<|end_header_id|>\n\n")
                        for t in tok(suffix, add_special_tokens=False)["input_ids"]:
                            nxt = step(cache, t)
                    gen = []
                    for _ in range(a.max_new):
                        if nxt in eos:
                            break
                        gen.append(nxt)
                        nxt = step(cache, nxt)
                    text = tok.decode(gen, skip_special_tokens=True)
                    turns.append({"question": qq, "answer": ans, "output": text, "correct": hit(text, ans)})
            row = {"prompt": spec, "tokens": n0, "arm": arm, "cfg": cfg, "turns": turns,
                   "correct": sum(t["correct"] for t in turns), "seconds": time.time() - t1}
            results.append(row)
            print(f"  {arm:45s} {row['correct']}/4 {row['seconds']:5.0f}s  " + " | ".join(t["output"][:12] for t in turns), flush=True)
        save(a.out, arms, results)


def save(out, arms, results):
    summary = {}
    for r in results:
        s = summary.setdefault(r["arm"], {"correct": 0, "total": 0, "needle": 0})
        s["correct"] += r["correct"]
        s["total"] += len(r["turns"])
        s["needle"] += r["turns"][0]["correct"]
    for arm, cfg in arms.items():
        if cfg["variant"] not in ("exact", "all", "oracle_token"):
            summary[arm]["bytes_1m_d128"] = step_bytes(2 ** 20, 128, cfg["C"], cfg["variant"], cfg.get("rank", 0),
                                                       cfg.get("store", "fp16"), cfg["budget"], SINK, WINDOW,
                                                       cfg.get("rescore", 1),
                                                       tail=cfg.get("tail", False))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump({"model": MODEL, "sink": SINK, "window": WINDOW, "summary": summary, "results": results}, fh,
                  indent=1)
    print(json.dumps({k: f"{v['correct']}/{v['total']}" for k, v in summary.items()}, indent=1))


if __name__ == "__main__":
    main()
