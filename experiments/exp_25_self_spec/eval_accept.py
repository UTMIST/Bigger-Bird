"""Measured self-draft acceptance with the real model on long document prompts (RTX 3080, NF4, greedy).

Per prompt (exp 22 `gen_traces.doc_prompts`: NIAH essay haystack + "summarize in ~200 words, then answer"):
  1. plain greedy reference (`max_new` tokens), keeping its exact cache;
  2. offline chain acceptance per draft view (`accept_profile`): the leading-match run L_t from every position, so
     tokens per verify for chain self-speculation at any gamma <= gmax follows exactly (`simulate_chain`);
  3. end-to-end runs of the generator (`self_spec_generate`): exp 22's Token Recycling + prompt-lookup tree alone,
     the self-draft chain merged into that tree, and the hierarchical draft (TR / PLD trees verified by the sparse
     draft). Output is compared with the reference token by token.

Draft views: StreamingLLM sink + window (budget 0) at two windows, and exp 24 landmark selection (fp8 mean keys,
C = 32, lse over the GQA group, + landmark tail) at several budgets. Sink 64, window 256 unless named.

  SCRATCH=~/scratch BB_QUANT=nf4 python -m experiments.exp_25_self_spec.eval_accept --tokens 8192 --n-docs 2 \
      --out experiments/exp_25_self_spec/results/accept_8k.json
  # CPU / Apple MPS stand-in: Llama-3.2-1B-Instruct (exp 24's model), prompt texts dumped from doc_prompts
  python -m experiments.exp_25_self_spec.eval_accept --model 1b --prompts-json prompts.json --tokens 32768 ...
"""
import argparse
import json
import os
import time

import torch

from experiments.exp_25_self_spec.draft_attn import SelfSpecAttention, install
from experiments.exp_25_self_spec.self_spec import accept_profile, plain_greedy, self_spec_generate, simulate_chain

LM = dict(C=32, variant="mean", store="fp8", sink=64, window=256, tail=True)
VIEWS = {
    "sink64+window256": dict(C=32, budget=0, sink=64, window=256, tail=False),
    "sink64+window1280": dict(C=32, budget=0, sink=64, window=1280, tail=False),
    "landmark B=256": dict(LM, budget=256),
    "landmark B=512": dict(LM, budget=512),
    "landmark B=1024": dict(LM, budget=1024),
    "landmark B=1024 no tail": dict(LM, budget=1024, tail=False),
    "landmark B=2048": dict(LM, budget=2048),
    "landmark B=4096": dict(LM, budget=4096),
}
RUNS = {
    "tr24 (exp22 baseline)": dict(gamma=0, tr_size=15, pld_len=8, max_nodes=24),
    "chain4 + tr/pld": dict(gamma=4, tr_size=15, pld_len=8, max_nodes=40),
    "chain6 + tr/pld": dict(gamma=6, tr_size=15, pld_len=8, max_nodes=40),
    "hier8 (draft tree 16) + tr/pld": dict(gamma=8, draft_tree=16, draft_tr_size=7, draft_pld_len=8, tr_size=15,
                                           pld_len=8, max_nodes=40),
    "chain6 alone": dict(gamma=6, tr_size=0, pld_len=0),
}


@torch.inference_mode()
def tie_gap(model, ids, ref, toks, d, chunk):
    """At the first divergence d: the full model's logit gap between the reference token and the run's token, given the
    common prefix, and its top-1 / top-2 margin there. A gap near zero means a near-tie that batched vs sequential
    float rounding can flip (exp 22 saw 0.06 in BF16), not a lossiness bug."""
    from transformers import DynamicCache
    from experiments.exp_25_self_spec.self_spec import _prefill
    dev = next(model.parameters()).device
    seq = torch.cat([ids, torch.tensor(ref[:d], dtype=ids.dtype)]).to(dev)[None]
    logits = _prefill(model, seq, DynamicCache(config=model.config), chunk)
    top2 = logits.topk(2).values
    return {"gap": float(logits[ref[d]] - logits[toks[d]]), "top2_margin": float(top2[0] - top2[1]),
            "ref_tok": ref[d], "run_tok": toks[d]}


def first_diff(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))


def load(which, device):
    """-> (model, tokenizer, eos ids, description)."""
    if which == "8b":
        from experiments.exp_21_kascade.common import QUANT, load_model, load_tok
        tok = load_tok()
        return load_model(), tok, [tok.eos_token_id], f"DeepSeek-R1-Distill-Llama-8B {QUANT}"
    from transformers import AutoTokenizer, LlamaForCausalLM
    from experiments.exp_24_landmark_sparse.capture import MODEL, model_path
    path = os.environ.get("BB_1B_PATH") or model_path()
    tok = AutoTokenizer.from_pretrained(path)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = LlamaForCausalLM.from_pretrained(path, dtype=dtype, attn_implementation="sdpa")
    eos = [tok.eos_token_id, *tok.convert_tokens_to_ids(["<|eot_id|>", "<|eom_id|>"])]
    return model.to(device).eval(), tok, eos, f"{MODEL} {dtype} ({device})"


def get_prompts(tok, target, n, start, path):
    if path:
        with open(path) as f:
            return json.load(f)[str(target)][start:start + n]
    from experiments.exp_22_decode_speed.gen_traces import doc_prompts
    return [text for _, text in doc_prompts(tok, start + n, nbytes=4 * target)[start:]]


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default="8192")
    ap.add_argument("--n-docs", type=int, default=2)
    ap.add_argument("--doc-start", type=int, default=0, help="skip the first prompts (split runs across GPU holds)")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--gmax", type=int, default=8)
    ap.add_argument("--views", nargs="*", help="subset of VIEWS (default all)")
    ap.add_argument("--runs", nargs="*", help="subset of RUNS (default all)")
    ap.add_argument("--run-view", default="landmark B=1024", help="draft view for the end-to-end runs")
    ap.add_argument("--prefill-chunk", type=int, default=4096)
    ap.add_argument("--model", default="8b", choices=["8b", "1b"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else
                    "mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--prompts-json", help="{target tokens: [prompt text]} instead of building doc_prompts")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    views = {k: v for k, v in VIEWS.items() if a.views is None or k in a.views}
    runs = {k: v for k, v in RUNS.items() if a.runs is None or k in a.runs}

    model, tok, eos, desc = load(a.model, a.device)
    results = json.load(open(a.out))["results"] if os.path.exists(a.out) else []
    for target in [int(x) for x in a.tokens.split(",")]:
        prompts = get_prompts(tok, target, a.n_docs, a.doc_start, a.prompts_json)
        for j, text in enumerate(prompts):
            ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                          return_tensors="pt", return_dict=True)["input_ids"][0]
            n0 = ids.numel()
            row = {"target": target, "doc": a.doc_start + j, "prompt_tokens": n0, "max_new": a.max_new}
            attn = install(model, SelfSpecAttention(**views.get(a.run_view, VIEWS[a.run_view])))
            sync(a.device)
            t0 = time.time()
            ref, cache = plain_greedy(model, ids, a.max_new, eos=eos, prefill_chunk=a.prefill_chunk, keep_cache=True)
            sync(a.device)
            peak = torch.cuda.max_memory_allocated() / 1e9 if a.device == "cuda" else 0.0
            row.update(ref_tokens=len(ref), ref_seconds=time.time() - t0, ref_text=tok.decode(ref)[:400],
                       peak_gb=peak)
            print(f"[{target} doc {a.doc_start + j}] {n0} prompt tokens, {len(ref)} generated in "
                  f"{row['ref_seconds']:.0f}s, peak {row['peak_gb']:.1f} GB", flush=True)
            row["views"] = {}
            for name, cfg in views.items():
                attn = install(model, SelfSpecAttention(**cfg))
                t1 = time.time()
                prof = accept_profile(model, attn, n0, ref, cache, gmax=a.gmax)
                L = prof["L"]
                agree = [sum(r[k] for r in prof["agree"] if len(r) > k) / max(1, sum(len(r) > k for r in prof["agree"]))
                         for k in range(a.gmax)]
                sim = {g: simulate_chain(L, g)[0] for g in range(1, a.gmax + 1)}
                row["views"][name] = {"cfg": cfg, "L": L, "mean_run": sum(L) / len(L), "agree_by_depth": agree,
                                      "tokens_per_verify": sim, "kept_tokens_per_head": prof["kept"],
                                      "seconds": time.time() - t1}
                print(f"  {name:28s} kept/head {prof['kept']:7.0f}  top-1 agree {agree[0]:.3f}  "
                      + " ".join(f"g{g}:{sim[g]:.2f}" for g in (2, 4, 6, 8) if g in sim)
                      + f"  ({time.time() - t1:.0f}s)", flush=True)
            del cache
            if a.device == "cuda":
                torch.cuda.empty_cache()
            elif a.device == "mps":
                torch.mps.empty_cache()
            row["runs"] = {}
            attn = install(model, SelfSpecAttention(**VIEWS[a.run_view]))
            for name, kw in runs.items():
                t1 = time.time()
                res = self_spec_generate(model, attn, ids, a.max_new, eos=eos, prefill_chunk=a.prefill_chunk, **kw)
                res.pop("tr_table")
                toks = res.pop("tokens")
                d = first_diff(toks, ref)
                res.update(kw=kw, view=a.run_view, match=d is None, first_diff=d, n_tokens=len(toks),
                           seconds=time.time() - t1)
                if d is not None and d < min(len(toks), len(ref)):
                    res["divergence"] = tie_gap(model, ids, ref, toks, d, a.prefill_chunk)
                row["runs"][name] = res
                print(f"  run {name:32s} tok/verify {res['tokens_per_step']:.2f}  draft fwd/verify "
                      f"{res['draft_forwards_per_step']:.2f}  nodes {res['avg_nodes']:.1f}  src "
                      f"{res['accepted_by_source']}  match {d is None} ({d}, {res.get('divergence', {}).get('gap')})  "
                      f"{res['seconds']:.0f}s", flush=True)
            results.append(row)
            os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
            with open(a.out, "w") as f:
                json.dump({"model": desc, "results": results}, f, indent=1)


if __name__ == "__main__":
    main()
