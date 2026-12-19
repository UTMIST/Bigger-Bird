"""Capture real lm_head inputs and drafter predictions from R1-Distill-Llama-8B (local RTX 3080, NF4 body, BF16 head).

hidden  Teacher-forces each gen_traces.py trace (prompt + greedy output) in one forward and saves the final
        RMSNorm output (the lm_head input, BF16) at every generated position. With --eagle, also runs the EAGLE-3
        drafter teacher-forced over the same sequence and saves its depth-1 ranked draft list (top 256 draft ids
        mapped to target ids) for each generated token, plus the drafter's d2t vocabulary.
gen     Batched greedy generations on GSM8K train questions (disjoint from the trace prompts): a token-frequency
        corpus of the model's own outputs for FR-Spec.

  SCRATCH=~/scratch python -m experiments.exp_27_lm_head.capture hidden \
      --traces ~/scratch/logs/exp22/traces.json --eagle --out ~/scratch/bb-a5/out/hidden.pt
  SCRATCH=~/scratch python -m experiments.exp_27_lm_head.capture gen --n 192 --max-new 384 \
      --out ~/scratch/bb-a5/out/gen_gsm8k.json
"""
import argparse
import glob
import json
import os
import time

import torch

from experiments.exp_21_kascade.common import MODEL, load_model, load_tok

EAGLE_REPO = "yuhuili/EAGLE3-DeepSeek-R1-Distill-LLaMA-8B"


@torch.inference_mode()
def hidden(a):
    traces = json.load(open(os.path.expanduser(a.traces)))
    model = load_model()
    print("lm_head dtype", model.lm_head.weight.dtype, tuple(model.lm_head.weight.shape), flush=True)
    eagle = tap = None
    if a.eagle:
        from experiments.exp_22_decode_speed.eagle3 import Eagle3Drafter, HiddenStateTap
        eagle = Eagle3Drafter.from_pretrained(EAGLE_REPO, embed_tokens=model.model.embed_tokens, device="cuda",
                                              dtype=torch.bfloat16)
        tap = HiddenStateTap(model, fc=eagle.fc)
    grab = {}
    hook = model.model.norm.register_forward_hook(lambda m, i, o: grab.__setitem__("h", o.detach()))
    hs, toks, kinds, drafts = [], [], [], []
    for n, tr in enumerate(traces):
        t0 = time.time()
        p, g = tr["prompt_ids"], tr["gen_ids"]
        seq = torch.tensor([p + g], device="cuda")
        if tap is not None:
            tap.clear()
            tap.install()
        model(input_ids=seq[:, :-1], use_cache=False, logits_to_keep=1)
        h = grab["h"][0, len(p) - 1:]                         # predicts g[0..]
        hs.append(h.cpu())
        toks.append(torch.tensor(g))
        kinds += [tr["kind"]] * len(g)
        if eagle is not None:
            tap.remove()
            feat = tap.get(clear=True)                        # [1, S-1, 4096] fc-projected taps, positions 0..S-2
            eagle.reset_kv()
            out_h, _ = eagle.forward_layer(feat[:, :-1], seq[:, 1:-1], is_causal=True)
            # out_h[j] (tap j, token j+1) predicts token j+2: gen token g[i] at position P+i uses j = P+i-2
            out = out_h[0, len(p) - 2:]
            ranked = []
            for c in range(0, out.shape[0], 512):
                lg = eagle.lm_head(eagle.norm(out[c:c + 512])).float()
                ranked.append(eagle.map_draft_to_target(lg.topk(256, dim=-1).indices).int().cpu())
            drafts.append(torch.cat(ranked))
            # the first generated token comes from prefill, EAGLE never drafts it (row 0 is a placeholder)
        print(f"{n} {tr['kind']}: {len(p)}+{len(g)} tokens, {time.time() - t0:.1f}s", flush=True)
    hook.remove()
    res = {"h": torch.cat(hs), "tok": torch.cat(toks), "kind": kinds,
           "lengths": [len(t["gen_ids"]) for t in traces]}
    if eagle is not None:
        res["eagle_ranked"] = torch.cat(drafts)
        res["eagle_vocab"] = eagle.map_draft_to_target(torch.arange(eagle.draft_vocab_size, device="cuda")).cpu()
    os.makedirs(os.path.dirname(os.path.expanduser(a.out)), exist_ok=True)
    torch.save(res, os.path.expanduser(a.out))
    print("saved", res["h"].shape, flush=True)


@torch.inference_mode()
def gen(a):
    import pandas as pd
    f = glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/datasets--openai--gsm8k/snapshots/*/main/train-*.parquet"))[0]
    qs = pd.read_parquet(f)["question"].tolist()[a.start:a.start + a.n]
    tok, model = load_tok(MODEL), load_model()
    pad = tok.eos_token_id
    eos = {tok.eos_token_id, 128001, 128009}
    out = []
    t0 = time.time()
    for b in range(0, len(qs), a.batch):
        ids = [tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True,
                                       return_tensors="pt", return_dict=True)["input_ids"][0].tolist()
               for q in qs[b:b + a.batch]]
        m = max(map(len, ids))
        x = torch.tensor([[pad] * (m - len(i)) + i for i in ids], device="cuda")
        att = torch.tensor([[0] * (m - len(i)) + [1] * len(i) for i in ids], device="cuda")
        y = model.generate(input_ids=x, attention_mask=att, max_new_tokens=a.max_new, do_sample=False,
                           pad_token_id=pad)
        for row in y[:, m:].tolist():
            cut = next((j for j, t in enumerate(row) if t in eos), len(row))
            out.append(row[:cut + 1])
        print(f"batch {b // a.batch}: {sum(map(len, out))} tokens, {time.time() - t0:.0f}s", flush=True)
        json.dump(out, open(os.path.expanduser(a.out), "w"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hidden")
    h.add_argument("--traces", required=True)
    h.add_argument("--eagle", action="store_true")
    h.add_argument("--out", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--n", type=int, default=192)
    g.add_argument("--start", type=int, default=0)
    g.add_argument("--batch", type=int, default=32)
    g.add_argument("--max-new", type=int, default=384)
    g.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    {"hidden": hidden, "gen": gen}[a.cmd](a)


if __name__ == "__main__":
    main()
