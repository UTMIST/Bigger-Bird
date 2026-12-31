"""Capture real decode-time queries and the KV cache of a small Llama on a long needle prompt (CPU / Apple MPS).

DeepSeek-R1-Distill-Llama-8B is not on this machine, so the default model is Llama-3.2-1B-Instruct (unsloth's
ungated copy): 16 layers, 32 query / 8 KV heads (GQA 4, as the 8B), head_dim 64 (the 8B has 128), 128K RoPE.

The prompt is a synthetic haystack of varied sentences with one needle ("The special magic number for <city> is
<7 digits>.") at `--depth` and three distractor facts of other templates elsewhere; the question asks for the needle.
Prefill runs in chunks; a registered attention function (SDPA underneath, so outputs are unchanged) records the
post-RoPE queries of the last `--tail` prompt positions and of `--gen` greedy decode steps, and the final KV cache.
K / V are compressed with bigger_bird/attention/turbo_kv's 4-bit quantizer (evenly spaced codebook, seed 0) and saved as codes.

  python -m experiments.exp_24_landmark_sparse.capture --tokens 32768 --depth 0.5 --out <dir>
"""
import argparse
import glob
import os
import random
import time

import torch
from transformers import AttentionInterface, AutoTokenizer, DynamicCache, LlamaForCausalLM
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

from experiments.exp_24_landmark_sparse.quant import quantizer

MODEL = "unsloth/Llama-3.2-1B-Instruct"

SUBJ = ["The committee", "A young engineer", "The old lighthouse keeper", "Our neighbor", "The river guide",
        "A visiting professor", "The baker on Main Street", "The museum curator", "Every farmer in the valley",
        "The orchestra", "A quiet librarian", "The ship's captain", "The city council", "A traveling merchant"]
VERB = ["described", "remembered", "argued about", "carefully repaired", "wrote a letter about", "photographed",
        "measured", "sold", "painted", "studied", "laughed about", "mapped", "planned", "forgot"]
OBJ = ["the broken bridge", "a winter harvest", "the copper kettle", "an unusual storm", "the northern road",
       "a wooden canoe", "the village archive", "a strange melody", "the garden wall", "the price of salt",
       "a lost umbrella", "the clock tower", "an early train", "the coastal fog", "a stack of maps"]
TAIL = ["before the festival began", "during a long afternoon", "without telling anyone", "for the third time",
        "while the rain continued", "after a heated debate", "at the edge of town", "with great patience",
        "in the spring of that year", "as the market closed", "despite the cold wind", "near the old mill"]
CITIES = ["Lisbon", "Nairobi", "Oslo", "Montevideo", "Hanoi", "Calgary", "Tbilisi", "Adelaide"]
DISTRACT = [("The access code for the green locker is {}.", "What is the access code for the green locker?"),
            ("The serial number of the heron printer is {}.", "What is the serial number of the heron printer?"),
            ("The ticket number for the Danube ferry is {}.", "What is the ticket number for the Danube ferry?")]


def haystack(rng, n_sent):
    return [f"{rng.choice(SUBJ)} {rng.choice(VERB)} {rng.choice(OBJ)} {rng.choice(TAIL)}." for _ in range(n_sent)]


def build_prompt(tok, tokens, depth, seed):
    """-> (prompt ids, needle token span [a, b), answer, question, follow-ups [(question, answer)] for the
    distractor facts). Sized to ~`tokens` tokens."""
    rng = random.Random(seed)
    city, answer = rng.choice(CITIES), str(rng.randrange(1000000, 10000000))
    needle = f"The special magic number for {city} is {answer}."
    question = f"What is the special magic number for {city}? Answer with the number only."
    sents = haystack(rng, max(8, tokens // 12))
    codes = [str(rng.randrange(100000, 1000000)) for _ in DISTRACT]
    plant = [(depth, needle)] + [(dd, t.format(c)) for dd, (t, _), c
                                 in zip((0.2, 0.45, 0.75) if depth > 0.6 else (0.3, 0.65, 0.9), DISTRACT, codes)]
    follow = [(f"{qq} Answer with the number only.", c) for (_, qq), c in zip(DISTRACT, codes)]
    for _ in range(3):                                        # fit the token count
        body = list(sents)
        for dd, s in sorted(plant, reverse=True):
            body.insert(int(len(body) * dd), s)
        text = " ".join(body)
        msgs = [{"role": "user", "content": "Read the document and answer the question.\n\n" + text + "\n\n" + question}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
        n = len(enc["input_ids"])
        if abs(n - tokens) < 0.01 * tokens:
            break
        sents = sents[:int(len(sents) * tokens / n)] if n > tokens else sents + haystack(rng, int(len(sents) * (tokens / n - 1)) + 1)
    lo = prompt.index(needle) + needle.index(answer)
    hi = lo + len(answer)
    span = [i for i, (a, b) in enumerate(enc["offset_mapping"]) if a < hi and b > lo]
    return torch.tensor(enc["input_ids"]), (span[0], span[-1] + 1), answer, question, follow


class Recorder:
    def __init__(self):
        self.on, self.tail, self.q, self.k, self.v = False, 0, {}, {}, {}

    def __call__(self, module, query, key, value, attention_mask, **kw):
        if self.on:
            i = module.layer_idx
            t = min(self.tail, query.shape[2])
            self.q.setdefault(i, []).append(query[0, :, -t:].float().cpu())     # [H, t, d] post-RoPE
            self.k[i], self.v[i] = key[0], value[0]                             # full cache so far [Hk, n, d]
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kw)


def model_path():
    hits = glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/models--{MODEL.replace('/', '--')}/snapshots/*"))
    return hits[0] if hits else MODEL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=32768)
    ap.add_argument("--depth", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tail", type=int, default=4, help="prompt positions whose queries are kept")
    ap.add_argument("--gen", type=int, default=12, help="greedy decode steps (their queries are kept too)")
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rec = Recorder()
    AttentionInterface.register("capture", rec)
    AttentionMaskInterface.register("capture", sdpa_mask)
    path = model_path()
    tok = AutoTokenizer.from_pretrained(path)
    dtype = torch.float16 if a.device != "cpu" else torch.float32
    model = LlamaForCausalLM.from_pretrained(path, dtype=dtype, attn_implementation="capture").to(a.device).eval()
    ids, span, answer, question, _ = build_prompt(tok, a.tokens, a.depth, a.seed)
    n = len(ids)
    print(f"prompt {n} tokens, needle tokens {span} ({span[0] / n:.2f} depth), answer {answer}", flush=True)
    cache = DynamicCache()
    t0 = time.time()
    with torch.inference_mode():
        for s in range(0, n, a.chunk):
            last = s + a.chunk >= n
            rec.on, rec.tail = last, a.tail
            out = model(input_ids=ids[None, s:s + a.chunk].to(a.device), past_key_values=cache, use_cache=True,
                        logits_to_keep=1)
        prefill_s = time.time() - t0
        gen, positions = [], list(range(n - a.tail, n))
        nxt = int(out.logits[0, -1].argmax())
        rec.tail = 1
        eos = {tok.eos_token_id, *tok.convert_tokens_to_ids(["<|eot_id|>", "<|eom_id|>"])}
        for i in range(a.gen):
            if nxt in eos:
                break
            gen.append(nxt)
            positions.append(n + i)
            out = model(input_ids=torch.tensor([[nxt]], device=a.device), past_key_values=cache, use_cache=True)
            nxt = int(out.logits[0, -1].argmax())
    text = tok.decode(gen, skip_special_tokens=True)
    print(f"prefill {prefill_s:.0f}s; dense answer: {text!r} (correct={answer in text})", flush=True)

    layers = sorted(rec.k)
    d = rec.k[0].shape[-1]
    quant = quantizer(d)
    res = {"model": MODEL, "tokens": n, "depth": a.depth, "seed": a.seed, "needle": span, "answer": answer,
           "question": question, "generated": text, "correct": answer in text, "positions": positions,
           "prefill_s": prefill_s, "scale": d ** -0.5, "kc": [], "kn": [], "vc": [], "vn": [], "q": [],
           "quant_err": []}
    for i in layers:
        k, v = rec.k[i].float().cpu(), rec.v[i].float().cpu()
        kc, kn = quant.encode(k)
        vc, vn = quant.encode(v)
        q = torch.cat(rec.q[i], 1)                                                  # [H, T, d]
        res["kc"].append(kc), res["kn"].append(kn), res["vc"].append(vc), res["vn"].append(vn)
        res["q"].append(q.half())
        # reference: how far dense attention over the 4-bit cache is from attention over the original fp16 cache
        kh, vh = quant.decode(kc, kn, torch.float32), quant.decode(vc, vn, torch.float32)
        g = q.shape[0] // k.shape[0]
        errs = []
        for t, p in enumerate(positions):
            m = p + 1
            qq = q[:, t].view(k.shape[0], g, d)
            o1 = torch.softmax(torch.einsum("hgd,hnd->hgn", qq, k[:, :m]) * d ** -0.5, -1) @ v[:, :m]
            o2 = torch.softmax(torch.einsum("hgd,hnd->hgn", qq, kh[:, :m]) * d ** -0.5, -1) @ vh[:, :m]
            errs.append(((o2 - o1).norm(dim=-1) / o1.norm(dim=-1)).flatten())
        res["quant_err"].append(torch.cat(errs).median().item())
    os.makedirs(a.out, exist_ok=True)
    f = os.path.join(a.out, f"cap_{n // 1024}k_d{int(a.depth * 100)}_s{a.seed}.pt")
    torch.save(res, f)
    print(f"saved {f}; 4-bit vs fp16 attention rel-L2 (median per layer): "
          + " ".join(f"{e:.3f}" for e in res["quant_err"]), flush=True)


if __name__ == "__main__":
    main()
