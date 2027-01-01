"""Question-conditioned title jumps on a fixed archive. See ATLAS.md for the experiment.

The model sees BM25 abstracts once to score names, plus an optional control read.
A jump fetches a page whose title the source text mentions. No generated search text.
"""
import argparse
import gzip
import hashlib
import json
import math
import re
import string
import time
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.atlas.atlas_index import ROOT, key
from experiments.search.keyword import words

INSTRUCTION = ("Answer the question with just the short answer, without explanation. "
               "Use the following articles if provided.\n\n")
MIDDLE = (8, 24)
NEUTRAL = "What is the main topic?"
PROBE_MAX = 6144
FINAL_MAX = 2048


def normalize(s):
    s = s.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def metrics(prediction, answer):
    """HotpotQA answer EM and token F1, on the entire decoded response."""
    p, a = normalize(prediction), normalize(answer)
    yn = {"yes", "no", "noanswer"}
    both = sum((Counter(p.split()) & Counter(a.split())).values())
    f1 = 0. if (not both or (p != a and (p in yn or a in yn))) else 2 * both / (len(p.split()) + len(a.split()))
    return int(p == a), f1


def load(path):
    with gzip.open(path, "rt") as f:
        x = json.load(f)
    for field in ("docs", "links"):
        x[field] = {int(k): v for k, v in x[field].items()}
    return x


def prompt(tok, question, docs, ids, limit):
    """Pack whole title/body pairs, with absolute token offsets for a mention in a body."""
    from bigger_bird.runtime.model_config import render_prompt
    content = INSTRUCTION
    starts = {}
    for i in ids:
        title, body = docs[i][:2]
        content += title + "\n"
        starts[i] = len(content)
        content += body + "\n\n"
    chat = render_prompt(tok, content + "Question: " + question)
    enc = tok(chat, add_special_tokens=False, return_offsets_mapping=True)
    shift = chat.index(content)
    if len(enc["input_ids"]) > limit:
        if not ids:
            raise ValueError("oversize question")
        return prompt(tok, question, docs, ids[:-1], limit)
    return enc["input_ids"], {i: shift + s for i, s in starts.items()}, np.array(enc["offset_mapping"])


def mentions(links, starts, offsets, anchors=5):
    """Return candidate edges to pages outside the 5 anchor documents. No gold labels."""
    ends = offsets[:, 1]
    begins = offsets[:, 0]
    covered = set(list(starts)[:anchors])
    for rank, (source, base) in enumerate(starts.items()):
        for a, b, dest in links[source]:
            if dest in covered:
                continue
            # Ignore zero-width special tokens. An offset can repeat for UTF-8 byte pieces.
            match = np.flatnonzero((ends > base + a) & (begins < base + b))
            if len(match):
                yield source, dest, rank, a, b, int(match[0]), int(match[-1]) + 1


def routes(question, docs, links, starts, offsets, active, neutral):
    """Hold the first five results fixed. Fill up to three slots with unique title destinations."""
    first = list(starts)
    plans = {"bm8": first[:8], "bm32": first}
    q = set(words(question))
    rows = []
    for src, dst, rank, a, b, lo, hi in mentions(links, starts, offsets):
        phrase = docs[src][1][a:b]
        length = len(key(phrase).split())
        prior = min(2., math.sqrt(length)) / math.sqrt(1 + rank)
        # Lexical control has the same title graph, plus question overlap in target text.
        overlap = len(q.intersection(words(docs[dst][1])))
        lift = active[lo:hi] / np.sqrt(neutral[lo:hi] + 1e-8)
        rows.append(dict(src=src, dst=dst, span=[a, b], mention=phrase, lo=lo, hi=hi,
                         lexical=prior * (1 + overlap), neutral=prior * float(neutral[lo:hi].max()),
                         raw=prior * float(active[lo:hi].max()), contrast=prior * float(lift.max())))
    traces = {}
    for arm in ("lexical", "neutral", "raw", "contrast"):
        picked = first[:5]
        traces[arm] = []
        for row in sorted(rows, key=lambda v: -v[arm]):
            if row["dst"] not in picked:
                picked.append(row["dst"])
                traces[arm].append(row)
                if len(picked) == 8:
                    break
        plans[arm] = list(dict.fromkeys(picked + first))[:8]
    return plans, traces


def probe(model, ids):
    import torch
    from bigger_bird.attention.lean_prefill import lean_prefill
    signal = {"r": 1}
    with torch.inference_mode():
        _, _, sec = lean_prefill(model, torch.tensor([ids], device="cuda"), dense=True, zoom=signal, upto=MIDDLE[1])
    return signal["scores"][slice(*MIDDLE)].sum(0).cpu().numpy(), sec


def answer_batch(model, tok, batch):
    """Greedy HF generation. All arms use the same chat template, reader and answer limit."""
    import torch
    dev = model.device
    pad = tok.pad_token_id
    n = max(len(ids) for ids in batch)
    mat = torch.tensor([[pad] * (n-len(s)) + list(s) for s in batch], device=dev)
    mask = torch.arange(n, device=dev)[None, :] >= n - torch.tensor([len(s) for s in batch], device=dev)[:, None]
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|eot_id|>"), tok.convert_tokens_to_ids("<|end_of_text|>")}
    with torch.inference_mode():
        gen = model.generate(input_ids=mat, attention_mask=mask.long(), max_new_tokens=24,
                             do_sample=False, pad_token_id=pad, eos_token_id=sorted(eos))
    return [s.strip() for s in tok.batch_decode(gen[:, n:].cpu(), skip_special_tokens=True)]


def prepare(model, tok, question, docs, links, first):
    ids, starts, off = prompt(tok, question, docs, first, PROBE_MAX)
    ctrl, same, _ = prompt(tok, NEUTRAL, docs, list(starts), PROBE_MAX + 128)
    assert starts == same
    active, sa = probe(model, ids)
    neutral, sn = probe(model, ctrl)
    plans, trace = routes(question, docs, links, starts, off, active, neutral)
    return plans, trace, dict(probe_tokens=len(ids), control_tokens=len(ctrl), active_s=sa, neutral_s=sn)


def prepare_pair(model, tok, question, docs, links, first):
    from experiments.atlas.atlas_pair import named, pair_plans
    ids, starts, off = prompt(tok, question, docs, first, PROBE_MAX)
    # The 8-article lexical control is run on the same title matches as in S1.
    flat = np.ones(len(ids))
    base, paths = routes(question, docs, links, starts, off, flat, flat)
    plans = {k: base[k] for k in ("bm8", "bm32", "lexical")}
    active, sec = (flat, 0.) if len(named(question, docs, starts)) >= 2 else probe(model, ids)
    pairs, trace, explicit = pair_plans(question, docs, starts, mentions(links, starts, off, anchors=0), active)
    trace["lexical"] = [{k: e[k] for k in ("src", "dst", "mention", "span", "lexical")} for e in paths["lexical"]]
    return {**plans, **pairs}, trace, dict(probe_tokens=len(ids) if sec else 0, active_s=sec, neutral_s=0.,
                                           explicit=explicit)


def evaluate(model, tok, item, arms, pair=False):
    t0 = time.perf_counter()
    docs = item["docs"]
    fn = prepare_pair if pair else prepare
    plans, trace, diag = fn(model, tok, item["question"], docs, item["links"], item["first"])
    plans["closed"] = []
    by_arm, inputs = {}, {}
    for arm, ids in plans.items():
        prompt_ids, used, _ = prompt(tok, item["question"], docs, ids, PROBE_MAX if arm == "bm32" else FINAL_MAX)
        by_arm[arm] = dict(ids=list(used), tokens=len(prompt_ids))
        if arm in arms:
            inputs.setdefault(tuple(prompt_ids), []).append(arm)
    diag["routing_wall_s"] = time.perf_counter() - t0
    for length in (False, True):
        batch = [k for k in inputs if (len(k) > FINAL_MAX) == length]
        if not batch:
            continue
        for k, pred in zip(batch, answer_batch(model, tok, batch), strict=True):
            for arm in inputs[k]:
                by_arm[arm]["response"] = pred
    # Only score after routing and answering. Both titles present is a retrieval metric, not proof of reasoning.
    gold = set(item["support"])
    for result in by_arm.values():
        titles = {docs[i][0] for i in result["ids"]}
        result["both"] = int(gold <= titles)
        if "response" in result:
            result["em"], result["f1"] = metrics(result["response"], item["answer"])
    used = {i for v in by_arm.values() for i in v["ids"]}
    meta = {k: item[k] for k in ("id", "question", "answer", "kind", "support", "bm25_s", "expand_s")}
    pages = {i: [docs[i][0], *docs[i][2:]] for i in sorted(used)}
    return dict(**meta, **diag, arms=by_arm, trace=trace, pages=pages, wall_s=time.perf_counter()-t0)


def main():
    import threading
    import torch
    from transformers import AutoModelForCausalLM
    from bigger_bird.attention.lean_prefill import lean_prefill
    from bigger_bird.runtime.model_config import MODEL_DIR, model_metadata
    from bigger_bird.eval.niah import load_tokenizer
    from experiments.search.zoom_r1 import stop_after
    p = argparse.ArgumentParser()
    p.add_argument("--index", default="wiki_s1")
    p.add_argument("--tag", required=True)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--pair", action="store_true")
    p.add_argument("--arms")
    p.add_argument("--hard-seconds", type=int, default=240)
    a = p.parse_args()
    if a.arms is None:
        a.arms = "bm2,bm8,bm32,lexical,text2,guided2,closed" if a.pair else "bm8,bm32,lexical,raw,contrast,closed"
    t0 = time.time()
    threading.Thread(target=stop_after, args=(a.hard_seconds,), daemon=True).start()
    src = ROOT / a.index
    info = json.loads((src / "index.json").read_text())
    assert a.start >= 0 and a.count > 0
    if not (src / f"{a.start+a.count-1:04d}.json.gz").is_file():
        raise ValueError("Requested questions have not yet been indexed")
    out = ROOT / a.tag
    out.mkdir(parents=True, exist_ok=False)
    tok = load_tokenizer()
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").eval().cuda()
    # Metadata used by lean_prefill. Keep stock HF forward and generate for all answers.
    for layer in model.model.layers:
        layer.self_attn.num_heads = model.config.num_attention_heads
        layer.self_attn.num_kv_heads = model.config.num_key_value_heads
    test = prompt(tok, "Which city is in France?", {0: ["France", "Paris is in France."]}, [0], FINAL_MAX)[0]
    with torch.inference_mode():
        x = torch.tensor([test], device="cuda")
        ref = model(x, use_cache=False).logits[0, -1].float()
        _, got, _ = lean_prefill(model, x, dense=True)
        diff = float((ref - got).abs().mean())
        if ref.argmax() != got.argmax() or diff > .15:
            raise RuntimeError(f"HF check failed {diff}")
    print("Ready. HF logits mean absolute error", diff, flush=True)
    run = dict(index=info, args=vars(a), model=model_metadata(), gpu=torch.cuda.get_device_name(0),
               start=t0, check_mae=diff, torch=torch.__version__,
               source={f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                       for f in ("atlas.py", "atlas_index.py", "atlas_pair.py")})
    arms = a.arms.split(",")
    totals = Counter()
    for i in range(a.start, a.start+a.count):
        if time.time() - t0 > a.hard_seconds - 10:
            break
        r = evaluate(model, tok, load(src / f"{i:04d}.json.gz"), arms, a.pair)
        (out / f"{i:04d}.json").write_text(json.dumps(r, ensure_ascii=False))
        for k, v in r["arms"].items():
            totals[k] += v["both"]
            if "em" in v:
                totals[k+"_em"] += v["em"]
        run.update(completed=i+1-a.start, elapsed=time.time()-t0, totals=dict(totals),
                   peak_gb=torch.cuda.max_memory_allocated()/1e9)
        if i == a.start or (i+1-a.start) % 16 == 0 or i == a.start+a.count-1:
            print(run["completed"], round(run["elapsed"], 1), dict(totals), flush=True)
            (out / "run.json").write_text(json.dumps(run, indent=2))


if __name__ == "__main__":
    main()
