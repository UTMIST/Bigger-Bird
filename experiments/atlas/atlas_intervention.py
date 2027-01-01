"""Post-retrieval evidence edit on development examples. Never modifies the archive or the benchmark scores."""
import argparse
import json
import re
import time

import numpy as np

from experiments.atlas.atlas import (ROOT, FINAL_MAX, PROBE_MAX, NEUTRAL, answer_batch, load,
                            mentions, metrics, probe, prompt)
from experiments.atlas.atlas_pair import named, pair_plans


def edit(item, result):
    """Choose by route and presence of a unique numeric reference, regardless of correctness."""
    jump = result["trace"]["guided2"]
    value = item["answer"]
    if not jump or not re.fullmatch(r"[0-9,]{2,6}[0-9]", value):
        return None
    src, dst = jump[0]["src"], jump[0]["dst"]
    if dst in item["first"] or result["arms"]["guided2"]["ids"] != [src, dst]:
        return None
    docs = item["docs"]
    body = docs[dst][1]
    if body.count(value) != 1:
        return None
    new = value[:-1] + str((int(value[-1])+5) % 10)
    changed = {**docs, dst: [docs[dst][0], body.replace(value, new), *docs[dst][2:]]}
    return new, changed, src, dst


def neutral_route(model, tok, item):
    """Keep all original lexical features. Change only the question inside the attention probe."""
    q, docs = item["question"], item["docs"]
    _, starts, off = prompt(tok, q, docs, item["first"], PROBE_MAX)
    if len(named(q, docs, starts)) >= 2:
        signal = np.ones(len(off))
    else:
        ids, same, other = prompt(tok, NEUTRAL, docs, list(starts), PROBE_MAX + 128)
        assert starts == same
        # The question is a suffix. Verify that changing it never shifts any scored mention.
        last = max((s + len(docs[i][1]) for i, s in starts.items()), default=0)
        assert np.array_equal(off[off[:, 0] < last], other[other[:, 0] < last])
        signal, _ = probe(model, ids)
    plans, trace, _ = pair_plans(q, docs, starts, mentions(item["links"], starts, off, anchors=0), signal)
    _, used, _ = prompt(tok, q, docs, plans["guided2"], FINAL_MAX)
    return dict(id=item["id"], ids=list(used), titles=[docs[i][0] for i in used],
                lexical=plans["text2"], trace=trace["guided2"])


def main():
    import threading
    import torch
    from transformers import AutoModelForCausalLM
    from bigger_bird.eval.niah import load_tokenizer
    from bigger_bird.runtime.model_config import MODEL_DIR
    from experiments.search.zoom_r1 import stop_after

    p = argparse.ArgumentParser()
    p.add_argument("--index", default="wiki_s1")
    p.add_argument("--source", default="s2p")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--neutral-start", type=int, default=64)
    p.add_argument("--neutral-count", type=int, default=0)
    p.add_argument("--hard-seconds", type=int, default=125)
    p.add_argument("--tag", required=True)
    a = p.parse_args()
    t0 = time.time()
    threading.Thread(target=stop_after, args=(a.hard_seconds,), daemon=True).start()
    out = ROOT / a.tag
    out.mkdir(exist_ok=False, parents=True)
    tok = load_tokenizer()
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").eval().cuda()
    records = []
    for i in range(a.start, a.start+a.count):
        r = json.loads((ROOT / a.source / f"{i:04d}.json").read_text())
        if not r["trace"]["guided2"] or not re.fullmatch("[0-9,]{3,7}", r["answer"]):
            continue
        item = load(ROOT / a.index / f"{i:04d}.json.gz")
        assert item["id"] == r["id"]
        case = edit(item, r)
        if case is None:
            continue
        new, changed, src, dst = case
        docs = item["docs"]
        row = dict(i=i, id=r["id"], original=item["answer"], edited=new, src=src, dst=dst)
        # Separate, unpadded calls. Keep the question, reader and order fixed.
        for arm, d, ids in [("source_only", docs, [src]), ("both", docs, [src, dst]),
                            ("changed", changed, [src, dst])]:
            x, used, _ = prompt(tok, item["question"], d, ids, FINAL_MAX)
            assert list(used) == ids
            pred, = answer_batch(model, tok, [x])
            row[arm] = dict(response=pred, n=len(x), hit=metrics(pred, new if arm == "changed" else item["answer"])[0])
        records.append(row)
        print(row, flush=True)
    (out / "edits.json").write_text(json.dumps(dict(args=vars(a), seconds=time.time()-t0, records=records), indent=2))
    if a.neutral_count:
        for layer in model.model.layers:
            layer.self_attn.num_heads = model.config.num_attention_heads
            layer.self_attn.num_kv_heads = model.config.num_key_value_heads
        with (out / "neutral.jsonl").open("w") as f:
            for i in range(a.neutral_start, a.neutral_start + a.neutral_count):
                r = neutral_route(model, tok, load(ROOT / a.index / f"{i:04d}.json.gz"))
                print(json.dumps(r), file=f, flush=True)
                if (i + 1 - a.neutral_start) % 32 == 0:
                    print("Neutral", i + 1 - a.neutral_start, round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
