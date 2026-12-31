"""Time one reader at a time after cached CPU retrieval. See ATLAS.md."""

import argparse
import json
import random
import statistics
import threading
import time

import numpy as np

from experiments.atlas.atlas import (
    ROOT,
    FINAL_MAX,
    PROBE_MAX,
    answer_batch,
    load,
    mentions,
    probe,
    prompt,
    routes,
)
from experiments.atlas.atlas_pair import named, pair_plans

ARMS = ["bm2", "bm8", "bm32", "text2", "lexical", "guided2"]


def one(item, arm, model, tok):
    import torch

    torch.cuda.synchronize()
    start = time.perf_counter()
    q, docs, first = item["question"], item["docs"], item["first"]
    used_probe = False
    if arm.startswith("bm"):
        ids = first[: int(arm[2:])]
    else:
        seq, starts, off = prompt(tok, q, docs, first, PROBE_MAX)
        flat = np.ones(len(seq))
        if arm == "lexical":
            ids = routes(q, docs, item["links"], starts, off, flat, flat)[0][arm]
        else:
            used_probe = arm == "guided2" and len(named(q, docs, starts)) < 2
            signal = probe(model, seq)[0] if used_probe else flat
            edges = mentions(item["links"], starts, off, anchors=0)
            ids = pair_plans(q, docs, starts, edges, signal)[0][arm]
    seq, used, _ = prompt(tok, q, docs, ids, PROBE_MAX if arm == "bm32" else FINAL_MAX)
    torch.cuda.synchronize()
    middle = time.perf_counter()
    (pred,) = answer_batch(model, tok, [seq])
    torch.cuda.synchronize()
    end = time.perf_counter()
    return dict(
        ms=(end - start) * 1000,
        prep_ms=(middle - start) * 1000,
        answer=pred,
        ids=list(used),
        probe=used_probe,
        tokens=len(seq),
    )


def main():
    import torch
    from transformers import AutoModelForCausalLM
    from bigger_bird.runtime.model_config import MODEL_DIR
    from bigger_bird.eval.niah import load_tokenizer
    from experiments.search.zoom_r1 import stop_after

    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    a = p.parse_args()
    threading.Thread(target=stop_after, args=(180,), daemon=True).start()
    out = ROOT / a.tag
    out.mkdir(exist_ok=False)
    tok = load_tokenizer()
    model = (
        AutoModelForCausalLM.from_pretrained(
            MODEL_DIR, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .eval()
        .cuda()
    )
    for layer in model.model.layers:
        layer.self_attn.num_heads = model.config.num_attention_heads
        layer.self_attn.num_kv_heads = model.config.num_key_value_heads
    rng = random.Random(42)
    sample = rng.sample(range(64, 320), 48)
    rows = []
    for i in [51, 42] + sample:
        item = load(ROOT / "wiki_s1" / f"{i:04d}.json.gz")
        order = rng.sample(ARMS, len(ARMS))
        arms = {k: one(item, k, model, tok) for k in order}
        if i < 64:
            continue
        rows.append(dict(i=i, id=item["id"], arms=arms))
        if len(rows) % 8 == 0:
            print(
                len(rows),
                {
                    k: round(statistics.median(r["arms"][k]["ms"] for r in rows))
                    for k in ARMS
                },
                flush=True,
            )
            (out / "latency.json").write_text(
                json.dumps(
                    dict(model=MODEL_DIR, gpu=torch.cuda.get_device_name(), rows=rows)
                )
            )


if __name__ == "__main__":
    main()
