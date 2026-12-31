"""Development only. Dump selection signals for offline experiments on seen questions."""

import argparse
import gzip
import json
import threading
import time
import numpy as np

from experiments.atlas.atlas import ROOT, PROBE_MAX, load, prompt, probe
from experiments.atlas.atlas_blocks import attention_scores, boundaries, layout, selfcheck


def setup(limit):
    import torch
    from experiments.search.zoom_r1 import stop_after
    from transformers import AutoModelForCausalLM
    from bigger_bird.eval.niah import load_tokenizer
    from bigger_bird.runtime.model_config import MODEL_DIR

    threading.Thread(target=stop_after, args=(limit,), daemon=True).start()
    torch.set_grad_enabled(False)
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
    return model, tok


def main():
    import torch
    from bigger_bird.runtime.model_config import model_metadata

    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--count", type=int, default=128)
    a = p.parse_args()
    assert a.count <= 128
    t = time.perf_counter()
    model, tok = setup(210)
    out = ROOT / a.tag
    out.mkdir(exist_ok=False)
    err = selfcheck()
    print("vs masked SDPA", err, flush=True)
    meta = dict(gpu=torch.cuda.get_device_name(), model=model_metadata(), errors=err)
    with gzip.open(out / "dev.jsonl.gz", "wt", compresslevel=1) as f:
        for i in range(a.count):
            x = load(ROOT / "wiki_s1" / f"{i:04d}.json.gz")
            xs = dict(i=i, item=x)
            for top in [8, 32]:
                ids, starts, off = prompt(
                    tok, x["question"], x["docs"], x["first"][:top], PROBE_MAX
                )
                bounds = boundaries(x["docs"], starts, off)
                n = len(ids)
                pack = dict(
                    bounds=bounds,
                    starts=starts,
                    offsets=off.tolist(),
                    edges=layout(n, bounds)[1],
                )
                raw = {}
                for mode in ["dense", "sparse"] if i % 2 == 0 else ["sparse", "dense"]:
                    t0 = time.perf_counter()
                    raw[mode] = s = attention_scores(model, ids, bounds, mode)
                    pack[mode + "_ms"] = 1000 * (time.perf_counter() - t0)
                    assert np.isfinite(s).all()
                    pack[mode] = [
                        s[lo : lo + 8].sum(0).round(6).astype(float).tolist()
                        for lo in [8, 16]
                    ]
                if i == 0 and top == 8:
                    ref = attention_scores(model, ids, bounds, "oracle")
                    original, _ = probe(model, ids)

                    def cos(a, b):
                        return float(
                            np.dot(a.ravel(), b.ravel())
                            / (np.linalg.norm(a) * np.linalg.norm(b))
                        )

                    meta["cos_sparse"] = cos(raw["sparse"], ref)
                    meta["cos_dense"] = cos(raw["dense"][8:].sum(0), original)
                    print(
                        "probe cosine",
                        meta["cos_sparse"],
                        meta["cos_dense"],
                        flush=True,
                    )
                    assert min(meta["cos_sparse"], meta["cos_dense"]) > 0.98
                xs[str(top)] = pack
            print(json.dumps(xs, ensure_ascii=False), file=f)
            if i % 16 == 0:
                print(i, round(time.perf_counter() - t, 2), flush=True)
    meta.update(seconds=time.perf_counter() - t, count=a.count)
    (out / "run.json").write_text(json.dumps(meta, indent=2))
    print("done", a.count, meta["seconds"], flush=True)


if __name__ == "__main__":
    main()
