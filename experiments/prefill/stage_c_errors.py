"""Stage C (BUDGET_RD.md C.5): paired accuracy vs dense, and which needle each wrong answer names.

  python -m experiments.prefill.stage_c_errors <results dir> <work dir>

1. Paired exact test per length (1M, 2M, 4M) of each eviction arm against dense on the same prompts (dense scored by
   stage_c_report.value_correct, the arms by greedy exact match); two-sided exact McNemar on the discordant prompts.
2. Error attribution. The niah_multikey_1 prompts are regenerated locally (same builder and seed as bigger_bird.eval.niah,
   streamed one prompt at a time, cached as <work>/needles_<len>.json) to list every needle (key, value, depth).
   A sparse arm's wrong answer is matched by its generated value; dense's by its argmax at the first value position
   of the teacher-forced pass, compared with the first token of each other needle's value (Llama-3 splits numbers into
   3-digit tokens, so a chance match is ~1 in 1000 per needle). Needs the model's public tokenizer (downloaded into
   <work>/tok at the pinned revision).
"""
import json
import random
import re
import sys
from collections import Counter
from math import comb
from pathlib import Path

from experiments.prefill.stage_c_accuracy import TAGS
from experiments.prefill.stage_c_report import bucket, load, value_correct

LENGTH_BYTES = {"1M": (4900000, 7), "2M": (10000000, 7), "4M": (20000000, 15)}
ARMS = ("v3_evict", "v3sqrt_evict")


def needles(work, name):
    path = work / f"needles_{name}.json"
    if path.exists():
        return {int(k): v for k, v in json.loads(path.read_text()).items()}
    from bigger_bird.eval.ruler.ruler_dataset import _build_example
    from bigger_bird.eval.niah import _ids_to_text
    nbytes, last = LENGTH_BYTES[name]
    rng = random.Random(42 + 1_000_003)            # build_ruler_dataset's validation seed (seed 42)
    out = {}
    for idx in range(last + 1):
        ids, _, _ = _build_example("niah_multikey_1", rng, nbytes, 0.5)
        text = _ids_to_text(ids)
        q = re.search(r"What is the special magic (?P<k>[\w-]+)\?", text)
        out[idx] = {"query": q["k"], "needles": [(m.group(1), m.group(2), round(m.start() / len(text), 4))
                                                 for m in re.finditer(r"The special magic ([\w-]+) is: ([\w-]+)\.", text)]}
    path.write_text(json.dumps(out))
    return out


def tokenizer(work):
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    return Tokenizer.from_file(hf_hub_download("nvidia/Llama-3.1-Nemotron-8B-UltraLong-4M-Instruct", "tokenizer.json",
                                               revision="02ae0431f885eb8f4994112a7f132a38451abe52",
                                               local_dir=str(work / "tok")))


def main():
    results, work = Path(sys.argv[1]), Path(sys.argv[2])
    work.mkdir(parents=True, exist_ok=True)
    rows = load([results / f"{t}.json" for t in TAGS if (results / f"{t}.json").exists()])
    tok = tokenizer(work)
    first = lambda v: tok.encode(" " + v, add_special_tokens=False).ids[1]
    errors = Counter()
    for name in LENGTH_BYTES:
        rs = sorted([r for r in rows if bucket(r["tokens"]) == name and "forced" in r["results"].get("dense", {})
                     and all("exact" in r["results"].get(a, {}) for a in ARMS)], key=lambda r: r["idx"])
        d = [value_correct(r["results"]["dense"]["forced"]) for r in rs]
        for arm in ARMS:
            s = [bool(r["results"][arm]["exact"]) for r in rs]
            b, c = sum(x and not y for x, y in zip(s, d)), sum(y and not x for x, y in zip(s, d))
            p = min(1.0, 2 * sum(comb(b + c, k) for k in range(min(b, c) + 1)) / 2 ** (b + c)) if b + c else 1.0
            print(f"{name} n={len(rs)} {arm}: {sum(s)} vs dense {sum(d)}; only arm {b}, only dense {c}, p={p:.3f}")
        print(f"{name} either arm: {sum(any(r['results'][a]['exact'] for a in ARMS) for r in rs)}/{len(rs)}")
        nd = needles(work, name)
        for r in rs:
            info = nd[r["idx"]]
            gold = next(v for k, v, _ in info["needles"] if k == info["query"])
            assert gold == r["answers"][0], (name, r["idx"], gold, r["answers"])
            others = {v: depth for k, v, depth in info["needles"] if k != info["query"]}
            for arm in ARMS:
                res = r["results"][arm]
                if not res["exact"]:
                    m = re.search(r"\d{4,}", res.get("generated") or "")
                    errors[(name, arm, f"depth {others[m.group(0)]:.2f}" if m and m.group(0) in others else "no needle")] += 1
            f = r["results"]["dense"]["forced"]
            if not value_correct(f):
                t0 = f["argmax"][f["value_pos"]]
                hit = [depth for v, depth in others.items() if first(v) == t0]
                errors[(name, "dense", f"depth {hit[0]:.2f}" if hit else "no needle")] += 1
    print("\nwrong answers by the needle they name (needles at depth 0, 1/3, 1/2 = queried, 2/3):")
    for k, v in sorted(errors.items()):
        print(" ", *k, v)


if __name__ == "__main__":
    main()
