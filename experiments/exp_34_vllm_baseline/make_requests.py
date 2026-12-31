"""Exp 34: tokenized requests for the vLLM / FOLD baselines, identical to exp 31's bench_honest prompts.

Uses exp 31's own builder (bench_honest.exp33_prompts: exp 33 eval_plan_v2 held-out documents rendered with the chat
prefix + document + question + chat suffix; 6 per length) so every system sees the same token ids. Writes FOLD's
request format, one JSON object per line: {"id", "task", "input_ids", "max_new_tokens"}. Runs in the bb venv.

  python -m experiments.exp_34_vllm_baseline.make_requests --lengths 131072 524288 --new 256 1024 \
      --out-dir /scratch/dwjj/results/exp_34
"""
import argparse
import json
from pathlib import Path


def main(argv=None):
    from experiments.exp_21_kascade.common import MODEL, load_tok
    from experiments.exp_31_fast_spec.bench_honest import exp33_prompts
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", type=int, nargs="+", default=[131072, 524288])
    ap.add_argument("--new", type=int, nargs="+", default=[256, 1024])
    ap.add_argument("--out-dir", default="/scratch/dwjj/results/exp_34")
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    prompts = exp33_prompts(load_tok(MODEL), a.lengths, out)
    for L, rows in prompts.items():
        for n in a.new:
            p = out / f"requests_{L}_{n}.jsonl"
            with p.open("w") as f:
                for i, r in enumerate(rows):
                    f.write(json.dumps({"id": f"{r['source']}{i}_L{L}", "task": r["source"],
                                        "input_ids": r["ids"].tolist(), "max_new_tokens": n}) + "\n")
            print(f"wrote {p}: {len(rows)} requests, prompt tokens {[len(r['ids']) for r in rows]}", flush=True)


if __name__ == "__main__":
    main()
