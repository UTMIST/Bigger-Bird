"""Does FP8 prefill (W8A8 GEMMs, bigger_bird/runtime/fp8.py) change answers? Paired BF16 vs FP8 on the same prompts.

One model (Bigger Bird v3 default config: v8 kernel + KV eviction, fused kernels, MLP chunk, CPU embedding, in-place
residual). Every decoder projection exists twice, BF16 and FP8, and the arms swap them in, so each prompt is
tokenized once and run through every arm back to back; FP8 is the only difference. FP8 arms also decode with the
FP8 GEMV (weight-only), as they would in use.

Tasks: RULER `niah` (single needle) and `niah_multikey_1` at ~127K tokens (exact match, as bigger_bird.eval.eval_niah), and
LongCodeQA 64K / 128K from exp 20 (no-CoT answer letter, as experiments/exp_20_sota_long_context/run.py).
Per item and arm: correctness, first-token KL(BF16 || arm) over the full vocabulary, top-1 agreement, and whether the
greedy continuation is identical. Acceptance target: accuracy within 5 points of BF16 on every task.

  python -m experiments.prefill.fp8_accuracy --arms bf16,w8a8,w8a8_fast --tag fp8acc
  Trillium: sbatch experiments/prefill/fp8_accuracy_trillium.sbatch

Results: $BB_RESULTS/fp8acc/<tag>.json (rewritten after every item; reruns with the same tag resume).
"""
import argparse
import json
import os
import re
import time
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import DynamicCache

from bigger_bird.attention import attention as rd
from bigger_bird.runtime.cpu_embed import install_cpu_embedding
from bigger_bird.eval.eval_niah import build
from bigger_bird.runtime.fp8 import FP8Linear
from bigger_bird.runtime.fused import install_fused
from bigger_bird.runtime.inplace_residual import install_inplace_residual
from bigger_bird.runtime.mlp_chunk import install_chunked_mlp
from bigger_bird.runtime.model_config import model_metadata, tokenize_prompt
from bigger_bird.eval.niah import load_tokenizer, prepare_task

RESULTS = Path(os.environ.get("BB_RESULTS", "/vol/results")) / "fp8acc"
ATTN = {"sink": 64, "window": 16384, "vertical": 512, "exact_tail": 256, "kv_evict": True, "evict_pool": 8,
        "evict_keep": 16384, "kernel_impl": "v8"}
ATTN_NAMES, MLP_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj"), ("gate_proj", "up_proj", "down_proj")


class Linears:
    """BF16 and FP8 copies of every decoder projection; `set(arm)` puts one set in place."""

    def __init__(self, model):
        self.slots = []
        for layer in model.model.layers:
            for parent, names in ((layer.self_attn, ATTN_NAMES), (layer.mlp, MLP_NAMES)):
                for name in names:
                    lin = getattr(parent, name)
                    self.slots.append((parent, name, lin, FP8Linear(lin)))
        torch.cuda.empty_cache()

    def set(self, arm):
        for parent, name, lin, f in self.slots:
            if arm == "bf16":
                setattr(parent, name, lin)
            else:
                f.prefill, f.fast_accum = {"weight": ("bf16", False), "w8a8": ("w8a8", False),
                                           "w8a8_fast": ("w8a8", True)}[arm]
                setattr(parent, name, f)


def niah_items(tokenizer, task, nbytes, n, depth):
    rows, _ = prepare_task(tokenizer, task, nbytes, n, depth=depth)
    for r in rows:
        ids = tokenize_prompt(tokenizer, r["text"], truncation=False)["input_ids"]
        yield {"id": f"{task}-{r['idx']}", "task": task, "ids": ids, "answer": r["answer"],
               "answers": r.get("answers")}


def lcqa_items(tokenizer, task, max_tokens, limit):
    from experiments.exp_20_sota_long_context.run import Prompter
    from experiments.exp_20_sota_long_context.tasks import load_task
    pr = Prompter(tokenizer, max_tokens)
    rows = load_task(task)[:limit or None]
    for r in rows:
        ids, _ = pr.build(r)
        yield {"id": r["id"], "task": task, "ids": ids, "gold": r["gold"], "letter_ids": pr.letter_ids}


def score_niah(item, gen):
    if item["answers"]:
        flat = re.sub(r"\s", "", gen)
        return all(a in flat for a in item["answers"])
    first = re.search(r"\d+(?:,\d{3})*", gen)
    return bool(first and first[0].replace(",", "") == item["answer"])


@torch.inference_mode()
def run(model, tokenizer, item, max_new):
    x = torch.tensor([item["ids"]], device="cuda")
    cache = DynamicCache(config=model.config)
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
        t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0.record()
        out = model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1)
        t1.record()
        logp = out.logits[0, -1].float().log_softmax(-1)
        del out
        nxt = logp.argmax().view(1, 1)
        gen = [int(nxt)]
        n = len(item["ids"])
        for i in range(max_new - 1):
            if gen[-1] in (tokenizer.eos_token_id,):
                break
            # explicit positions: after KV eviction the cache is shorter than the prompt
            o = model(input_ids=nxt, position_ids=torch.tensor([[n + i]], device="cuda"), past_key_values=cache,
                      use_cache=True)
            nxt = o.logits[0, -1].argmax().view(1, 1)
            gen.append(int(nxt))
    torch.cuda.synchronize()
    del cache
    res = {"prefill_s": t0.elapsed_time(t1) / 1000, "gen_ids": gen}
    if "letter_ids" in item:
        probs = logp[item["letter_ids"]].softmax(-1)
        res["pred"] = "ABCD"[int(probs.argmax())]
        res["correct"] = res["pred"] == item["gold"]
        res["probs"] = [round(float(p), 5) for p in probs]
    else:
        res["generated"] = tokenizer.decode(gen, skip_special_tokens=True)
        res["correct"] = score_niah(item, res["generated"])
    return res, logp


def summarize(rows, arms):
    out = {}
    for task in sorted({r["task"] for r in rows}):
        rs = [r for r in rows if r["task"] == task]
        s = {"n": len(rs)}
        for a in arms:
            s[f"acc_{a}"] = 100 * sum(r["arms"][a]["correct"] for r in rs) / len(rs)
            s[f"prefill_{a}"] = sum(r["arms"][a]["prefill_s"] for r in rs) / len(rs)
            if a != "bf16":
                s[f"delta_pp_{a}"] = s[f"acc_{a}"] - s["acc_bf16"]
                s[f"gain_loss_{a}"] = [sum(r["arms"][a]["correct"] and not r["arms"]["bf16"]["correct"] for r in rs),
                                       sum(r["arms"]["bf16"]["correct"] and not r["arms"][a]["correct"] for r in rs)]
                s[f"mean_kl_{a}"] = sum(r["arms"][a]["kl"] for r in rs) / len(rs)
                s[f"max_kl_{a}"] = max(r["arms"][a]["kl"] for r in rs)
                s[f"top1_agree_{a}"] = 100 * sum(r["arms"][a]["top1_agree"] for r in rs) / len(rs)
                s[f"same_gen_{a}"] = 100 * sum(r["arms"][a]["same_gen"] for r in rs) / len(rs)
        out[task] = s
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arms", default="bf16,w8a8,w8a8_fast")
    p.add_argument("--niah", default="niah:30,niah_multikey_1:20", help="task:count pairs at --bytes, depth 0.5")
    p.add_argument("--bytes", type=int, default=512000)
    p.add_argument("--lcqa", default="lcqa128k,lcqa64k", help="exp 20 LongCodeQA buckets ('' = none)")
    p.add_argument("--lcqa-limit", type=int, default=0)
    p.add_argument("--max-tokens", type=int, default=128000)
    p.add_argument("--max-new", type=int, default=10)
    p.add_argument("--mlp-chunk", type=int, default=8192)
    p.add_argument("--tag", required=True)
    a = p.parse_args()
    arms = a.arms.split(",")
    if arms[0] != "bf16":
        raise SystemExit("the first arm must be bf16 (the reference)")

    tokenizer = load_tokenizer()
    model = build("vs", ATTN, [])
    install_fused(model)
    install_chunked_mlp(model, a.mlp_chunk)
    install_cpu_embedding(model)
    install_inplace_residual(model)
    lin = Linears(model)

    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{a.tag}.json"
    report = json.loads(path.read_text()) if path.exists() else {
        **model_metadata(), "attn": ATTN, "arms": arms, "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "fused": True, "mlp_chunk": a.mlp_chunk, "items": []}
    done = {r["id"] for r in report["items"]}

    def items():
        for spec in filter(None, a.niah.split(",")):
            task, cnt = spec.split(":")
            yield from niah_items(tokenizer, task, a.bytes, int(cnt), 0.5)
        for task in filter(None, a.lcqa.split(",")):
            yield from lcqa_items(tokenizer, task, a.max_tokens, a.lcqa_limit)

    warmed = False
    for item in items():
        if item["id"] in done:
            continue
        if not warmed:                                   # compile every arm's kernels once, untimed
            for arm in arms:
                lin.set(arm)
                run(model, tokenizer, item, 2)
            warmed = True
        row = {"id": item["id"], "task": item["task"], "tokens": len(item["ids"]), "arms": {}}
        ref_logp = None
        for arm in arms:
            lin.set(arm)
            res, logp = run(model, tokenizer, item, a.max_new)
            if arm == "bf16":
                ref_logp = logp
            else:
                res["kl"] = float((ref_logp.exp() * (ref_logp - logp)).sum())
                res["top1_agree"] = int(logp.argmax()) == int(ref_logp.argmax())
                res["same_gen"] = res["gen_ids"] == row["arms"]["bf16"]["gen_ids"]
            row["arms"][arm] = res
        report["items"].append(row)
        report["summary"] = summarize(report["items"], arms)
        path.write_text(json.dumps(report, indent=1))
        print(f"{time.strftime('%H:%M:%S')} {item['id']} tok={row['tokens']} " + " ".join(
            f"{arm}={'Y' if r['correct'] else 'n'}/{r['prefill_s']:.2f}s" + (f"/kl={r['kl']:.4f}" if 'kl' in r else "")
            for arm, r in row["arms"].items()), flush=True)

    print("\n=== summary (accuracy %, delta vs bf16 in points, [fp8 right & bf16 wrong, bf16 right & fp8 wrong]) ===")
    for task, s in report["summary"].items():
        line = f"{task:18s} n={s['n']:3d} bf16={s['acc_bf16']:5.1f}% ({s['prefill_bf16']:.2f}s)"
        for arm in arms[1:]:
            line += (f" | {arm}={s[f'acc_{arm}']:5.1f}% d={s[f'delta_pp_{arm}']:+5.1f} {s[f'gain_loss_{arm}']} "
                     f"kl={s[f'mean_kl_{arm}']:.4f} top1={s[f'top1_agree_{arm}']:.0f}% ({s[f'prefill_{arm}']:.2f}s)")
        print(line)
    print("DONE", path, flush=True)


if __name__ == "__main__":
    main()
