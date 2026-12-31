"""Stage P (BUDGET_RD.md): does stage F hold on a second model family? Dense attention only, no Bigger Bird.

  BB_GPU=none BB_MODEL=nemotron4m modal run bigger_bird/runtime/app.py::run_cpu --module bigger_bird.runtime.get_model --args "Qwen/Qwen2.5-7B-Instruct-1M"
  BB_GPU=none BB_MODEL=nemotron4m modal run bigger_bird/runtime/app.py::run_cpu --module bigger_bird.attention.dilute_second --args "--prep --model <name>"
  bash experiments/search/launch_longmem.sh <tag> "--model <name>" bigger_bird.attention.dilute_second

BB_MODEL=nemotron4m only sets the chat prompt format and a context limit that never binds; the model here is --model.
Prompts: niah_multikey_1 (4 needles, one queried), depth 0.5, seed 42, the generator and text of stages C and F.
Length: the longest of ~1M / 512K / 256K tokens at which plain dense gets all of the gate prompts (idx 16-19) right.
The far-filler factor D keeps D x tokens at ~8M, stage F's 8 x 1M. Arms, on idx 0.. (not the gate's prompts):
  base     plain dense
  ctx      far filler x D for every row before the last 256 (the text's tokens)
  q        far filler x D for the last 256 rows and the answer only
  needle   far filler x D for the rows of the four needle sentences only
  filler   as ctx, but the needle sentences' rows are left alone
  s4       positions stretched x 4 (only if 4 x tokens is within the model's trained length)
Readout: teacher-forced "The answer is: <gold>."; right = the argmax at every token of the value is the gold one.
Files in /vol/results/dil2/<tag>/.
"""
import argparse
import json
import sys
import threading
import time
import traceback
from pathlib import Path

import torch

VOL = Path("/vol")
OUT = VOL / "results/dil2"
BYTES = (4600000, 2300000, 1150000)
GATE = range(16, 20)
SINK, WINDOW, TAIL = 64, 16384, 256
PREFIX = "The answer is: "
ARMS = ("base", "ctx", "q", "needle", "filler", "s4")


def tokenizer_of(name):
    from transformers import PreTrainedTokenizerFast
    tok = PreTrainedTokenizerFast.from_pretrained(VOL / "models" / name)
    probe = "One of the special magic numbers is 2940341.\nWhat is it?"
    if tok.decode(tok(probe, add_special_tokens=False)["input_ids"]) != probe:
        raise RuntimeError("tokenizer round trip failed")
    tok.model_max_length = 1 << 30
    return tok


def prep(name, only=0):
    from bigger_bird.runtime.model_config import tokenize_prompt
    from bigger_bird.eval.niah import prepare_task
    from experiments.prefill.scale_1m import needle_spans
    tok = tokenizer_of(name)
    for size in (only,) if only else (120000, *BYTES):
        path = OUT / "prompts" / name / f"{size}.pt"
        if path.exists():
            continue
        t0, rows = time.time(), []
        got, skipped = prepare_task(tok, "niah_multikey_1", size, 1 if size == 120000 else GATE[-1] + 1, depth=0.5)
        for r in got:
            ids = tokenize_prompt(tok, r["text"], truncation=False)["input_ids"]
            nd = needle_spans(tok, r["text"])
            assert sum(x["query"] for x in nd) == 1 and next(x for x in nd if x["query"])["value"] == r["answers"][0]
            rows.append({"idx": r["idx"], "ids": torch.tensor(ids, dtype=torch.int32), "needles": nd,
                         "gold": r["answers"][0], "end": r["text"][-200:]})
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(rows, path)
        print(size, len(rows), "prompts, tokens", [len(r["ids"]) for r in rows], f"skipped {skipped}, "
              f"{time.time() - t0:.0f}s", [len(x["tokens"]) for x in rows[0]["needles"]], repr(rows[0]["end"]), flush=True)


def load(name):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(VOL / "models" / name, dtype=torch.bfloat16).cuda().eval()
    return ready(model)


def ready(model):
    """The attributes `lean_prefill` reads from RDAttention, on a plain HF attention (Llama or Qwen2)."""
    c = model.config
    for layer in model.model.layers:
        a = layer.self_attn
        a.num_heads, a.num_kv_heads = c.num_attention_heads, c.num_key_value_heads
    return model


def dilution(arm, n, length, needles, factor):
    """`diluted_attention`'s settings for an arm: prompt length n, full length (with the forced answer) `length`."""
    if arm in ("base", "s4"):
        return None
    protect = torch.zeros(length, dtype=torch.bool)
    protect[:SINK] = True
    spans = [(x["tokens"][0], x["tokens"][-1] + 1) for x in needles]
    for a, b in spans:
        protect[a:b] = True
    out = {"factor": float(factor), "window": WINDOW, "protect": protect,
           "rows": {"ctx": (0, n - TAIL), "filler": (0, n - TAIL), "q": (n - TAIL, length), "needle": (0, 0)}[arm]}
    if arm in ("needle", "filler"):
        out["redo"] = [(a, b, arm == "needle") for a, b in spans]
    return out


@torch.inference_mode()
def forced(model, tok, row, arm, factor):
    from bigger_bird.attention.lean_prefill import lean_prefill
    from experiments.prefill.scale_1m import stretch_positions
    dev = model.lm_head.weight.device
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    ans, at = enc(PREFIX + row["gold"] + "."), 0
    alt = [enc(PREFIX + x["value"] + ".") for x in row["needles"]]
    while all(a[at] == ans[at] for a in alt):               # the first position where the four values differ
        at += 1
    first = next(i for i in range(len(ans)) if any(c.isdigit() for c in tok.decode(ans[:i + 1])))
    n = len(row["ids"])
    ids = torch.cat([row["ids"].long(), torch.tensor(ans[:-1])])[None].to(dev)
    dil = dilution(arm, n, ids.shape[1], row["needles"], factor)
    if dil:
        dil["protect"] = dil["protect"].to(dev)
    probe = {"rows": [n - 1 + first], "out": [], "spans": [torch.tensor(x["tokens"], device=dev) for x in row["needles"]]}
    pos = stretch_positions(n, 4, extra=len(ans) - 1) if arm == "s4" else None
    _, logits, sec = lean_prefill(model, ids, dense=True, last=len(ans), positions=pos, probe=probe, dilute=dil)
    lp = logits.log_softmax(-1)
    top = lp.argmax(-1).tolist()
    end = len(ans) - 1                                      # the value's tokens; a merged "." would break this
    assert tok.decode(ans[first:end]).strip() == row["gold"], (tok.decode(ans), first, end)
    mass = torch.stack([x[0] for x in probe["out"]])        # [layers, 4 mean + 4 max + 1]
    k, half = len(row["needles"]), len(probe["out"]) // 2
    gold = [x["query"] for x in row["needles"]].index(True)
    return {"right": top[first:end] == ans[first:end], "said": tok.decode(top[first:end]), "gold_logp":
            float(sum(lp[i, ans[i]] for i in range(first, end))), "seconds": round(sec, 2),
            "needle_logp": [float(lp[at, a[at]]) for a in alt], "gold_needle": gold,
            "needle_mass": mass[half:, :k].mean(0).tolist(), "probe": mass.tolist(), "argmax_text": tok.decode(top),
            "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1) if ids.is_cuda else None}


@torch.inference_mode()
def checks(model, ids):
    """lean dense = the HF forward; factor 1 = plain dense; factor 1 through `redo` too."""
    from bigger_bird.attention.lean_prefill import lean_prefill
    n, dev = len(ids), model.lm_head.weight.device
    x = ids.long()[None].to(dev)
    ref = model(input_ids=x, use_cache=False, logits_to_keep=1).logits[0, -1].float().log_softmax(-1)
    out = {"tokens": n}
    protect = torch.zeros(n, dtype=torch.bool, device=dev)
    protect[:SINK] = True
    one = {"factor": 1.0, "window": min(WINDOW, n // 4), "protect": protect, "rows": (0, n - TAIL)}
    for name, dil in (("lean", None), ("x1", one), ("x1_redo", {**one, "redo": [(n // 2, n // 2 + 20, True)]}),
                      ("x8", {**one, "factor": 8.0})):
        lp = lean_prefill(model, x, dense=True, dilute=dil)[1].log_softmax(-1)
        out[name] = {"kl": float((ref.exp() * (ref - lp)).sum()), "same_top": bool(ref.argmax() == lp.argmax())}
    out["ok"] = all(out[k]["kl"] < 5e-3 and out[k]["same_top"] for k in ("lean", "x1", "x1_redo"))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="directory name in /vol/models")
    p.add_argument("--prep", action="store_true")
    p.add_argument("--tag", default="")
    p.add_argument("--bytes", type=int, default=0, help="skip the gate and use this size (with --prep: build only this size)")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=16)
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--max-minutes", type=float, default=100)
    a = p.parse_args()
    if a.prep:
        prep(a.model, a.bytes)
        return
    from experiments.search import longmem_run as lr
    from experiments.search.zoom_r1 import stop_after
    threading.Thread(target=stop_after, args=(60 * (a.max_minutes + 15),), daemon=True).start()
    t_start, out = time.time(), OUT / a.tag
    out.mkdir(parents=True, exist_ok=True)
    sys.stdout = lr.Tee(out / f"stdout_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.txt")
    rep = {"args": vars(a), "arms": ARMS, "gate": {}, "rows": [], "errors": []}
    save = lambda: lr.write_json(out / "report.json", rep)
    tok, model = tokenizer_of(a.model), load(a.model)
    limit = model.config.max_position_embeddings
    get = lambda size: torch.load(OUT / "prompts" / a.model / f"{size}.pt")
    rep["checks"] = checks(model, get(120000)[0]["ids"])
    print("CHECKS", json.dumps(rep["checks"]), flush=True)
    save()
    if not rep["checks"]["ok"]:
        raise RuntimeError("lean / diluted dense disagrees with the HF forward")

    size = a.bytes
    for s in () if size else BYTES:
        res = []
        for row in get(s)[GATE[0]:GATE[-1] + 1]:
            if len(row["ids"]) + 32 > limit:
                res.append({"right": False, "said": "too long"})
            else:
                res.append({k: v for k, v in forced(model, tok, row, "base", 1).items() if k != "probe"})
            print(f"GATE {s} tok={len(row['ids'])} {json.dumps(res[-1])}", flush=True)
            if not res[-1]["right"]:
                break
        rep["gate"][s] = res
        save()
        if len(res) == len(GATE) and all(r["right"] for r in res):
            size = s
            break
    if not size:
        print("STOP: plain dense misses at every length", flush=True)
        return
    rows = get(size)
    n0 = sum(len(r["ids"]) for r in rows) / len(rows)
    factor = 2 ** round(torch.log2(torch.tensor(8 * 1048576 / n0)).item())
    rep.update(size=size, factor=factor, mean_tokens=n0)
    print(f"LENGTH {size} bytes, ~{n0:.0f} tokens, factor {factor}", flush=True)
    for row in rows[a.start:a.start + a.count]:
        if time.time() - t_start > 60 * a.max_minutes:
            print("out of time", flush=True)
            break
        rec = {"idx": row["idx"], "tokens": len(row["ids"]), "gold": row["gold"], "arms": {},
               "depths": [x["depth"] for x in row["needles"]]}
        for arm in a.arms.split(","):
            if arm == "s4" and 4 * len(row["ids"]) > limit * 1.05:
                continue
            try:
                r = rec["arms"][arm] = forced(model, tok, row, arm, factor)
                print(f"idx={row['idx']} {arm:6s} right={r['right']} logp={r['gold_logp']:.2f} said={r['said']!r} "
                      f"gold={row['gold']} mass={r['needle_mass'][r['gold_needle']]:.4f} {r['seconds']:.0f}s", flush=True)
            except Exception:                                   # noqa: BLE001 (log it, keep the other arms)
                rep["errors"].append([row["idx"], arm, traceback.format_exc()])
                print("ERROR", row["idx"], arm, traceback.format_exc(), flush=True)
        rep["rows"].append(rec)
        save()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
