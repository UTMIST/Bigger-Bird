"""LongMemEval method development on the pilot's 10 practice questions (BUDGET_RD.md H.2). No answers are generated: it
logs, per question, how strongly each way of choosing text points at the evidence.

  skim      Bigger Bird over the standard prompt, with the question attention of every head per 32-token block
  skim_q    the same with the question also at the very start (`qfirst` style: inside the 64 tokens every token sees)
  reread    the pilot's 16K re-read, same logging
  check     every chat message read on its own, "does it help answer the question?": the Yes / No logits, for several
            wordings; and the log-probability of the question given the message

/vol/results/lme/<tag>/<idx>_<question>.npz, with the spans needed to score it in <idx>_<question>.json
"""
import argparse
import json
import time

import numpy as np
import torch

from experiments.search import longmem_run as run
from bigger_bird.eval import longmemeval as lme
from experiments.prefill import scale_1m as s1
from bigger_bird.runtime.batch_forward import answer_logp, last_logits
from bigger_bird.attention.lean_prefill import lean_prefill

MARK = "@@@@"
CHECKS = {
    "q_first": "Question (asked on {date}): {q}\n\nHere is one message from my past chats with an assistant:\n" + MARK +
               "\n\nDoes this message contain information that helps answer the question? Reply with only Yes or No.",
    "q_last": "Here is one message from my past chats with an assistant:\n" + MARK + "\n\nQuestion (asked on {date}): {q}\n"
              "Does the message contain information that helps answer the question? Reply with only Yes or No.",
    "search": "I am searching my old chats for everything needed to answer this question: {q}\n\nMessage:\n" + MARK +
              "\n\nCould any part of this message be needed for the answer? Reply with only Yes or No."}
LIKELY = "Here is one message from my past chats with an assistant:\n" + MARK + "\n\nWrite a question that this message helps answer."


def pieces(tokenizer, text):
    """Token ids of the rendered chat prompt before and after MARK."""
    from bigger_bird.runtime.model_config import render_prompt, tokenize_prompt
    a, b = render_prompt(tokenizer, text).split(MARK)
    return tokenize_prompt(tokenizer, a)["input_ids"], tokenizer(b, add_special_tokens=False)["input_ids"]


def windows(item, size=256, least=64):
    """(session, message number, a, b) pieces of every chat message, at most `size` + `least` tokens."""
    out, j = [], 0
    for i, s in enumerate(item["spans"]["sessions"]):
        for t in s["turns"]:
            a, b = t["span"]
            cuts = list(range(a, b, size))
            if len(cuts) > 1 and b - cuts[-1] < least:
                cuts.pop()
            out += [(i, j, x, y) for x, y in zip(cuts, cuts[1:] + [b])]
            j += 1
    return out


def check_seqs(tokenizer, item, text, wins, suffix=()):
    pre, post = pieces(tokenizer, text)
    ids, sess = item["ids"], item["spans"]["sessions"]
    return [pre + ids[slice(*sess[i]["header"])].tolist() + ids[a:b].tolist() + post + list(suffix) for i, _, a, b in wins]


def groups(item):
    """Query rows: the question; what follows it; the 64 tokens before the date and question; the last 64."""
    a, b = item["spans"]["question"]
    t, n = item["spans"]["tail_start"], item["n"]
    return [list(range(a, b)), list(range(b, n)), list(range(t - 64, t)), list(range(n - 64, n))]


@torch.inference_mode()
def skim(model, ids, dense, gr):
    s1.set_arm(model, s1.ARMS["dense" if dense else "v3_evict"])
    zoom = {"r": s1.ZOOM_R, "groups": gr}
    _, _, sec = lean_prefill(model, torch.from_numpy(ids).cuda()[None], chunk=run.CHUNK, dense=dense, zoom=zoom)
    return zoom["scores"].clamp_min(1e-12).log().half().cpu().numpy(), torch.stack(zoom["heads"]).numpy(), sec


def main():
    from bigger_bird.eval.niah import load_tokenizer
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--pilot", default="lme_pilot10")
    p.add_argument("--count", type=int, default=10)
    a = p.parse_args()
    out = run.OUT / a.tag
    out.mkdir(parents=True, exist_ok=True)
    tokenizer, entries = load_tokenizer(), lme.load("s")
    todo = lme.order(entries)
    model = run.build_model()
    yes, no = (tokenizer(w, add_special_tokens=False)["input_ids"][0] for w in ("Yes", "No"))
    for k in range(a.count):
        e = entries[todo[k]]
        it, iq = lme.make_item(tokenizer, e, "direct"), lme.make_item(tokenizer, e, "qfirst")
        arr, t = {}, {}
        arr["skim"], arr["skim_heads"], t["skim"] = skim(model, it["ids"], False, groups(it))
        arr["skim_q"], arr["skim_q_heads"], t["skim_q"] = skim(model, iq["ids"], False, groups(iq))
        z = np.load(run.OUT / a.pilot / "arrays" / f"{k:03d}_{e['question_id']}_direct.npz")
        assert np.array_equal(z["ids"], it["ids"])
        sel = z["sel_z16k"].astype(np.int64)
        m, n = len(sel), it["n"]
        gr = [[int(np.searchsorted(sel, r)) for r in g if r in set(sel.tolist())] for g in groups(it)]
        arr["sel_z16k"], (arr["reread"], arr["reread_heads"], t["reread"]) = sel, skim(model, it["ids"][sel], True, gr)
        s1.set_arm(model, s1.ARMS["dense"])
        wins = windows(it)
        arr["wins"] = np.array(wins)
        for name, w in CHECKS.items():
            seqs = check_seqs(tokenizer, it, w.format(q=it["question"], date=it["question_date"]), wins)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            arr[f"check_{name}"] = last_logits(model, seqs, [yes, no]).numpy()
            t[f"check_{name}"], t[f"check_{name}_tokens"] = time.perf_counter() - t0, sum(map(len, seqs))
        q = tokenizer(it["question"], add_special_tokens=False)["input_ids"]
        t0 = time.perf_counter()
        arr["likely"] = answer_logp(model, check_seqs(tokenizer, it, LIKELY, wins, q), len(q)).numpy()
        t["likely"] = time.perf_counter() - t0
        stem = f"{k:03d}_{e['question_id']}"
        spans = {s: {kk: x["spans"][kk] for kk in ("head_end", "tail_start", "question")} | {
            "headers": [y["header"] for y in x["spans"]["sessions"]],
            "turns": [(i, u["role"], *u["span"], u["has_answer"]) for i, y in enumerate(x["spans"]["sessions"]) for u in y["turns"]],
            "n": x["n"]} for s, x in (("direct", it), ("qfirst", iq))}
        (out / f"{stem}.json").write_text(json.dumps({**lme.describe(it), "spans": spans, "seconds": t,
            "top_tokens": {c: dict(zip(*[x.tolist() for x in np.unique(arr[f"check_{c}"][:, 2].astype(int), return_counts=True)])) for c in CHECKS}}))
        np.savez(out / f"{stem}.npz", **arr)
        print(stem, it["n"], iq["n"], iq["spans"]["question"], {x: round(v, 2) for x, v in t.items()}, len(wins), "windows", flush=True)


if __name__ == "__main__":
    main()
