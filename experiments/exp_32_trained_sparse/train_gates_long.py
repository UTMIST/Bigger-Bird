"""Retrain the exp 32 DuoAttention gates on long-generation targets at 256K-1M (disjoint RULER seed 1001).

The first gates (train_gates.py) saw only short answers at 32K-128K. On the exp 21 1M test they keep facts at
91-93/100 but score 0/10 on the long task: summarize in ~300 words, then 'The answer is: <n>'. Here every training
prompt is a long_data.py train row (RULER niah_multikey_1, seed 1001, never the seed-42 test set, facts from
synth_data.TRAIN_TEMPLATES). The prompt prefix it shares with its long-ask variant is prefilled once into the 4-bit
cache, then two suffixes are recorded from the DENSE model's own greedy decode:

  long   LONG_ASK question + the teacher's ~300-word summary + 'The answer is: <n>'   (answer tokens weighted up)
  facts  '... The answer is:' + needle answer + 4 follow-up question/answer turns       (answer tokens weighted up)

Teacher targets are top-64 logits + final hidden states of the dense forward on that suffix; the gates alpha are
trained exactly as in train_gates.train_duo_gates (KL + hidden MSE + L1 on alpha).

  python -m experiments.exp_32_trained_sparse.train_gates_long --prompts /scratch/.../prompts_train_s1001_*.pt \
      --steps 300 --tag gates_long
"""
import argparse
import gc
import json
import time
from pathlib import Path

import torch

from experiments.exp_21_kascade.eval_decode import final_number
from experiments.exp_21_kascade.eval_facts import hit
from experiments.exp_32_trained_sparse.train_gates import forward_mixed_suffix, train_duo_gates

TRIGGER = "answer is"
W_PROMPT, W_TEXT, W_TURN, W_ANS_OK, W_ANS_BAD = 0.25, 1.0, 1.0, 10.0, 3.0


def common_prefix_len(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def answer_weights(tok, toks, correct, after_trigger):
    """Per-token weights for generated tokens: answer tokens (after TRIGGER if after_trigger, else all but the
    end-of-turn) weighted W_ANS_OK if the teacher was right, W_ANS_BAD if not; other generated text W_TEXT."""
    w = [W_TEXT] * len(toks)
    w_ans = W_ANS_OK if correct else W_ANS_BAD
    if after_trigger:
        for j in range(len(toks)):
            if TRIGGER in tok.decode(toks[:j + 1], skip_special_tokens=True).lower():
                for k in range(j + 1, len(toks)):
                    w[k] = w_ans
                break
    else:
        for k in range(len(toks)):
            w[k] = w_ans
    return w


@torch.inference_mode()
def teacher_streams(model, tok, eos, row, P, long_max, dec_kw):
    """Dense decode of both variants after the shared prefix P. Returns (decoder, [(name, ids, weights, info)])."""
    from experiments.exp_32_trained_sparse.bench_and_eval import Exp32Chat
    from experiments.exp_32_trained_sparse.decoder import Exp32Decoder
    from experiments.exp_32_trained_sparse.facts_multi import restore_state, save_state

    facts_ids = row["facts_ids"].long().tolist()
    long_ids = row["long_ids"].long().tolist()
    ids = torch.tensor(facts_ids[:P], dtype=torch.long, device="cuda")[None]
    max_new = max(len(facts_ids), len(long_ids)) - P + long_max + 4 * 48 + 64
    dec, prefill_s = Exp32Decoder.from_prefill(model, ids, max_new, bits=4, **dec_kw)
    base = save_state(dec)
    streams = []

    # long variant: LONG_ASK tail, then the dense teacher's own answer
    chat = Exp32Chat(dec, tok, eos, mode="dense_direct", full_dense=True)
    q = long_ids[P:]
    chat.append(q)
    gen = chat.answer(int(dec.token), long_max)
    text = tok.decode(gen, skip_special_tokens=True)
    ok = final_number(text) == row["answer"]
    streams.append(("long", q + gen, [W_PROMPT] * len(q) + answer_weights(tok, gen, ok, True),
                    {"correct": ok, "gen_tokens": len(gen), "final_number": final_number(text)}))

    # facts variant: needle answer + follow-up turns, all decoded by the dense teacher
    restore_state(dec, base)
    chat = Exp32Chat(dec, tok, eos, mode="dense_direct", full_dense=True)
    q = facts_ids[P:]
    chat.append(q)
    a = chat.answer(int(dec.token), 32)
    ok = hit(tok.decode(a, skip_special_tokens=True), row["answer"])
    ids_s, w_s, hits = q + a, [W_PROMPT] * len(q) + answer_weights(tok, a, ok, False), [ok]
    last = a[-1]
    for _depth, question, answer in row["facts"]:
        t = chat.turn_ids(last, question)
        chat.append(t)
        a = chat.answer(int(dec.token), 32)
        ok = hit(tok.decode(a, skip_special_tokens=True), answer)
        ids_s += t + a
        w_s += [W_PROMPT] * len(t) + answer_weights(tok, a, ok, False)
        hits.append(ok)
        last = a[-1]
    streams.append(("facts", ids_s, w_s, {"hits": hits}))
    return dec, prefill_s, streams


@torch.inference_mode()
def cpu_prefix(dec, P, pin=True):
    cut = lambda xs: [(x[:, :P].cpu().pin_memory() if pin else x[:, :P].cpu()) for x in xs]
    return {"n_pre": P, "quant": dec.quant, "kc": cut(dec.kc), "kn": cut(dec.kn), "vc": cut(dec.vc), "vn": cut(dec.vn)}


@torch.inference_mode()
def teacher_targets(model, prefix_cache, ids, weights, sink, window):
    """Top-64 dense teacher logits + hidden on suffix `ids`; weight at t is for predicting ids[t + 1]."""
    suf = torch.tensor(ids, dtype=torch.long, device="cuda")[None]
    t_logits, t_hidden = forward_mixed_suffix(model, suf, prefix_cache, alpha=None, sink=sink, window=window,
                                              use_checkpoint=False)
    t_top_v, t_top_i = t_logits[0].float().topk(64, dim=-1)
    w = torch.tensor(weights[1:] + [0.0], dtype=torch.float32)
    return {"suffix_ids": suf.cpu(), "weights": w, "t_top_v": t_top_v.half().cpu(),
            "t_top_i": t_top_i.to(torch.int32).cpu(), "t_hidden": t_hidden.cpu()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", nargs="+", required=True, help="long_data train sets (seed != 42)")
    ap.add_argument("--max-rows", type=int, nargs="+", default=None, help="rows to use from each --prompts file")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=0.04)
    ap.add_argument("--lambda-l1", type=float, default=0.08)
    ap.add_argument("--l1-warmup", type=int, default=40)
    ap.add_argument("--mse-w", type=float, default=0.05)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--sink", type=int, default=128)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--long-max", type=int, default=400)
    ap.add_argument("--long-repeat", type=int, default=2, help="sample long examples this many times as often")
    ap.add_argument("--out-dir", default="/scratch/dwjj/results/exp_32")
    ap.add_argument("--tag", default="gates_long")
    a = ap.parse_args(argv)

    from experiments.exp_21_kascade.common import MODEL, load_model, load_tok
    from experiments.exp_32_trained_sparse.bench_and_eval import ATTN
    from experiments.exp_32_trained_sparse.facts_multi import eos_ids
    from bigger_bird.attention import attention as rd
    from bigger_bird.runtime.fp8 import install_fp8

    tok = load_tok(MODEL)
    model = load_model()
    install_fp8(model)
    rd.install(model, "vs", **ATTN)
    eos = eos_ids(tok, model)
    dec_kw = {"sink": a.sink, "window": a.window, "attn": "prefix"}   # unsorted + no mask = every head dense

    rows = []
    for i, path in enumerate(a.prompts):
        r = torch.load(path)
        if any(x.get("seed") == 42 for x in r):
            raise ValueError(f"{path} contains seed-42 (test) rows")
        rows += r[:a.max_rows[i]] if a.max_rows else r

    t0 = time.perf_counter()
    examples, prep = [], []
    for row in rows:
        P = common_prefix_len(row["facts_ids"].tolist(), row["long_ids"].tolist())
        t1 = time.perf_counter()
        dec, prefill_s, streams = teacher_streams(model, tok, eos, row, P, a.long_max, dec_kw)
        prefix = cpu_prefix(dec, P)
        del dec
        gc.collect()
        torch.cuda.empty_cache()
        for name, ids, w, info in streams:
            ex = teacher_targets(model, prefix, ids, w, a.sink, a.window)
            ex.update(prefix_cache=prefix, kind=name, seed=row["seed"], idx=row["idx"], n_pre=P)
            examples += [ex] * (a.long_repeat if name == "long" else 1)
            gc.collect()
            torch.cuda.empty_cache()
        rec = {"idx": row["idx"], "n_pre": P, "prefill_s": round(prefill_s, 1),
               "prep_s": round(time.perf_counter() - t1, 1), **{n: i for n, _, _, i in streams},
               "suffix_tokens": {n: len(ids) for n, ids, _, _ in streams}}
        prep.append(rec)
        print(f"[prep] {rec}", flush=True)
    prep_s = time.perf_counter() - t0
    print(f"Prepared {len(prep)} prompts ({len(examples)} weighted examples) in {prep_s:.1f}s; teacher long "
          f"{sum(p['long']['correct'] for p in prep)}/{len(prep)}", flush=True)

    t1 = time.perf_counter()
    alpha, history = train_duo_gates(model, examples, steps=a.steps, lr=a.lr, lambda_l1=a.lambda_l1,
                                     l1_warmup=a.l1_warmup, sink=a.sink, window=a.window, mse_w=a.mse_w,
                                     grad_accum=a.grad_accum)
    train_s = time.perf_counter() - t1
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"alpha": alpha, "sink": a.sink, "window": a.window, "steps": a.steps, "lambda_l1": a.lambda_l1,
                "prompts": a.prompts}, out_dir / f"{a.tag}.pt")
    (out_dir / f"{a.tag}.json").write_text(json.dumps({
        "gpu": torch.cuda.get_device_name(0), "prep_s": round(prep_s, 1), "train_s": round(train_s, 1),
        "args": vars(a), "prep": prep, "alpha": alpha.tolist(), "history": history}, indent=1))
    print(f"Saved {out_dir / (a.tag + '.pt')} (prep {prep_s:.0f}s, train {train_s:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
