"""Exp 31 round 4: long free-form generation. Tokens per verify over 1K-2K generated tokens per draft view, in
256-token windows (does a static evicted view go stale?), on long-summary prompts (NIAH essay haystacks) at 128K /
1M. Every arm is checked token-for-token against the plain step (match). The 1M facts gate prompts are a test set:
no view is swept on them (bench_honest.py's 1024-token held-out generations cover long answers with one fixed config).

python -m experiments.exp_31_fast_spec.bench_long --tokens 131072 1048576 --max-new 2048 \
    --out experiments/exp_31_fast_spec/results/exp31_long.json
"""
import argparse
import gc
import json
import time
from pathlib import Path

import torch

TREE = dict(gamma=12, n_dfwd=4, hier_k=4, tree_sib=3)
# name -> configure_view kwargs (draft view only; the target is untouched)
ARMS = {
    "ev8k_static": dict(draft_view="evict", ev_keep=8192, residual_tail=False, ev_gen=False, ev_dyn=0),
    "ev8k_gen": dict(draft_view="evict", ev_keep=8192, residual_tail=False, ev_gen=True, ev_dyn=0),
    "ev8k_gen_dyn16_r1": dict(draft_view="evict", ev_keep=8192, residual_tail=False, ev_gen=True, ev_dyn=16,
                              ev_refresh=1),
    "ev8k_gen_dyn16_r8": dict(draft_view="evict", ev_keep=8192, residual_tail=False, ev_gen=True, ev_dyn=16,
                              ev_refresh=8),
    "ev64k_gen": dict(draft_view="evict", ev_keep=65536, residual_tail=False, ev_gen=True, ev_dyn=0),
    "ws_tail": dict(draft_view="ws", residual_tail=True),
}
LONG_SUMMARY_ASK = (" Write a detailed, section-by-section summary of the essay excerpts above, about 1500 words,"
                    " quoting key phrases from each section. Then answer: what is the special magic number mentioned"
                    " in the text?")
WIN = 256


def build_long_prompts(tok, target, n, cache_dir, bytes_per_token=4.0):
    """bench_turbo_self_spec.build_prompts' documents with a long-summary ask (cached)."""
    from experiments.exp_21_kascade.common import MODEL
    from bigger_bird.runtime.model_config import PROMPT_FORMAT, tokenize_prompt
    from bigger_bird.eval.niah import prepare_task
    path = Path(cache_dir) / f"long_{Path(MODEL).name}_{PROMPT_FORMAT}_{target}_{n}_{bytes_per_token}.pt"
    if path.exists():
        return torch.load(path)
    rows, _ = prepare_task(tok, "niah_single_1", int(target * bytes_per_token), n)
    out = []
    for r in rows:
        text = r["text"]
        i = text.rindex(" The answer is:")
        text = text[:i] + LONG_SUMMARY_ASK + text[i + len(" The answer is:"):]
        if PROMPT_FORMAT == "raw":
            ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                          return_dict=True)["input_ids"]
        else:
            ids = tokenize_prompt(tok, text)["input_ids"]
        out.append(torch.tensor(ids, dtype=torch.int32))
        print(f"built long prompt {len(out)}/{n}: {len(ids)} tokens", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, path)
    return out


def windows(acc, n_tokens):
    """Tokens per verify in consecutive WIN-token windows of the generation (rounds assigned by their first token)."""
    out, pos, cur = [], 0, []
    for a in acc:
        cur.append(a + 1)
        pos += a + 1
        if pos >= (len(out) + 1) * WIN:
            out.append(round(sum(cur) / len(cur), 2))
            cur = []
    if cur:
        out.append(round(sum(cur) / len(cur), 2))
    return out


@torch.inference_mode()
def run_prompt(model, tok, eos, ids_cpu, label, a):
    from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder
    ids = ids_cpu.long()[None].cuda()
    n = ids.shape[1]
    p2, p1 = int(ids[0, -2]), int(ids[0, -1])
    gc.collect()
    torch.cuda.empty_cache()
    dec, prefill_s = FastSpecDecoder.from_prefill(
        model, ids, a.max_new + 64, gammas=(TREE["gamma"],), k_ws=16, sink=128, window=256, ema_decay=0.85, rb=64,
        fp8_draft_head=True, read_kernel=a.read_kernel, capture_evict_q=True, linears=a.linears)
    first = int(dec.token)
    dec.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
    plain, pinfo = dec.generate(a.max_new, eos=eos, gamma=0, graph=True)
    plain_ms = 1000.0 * pinfo["seconds"] / max(len(plain), 1)
    print(f"\n[{label} n={n}] prefill={prefill_s:.0f}s plain={plain_ms:.2f} ms/tok over {len(plain)} tokens", flush=True)
    row = {"label": label, "prompt_tokens": n, "prefill_s": round(prefill_s, 1), "plain_tokens": len(plain),
           "plain_ms_per_token": round(plain_ms, 3), "plain_tail": tok.decode(plain[-80:]), "arms": {}}
    for name in a.arms:
        dec.configure_view(**ARMS[name])
        dec.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
        toks, info = dec.generate(a.max_new, eos=eos, graph=True, **TREE)
        acc = info["accepted"]
        ms = 1000.0 * info["seconds"] / max(len(toks), 1)
        r = {"ms_per_token": round(ms, 3), "tokens": len(toks), "match": toks == plain[:len(toks)] and
             len(toks) == len(plain), "tokens_per_verify": round(sum(x + 1 for x in acc) / max(len(acc), 1), 3),
             "rounds": len(acc), "sib_hits": info["sib_hits"], "ev_index_s": round(dec.ev_index_s, 2),
             "tpv_windows": windows(acc, len(toks)), "speedup_vs_plain": round(plain_ms / ms, 3)}
        row["arms"][name] = r
        print(f"  {name:20s} {ms:6.2f} ms/tok tpv={r['tokens_per_verify']:.2f} match={r['match']} "
              f"windows={r['tpv_windows']}", flush=True)
    dec.graphs.clear()
    del dec, ids
    gc.collect()
    torch.cuda.empty_cache()
    return row


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, nargs="*", default=[131072, 1048576])
    ap.add_argument("--n-prompts", type=int, default=1)
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--linears", default="exp31", choices=["exp31", "splitk"])
    ap.add_argument("--read-kernel", default="wg2", choices=["wg", "wg2"],
                    help="wg2 (default, = fast_spec.DEFAULT_READ_KERNEL): wg_read_v2; env WG_V2_FAST=1: its FAST build")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from experiments.exp_21_kascade.common import load_model, load_tok
    from experiments.exp_25_self_spec.bench_turbo_self_spec import PREFILL_ATTN
    from bigger_bird.attention import attention as rd
    from bigger_bird.runtime.fp8 import install_fp8
    tok = load_tok()
    model = load_model()
    install_fp8(model)
    gc_eos = model.generation_config.eos_token_id
    eos = {tok.eos_token_id, *([gc_eos] if isinstance(gc_eos, int) else (gc_eos or []))}
    rd_installed = False
    report = {"gpu": torch.cuda.get_device_name(0), "args": vars(a), "tree": TREE, "arms_cfg": ARMS, "rows": []}
    t0 = time.time()

    def install_if(n):
        nonlocal rd_installed
        if n > 140000 and not rd_installed:
            rd.install(model, "vs", **PREFILL_ATTN)
            rd_installed = True

    for target in a.tokens:
        for pi, ids in enumerate(build_long_prompts(tok, target, a.n_prompts, "experiments/exp_31_fast_spec/results/prompts")):
            install_if(ids.numel())
            report["rows"].append(run_prompt(model, tok, eos, ids, f"summary{target}_p{pi}", a))
            Path(a.out).write_text(json.dumps(report, indent=1))
    report["elapsed_s"] = round(time.time() - t0, 1)
    print("\n=== LONG-GENERATION SUMMARY ===", flush=True)
    for row in report["rows"]:
        print(f"{row['label']} (plain {row['plain_ms_per_token']:.2f} ms/tok, {row['plain_tokens']} tokens):", flush=True)
        for name, r in row["arms"].items():
            print(f"  {name:20s} {r['ms_per_token']:6.2f} ms/tok tpv={r['tokens_per_verify']:.2f} match={r['match']} "
                  f"first/last window tpv={r['tpv_windows'][:1]}/{r['tpv_windows'][-1:]}", flush=True)
    Path(a.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
