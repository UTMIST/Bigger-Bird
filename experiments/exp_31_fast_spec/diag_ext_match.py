"""Exp 31 diagnostic: which part of the external-drafter round breaks match (spec == plain) on the real model?

One exp 33 held-out prompt, prefill + tapped tail (drafter primed), plain decode, then drafter arms varying one factor
at a time: fused vs torch bookkeeping, lookup branch on / off, tree shape. Read kernel, WG_V2_FAST and linears are
per process (args / env). Prints the first divergence of every arm.

  WG_V2_FAST=1 python -m experiments.exp_31_fast_spec.diag_ext_match --tokens 131072 --read-kernel wg2 --linears splitk
"""
import argparse
import json

import torch


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=131072)
    ap.add_argument("--label", default="pg190")
    ap.add_argument("--read-kernel", default="wg2")
    ap.add_argument("--linears", default="exp31")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--drafter", default="/scratch/dwjj/results/exp_33/ckpt/final")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from experiments.exp_21_kascade.common import load_model, load_tok
    from experiments.exp_25_self_spec.bench_turbo_self_spec import PREFILL_ATTN
    from experiments.exp_31_fast_spec.bench_honest import exp33_prompts
    from experiments.exp_31_fast_spec.drafter_glue import load_drafter, prefill_with_drafter
    from experiments.exp_31_fast_spec.fast_spec import default_view
    from bigger_bird.attention import attention as rd
    from bigger_bird.runtime.fp8 import install_fp8
    tok = load_tok()
    ex = exp33_prompts(tok, [a.tokens], "experiments/exp_31_fast_spec/results/prompts")[a.tokens]
    p = next(x for i, x in enumerate(ex) if f"{x['source']}{i}" == a.label)
    model = load_model()
    install_fp8(model)
    if a.tokens > 140000:
        rd.install(model, "vs", **PREFILL_ATTN)
    gc_eos = model.generation_config.eos_token_id
    eos = {tok.eos_token_id, *([gc_eos] if isinstance(gc_eos, int) else (gc_eos or []))}
    rt = load_drafter(model, a.drafter)
    ids = p["ids"].long()[None].cuda()
    n = ids.shape[1]
    dec, _, _, first = prefill_with_drafter(
        model, ids, rt, a.n + 64, gammas=(11, 12), k_ws=16, sink=128, window=256, ema_decay=0.85, rb=64,
        fp8_draft_head=True, read_kernel=a.read_kernel, capture_evict_q=True, linears=a.linears, **default_view(n))
    s0 = int(dec.step_i)
    p2, p1 = int(ids[0, -2]), int(ids[0, -1])

    def run(kw, fused=True, graph=True):
        dec.ext_fused = fused
        dec.rewind_to(s0, first, prev2=p2, prev1=p1, reset_lookup=True, reset_drafter=True)
        toks, info = dec.generate(a.n, eos=eos, graph=graph, **kw)
        return toks, info

    plain, _ = run(dict(gamma=0))
    res = {"plain_tokens": len(plain)}
    arms = [("selfdraft_tree", dict(gamma=12, n_dfwd=4, hier_k=4, tree_sib=3), True, True),
            ("ext_4_8_12_3_fused", dict(ext=(4, 8, 12, 3)), True, True),
            ("ext_4_8_12_3_torch", dict(ext=(4, 8, 12, 3)), False, True),
            ("ext_4_8_12_3_fused_eager", dict(ext=(4, 8, 12, 3)), True, False),
            ("ext_8_6_15_0_fused", dict(ext=(8, 6, 15, 0)), True, True),
            ("ext_8_6_15_0_torch", dict(ext=(8, 6, 15, 0)), False, True),
            ("ext_1_15_15_0_chain", dict(ext=(1, 15, 15, 0)), True, True),
            ("ext_1_1_1_0_single", dict(ext=(1, 1, 1, 0)), True, True)]
    for name, kw, fused, graph in arms:
        dec.graphs.clear()
        toks, info = run(kw, fused, graph)
        m = min(len(toks), len(plain))
        div = next((j for j in range(m) if toks[j] != plain[j]), None)
        res[name] = {"match": toks == plain[:len(toks)] and (len(toks) == len(plain) or len(toks) == a.n),
                     "first_div": div, "tokens": len(toks),
                     "tpv": round(sum(x + 1 for x in info["accepted"]) / max(len(info["accepted"]), 1), 2),
                     "acc_head": info["accepted"][:12]}
        print(name, res[name], flush=True)
    print(json.dumps(res))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
