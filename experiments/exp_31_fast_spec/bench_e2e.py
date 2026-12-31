"""End-to-end H100 benchmark for Exp 31 (Nemotron-8B-UltraLong-1M, FP8 weights, 4-bit TurboKV):
1. `--mode speed`: apples-to-apples 128K / 512K / 1M decode benchmark on the exact exp 25 doc prompts:
   - FastSpecDecoder plain (T=1, fused FP8, RB=64)
   - Prototype A1: Lossless Verify-Harvested Working-Set Chain (gamma = 4, 8, 12, 15) — bit-identical!
   - Prototype A2: Lossless Hierarchical GPU Prompt-Lookup/TR + Working-Set (4-6 draft forwards -> T=9..16 verify) — bit-identical!
   - Prototype A3: Lossless + Training-Free MLP-Skipped Draft (zero extra VRAM) — bit-identical!
   - Prototype B: Retrieval-Head Selective Sparse Verify (calibrated top-P% dense KV heads) plain + speculative!
2. `--mode facts`: real 1M follow-up facts validation on `prompts_mk1_4848732_5_25_10.pt` (held-out prompts)
   measuring BOTH exact accuracy (needle + 4 planted facts/prompt) AND real CUDA-graph decode ms/token!
"""
import argparse
import gc
import json
import math
import time
from pathlib import Path

import torch

from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder


# Per-length reference decoders (ms/token, Nemotron-8B-UltraLong FP8 + 4-bit TurboKV, one H100, batch 1).
STOCK_MS = {131072: 11.7, 524288: 23.8, 1048576: 40.6}   # original StaticDecoder
EXP25_MS = {131072: 9.9, 524288: 13.5, 1048576: 17.0}    # exp 25 TurboSelfSpec


def ref_ms(table, n_tokens):
    """Reference ms/token at the table length nearest (in log scale) to n_tokens."""
    return table[min(table, key=lambda k: abs(math.log(k / max(n_tokens, 1))))]


def _summarize_spec(toks, ref_toks, info, plain_ms, n_tokens):
    n = max(len(toks), 1)
    ms = 1000.0 * info["seconds"] / n
    rounds = max(info["rounds"], 1)
    tpv = info["emitted"] / rounds
    match = (toks == ref_toks)
    div = None if match else next((i for i, (a, b) in enumerate(zip(toks, ref_toks)) if a != b), min(len(toks), len(ref_toks)))
    return {
        "tokens": len(toks),
        "rounds": info["rounds"],
        "tokens_per_verify": round(tpv, 3),
        "ms_per_token": round(ms, 3),
        "speedup_vs_plain_fused": round(plain_ms / ms, 3),
        "stock_ms": ref_ms(STOCK_MS, n_tokens),
        "exp25_ms": ref_ms(EXP25_MS, n_tokens),
        "speedup_vs_stock": round(ref_ms(STOCK_MS, n_tokens) / ms, 2),
        "speedup_vs_exp25": round(ref_ms(EXP25_MS, n_tokens) / ms, 2),
        "match": match,
        "diverge_at": div,
    }


def _make_head_mask(head_order, frac, L=32, hk=8, device="cuda"):
    k = int(round(frac * L * hk))
    m = torch.zeros(L * hk, dtype=torch.int32, device=device)
    for l_i, kv_i in head_order[:k]:
        m[l_i * hk + kv_i] = 1
    return m.view(L, hk)


@torch.inference_mode()
def run_speed(model, tok, a, probe_data):
    from experiments.exp_25_self_spec.bench_turbo_self_spec import PREFILL_ATTN, build_prompts
    from bigger_bird.attention import attention as rd

    gc_eos = model.generation_config.eos_token_id
    eos = {tok.eos_token_id, *([gc_eos] if isinstance(gc_eos, int) else (gc_eos or []))}
    prompts = {t: build_prompts(tok, t, a.n_prompts, 4.0, "experiments/exp_25_self_spec/results/prompts") for t in a.tokens}
    rd_installed = False

    # Extract calibrated skip_layer / skip_mlp and head_order from probe_data if provided
    skip_layer_cfg = []
    if a.skip_layer:
        skip_layer_cfg = [int(x) for x in a.skip_layer.split(",") if x.strip()]
    elif probe_data and probe_data.get("probes") and a.n_skip_layer > 0:
        skip_layer_cfg = probe_data["probes"][-1]["layer_order"][:a.n_skip_layer]
    skip_mlp_cfg = []
    if a.skip_mlp:
        skip_mlp_cfg = [int(x) for x in a.skip_mlp.split(",") if x.strip()]
    elif probe_data and probe_data.get("probes") and a.n_skip_mlp > 0 and not skip_layer_cfg:
        skip_mlp_cfg = probe_data["probes"][-1]["mlp_order"][:a.n_skip_mlp]

    head_order = probe_data["retrieval_heads"]["head_order"] if (probe_data and "retrieval_heads" in probe_data) else None

    rows = []
    for target in a.tokens:
        for pi, ids_cpu in enumerate(prompts[target]):
            n = ids_cpu.numel()
            if n > 140000 and not rd_installed:
                rd.install(model, "vs", **PREFILL_ATTN)
                rd_installed = True
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            ids = ids_cpu.long()[None].cuda()
            p2 = int(ids[0, -2]) if n >= 2 else 0
            p1 = int(ids[0, -1]) if n >= 1 else 0

            dec, prefill_s = FastSpecDecoder.from_prefill(
                model, ids, a.max_new + 64, gammas=tuple(a.gammas), k_ws=a.k_ws,
                sink=128, window=256, ema_decay=a.ema, rb=64, skip_mlp=(), skip_layer=(),
                fp8_draft_head=True, residual_tail=True)
            first = int(dec.token)
            parts_noskip = dec.time_parts(a.gammas, iters=10)
            dec.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
            plain_toks, plain_info = dec.generate(a.max_new, eos=eos, gamma=0, graph=True)
            plain_ms = 1000.0 * plain_info["seconds"] / max(len(plain_toks), 1)
            print(f"\n[speed n={n} p={pi}] prefill={prefill_s:.1f}s plain_fused={plain_ms:.2f}ms/tok "
                  f"parts={parts_noskip}", flush=True)

            row = {
                "target": target, "prompt": pi, "prompt_tokens": n,
                "prefill_s": round(prefill_s, 2), "plain_tokens": len(plain_toks),
                "plain_fused_ms_per_token": round(plain_ms, 3),
                "parts_noskip": parts_noskip,
                "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                "arms": {},
            }

            # Prototype A1: Chain lossless (WS + 1-vector residual tail, no skip)
            for g in a.gammas:
                dec.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
                toks, info = dec.generate(a.max_new, eos=eos, gamma=g, graph=True)
                res = _summarize_spec(toks, plain_toks, info, plain_ms, target)
                row["arms"][f"A1_chain_g{g}"] = res
                print(f"  A1_chain_g{g:2d}: {res['ms_per_token']:6.2f} ms/tok ({res['speedup_vs_exp25']:4.2f}x exp25, "
                      f"{res['speedup_vs_stock']:5.1f}x stock) tpv={res['tokens_per_verify']:.2f} match={res['match']}", flush=True)

            # Prototype A2: Hierarchical GPU PL/TR lookahead + WS + 1-vector residual tail (lossless, no skip)
            for g, nd, hk in [(8, 3, 4), (8, 4, 4), (12, 4, 4), (12, 5, 4), (15, 5, 4)]:
                if g not in a.gammas:
                    continue
                dec.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
                toks, info = dec.generate(a.max_new, eos=eos, gamma=g, n_dfwd=nd, hier_k=hk, graph=True)
                res = _summarize_spec(toks, plain_toks, info, plain_ms, target)
                row["arms"][f"A2_hier_g{g}_d{nd}_k{hk}"] = res
                print(f"  A2_hier_g{g:2d}_d{nd}: {res['ms_per_token']:6.2f} ms/tok ({res['speedup_vs_exp25']:4.2f}x exp25, "
                      f"{res['speedup_vs_stock']:5.1f}x stock) tpv={res['tokens_per_verify']:.2f} match={res['match']}", flush=True)

            # Prototype A3: Lossless + Training-Free Layer/MLP-Skipped Draft + WS + Residual Tail
            if skip_layer_cfg or skip_mlp_cfg:
                bufs = (dec.kc, dec.kn, dec.vc, dec.vn)
                dec.graphs.clear()
                dec_sk = FastSpecDecoder(
                    model, dec.capacity, dec.quant, buffers=bufs, gammas=tuple(a.gammas), k_ws=a.k_ws,
                    sink=128, window=256, ema_decay=a.ema, rb=64, skip_mlp=skip_mlp_cfg, skip_layer=skip_layer_cfg,
                    fp8_draft_head=True, residual_tail=True)
                dec_sk.index_prompt(ids)
                dec_sk.start(n, n, first, prev2=p2, prev1=p1)
                parts_sk = dec_sk.time_parts([g for g in (8, 12, 15) if g in a.gammas], iters=10)
                row["skip_layer"] = skip_layer_cfg
                row["skip_mlp"] = skip_mlp_cfg
                row["parts_skip"] = parts_sk
                tag_sk = f"skip{len(skip_layer_cfg)}L" if skip_layer_cfg else f"skip{len(skip_mlp_cfg)}M"
                print(f"  [A3 {tag_sk}] parts={parts_sk}", flush=True)
                for g in [x for x in (8, 12, 15) if x in a.gammas]:
                    dec_sk.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
                    toks, info = dec_sk.generate(a.max_new, eos=eos, gamma=g, graph=True)
                    res = _summarize_spec(toks, plain_toks, info, plain_ms, target)
                    row["arms"][f"A3_{tag_sk}_chain_g{g}"] = res
                    print(f"  A3_chain_g{g:2d}: {res['ms_per_token']:6.2f} ms/tok ({res['speedup_vs_exp25']:4.2f}x exp25, "
                          f"{res['speedup_vs_stock']:5.1f}x stock) tpv={res['tokens_per_verify']:.2f} match={res['match']}", flush=True)
                for g, nd, hk in [(8, 3, 4), (8, 4, 4), (12, 4, 4), (12, 5, 4), (15, 5, 4)]:
                    if g not in a.gammas:
                        continue
                    dec_sk.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
                    toks, info = dec_sk.generate(a.max_new, eos=eos, gamma=g, n_dfwd=nd, hier_k=hk, graph=True)
                    res = _summarize_spec(toks, plain_toks, info, plain_ms, target)
                    row["arms"][f"A3_{tag_sk}_hier_g{g}_d{nd}_k{hk}"] = res
                    print(f"  A3_hier_g{g:2d}_d{nd}: {res['ms_per_token']:6.2f} ms/tok ({res['speedup_vs_exp25']:4.2f}x exp25, "
                          f"{res['speedup_vs_stock']:5.1f}x stock) tpv={res['tokens_per_verify']:.2f} match={res['match']}", flush=True)
                dec_sk.graphs.clear()
                del dec_sk, bufs

            # Prototype B: Retrieval-Head Selective Sparse Verify (split-launch! plain + combined with A3 speculation)
            if head_order is not None and a.head_fracs:
                bufs = (dec.kc, dec.kn, dec.vc, dec.vn)
                dec.graphs.clear()
                for frac in a.head_fracs:
                    hd = _make_head_mask(head_order, frac)
                    dec_b = FastSpecDecoder(
                        model, dec.capacity, dec.quant, buffers=bufs, gammas=tuple(a.gammas), k_ws=0,
                        sink=128, window=512, ema_decay=0.0, rb=64, skip_mlp=skip_mlp_cfg, skip_layer=skip_layer_cfg,
                        fp8_draft_head=True, residual_tail=False, head_dense=hd)
                    dec_b.index_prompt(ids)
                    dec_b.start(n, n, first, prev2=p2, prev1=p1)
                    parts_b = dec_b.time_parts([12] if 12 in a.gammas else [a.gammas[-1]], iters=10)
                    dec_b.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
                    b_plain_toks, b_plain_info = dec_b.generate(a.max_new, eos=eos, gamma=0, graph=True)
                    b_plain_ms = 1000.0 * b_plain_info["seconds"] / max(len(b_plain_toks), 1)
                    row["arms"][f"B_head{int(frac*100)}_plain"] = {
                        "ms_per_token": round(b_plain_ms, 3),
                        "speedup_vs_stock": round(ref_ms(STOCK_MS, target) / b_plain_ms, 2),
                        "parts": parts_b,
                    }
                    print(f"  B_head{int(frac*100):2d}_plain: {b_plain_ms:6.2f} ms/tok ({ref_ms(STOCK_MS, target) / b_plain_ms:5.1f}x stock) parts={parts_b}", flush=True)
                    for g, nd, hk in [(8, 3, 4), (8, 4, 4), (12, 4, 4)]:
                        if g not in a.gammas:
                            continue
                        dec_b.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
                        toks, info = dec_b.generate(a.max_new, eos=eos, gamma=g, n_dfwd=nd, hier_k=hk, graph=True)
                        res = _summarize_spec(toks, b_plain_toks, info, b_plain_ms, target)
                        row["arms"][f"B_head{int(frac*100)}_hier_g{g}_d{nd}"] = res
                        print(f"  B_head{int(frac*100):2d}_hier_g{g}_d{nd}: {res['ms_per_token']:6.2f} ms/tok "
                              f"({res['speedup_vs_stock']:5.1f}x stock) tpv={res['tokens_per_verify']:.2f} match_b={res['match']}", flush=True)
                    dec_b.graphs.clear()
                    del dec_b
                del bufs

            # Paired ablation: residual_tail=False on prompt 0
            if pi == 0:
                bufs = (dec.kc, dec.kn, dec.vc, dec.vn)
                dec.graphs.clear()
                dec_nt = FastSpecDecoder(
                    model, dec.capacity, dec.quant, buffers=bufs, gammas=tuple(a.gammas), k_ws=a.k_ws,
                    sink=128, window=256, ema_decay=a.ema, rb=64, skip_mlp=(), skip_layer=(),
                    fp8_draft_head=True, residual_tail=False)
                dec_nt.index_prompt(ids)
                dec_nt.start(n, n, first, prev2=p2, prev1=p1)
                toks, info = dec_nt.generate(a.max_new, eos=eos, gamma=12, n_dfwd=4, hier_k=4, graph=True)
                res = _summarize_spec(toks, plain_toks, info, plain_ms, target)
                row["arms"]["A2_notail_hier_g12_d4"] = res
                print(f"  A2_notail_g12_d4: {res['ms_per_token']:6.2f} ms/tok tpv={res['tokens_per_verify']:.2f} match={res['match']}", flush=True)
                dec_nt.graphs.clear()
                del dec_nt, bufs

            rows.append(row)
            dec.graphs.clear()
            del dec, ids
            gc.collect()
            torch.cuda.empty_cache()
    return rows


@torch.inference_mode()
def run_facts(model, tok, a, probe_data):
    """Real 1M follow-up facts validation on held-out prompts (indices 1..n_facts of prompts_mk1_4848732_5_25_10.pt)."""
    from experiments.exp_21_kascade.eval_facts import ATTN, OUT as FACTS_OUT, hit
    from experiments.exp_21_kascade.eval_decode import turn_suffix
    from bigger_bird.attention import attention as rd

    if not getattr(model, "_exp31_vs_installed", False):
        rd.install(model, "vs", **ATTN)
        model._exp31_vs_installed = True

    gc_eos = model.generation_config.eos_token_id
    eos = {tok.eos_token_id, *([gc_eos] if isinstance(gc_eos, int) else (gc_eos or []))}
    pt_path = FACTS_OUT / "prompts_mk1_4848732_5_25_10.pt"
    all_rows = torch.load(pt_path)
    eval_rows = all_rows[1:1 + a.n_facts]  # strictly held out from calibration prompt 0!

    skip_mlp_cfg = []
    if a.skip_mlp:
        skip_mlp_cfg = [int(x) for x in a.skip_mlp.split(",") if x.strip()]
    elif probe_data and probe_data.get("probes") and a.n_skip_mlp > 0:
        skip_mlp_cfg = probe_data["probes"][-1]["mlp_order"][:a.n_skip_mlp]
    head_order = probe_data["retrieval_heads"]["head_order"] if (probe_data and "retrieval_heads" in probe_data) else None

    def _run_arm(dec, row, first, p2, p1, *, gamma, n_dfwd=None, hier_k=1):
        dec.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
        tot_toks, tot_s, tot_rounds, tot_emit = 0, 0.0, 0, 0
        # Needle
        q1_toks, info = dec.generate(31, eos=eos, gamma=gamma, n_dfwd=n_dfwd, hier_k=hier_k, graph=True)
        q1 = [first] + q1_toks
        tot_toks += len(q1_toks); tot_s += info["seconds"]; tot_rounds += info["rounds"]; tot_emit += info["emitted"]
        n_text = tok.decode(q1, skip_special_tokens=True)
        n_hit = hit(n_text, str(row["answer"]))
        last = q1[-1]
        # 4 follow-up facts
        f_hits = []
        for depth, question, answer in row["facts"]:
            end_turn, suffix = turn_suffix(tok, question)
            q_ids = ([] if last in eos else tok(end_turn, add_special_tokens=False)["input_ids"]) + \
                    tok(suffix, add_special_tokens=False)["input_ids"]
            # Append question turn via plain steps (last step harvests WS for this question!)
            for qi in q_ids[:-1]:
                dec.feed(qi)
                dec.run(1, 0, graph=True)
            dec.feed(q_ids[-1])
            dec._step_plain(harvest=(dec.head_dense is None))
            f_first = int(dec.token)
            dec.recent[0].fill_(q_ids[-2] if len(q_ids) >= 2 else 0)
            dec.recent[1].fill_(q_ids[-1])
            dec.recent[2].fill_(f_first)
            ft, finfo = dec.generate(31, eos=eos, gamma=gamma, n_dfwd=n_dfwd, hier_k=hier_k, graph=True)
            full_ft = [f_first] + ft
            tot_toks += len(ft); tot_s += finfo["seconds"]; tot_rounds += finfo["rounds"]; tot_emit += finfo["emitted"]
            f_text = tok.decode(full_ft, skip_special_tokens=True)
            f_hits.append({"depth": depth, "correct": hit(f_text, answer), "answer": answer, "output": f_text})
            last = full_ft[-1]
        return {
            "needle": n_hit, "facts": f_hits,
            "facts_hit": sum(x["correct"] for x in f_hits),
            "gen_tokens": tot_toks,
            "ms_per_token": round(1000.0 * tot_s / max(tot_toks, 1), 3),
            "tokens_per_verify": round(tot_emit / max(tot_rounds, 1), 3) if gamma > 0 else 1.0,
        }

    arm_specs = [("A_plain_dense", None, 0, None, 1), ("A2_fastspec_lossless", None, 12, 4, 4)]

    summary = {name: {"needle": 0, "facts": 0, "tot_p": 0, "tot_f": 0, "ms_list": [], "tpv_list": [], "rows": []}
               for name, *_ in arm_specs}
    for pi, row in enumerate(eval_rows):
        gc.collect(); torch.cuda.empty_cache()
        ids = row["facts_ids"].long()[None].cuda()
        n = ids.shape[1]
        p2, p1 = int(ids[0, -2]), int(ids[0, -1])
        dec_base, prefill_s = FastSpecDecoder.from_prefill(
            model, ids, 512, gammas=(8, 12), k_ws=a.k_ws, sink=128, window=256,
            ema_decay=a.ema, rb=64, skip_mlp=(), skip_layer=(), fp8_draft_head=True, residual_tail=True)
        first = int(dec_base.token)
        for name, frac, g, nd, hk in arm_specs:
            r = _run_arm(dec_base, row, first, p2, p1, gamma=g, n_dfwd=nd, hier_k=hk)
            s = summary[name]
            s["needle"] += int(r["needle"])
            s["facts"] += r["facts_hit"]
            s["tot_p"] += 1
            s["tot_f"] += len(r["facts"])
            s["ms_list"].append(r["ms_per_token"])
            s["tpv_list"].append(r["tokens_per_verify"])
            s["rows"].append({"idx": row["idx"], **r})
        print(f"[facts {pi+1}/{len(eval_rows)} idx={row['idx']} n={n} prefill={prefill_s:.0f}s] " + " | ".join(
            f"{nm}: {summary[nm]['facts']}/{summary[nm]['tot_f']} ({summary[nm]['ms_list'][-1]:.1f}ms, tpv={summary[nm]['tpv_list'][-1]:.2f})"
            for nm, *_ in arm_specs), flush=True)
        dec_base.graphs.clear()
        del dec_base, ids
        gc.collect(); torch.cuda.empty_cache()

    for nm, s in summary.items():
        s["mean_ms_per_token"] = round(sum(s["ms_list"]) / max(len(s["ms_list"]), 1), 3)
        s["mean_tpv"] = round(sum(s["tpv_list"]) / max(len(s["tpv_list"]), 1), 3)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["speed", "facts", "both"], default="both")
    ap.add_argument("--tokens", type=int, nargs="+", default=[131072, 524288, 1048576])
    ap.add_argument("--n-prompts", type=int, default=2)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--gammas", type=int, nargs="+", default=[4, 8, 12, 15])
    ap.add_argument("--k-ws", type=int, default=24)
    ap.add_argument("--ema", type=float, default=0.85)
    ap.add_argument("--n-skip-layer", type=int, default=4)
    ap.add_argument("--skip-layer", default="")
    ap.add_argument("--n-skip-mlp", type=int, default=0)
    ap.add_argument("--skip-mlp", default="")
    ap.add_argument("--head-fracs", type=float, nargs="*", default=[0.25, 0.20])
    ap.add_argument("--n-facts", type=int, default=8)
    ap.add_argument("--bench-v2-kernels", action="store_true")
    ap.add_argument("--probe-json", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    probe_data = json.load(open(a.probe_json)) if (a.probe_json and Path(a.probe_json).exists()) else None
    report = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "args": vars(a)}
    if a.bench_v2_kernels:
        from experiments.exp_31_fast_spec.bench_kernels_and_probes import run_kernel_bench
        report["kernels_v2"] = run_kernel_bench(ns=(131072, 1048576))

    from experiments.exp_21_kascade.common import load_model, load_tok
    from bigger_bird.runtime.fp8 import install_fp8
    tok = load_tok()
    model = load_model()
    install_fp8(model)

    if a.mode in ("speed", "both"):
        report["speed"] = run_speed(model, tok, a, probe_data)
    if a.mode in ("facts", "both"):
        report["facts"] = run_facts(model, tok, a, probe_data)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(report, f, indent=1)
    print(f"Saved e2e report to {a.out}", flush=True)


if __name__ == "__main__":
    main()
