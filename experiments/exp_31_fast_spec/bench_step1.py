"""Step 1 H100 benchmark: extended fast_read (v8 vs um2 vs mt2_um2 + harvest/lse/tree)
and end-to-end FastSpecDecoder(read_kernel='cuda') at 128K, 512K, 1M on Nemotron-8B FP8 + 4-bit TurboKV."""
import argparse
import gc
import json
import time
from pathlib import Path

import torch


def _time_fn(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000.0 / iters  # us


@torch.inference_mode()
def run_micro(ns=(131072, 524288, 1048576), ts=(1, 4, 5, 8, 12, 13, 16)):
    from bigger_bird.attention.turbo_kv import TurboQuantizer
    from experiments.exp_25_self_spec.fast_read import BS, fast_causal_decode
    from experiments.exp_31_fast_spec.verify_kernel import combine_residual_tail, multi_row_verify

    hk, h, d = 8, 32, 128
    scale = d ** -0.5
    quant = TurboQuantizer(d, 4, "cuda", seed=0)
    rot = quant.rot.float().contiguous()
    res = {"attention_us": {}, "combine_tail_us": {}}

    # Fused combine_residual_tail microbench
    for t in (1, 4):
        o_ws = torch.randn(t, h, d, device="cuda", dtype=torch.bfloat16)
        lse_ws = torch.randn(t, h, device="cuda", dtype=torch.float32)
        lt = torch.randn(h, device="cuda", dtype=torch.float32)
        vt = torch.randn(h, d, device="cuda", dtype=torch.float32)
        us_triton = _time_fn(lambda: combine_residual_tail(o_ws, lse_ws, lt, vt), warmup=10, iters=100)
        def _pt():
            m = torch.maximum(lse_ws.float(), lt[None, :])
            w1 = torch.exp2(lse_ws.float() - m)
            w2 = torch.exp2(lt[None, :] - m)
            return ((w1[:, :, None] * o_ws.float() + w2[:, :, None] * vt[None, :, :]) / torch.clamp(w1 + w2, min=1e-30)[:, :, None]).to(o_ws.dtype)
        us_pt = _time_fn(_pt, warmup=10, iters=100)
        res["combine_tail_us"][f"T{t}"] = {"triton_us": round(us_triton, 2), "pytorch_us": round(us_pt, 2)}
    print(f"[micro] combine_residual_tail: {res['combine_tail_us']}", flush=True)

    for n in ns:
        cap = n + 32
        kc = torch.randint(0, 256, (hk, cap, d // 2), dtype=torch.uint8, device="cuda")
        vc = torch.randint(0, 256, (hk, cap, d // 2), dtype=torch.uint8, device="cuda")
        kn = torch.ones(hk, cap, dtype=torch.float16, device="cuda")
        vn = torch.ones(hk, cap, dtype=torch.float16, device="cuda")
        length = torch.tensor([n], dtype=torch.int64, device="cuda")
        nblk = (cap + BS - 1) // BS
        blk_max = torch.empty(16, hk, nblk, dtype=torch.float32, device="cuda")
        bytes_read = hk * n * (d + 4)  # 4-bit K + 4-bit V + fp16 kn + fp16 vn

        row = {}
        print(f"\n[micro N={n} ({bytes_read / 1e6:.1f} MB/layer)]", flush=True)
        for t in ts:
            q = torch.randn(t, h, d, device="cuda", dtype=torch.bfloat16)
            t_res = {}
            for mode in ("v8", "coop", "coop2"):
                us = _time_fn(lambda m=mode: fast_causal_decode(
                    q, kc, kn, vc, vn, quant.c_list, rot, scale=scale, length=length, tile_mode=m),
                    warmup=4, iters=15)
                t_res[mode] = round(us, 1)
                if t in (1, 13, 16):
                    us_h = _time_fn(lambda m=mode: fast_causal_decode(
                        q, kc, kn, vc, vn, quant.c_list, rot, scale=scale, length=length,
                        harvest=True, blk_max=blk_max[:t], return_lse=True, tile_mode=m),
                        warmup=4, iters=15)
                    t_res[f"{mode}_harv_lse"] = round(us_h, 1)
            if t == 13:
                anc = torch.tensor([(1 << (i + 1)) - 1 for i in range(t)], dtype=torch.int64, device="cuda")
                t_res["coop2_tree_harv"] = round(_time_fn(lambda: fast_causal_decode(
                    q, kc, kn, vc, vn, quant.c_list, rot, scale=scale, length=length,
                    anc=anc, harvest=True, blk_max=blk_max[:t], return_lse=True, tile_mode="coop2"),
                    warmup=4, iters=15), 1)
            if t in (1, 13, 16):
                t_res["triton_rb64"] = round(_time_fn(lambda: multi_row_verify(
                    q, kc, kn, vc, vn, quant.c_list, rot, scale=scale, length=length,
                    rb=64, harvest=True, blk_max=blk_max[:t], return_lse=True),
                    warmup=4, iters=15), 1)
            best_us = min(t_res["v8"], t_res["coop"], t_res["coop2"])
            t_res["best_gb_s"] = round(bytes_read / (best_us * 1e-6) / 1e9, 1)
            row[f"T{t}"] = t_res
            print(f"  T={t:2d}: {t_res}", flush=True)
        res["attention_us"][str(n)] = row
        del kc, vc, kn, vn, blk_max
        gc.collect()
        torch.cuda.empty_cache()

    # Pick fastest tile_mode at 1M T=13 (verify of gamma=12)
    m1 = res["attention_us"].get("1048576", {}).get("T13", {})
    if m1:
        best_mode = min(("v8", "coop", "coop2"), key=lambda k: m1.get(f"{k}_harv_lse", m1[k]))
    else:
        best_mode = "coop2"
    res["best_tile_mode_1m_T13"] = best_mode
    print(f"\n[micro] Best tile_mode at 1M T=13: {best_mode}", flush=True)
    return res


@torch.inference_mode()
def run_e2e(a, tile_mode):
    from experiments.exp_21_kascade.common import load_model, load_tok
    from experiments.exp_25_self_spec.bench_turbo_self_spec import PREFILL_ATTN, build_prompts
    from experiments.exp_31_fast_spec.bench_e2e import STOCK_MS, _summarize_spec, ref_ms
    from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder
    from bigger_bird.attention import attention as rd
    from bigger_bird.runtime.fp8 import install_fp8

    tok = load_tok()
    model = load_model()
    install_fp8(model)

    gc_eos = model.generation_config.eos_token_id
    eos = {tok.eos_token_id, *([gc_eos] if isinstance(gc_eos, int) else (gc_eos or []))}
    prompts = {t: build_prompts(tok, t, a.n_prompts, 4.0, "experiments/exp_25_self_spec/results/prompts") for t in a.tokens}
    rd_installed = False

    views = []                      # (draft_view, ev_keep, residual_tail); spec "ws", "evict:16384", "evict:16384:notail"
    for v in (a.views or [f"{a.draft_view}:{a.ev_keep}" + (":notail" if a.no_tail else "")]):
        p = v.split(":")
        views.append((p[0], int(p[1]) if len(p) > 1 and p[1] else 0, not (len(p) > 2 and p[2] == "notail")))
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
                fp8_draft_head=True, read_kernel=a.read_kernel, tile_mode=tile_mode,
                draft_int4=a.draft_int4, fused_draft_glue=not a.no_fused_glue, draft_view=a.draft_view,
                ev_keep=a.ev_keep, residual_tail=not a.no_tail, capture_evict_q=bool(a.views))
            first = int(dec.token)
            dec.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
            plain_toks, plain_info = dec.generate(a.max_new, eos=eos, gamma=0, graph=True)
            plain_ms = 1000.0 * plain_info["seconds"] / max(len(plain_toks), 1)
            rkeys = [tuple(int(x) for x in h.split(":")) + (4,) for h in (a.hier or [])] + \
                [("tree",) + tuple(int(x) for x in t.split(":")[:2]) + (4, int(t.split(":")[2])) for t in a.tree]
            for view in views:
                vname, vkeep, vtail = view
                if a.views:
                    dec.configure_view(vname, vkeep, vtail)
                dec.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)    # time_parts needs the room
                parts = dec.time_parts(a.gammas, iters=10, rounds=rkeys if a.time_rounds else ())
                dec.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
                print(f"\n[e2e read_kernel={a.read_kernel} view={vname}{vkeep or ''}{'' if vtail else ' no-tail'} "
                      f"n={n} p={pi} ev_index={dec.ev_index_s:.1f}s] "
                      f"prefill={prefill_s:.1f}s plain={plain_ms:.2f}ms/tok parts={parts}", flush=True)
                row = {
                    "target": target, "prompt": pi, "prompt_tokens": n, "tile_mode": tile_mode, "read_kernel": a.read_kernel,
                    "draft_int4": a.draft_int4, "fused_draft_glue": not a.no_fused_glue,
                    "draft_view": vname, "ev_keep": vkeep, "residual_tail": vtail,
                    "ev_index_s": round(dec.ev_index_s, 2),
                    "prefill_s": round(prefill_s, 2), "plain_tokens": len(plain_toks),
                    "plain_ms_per_token": round(plain_ms, 3),
                    "parts": parts,
                    "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                    "arms": {},
                }

                for g in ([] if a.no_chain else a.gammas):
                    dec.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
                    toks, info = dec.generate(a.max_new, eos=eos, gamma=g, graph=True)
                    res = _summarize_spec(toks, plain_toks, info, plain_ms, target)
                    row["arms"][f"A1_chain_g{g}"] = res
                    print(f"  A1_chain_g{g:2d}: {res['ms_per_token']:6.2f} ms/tok ({res['speedup_vs_plain_fused']:4.2f}x plain, "
                          f"{res['speedup_vs_stock']:5.1f}x stock) tpv={res['tokens_per_verify']:.2f} match={res['match']}", flush=True)

                for g, nd, hk in [(3, 1, 4), (3, 2, 4), (7, 2, 4), (7, 3, 4), (8, 3, 4), (8, 4, 4),
                                  (11, 3, 4), (11, 4, 4), (12, 4, 4), (15, 5, 4)]:
                    if g not in a.gammas or (a.hier is not None and f"{g}:{nd}" not in a.hier):
                        continue
                    dec.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
                    toks, info = dec.generate(a.max_new, eos=eos, gamma=g, n_dfwd=nd, hier_k=hk, graph=True)
                    res = _summarize_spec(toks, plain_toks, info, plain_ms, target)
                    row["arms"][f"A2_hier_g{g}_d{nd}_k{hk}"] = res
                    print(f"  A2_hier_g{g:2d}_d{nd}: {res['ms_per_token']:6.2f} ms/tok ({res['speedup_vs_plain_fused']:4.2f}x plain, "
                          f"{res['speedup_vs_stock']:5.1f}x stock) tpv={res['tokens_per_verify']:.2f} match={res['match']}", flush=True)

                for spec in a.tree:
                    g, nd, ns = (int(x) for x in spec.split(":"))
                    if g not in a.gammas:
                        continue
                    dec.rewind_to(0, first, prev2=p2, prev1=p1, reset_lookup=True)
                    toks, info = dec.generate(a.max_new, eos=eos, gamma=g, n_dfwd=nd, hier_k=4, graph=True, tree_sib=ns)
                    res = _summarize_spec(toks, plain_toks, info, plain_ms, target)
                    res["sib_hits"] = info["sib_hits"]
                    row["arms"][f"B_tree_g{g}_d{nd}_s{ns}"] = res
                    print(f"  B_tree_g{g:2d}_d{nd}_s{ns}: {res['ms_per_token']:6.2f} ms/tok ({res['speedup_vs_plain_fused']:4.2f}x plain, "
                          f"{res['speedup_vs_stock']:5.1f}x stock) tpv={res['tokens_per_verify']:.2f} sib_hits={info['sib_hits']} "
                          f"match={res['match']}", flush=True)

                rows.append(row)
            dec.graphs.clear()
            del dec, ids
            gc.collect()
            torch.cuda.empty_cache()

    # Summary table across prompts per target length
    print("\n=== STEP 1 E2E SUMMARY (mean over prompts) ===", flush=True)
    vlabel = lambda r: f"{r.get('draft_view', 'ws')}{r.get('ev_keep') or ''}{'' if r.get('residual_tail', True) else '-notail'}"
    for target, vl in dict.fromkeys((r["target"], vlabel(r)) for r in rows):
        sub = [r for r in rows if r["target"] == target and vlabel(r) == vl]
        p_ms = sum(r["plain_ms_per_token"] for r in sub) / len(sub)
        print(f"Length {target} view {vl} (plain={p_ms:.2f} ms/tok):", flush=True)
        arm_names = list(sub[0]["arms"].keys())
        for an in arm_names:
            ms = sum(r["arms"][an]["ms_per_token"] for r in sub) / len(sub)
            tpv = sum(r["arms"][an]["tokens_per_verify"] for r in sub) / len(sub)
            all_match = all(r["arms"][an]["match"] for r in sub)
            print(f"  {an:20s}: {ms:6.2f} ms/tok | tpv={tpv:5.2f} | {p_ms/ms:4.2f}x plain | {ref_ms(STOCK_MS, target) / ms:4.2f}x stock | match={all_match}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-micro", action="store_true")
    ap.add_argument("--no-e2e", action="store_true")
    ap.add_argument("--tile-mode", default="auto", choices=["auto", "v8", "um2", "mt2_um2", "coop", "coop2"])
    ap.add_argument("--read-kernel", default="cuda", choices=["cuda", "triton", "wg"])
    ap.add_argument("--draft-int4", default=None, choices=["mlp", "all"])
    ap.add_argument("--no-fused-glue", action="store_true")
    ap.add_argument("--no-chain", action="store_true")
    ap.add_argument("--draft-view", default="ws", choices=["ws", "evict"])
    ap.add_argument("--ev-keep", type=int, default=0, help="draft_view=evict: prompt tokens kept (multiple of 32)")
    ap.add_argument("--no-tail", action="store_true", help="draft without the 1-vector residual tail")
    ap.add_argument("--views", nargs="*", default=None,
                    help="several draft views per prefill: ws | evict:KEEP | evict:KEEP:notail | ws::notail")
    ap.add_argument("--time-rounds", action="store_true", help="also graph-time whole hier / tree rounds and parts")
    ap.add_argument("--tree", nargs="*", default=[], help="tree arms gamma:n_dfwd:siblings (read_kernel wg)")
    ap.add_argument("--hier", nargs="*", default=None, help="restrict hier arms to gamma:n_dfwd")
    ap.add_argument("--tokens", type=int, nargs="+", default=[131072, 524288, 1048576])
    ap.add_argument("--n-prompts", type=int, default=2)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--gammas", type=int, nargs="+", default=[3, 7, 11])
    ap.add_argument("--k-ws", type=int, default=16)
    ap.add_argument("--ema", type=float, default=0.85)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    report = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "args": vars(a)}
    tile_mode = a.tile_mode
    if not a.no_micro:
        report["micro"] = run_micro()
        if tile_mode == "auto":
            tile_mode = report["micro"]["best_tile_mode_1m_T13"]
    elif tile_mode == "auto":
        tile_mode = "mt2_um2"
    report["selected_tile_mode"] = tile_mode

    if not a.no_e2e:
        report["e2e"] = run_e2e(a, tile_mode)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(report, f, indent=1)
    print(f"\nSaved Step 1 report to {a.out}", flush=True)


if __name__ == "__main__":
    main()
