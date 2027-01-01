"""Exp 32 end-to-end decode speed at 128K / 512K / 1M on the head-sorted model (one prefill per length).

The KV heads are sorted by trained gate alpha (prefix_attend.sort_kv_heads) so every dense-fraction mask is a
per-layer prefix. Per length, after one prefill and a dense-appended summary question, every arm restarts from the
same saved state and generates `--max-new` tokens with CUDA graphs:

  LOSSLESS (reference dense_direct: every head reads the whole cache)
    dense_direct, lossless_chain<g> / lossless_tree16 (trained drafter, full-cache verify),
    lossless_hier (drafter -> DuoAttention tree verify -> one full-cache verify per 16 tokens)
  LOSSY (reference duo_direct@p: top-p heads read the whole cache, the rest sink + window)
    duo_direct, duo_chain<g>, duo_tree16 (trained drafter, DuoAttention verify)

`attn` "prefix" = fast_read for the dense prefix + stream kernel for the rest; "indexed" = the original exp 32
cuda_head_selective kernel on the same masks (kernel comparison). Prompts are disjoint synthetic ("val" split) ones,
never the exp 21 test set. Each arm records ms/token, tokens/verify, and whether its tokens equal its reference.
"""
import argparse
import gc
import json
import time
from pathlib import Path

import torch

from experiments.exp_21_kascade.common import MODEL, load_model, load_tok
from experiments.exp_21_kascade.eval_decode import turn_suffix
from experiments.exp_32_trained_sparse.bench_and_eval import ATTN, _parse_arm
from experiments.exp_32_trained_sparse.decoder import Exp32Decoder
from experiments.exp_32_trained_sparse.drafter import load_drafter_from_packed
from experiments.exp_32_trained_sparse.facts_multi import eos_ids
from experiments.exp_32_trained_sparse.prefix_attend import prefix_mask, sort_kv_heads
from experiments.exp_32_trained_sparse.synth_data import build_synthetic_prompt

TOKENS_PER_TARGET = 1.32   # build_synthetic_prompt's 4.4 chars/token guess vs ~5.8 measured on Nemotron's tokenizer
# Original StaticDecoder ms/token at the same length (exp 21/22 baselines): the "(N.Nx)" column divides by these.
STATIC_MS = {131072: 11.7, 524288: 23.8, 1048576: 40.6}


@torch.inference_mode()
def save_state(dec):
    return dec._save(), [t.clone() for t in (dec.tr_next, dec.bi_next, dec.tri_next)]


@torch.inference_mode()
def restore_state(dec, st):
    dec._restore(st[0])
    for t, s in zip((dec.tr_next, dec.bi_next, dec.tri_next), st[1]):
        t.copy_(s)


@torch.inference_mode()
def run_arm(dec, base, arm, eos, max_new):
    mode, _, lossless = _parse_arm(arm)
    restore_state(dec, base)
    dec.capture("duo_tree16" if mode == "lossless_hier" else mode)
    restore_state(dec, base)
    toks, info = dec.generate(max_new, eos, mode=mode, graph=True)
    return toks, {"lossless": lossless, "tokens": len(toks), "rounds": info["rounds"],
                  "ms_per_token": round(1000.0 * info["seconds"] / max(len(toks), 1), 3),
                  "tokens_per_verify": round(info["tokens_per_verify"], 3)}


@torch.inference_mode()
def bench_length(model, tok, eos, sorted_alpha, drafter, shortlist, target, a, item=None, parts=True):
    if item is None:                    # superseded synthetic prompt: its paragraphs are the drafter's training text
        item = build_synthetic_prompt(tok, int(target * TOKENS_PER_TARGET), seed=77700 + target // 1024, n_facts=4,
                                      split="val")
        ids = torch.tensor(item["prompt_ids"], dtype=torch.long, device="cuda")[None]
        q_ids = tok(turn_suffix(tok, item["summary_question"])[1], add_special_tokens=False)["input_ids"]
    else:
        ids = torch.tensor(item["prefix_ids"], dtype=torch.long, device="cuda")[None]
        q_ids = item["q_ids"]
    n = ids.shape[1]
    print(f"\n=== N={n} (target {target}) {item.get('source', 'synth')}/{item.get('task', 'summary')} ===",
          flush=True)
    dec, prefill_s = Exp32Decoder.from_prefill(
        model, ids, a.max_new + len(q_ids) + 64, bits=4, head_dense=prefix_mask(sorted_alpha, a.fracs[0]),
        sink=a.sink, window=a.window, drafter=drafter, shortlist_ids=shortlist, attn="prefix")
    dec.extend(q_ids, full_dense=True)
    base = save_state(dec)
    rec = {"tokens": n + len(q_ids), "prefill_s": round(prefill_s, 1), "attn": {}}

    for attn, lin in [(x, y) for x in a.attns for y in a.linears]:
        dec.attn = attn
        dec.set_linear(lin)
        out = rec["attn"][attn if lin == "exp31" else f"{attn}+{lin}"] = {"lossless": {}, "lossy": {}}
        dec.set_head_dense(prefix_mask(sorted_alpha, a.fracs[0]))
        lossless_arms = ["dense_direct"] + ([] if drafter is None or attn != "prefix" else a.lossless_arms)
        ref = None
        for arm in lossless_arms:
            try:
                toks, r = run_arm(dec, base, arm, eos, a.max_new)
            except Exception as e:                          # record and keep going: one bad arm must not end the job
                out["lossless"][arm] = {"error": repr(e)[:300]}
                print(f"  [{attn}] {arm}: ERROR {e!r}", flush=True)
                continue
            ref = toks if arm == "dense_direct" else ref
            r["match_ref"] = toks == ref
            r["ref"] = "dense_direct"
            out["lossless"][arm] = r
            if arm == "dense_direct":
                out["dense_tokens"] = toks
            print(f"  [{attn}/{lin}] LOSSLESS {arm:18s} {r['ms_per_token']:7.3f} ms/tok "
                  f"({STATIC_MS.get(target, float('nan')) / r['ms_per_token']:5.1f}x) tpv={r['tokens_per_verify']:.2f} match={r['match_ref']}",
                  flush=True)
        for frac in a.fracs:
            dec.set_head_dense(prefix_mask(sorted_alpha, frac))
            ref = None
            arms = ["duo_direct"] + ([] if drafter is None or attn != "prefix" else a.lossy_arms)
            if drafter is not None and attn == "prefix" and a.hier:
                arms.append("lossless_hier")
            for arm in arms:
                key = f"{arm}@{frac}"
                try:
                    toks, r = run_arm(dec, base, arm, eos, a.max_new)
                except Exception as e:
                    out["lossy"][key] = {"error": repr(e)[:300]}
                    print(f"  [{attn}] {key}: ERROR {e!r}", flush=True)
                    continue
                if arm == "duo_direct":
                    ref = toks
                    r["vs_dense_prefix_agree"] = sum(x == y for x, y in zip(toks, out.get("dense_tokens", [])))
                if arm == "lossless_hier":
                    r["ref"], r["match_ref"] = "dense_direct", toks == out.get("dense_tokens")
                else:
                    r["ref"], r["match_ref"] = f"duo_direct@{frac}", toks == ref
                r["dense_heads"] = int(dec.head_dense.sum())
                (out["lossless"] if arm == "lossless_hier" else out["lossy"])[key] = r
                print(f"  [{attn}/{lin}] {'LOSSLESS' if r['lossless'] else 'LOSSY   '} {key:24s} {r['ms_per_token']:7.3f} "
                      f"ms/tok ({STATIC_MS.get(target, float('nan')) / r['ms_per_token']:5.1f}x) tpv={r['tokens_per_verify']:.2f} "
                      f"match={r['match_ref']}", flush=True)
        out.pop("dense_tokens", None)

    dec.attn = "prefix"
    dec.set_linear(a.linears[-1])
    dec.set_head_dense(prefix_mask(sorted_alpha, a.fracs[0]))
    restore_state(dec, base)
    if drafter is not None and parts:
        try:
            rec["parts_ms_prefix"] = dec.time_parts(iters=10)
            print(f"  parts (ms, one graph replay, p={a.fracs[0]}): {rec['parts_ms_prefix']}", flush=True)
        except Exception as e:
            rec["parts_ms_prefix"] = {"error": repr(e)[:300]}
    del dec
    gc.collect()
    torch.cuda.empty_cache()
    return rec


@torch.inference_mode()
def attn_micro(lens=(131072, 1048576), nds=(0, 1, 2, 8), ts=(1, 4)):
    """One layer of attention (H=32, Hkv=8, D=128, random 4-bit cache) replayed in a CUDA graph: whole
    prefix_attend vs its dense part (fast_causal_decode on nd heads) vs its stream part, in microseconds."""
    import math
    from experiments.exp_25_self_spec.fast_read import fast_causal_decode
    from experiments.exp_32_trained_sparse.cuda_head_selective import fast_head_selective_attend
    from experiments.exp_32_trained_sparse.prefix_attend import prefix_attend
    from bigger_bird.attention.turbo_kv import TurboQuantizer

    dev = torch.device("cuda")
    hk, h, d = 8, 32, 128
    quant = TurboQuantizer(d, 4, dev, seed=0, uniform=True)
    scale = 1.0 / math.sqrt(d)
    out = {}

    def graph_us(fn, iters=50):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                fn()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(10):
                fn()
        g.replay()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(iters):
            g.replay()
        e1.record()
        torch.cuda.synchronize()
        return round(e0.elapsed_time(e1) * 1000 / (iters * 10), 1)

    for n in lens:
        cap = n + 64
        kc = torch.randint(0, 256, (hk, cap, d // 2), dtype=torch.uint8, device=dev)
        vc = torch.randint(0, 256, (hk, cap, d // 2), dtype=torch.uint8, device=dev)
        kn = torch.ones((hk, cap), dtype=torch.float16, device=dev)
        vn = torch.ones((hk, cap), dtype=torch.float16, device=dev)
        length = torch.tensor([n], dtype=torch.long, device=dev)
        ids = torch.arange(hk, device=dev, dtype=torch.int32)
        for t in ts:
            q = torch.randn(t, h, d, device=dev, dtype=torch.bfloat16)
            for nd in nds:
                g = h // hk
                rec = {"prefix_attend": graph_us(lambda: prefix_attend(
                    q, kc, kn, vc, vn, nd, quant.c_list, quant.rot, scale=scale, length=length,
                    stream_ids=ids[:hk - nd]))}
                if nd:
                    rec["dense_part"] = graph_us(lambda: fast_causal_decode(
                        q[:, :nd * g], kc[:nd], kn[:nd], vc[:nd], vn[:nd], quant.c_list, quant.rot, scale=scale,
                        length=length, tile_mode="v8"))
                if nd < hk:
                    rec["stream_part"] = graph_us(lambda: fast_head_selective_attend(
                        q[:, nd * g:], kc[nd:], kn[nd:], vc[nd:], vn[nd:], None, quant.c_list, quant.rot,
                        scale=scale, length=length, dense_ids=ids[:0], sparse_ids=ids[:hk - nd]))
                out[f"N{n}_T{t}_nd{nd}"] = rec
                print(f"[attn micro] N={n} T={t} nd={nd}/8 {rec}", flush=True)
        del kc, vc, kn, vn
        torch.cuda.empty_cache()
    return out


def summarize_prompts(recs):
    """Per (attn+lin, LOSSLESS/LOSSY, arm): token-weighted ms/token, round-weighted tokens/verify, match count."""
    acc = {}
    for rec in recs:
        for attn, out in rec["attn"].items():
            for kind in ("lossless", "lossy"):
                for arm, r in out[kind].items():
                    if "error" in r:
                        continue
                    s = acc.setdefault(f"{attn} {kind} {arm}", {"ms": 0.0, "tok": 0, "rounds": 0, "ok": 0, "n": 0})
                    s["ms"] += r["ms_per_token"] * r["tokens"]
                    s["tok"] += r["tokens"]
                    s["rounds"] += r["rounds"]
                    s["ok"] += bool(r["match_ref"])
                    s["n"] += 1
    return {k: {"n": s["n"], "ms_per_token": round(s["ms"] / max(s["tok"], 1), 3),
                "tokens_per_verify": round(s["tok"] / max(s["rounds"], 1), 3), "tokens": s["tok"],
                "match": f"{s['ok']}/{s['n']}"} for k, s in acc.items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gates", required=True)
    ap.add_argument("--drafter", default=None)
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.15625, 0.25])
    ap.add_argument("--attns", nargs="+", default=["prefix", "indexed"])
    ap.add_argument("--lossless-arms", nargs="+", default=["lossless_chain3", "lossless_chain5", "lossless_tree16"])
    ap.add_argument("--lossy-arms", nargs="+", default=["duo_chain3", "duo_chain5", "duo_tree16"])
    ap.add_argument("--lens", type=int, nargs="+", default=[131072, 524288, 1048576])
    ap.add_argument("--max-new", type=int, default=192)
    ap.add_argument("--sink", type=int, default=128)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--no-shortlist", action="store_true")
    ap.add_argument("--linears", nargs="+", default=["exp31"], choices=["exp31", "splitk"],
                    help="target FP8 linear kernels to compare on the same prefill (fp8_gemv.py = splitk)")
    ap.add_argument("--micro", action=argparse.BooleanOptionalAction, default=True,
                    help="first time one attention layer's parts in a CUDA graph")
    ap.add_argument("--hier", action=argparse.BooleanOptionalAction, default=True,
                    help="also run lossless_hier (host-synced, eager full verify)")
    ap.add_argument("--prompts", choices=["heldout", "synth"], default="heldout",
                    help="heldout = bench_prompts.py (exp 33 held-out pg19 / arxiv / govreport documents); synth = the "
                         "superseded synthetic prompt built from the drafter's own training paragraphs")
    ap.add_argument("--n-prompts", type=int, default=4, help="held-out prompts per length")
    ap.add_argument("--out-dir", default="/scratch/dwjj/results/exp_32")
    ap.add_argument("--tag", default="bench_prefix")
    a = ap.parse_args(argv)

    from bigger_bird.attention import attention as rd
    from bigger_bird.runtime.fp8 import install_fp8

    micro = attn_micro() if a.micro else None
    alpha = torch.load(a.gates, map_location="cpu")["alpha"]
    tok = load_tok(MODEL)
    model = load_model()
    sorted_alpha, order = sort_kv_heads(model, alpha)
    install_fp8(model)
    rd.install(model, "vs", **ATTN)
    eos = eos_ids(tok, model)
    drafter = shortlist = None
    if a.drafter:
        ck = torch.load(a.drafter, map_location="cpu")
        drafter = load_drafter_from_packed(ck, device="cuda", dtype=torch.bfloat16)
        shortlist = None if a.no_shortlist else ck.get("shortlist_32k")
    report = {"gpu": torch.cuda.get_device_name(0), "gates": a.gates, "drafter": a.drafter, "fracs": a.fracs,
              "sink": a.sink, "window": a.window, "max_new": a.max_new, "head_order": order.tolist(),
              "dense_heads": {str(f): int(prefix_mask(sorted_alpha, f).sum()) for f in a.fracs}, "attn_micro_us": micro,
              "lengths": {}}
    out_path = Path(a.out_dir) / f"{a.tag}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    report["prompts"] = a.prompts
    for target in a.lens:
        if a.prompts == "synth":
            report["lengths"][str(target)] = bench_length(model, tok, eos, sorted_alpha, drafter, shortlist, target, a)
        else:
            from experiments.exp_32_trained_sparse.bench_prompts import load_or_build
            recs = report["lengths"][str(target)] = {"prompts": []}
            for j, item in enumerate(load_or_build(tok, target, a.n_prompts, a.out_dir)):
                r = bench_length(model, tok, eos, sorted_alpha, drafter, shortlist, target, a, item=item,
                                 parts=j == 0)
                r.update(source=item["source"], task=item["task"], docs=item["docs"][:5])
                recs["prompts"].append(r)
                recs["summary"] = summarize_prompts(recs["prompts"])
                out_path.write_text(json.dumps(report, indent=1))
            for key, s in recs["summary"].items():
                print(f"  [mean of {s['n']}] {key:42s} {s['ms_per_token']:7.3f} ms/tok tpv={s['tokens_per_verify']:.2f} "
                      f"match {s['match']}", flush=True)
        report["elapsed_s"] = round(time.perf_counter() - t0, 1)
        out_path.write_text(json.dumps(report, indent=1))
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
