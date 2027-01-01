"""Wall-clock benchmark: plain one-token turbo greedy vs self-speculative decoding on the same 4-bit TurboKV cache.

Per prompt (NIAH essay haystack + "summarize in about 200 words, then answer", as exp 25 eval_accept / exp 22
gen_traces.doc_prompts, sized to each --tokens target): one prefill into a TurboKVCache (codes staged on the CPU above
256K tokens), then on the same buffers (experiments/exp_25_self_spec/turbo_self_spec.py):
  plain     the lossless reference: CUDA-graph one-token turbo steps through the verify's own forward with T = 1
            (causal_kernel.causal_decode, row-invariant linears / norms), --max-new tokens, with the top1 - top2
            logit margin of every token, and the numeric noise floor: max |logit difference| between the plain step
            and row 0 of a verify forward at a few positions (0.0 with the default causal kernel);
  turbo_decode  the same one-token step through bigger_bird/kernels/turbo_decode.py (bigger_bird.attention.graph_decode.StaticDecoder's
            step; slower than exp 23's kernel at long context on an H100). Speedups are reported vs the faster of
            the two plain decoders ("speedup") and vs each;
  spec g=G  for each --gamma: rewind to the first generated token and decode again with CUDA-graph rounds of G
            landmark-sparse draft steps + one verify of G + 1 rows. Reports tokens per verify, draft forwards per
            verify, ms per generated token, the token match vs plain and how many committed key codes differ from
            the plain run's. At a divergence d: the logit gap between the two tokens under the plain step, the verify
            row and FP32 reference attention, on plain's own prefix and on the speculative run's prefix; a plain
            gap within the noise floor on plain's own prefix is a numeric near-tie.
All graphs are captured before timing. ms/token = decode seconds / tokens kept (EOS stops both arms the same way).

  # RTX 3080: BB_MODEL=nemotron SCRATCH=~/scratch python -m experiments.exp_25_self_spec.bench_turbo_self_spec \
  #     --tokens 32768 --n-prompts 1 --gamma 2 3 4 --out experiments/exp_25_self_spec/results/turbo_selfspec_3080.json
  # H100 (Fir): experiments/exp_25_self_spec/scripts/turbo_self_spec.sbatch (BB_QUANT=bf16 --fp8, --tokens 131072 524288 1048576)
"""
import argparse
import gc
import json
import os
import time
from pathlib import Path

import torch

from experiments.exp_25_self_spec.turbo_self_spec import PLAIN_TREE, TurboSelfSpec
from bigger_bird.attention.turbo_kv import LANDMARK, landmark_config

DRAFT = {**LANDMARK, "budget": 1024, "window": 256, "sink": 64}      # exp 25's "landmark B=1024" view
PREFILL_ATTN = {"sink": 64, "window": 16384, "vertical": 512, "exact_tail": 256}   # eval_facts.py ATTN (v3 "vs")
ASK = (" First summarize the essay excerpts above in about 200 words, quoting key phrases, then answer: what is the"
       " special magic number mentioned in the text?")


def build_prompts(tok, target, n, bytes_per_token, cache_dir):
    """n prompt id lists of about `target` tokens (cached as .pt; building a 1M prompt takes ~1 min of CPU)."""
    from experiments.exp_21_kascade.common import MODEL
    from bigger_bird.runtime.model_config import PROMPT_FORMAT, tokenize_prompt
    from bigger_bird.eval.niah import prepare_task
    path = Path(cache_dir) / f"doc_{Path(MODEL).name}_{PROMPT_FORMAT}_{target}_{n}_{bytes_per_token}.pt"
    if path.exists():
        return torch.load(path)
    rows, _ = prepare_task(tok, "niah_single_1", int(target * bytes_per_token), n)
    out = []
    for r in rows:
        text = r["text"]
        i = text.rindex(" The answer is:")
        text = text[:i] + ASK + text[i + len(" The answer is:"):]
        if PROMPT_FORMAT == "raw":           # R1: chat-wrap the raw prompt (as eval_accept.py)
            ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                          return_dict=True)["input_ids"]
        else:                                # Nemotron: the NIAH text is already chat-rendered
            ids = tokenize_prompt(tok, text)["input_ids"]
        out.append(torch.tensor(ids, dtype=torch.int32))
        print(f"built prompt {len(out)}/{n}: {len(ids)} tokens", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, path)
    return out


def noise_floor(dec, plain, first, gamma, points):
    """Numeric noise between the two lossless computations of the same logits: the plain one-token step and row 0
    of a verify forward (gamma + 1 rows, the true continuation as drafts) at `points` positions of the plain run.
    A divergence whose plain-logit gap is within this is a numeric near-tie, not a verification bug."""
    span = len(plain) - gamma - 1
    if span < 1 or points < 1:
        return {"max": float("nan"), "per_point": []}
    out = []
    for s in sorted({int(i * span / points) for i in range(points)}):
        lp = dec.probe(s, plain, first, kind="verify")                  # T = 1: the plain step (exp 23 kernel)
        lv = dec.probe(s, plain, first, nxt=plain[s:s + gamma], kind="verify")
        top = lp.topk(2)
        out.append({"step": s, "max_abs_dlogit": float((lp - lv).abs().max()),
                    "margin": float(top.values[0] - top.values[1]), "same_argmax": int(lp.argmax()) == int(lv.argmax())})
    return {"max": max(x["max_abs_dlogit"] for x in out), "per_point": out}


def diagnose(dec, plain, run, first, d, gamma):
    """At the first divergence d (plain token a, speculative token b), logit gaps a - b of the plain step, the verify
    row and FP32 reference attention (same codes, same linears), on two prefixes of the same d tokens:
      *_own   the plain run's own cache (re-decoded with plain steps): where plain actually chose a;
      *_spec  the speculative run's committed cache (its codes differ slightly: verify-quantized k / v).
    gap_plain_own within the noise floor = numeric near-tie. A bug would show as verify preferring b on the plain
    prefix (gap_verify_own < 0) while plain prefers a there by more than the noise."""
    a, b = plain[d], run[d]
    out = {"plain_tok": a, "spec_tok": b}
    for tag in ("spec", "own"):
        if tag == "own":
            dec.rewind_to(0, first)
            dec.run(d, PLAIN_TREE)                      # plain's own cache for the first d tokens (graph steps)
        lp = dec.probe(d, run, first, kind="verify")    # T = 1: the plain step
        lv = dec.probe(d, run, first, nxt=run[d:d + gamma], kind="verify")
        lr = dec.probe(d, run, first, kind="plain", backend="torch")
        out.update({f"gap_plain_{tag}": float(lp[a] - lp[b]), f"gap_verify_{tag}": float(lv[a] - lv[b]),
                    f"gap_fp32_attn_{tag}": float(lr[a] - lr[b])})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, nargs="+", default=[32768])
    ap.add_argument("--n-prompts", type=int, default=2)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--gamma", type=int, nargs="+", default=[2, 3, 4, 6])
    ap.add_argument("--landmark", default=json.dumps(DRAFT), help="draft view (bigger_bird.attention.turbo_kv.LANDMARK keys)")
    ap.add_argument("--prefill", choices=["auto", "dense", "vs"], default="auto",
                    help="prefill attention: HF SDPA or eval_facts' v3 'vs' (auto: vs above 140K tokens)")
    ap.add_argument("--fp8", action="store_true", help="FP8 weights (bigger_bird.runtime.fp8, H100)")
    ap.add_argument("--bytes-per-token", type=float, default=4.0)
    ap.add_argument("--prompt-cache", default=str(Path(__file__).parent / "results" / "prompts"))
    ap.add_argument("--no-time-parts", dest="time_parts", action="store_false",
                    help="skip the per-part CUDA-graph timings (plain step, draft step, verify)")
    ap.add_argument("--noise-points", type=int, default=6, help="positions for the plain-vs-verify noise floor")
    ap.add_argument("--stock-encode", action="store_true",
                    help="one-token steps quantize with TurboQuantizer.encode (StaticDecoder's step) not quant_tree")
    ap.add_argument("--read-kernel", choices=["triton", "cuda"], default="triton",
                    help="causal full-cache read: causal_kernel (Triton) or fast_read (CUDA mma)")
    ap.add_argument("--exact-codes", action="store_true",
                    help="with --stock-encode: the verify block too (codes bit-identical to the plain step)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    landmark = landmark_config(json.loads(a.landmark))

    from experiments.exp_21_kascade.common import MODEL, QUANT, load_model, load_tok
    tok = load_tok()
    prompts = {t: build_prompts(tok, t, a.n_prompts, a.bytes_per_token, a.prompt_cache) for t in a.tokens}
    model = load_model()
    if a.fp8:
        from bigger_bird.runtime.fp8 import install_fp8
        install_fp8(model)
    gc_eos = model.generation_config.eos_token_id
    eos = {tok.eos_token_id, *([gc_eos] if isinstance(gc_eos, int) else (gc_eos or []))}
    rd_installed = False
    report = {"model": MODEL, "quant": QUANT, "fp8": a.fp8, "gpu": torch.cuda.get_device_name(0),
              "landmark": landmark, "gammas": a.gamma, "max_new": a.max_new, "exact_codes": a.exact_codes,
              "stock_encode": a.stock_encode, "read_kernel": a.read_kernel,
              "torch": torch.__version__, "rows": []}
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for target in a.tokens:
        for j, ids in enumerate(prompts[target]):
            n = ids.numel()
            use_vs = a.prefill == "vs" or (a.prefill == "auto" and n > 140000)
            if use_vs and not rd_installed:
                from bigger_bird.attention import attention as rd
                rd.install(model, "vs", **PREFILL_ATTN)
                rd_installed = True
            if not use_vs and rd_installed:
                raise SystemExit("mixing dense and vs prefill in one run: order --tokens short to long or pass --prefill")
            dec = None
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            x = ids.long()[None].cuda()
            dec, prefill_s = TurboSelfSpec.from_prefill(model, x, a.max_new + 8, landmark=landmark, gamma=a.gamma,
                                                        log_margins=True, exact_codes=a.exact_codes,
                                                        stock_encode=a.stock_encode, read_kernel=a.read_kernel)
            del x
            first = int(dec.token)
            parts = dec.time_parts(a.gamma, iters=min(20, a.max_new // 2)) if a.time_parts else None
            t0 = time.perf_counter()
            for g in [0, PLAIN_TREE] + a.gamma:
                dec.capture(g)
            capture_s = time.perf_counter() - t0
            # reference: plain one-token greedy through exp 23's kernel (T = 1). It shares the verify's kernels (with
            # the invariant linears / norms only the attention's prefix / block split differs).
            plain, pi = dec.generate(a.max_new, eos, gamma=PLAIN_TREE)
            margins = dec.margins[:len(plain)].tolist()
            plain_codes = [x[:, n:n + len(plain)].clone() for x in dec.kc]       # committed codes of the plain run
            plain_ms = 1000 * pi["seconds"] / max(len(plain), 1)
            row = {"target": target, "prompt": j, "prompt_tokens": n, "prefill": "vs" if use_vs else "dense",
                   "prefill_s": prefill_s, "capture_s": capture_s,
                   "plain_kernel": f"causal read ({dec.read_kernel}) T=1" if dec.causal else "exp23 turbo_tree_decode T=1",
                   "plain_tokens": len(plain), "plain_ms_per_token": plain_ms, "plain_text": tok.decode(plain)[:300],
                   "min_margin": min(margins) if margins else None, "step_ms": parts, "spec": {}}
            row["noise"] = noise_floor(dec, plain, first, max(a.gamma), a.noise_points)
            # second plain baseline: StaticDecoder's turbo step (turbo_decode)
            dec.rewind_to(0, first)
            ptd, ptdi = dec.generate(a.max_new, eos, gamma=0)
            dt = next((k for k, (u, w) in enumerate(zip(plain, ptd)) if u != w),
                      None if len(plain) == len(ptd) else min(len(plain), len(ptd)))
            td_ms = 1000 * ptdi["seconds"] / max(len(ptd), 1)
            row.update(turbo_decode_ms_per_token=td_ms, turbo_decode_tokens=len(ptd), turbo_decode_match=dt is None,
                       turbo_decode_diverge_at=dt, best_plain_ms_per_token=min(plain_ms, td_ms))
            print(f"[{target} #{j}] {n} tokens, prefill {prefill_s:.0f}s ({row['prefill']}), plain ({row['plain_kernel']}) "
                  f"{len(plain)} tok {plain_ms:.2f} ms/tok, plain-vs-verify logit noise max "
                  f"{row['noise']['max']:.3f}; plain via turbo_decode {td_ms:.2f} ms/tok (same tokens: {dt is None}); "
                  f"graph ms per part {parts}", flush=True)
            for g in a.gamma:
                dec.rewind_to(0, first)
                toks, si = dec.generate(a.max_new, eos, gamma=g)
                d = next((k for k, (u, w) in enumerate(zip(plain, toks)) if u != w),
                         None if len(plain) == len(toks) else min(len(plain), len(toks)))
                acc = si["accepted"]
                ms = 1000 * si["seconds"] / max(len(toks), 1)
                r = {"tokens": len(toks), "rounds": len(acc), "tokens_per_verify": sum(x + 1 for x in acc) / max(len(acc), 1),
                     "draft_forwards_per_verify": g, "accept_hist": [acc.count(k) for k in range(g + 1)],
                     "ms_per_token": ms, "speedup_vs_turbo_decode": td_ms / ms, "speedup_vs_plain": plain_ms / ms,
                     "speedup": min(plain_ms, td_ms) / ms, "match": d is None, "diverge_at": d,
                     "margin_at_divergence": margins[d] if d is not None and d < len(margins) else None,
                     "near_tie": None}
                same = d if d is not None else min(len(plain), len(toks))      # identical token prefix
                diff = [(x[:, n:n + same] != y[:, :same]).float().mean().item() for x, y in zip(dec.kc, plain_codes)]
                r["key_code_mismatch"] = {"mean": sum(diff) / len(diff), "per_layer": diff, "tokens": same}
                if d is not None and d < min(len(plain), len(toks)):
                    r["divergence"] = diagnose(dec, plain, toks, first, d, g)
                    r["near_tie"] = r["divergence"]["gap_plain_own"] <= row["noise"]["max"]
                row["spec"][g] = r
                dv = r.get("divergence")
                print(f"   g={g}: {r['tokens_per_verify']:.2f} tok/verify, {ms:.2f} ms/tok ({r['speedup']:.2f}x vs best "
                      f"plain, {r['speedup_vs_turbo_decode']:.2f}x vs turbo_decode), "
                      f"match={r['match']}, key codes != plain {r['key_code_mismatch']['mean']:.1e} (layer 0 "
                      f"{diff[0]:.1e}, last {diff[-1]:.1e})"
                      + ("" if dv is None else f", diverge@{d} on plain's prefix: plain gap {dv['gap_plain_own']:+.3f}"
                         f" verify {dv['gap_verify_own']:+.3f} fp32-attn {dv['gap_fp32_attn_own']:+.3f}; on spec's "
                         f"prefix: plain {dv['gap_plain_spec']:+.3f} verify {dv['gap_verify_spec']:+.3f} fp32-attn "
                         f"{dv['gap_fp32_attn_spec']:+.3f}; near_tie={r['near_tie']}"),
                      flush=True)
            row["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
            report["rows"].append(row)
            out_path.write_text(json.dumps(report, indent=1))
            del dec
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
