"""End-to-end speed benchmark (128K / 512K / 1M) and full 25-prompt 1M facts evaluation for Exp 32.

Modes:
  --mode bench : measures ms/token and tok/verify at 128K, 512K, 1M for every arm
                 (dense_direct, duo_direct, duo_chain, duo_tree16, lossless_tree16, lossless_hier)
                 on disjoint prompts (never touching test set start=5..29!).
  --mode facts : runs the exact 25-prompt 1M follow-up facts + 10-prompt long-answer benchmark
                 (prompts_mk1_4848732_5_25_10.pt, identical to bigger_bird/runtime/fir/facts_1m.sbatch!)
                 recording needle/facts/long scores AND real ms/token + tokens/verify per arm!
"""
import argparse
import gc
import json
import re
import time
from pathlib import Path

import torch

from experiments.exp_21_kascade.common import MODEL, load_model, load_tok
from experiments.exp_21_kascade.eval_decode import final_number, turn_suffix
from experiments.exp_21_kascade.eval_facts import DEPTHS, hit, load_prompts
from experiments.exp_32_trained_sparse.decoder import Exp32Decoder
from experiments.exp_32_trained_sparse.drafter import load_drafter_from_packed
from experiments.exp_32_trained_sparse.synth_data import build_synthetic_prompt
from experiments.exp_32_trained_sparse.train_gates import make_head_dense_mask
from bigger_bird.attention import attention as rd
from bigger_bird.runtime.fp8 import install_fp8
from bigger_bird.runtime.model_config import model_metadata

ATTN = {"sink": 64, "window": 16384, "vertical": 512, "exact_tail": 256}


class Exp32Chat:
    """Drop-in Chat adapter for eval_facts conversations on Exp32Decoder."""

    def __init__(self, dec: Exp32Decoder, tok, eos, mode, full_dense=False):
        self.dec = dec
        self.tok = tok
        self.eos = eos
        self.mode = mode
        self.full_dense = full_dense
        self.stats = []
        self._append_ms = None

    def answer(self, first, max_new):
        self.dec.feed(first)
        if first in self.eos:
            return [first]
        toks, info = self.dec.generate(max_new - 1, self.eos, mode=self.mode, graph=True)
        n = max(len(toks), 1)
        self.stats.append({
            "gen_tokens": len(toks),
            "decode_s": info["seconds"],
            "ms_per_token": 1000.0 * info["seconds"] / n,
            "rounds": info["rounds"],
            "emitted": info["emitted"],
            "tokens_per_verify": info["tokens_per_verify"],
            "append_tokens": self._append_ms[0] if self._append_ms else 0,
            "append_ms_per_token": self._append_ms[1] if self._append_ms else None,
        })
        self._append_ms = None
        return [first] + toks

    def turn_ids(self, last, question):
        end_turn, suffix = turn_suffix(self.tok, question)
        ids = ([] if last in self.eos else self.tok(end_turn, add_special_tokens=False)["input_ids"])
        return ids + self.tok(suffix, add_special_tokens=False)["input_ids"]

    def append(self, ids):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        self.dec.extend(ids, full_dense=self.full_dense)
        torch.cuda.synchronize()
        self._append_ms = (len(ids), 1000.0 * (time.perf_counter() - t0) / max(len(ids), 1))

    def ask(self, last, question, max_new):
        self.append(self.turn_ids(last, question))
        return self.answer(int(self.dec.token), max_new)


def _decode_summary(stats):
    toks = sum(s["gen_tokens"] for s in stats)
    secs = sum(s["decode_s"] for s in stats)
    rounds = sum(s["rounds"] for s in stats)
    emitted = sum(s["emitted"] for s in stats)
    return {
        "gen_tokens_total": toks,
        "ms_per_token": round(1000.0 * secs / max(toks, 1), 3),
        "tokens_per_verify": round(emitted / max(rounds, 1), 3),
    }


def _parse_arm(arm_name):
    """Map CLI arm name -> (decoder_mode, full_dense, is_lossless)."""
    if arm_name == "dense_direct":
        return "dense_direct", True, True
    if arm_name == "duo_direct":
        return "duo_direct", False, False
    if arm_name == "duo_tree16":
        return "duo_tree16", False, False
    if arm_name.startswith("duo_chain"):
        g = int(arm_name.replace("duo_chain", ""))
        return ("duo_chain", g), False, False
    if arm_name == "lossless_tree16":
        return "lossless_tree16", True, True
    if arm_name.startswith("lossless_chain"):
        g = int(arm_name.replace("lossless_chain", ""))
        return ("lossless_chain", g), True, True
    if arm_name == "lossless_hier":
        return "lossless_hier", True, True
    raise ValueError(f"unknown arm: {arm_name}")


@torch.inference_mode()
def run_speed_bench(model, tok, head_dense, drafter, shortlist, args):
    eos = {tok.eos_token_id}
    if isinstance(model.generation_config.eos_token_id, int):
        eos.add(model.generation_config.eos_token_id)
    elif model.generation_config.eos_token_id:
        eos.update(model.generation_config.eos_token_id)

    arms = args.arms
    report = {
        "gpu": torch.cuda.get_device_name(0),
        "dense_frac": args.dense_frac,
        "dense_heads": int(head_dense.sum()),
        "sink": args.sink,
        "window": args.window,
        "lengths": {},
    }

    for target_n in args.bench_lens:
        # Use disjoint synthetic long-summary prompt so generation runs ~180-256 tokens cleanly!
        item = build_synthetic_prompt(tok, target_n, seed=77700 + target_n // 1024, n_facts=4, split="val")
        # Replace question with a 250-word summary request so we measure steady-state decode over ~200+ tokens
        ids = torch.tensor(item["prompt_ids"], dtype=torch.long, device="cuda")[None]
        n = ids.shape[1]
        _, sum_suf = turn_suffix(tok, item["summary_question"])
        sum_q_ids = tok(sum_suf, add_special_tokens=False)["input_ids"]
        print(f"\n=== BENCH N={n} (target={target_n}) ===", flush=True)

        dec, prefill_s = Exp32Decoder.from_prefill(
            model, ids, args.bench_max_new + len(sum_q_ids) + 64, bits=4,
            head_dense=head_dense, sink=args.sink, window=args.window,
            drafter=drafter, shortlist_ids=shortlist)
        # Warm up question turn into cache so we start right at the summary answer
        first_sum = dec.extend(sum_q_ids, full_dense=True)
        saved_base = dec._save()
        parts = dec.time_parts(iters=15)
        print(f"  parts (ms): {parts}", flush=True)

        len_rec = {"tokens": n + len(sum_q_ids), "prefill_s": round(prefill_s, 2), "parts_ms": parts, "arms": {}}
        ref_duo = ref_dense = None

        for arm in arms:
            dec._restore(saved_base)
            mode, full_dense, is_lossless = _parse_arm(arm)
            # Pre-capture graph outside timing
            if mode != "lossless_hier":
                dec.capture(mode)
            else:
                dec.capture("duo_tree16")
            dec._restore(saved_base)
            toks, info = dec.generate(args.bench_max_new, eos, mode=mode, graph=True)
            ms_tok = 1000.0 * info["seconds"] / max(len(toks), 1)
            match = None
            if arm == "duo_direct":
                ref_duo = toks
                match = True
            elif arm == "dense_direct":
                ref_dense = toks
                match = True
            elif not is_lossless and ref_duo is not None:
                match = (toks == ref_duo)
            elif is_lossless and ref_dense is not None:
                match = (toks == ref_dense)
            len_rec["arms"][arm] = {
                "lossless": is_lossless,
                "tokens": len(toks),
                "rounds": info["rounds"],
                "ms_per_token": round(ms_tok, 3),
                "tokens_per_verify": round(info["tokens_per_verify"], 3),
                "speedup_vs_40_6": round(40.6 / max(ms_tok, 1e-6), 2),
                "exact_match_ref": match,
            }
            print(f"  [{arm:16s}] {'LOSSLESS' if is_lossless else 'LOSSY   '} "
                  f"{ms_tok:6.3f} ms/tok ({40.6/max(ms_tok,1e-6):5.1f}x vs 40.6) "
                  f"tpv={info['tokens_per_verify']:.2f} toks={len(toks)} match={match}", flush=True)

        report["lengths"][str(target_n)] = len_rec
        del dec
        gc.collect()
        torch.cuda.empty_cache()

    out_path = Path(args.out_dir) / f"{args.tag}_speed.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=1))
    print(f"\nSaved speed report to {out_path}", flush=True)
    return report


@torch.inference_mode()
def run_facts_eval(model, tok, head_dense, drafter, shortlist, args):
    """Exact 25-prompt 1M facts + 10-prompt long eval matching bigger_bird/runtime/fir/facts_1m.sbatch."""
    eos = {tok.eos_token_id}
    if isinstance(model.generation_config.eos_token_id, int):
        eos.add(model.generation_config.eos_token_id)
    elif model.generation_config.eos_token_id:
        eos.update(model.generation_config.eos_token_id)

    # Reuse exact cached test prompts (prompts_mk1_4848732_5_25_10.pt)
    p_args = argparse.Namespace(bytes=args.bytes, start=args.start, n=args.n, long_n=args.long_n)
    prompts, prompt_path = load_prompts(tok, p_args)
    print(f"Loaded {len(prompts)} test prompts from {prompt_path}", flush=True)

    arm = args.arms[0]
    mode, full_dense, is_lossless = _parse_arm(arm)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.tag}_{arm}.json"

    report = {
        "prompts": str(prompt_path),
        "arm": arm,
        "lossless": is_lossless,
        "dense_frac": args.dense_frac,
        "dense_heads": int(head_dense.sum()),
        "sink": args.sink,
        "window": args.window,
        "kv_bits": 4,
        "fp8": True,
        "gpu": torch.cuda.get_device_name(0),
        "model": model_metadata(),
        "depths": DEPTHS,
        "facts": [],
        "long": [],
    }

    jobs = [("facts", r) for r in prompts] + [("long", r) for r in prompts if "long_ids" in r]
    for test, row in jobs:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        ids = row["facts_ids" if test == "facts" else "long_ids"].long()[None].cuda()
        n = ids.shape[1]
        max_new = 4 * 32 + 32 + 512 if test == "facts" else args.long_max + 16
        t0 = time.perf_counter()

        dec, prefill_s = Exp32Decoder.from_prefill(
            model, ids, max_new, bits=4, head_dense=head_dense, sink=args.sink, window=args.window,
            drafter=drafter, shortlist_ids=shortlist)
        first = int(dec.token)
        t1 = time.perf_counter()
        if mode != "lossless_hier":
            dec.capture(mode)
        else:
            dec.capture("duo_tree16")
        capture_s = time.perf_counter() - t1

        chat = Exp32Chat(dec, tok, eos, mode=mode, full_dense=full_dense)
        if test == "facts":
            q1 = chat.answer(first, 32)
            res = {"needle": hit(tok.decode(q1, skip_special_tokens=True), row["answer"]),
                   "needle_output": tok.decode(q1, skip_special_tokens=True), "facts": []}
            last = q1[-1]
            for depth, question, answer in row["facts"]:
                a_ids = chat.ask(last, question, 32)
                text = tok.decode(a_ids, skip_special_tokens=True)
                res["facts"].append({"depth": depth, "question": question, "answer": answer,
                                     "output": text, "correct": hit(text, answer)})
                last = a_ids[-1]
        else:
            ids_out = chat.answer(first, args.long_max)
            textout = tok.decode(ids_out, skip_special_tokens=True)
            res = {"output": textout[-200:], "gen_tokens": len(ids_out),
                   "correct": final_number(textout) == row["answer"]}

        res.update(
            idx=row["idx"], tokens=n, prefill_s=round(prefill_s, 2), capture_s=round(capture_s, 2),
            peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
            decode=chat.stats, **_decode_summary(chat.stats),
        )
        report[test].append(res)
        report["elapsed_s"] = round(report.get("elapsed_s", 0.0) + time.perf_counter() - t0, 1)
        out_path.write_text(json.dumps(report, indent=1))

        if test == "facts":
            print(f"[facts {arm}] idx={row['idx']} needle={res['needle']} "
                  f"facts={sum(f['correct'] for f in res['facts'])}/4 "
                  f"decode={res['ms_per_token']:.2f}ms/tok tpv={res['tokens_per_verify']:.2f} "
                  f"prefill={prefill_s:.0f}s peak={res['peak_gb']:.1f}GB", flush=True)
        else:
            print(f"[long  {arm}] idx={row['idx']} correct={res['correct']} gen={res['gen_tokens']} "
                  f"decode={res['ms_per_token']:.2f}ms/tok tpv={res['tokens_per_verify']:.2f}", flush=True)
        del dec, chat

    f_rows, l_rows = report["facts"], report["long"]
    sf = _decode_summary([d for r in f_rows for d in r["decode"]])
    sl = _decode_summary([d for r in l_rows for d in r["decode"]])
    s_all = _decode_summary([d for r in f_rows + l_rows for d in r["decode"]])
    report["summary"] = {
        "needle": f"{sum(r['needle'] for r in f_rows)}/{len(f_rows)}",
        "facts": f"{sum(x['correct'] for r in f_rows for x in r['facts'])}/{4 * len(f_rows)}",
        "long": f"{sum(r['correct'] for r in l_rows)}/{len(l_rows)}",
        "decode_all": s_all,
        "decode_facts": sf,
        "decode_long": sl,
    }
    out_path.write_text(json.dumps(report, indent=1))
    print(f"\n== SUMMARY {arm} (lossless={is_lossless}, p={args.dense_frac}): "
          f"needle={report['summary']['needle']} facts={report['summary']['facts']} long={report['summary']['long']} | "
          f"all={s_all['ms_per_token']:.2f} ms/tok (facts={sf['ms_per_token']:.2f}, long={sl['ms_per_token']:.2f}, "
          f"tpv={s_all['tokens_per_verify']:.2f}) ==", flush=True)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["bench", "facts"])
    ap.add_argument("--gates", required=True, help="path to trained gates_nemotron.pt")
    ap.add_argument("--dense-frac", type=float, default=0.15625)
    ap.add_argument("--drafter", default=None, help="path to trained drafter_nemotron_fp8.pt")
    ap.add_argument("--no-shortlist", action="store_true")
    ap.add_argument("--sink", type=int, default=128)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--arms", nargs="+",
                    default=["dense_direct", "duo_direct", "duo_chain5", "duo_tree16", "lossless_tree16", "lossless_hier"])
    ap.add_argument("--bench-lens", type=int, nargs="+", default=[131072, 524288, 1048576])
    ap.add_argument("--bench-max-new", type=int, default=192)
    ap.add_argument("--bytes", type=int, default=4848732)
    ap.add_argument("--start", type=int, default=5)
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--long-n", type=int, default=10)
    ap.add_argument("--long-max", type=int, default=384)
    ap.add_argument("--out-dir", default="/scratch/dwjj/results/exp_32")
    ap.add_argument("--tag", default="exp32")
    a = ap.parse_args(argv)

    gates_ckpt = torch.load(a.gates, map_location="cpu")
    head_dense = make_head_dense_mask(gates_ckpt["alpha"], a.dense_frac)
    print(f"Loaded gates from {a.gates}: dense_frac={a.dense_frac} -> {int(head_dense.sum())}/{head_dense.numel()} heads",
          flush=True)

    drafter = shortlist = None
    if a.drafter:
        d_ckpt = torch.load(a.drafter, map_location="cpu")
        drafter = load_drafter_from_packed(d_ckpt, device="cuda", dtype=torch.bfloat16)
        if not a.no_shortlist and "shortlist_32k" in d_ckpt:
            shortlist = d_ckpt["shortlist_32k"]
        print(f"Loaded drafter from {a.drafter} (shortlist={len(shortlist) if shortlist is not None else 'full'})",
              flush=True)

    tok = load_tok(MODEL)
    model = load_model()
    install_fp8(model)
    rd.install(model, "vs", **ATTN)

    if a.mode == "bench":
        run_speed_bench(model, tok, head_dense, drafter, shortlist, a)
    else:
        run_facts_eval(model, tok, head_dense, drafter, shortlist, a)


if __name__ == "__main__":
    main()
