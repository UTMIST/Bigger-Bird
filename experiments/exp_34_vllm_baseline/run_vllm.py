"""Exp 34: batch-1 greedy decode speed of vLLM (AR, EAGLE-3, DFlash, DFlash + FOLD) on our model and H100.

Adapted from FOLD's scripts/run.py (github.com/NuyoahNasuS/FOLD, Apache-2.0): same engine setup (batch 1, chunked
prefill of 8192 tokens, CUDA graphs, greedy, stop at the target's EOS), same per-request TPOT (decode time after the
first output token / (tokens - 1)) and tau (1 + accepted / verify rounds). Added here: FP8 weights
(--quantization fp8), FP8 KV cache (--kv-cache-dtype fp8), the EAGLE-3 method, and a summary line.

Runs in the vllm venv (/scratch/dwjj/venvs/vllm: vllm 0.28.0 + fold), never in the bb venv.

  python run_vllm.py --target $M --max-model-len 140000 --inputs requests_131072_256.jsonl --output ar.jsonl
  python run_vllm.py ... --drafter $DFLASH --method dflash --num-speculative-tokens 9 \
      --draft-max-position 140000 --fold-window 2048 --output fold.jsonl
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

SPEC_COUNTERS = ("num_drafts", "num_draft_tokens", "num_accepted_tokens")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--target", required=True)
    p.add_argument("--drafter")
    p.add_argument("--method", choices=["dflash", "dspark", "eagle3"], default="dflash")
    p.add_argument("--num-speculative-tokens", type=int)
    p.add_argument("--max-model-len", type=int, required=True)
    p.add_argument("--quantization", default=None, help="e.g. fp8 (dynamic per-channel FP8 weights)")
    p.add_argument("--kv-cache-dtype", default="auto", help="auto (BF16) or fp8")
    p.add_argument("--stop-token-ids", type=int, nargs="+")
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--draft-max-position", type=int, default=0)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--warmup-tokens", type=int, default=64)
    p.add_argument("--warmup-runs", type=int, default=2)
    p.add_argument("--v2-runner", action="store_true", help="VLLM_USE_V2_MODEL_RUNNER=1 (FOLD needs it)")
    g = p.add_argument_group("FOLD (enabled by --fold-window)")
    g.add_argument("--fold-window", type=int, default=0)
    g.add_argument("--fold-alpha", type=float, default=2.0)
    g.add_argument("--fold-mode", choices=["fold", "window", "rerope"], default="fold")
    g.add_argument("--fold-sliding-layers", choices=["window", "fold"], default="window")
    g.add_argument("--fold-local-splits", type=int, default=16)
    args = p.parse_args()
    if args.drafter and not args.num_speculative_tokens:
        p.error("--num-speculative-tokens is required with --drafter")
    if args.fold_window and not args.drafter:
        p.error("FOLD needs a drafter")
    return args


def setup_environment(args):
    """Before vLLM is imported: worker processes inherit FOLD_CONFIG."""
    if args.v2_runner or args.fold_window or args.method in ("dflash", "dspark") and args.drafter:
        os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MAX_JOBS", "4")
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    os.environ.pop("FOLD_CONFIG", None)
    if args.fold_window:
        os.environ["FOLD_CONFIG"] = json.dumps(dict(window=args.fold_window, alpha=args.fold_alpha,
                                                    mode=args.fold_mode, sliding_layers=args.fold_sliding_layers,
                                                    local_splits=args.fold_local_splits))


def engine_args(args):
    from vllm.engine.arg_utils import EngineArgs
    kw = dict(model=args.target, tokenizer=args.target, dtype="bfloat16", tensor_parallel_size=1,
              max_num_seqs=1, max_model_len=args.max_model_len, max_num_batched_tokens=8192,
              enable_chunked_prefill=True, enable_prefix_caching=False,
              gpu_memory_utilization=args.gpu_memory_utilization, seed=0, skip_tokenizer_init=True,
              generation_config="vllm", disable_log_stats=False, async_scheduling=False,
              kv_cache_dtype=args.kv_cache_dtype)
    if args.quantization:
        kw["quantization"] = args.quantization
    sizes = {1, 2, 4, 8, 16}
    if args.drafter:
        n = args.num_speculative_tokens
        spec = dict(method=args.method, model=args.drafter, num_speculative_tokens=n, draft_tensor_parallel_size=1)
        if args.method in ("dflash", "dspark"):
            spec.update(parallel_drafting=True, enable_adaptive_verification=False)
            sizes.add(n + 1)
        else:
            sizes.add(n + 1)
        kw["speculative_config"] = spec
    kw["compilation_config"] = dict(cudagraph_capture_sizes=sorted(sizes))
    if args.drafter and args.draft_max_position:
        from fold.rope_cache import DraftRopeCache
        kw["hf_overrides"] = DraftRopeCache(args.draft_max_position)
    return EngineArgs(**kw)


def default_stop_token_ids(target):
    from transformers import GenerationConfig
    eos = GenerationConfig.from_pretrained(target).eos_token_id
    return [eos] if isinstance(eos, int) else list(eos)


def spec_counters(engine):
    values = dict.fromkeys(SPEC_COUNTERS, 0)
    for metric in engine.get_metrics():
        for name in SPEC_COUNTERS:
            if metric.name == "vllm:spec_decode_" + name:
                values[name] += int(metric.value)
    return values


def run_request(engine, request_id, input_ids, max_new_tokens, stop_token_ids):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    params = SamplingParams(temperature=0.0, top_p=1.0, top_k=-1, max_tokens=max_new_tokens,
                            stop_token_ids=stop_token_ids, ignore_eos=False, detokenize=False,
                            output_kind=RequestOutputKind.CUMULATIVE)
    before = spec_counters(engine)
    start = time.perf_counter()
    engine.add_request(request_id, {"prompt_token_ids": input_ids}, params)
    first = final = result = None
    while engine.has_unfinished_requests():
        outputs = engine.step()
        now = time.perf_counter()
        for out in outputs:
            if out.outputs[0].token_ids and first is None:
                first = now
            if out.finished:
                final, result = now, out
    after = spec_counters(engine)
    ids = list(result.outputs[0].token_ids)
    delta = {k: after[k] - before[k] for k in SPEC_COUNTERS}
    rounds = delta["num_drafts"]
    return dict(output_ids=ids, output_tokens=len(ids), finish_reason=result.outputs[0].finish_reason,
                ttft=first - start, tpot=(final - first) / (len(ids) - 1) if len(ids) > 1 else None,
                tau=1 + delta["num_accepted_tokens"] / rounds if rounds else None,
                rounds=rounds, accepted=delta["num_accepted_tokens"])


def main():
    args = parse_args()
    setup_environment(args)
    rows = [json.loads(line) for line in args.inputs.open() if line.strip()]
    if not args.stop_token_ids:
        args.stop_token_ids = default_stop_token_ids(args.target)
    from vllm.v1.engine.llm_engine import LLMEngine
    import torch
    engine = LLMEngine.from_engine_args(engine_args(args))
    recs = []
    try:
        for i in range(args.warmup_runs):
            run_request(engine, f"warmup-{i}", rows[0]["input_ids"][:args.warmup_tokens], 16, args.stop_token_ids)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w") as f:
            for i, row in enumerate(rows):
                r = run_request(engine, f"request-{i}", row["input_ids"], row["max_new_tokens"], args.stop_token_ids)
                r = dict(id=row["id"], task=row.get("task"), prompt_tokens=len(row["input_ids"]),
                         max_new_tokens=row["max_new_tokens"],
                         peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1) if torch.cuda.is_available()
                         else None, **r)
                recs.append(r)
                f.write(json.dumps(r) + "\n")
                f.flush()
                tau = "-" if r["tau"] is None else f"{r['tau']:.2f}"
                print(f"[{i + 1}/{len(rows)}] {row['id']} prompt={len(row['input_ids'])} tokens={r['output_tokens']} "
                      f"ttft={r['ttft']:.1f}s tpot={(r['tpot'] or 0) * 1e3:.2f}ms tau={tau}", flush=True)
    finally:
        engine.engine_core.shutdown()
    dec = [(r["tpot"] * (r["output_tokens"] - 1), r["output_tokens"] - 1) for r in recs if r["tpot"]]
    rounds = sum(r["rounds"] for r in recs)
    tau = (1 + sum(r["accepted"] for r in recs) / rounds) if rounds else None
    print(f"SUMMARY {args.output.name}: {len(recs)} requests, token-weighted ms/token "
          f"{1e3 * sum(s for s, _ in dec) / max(sum(n for _, n in dec), 1):.3f}, tau {tau}", flush=True)


if __name__ == "__main__":
    main()
