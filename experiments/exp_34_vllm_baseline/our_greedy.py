"""Exp 34: our own plain greedy decode on the same requests as the vLLM baselines (bb venv).

The exp 32 decoder with every KV head dense (dense_direct): FP8 weights, 4-bit TurboKV cache, prefix kernels, CUDA
graphs, stop at EOS. This is the model's own greedy decode on our stack; exp 31 uses the same plain step. Output is
one JSON record per request in run_vllm.py's format (output_ids, tpot, ...), so compare.py can compute ms/token and
the token agreement with every vLLM arm.

  python -m experiments.exp_34_vllm_baseline.our_greedy --inputs requests_131072_1024.jsonl --output ours.jsonl
"""
import argparse
import gc
import json
import time
from pathlib import Path

import torch


@torch.inference_mode()
def main(argv=None):
    from experiments.exp_21_kascade.common import load_model
    from experiments.exp_32_trained_sparse.bench_and_eval import ATTN
    from experiments.exp_32_trained_sparse.decoder import Exp32Decoder
    from experiments.exp_32_trained_sparse.facts_multi import eos_ids
    from experiments.exp_21_kascade.common import MODEL, load_tok
    from bigger_bird.attention import attention as rd
    from bigger_bird.runtime.fp8 import install_fp8

    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--linear", default="exp31", choices=["exp31", "splitk"])
    a = ap.parse_args(argv)
    rows = [json.loads(x) for x in a.inputs.open() if x.strip()]
    tok = load_tok(MODEL)
    model = load_model()
    install_fp8(model)
    rd.install(model, "vs", **ATTN)
    eos = eos_ids(tok, model)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w") as f:
        for i, row in enumerate(rows):
            gc.collect()
            torch.cuda.empty_cache()
            ids = torch.tensor(row["input_ids"], dtype=torch.long, device="cuda")[None]
            n = row["max_new_tokens"]
            dense = torch.ones(model.config.num_hidden_layers, model.config.num_key_value_heads, dtype=torch.int32)
            t0 = time.perf_counter()
            dec, prefill_s = Exp32Decoder.from_prefill(model, ids, n + 64, bits=4, head_dense=dense, attn="prefix",
                                                       linear=a.linear)
            first = int(dec.token)
            dec.capture("dense_direct")
            toks, info = dec.generate(n - 1, eos, mode="dense_direct", graph=True)
            out = [first] + toks
            if first in eos:
                out = [first]
            r = dict(id=row["id"], task=row.get("task"), prompt_tokens=len(row["input_ids"]), max_new_tokens=n,
                     output_ids=out,
                     output_tokens=len(out), ttft=prefill_s, tpot=info["seconds"] / max(len(toks), 1),
                     tau=None, rounds=0, accepted=0, system="exp32 dense_direct (4-bit KV, FP8, " + a.linear + ")")
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"[{i + 1}/{len(rows)}] {row['id']} prompt={len(row['input_ids'])} tokens={len(out)} "
                  f"prefill={prefill_s:.1f}s tpot={r['tpot'] * 1e3:.2f}ms total={time.perf_counter() - t0:.0f}s",
                  flush=True)
            del dec


if __name__ == "__main__":
    main()
