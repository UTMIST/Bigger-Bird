"""Exp 31: the target is identical across processes. Two fresh Python processes (sharing an EMPTY Triton cache, so
the first one autotunes) decode the same prompt and must give bit-identical plain tokens, bit-identical target
LM-head logits, and the same autotune choice for the target's BF16 LM head (`_fused_lin_kernel`). BK sets the
reduction order and is pinned in fused_rows (never tuned); autotune_pin makes the second process load the first one's
choice of the rest (BN / warps / stages)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def _worker():
    import hashlib
    from transformers import LlamaConfig, LlamaForCausalLM
    from experiments.exp_31_fast_spec import fused_rows
    from experiments.exp_31_fast_spec.autotune_pin import chosen
    from experiments.exp_31_fast_spec.fast_spec import FastSpecDecoder
    from bigger_bird.runtime.fp8 import install_fp8
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=4096, hidden_size=1024, intermediate_size=2048, num_hidden_layers=2,
                      num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=8192, rms_norm_eps=1e-5)
    m = LlamaForCausalLM(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    install_fp8(m)
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(0, 4096, (1, 3000), generator=g).cuda()
    with torch.inference_mode():
        dec, _ = FastSpecDecoder.from_prefill(m, ids, 64, gammas=(7,), k_ws=2, sink=128, window=128, backend="triton")
        toks, _ = dec.generate(48, gamma=0, graph=False)
        xn = torch.randn(1, 1024, generator=torch.Generator().manual_seed(2)).to("cuda", torch.bfloat16)
        logits = dec._lin(xn, dec.w_lm, dec.s_lm)
        torch.cuda.synchronize()
    sha = hashlib.sha256(logits.float().cpu().numpy().tobytes()).hexdigest()
    lm = {str(k): v for k, v in chosen(fused_rows._fused_lin_kernel).items()}
    print("RESULT " + json.dumps({"tokens": toks, "lm_logits": sha, "lm_configs": lm, "w_lm_bf16": dec.s_lm is None}))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_reduction_tile_is_pinned_cuda():
    from experiments.exp_31_fast_spec import fused_rows
    assert {c.kwargs["BK"] for c in fused_rows._fused_lin_kernel.configs} == {256}
    assert {c.kwargs["BK"] for c in fused_rows._fused_gate_up_silu_kernel.configs} == {128}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_two_processes_give_a_bit_identical_target_cuda(tmp_path):
    env = {**os.environ, "TRITON_CACHE_DIR": str(tmp_path / "triton"), "PYTHONPATH": str(ROOT),
           "BB_AUTOTUNE_PIN": "1"}
    out = []
    for _ in range(2):
        r = subprocess.run([sys.executable, __file__, "--worker"], env=env, cwd=ROOT, capture_output=True, text=True,
                           timeout=900)
        assert r.returncode == 0, r.stderr[-3000:]
        line = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")][-1]
        out.append(json.loads(line[len("RESULT "):]))
    a, b = out
    assert a["w_lm_bf16"] and a["lm_configs"], a                        # the BF16 LM head went through autotune
    assert a["lm_configs"] == b["lm_configs"]
    assert {c["BK"] for c in a["lm_configs"].values()} == {256}, a["lm_configs"]
    assert a["lm_logits"] == b["lm_logits"] and a["tokens"] == b["tokens"]
    assert list((tmp_path / "triton").rglob("*.autotune.json")), "autotune choices were not cached on disk"


if __name__ == "__main__" and "--worker" in sys.argv:
    _worker()
