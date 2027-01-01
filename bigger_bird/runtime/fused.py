"""Install the fused Triton kernels (bigger_bird/kernels/fused_ops.py) into a Llama model: RMSNorm, RoPE and SiLU * up.

Same math as HF in BF16 (equal outputs up to rare 1-ulp differences from RMSNorm's summation order), so this is a
speed change only. At ~127K tokens these ops took 1.26 s of a 5.73 s v8 prefill (experiments/prefill/prefill_profile.py).

  from bigger_bird.runtime.fused import install_fused
  install_fused(model)                     # before install_chunked_mlp (which then leaves the fused norms whole)

  * norms:  every decoder layer's input / post-attention RMSNorm and the final norm. The fused norm has no FP32
            temporaries, so sequence-chunking it (bigger_bird/runtime/mlp_chunk.py) is no longer needed;
  * mlp:    LlamaMLP forward as gate_proj, up_proj, then silu(gate) * up in place in gate's buffer, then down_proj
            (one [n, 14336] tensor fewer than HF). Works under install_chunked_mlp, which chunks this forward;
  * rope:   bigger_bird.attention.attention.rope_inplace (RDAttention's prefill and decode RoPE) becomes one in-place kernel.
CUDA BF16/FP16 only; other tensors fall back to the original forwards.
"""
import types

import torch

from bigger_bird.kernels.fused_ops import rmsnorm, rope_, silu_mul_
from bigger_bird.attention import attention as rd

_rope_ref = rd.rope_inplace


def _fusable(x):
    return x.is_cuda and x.dtype in (torch.bfloat16, torch.float16)


def fused_rope_inplace(x, cos, sin, chunk=None):
    if _fusable(x) and x.shape[0] == 1 and x.stride(-1) == 1 and cos.dtype == x.dtype:
        return rope_(x, cos, sin)
    return _rope_ref(x, cos, sin) if chunk is None else _rope_ref(x, cos, sin, chunk)


def _norm_forward(self, x):
    if _fusable(x) and self.weight.dtype == x.dtype:
        return rmsnorm(x, self.weight, self.variance_epsilon)
    return self._ref_forward(x)


def _mlp_forward(self, x):
    if not _fusable(x):
        return self._ref_forward(x)
    g = self.gate_proj(x)
    u = self.up_proj(x)
    silu_mul_(g, u)
    del u
    return self.down_proj(g)


def _patch(module, fn):
    if getattr(module, "_fused", False):
        return
    if hasattr(module, "_unchunked_forward"):
        raise RuntimeError("install_fused must run before install_chunked_mlp")
    module._ref_forward = module.forward
    module.forward = types.MethodType(fn, module)
    module._fused = True


def install_fused(model, norms=True, mlp=True, rope=True):
    """Patch the model in place; idempotent. Run before install_chunked_mlp / install_inplace_residual."""
    for layer in model.model.layers:
        if norms:
            _patch(layer.input_layernorm, _norm_forward)
            _patch(layer.post_attention_layernorm, _norm_forward)
        if mlp:
            _patch(layer.mlp, _mlp_forward)
    if norms:
        _patch(model.model.norm, _norm_forward)
    if rope:
        rd.rope_inplace = fused_rope_inplace
    return model


FP8_MODES = ("none", "weight", "w8a8", "w8a8_fast")


def apply_speed_options(model, fused=False, fp8="none"):
    """CLI helper: FP8 linears (`fp8`: none, weight = weight-only, w8a8 = FP8 prefill GEMMs, w8a8_fast = with fast
    accumulation) and the fused kernels. Call right after the model and attention arm are built."""
    if fp8 not in FP8_MODES:
        raise ValueError(f"fp8 must be one of {FP8_MODES}")
    if fp8 != "none":
        from bigger_bird.runtime.fp8 import install_fp8
        install_fp8(model, prefill="bf16" if fp8 == "weight" else "w8a8", fast_accum=fp8 == "w8a8_fast")
    if fused:
        install_fused(model)
    return model
