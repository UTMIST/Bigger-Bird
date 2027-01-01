"""Weight-only FP8 (E4M3) for the decoder's linear layers.

Each decoder layer's q/k/v/o and MLP projections keep their weights as FP8 with one scale per output row
(~7 GB of the 16 GB of Llama-8B weights are saved); activations stay BF16. The embedding table and lm_head
stay BF16.
  * one token (decode): `bigger_bird/kernels/fp8_gemv.py` reads the FP8 weights directly, so batch-1 decode, which reads
    every weight once per token, moves half the bytes through the linear layers;
  * more tokens (prefill, appended turns), `prefill="bf16"` (default): the weight is converted to BF16 for that
    call and multiplied with the usual BF16 GEMM, so prefill speed is about unchanged;
  * `prefill="w8a8"`: at `W8A8_MIN_ROWS` tokens or more, activations are quantized to FP8 per token (one absmax
    scale per row, bigger_bird/kernels/fused_ops.quant_rows_fp8) and multiplied on the FP8 tensor cores with
    `torch._scaled_mm` (row-wise scales, BF16 output): ~2x the BF16 GEMM throughput on Hopper. At batch 1 this was
    slower than the GEMV (quantizing one token costs more than it saves), so one-token decode keeps the GEMV.
    `fast_accum` uses Hopper's faster, lower-precision FP8 accumulation (off by default).
Lossy (every weight rounded to 3 mantissa bits; with w8a8 every activation too); check accuracy before use
(experiments/prefill/fp8_accuracy.py).

  from bigger_bird.runtime.fp8 import install_fp8
  install_fp8(model)                                   # weight-only
  install_fp8(model, prefill="w8a8")                   # FP8 prefill GEMMs
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from bigger_bird.kernels.fp8_gemv import fp8_dequant, fp8_gemv

FP8 = torch.float8_e4m3fn
W8A8_MIN_ROWS = 16
FP8_MAX = torch.finfo(FP8).max


def quantize_rows(x):
    """[m, k] -> (FP8 [m, k], FP32 scales [m, 1]) with each row scaled to the FP8 range."""
    scale = x.abs().amax(-1, keepdim=True).float().clamp(min=1e-12) / FP8_MAX
    return (x.float() / scale).clamp(-FP8_MAX, FP8_MAX).to(FP8), scale


class FP8Linear(nn.Module):
    def __init__(self, linear):
        super().__init__()
        q, s = quantize_rows(linear.weight.detach())                # one scale per output row
        self.register_buffer("weight_fp8", q)                        # [out, in]
        self.register_buffer("weight_scale", s.view(-1))             # [out] FP32
        self.bias = linear.bias
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.out_dtype = linear.weight.dtype
        self.prefill, self.fast_accum = "bf16", False

    def dequantized(self):
        if self.weight_fp8.is_cuda:
            return fp8_dequant(self.weight_fp8.view(torch.uint8), self.weight_scale, self.out_dtype)
        return (self.weight_fp8.float() * self.weight_scale[:, None]).to(self.out_dtype)

    def forward(self, x):
        if x.numel() == self.in_features and x.is_cuda:              # one token: FP8 GEMV
            y = fp8_gemv(x.reshape(-1), self.weight_fp8.view(torch.uint8), self.weight_scale)
            if self.bias is not None:
                y = y + self.bias
            return y.view(*x.shape[:-1], self.out_features)
        if self.prefill == "w8a8" and x.is_cuda and x.numel() >= W8A8_MIN_ROWS * self.in_features:
            from bigger_bird.kernels.fused_ops import quant_rows_fp8
            xq, sx = quant_rows_fp8(x.reshape(-1, self.in_features))
            y = torch._scaled_mm(xq, self.weight_fp8.t(), scale_a=sx, scale_b=self.weight_scale.view(1, -1),
                                 out_dtype=self.out_dtype, use_fast_accum=self.fast_accum)
            del xq, sx
            if self.bias is not None:
                y = y + self.bias
            return y.view(*x.shape[:-1], self.out_features)
        return F.linear(x, self.dequantized(), self.bias)


def set_fp8_mode(model, prefill="bf16", fast_accum=False):
    """Prefill path of every FP8Linear in the model: "bf16" (dequantize + BF16 GEMM) or "w8a8" (FP8 GEMM)."""
    if prefill not in ("bf16", "w8a8"):
        raise ValueError("prefill must be bf16 or w8a8")
    for m in model.modules():
        if isinstance(m, FP8Linear):
            m.prefill, m.fast_accum = prefill, fast_accum
    return model


def install_fp8(model, prefill="bf16", fast_accum=False):
    """Replace every decoder layer's nn.Linear (attention and MLP projections) with FP8Linear; idempotent.

    Projections are swapped on the original attention module (`_rd_base` under bigger_bird.attention.attention wrappers)
    and the wrapper is pointed at the same modules, so arms installed later reuse the FP8 projections."""
    for layer in model.model.layers:
        for parent in (getattr(layer.self_attn, "_rd_base", layer.self_attn), layer.mlp):
            for name, child in list(parent.named_children()):
                if isinstance(child, nn.Linear):
                    setattr(parent, name, FP8Linear(child))
        base = getattr(layer.self_attn, "_rd_base", None)
        if base is not None:
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                setattr(layer.self_attn, name, getattr(base, name))
    torch.cuda.empty_cache()
    return set_fp8_mode(model, prefill, fast_accum)
