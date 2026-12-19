"""INT4 weight-only quantization (W4A16, group size 128, asymmetric) for the self-drafter.

Format (`Int4Weight`), for a linear weight W [N, K] (out x in), K a multiple of 128:
  codes  uint8 [N, K / 2]   two 4-bit codes per byte. Inside each group of 128 input channels, byte i (0..63)
                            holds channel i in the low nibble and channel 64 + i in the high nibble, so one byte
                            tile of a group unpacks (fp16 magic-number trick, kernel.py) into two contiguous
                            64-channel halves with no shuffles.
  scale  fp16 [N, K / 128]  step of the group
  zero   fp16 [N, K / 128]  zero point in code units (an integer 0..15 for RTN)
  w ~= (code - zero) * scale.  4.25 bits per weight.

Quantizers (CPU or any device):
  rtn_quantize(w)                  round-to-nearest, min/max per group.
  rtn_quantize(w, clip=r)          per-group range shrunk by r (AWQ-style clipping, chosen by search_clip).
  awq_scales(...)                  activation-aware per-input-channel scales (AWQ, Lin et al. 2023): W' = W diag(s),
                                   x' = x / s, with s = mean|x|^alpha grid-searched to minimise the output error on
                                   calibration activations. The 1 / s is folded into the previous op (RMSNorm gamma
                                   for q/k/v and gate/up, up_proj rows for down_proj), so it is free at run time.
"""
from dataclasses import dataclass

import torch

GROUP = 128
HALF = GROUP // 2
QMAX = 15


@dataclass
class Int4Weight:
    codes: torch.Tensor        # uint8 [N, K/2]
    scale: torch.Tensor        # fp16 [N, K/128]
    zero: torch.Tensor         # fp16 [N, K/128]
    shape: tuple               # (N, K)

    def to(self, device):
        return Int4Weight(self.codes.to(device), self.scale.to(device), self.zero.to(device), self.shape)

    @property
    def nbytes(self):
        return self.codes.numel() + 2 * self.scale.numel() + 2 * self.zero.numel()

    def dequantize(self, dtype=torch.float16):
        return dequantize(self, dtype)


def pack(q):
    """int codes [N, K] (0..15) -> uint8 [N, K/2] in the group-half layout."""
    n, k = q.shape
    q = q.to(torch.uint8).view(n, k // GROUP, 2, HALF)
    return (q[:, :, 0] | (q[:, :, 1] << 4)).reshape(n, k // 2)


def unpack(codes):
    """uint8 [N, K/2] -> uint8 codes [N, K]."""
    n, kb = codes.shape
    c = codes.view(n, kb // HALF, HALF)
    return torch.stack([c & 15, c >> 4], 2).reshape(n, kb * 2)


def _groups(w):
    n, k = w.shape
    assert k % GROUP == 0, f"K={k} must be a multiple of {GROUP}"
    return w.float().view(n, k // GROUP, GROUP)


def rtn_params(w, clip=None):
    """Per-group (scale, zero) for min/max RTN; clip: None, a float, or a [N, K/128] tensor of range ratios."""
    g = _groups(w)
    mn, mx = g.amin(-1), g.amax(-1)
    if clip is not None:
        mn, mx = mn * clip, mx * clip
    scale = ((mx - mn) / QMAX).clamp(min=1e-8)
    zero = (-mn / scale).round().clamp(0, QMAX)
    return scale, zero


def quantize_with(w, scale, zero):
    g = _groups(w)
    q = (g / scale[..., None]).round() + zero[..., None]
    return q.clamp(0, QMAX).view(w.shape)


def rtn_quantize(w, clip=None):
    scale, zero = rtn_params(w, clip)
    scale = scale.half().float()                          # quantize with the stored (fp16) step
    q = quantize_with(w, scale, zero)
    return Int4Weight(pack(q), scale.half(), zero.half(), tuple(w.shape))


def dequantize(qw, dtype=torch.float16):
    n, k = qw.shape
    q = unpack(qw.codes).float().view(n, k // GROUP, GROUP)
    w = (q - qw.zero.float()[..., None]) * qw.scale.float()[..., None]
    return w.view(n, k).to(dtype)


def fake_quant(w, clip=None):
    """Quantize-dequantize in FP32 (same values as dequantize(rtn_quantize(w)) up to the fp16 scale rounding)."""
    scale, zero = rtn_params(w, clip)
    scale, zero = scale.half().float(), zero.half().float()
    g = _groups(w)
    q = ((g / scale[..., None]).round() + zero[..., None]).clamp(0, QMAX)
    return ((q - zero[..., None]) * scale[..., None]).view(w.shape)


# --------------------------------------------------------------------------------------------------------- AWQ
@torch.no_grad()
def awq_scales(weights, x, grid=20, max_tokens=None):
    """Per-input-channel scale s for linears sharing the input x [T, K] (AWQ auto_scale).

    weights: list of [N_i, K] tensors. Returns (s [K] fp32, best alpha, loss at alpha 0, best loss).
    Loss = sum_i ||x W_i^T - (x / s) Q(W_i diag(s))^T||^2."""
    if max_tokens is not None and x.shape[0] > max_tokens:
        x = x[torch.linspace(0, x.shape[0] - 1, max_tokens).long()]
    x = x.float()
    ref = [x @ w.float().t() for w in weights]
    xmean = x.abs().mean(0).clamp(min=1e-5)
    best = (None, None, float("inf"))
    base = None
    for i in range(grid):
        alpha = i / grid
        s = xmean.pow(alpha)
        s = s / (s.max() * s.min()).sqrt()
        loss = 0.0
        for w, r in zip(weights, ref):
            wq = fake_quant(w.float() * s[None, :]) / s[None, :]
            loss += (x @ wq.t() - r).pow(2).sum().item()
        if i == 0:
            base = loss
        if loss < best[2]:
            best = (s, alpha, loss)
    return best[0], best[1], base, best[2]


@torch.no_grad()
def search_clip(w, x, grid=10, min_ratio=0.5, max_tokens=256, chunk=1024):
    """Per-group clip ratio for w [N, K] minimising the group's output error on x [T, K] (AWQ auto_clip)."""
    if x.shape[0] > max_tokens:
        x = x[torch.linspace(0, x.shape[0] - 1, max_tokens).long()]
    n, k = w.shape
    ng = k // GROUP
    xg = x.float().view(-1, ng, GROUP)                                   # [T, G, 128]
    out = torch.ones(n, ng, device=w.device)
    for r0 in range(0, n, chunk):
        wg = _groups(w[r0:r0 + chunk])                                   # [n, G, 128]
        ref = torch.einsum("tgk,ngk->ngt", xg, wg)
        best = torch.full(wg.shape[:2], float("inf"), device=w.device)
        for i in range(grid):
            ratio = 1 - i * (1 - min_ratio) / grid
            wq = _groups(fake_quant(w[r0:r0 + chunk], clip=ratio))
            err = (torch.einsum("tgk,ngk->ngt", xg, wq) - ref).pow(2).sum(-1)
            better = err < best
            best = torch.where(better, err, best)
            out[r0:r0 + chunk] = torch.where(better, torch.full_like(best, ratio), out[r0:r0 + chunk])
    return out


def quantize(w, scale_in=None, clip=None):
    """Int4Weight of w diag(scale_in) (AWQ) with optional per-group clip ratios."""
    wf = w.float()
    if scale_in is not None:
        wf = wf * scale_in[None, :].float()
    return rtn_quantize(wf, clip)
