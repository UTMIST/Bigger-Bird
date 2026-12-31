"""Certified exact shortlist for the greedy argmax of a BF16 lm_head (reference implementation, CPU or GPU).

The decode step reads the whole lm_head (128256 x 4096 BF16 = 1.05 GB) to take one argmax. Here a 4-bit (or 8-bit)
copy is scanned instead, each row's logit is bounded, and only the rows that could still be the argmax are read
in BF16 and rescored. The result is the argmax of the full BF16 logits, not an approximation.

Bound. Row i of the BF16 head is W_i, its quantized copy Q_i (codes x FP16 group scales), h the BF16 hidden state.
Exact (real-number) logits: z_i = W_i . h, q_i = Q_i . h. Cauchy-Schwarz:

    |z_i - q_i| = |(W_i - Q_i) . h| <= ||W_i - Q_i|| * ||h||.

Floating point: any FP32 evaluation of a K-term dot product (any summation order, rounded products, FMA or not)
is within gamma * sum_k |a_k b_k| <= gamma * ||a|| * ||b|| of the exact value, gamma = n u / (1 - n u)
(Higham, Accuracy and Stability, Thm 3.1, Lemma 3.4). So with the computed q~_i and any computed z~_i,

    |z~_i - q~_i| <= ||h|| * c_i,      c_i = ||W_i - Q_i|| + gamma * (||W_i|| + ||Q_i||),

stored per row, rounded up. `u` defaults to 2^-22, 4x FP32's 2^-24, so tensor-core accumulation that keeps
fewer guard bits is still covered. The radius r_i = ||h|| c_i is inflated once more for the FP32 operations that
form it and the bounds L_i = q~_i - r_i <= z~_i <= U_i = q~_i + r_i.

Selection. Let rbf be round-to-nearest-even to BF16 (monotone non-decreasing). The reference argmax is the lowest
index among argmax_i rbf(z~_i) (fused_kernels._head_argmax, torch.argmax). Keep row i iff

    rbf(U_i) >= rbf(T),     T = max_j L_j.

Claim: every row attaining M = max_i rbf(z~_i) is kept, so rescoring the kept rows and taking the lowest index
among their maxima reproduces the full argmax exactly, ties included.
Proof: for any j, M >= rbf(z~_j) >= rbf(L_j), so M >= rbf(T). If rbf(z~_i) = M then rbf(U_i) >= rbf(z~_i) = M >=
rbf(T): kept. Kept rows' rescored values are <= M and the winners are all present, so the lowest-index maximum
over kept rows is the lowest-index maximum over all rows. []

The same argument with T_k = k-th largest L_j certifies the top-k set (every true top-k row has U_i >= z~_i >= T_k).

The rescore must evaluate z~_i exactly as the reference does (same arithmetic per row); the kept set itself is
valid for every FP32 evaluation order, so a different reference kernel can only differ by its own
order-dependent rounding of the kept rows, never by a pruned row.

Tree verification: h is [N, K]; T, U and the kept set are per row of h (`certified_argmax` handles any N).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch

U_DEFAULT = 2.0 ** -22


def gamma(n: int, u: float = U_DEFAULT) -> float:
    return n * u / (1 - n * u)


def rbf(x: torch.Tensor) -> torch.Tensor:
    """Round FP32 to BF16 (nearest even), back as FP32."""
    return x.float().to(torch.bfloat16).float()


def _round_up_f32(x64: torch.Tensor) -> torch.Tensor:
    """FP64 -> FP32, rounded towards +inf (for non-negative x)."""
    x32 = x64.float()
    low = x32.double() < x64
    return torch.where(low, torch.nextafter(x32, torch.full_like(x32, float("inf"))), x32)


@dataclass
class QuantHead:
    """Group-quantized copy of an lm_head plus the per-row bound coefficient.

    codes  int8 [V, K] (int4: -7..7, int8: -127..127)
    scales fp16 [V, K // group]  (code * scale is exact in FP32)
    coef   fp32 [V]  c_i = ||W_i - Q_i|| + gamma (||W_i|| + ||Q_i||), rounded up
    gcoef  fp32 [V, K // group] per-group ||W_ig - Q_ig|| (rounded up), for the blockwise bound (optional)
    """
    codes: torch.Tensor
    scales: torch.Tensor
    coef: torch.Tensor
    bits: int
    group: int
    u: float
    gcoef: Optional[torch.Tensor] = None
    gslack: Optional[torch.Tensor] = None   # gamma (||W_i|| + ||Q_i||), fp32 [V]

    @property
    def shape(self):
        return self.codes.shape

    def dequant(self) -> torch.Tensor:
        """Exact FP32 values of Q (code * fp16 scale)."""
        v, k = self.codes.shape
        s = self.scales.float().repeat_interleave(self.group, dim=1)
        return self.codes.float() * s

    def bytes_scan(self) -> int:
        """Bytes the bound scan reads: packed codes + scales + coef."""
        v, k = self.codes.shape
        return v * k * self.bits // 8 + self.scales.numel() * 2 + self.coef.numel() * 4


def quantize(w: torch.Tensor, bits: int = 4, group: int = 128, u: float = U_DEFAULT, chunk: int = 8192,
             with_groups: bool = False) -> QuantHead:
    """Symmetric absmax group quantization of a [V, K] BF16 head and its certified per-row error bound."""
    v, k = w.shape
    assert k % group == 0
    qmax = 2 ** (bits - 1) - 1
    codes = torch.empty(v, k, dtype=torch.int8, device=w.device)
    scales = torch.empty(v, k // group, dtype=torch.float16, device=w.device)
    coef = torch.empty(v, dtype=torch.float32, device=w.device)
    gcoef = torch.empty(v, k // group, dtype=torch.float32, device=w.device) if with_groups else None
    gslack = torch.empty(v, dtype=torch.float32, device=w.device) if with_groups else None
    g = gamma(k + 4, u)
    for a in range(0, v, chunk):
        wf = w[a:a + chunk].double()
        wg = wf.view(-1, k // group, group)
        s = (wg.abs().amax(-1) / qmax).clamp_min(2.0 ** -24).half()      # fp16 scale
        sd = s.double().clamp_min(2.0 ** -24)
        c = torch.round(wg / sd[..., None]).clamp(-qmax, qmax)
        q = c * s.double()[..., None]                                     # exact
        codes[a:a + chunk] = c.view(-1, k).to(torch.int8)
        scales[a:a + chunk] = s
        d = (wg - q)
        err = d.pow(2).sum((-1, -2)).sqrt()
        slack = g * (wf.norm(dim=-1) + q.view(-1, k).norm(dim=-1))
        coef[a:a + chunk] = _round_up_f32((err + slack) * (1 + 1e-12))
        if with_groups:
            gcoef[a:a + chunk] = _round_up_f32(d.pow(2).sum(-1).sqrt() * (1 + 1e-12))
            gslack[a:a + chunk] = _round_up_f32(slack * (1 + 1e-12))
    return QuantHead(codes, scales, coef, bits, group, u, gcoef, gslack)


def hnorm_up(h: torch.Tensor) -> torch.Tensor:
    """Upper bound on ||h|| per row: FP32 sum of K squares is within gamma_K ~ K 2^-24 (2.4e-4 at K = 4096)
    relative, so 2^-10 (~1e-3) covers it with margin."""
    return h.float().norm(dim=-1) * (1 + 2.0 ** -10)


def bounds(qh: QuantHead, h: torch.Tensor, blockwise: bool = False):
    """(q, r): computed quantized logits [N, V] and certified radii [N, V] for h [N, K]."""
    h = h.float()
    q = h @ qh.dequant().T                     # any FP32 evaluation is covered by the gamma term in coef
    if blockwise:
        hg = h.view(h.shape[0], -1, qh.group).norm(dim=-1) * (1 + 2.0 ** -10)       # [N, G]
        r = hg @ qh.gcoef.T + hnorm_up(h)[:, None] * qh.gslack[None]
    else:
        r = hnorm_up(h)[:, None] * qh.coef[None]
    r = r * (1 + 2.0 ** -18) + q.abs() * 2.0 ** -20                           # rounding of r and of q +- r
    return q, r


def shortlist(q: torch.Tensor, r: torch.Tensor, k: int = 1, t_extra: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Boolean keep mask [N, V]: rbf(U) >= rbf(T_k), T_k = k-th largest lower bound per row.

    t_extra [N, 1] (k = 1 only): the exactly rescored logit of any row(s) ("probe"). Any rescored z~_j satisfies
    rbf(z~_j) <= M, so T = max(max L, t_extra) keeps the proof intact and is far higher than max L when the bound
    is loose (it replaces q_best - r_best by z_best)."""
    lo = q - r
    t = lo.topk(k, dim=-1).values[:, -1:] if k > 1 else lo.amax(-1, keepdim=True)
    if t_extra is not None:
        assert k == 1
        t = torch.maximum(t, t_extra)
    return rbf(q + r) >= rbf(t)


def argmax_lowest(z: torch.Tensor) -> torch.Tensor:
    """Lowest index of the maximum per row (torch.argmax's tie rule, made explicit)."""
    m = z.amax(-1, keepdim=True)
    idx = torch.arange(z.shape[-1], device=z.device).expand_as(z)
    return torch.where(z == m, idx, z.shape[-1]).amin(-1)


def full_argmax(w: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """Reference: lowest index of max rbf(FP32 W h) per row of h."""
    return argmax_lowest(rbf(h.float() @ w.float().T))


def certified_argmax(w: torch.Tensor, qh: QuantHead, h: torch.Tensor, blockwise: bool = False,
                     logit_fn: Optional[Callable[[int, torch.Tensor], torch.Tensor]] = None, probe: int = 0):
    """Argmax of the BF16 head per row of h [N, K], reading BF16 rows only for the shortlist.

    logit_fn(n, rows) -> FP32 logits of h[n] for those rows (default: FP32 matmul of the gathered rows).
    probe > 0: first rescore the `probe` rows with the largest q~ and use their best value as a threshold.
    Returns (tokens [N], kept counts [N]).
    """
    if h.dim() == 1:
        h = h[None]
    q, r = bounds(qh, h, blockwise)
    fn = logit_fn or (lambda n, rows: w[rows].float() @ h[n].float())
    t_extra = None
    if probe:
        top = q.topk(probe, dim=-1).indices
        t_extra = torch.stack([rbf(fn(n, top[n])).max() for n in range(h.shape[0])])[:, None]
    keep = shortlist(q, r, t_extra=t_extra)
    out = torch.empty(h.shape[0], dtype=torch.long, device=h.device)
    for n in range(h.shape[0]):
        rows = keep[n].nonzero().squeeze(1)               # ascending: lowest index first
        z = fn(n, rows)
        out[n] = rows[argmax_lowest(rbf(z)[None])[0]]
    return out, keep.sum(-1)


def plane2(w: torch.Tensor, qh: QuantHead, bits: int = 4, chunk: int = 8192) -> QuantHead:
    """Second residual plane Q2 = quant(W - Q1), read only for rows that survive the first plane.

    Its coef bounds |z~ - (q~1 + q~2)| / ||h||: ||W - Q1 - Q2|| + gamma (||W|| + ||Q1|| + ||Q2||), so the stage-2
    bounds are L = q~1 + q~2 - r, U = q~1 + q~2 + r with r = ||h|| coef2 (+ the same rounding inflation).
    """
    v, k = w.shape
    g = gamma(k + 4, qh.u)
    parts, coefs = [], []
    for a in range(0, v, chunk):
        wf = w[a:a + chunk].double()
        q1 = qh.codes[a:a + chunk].double() * qh.scales[a:a + chunk].double().repeat_interleave(qh.group, 1)
        q2 = quantize(wf - q1, bits=bits, group=qh.group, u=qh.u, chunk=chunk)
        d2 = q2.dequant().double()
        err = (wf - q1 - d2).norm(dim=-1)
        slack = g * (wf.norm(dim=-1) + q1.norm(dim=-1) + d2.norm(dim=-1))
        parts.append(q2)
        coefs.append(_round_up_f32((err + slack) * (1 + 1e-12)))
    return QuantHead(torch.cat([p.codes for p in parts]), torch.cat([p.scales for p in parts]), torch.cat(coefs),
                     bits, qh.group, qh.u)
