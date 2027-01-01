"""Hierarchical 2-bit / 4-bit TurboKV cache: 4-bit codes whose top 2 bits are a 2-bit quantizer (bit planes).

The 4-bit TurboKV quantizer (bigger_bird/attention/turbo_kv.py) rotates x by a random orthogonal R, keeps |y| (FP16) and
quantizes each coordinate of z = y / |y| * sqrt(d) (~N(0, 1)) with a 16-level codebook c4 whose levels are sorted, so
code = bucketize(z, edges4) is monotone in z. Any monotone scalar quantizer is *embedded*: grouping 4 consecutive
cells gives a 4-cell partition whose index is code >> 2. So the top 2 bits of every 4-bit code ARE a 2-bit
quantizer of z; only its reconstruction levels are a design choice.

Evenly spaced levels (TurboKV default), c4[i] = s * (i - 7.5), edges s * (i - 7) for i = 1..15:
  hi = code >> 2 = clamp(floor(z / s + 8) >> 2, 0, 3) = clamp(floor(z / (4 s) + 2), 0, 3),
i.e. an evenly spaced 2-bit quantizer with step 4 s and edges {-4 s, 0, 4 s}. The mean of a group's 4 levels is
s * (4 hi + 1.5 - 7.5) = 4 s * (hi - 1.5): midpoint reconstruction, step 4 s, offset 1.5. That is not the MSE-best
reconstruction for these cells (the outer cell is a Gaussian tail); the conditional means (centroids) are
+-0.577 / +-1.804 instead of +-0.67 / +-2.01 at s = 0.335. Fitting one step to them (`recon="affine"`, offset 1.5
kept) gives step 1.186 instead of 1.34 and almost all of the centroid gain (MSE 0.1413 vs 0.1409 centroid,
0.1557 midpoint; the standalone best evenly spaced 2-bit quantizer is 0.1188). The kernel only needs (step, 1.5).

Lloyd-Max 4-bit is embedded too (its top 2 bits split at +-1.100 vs the 2-bit Lloyd-Max +-0.982), with nested
2-bit MSE 0.1212 (affine step 1.053) vs 0.1175 standalone: nearly free, but its 4-bit decode is not evenly spaced.
`residual(a, b)` is a middle family: c4 = a * (hi - 1.5) + b * (lo - 1.5) (evenly spaced iff a = 4 b, nested iff
b < a / 3), which decodes per plane with two affine maps (see `codebook_tradeoff`).

Planes. A coordinate's code splits into hi = code >> 2 and lo = code & 3, stored as two separate 2-bit planes of d / 4
bytes each per vector. Byte i of a plane holds coordinates i, i + d/4, i + d/2, i + 3d/4 in bits 0-1, 2-3, 4-5, 6-7,
so a kernel scores the 4 quarters with 4 dots and never interleaves (the same trick as TurboKV's two halves). A
2-bit reader touches the hi plane + norm: 34 of 66 bytes per vector at d = 128.

Views (dequantized, in the rotated space, as attention uses them):
  bits 4      c4[code]
  bits 3      code >> 1: 8 groups of 2 levels (hi plane + top bit of lo)
  bits 2      hi plane (code >> 2)
  bits 2.5    3 bits for the first d/2 rotated coordinates, 2 for the rest (all coordinates are alike after rotation)
Coarse views reconstruct with `recon` = "affine" (one step, symmetric offset; kernel friendly), "centroid"
(conditional means under N(0, 1)), "mid" (mean of the group's levels), or "unbiased" (affine scaled by
1 / E[z z_hat], so a fixed query's logit q . k_hat regresses on q . k with slope 1; MSE-optimal reconstructions shrink
every logit by E[z z_hat] = 1 - MSE, i.e. 14% at 2 bits, which flattens attention). All but "centroid" are one step
per view, so the kernel's STEP absorbs the choice (it can differ for K and V).
"""
import math

import torch

from experiments.exp_24_landmark_sparse.quant import _turbo_kv

_GRID = torch.linspace(-8, 8, 400001, dtype=torch.float64)
_W = torch.exp(-_GRID * _GRID / 2)
_W = _W / _W.sum()


def _sym(c):
    return (c - c.flip(0)) / 2


def gaussian_mse(levels, edges):
    """E[(z - Q(z))^2] for z ~ N(0, 1), cells by `edges`, reconstruction `levels`."""
    q = levels.double()[torch.bucketize(_GRID, edges.double().contiguous())]
    return float((_W * (_GRID - q) ** 2).sum())


class NestedCodebook:
    """16 sorted levels and the reconstructions of their coarse views (groups of 2^(4 - bits) consecutive codes)."""

    def __init__(self, kind="uniform", a=None, b=None):
        tk = _turbo_kv()
        if kind == "uniform":
            c4 = _sym(tk.uniform_gaussian(4).double())
            s = float(c4[1] - c4[0])
            self.a, self.b = 4 * s, s
        elif kind == "lloyd":
            c4 = _sym(tk.lloyd_max_gaussian(4).double())
            self.a = self.b = None
        elif kind == "residual":
            if not b < a / 3:
                raise ValueError("residual codebook is nested only for b < a / 3")
            k = torch.arange(4, dtype=torch.float64) - 1.5
            c4 = (a * k[:, None] + b * k[None, :]).flatten()
            self.a, self.b = float(a), float(b)
        else:
            raise ValueError(kind)
        if not bool((c4[1:] > c4[:-1]).all()):
            raise ValueError("levels must be increasing")
        self.kind, self.c4 = kind, c4
        self.edges4 = (c4[1:] + c4[:-1]) / 2
        cell = torch.bucketize(_GRID, self.edges4)
        mass = torch.zeros(16, dtype=torch.float64).index_add_(0, cell, _W)
        first = torch.zeros(16, dtype=torch.float64).index_add_(0, cell, _W * _GRID)
        self.levels = {4: {"centroid": c4, "mid": c4, "affine": c4, "unbiased": c4 / float((c4 * first).sum())}}
        self.step = {}
        for bits in (1, 2, 3):
            g = 2 ** (4 - bits)                                      # codes per coarse cell
            n = 2 ** bits
            p, m = mass.view(n, g).sum(1), first.view(n, g).sum(1)
            cen = _sym(m / p)
            k = torch.arange(n, dtype=torch.float64) - (n - 1) / 2
            step = float((p * cen * k).sum() / (p * k * k).sum())   # least-squares fit of step * k to the centroids
            self.step[bits] = step
            self.levels[bits] = {"centroid": cen, "mid": _sym(c4.view(n, g).mean(1)), "affine": step * k,
                                 "unbiased": step * k / float((step * k * m).sum())}
        if self.a is not None:
            self.step[4] = self.b                                   # 4-bit value = a (hi - 1.5) + b (lo - 1.5)

    def coarse_edges(self, bits):
        g = 2 ** (4 - bits)
        return self.edges4[g - 1::g]

    def mse(self, bits, recon="affine"):
        """Gaussian MSE of a view (bits 1..4) with the given reconstruction."""
        return gaussian_mse(self.levels[bits][recon], self.coarse_edges(bits) if bits < 4 else self.edges4)


def codebook_tradeoff(a_grid=None, b_grid=None):
    """Pareto front of (4-bit MSE, nested 2-bit affine MSE) over the residual family c4 = a (hi-1.5) + b (lo-1.5)."""
    a_grid = torch.arange(0.95, 1.41, 0.01) if a_grid is None else a_grid
    b_grid = torch.arange(0.25, 0.46, 0.005) if b_grid is None else b_grid
    pts = []
    for a in a_grid.tolist():
        for b in b_grid.tolist():
            if b >= a / 3:
                continue
            cb = NestedCodebook("residual", a, b)
            pts.append((cb.mse(4), cb.mse(2), a, b, cb.step[2]))
    pts.sort()
    front, best = [], float("inf")
    for p in pts:
        if p[1] < best:
            front.append(p)
            best = p[1]
    return front


# ---- plane packing ----------------------------------------------------------------------------------------------

def pack2(x):
    """uint8 [..., d] values 0..3 -> [..., d/4]; byte i = x[i] | x[i+d/4] << 2 | x[i+d/2] << 4 | x[i+3d/4] << 6."""
    d = x.shape[-1]
    if d % 4:
        raise ValueError("d must be a multiple of 4")
    x = x.to(torch.uint8)
    q = d // 4
    return x[..., :q] | (x[..., q:2 * q] << 2) | (x[..., 2 * q:3 * q] << 4) | (x[..., 3 * q:] << 6)


def unpack2(p):
    return torch.cat([(p >> s) & 3 for s in (0, 2, 4, 6)], -1)


def split_planes(codes):
    """4-bit codes uint8 [..., d] -> (hi plane, lo plane), each packed uint8 [..., d/4]."""
    return pack2(codes >> 2), pack2(codes & 3)


def merge_planes(hi, lo):
    return (unpack2(hi) << 2) | unpack2(lo)


def from_turbo(packed):
    """bigger_bird.attention.turbo_kv packed nibbles [..., d/2] (low nibble i, high nibble i + d/2) -> codes [..., d]."""
    return torch.cat([packed & 15, packed >> 4], -1)


def view_codes(codes, bits):
    """Codes of a coarse view: bits in {2, 3, 4} -> code >> (4 - bits)."""
    return codes >> (4 - bits)


# ---- quantizer ---------------------------------------------------------------------------------------------------

class BitplaneQuantizer:
    """TurboKV's rotation and norm (same seed -> same rotation as bigger_bird.attention.turbo_kv) with a nested codebook."""

    def __init__(self, d, seed=0, codebook=None, device="cpu"):
        tq = _turbo_kv().TurboQuantizer(d, 4, device, seed=seed, uniform=True)
        self.rot, self.d = tq.rot, d
        self.cb = codebook or NestedCodebook("uniform")
        self.edges = self.cb.edges4.float().to(device)

    def encode(self, x):
        """[..., d] -> (codes uint8 [..., d] in 0..15, FP16 norms [...])."""
        y = x.float() @ self.rot
        norm = y.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        codes = torch.bucketize(y / norm * math.sqrt(self.d), self.edges).to(torch.uint8)
        return codes, norm[..., 0].half()

    def encode_planes(self, x):
        codes, norm = self.encode(x)
        hi, lo = split_planes(codes)
        return hi, lo, norm

    def values(self, codes, bits, recon="affine"):
        """Unit-variance reconstruction of each coordinate (before the norm) for a view."""
        if bits == 2.5:
            h = self.d // 2
            return torch.cat([self.values(codes[..., :h], 3, recon), self.values(codes[..., h:], 2, recon)], -1)
        lv = self.cb.levels[int(bits)][recon].float().to(codes.device)
        return lv[view_codes(codes, int(bits)).long()]

    def rotated(self, codes, norm, bits=4, recon="affine"):
        """-> y_hat [..., d] fp32 in the rotated space (attention with q R equals attention with q over x_hat)."""
        return self.values(codes, bits, recon) * (norm.float()[..., None] / math.sqrt(self.d))

    def decode(self, codes, norm, bits=4, recon="affine"):
        return self.rotated(codes, norm, bits, recon) @ self.rot.T


def bytes_per_vector(d, bits):
    """Codes + FP16 norm read for one K or V vector."""
    return d * bits / 8 + 2
