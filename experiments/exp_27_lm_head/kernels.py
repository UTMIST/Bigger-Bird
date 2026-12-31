"""Triton kernels for the certified lm_head shortlist (bound scan over an int4 copy + gather-rescore in BF16).

Same input as exp 22's `_head_argmax`: the residual stream X [N, K] (BF16) and the final RMSNorm weight G; the
normed hidden state is recomputed per program with the same `_rms` / `_normed` helpers, so h is bit-identical.
N > 1 is tree verification: every row of X gets its own threshold, shortlist and argmax.

  _scan     grid (N, V / BN): q~ = Q h from packed int4 codes and fp16 group scales, ||h|| upper bound,
            U = q~ + r and per-program max L = q~ - r (r = ||h|| coef + rounding inflation, see shortlist.py).
            Program (n, 0) also resets the n-th result key.
  _probe    grid (N,): exact logit of the row with the largest q~, minus the evaluation-order slack: a valid T
            that is ~2 r higher than max L (the int4 bound alone keeps most of the vocabulary on real data).
  _rescore  grid (N, V / BN2): T = max(max L over all programs, probe), keep rows with
            bf16(U) >= bf16(T); a program with no kept row exits after reading BN2 floats. Otherwise it reads only
            the kept BF16 rows (masked loads skip the others), computes bf16(W h) exactly like `_head_argmax`
            (same BN / BK / warps -> same per-row reduction), and folds (value, lowest index) into one int64 key
            with an atomic max.
  token = decode(key).

Packed layout: C[v, j] = (code[v, j] + 8) | (code[v, j + K/2] + 8) << 4, codes in -7..7 (int4, symmetric).
"""
import torch
import triton
import triton.language as tl

from experiments.exp_22_decode_speed.fused_kernels import _bf, _normed, _rms

INT32_MAX = 2147483647


@triton.jit
def _h(Xn, G, k0, r, BK: tl.constexpr, NORM: tl.constexpr):
    """h[k0:k0+BK] as FP32: RMSNorm of the residual (as _head_argmax), or X itself when NORM is False."""
    if NORM:
        return _normed(Xn, G, k0, r, BK)
    return tl.load(Xn + k0 + tl.arange(0, BK)).to(tl.float32)


def pack_int4(codes: torch.Tensor) -> torch.Tensor:
    v, k = codes.shape
    c = (codes.to(torch.int16) + 8).to(torch.uint8)
    return (c[:, :k // 2] | (c[:, k // 2:] << 4)).contiguous()


@triton.jit
def _scan(X, G, C, S, COEF, U, PL, PQ, PI, KEY, CNT, V, P, K: tl.constexpr, EPS: tl.constexpr, GS: tl.constexpr,
          BN: tl.constexpr, BKH: tl.constexpr, NORM: tl.constexpr):
    n = tl.program_id(0)
    pid = tl.program_id(1)
    Xn = X + n * K
    r = _rms(Xn, G, K, EPS, 512)
    rows = pid * BN + tl.arange(0, BN)
    ok = rows < V
    KH: tl.constexpr = K // 2
    NG: tl.constexpr = K // GS
    acc = tl.zeros((BN,), tl.float32)
    hsq = tl.zeros((BKH,), tl.float32)
    for k0 in range(0, KH, BKH):
        xl = _h(Xn, G, k0, r, BKH, NORM)
        xh = _h(Xn, G, KH + k0, r, BKH, NORM)
        hsq += xl * xl + xh * xh
        b = tl.load(C + rows[:, None].to(tl.int64) * KH + k0 + tl.arange(0, BKH)[None, :], ok[:, None], other=136)
        lo = ((b & 15).to(tl.int32) - 8).to(tl.float32)
        hi = ((b >> 4).to(tl.int32) - 8).to(tl.float32)
        if GS >= BKH:                                   # the chunk lies inside one group
            sl = tl.load(S + rows * NG + k0 // GS, ok, other=0).to(tl.float32)
            sh = tl.load(S + rows * NG + (KH + k0) // GS, ok, other=0).to(tl.float32)
            acc += tl.sum(lo * xl[None, :], 1) * sl + tl.sum(hi * xh[None, :], 1) * sh
        else:                                           # BKH // GS groups per chunk: per-group sums, then scales
            NGC: tl.constexpr = BKH // GS
            gs = tl.arange(0, NGC)
            sl = tl.load(S + rows[:, None] * NG + k0 // GS + gs[None, :], ok[:, None], other=0).to(tl.float32)
            sh = tl.load(S + rows[:, None] * NG + (KH + k0) // GS + gs[None, :], ok[:, None], other=0).to(tl.float32)
            pl_ = tl.sum(tl.reshape(lo * xl[None, :], (BN, NGC, GS)), 2)
            ph_ = tl.sum(tl.reshape(hi * xh[None, :], (BN, NGC, GS)), 2)
            acc += tl.sum(pl_ * sl + ph_ * sh, 1)
    hn = tl.sqrt(tl.sum(hsq, 0)) * (1 + 2.0 ** -10)
    coef = tl.load(COEF + rows, ok, other=0)
    rad = hn * coef * (1 + 2.0 ** -18) + tl.abs(acc) * 2.0 ** -20
    tl.store(U + n * V + rows, acc + rad, ok)
    tl.store(PL + n * P + pid, tl.max(tl.where(ok, acc - rad, -float("inf")), 0))
    qv = tl.where(ok, acc, -float("inf"))
    qm = tl.max(qv, 0)
    tl.store(PQ + n * P + pid, qm)
    tl.store(PI + n * P + pid, tl.min(tl.where(qv == qm, rows, 2147483647), 0))
    if pid == 0:
        tl.store(KEY + n, -9223372036854775807 - 1)
        tl.store(CNT + n, 0)


@triton.jit
def _probe(X, G, W, WG, PQ, PI, TX, P, K: tl.constexpr, EPS: tl.constexpr, BK: tl.constexpr, PB: tl.constexpr,
           NORM: tl.constexpr):
    """TX[n] = a lower bound on any FP32 evaluation of the logit of the row with the largest q~ (its probe):
    z' - WG_j ||h||, WG_j = 2 gamma ||W_j|| (two evaluation orders differ by at most that)."""
    n = tl.program_id(0)
    ps = tl.arange(0, PB)
    pq = tl.load(PQ + n * P + ps, ps < P, other=-float("inf"))
    m = tl.max(pq, 0)
    j = tl.min(tl.where(pq == m, tl.load(PI + n * P + ps, ps < P, other=2147483647), 2147483647), 0)
    Xn = X + n * K
    r = _rms(Xn, G, K, EPS, 512)
    acc = tl.zeros((BK,), tl.float32)
    hsq = tl.zeros((BK,), tl.float32)
    for k0 in range(0, K, BK):
        x = _h(Xn, G, k0, r, BK, NORM)
        acc += tl.load(W + j.to(tl.int64) * K + k0 + tl.arange(0, BK)).to(tl.float32) * x
        hsq += x * x
    hn = tl.sqrt(tl.sum(hsq, 0)) * (1 + 2.0 ** -10)
    z = tl.sum(acc, 0)
    tl.store(TX + n, z - tl.load(WG + j) * hn - tl.abs(z) * 2.0 ** -20)


@triton.jit
def _rescore(X, G, W, U, PL, TX, KEY, CNT, V, P, K: tl.constexpr, EPS: tl.constexpr, BN: tl.constexpr,
             BK: tl.constexpr, PB: tl.constexpr, NORM: tl.constexpr, PROBE: tl.constexpr):
    n = tl.program_id(0)
    pid = tl.program_id(1)
    ps = tl.arange(0, PB)
    t = tl.max(tl.load(PL + n * P + ps, ps < P, other=-float("inf")), 0)
    if PROBE:
        t = tl.maximum(t, tl.load(TX + n))
    rows = pid * BN + tl.arange(0, BN)
    ok = rows < V
    u = tl.load(U + n * V + rows, ok, other=-float("inf"))
    keep = ok & (_bf(u) >= _bf(t))
    nk = tl.sum(keep.to(tl.int32), 0)
    if nk > 0:
        tl.atomic_add(CNT + n, nk)
        Xn = X + n * K
        r = _rms(Xn, G, K, EPS, BK)
        acc = tl.zeros((BN,), tl.float32)
        for k0 in range(0, K, BK):
            x = _h(Xn, G, k0, r, BK, NORM)
            ks = k0 + tl.arange(0, BK)
            w = tl.load(W + rows[:, None].to(tl.int64) * K + ks[None, :], keep[:, None], other=0).to(tl.float32)
            acc += tl.sum(w * x[None, :], 1)
        y = tl.where(keep, _bf(acc), -float("inf"))
        m = tl.max(y, 0)
        i = tl.min(tl.where(y == m, rows, 2147483647), 0)
        bits = m.to(tl.int32, bitcast=True)
        o = tl.where(bits >= 0, bits, bits ^ 2147483647).to(tl.int64)
        key = (o << 32) | (2147483647 - i).to(tl.int64)
        tl.atomic_max(KEY + n, key)


class Shortlist:
    """Certified int4 shortlist head: holds the packed copy, launches scan + rescore, returns tokens."""
    scan_cfg = dict(BN=64, BKH=128, num_warps=4)
    rescore_cfg = dict(BN=32, BK=512, num_warps=4)      # = fused_kernels.Launch.head: same reduction per row

    def __init__(self, w: torch.Tensor, g: torch.Tensor, eps: float, qh=None, n_max: int = 1, group: int = 32,
                 norm: bool = True, probe: bool = True):
        """norm=False: x is already the lm_head input h (g unused). probe: threshold from the exact logit of the
        best-q row (a 3rd tiny kernel reading one BF16 row), which the loose int4 bound needs on real data."""
        self.norm, self.probe = norm, probe
        from experiments.exp_27_lm_head.shortlist import quantize
        self.w, self.g, self.eps = w, g, eps
        v, k = w.shape
        qh = qh or quantize(w, bits=4, group=group)
        bkh = self.scan_cfg["BKH"]
        assert qh.bits == 4 and (qh.group % bkh == 0 or bkh % qh.group == 0)
        self.c = pack_int4(qh.codes).to(w.device)
        self.s = qh.scales.to(w.device).contiguous()
        self.coef = qh.coef.to(w.device).contiguous()
        self.group = qh.group
        self.v, self.k = v, k
        self.p = triton.cdiv(v, self.scan_cfg["BN"])
        self.p2 = triton.cdiv(v, self.rescore_cfg["BN"])
        dev = w.device
        self.u = torch.empty(n_max, v, device=dev, dtype=torch.float32)
        self.pl = torch.empty(n_max, self.p, device=dev, dtype=torch.float32)
        self.pq = torch.empty(n_max, self.p, device=dev, dtype=torch.float32)
        self.pi = torch.empty(n_max, self.p, device=dev, dtype=torch.int32)
        self.tx = torch.empty(n_max, device=dev, dtype=torch.float32)
        from experiments.exp_27_lm_head.shortlist import gamma
        wn = torch.cat([w[j:j + 16384].double().norm(dim=-1) for j in range(0, v, 16384)])
        self.wg = (2 * gamma(k + 4) * wn * (1 + 1e-6)).float().contiguous()
        self.key = torch.empty(n_max, device=dev, dtype=torch.int64)
        self.cnt = torch.empty(n_max, device=dev, dtype=torch.int32)

    def bytes_scan(self):
        return self.c.numel() + self.s.numel() * 2 + self.coef.numel() * 4

    def launch(self, x: torch.Tensor):
        """x: [N, K] residual stream (BF16). Writes self.key[:N] and self.cnt[:N]."""
        n = x.shape[0]
        a, b = self.scan_cfg, self.rescore_cfg
        pb = triton.next_power_of_2(self.p)
        _scan[(n, self.p)](x, self.g, self.c, self.s, self.coef, self.u, self.pl, self.pq, self.pi, self.key, self.cnt,
                           self.v, self.p, self.k, self.eps, self.group, a["BN"], a["BKH"], self.norm,
                           num_warps=a["num_warps"])
        if self.probe:
            _probe[(n,)](x, self.g, self.w, self.wg, self.pq, self.pi, self.tx, self.p, self.k, self.eps, 1024, pb,
                         self.norm, num_warps=8)
        _rescore[(n, self.p2)](x, self.g, self.w, self.u, self.pl, self.tx, self.key, self.cnt, self.v, self.p, self.k,
                               self.eps, b["BN"], b["BK"], pb, self.norm, self.probe, num_warps=b["num_warps"])

    def tokens(self, n: int = 1) -> torch.Tensor:
        return INT32_MAX - (self.key[:n] & 0xFFFFFFFF)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        self.launch(x)
        return self.tokens(x.shape[0])


def full_argmax(x: torch.Tensor, g: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """Reference: exp 22's fused head (`_head_argmax` + global lowest-index max), one row at a time."""
    from experiments.exp_22_decode_speed.fused_kernels import Launch, head_argmax
    p = triton.cdiv(w.shape[0], Launch.head["BN"])
    pv = torch.empty(p, device=x.device, dtype=torch.float32)
    pi = torch.empty(p, device=x.device, dtype=torch.int32)
    out = []
    for row in x:
        head_argmax(row.contiguous(), g, w, pv, pi, eps=eps)
        m = pv.max()
        out.append(pi[pv == m].min().long())
    return torch.stack(out)
