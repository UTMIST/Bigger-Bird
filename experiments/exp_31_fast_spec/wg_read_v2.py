"""Exp 31 `wg_read_v2`: software-pipelined single-pass wgmma verify read of the 4-bit TurboKV cache (T <= 16).

Drop-in for `wg_read.wg_causal_decode` (same signature, PATHS layout, split plan and raw TurboKV K / V layout: no
write-path change). Two builds, chosen at import time by env WG_V2_FAST:

  * WG_V2_FAST=0 (default, "exact"): every row's arithmetic is `wg_read`'s, op for op, so outputs and LSE are
    bit-identical to `wg_read` (tests assert it, incl. tree / harvest / PATHS) and row invariance carries over.
  * WG_V2_FAST=1: FA4-style softmax. No per-tile exact max: p = ex2(fma(s, scale, -m_running)) with a per-row
    overflow check (any row whose tile partial sum exceeds 256, or is inf / NaN, recomputes that tile with its
    exact max); V norm folded into the V tile at unpack. Row invariant and well inside the reference tolerance,
    but NOT bit-identical to `wg_read` (|d| ~ 2e-6 at 1M), so it needs a facts gate before it replaces `wg_read`.

  * WG_V2_KT=1 (experimental, off by default): the keys-on-M "kt" read (see _KT_SRC) for plain causal calls only.
    Not row-invariant; exact-build-level error; fastest at T <= 4 (1M T = 1: 424 us), slower than FAST at T = 16.
  * WG_V2_WG3=1 (experimental, off by default; checked before WG_V2_KT): the "wg3" read (see _W3_SRC) for plain causal
    and PATHS calls: Q / P in SMEM, bulk-copy (TMA engine) K / V rings, <= 168 registers, 3 CTAs / SM. Same KV layout.
    Not row-invariant; exact-build-level error; ~25-31% slower than FAST (1M T = 16: 943 vs 721 us). Closed.

Schedule (one 128-thread warpgroup per (split, KV head), 64 rows x 64 keys per step, 255 regs, 2 CTAs / SM; FA3-style
intra-warpgroup overlap). `wg_read` serialised S wgmma -> wait -> softmax -> O wgmma -> barrier. Here, step j:

    rescale O (skipped when no row's max grew) | issue S_{j+1} = Q K_{j+1}^T | issue O += P_j V_j
    | unpack K_{j+2}, V_{j+1} -> SMEM (ALU work under both GEMMs) | wait S | softmax_{j+1} (under O_j) | wait O
    | pack P_{j+1} | fence + one barrier

  * 2 K + 2 V FP16 tiles (64 KB) + norms; K codes are register-prefetched four steps ahead, V codes three. Code
    loads are unpredicated (an invalid key reads slot 0; its S is masked, its p and norm are 0); norm loads are
    predicated PTX loads into the prefetch registers (a C `ok ? load : 0` put a DRAM-latency wait on a MOV).
  * P / O / S registers are only written while no wgmma that reads them is in flight, and each GEMM is its own
    fenced stage, so ptxas emits no wgmma serialisation (C7513 / C7515 / C7519).
  * Warps whose 16 rows are all padding (row / G >= T) skip the softmax (P = 0): exact for every real row.

Measured on H100 (synthetic 1M, hk = 8, T = 16): `wg_read` ~750 us, exact build ~780 us, FAST ~675-695 us; at T = 1
exact ~650 us, FAST ~605 us. Issue-bound: ~530-610 instructions per warp per step at 2 warps / scheduler (issue ~47%).
Results, ablations, and why Neon's operand-swap port was 2-3x slower are in HANDOFF.md, "wg_read_v2". Neon's code is
archived at /scratch/dwjj/wgv2dev/archive/neon_wg_read_v2.py.
"""
import math
import os

import torch

TPAD = 16
ROWS = 64            # query rows per KV head (TPAD * G with G = 4)
BN = 64              # keys per pipeline step
HBLK = 128           # harvest block (same as fast_read.BS / wg_read.HBLK)
CTAS_PER_SM = 2
WAVES = int(os.environ.get("WG_V2_WAVES", 2))   # 2 = wg_read's split plan (needed for bit-identity with wg_read)


def _wgmma(n, tnsp_b):
    """inline-asm string for wgmma.mma_async m64n{n}k16 f32 += f16 (A registers) x f16 (B SMEM descriptor)."""
    nd = n // 2
    d = ",".join(f"%{i}" for i in range(nd))
    a = ",".join(f"%{nd + i}" for i in range(4))
    return (f'"{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nd + 5}, 0;\\n'
            f'wgmma.mma_async.sync.aligned.m64n{n}k16.f32.f16.f16 {{{d}}}, {{{a}}}, %{nd + 4}, p, 1, 1, {tnsp_b};\\n}}\\n"')


def _wg_fn(name, n, tnsp_b):
    nd = n // 2
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
    return f"""
__device__ __forceinline__ void {name}(float (&d)[{nd}], const uint32_t (&a)[4], uint64_t desc, int acc) {{
  asm volatile({_wgmma(n, tnsp_b)}
      : {outs}
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}}
"""


_CUDA_SRC = r"""
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>

#ifndef WG2_ONLY_PLAIN
#define WG2_ONLY_PLAIN 0   // dev builds: compile only the plain (no tree / harvest / paths) kernel
#endif
#ifndef WG2_LAZY
#define WG2_LAZY 0         // 1: FA4-style lazy rescale (threshold 8 in log2 units). Changes the arithmetic.
#endif
#ifndef WG2_FAST
#define WG2_FAST 0         // 1: no per-tile exact max (stale running max + per-row overflow check), p = ex2(fma(s, k, -m)),
                           //    V norm folded into the V tile at unpack. Changes the arithmetic (needs a facts gate).
#endif
#ifndef WG2_WS
#define WG2_WS 0           // 1: warp-specialized CTA (2 warpgroups): WG0 = S + softmax (P -> SMEM), WG1 = O + all K / V
                           //    loads and unpack. Same per-row arithmetic as the 1-warpgroup build (exact or FAST).
                           // 2: as 1 with one S accumulator in WG0 (S_{j+1} issued after softmax_j; frees 32 registers)
#endif
#ifndef WG2_WS_REG_S
#define WG2_WS_REG_S 136   // setmaxnreg of the softmax warpgroup (WS); the two must sum to 256 (2 CTAs / SM)
#endif
#ifndef WG2_WS_REG_O
#define WG2_WS_REG_O 120
#endif
#ifndef WG2_MAINADDR
#define WG2_MAINADDR 1     // PATHS: main-tile K / V prefetch addressed without the path remap (0 = the generic remap;
#endif                     // same slots either way, so bit-identical; 0 only for the identity test)
#ifndef WG2_ROWSKIP
#define WG2_ROWSKIP 1      // skip the softmax of warps whose 16 rows are all padding (exact for real rows)
#endif
namespace {

constexpr int D = 128, ROWS = 64, BN = 64, NTHR = 128, HBLK = 128;
constexpr int TILE = BN * D * 2;           // 16 KB FP16 tile: [2 atoms][BN keys][64 dims], 128 B rows, 128B swizzle
constexpr int NB = 2;                      // V tiles
constexpr int NKB = WG2_WS ? 3 : 2;        // K tiles (WS: S_{j+1} reads K_{j+1} while K_{j+2} is unpacked)
constexpr int NWG = WG2_WS ? 2 : 1;        // warpgroups per CTA
constexpr int VOFF = NKB * TILE;           // V tiles follow the K tiles
constexpr int PT = ROWS * BN * 2;          // (WS) 8 KB FP16 P tile [64 rows][64 keys], 128 B rows, 128B swizzle
constexpr int POFF = VOFF + NB * TILE;
constexpr int SN_OFF = POFF + (WG2_WS ? 2 * PT : 0);   // per-K-buffer key scale / value norm: [NKB][2][BN] float
constexpr int AL_OFF = SN_OFF + NKB * 2 * BN * 4;      // (WS) O rescale factors [2][ROWS] float
constexpr int SMEM = AL_OFF + (WG2_WS ? 2 * ROWS * 4 : 0) + 1024;

__device__ __forceinline__ uint32_t lopm(uint32_t x) {          // (x & 0x00F000F0) | 0x64006400 -> 1024 + 16 c
  uint32_t r; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(x), "n"(0x00F000F0), "n"(0x64006400)); return r;
}
__device__ __forceinline__ uint32_t cfix(uint32_t h) {          // (1024 + 16 c) / 16 - 71.5 = c - 7.5 (exact)
  uint32_t r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(h), "r"(0x2C002C00u), "r"(0xD478D478u)); return r;
}
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ uint32_t pack(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&h);
}
// Code loads are unpredicated (an invalid key reads slot 0; see loadk). The norm load is predicated and writes the
// prefetch register directly (zero when !ok): a plain `ok ? load : 0` compiles to a load into temporaries plus a
// predicated MOV into the slot register, and that MOV waits for the load (the whole DRAM latency) right where the
// prefetch was issued.
__device__ __forceinline__ uint4 ldg_nc(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ void ldg_pred_u16(unsigned short& r, const void* p, bool ok) {
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %2, 0;\nmov.b16 %0, 0;\n@q ld.global.nc.u16 %0, [%1];\n}"
               : "=h"(r) : "l"(p), "r"(static_cast<int>(ok)));
}
__device__ __forceinline__ void sts128(uint32_t addr, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void stsm4(uint32_t addr, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
               :: "r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
template <int N> __device__ __forceinline__ void reg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N)); }
template <int N> __device__ __forceinline__ void reg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N)); }
template <int N> __device__ __forceinline__ void reg_set() {     // from the launch allocation (128) to N
  if constexpr (N > 128) reg_inc<N>(); else if constexpr (N < 128) reg_dec<N>();
}
__device__ __forceinline__ void freg(float& r) { asm volatile("" : "+f"(r) :: "memory"); }

// GMMA SMEM matrix descriptor, 128B swizzle (tiles 1024-B aligned).
__device__ __forceinline__ uint64_t gdesc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  uint64_t d = static_cast<uint64_t>((saddr & 0x3FFFF) >> 4);
  d |= static_cast<uint64_t>((lbo >> 4) & 0x3FFF) << 16;
  d |= static_cast<uint64_t>((sbo >> 4) & 0x3FFF) << 32;
  d |= static_cast<uint64_t>(1) << 62;
  return d;
}

@@WGMMA_FNS@@

// Unpack one thread's 32 code bytes (8 words) of one key into FP16 (c - 7.5) chunks of a [2 atoms][BN][64] tile:
// low nibbles of bytes b..b+7 -> atom 0 chunk b/8, high nibbles -> atom 1 chunk b/8; within a chunk the dims are
// ordered (0,2,1,3,4,6,5,7) (the involution folded into the query / output rotations). Same as wg_read.
__device__ __forceinline__ void unpack_store(uint32_t tile, const uint32_t (&addr)[4], const uint4 (&c)[2]) {
  const uint32_t w[8] = {c[0].x, c[0].y, c[0].z, c[0].w, c[1].x, c[1].y, c[1].z, c[1].w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t x0 = w[2 * i], x1 = w[2 * i + 1];
    uint4 lo, hi;
    lo.x = cfix(lopm(x0 << 4)); lo.y = cfix(lopm(x0 >> 4)); lo.z = cfix(lopm(x1 << 4)); lo.w = cfix(lopm(x1 >> 4));
    hi.x = cfix(lopm(x0));      hi.y = cfix(lopm(x0 >> 8)); hi.z = cfix(lopm(x1));      hi.w = cfix(lopm(x1 >> 8));
    sts128(tile + addr[i], lo);
    sts128(tile + addr[i] + BN * 128, hi);
  }
}

// As unpack_store, times a per-key fp16 scale (half2 {n, n}): (c - 7.5) exact, then one fp16 rounding of the product.
__device__ __forceinline__ void unpack_store_scaled(uint32_t tile, const uint32_t (&addr)[4], const uint4 (&c)[2],
                                                    uint32_t n2) {
  const uint32_t w[8] = {c[0].x, c[0].y, c[0].z, c[0].w, c[1].x, c[1].y, c[1].z, c[1].w};
  auto sc = [&](uint32_t h) { uint32_t r; asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(h), "r"(n2)); return r; };
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t x0 = w[2 * i], x1 = w[2 * i + 1];
    uint4 lo, hi;
    lo.x = sc(cfix(lopm(x0 << 4))); lo.y = sc(cfix(lopm(x0 >> 4))); lo.z = sc(cfix(lopm(x1 << 4))); lo.w = sc(cfix(lopm(x1 >> 4)));
    hi.x = sc(cfix(lopm(x0)));      hi.y = sc(cfix(lopm(x0 >> 8))); hi.z = sc(cfix(lopm(x1)));      hi.w = sc(cfix(lopm(x1 >> 8)));
    sts128(tile + addr[i], lo);
    sts128(tile + addr[i] + BN * 128, hi);
  }
}

template <bool B> struct BoolC { static constexpr bool value = B; };
template <int I> struct IntC { static constexpr int value = I; };

// PATHS (tree verify with the committed-path key layout; TREE must be false). PI (int32):
//   [0] npath, [1 + node] own path, [17 + node] depth, [33 + path] path length, [49 + 16 path + depth] node index.
// Node i's K / V sit at slot L0 + i. Tiles entirely below L0 run once for all rows. Each boundary tile (any key
// >= L0) runs once per path p (a "virtual iteration"), with position L0 + j holding node pnode[p][j]; rows owned by
// p see positions < L0 + depth + 1, all other rows are fully masked (an exact no-op). Same as wg_read.
template <bool TREE, bool HARVEST, bool PATHS>
__global__ void __launch_bounds__(NTHR * NWG, 2)
wg2_kernel(const __half* __restrict__ Q, const uint8_t* __restrict__ KC, const __half* __restrict__ KN,
           const uint8_t* __restrict__ VC, const __half* __restrict__ VN, const int64_t* __restrict__ ANC,
           const int* __restrict__ PI,
           float* __restrict__ PM, float* __restrict__ PL, float* __restrict__ PO,
           float* __restrict__ BMAX, const int64_t* __restrict__ LP,
           int64_t skc0, int64_t skn0, int64_t svc0, int64_t svn0, int64_t sbmax_t, int64_t sbmax_kv, int nblk_cap,
           int T, int split_len, int NS, int G, float kscale, float vscale) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t sraw = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  float* sN = reinterpret_cast<float*>(smem_raw + (sbase - sraw) + SN_OFF);
  float* sAl = reinterpret_cast<float*>(smem_raw + (sbase - sraw) + AL_OFF);

  const int split = blockIdx.x, kv = blockIdx.y;
  const int tid = threadIdx.x & (NTHR - 1), w = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  // warpgroup role (WS: 0 = S / softmax, 1 = O / loads / unpack), provably warp-uniform
  const int role = WG2_WS ? __shfl_sync(0xffffffffu, static_cast<int>(threadIdx.x) / NTHR, 0) : 0;
  const int L0 = static_cast<int>(LP[0]);
  const int N = L0 + T;
  const int j0 = split * split_len;
  const int j1 = min(j0 + split_len, N);
  const int nst = j1 > j0 ? (j1 - j0 + BN - 1) / BN : 0;

  const int r0 = 16 * w + g, r1 = r0 + 8;
  const int t0 = r0 / G, t1 = r1 / G;
  const int lim0 = L0 + t0, lim1 = L0 + t1;
  // warp-uniform: does this warp own any real row?
  const bool wact = !WG2_ROWSKIP || (16 * w) / G < T;
  uint64_t anc0 = 0, anc1 = 0;
  if constexpr (TREE) {
    anc0 = t0 < T ? static_cast<uint64_t>(ANC[t0]) : 0ULL;
    anc1 = t1 < T ? static_cast<uint64_t>(ANC[t1]) : 0ULL;
  }
  int itb = nst, nv = nst;
  if constexpr (PATHS) {
    itb = min(nst, L0 >= j0 ? (L0 - j0) / BN : 0);      // first tile holding a key >= L0
    nv = itb + (nst - itb) * __ldg(PI);                  // virtual iterations
  }
  auto vmap = [&](int v, int& it, int& p) {
    if (!PATHS || v < itb) { it = v; p = -1; }
    else { const int np = __ldg(PI), w2 = v - itb; it = itb + w2 / np; p = w2 - (w2 / np) * np; }
  };

  // Q A-fragments (8 k-steps of 16 dims)
  uint32_t qa[8][4];
  if (role == 0) {
    const __half* qb = Q + static_cast<int64_t>(kv) * ROWS * D;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      qa[s][0] = *reinterpret_cast<const uint32_t*>(qb + r0 * D + 16 * s + 2 * q);
      qa[s][1] = *reinterpret_cast<const uint32_t*>(qb + r1 * D + 16 * s + 2 * q);
      qa[s][2] = *reinterpret_cast<const uint32_t*>(qb + r0 * D + 16 * s + 8 + 2 * q);
      qa[s][3] = *reinterpret_cast<const uint32_t*>(qb + r1 * D + 16 * s + 8 + 2 * q);
    }
  }

  float o[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) o[i] = 0.f;
#if WG2_WS
  float sb[WG2_WS == 2 ? 1 : 2][32];  // (WS) S accumulators of blocks j (softmax) and j + 1 (in flight)
#else
  float s[32];                       // S accumulator; after the softmax it holds p * vnorm (FP32) until packed
#endif
#if WG2_FAST && !WG2_WS
  uint32_t pa[2][4][4];              // P (FP16 A fragments) of block vi in pa[vi & 1] (written while O_{vi-1} runs)
#elif WG2_FAST
  uint32_t pa[1][4][4];              // (WS) P of block j, stored to SMEM right away
#else
  uint32_t pa[4][4];                 // P (FP16 A fragments) of the softmax'ed block, packed when no wgmma is pending
#endif
  float m0 = -1.0e20f, m1 = -1.0e20f, l0 = 0.f, l1 = 0.f;
  float a0 = 1.f, a1 = 1.f;          // pending O rescale of the softmax'ed block
  float hm0 = -1.0e20f, hm1 = -1.0e20f;

  // global -> register prefetch (thread = key `un`, 32-byte half `uh`). K codes (+ the key's K norm for uh == 0,
  // V norm for uh == 1, raw fp16 bits) run two virtual iterations ahead of the S wgmma, V codes one; two register
  // slots each (block b in slot b & 1).
  const int un = tid >> 1, uh = tid & 1;
  const uint8_t* kcb = KC + kv * skc0 + 32 * uh;
  const uint8_t* vcb = VC + kv * svc0 + 32 * uh;
  const unsigned short* nbu = reinterpret_cast<const unsigned short*>(uh ? VN + kv * svn0 : KN + kv * skn0);
  uint4 rk[2][2], rv[2][2];
  unsigned short rn[2], rvn[2];      // rvn: FAST only (V norm loaded with the V codes by both halves)
  const unsigned short* vnb = reinterpret_cast<const unsigned short*>(VN + kv * svn0);
  // cache slot of this thread's key in virtual iteration vi. am (compile-time): the caller guarantees vi < itb (a
  // main tile, keys < L0), so the slot is the key itself: the PATHS remap (vmap's divide, PI loads) is skipped. Same
  // slot and predicate as the generic path for such tiles (so the loads, and the result, are bit-identical).
  auto slot_of = [&](auto am, int vi, int& sl) -> bool {
    if constexpr (decltype(am)::value) {
      sl = j0 + vi * BN + un;
      return vi < nv && sl < j1;
    }
    int it, p;
    vmap(vi, it, p);
    const int key = j0 + it * BN + un;
    sl = key;
    if constexpr (PATHS) {
      if (p >= 0 && key >= L0) {
        const int rel = key - L0;
        sl = rel < PI[33 + p] ? L0 + PI[49 + 16 * p + rel] : -1;
      }
    }
    return vi < nv && key < j1 && sl >= 0;
  };
  auto loadk_a = [&](auto am, int vi, uint4 (&k)[2], unsigned short& nn) {
    int sl;
    const bool ok = slot_of(am, vi, sl);
    // codes of an invalid key are read from slot 0 (finite garbage; its S is masked and its p is exactly 0, so the
    // result is bit-identical to zero codes); its norm is a predicated 0
    const int64_t o64 = static_cast<int64_t>(ok ? sl : 0) * 64;
    k[0] = ldg_nc(kcb + o64); k[1] = ldg_nc(kcb + o64 + 16);
    ldg_pred_u16(nn, nbu + (ok ? sl : 0), ok);
  };
  auto loadv_a = [&](auto am, int vi, uint4 (&v)[2], unsigned short& vnn) {
    int sl;
    const bool ok = slot_of(am, vi, sl);
    const int64_t o64 = static_cast<int64_t>(ok ? sl : 0) * 64;
    v[0] = ldg_nc(vcb + o64); v[1] = ldg_nc(vcb + o64 + 16);
    if (WG2_FAST) ldg_pred_u16(vnn, vnb + (ok ? sl : 0), ok);
  };
  auto loadk = [&](int vi, uint4 (&k)[2], unsigned short& nn) { loadk_a(BoolC<false>{}, vi, k, nn); };
  auto loadv = [&](int vi, uint4 (&v)[2], unsigned short& vnn) { loadv_a(BoolC<false>{}, vi, v, vnn); };
  uint32_t saddr[4];                 // per-thread swizzled chunk addresses within a tile (fixed for the whole kernel)
#pragma unroll
  for (int i = 0; i < 4; ++i) saddr[i] = un * 128 + (((4 * uh + i) ^ (un & 7)) << 4);
  float* sNt = sN + uh * BN + un;
  const float nmul = uh ? 1.f : kscale;
  auto stage_k = [&](int b, const uint4 (&k)[2], unsigned short nraw) {      // K tile + both norms of a block
    unpack_store(sbase + b * TILE, saddr, k);
    float nf = __fmul_rn(__half2float(__ushort_as_half(nraw)), nmul);
    if (WG2_FAST) nf = fmaxf(nf, 1.0e-30f);       // -inf * k stays -inf for masked keys (invalid keys have k = 0)
    sNt[b * 2 * BN] = nf;
  };
  auto stage_v = [&](int b, const uint4 (&v)[2], unsigned short vnn) {
    if constexpr (WG2_FAST) unpack_store_scaled(sbase + VOFF + b * TILE, saddr, v, (uint32_t(vnn) << 16) | vnn);
    else unpack_store(sbase + VOFF + b * TILE, saddr, v);
  };
  auto kbuf = [&](int v) { return WG2_WS ? v % 3 : v & 1; };   // K tile / norm buffer of virtual iteration v
  auto issue_s = [&](float (&s)[32], int b) {
    const uint64_t dK = gdesc(sbase + b * TILE, 16, 1024);
#pragma unroll
    for (int ks = 0; ks < 8; ++ks)
      wgmma_s(s, qa[ks], dK + static_cast<uint64_t>(((ks >> 2) * (BN * 128) + (ks & 3) * 32) >> 4), ks > 0);
  };

#if !WG2_FAST
  // softmax of virtual iteration vj (S complete in s): wg_read's arithmetic. Leaves p * vnorm in s, the O rescale
  // factors in a0 / a1 (applied before the next O wgmma), and updates m, l.
  auto softmax = [&](float (&s)[32], auto main_c, int vj) {
    constexpr bool MAIN = decltype(main_c)::value;
    if (!wact) return;
    int it, pp;
    if constexpr (MAIN) { it = vj; pp = -1; } else { vmap(vj, it, pp); }
    const float* nK = sN + (kbuf(vj) * 2) * BN;
    const float* nV = nK + BN;
    const int jb = j0 + it * BN;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float2 kk = *reinterpret_cast<const float2*>(nK + 8 * j + 2 * q);
      s[4 * j + 0] = __fmul_rn(s[4 * j + 0], kk.x); s[4 * j + 1] = __fmul_rn(s[4 * j + 1], kk.y);
      s[4 * j + 2] = __fmul_rn(s[4 * j + 2], kk.x); s[4 * j + 3] = __fmul_rn(s[4 * j + 3], kk.y);
    }
    const bool full = (!PATHS || pp < 0) &&
                      (TREE ? (jb + BN - 1 < L0 && jb + BN - 1 < j1) : (jb + BN - 1 <= L0 && jb + BN - 1 < j1));
    if (!full) {
#pragma unroll
      for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int pos = jb + 8 * j + 2 * q + e;
          bool v0, v1;
          if constexpr (TREE) {
            const bool in = pos < j1;
            const int rel = pos - L0;
            v0 = in && (pos < L0 || ((anc0 >> rel) & 1ULL));
            v1 = in && (pos < L0 || ((anc1 >> rel) & 1ULL));
          } else if (PATHS && !MAIN && pp >= 0) {
            const int own0 = t0 < T ? __ldg(PI + 1 + t0) : -1, own1 = t1 < T ? __ldg(PI + 1 + t1) : -1;
            const int dep0 = t0 < T ? __ldg(PI + 17 + t0) : 0, dep1 = t1 < T ? __ldg(PI + 17 + t1) : 0;
            v0 = own0 == pp && pos < j1 && pos - L0 <= dep0;
            v1 = own1 == pp && pos < j1 && pos - L0 <= dep1;
          } else {
            v0 = pos <= lim0 && pos < j1;
            v1 = pos <= lim1 && pos < j1;
          }
          if (!v0) s[4 * j + e] = -INFINITY;
          if (!v1) s[4 * j + 2 + e] = -INFINITY;
        }
    }
    float t0m[8], t1m[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      t0m[j] = fmaxf(s[4 * j + 0], s[4 * j + 1]);
      t1m[j] = fmaxf(s[4 * j + 2], s[4 * j + 3]);
    }
#pragma unroll
    for (int st = 4; st; st >>= 1)
#pragma unroll
      for (int j = 0; j < st; ++j) { t0m[j] = fmaxf(t0m[j], t0m[j + st]); t1m[j] = fmaxf(t1m[j], t1m[j + st]); }
    float mx0 = t0m[0], mx1 = t1m[0];
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    if constexpr (HARVEST) {
      float h0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 4));
      float h1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 4));
      h0 = fmaxf(h0, __shfl_xor_sync(0xffffffffu, h0, 8));
      h1 = fmaxf(h1, __shfl_xor_sync(0xffffffffu, h1, 8));
      hm0 = fmaxf(hm0, h0); hm1 = fmaxf(hm1, h1);
      const int blk = jb / HBLK;
      if ((MAIN || pp < 0 || pp == __ldg(PI) - 1) && (((jb + BN) % HBLK) == 0 || vj + 1 == nv)) {
        if ((lane & 15) == 0 && blk < nblk_cap) {
          if (t0 < T) BMAX[static_cast<int64_t>(t0) * sbmax_t + static_cast<int64_t>(kv) * sbmax_kv + blk] = hm0;
          if (t1 < T) BMAX[static_cast<int64_t>(t1) * sbmax_t + static_cast<int64_t>(kv) * sbmax_kv + blk] = hm1;
        }
        hm0 = hm1 = -1.0e20f;
      }
    }
#if WG2_LAZY
    const float n0 = mx0 > m0 + 8.f ? fmaxf(mx0, -1.0e20f) : m0;
    const float n1 = mx1 > m1 + 8.f ? fmaxf(mx1, -1.0e20f) : m1;
#else
    const float n0 = fmaxf(fmaxf(m0, mx0), -1.0e20f), n1 = fmaxf(fmaxf(m1, mx1), -1.0e20f);
#endif
    a0 = ex2(__fsub_rn(m0, n0)); a1 = ex2(__fsub_rn(m1, n1));
    m0 = n0; m1 = n1;
    l0 = __fmul_rn(l0, a0); l1 = __fmul_rn(l1, a1);
    float l0b = 0.f, l1b = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float2 vv = *reinterpret_cast<const float2*>(nV + 8 * j + 2 * q);
      float p[4];
      p[0] = ex2(__fsub_rn(s[4 * j + 0], m0)); p[1] = ex2(__fsub_rn(s[4 * j + 1], m0));
      p[2] = ex2(__fsub_rn(s[4 * j + 2], m1)); p[3] = ex2(__fsub_rn(s[4 * j + 3], m1));
      l0 = __fadd_rn(l0, p[0]); l0b = __fadd_rn(l0b, p[1]);
      l1 = __fadd_rn(l1, p[2]); l1b = __fadd_rn(l1b, p[3]);
      s[4 * j + 0] = __fmul_rn(p[0], vv.x); s[4 * j + 1] = __fmul_rn(p[1], vv.y);
      s[4 * j + 2] = __fmul_rn(p[2], vv.x); s[4 * j + 3] = __fmul_rn(p[3], vv.y);
    }
    l0 = __fadd_rn(l0, l0b); l1 = __fadd_rn(l1, l1b);
  };
  auto pack_p = [&](const float (&s)[32]) {
    if (wact) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        pa[j >> 1][(j & 1) * 2 + 0] = pack(s[4 * j + 0], s[4 * j + 1]);
        pa[j >> 1][(j & 1) * 2 + 1] = pack(s[4 * j + 2], s[4 * j + 3]);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) pa[i >> 2][i & 3] = 0u;
    }
  };

#endif
#if WG2_FAST
  // FAST softmax of virtual iteration vj into pa[PB]: p = ex2(fma(s, k, -m)) with the running max m kept unless a row's
  // tile overflows (any thread's 16-element partial sum > 256, or inf / NaN): such rows (decided per row, quad-wide)
  // take the exact max and are recomputed. s is left intact; m, l and the O rescale factors a0 / a1 are updated.
  auto softmax_fast = [&](float (&s)[32], auto main_c, auto pb_c, int vj) {
    constexpr bool MAIN = decltype(main_c)::value;
    constexpr int PB = decltype(pb_c)::value;
    a0 = 1.f; a1 = 1.f;
    if (!wact) {
#pragma unroll
      for (int i = 0; i < 16; ++i) pa[PB][i >> 2][i & 3] = 0u;
      return;
    }
    int it, pp;
    if constexpr (MAIN) { it = vj; pp = -1; } else { vmap(vj, it, pp); }
    const float* nK = sN + (kbuf(vj) * 2) * BN;
    const int jb = j0 + it * BN;
    float kk[16];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float2 k2 = *reinterpret_cast<const float2*>(nK + 8 * j + 2 * q);
      kk[2 * j] = k2.x; kk[2 * j + 1] = k2.y;
    }
    const bool full = (!PATHS || pp < 0) &&
                      (TREE ? (jb + BN - 1 < L0 && jb + BN - 1 < j1) : (jb + BN - 1 <= L0 && jb + BN - 1 < j1));
    if (!full) {
#pragma unroll
      for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int pos = jb + 8 * j + 2 * q + e;
          bool v0, v1;
          if constexpr (TREE) {
            const bool in = pos < j1;
            const int rel = pos - L0;
            v0 = in && (pos < L0 || ((anc0 >> rel) & 1ULL));
            v1 = in && (pos < L0 || ((anc1 >> rel) & 1ULL));
          } else if (PATHS && !MAIN && pp >= 0) {
            const int own0 = t0 < T ? __ldg(PI + 1 + t0) : -1, own1 = t1 < T ? __ldg(PI + 1 + t1) : -1;
            const int dep0 = t0 < T ? __ldg(PI + 17 + t0) : 0, dep1 = t1 < T ? __ldg(PI + 17 + t1) : 0;
            v0 = own0 == pp && pos < j1 && pos - L0 <= dep0;
            v1 = own1 == pp && pos < j1 && pos - L0 <= dep1;
          } else {
            v0 = pos <= lim0 && pos < j1;
            v1 = pos <= lim1 && pos < j1;
          }
          if (!v0) s[4 * j + e] = -INFINITY;
          if (!v1) s[4 * j + 2 + e] = -INFINITY;
        }
    }
    constexpr float TH = 256.f;
    // one row (r = 0 / 1) of this thread: p, its partial sum, packed P
    auto row = [&](int r, float nm, float& ts) {
      float ta = 0.f, tb = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float pa0 = ex2(__fmaf_rn(s[4 * j + 2 * r + 0], kk[2 * j], nm));
        const float pa1 = ex2(__fmaf_rn(s[4 * j + 2 * r + 1], kk[2 * j + 1], nm));
        ta = __fadd_rn(ta, pa0); tb = __fadd_rn(tb, pa1);
        pa[PB][j >> 1][(j & 1) * 2 + r] = pack(pa0, pa1);
      }
      ts = __fadd_rn(ta, tb);
    };
    float ts0, ts1;
    row(0, -m0, ts0);
    row(1, -m1, ts1);
    float mx0 = -INFINITY, mx1 = -INFINITY;
    const bool bad = !(ts0 <= TH) || !(ts1 <= TH);
    if (HARVEST || __any_sync(0xffffffffu, bad)) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        mx0 = fmaxf(mx0, fmaxf(__fmul_rn(s[4 * j + 0], kk[2 * j]), __fmul_rn(s[4 * j + 1], kk[2 * j + 1])));
        mx1 = fmaxf(mx1, fmaxf(__fmul_rn(s[4 * j + 2], kk[2 * j]), __fmul_rn(s[4 * j + 3], kk[2 * j + 1])));
      }
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
      int f0 = !(ts0 <= TH), f1 = !(ts1 <= TH);
      f0 |= __shfl_xor_sync(0xffffffffu, f0, 1); f1 |= __shfl_xor_sync(0xffffffffu, f1, 1);
      f0 |= __shfl_xor_sync(0xffffffffu, f0, 2); f1 |= __shfl_xor_sync(0xffffffffu, f1, 2);
      if (f0) {
        const float n0 = fmaxf(fmaxf(m0, mx0), -1.0e20f);
        a0 = ex2(__fsub_rn(m0, n0)); m0 = n0;
        row(0, -m0, ts0);
      }
      if (f1) {
        const float n1 = fmaxf(fmaxf(m1, mx1), -1.0e20f);
        a1 = ex2(__fsub_rn(m1, n1)); m1 = n1;
        row(1, -m1, ts1);
      }
    }
    if constexpr (HARVEST) {
      float h0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 4));
      float h1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 4));
      h0 = fmaxf(h0, __shfl_xor_sync(0xffffffffu, h0, 8));
      h1 = fmaxf(h1, __shfl_xor_sync(0xffffffffu, h1, 8));
      hm0 = fmaxf(hm0, h0); hm1 = fmaxf(hm1, h1);
      const int blk = jb / HBLK;
      if ((MAIN || pp < 0 || pp == __ldg(PI) - 1) && (((jb + BN) % HBLK) == 0 || vj + 1 == nv)) {
        if ((lane & 15) == 0 && blk < nblk_cap) {
          if (t0 < T) BMAX[static_cast<int64_t>(t0) * sbmax_t + static_cast<int64_t>(kv) * sbmax_kv + blk] = hm0;
          if (t1 < T) BMAX[static_cast<int64_t>(t1) * sbmax_t + static_cast<int64_t>(kv) * sbmax_kv + blk] = hm1;
        }
        hm0 = hm1 = -1.0e20f;
      }
    }
    l0 = __fadd_rn(__fmul_rn(l0, a0), ts0);
    l1 = __fadd_rn(__fmul_rn(l1, a1), ts1);
  };
#endif

#if WG2_WS
  // ---- warp-specialized schedule. Step j (one CTA barrier per step), state at entry: K_j, K_{j+1} (+ norms) in K
  // buffers j % 3, (j + 1) % 3; S_j issued; P_{j-1}, alpha_{j-1} in P / alpha buffer (j - 1) & 1; V_{j-1} in V buffer
  // (j - 1) & 1; O through block j - 2 retired.
  //   WG0: issue S_{j+1} | wait S_j | softmax_j | P_j (stmatrix), alpha_j -> SMEM buffer j & 1
  //   WG1: O *= alpha_{j-1}; issue O += P_{j-1} V_{j-1} | unpack K_{j+2}, V_j | prefetch K_{j+4}, V_{j+2} | wait O
  // Per row this is the 1-warpgroup kernel's arithmetic in the same order (O *= alpha_j, then O += P_j V_j).
  auto store_p = [&](const uint32_t (&x)[4][4], int pb) {     // P fragments -> P tile pb (128B swizzle, K-major)
    const int mi = lane >> 3, rr = lane & 7;
    const uint32_t rowa = sbase + POFF + pb * PT + (16 * w + (mi & 1) * 8 + rr) * 128;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
      stsm4(rowa + (((2 * kk + (mi >> 1)) ^ rr) << 4), x[kk][0], x[kk][1], x[kk][2], x[kk][3]);
  };
  auto pack_store = [&](const float (&s)[32], int pb) {      // exact: pack p * vnorm to FP16 and store (no pa)
    const int mi = lane >> 3, rr = lane & 7;
    const uint32_t rowa = sbase + POFF + pb * PT + (16 * w + (mi & 1) * 8 + rr) * 128;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      uint32_t x0 = 0u, x1 = 0u, x2 = 0u, x3 = 0u;
      if (wact) {
        x0 = pack(s[8 * kk + 0], s[8 * kk + 1]); x1 = pack(s[8 * kk + 2], s[8 * kk + 3]);
        x2 = pack(s[8 * kk + 4], s[8 * kk + 5]); x3 = pack(s[8 * kk + 6], s[8 * kk + 7]);
      }
      stsm4(rowa + (((2 * kk + (mi >> 1)) ^ rr) << 4), x0, x1, x2, x3);
    }
  };
  auto issue_o = [&](int pb, int vb) {
    const uint64_t dP = gdesc(sbase + POFF + pb * PT, 16, 1024);
    const uint64_t dV = gdesc(sbase + VOFF + vb * TILE, BN * 128, 1024);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks)
      wgmma_o_ss(o, dP + static_cast<uint64_t>((ks * 32) >> 4), dV + static_cast<uint64_t>((ks * 2048) >> 4), 1);
  };
  // The two roles run separate loops that never re-join (so ptxas allocates each under its own setmaxnreg) and meet
  // at one named barrier per step (same count of steps on both sides).
  auto wbar = []() { asm volatile("bar.sync 1, 256;\n" ::: "memory"); };
  auto wloop = [&](auto stepf) {
    int j = 0;
    if constexpr (PATHS) {
      for (; j + 1 < itb; j += 2) {
        stepf(IntC<0>{}, BoolC<true>{}, j);
        stepf(IntC<1>{}, BoolC<true>{}, j + 1);
      }
    }
    for (; j <= nv; j += 2) {
      stepf(IntC<0>{}, BoolC<!PATHS>{}, j);
      if (j + 1 <= nv) stepf(IntC<1>{}, BoolC<!PATHS>{}, j + 1);
    }
  };
  const int64_t ob = (static_cast<int64_t>(kv) * NS + split) * ROWS;
  if (role == 0) {
    // ---- WG0: S + softmax
    reg_set<WG2_WS_REG_S>();
    wbar();                          // K_0, K_1 staged
#pragma unroll
    for (int i = 0; i < 32; ++i) freg(sb[0][i]);
    wg_fence();
    issue_s(sb[0], 0);
    wg_commit();
    int kS = 1;                      // K buffer of S_{j+1}
    wloop([&](auto par_c, auto main_c, int j) {
      constexpr int PAR = decltype(par_c)::value;
      if (j < nv) {
#if WG2_WS == 2
        constexpr int SB = 0;
        wg_wait<0>();                  // S_j
#else
        constexpr int SB = PAR;
#pragma unroll
        for (int i = 0; i < 32; ++i) freg(sb[PAR ^ 1][i]);
        wg_fence();
        issue_s(sb[PAR ^ 1], kS);      // S_{j+1} (unused past the last block)
        wg_commit();
        wg_wait<1>();
#endif
#pragma unroll
        for (int i = 0; i < 32; ++i) freg(sb[SB][i]);
#if WG2_FAST
        softmax_fast(sb[SB], main_c, IntC<0>{}, j);
        store_p(pa[0], PAR);
#else
        softmax(sb[SB], main_c, j);
        pack_store(sb[SB], PAR);
#endif
        if (q == 0) { sAl[PAR * ROWS + r0] = a0; sAl[PAR * ROWS + r1] = a1; }
        fence_async_smem();
#if WG2_WS == 2
#pragma unroll
        for (int i = 0; i < 32; ++i) freg(sb[0][i]);
        wg_fence();
        issue_s(sb[0], kS);            // S_{j+1} (unused past the last block); runs across the barrier
        wg_commit();
#endif
      }
      wbar();
      kS = kS == 2 ? 0 : kS + 1;
    });
    wg_wait<0>();
#pragma unroll
    for (int i = 0; i < 32; ++i) { freg(sb[0][i]); if (WG2_WS != 2) freg(sb[WG2_WS != 2][i]); }
    l0 = __fadd_rn(l0, __shfl_xor_sync(0xffffffffu, l0, 1));
    l1 = __fadd_rn(l1, __shfl_xor_sync(0xffffffffu, l1, 1));
    l0 = __fadd_rn(l0, __shfl_xor_sync(0xffffffffu, l0, 2));
    l1 = __fadd_rn(l1, __shfl_xor_sync(0xffffffffu, l1, 2));
    if (q == 0) {
      PM[ob + r0] = m0; PL[ob + r0] = l0;
      PM[ob + r1] = m1; PL[ob + r1] = l1;
    }
  } else {
    // ---- WG1: O, loads, unpack
    reg_set<WG2_WS_REG_O>();
    loadk(0, rk[0], rn[0]);
    loadk(1, rk[1], rn[1]);
    loadv(0, rv[0], rvn[0]);
    loadv(1, rv[1], rvn[1]);
    if (nv > 0) stage_k(0, rk[0], rn[0]);
    loadk(2, rk[0], rn[0]);
    if (nv > 1) stage_k(1, rk[1], rn[1]);
    loadk(3, rk[1], rn[1]);
    fence_async_smem();
    wbar();
    int kK = 2;                      // K buffer of the K tile unpacked in step j (K_{j+2})
    wloop([&](auto par_c, auto, int j) {
      constexpr int PAR = decltype(par_c)::value;
      if (j >= 1) {
        const float b0 = sAl[(PAR ^ 1) * ROWS + r0], b1 = sAl[(PAR ^ 1) * ROWS + r1];
        if (__any_sync(0xffffffffu, b0 != 1.f || b1 != 1.f)) {
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            o[4 * i + 0] = __fmul_rn(o[4 * i + 0], b0); o[4 * i + 1] = __fmul_rn(o[4 * i + 1], b0);
            o[4 * i + 2] = __fmul_rn(o[4 * i + 2], b1); o[4 * i + 3] = __fmul_rn(o[4 * i + 3], b1);
          }
        }
#pragma unroll
        for (int i = 0; i < 64; ++i) freg(o[i]);
        wg_fence();
        issue_o(PAR ^ 1, PAR ^ 1);
        wg_commit();
      }
      if (j + 2 < nv) stage_k(kK, rk[PAR], rn[PAR]);
      loadk(j + 4, rk[PAR], rn[PAR]);
      if (j < nv) stage_v(PAR, rv[PAR], rvn[PAR]);
      loadv(j + 2, rv[PAR], rvn[PAR]);
      wg_wait<0>();
#pragma unroll
      for (int i = 0; i < 64; ++i) freg(o[i]);
      fence_async_smem();
      wbar();
      kK = kK == 2 ? 0 : kK + 1;
    });
    float* p0 = PO + (ob + r0) * D;
    float* p1 = PO + (ob + r1) * D;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      *reinterpret_cast<float2*>(p0 + 8 * j + 2 * q) = make_float2(__fmul_rn(o[4 * j], vscale), __fmul_rn(o[4 * j + 1], vscale));
      *reinterpret_cast<float2*>(p1 + 8 * j + 2 * q) = make_float2(__fmul_rn(o[4 * j + 2], vscale),
                                                                   __fmul_rn(o[4 * j + 3], vscale));
    }
  }
#else
  // ---- prologue: K_0, K_1, V_0 decoded (+ norms of blocks 0, 1); K_2, K_3, V_1, V_2 in registers; softmax_0 done
  loadk(0, rk[0], rn[0]);
  loadk(1, rk[1], rn[1]);
  loadv(0, rv[0], rvn[0]);
  loadv(1, rv[1], rvn[1]);
  if (nv > 0) { stage_k(0, rk[0], rn[0]); stage_v(0, rv[0], rvn[0]); }
  loadk(2, rk[0], rn[0]);
  loadv(2, rv[0], rvn[0]);
  if (nv > 1) stage_k(1, rk[1], rn[1]);
  loadk(3, rk[1], rn[1]);
  fence_async_smem();
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 32; ++i) freg(s[i]);
  wg_fence();
  issue_s(s, 0);
  wg_commit();
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < 32; ++i) freg(s[i]);
  if (nv > 0) {
#if WG2_FAST
    softmax_fast(s, BoolC<false>{}, IntC<0>{}, 0);
#else
    softmax(s, BoolC<false>{}, 0);
    pack_p(s);
#endif
  }

  // step vi (K_vi / V_vi in buffers vi & 1; S_vi softmax'ed and packed in pa):
  //   rescale O | issue S_{vi+1}, O += P_vi V_vi | unpack K_{vi+2}, V_{vi+1} | wait S | softmax_{vi+1} | wait O |
  //   pack P_{vi+1} | barrier.  P / O registers are only defined while no wgmma is in flight (no serialization).
  // PAR = vi & 1 (static register slots). MAIN: vi + 1 < itb (PATHS), so softmax_{vi+1} has path index -1.
  // AM: vi + 4 < itb (PATHS), so the K_{vi+4} / V_{vi+3} prefetch addresses main tiles (slot = key, no remap).
  auto step = [&](auto par_c, auto main_c, auto am_c, int vi) {
    constexpr int PAR = decltype(par_c)::value;
    const bool more = vi + 1 < nv;
    // (r) O *= alpha of block vi (exact no-op for rows whose max did not grow)
    if (__any_sync(0xffffffffu, a0 != 1.f || a1 != 1.f)) {
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        o[4 * j + 0] = __fmul_rn(o[4 * j + 0], a0); o[4 * j + 1] = __fmul_rn(o[4 * j + 1], a0);
        o[4 * j + 2] = __fmul_rn(o[4 * j + 2], a1); o[4 * j + 3] = __fmul_rn(o[4 * j + 3], a1);
      }
    }
#pragma unroll
    for (int i = 0; i < 64; ++i) freg(o[i]);
#pragma unroll
    for (int i = 0; i < 32; ++i) freg(s[i]);
    wg_fence();
    // (a) S_{vi+1} = Q K_{vi+1}^T, (d) O += P_vi V_vi (async). S is issued even past the last block (its result is
    // unused) so no wgmma sits on a divergent path; each GEMM is its own fenced stage.
    issue_s(s, PAR ^ 1);
    wg_commit();
    wg_fence();
    const uint64_t dV = gdesc(sbase + VOFF + PAR * TILE, BN * 128, 1024);
#pragma unroll
#if WG2_FAST
    for (int ks = 0; ks < 4; ++ks) wgmma_o(o, pa[PAR][ks], dV + static_cast<uint64_t>((ks * 2048) >> 4), 1);
#else
    for (int ks = 0; ks < 4; ++ks) wgmma_o(o, pa[ks], dV + static_cast<uint64_t>((ks * 2048) >> 4), 1);
#endif
    wg_commit();
    // (e) unpack K_{vi+2} (into K_vi's buffer, free since S_vi retired before the last barrier) and V_{vi+1}
    //     (into V_{vi-1}'s buffer, O_{vi-1} retired before the last barrier); prefetch K_{vi+4}, V_{vi+3}
    if (vi + 2 < nv) stage_k(PAR, rk[PAR], rn[PAR]);
    loadk_a(am_c, vi + 4, rk[PAR], rn[PAR]);
    if (more) stage_v(PAR ^ 1, rv[PAR ^ 1], rvn[PAR ^ 1]);
    loadv_a(am_c, vi + 3, rv[PAR ^ 1], rvn[PAR ^ 1]);
    // (b) S_{vi+1} retired; (c) its softmax overlaps O_vi on the tensor pipe
    wg_wait<1>();
#pragma unroll
    for (int i = 0; i < 32; ++i) freg(s[i]);
#if WG2_FAST
    if (more) softmax_fast(s, main_c, IntC<PAR ^ 1>{}, vi + 1);   // P_{vi+1} -> pa[PAR ^ 1] (O_vi reads pa[PAR])
    wg_wait<0>();
#pragma unroll
    for (int i = 0; i < 64; ++i) freg(o[i]);
#else
    if (more) softmax(s, main_c, vi + 1);
    // (w) O_vi retired; (p) pack P_{vi+1}
    wg_wait<0>();
#pragma unroll
    for (int i = 0; i < 64; ++i) freg(o[i]);
    if (more) pack_p(s);
#endif
    // (f) tiles written in (e) visible to the async proxy; all warps past their waits
    fence_async_smem();
    __syncthreads();
  };
  int vi = 0;
  if constexpr (PATHS) {
    for (; WG2_MAINADDR && vi + 5 < itb; vi += 2) {  // both steps' prefetches (up to K_{vi+5}) are main tiles
      step(IntC<0>{}, BoolC<true>{}, BoolC<true>{}, vi);
      step(IntC<1>{}, BoolC<true>{}, BoolC<true>{}, vi + 1);
    }
    for (; vi + 2 < itb; vi += 2) {
      step(IntC<0>{}, BoolC<true>{}, BoolC<false>{}, vi);
      step(IntC<1>{}, BoolC<true>{}, BoolC<false>{}, vi + 1);
    }
    for (; vi < nv; vi += 2) {
      step(IntC<0>{}, BoolC<false>{}, BoolC<false>{}, vi);
      if (vi + 1 < nv) step(IntC<1>{}, BoolC<false>{}, BoolC<false>{}, vi + 1);
    }
  } else {
    for (; vi < nv; vi += 2) {
      step(IntC<0>{}, BoolC<true>{}, BoolC<false>{}, vi);
      if (vi + 1 < nv) step(IntC<1>{}, BoolC<true>{}, BoolC<false>{}, vi + 1);
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < 64; ++i) freg(o[i]);

  l0 = __fadd_rn(l0, __shfl_xor_sync(0xffffffffu, l0, 1));
  l1 = __fadd_rn(l1, __shfl_xor_sync(0xffffffffu, l1, 1));
  l0 = __fadd_rn(l0, __shfl_xor_sync(0xffffffffu, l0, 2));
  l1 = __fadd_rn(l1, __shfl_xor_sync(0xffffffffu, l1, 2));
  const int64_t ob = (static_cast<int64_t>(kv) * NS + split) * ROWS;
  float* p0 = PO + (ob + r0) * D;
  float* p1 = PO + (ob + r1) * D;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    *reinterpret_cast<float2*>(p0 + 8 * j + 2 * q) = make_float2(__fmul_rn(o[4 * j], vscale), __fmul_rn(o[4 * j + 1], vscale));
    *reinterpret_cast<float2*>(p1 + 8 * j + 2 * q) = make_float2(__fmul_rn(o[4 * j + 2], vscale),
                                                                 __fmul_rn(o[4 * j + 3], vscale));
  }
  if (q == 0) {
    PM[ob + r0] = m0; PL[ob + r0] = l0;
    PM[ob + r1] = m1; PL[ob + r1] = l1;
  }
#endif
}

// ---- glue (identical to wg_read: fixed-order FP32, one block per query row)
constexpr int NQ = 4;

template <typename TIn>
__global__ void __launch_bounds__(D * NQ) prep_q_kernel(const TIn* __restrict__ q, const float* __restrict__ rq,
                                                         __half* __restrict__ qh, int T, int G, int64_t sq0,
                                                         int64_t sq1) {
  __shared__ float qs[D];
  __shared__ float part[NQ][D];
  const int kv = blockIdx.x / ROWS, r = blockIdx.x % ROWS, p = threadIdx.x % D, qi = threadIdx.x / D, t = r / G;
  __half* dst = qh + (static_cast<int64_t>(kv) * ROWS + r) * D;
  if (t >= T) { if (qi == 0) dst[p] = __float2half_rn(0.f); return; }
  if (qi == 0) qs[p] = static_cast<float>(q[t * sq0 + (kv * G + r % G) * sq1 + p]);
  __syncthreads();
  constexpr int CH = D / NQ;
  float acc = 0.f;
#pragma unroll
  for (int a = qi * CH; a < (qi + 1) * CH; ++a) acc = __fmaf_rn(qs[a], rq[a * D + p], acc);
  part[qi][p] = acc;
  __syncthreads();
  if (qi) return;
  acc = part[0][p];
#pragma unroll
  for (int i = 1; i < NQ; ++i) acc = __fadd_rn(acc, part[i][p]);
  dst[p] = __float2half_rn(acc);
}

template <typename TOut>
__global__ void __launch_bounds__(D * NQ) merge_out_kernel(const float* __restrict__ pm, const float* __restrict__ pl,
                                                            const float* __restrict__ po, const float* __restrict__ ru,
                                                            TOut* __restrict__ out, float* __restrict__ lse_out,
                                                            int NS, int H, int G) {
  extern __shared__ float sw[];
  __shared__ float red[D * NQ / 32];
  __shared__ float part[NQ][D];
  __shared__ float lpart[NQ];
  __shared__ float os[D];
  const int tid = threadIdx.x, p = tid % D, qi = tid / D, t = blockIdx.x / H, h = blockIdx.x % H;
  const int64_t base = static_cast<int64_t>(h / G) * NS * ROWS + t * G + h % G;
  float M = -INFINITY;
  for (int sp = tid; sp < NS; sp += D * NQ) M = fmaxf(M, pm[base + static_cast<int64_t>(sp) * ROWS]);
#pragma unroll
  for (int o = 16; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
  if ((tid & 31) == 0) red[tid >> 5] = M;
  __syncthreads();
  M = red[0];
#pragma unroll
  for (int i = 1; i < D * NQ / 32; ++i) M = fmaxf(M, red[i]);
  for (int sp = tid; sp < NS; sp += D * NQ) {
    const int64_t o = base + static_cast<int64_t>(sp) * ROWS;
    const float w = ex2(__fsub_rn(pm[o], M));
    sw[sp] = w;
    sw[NS + sp] = __fmul_rn(pl[o], w);
  }
  __syncthreads();
  const int c0 = qi * NS / NQ, c1 = (qi + 1) * NS / NQ;
  float O = 0.f;
#pragma unroll 4
  for (int sp = c0; sp < c1; ++sp) O = __fadd_rn(O, __fmul_rn(po[(base + static_cast<int64_t>(sp) * ROWS) * D + p], sw[sp]));
  part[qi][p] = O;
  if (p == 0) {
    float L = 0.f;
    for (int sp = c0; sp < c1; ++sp) L = __fadd_rn(L, sw[NS + sp]);
    lpart[qi] = L;
  }
  __syncthreads();
  if (qi == 0) {
    float o = part[0][p], L = lpart[0];
#pragma unroll
    for (int i = 1; i < NQ; ++i) { o = __fadd_rn(o, part[i][p]); L = __fadd_rn(L, lpart[i]); }
    os[p] = __fdiv_rn(o, L);
    if (lse_out && p == 0) lse_out[blockIdx.x] = __fadd_rn(M, log2f(fmaxf(L, 1.0e-30f)));
  }
  __syncthreads();
  constexpr int CH = D / NQ;
  float acc = 0.f;
#pragma unroll
  for (int c = qi * CH; c < (qi + 1) * CH; ++c) acc = __fmaf_rn(os[c], ru[c * D + p], acc);
  part[qi][p] = acc;
  __syncthreads();
  if (qi) return;
  acc = part[0][p];
#pragma unroll
  for (int i = 1; i < NQ; ++i) acc = __fadd_rn(acc, part[i][p]);
  out[static_cast<int64_t>(blockIdx.x) * D + p] = static_cast<TOut>(acc);
}

template <bool TREE, bool HARVEST, bool PATHS>
void launch(torch::Tensor qh, torch::Tensor kc, torch::Tensor kn, torch::Tensor vc, torch::Tensor vn,
            const int64_t* anc, const int* pi, torch::Tensor pm, torch::Tensor pl, torch::Tensor po, float* bmax,
            int64_t sbt, int64_t sbk, int nblk, torch::Tensor length, int T, int split_len, int NS, int G, float ks,
            float vs) {
  auto kern = wg2_kernel<TREE, HARVEST, PATHS>;
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    attr = true;
  }
  dim3 grid(NS, kc.size(0));
  kern<<<grid, NTHR * NWG, SMEM, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __half*>(qh.data_ptr()), kc.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(kn.data_ptr()), vc.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(vn.data_ptr()), anc, pi, pm.data_ptr<float>(), pl.data_ptr<float>(),
      po.data_ptr<float>(), bmax, length.data_ptr<int64_t>(), kc.stride(0), kn.stride(0), vc.stride(0), vn.stride(0),
      sbt, sbk, nblk, T, split_len, NS, G, ks, vs);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

void wg2_partial(torch::Tensor qh, torch::Tensor kc, torch::Tensor kn, torch::Tensor vc, torch::Tensor vn,
                 c10::optional<torch::Tensor> anc_opt, torch::Tensor pm, torch::Tensor pl, torch::Tensor po,
                 c10::optional<torch::Tensor> bmax_opt, torch::Tensor length, int64_t T, int64_t split_len,
                 int64_t NS, int64_t G, double kscale, double vscale, c10::optional<torch::Tensor> paths_opt) {
  const c10::cuda::CUDAGuard guard(qh.device());
  const int* pi = paths_opt.has_value() ? paths_opt.value().data_ptr<int>() : nullptr;
  const int64_t* anc = anc_opt.has_value() ? anc_opt.value().data_ptr<int64_t>() : nullptr;
  float* bmax = bmax_opt.has_value() ? bmax_opt.value().data_ptr<float>() : nullptr;
  const int64_t sbt = bmax ? bmax_opt.value().stride(0) : 0, sbk = bmax ? bmax_opt.value().stride(1) : 0;
  const int nblk = bmax ? static_cast<int>(bmax_opt.value().size(2)) : 0;
  const float ks = static_cast<float>(kscale), vs = static_cast<float>(vscale);
#define WG_ARGS qh, kc, kn, vc, vn, anc, pi, pm, pl, po, bmax, sbt, sbk, nblk, length, T, split_len, NS, G, ks, vs
#if WG2_ONLY_PLAIN
  TORCH_CHECK(!pi && !anc && !bmax, "wg_read_v2: WG2_ONLY_PLAIN build");
  launch<false, false, false>(WG_ARGS);
#else
  TORCH_CHECK(!(pi && anc), "wg_read_v2: paths and anc are exclusive");
  if (pi && bmax) launch<false, true, true>(WG_ARGS);
  else if (pi) launch<false, false, true>(WG_ARGS);
  else if (anc && bmax) launch<true, true, false>(WG_ARGS);
  else if (anc) launch<true, false, false>(WG_ARGS);
  else if (bmax) launch<false, true, false>(WG_ARGS);
  else launch<false, false, false>(WG_ARGS);
#endif
#undef WG_ARGS
}

void wg2_prep_q(torch::Tensor q, torch::Tensor rq, torch::Tensor qh, int64_t G) {
  const c10::cuda::CUDAGuard guard(q.device());
  const int T = q.size(0), hk = qh.size(0);
  TORCH_CHECK(q.stride(2) == 1 && rq.is_contiguous() && qh.is_contiguous() && q.size(2) == D && qh.size(1) == ROWS,
              "wg2_prep_q layout");
  auto stream = c10::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16, q.scalar_type(), "wg2_prep_q", [&] {
    prep_q_kernel<scalar_t><<<hk * ROWS, D * NQ, 0, stream>>>(q.data_ptr<scalar_t>(), rq.data_ptr<float>(),
        reinterpret_cast<__half*>(qh.data_ptr()), T, G, q.stride(0), q.stride(1));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void wg2_merge(torch::Tensor pm, torch::Tensor pl, torch::Tensor po, torch::Tensor ru, torch::Tensor out,
               c10::optional<torch::Tensor> lse_opt, int64_t NS, int64_t G) {
  const c10::cuda::CUDAGuard guard(out.device());
  const int T = out.size(0), H = out.size(1);
  TORCH_CHECK(out.is_contiguous() && ru.is_contiguous() && out.size(2) == D && NS <= 4096, "wg2_merge layout");
  float* lse = lse_opt.has_value() ? lse_opt.value().data_ptr<float>() : nullptr;
  auto stream = c10::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16, out.scalar_type(), "wg2_merge", [&] {
    merge_out_kernel<scalar_t><<<T * H, D * NQ, 2 * NS * sizeof(float), stream>>>(
        pm.data_ptr<float>(), pl.data_ptr<float>(), po.data_ptr<float>(), ru.data_ptr<float>(),
        out.data_ptr<scalar_t>(), lse, NS, H, G);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

_CPP_SRC = """
#include <torch/extension.h>
void wg2_partial(torch::Tensor qh, torch::Tensor kc, torch::Tensor kn, torch::Tensor vc, torch::Tensor vn,
                 c10::optional<torch::Tensor> anc_opt, torch::Tensor pm, torch::Tensor pl, torch::Tensor po,
                 c10::optional<torch::Tensor> bmax_opt, torch::Tensor length, int64_t T, int64_t split_len,
                 int64_t NS, int64_t G, double kscale, double vscale, c10::optional<torch::Tensor> paths_opt);
void wg2_prep_q(torch::Tensor q, torch::Tensor rq, torch::Tensor qh, int64_t G);
void wg2_merge(torch::Tensor pm, torch::Tensor pl, torch::Tensor po, torch::Tensor ru, torch::Tensor out,
               c10::optional<torch::Tensor> lse_opt, int64_t NS, int64_t G);
"""

_EXT = {}
_SMS = {}
_ROT = {}


def _wg_fn_ss(name, n, tnsp_b):
    """wgmma m64n{n}k16 f32 += f16 (A SMEM descriptor, K-major) x f16 (B SMEM descriptor)."""
    nd = n // 2
    d = ",".join(f"%{i}" for i in range(nd))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
    asm = (f'"{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nd + 2}, 0;\\n'
           f'wgmma.mma_async.sync.aligned.m64n{n}k16.f32.f16.f16 {{{d}}}, %{nd}, %{nd + 1}, p, 1, 1, 0, {tnsp_b};\\n}}\\n"')
    return f"""
__device__ __forceinline__ void {name}(float (&d)[{nd}], uint64_t da, uint64_t db, int acc) {{
  asm volatile({asm}
      : {outs}
      : "l"(da), "l"(db), "r"(acc));
}}
"""


def cuda_source():
    return _CUDA_SRC.replace("@@WGMMA_FNS@@", _wg_fn("wgmma_s", 64, 0) + _wg_fn("wgmma_o", 128, 1)
                             + _wg_fn_ss("wgmma_o_ss", 128, 1))


# ---------------------------------------------------------------------------------------------------------------
# "kt" read (env WG_V2_KT=1; plain causal calls only, anything else falls back to the build above). NOT row-invariant:
# the arithmetic depends on T through the tile width N. Same math (exact softmax over every key, FP16 operands, FP32
# accumulation, p * vnorm rounded once to FP16 as in the exact build), different schedule:
#   * keys on M: S^T = K Q^T (wgmma m64nNk16, N = T * G rounded up to 8 / 16 / 32 / 64). K is dequantized straight
#     into the wgmma A registers (no K tile, no SMEM store); Q^T is the B operand (SMEM, loaded once).
#   * O^T = V^T P^T (A = V tile, MN-major; B = P^T stored with stmatrix.trans): 2 x m64nNk16 per 16 keys.
#   * softmax per column (= query row) with a CTA-wide stale running max: p = ex2(fma(s, k, -m)); when any thread's
#     2-key partial sum times its max V norm exceeds 2^14 (or is inf / NaN, e.g. the first tile), the whole CTA takes the
#     tile's exact column max (shuffles + SMEM), rescales O / l and recomputes P (as wg_read does every tile).
#   * the softmax and P cost scale with N, so T = 1 does 1/8 of T = 16's.
# The K codes are 16 bytes per thread per key, so kernel column c of Q holds rotated dim kt_perm()[c].
# ---------------------------------------------------------------------------------------------------------------
_KT_SRC = r"""
__device__ __forceinline__ void stsm2(uint32_t addr, uint32_t a, uint32_t b) {
  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};\n" :: "r"(addr), "r"(a), "r"(b) : "memory");
}
__device__ __forceinline__ void stsm4t(uint32_t addr, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
               :: "r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}

@@KT_FNS@@

template <int N> struct KtCfg {
  static constexpr int QOFF = 0;
  static constexpr int VOFF = N * 256;                  // Q tile [2 atoms][N rows][64 cols]
  static constexpr int PTB = N * 128;                   // P^T tile [N rows][64 keys] (B operand, K-major)
  static constexpr int POFF = VOFF + 2 * TILE;          // 2 V tiles (as the main kernel)
  static constexpr int ROFF = POFF + 2 * PTB;           // [4 warps][N] float scratch
  static constexpr int SMEM = ROFF + 4 * N * 4 + 1024;
  static constexpr int MINB = N <= 16 ? 3 : 2;
};

template <int N>
__global__ void __launch_bounds__(NTHR, KtCfg<N>::MINB)
kt_kernel(const __half* __restrict__ Q, const uint8_t* __restrict__ KC, const __half* __restrict__ KN,
          const uint8_t* __restrict__ VC, const __half* __restrict__ VN, float* __restrict__ PM,
          float* __restrict__ PL, float* __restrict__ PO, const int64_t* __restrict__ LP, int64_t skc0, int64_t skn0,
          int64_t svc0, int64_t svn0, int T, int split_len, int NS, int G, float kscale, float vscale) {
  using C = KtCfg<N>;
  constexpr int NI = N / 8, NC = N / 4;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t sraw = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  float* sR = reinterpret_cast<float*>(smem_raw + (sbase - sraw) + C::ROFF);
  const int split = blockIdx.x, kv = blockIdx.y;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const int L0 = static_cast<int>(LP[0]);
  const int j0 = split * split_len;
  const int j1 = min(j0 + split_len, L0 + T);
  const int nst = j1 > j0 ? (j1 - j0 + BN - 1) / BN : 0;

  // Q^T tile (B operand of S^T, K-major, 128B swizzle); P^T / V buffer 1 zeroed (the step-0 O wgmma reads them)
  {
    const __half* qb = Q + static_cast<int64_t>(kv) * ROWS * D;
    for (int c = tid; c < N * 16; c += NTHR) {
      const int row = c >> 4, ch = c & 15;
      const uint4 v = *reinterpret_cast<const uint4*>(qb + row * D + ch * 8);
      sts128(sbase + C::QOFF + (ch >> 3) * (N * 128) + row * 128 + (((ch & 7) ^ (row & 7)) << 4), v);
    }
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    for (int c = tid; c < TILE / 16; c += NTHR) sts128(sbase + C::VOFF + TILE + c * 16, z);
    for (int c = tid; c < C::PTB / 16; c += NTHR) sts128(sbase + C::POFF + C::PTB + c * 16, z);
  }

  // K: this thread's S^T rows are keys kr0 = 16 w + g and kr0 + 8 of the tile; it reads their code bytes [16 q, 16 q + 16)
  // (32 dims each) straight into its A fragments. Codes run 2 steps ahead (2 slots), with both keys' K / V norms.
  const int kr0 = 16 * w + g;
  const uint8_t* kcb = KC + kv * skc0 + 16 * q;
  const unsigned short* knb = reinterpret_cast<const unsigned short*>(KN + kv * skn0);
  const unsigned short* vnb = reinterpret_cast<const unsigned short*>(VN + kv * svn0);
  uint4 rk[2][2];
  unsigned short rn[2][4];
  auto loadk = [&](int it, uint4 (&c)[2], unsigned short (&nn)[4]) {
    const int k0 = j0 + it * BN + kr0, k1 = k0 + 8;
    const bool ok0 = k0 < j1, ok1 = k1 < j1;
    c[0] = ldg_nc(kcb + static_cast<int64_t>(ok0 ? k0 : 0) * 64);
    c[1] = ldg_nc(kcb + static_cast<int64_t>(ok1 ? k1 : 0) * 64);
    ldg_pred_u16(nn[0], knb + (ok0 ? k0 : 0), ok0);
    ldg_pred_u16(nn[1], knb + (ok1 ? k1 : 0), ok1);
    ldg_pred_u16(nn[2], vnb + (ok0 ? k0 : 0), ok0);
    ldg_pred_u16(nn[3], vnb + (ok1 ? k1 : 0), ok1);
  };
  uint32_t ka[8][4];                 // A fragments of the next S^T (k-step ks: keys g / g + 8, columns 2q.. / 2q + 8..)
  float kn0 = 0.f, kn1 = 0.f, vn0 = 0.f, vn1 = 0.f;
  auto unpack_k = [&](const uint4 (&c)[2], const unsigned short (&nn)[4]) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const uint32_t wd[4] = {c[e].x, c[e].y, c[e].z, c[e].w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t x = wd[i];
        const uint32_t r[4] = {cfix(lopm(x << 4)), cfix(lopm(x >> 4)), cfix(lopm(x)), cfix(lopm(x >> 8))};
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) ka[(4 * i + rr) >> 1][((4 * i + rr) & 1) * 2 + e] = r[rr];
      }
    }
    // -inf * k stays -inf for masked keys (invalid keys have k = 0)
    kn0 = fmaxf(__fmul_rn(__half2float(__ushort_as_half(nn[0])), kscale), 1.0e-30f);
    kn1 = fmaxf(__fmul_rn(__half2float(__ushort_as_half(nn[1])), kscale), 1.0e-30f);
    vn0 = __half2float(__ushort_as_half(nn[2]));
    vn1 = __half2float(__ushort_as_half(nn[3]));
  };
  // V: thread = key un, 32-byte half uh (as the main kernel); 2 steps ahead, 2 slots
  const int un = tid >> 1, uh = tid & 1;
  const uint8_t* vcb = VC + kv * svc0 + 32 * uh;
  uint4 rv[2][2];
  auto loadv = [&](int it, uint4 (&c)[2]) {
    const int key = j0 + it * BN + un;
    const int64_t o64 = static_cast<int64_t>(key < j1 ? key : 0) * 64;
    c[0] = ldg_nc(vcb + o64); c[1] = ldg_nc(vcb + o64 + 16);
  };
  uint32_t saddr[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) saddr[i] = un * 128 + (((4 * uh + i) ^ (un & 7)) << 4);

  float s[N / 2];                    // S^T accumulator: s[4i + e] = (key g, col 8i + 2q + e), s[4i + 2 + e] = key g + 8
  float o[2][N / 2];                 // O^T accumulators (dims 64 hh + 16 w + g (+8), cols as s)
  float mr[NC], lr[NC], ts[NC];      // per column c = 2i + e: running max, running sum, this tile's partial sum
  uint32_t pp[NI][2];                // packed p * vnorm (FP16): pp[i][h] = key g + 8h, cols 8i + 2q, + 1
#pragma unroll
  for (int i = 0; i < N / 2; ++i) { o[0][i] = 0.f; o[1][i] = 0.f; }
#pragma unroll
  for (int c = 0; c < NC; ++c) { mr[c] = -1.0e20f; lr[c] = 0.f; }

  auto issue_s = [&]() {
    const uint64_t dQ = gdesc(sbase + C::QOFF, 16, 1024);
#pragma unroll
    for (int ks = 0; ks < 8; ++ks)
      kt_s<N>(s, ka[ks], dQ + static_cast<uint64_t>(((ks >> 2) * (N * 128) + (ks & 3) * 32) >> 4), ks > 0);
  };
  auto issue_o = [&](int b) {
    const uint64_t dP = gdesc(sbase + C::POFF + b * C::PTB, 16, 1024);
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const uint64_t dV = gdesc(sbase + C::VOFF + b * TILE + hh * (BN * 128), BN * 128, 1024);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks)
        kt_o<N>(o[hh], dV + static_cast<uint64_t>((ks * 2048) >> 4), dP + static_cast<uint64_t>((ks * 32) >> 4));
    }
  };
  auto mask = [&](int it) {
    const int jb = j0 + it * BN;
    if (jb + BN - 1 <= L0 && jb + BN - 1 < j1) return;
    const int p0 = jb + kr0, p1 = p0 + 8;
#pragma unroll
    for (int i = 0; i < NI; ++i)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int lim = L0 + (8 * i + 2 * q + e) / G;
        if (!(p0 <= lim && p0 < j1)) s[4 * i + e] = -INFINITY;
        if (!(p1 <= lim && p1 < j1)) s[4 * i + 2 + e] = -INFINITY;
      }
  };
  auto probs = [&]() -> float {       // P, ts from s and mr; returns this thread's max partial sum
    float tm = 0.f;
#pragma unroll
    for (int i = 0; i < NI; ++i) {
      float a[2], b[2];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int c = 2 * i + e;
        a[e] = ex2(__fmaf_rn(s[4 * i + e], kn0, -mr[c]));
        b[e] = ex2(__fmaf_rn(s[4 * i + 2 + e], kn1, -mr[c]));
        ts[c] = __fadd_rn(a[e], b[e]);
        tm = fmaxf(tm, ts[c]);
      }
      pp[i][0] = pack(__fmul_rn(a[0], vn0), __fmul_rn(a[1], vn0));
      pp[i][1] = pack(__fmul_rn(b[0], vn1), __fmul_rn(b[1], vn1));
    }
    return tm;
  };
  auto store_p = [&](int b) {
    const int jm = lane >> 3, k = lane & 7, h = jm & 1;
    const uint32_t pb = sbase + C::POFF + b * C::PTB + ((((2 * w + h) ^ k)) << 4);
    if constexpr (NI == 1) {
      stsm2(pb + k * 128, pp[0][0], pp[0][1]);
    } else {
#pragma unroll
      for (int i = 0; i < NI; i += 2) stsm4t(pb + (8 * (i + (jm >> 1)) + k) * 128, pp[i][0], pp[i][1], pp[i + 1][0], pp[i + 1][1]);
    }
  };
  auto slow = [&](int b) {           // CTA-wide exact column max of this tile; rescale; recompute P
    float mx[NC];
#pragma unroll
    for (int i = 0; i < NI; ++i)
#pragma unroll
      for (int e = 0; e < 2; ++e)
        mx[2 * i + e] = fmaxf(__fmul_rn(s[4 * i + e], kn0), __fmul_rn(s[4 * i + 2 + e], kn1));
#pragma unroll
    for (int c = 0; c < NC; ++c) {
      mx[c] = fmaxf(mx[c], __shfl_xor_sync(0xffffffffu, mx[c], 4));
      mx[c] = fmaxf(mx[c], __shfl_xor_sync(0xffffffffu, mx[c], 8));
      mx[c] = fmaxf(mx[c], __shfl_xor_sync(0xffffffffu, mx[c], 16));
    }
    if (g == 0) {
#pragma unroll
      for (int i = 0; i < NI; ++i)
#pragma unroll
        for (int e = 0; e < 2; ++e) sR[w * N + 8 * i + 2 * q + e] = mx[2 * i + e];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < NI; ++i)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int c = 2 * i + e, col = 8 * i + 2 * q + e;
        const float v = fmaxf(fmaxf(sR[col], sR[N + col]), fmaxf(sR[2 * N + col], sR[3 * N + col]));
        const float n = fmaxf(fmaxf(mr[c], v), -1.0e20f);
        const float al = ex2(__fsub_rn(mr[c], n));
        mr[c] = n;
        lr[c] = __fmul_rn(lr[c], al);
        o[0][4 * i + e] = __fmul_rn(o[0][4 * i + e], al); o[0][4 * i + 2 + e] = __fmul_rn(o[0][4 * i + 2 + e], al);
        o[1][4 * i + e] = __fmul_rn(o[1][4 * i + e], al); o[1][4 * i + 2 + e] = __fmul_rn(o[1][4 * i + 2 + e], al);
      }
    probs();
    store_p(b);
    fence_async_smem();
    __syncthreads();
  };

  // ---- prologue: K_0 in ka; K_1, K_2, V_0, V_1 in registers
  loadk(0, rk[0], rn[0]);
  loadk(1, rk[1], rn[1]);
  loadv(0, rv[0]);
  loadv(1, rv[1]);
  unpack_k(rk[0], rn[0]);
  loadk(2, rk[0], rn[0]);
  fence_async_smem();
  __syncthreads();

  // step j: issue S_j, O_{j-1} | stage V_j, prefetch V_{j+2} | wait S | softmax_j | wait O | store P_j |
  //         barrier (+ CTA-wide overflow vote; rare exact-max path) | l += ts | unpack K_{j+1}, prefetch K_{j+3}
  auto step = [&](auto par_c, int j) {
    constexpr int PAR = decltype(par_c)::value;
#pragma unroll
    for (int i = 0; i < N / 2; ++i) { freg(s[i]); freg(o[0][i]); freg(o[1][i]); }
    wg_fence();
    issue_s();
    wg_commit();
    wg_fence();
    issue_o(PAR ^ 1);
    wg_commit();
    unpack_store(sbase + C::VOFF + PAR * TILE, saddr, rv[PAR]);
    loadv(j + 2, rv[PAR]);
    wg_wait<1>();
#pragma unroll
    for (int i = 0; i < N / 2; ++i) freg(s[i]);
    mask(j);
    const float tm = probs();
    const bool bad = !(__fmul_rn(tm, fmaxf(vn0, vn1)) <= 16384.f);
    wg_wait<0>();
#pragma unroll
    for (int i = 0; i < N / 2; ++i) { freg(o[0][i]); freg(o[1][i]); }
    store_p(PAR);
    fence_async_smem();
    if (__syncthreads_or(bad)) slow(PAR);
#pragma unroll
    for (int c = 0; c < NC; ++c) lr[c] = __fadd_rn(lr[c], ts[c]);
    unpack_k(rk[PAR ^ 1], rn[PAR ^ 1]);
    loadk(j + 3, rk[PAR ^ 1], rn[PAR ^ 1]);
  };
  for (int j = 0; j < nst; j += 2) {
    step(IntC<0>{}, j);
    if (j + 1 < nst) step(IntC<1>{}, j + 1);
  }
#pragma unroll
  for (int i = 0; i < N / 2; ++i) { freg(o[0][i]); freg(o[1][i]); }
  wg_fence();
  issue_o((nst + 1) & 1);            // O_{nst-1} (nst = 0: the zeroed buffer 1)
  wg_commit();
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < N / 2; ++i) { freg(o[0][i]); freg(o[1][i]); }

  // ---- epilogue: column sums across the 8 key lanes and 4 warps (fixed order), partial outputs
#pragma unroll
  for (int c = 0; c < NC; ++c) {
    lr[c] = __fadd_rn(lr[c], __shfl_xor_sync(0xffffffffu, lr[c], 4));
    lr[c] = __fadd_rn(lr[c], __shfl_xor_sync(0xffffffffu, lr[c], 8));
    lr[c] = __fadd_rn(lr[c], __shfl_xor_sync(0xffffffffu, lr[c], 16));
  }
  __syncthreads();
  if (g == 0) {
#pragma unroll
    for (int i = 0; i < NI; ++i)
#pragma unroll
      for (int e = 0; e < 2; ++e) sR[w * N + 8 * i + 2 * q + e] = lr[2 * i + e];
  }
  __syncthreads();
  const int64_t ob = (static_cast<int64_t>(kv) * NS + split) * ROWS;
  if (w == 0 && g == 0) {
#pragma unroll
    for (int i = 0; i < NI; ++i)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int col = 8 * i + 2 * q + e;
        PM[ob + col] = mr[2 * i + e];
        PL[ob + col] = __fadd_rn(__fadd_rn(sR[col], sR[N + col]), __fadd_rn(sR[2 * N + col], sR[3 * N + col]));
      }
  }
#pragma unroll
  for (int hh = 0; hh < 2; ++hh)
#pragma unroll
    for (int i = 0; i < NI; ++i)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float* p = PO + (ob + 8 * i + 2 * q + e) * D + 64 * hh + 16 * w + g;
        p[0] = __fmul_rn(o[hh][4 * i + e], vscale);
        p[8] = __fmul_rn(o[hh][4 * i + 2 + e], vscale);
      }
}

template <int N>
void kt_launch(torch::Tensor qh, torch::Tensor kc, torch::Tensor kn, torch::Tensor vc, torch::Tensor vn,
               torch::Tensor pm, torch::Tensor pl, torch::Tensor po, torch::Tensor length, int T, int split_len,
               int NS, int G, float ks, float vs) {
  auto kern = kt_kernel<N>;
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, KtCfg<N>::SMEM));
    attr = true;
  }
  dim3 grid(NS, kc.size(0));
  kern<<<grid, NTHR, KtCfg<N>::SMEM, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __half*>(qh.data_ptr()), kc.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(kn.data_ptr()), vc.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(vn.data_ptr()), pm.data_ptr<float>(), pl.data_ptr<float>(),
      po.data_ptr<float>(), length.data_ptr<int64_t>(), kc.stride(0), kn.stride(0), vc.stride(0), vn.stride(0), T,
      split_len, NS, G, ks, vs);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

void kt_partial(torch::Tensor qh, torch::Tensor kc, torch::Tensor kn, torch::Tensor vc, torch::Tensor vn,
                torch::Tensor pm, torch::Tensor pl, torch::Tensor po, torch::Tensor length, int64_t T,
                int64_t split_len, int64_t NS, int64_t G, double kscale, double vscale) {
  const c10::cuda::CUDAGuard guard(qh.device());
  const float ks = static_cast<float>(kscale), vs = static_cast<float>(vscale);
  const int r = static_cast<int>(T * G);
  TORCH_CHECK(r >= 1 && r <= ROWS, "kt_partial: T * G in [1, 64]");
#define KT_ARGS qh, kc, kn, vc, vn, pm, pl, po, length, T, split_len, NS, G, ks, vs
  if (r <= 8) kt_launch<8>(KT_ARGS);
  else if (r <= 16) kt_launch<16>(KT_ARGS);
  else if (r <= 32) kt_launch<32>(KT_ARGS);
  else kt_launch<64>(KT_ARGS);
#undef KT_ARGS
}
"""

_KT_CPP = """
#include <torch/extension.h>
void kt_partial(torch::Tensor qh, torch::Tensor kc, torch::Tensor kn, torch::Tensor vc, torch::Tensor vn,
                torch::Tensor pm, torch::Tensor pl, torch::Tensor po, torch::Tensor length, int64_t T,
                int64_t split_len, int64_t NS, int64_t G, double kscale, double vscale);
"""

KT_NS = (8, 16, 32, 64)


def kt_n(t, g):
    """Tile width (columns = query rows) of the kt kernel for T * G rows."""
    return next(n for n in KT_NS if t * g <= n)


def kt_minb(n):
    return 3 if n <= 16 else 2


def _wg_fn_ssa(name, n):
    """wgmma m64n{n}k16 f32 += f16 (A SMEM descriptor, MN-major / transposed) x f16 (B SMEM descriptor, K-major)."""
    nd = n // 2
    d = ",".join(f"%{i}" for i in range(nd))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
    asm = (f'"{{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n'
           f'wgmma.mma_async.sync.aligned.m64n{n}k16.f32.f16.f16 {{{d}}}, %{nd}, %{nd + 1}, p, 1, 1, 1, 0;\\n}}\\n"')
    return f"""
__device__ __forceinline__ void {name}(float (&d)[{nd}], uint64_t da, uint64_t db) {{
  asm volatile({asm}
      : {outs}
      : "l"(da), "l"(db));
}}
"""


def kt_source():
    fns = "".join(_wg_fn(f"kt_s{n}", n, 0) + _wg_fn_ssa(f"kt_o{n}", n) for n in KT_NS)
    disp_s = " else ".join(f"if constexpr (N == {n}) kt_s{n}(d, a, desc, acc);" for n in KT_NS)
    disp_o = " else ".join(f"if constexpr (N == {n}) kt_o{n}(d, da, db);" for n in KT_NS)
    fns += (f"template <int N> __device__ __forceinline__ void kt_s(float (&d)[N / 2], const uint32_t (&a)[4], "
            f"uint64_t desc, int acc) {{ {disp_s} }}\n"
            f"template <int N> __device__ __forceinline__ void kt_o(float (&d)[N / 2], uint64_t da, uint64_t db) "
            f"{{ {disp_o} }}\n")
    head = _CUDA_SRC.split("template <bool B> struct BoolC")[0].replace("@@WGMMA_FNS@@", "")
    return (head + "template <int I> struct IntC { static constexpr int value = I; };\n"
            + _KT_SRC.replace("@@KT_FNS@@", fns))


def kt_perm(d=128):
    """kt kernel column c (of Q) holds rotated dim kt_perm()[c]: thread q's A fragments of k-step ks hold columns
    16 ks + 8 slot + 2 q + e, filled from code word i = m >> 2 (m = 2 ks + slot) of its 16 bytes [16 q, 16 q + 16), half
    r = m & 3 of the unpack (lo nibbles of bytes (0, 2), (1, 3), hi nibbles of (0, 2), (1, 3))."""
    assert d == 128
    out = []
    for c in range(d):
        ks, wi = divmod(c, 16)
        slot, qq, e = wi // 8, (wi % 8) // 2, wi % 2
        m = 2 * ks + slot
        i, r = m >> 2, m & 3
        b0 = 16 * qq + 4 * i
        dims = [(b0, b0 + 2), (b0 + 1, b0 + 3), (64 + b0, 66 + b0), (65 + b0, 67 + b0)][r]
        out.append(dims[e])
    assert sorted(out) == list(range(d))
    return torch.tensor(out)


_KT_EXT = {}
_KT_ROT = {}


def _kt_ext(device):
    cap = torch.cuda.get_device_capability(device)
    if cap not in _KT_EXT:
        if cap != (9, 0):
            raise RuntimeError("wg_read_v2 kt needs sm_90 (Hopper wgmma)")
        from torch.utils.cpp_extension import load_inline
        verbose = bool(os.environ.get("WG_V2_VERBOSE"))
        flags = ["-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a", "-fmad=false", "-lineinfo"]
        if verbose:
            flags.append("--ptxas-options=-v")
        _KT_EXT[cap] = load_inline(name="bb_wg_read_v2_kt1", cpp_sources=_KT_CPP, cuda_sources=kt_source(),
                                   functions=["kt_partial"], extra_cuda_cflags=flags, verbose=verbose)
    return _KT_EXT[cap]


def _kt_rot(rot):
    key = (rot.data_ptr(), str(rot.device))
    if key not in _KT_ROT:
        _KT_ROT[key] = rot.float()[:, kt_perm(rot.shape[0]).to(rot.device)].contiguous()
    return _KT_ROT[key]


def kt_enabled():
    return os.environ.get("WG_V2_KT", "0") == "1"


# ---------------------------------------------------------------------------------------------------------------
# "wg3" read (env WG_V2_WG3=1; plain causal and PATHS calls; tree-mask / harvest calls, and caches whose code / norm
# rows are not 16-byte aligned, fall back to the build above). Same KV layout and writers as every other build.
# Not row-invariant and not bit-identical to wg_read (stale-max softmax, as FAST). Same math: exact softmax over every
# key, FP16 operands, FP32 accumulation, p * vnorm formed in FP32 and rounded once to FP16 (as the exact build).
# The wg2 schedule (64 rows x 64 keys per step, rows on M) cut to <= 168 registers so 3 CTAs (12 warps) fit per SM:
#   * Q and P are SMEM operands (SS-form wgmma for both GEMMs): no Q / P A-fragment registers.
#   * raw K codes + both norms and V codes stream through 2-stage rings filled by the bulk-copy (TMA) engine
#     (cp.async.bulk + mbarrier, one thread issues), so no global-load registers or address math per key. Tiles that
#     hold a key >= L0 (the last 1-2 per head; one virtual iteration per path with PATHS) are filled by per-thread
#     loads instead (remapped slots; invalid keys zeroed) and masked.
#   * single K / V FP16 tiles: per step, S_j and O_{j-1} issue together and softmax_j runs under O_{j-1}; the P_j
#     store and the K_{j+1} / V_j unpacks run after both retire (two barriers per step). The other two CTAs on the SM
#     fill the tensor-pipe gaps.
#   * overflow guard of the stale running max: a row recomputes its tile with the exact max when its partial sum
#     times the tile's max V norm could leave FP16 (> 2^15), or is inf / NaN.
# ---------------------------------------------------------------------------------------------------------------
_W3_SRC = r"""
__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
__device__ __forceinline__ void mbar_expect(uint32_t a, uint32_t tx) {
  asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(a), "r"(tx) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
  asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(a) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t ph) {
  asm volatile("{\n.reg .pred P1;\nW3W:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@P1 bra W3D;\n"
               "bra W3W;\nW3D:\n}\n" :: "r"(a), "r"(ph) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t mb) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(mb) : "memory");
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
  return r;
}
__device__ __forceinline__ unsigned short lds16(uint32_t a) {
  unsigned short r; asm volatile("ld.shared.u16 %0, [%1];\n" : "=h"(r) : "r"(a)); return r;
}
__device__ __forceinline__ void sts16(uint32_t a, unsigned short v) {
  asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(a), "h"(v) : "memory");
}

// SMEM (from a 1024-aligned base): Q, K, V FP16 tiles (16 KB each, 128B swizzle), P tile (8 KB), K ring (2 stages of
// codes [BN][64 B] + K norms [BN] + V norms [BN], raw fp16), V ring (2 x codes), staged norms, max V norms, mbarriers.
constexpr int W3_Q = 0, W3_K = TILE, W3_V = 2 * TILE, W3_P = 3 * TILE;
constexpr int W3_KRS = BN * 64 + 4 * BN;
constexpr int W3_KR = W3_P + PT;
constexpr int W3_VR = W3_KR + 2 * W3_KRS;
constexpr int W3_N = W3_VR + 2 * BN * 64;       // float [2 parity][2][BN]: K norm * kscale (>= 1e-30), V norm
constexpr int W3_VM = W3_N + 2 * 2 * BN * 4;    // uint [2 parity][4 warps]: max |V norm| (float bits; NaN is largest)
constexpr int W3_MB = W3_VM + 2 * 4 * 4;        // mbarriers: K ring [2], V ring [2]
constexpr int W3_SMEM = W3_MB + 4 * 8 + 1024;
static_assert(W3_SMEM <= 76800, "wg3: 3 CTAs / SM need <= 75 KB of SMEM each");

template <bool PATHS>
__global__ void __launch_bounds__(NTHR, 3)
wg3_kernel(const __half* __restrict__ Q, const uint8_t* __restrict__ KC, const __half* __restrict__ KN,
           const uint8_t* __restrict__ VC, const __half* __restrict__ VN, const int* __restrict__ PI,
           float* __restrict__ PM, float* __restrict__ PL, float* __restrict__ PO, const int64_t* __restrict__ LP,
           int64_t skc0, int64_t skn0, int64_t svc0, int64_t svn0, int T, int split_len, int NS, int G,
           float kscale, float vscale) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t sraw = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  uint8_t* gsm = smem_raw + (sbase - sraw);
  float* sN = reinterpret_cast<float*>(gsm + W3_N);
  uint32_t* sVm = reinterpret_cast<uint32_t*>(gsm + W3_VM);
  const uint32_t mbK = sbase + W3_MB, mbV = mbK + 16;

  const int split = blockIdx.x, kv = blockIdx.y;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const int L0 = static_cast<int>(LP[0]);
  const int j0 = split * split_len;
  const int j1 = min(j0 + split_len, L0 + T);
  const int nst = j1 > j0 ? (j1 - j0 + BN - 1) / BN : 0;
  const int r0 = 16 * w + g, r1 = r0 + 8;
  const int t0 = r0 / G, t1 = r1 / G;
  const int lim0 = L0 + t0, lim1 = L0 + t1;
  const bool wact = !WG2_ROWSKIP || (16 * w) / G < T;     // warp-uniform: does this warp own any real row?
  // tiles [0, itb) hold only keys < L0 (bulk-copied, unmasked); each later tile runs once per path with PATHS
  const int itb = min(nst, L0 >= j0 ? (L0 - j0) / BN : 0);
  const int nv = PATHS ? itb + (nst - itb) * __ldg(PI) : nst;
  auto vmap = [&](int v, int& it, int& p) {
    if (!PATHS || v < itb) { it = v; p = -1; }
    else { const int np = __ldg(PI), w2 = v - itb; it = itb + w2 / np; p = w2 - (w2 / np) * np; }
  };

  // ---- ring producers. Thread (un, uh) = key un, code bytes [32 uh, 32 uh + 32) (and uh = 0: K norm, 1: V norm).
  const int un = tid >> 1, uh = tid & 1;
  const uint8_t* kcb = KC + kv * skc0;
  const uint8_t* vcb = VC + kv * svc0;
  const unsigned short* knb = reinterpret_cast<const unsigned short*>(KN + kv * skn0);
  const unsigned short* vnb = reinterpret_cast<const unsigned short*>(VN + kv * svn0);
  auto slot_of = [&](int vi, int& sl) -> bool {          // cache slot of key un in virtual iteration vi
    int it, p;
    vmap(vi, it, p);
    const int key = j0 + it * BN + un;
    sl = key;
    if constexpr (PATHS) {
      if (p >= 0 && key >= L0) {
        const int rel = key - L0;
        sl = rel < __ldg(PI + 33 + p) ? L0 + __ldg(PI + 49 + 16 * p + rel) : -1;
      }
    }
    return key < j1 && sl >= 0;
  };
  auto fill_k = [&](int vi) {                            // block vi -> K ring stage vi & 1
    const uint32_t st = sbase + W3_KR + (vi & 1) * W3_KRS, mb = mbK + 8 * (vi & 1);
    if (vi < itb) {
      if (tid == 0) {
        const int64_t key = j0 + static_cast<int64_t>(vi) * BN;
        mbar_expect(mb, W3_KRS);
        bulk_g2s(st, kcb + key * 64, BN * 64, mb);
        bulk_g2s(st + BN * 64, knb + key, BN * 2, mb);
        bulk_g2s(st + BN * 66, vnb + key, BN * 2, mb);
      }
    } else {
      int sl;
      const bool ok = slot_of(vi, sl);
      uint4 c0 = make_uint4(0u, 0u, 0u, 0u), c1 = c0;
      unsigned short nn = 0;
      if (ok) {
        c0 = ldg_nc(kcb + static_cast<int64_t>(sl) * 64 + 32 * uh);
        c1 = ldg_nc(kcb + static_cast<int64_t>(sl) * 64 + 32 * uh + 16);
        nn = __ldg((uh ? vnb : knb) + sl);
      }
      sts128(st + un * 64 + 32 * uh, c0);
      sts128(st + un * 64 + 32 * uh + 16, c1);
      sts16(st + BN * 64 + uh * BN * 2 + un * 2, nn);
      if (tid == 0) mbar_arrive(mb);       // read only after the step's closing barrier
    }
  };
  auto fill_v = [&](int vi) {                            // block vi -> V ring stage vi & 1
    const uint32_t st = sbase + W3_VR + (vi & 1) * (BN * 64), mb = mbV + 8 * (vi & 1);
    if (vi < itb) {
      if (tid == 0) {
        mbar_expect(mb, BN * 64);
        bulk_g2s(st, vcb + (j0 + static_cast<int64_t>(vi) * BN) * 64, BN * 64, mb);
      }
    } else {
      int sl;
      const bool ok = slot_of(vi, sl);
      uint4 c0 = make_uint4(0u, 0u, 0u, 0u), c1 = c0;
      if (ok) {
        c0 = ldg_nc(vcb + static_cast<int64_t>(sl) * 64 + 32 * uh);
        c1 = ldg_nc(vcb + static_cast<int64_t>(sl) * 64 + 32 * uh + 16);
      }
      sts128(st + un * 64 + 32 * uh, c0);
      sts128(st + un * 64 + 32 * uh + 16, c1);
      if (tid == 0) mbar_arrive(mb);
    }
  };

  // ---- ring consumers: unpack to the FP16 tiles (as the main kernel), stage the norms of block vi in parity vi & 1
  uint32_t saddr[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) saddr[i] = un * 128 + (((4 * uh + i) ^ (un & 7)) << 4);
  auto unpack_k = [&](int vi) {
    const uint32_t st = sbase + W3_KR + (vi & 1) * W3_KRS;
    mbar_wait(mbK + 8 * (vi & 1), (vi >> 1) & 1);
    uint4 c[2];
    c[0] = lds128(st + un * 64 + 32 * uh);
    c[1] = lds128(st + un * 64 + 32 * uh + 16);
    const unsigned short nr = lds16(st + BN * 64 + uh * BN * 2 + un * 2);
    unpack_store(sbase + W3_K, saddr, c);
    float nf = __half2float(__ushort_as_half(nr));
    if (!uh) nf = fmaxf(__fmul_rn(nf, kscale), 1.0e-30f);  // -inf * k stays -inf for masked keys (zeroed norms)
    sN[(vi & 1) * 2 * BN + uh * BN + un] = nf;
    const uint32_t mx = __reduce_max_sync(0xffffffffu, uh ? __float_as_uint(fabsf(nf)) : 0u);
    if (lane == 0) sVm[(vi & 1) * 4 + w] = mx;
  };
  auto unpack_v = [&](int vi) {
    const uint32_t st = sbase + W3_VR + (vi & 1) * (BN * 64);
    mbar_wait(mbV + 8 * (vi & 1), (vi >> 1) & 1);
    uint4 c[2];
    c[0] = lds128(st + un * 64 + 32 * uh);
    c[1] = lds128(st + un * 64 + 32 * uh + 16);
    unpack_store(sbase + W3_V, saddr, c);
  };

  float o[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) o[i] = 0.f;
  float s[32];
  uint32_t pa[4][4];                 // P (p * vnorm, FP16) of the softmax'ed block, A-fragment order
  float m0 = -1.0e20f, m1 = -1.0e20f, l0 = 0.f, l1 = 0.f;
  float a0 = 1.f, a1 = 1.f;          // O rescale of the softmax'ed block (applied before its O wgmma)

  auto issue_s = [&]() {
    const uint64_t dQ = gdesc(sbase + W3_Q, 16, 1024), dK = gdesc(sbase + W3_K, 16, 1024);
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const uint64_t off = static_cast<uint64_t>(((ks >> 2) * (BN * 128) + (ks & 3) * 32) >> 4);
      wgmma_s_ss(s, dQ + off, dK + off, ks > 0);
    }
  };
  auto issue_o = [&]() {
    const uint64_t dP = gdesc(sbase + W3_P, 16, 1024), dV = gdesc(sbase + W3_V, BN * 128, 1024);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks)
      wgmma_o_ss(o, dP + static_cast<uint64_t>((ks * 32) >> 4), dV + static_cast<uint64_t>((ks * 2048) >> 4), 1);
  };
  auto rescale_o = [&]() {
    if (__any_sync(0xffffffffu, a0 != 1.f || a1 != 1.f)) {
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        o[4 * j + 0] = __fmul_rn(o[4 * j + 0], a0); o[4 * j + 1] = __fmul_rn(o[4 * j + 1], a0);
        o[4 * j + 2] = __fmul_rn(o[4 * j + 2], a1); o[4 * j + 3] = __fmul_rn(o[4 * j + 3], a1);
      }
    }
  };

  // softmax of virtual iteration vj (S in s): p = ex2(fma(s, k, -m)) with the running max m; P = FP16(p * vnorm)
  auto softmax = [&](auto main_c, int vj) {
    constexpr bool MAIN = decltype(main_c)::value;      // block below L0: every key visible to every row
    a0 = 1.f; a1 = 1.f;
    if (!wact) {
#pragma unroll
      for (int i = 0; i < 16; ++i) pa[i >> 2][i & 3] = 0u;
      return;
    }
    const float* nK = sN + (vj & 1) * 2 * BN;
    const float* nV = nK + BN;
    if constexpr (!MAIN) {
      int it, pp;
      vmap(vj, it, pp);
      const int jb = j0 + it * BN;
      const bool full = (!PATHS || pp < 0) && jb + BN - 1 <= L0 && jb + BN - 1 < j1;
      if (!full) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int pos = jb + 8 * j + 2 * q + e;
            bool v0, v1;
            if (PATHS && pp >= 0) {
              const int own0 = t0 < T ? __ldg(PI + 1 + t0) : -1, own1 = t1 < T ? __ldg(PI + 1 + t1) : -1;
              const int dep0 = t0 < T ? __ldg(PI + 17 + t0) : 0, dep1 = t1 < T ? __ldg(PI + 17 + t1) : 0;
              v0 = own0 == pp && pos < j1 && pos - L0 <= dep0;
              v1 = own1 == pp && pos < j1 && pos - L0 <= dep1;
            } else {
              v0 = pos <= lim0 && pos < j1;
              v1 = pos <= lim1 && pos < j1;
            }
            if (!v0) s[4 * j + e] = -INFINITY;
            if (!v1) s[4 * j + 2 + e] = -INFINITY;
          }
      }
    }
    const uint4 vm4 = *reinterpret_cast<const uint4*>(sVm + (vj & 1) * 4);
    const float vmax = __uint_as_float(max(max(vm4.x, vm4.y), max(vm4.z, vm4.w)));
    float ta0 = 0.f, tb0 = 0.f, ta1 = 0.f, tb1 = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float2 kk = *reinterpret_cast<const float2*>(nK + 8 * j + 2 * q);
      const float2 vv = *reinterpret_cast<const float2*>(nV + 8 * j + 2 * q);
      const float p00 = ex2(__fmaf_rn(s[4 * j + 0], kk.x, -m0)), p01 = ex2(__fmaf_rn(s[4 * j + 1], kk.y, -m0));
      const float p10 = ex2(__fmaf_rn(s[4 * j + 2], kk.x, -m1)), p11 = ex2(__fmaf_rn(s[4 * j + 3], kk.y, -m1));
      ta0 = __fadd_rn(ta0, p00); tb0 = __fadd_rn(tb0, p01);
      ta1 = __fadd_rn(ta1, p10); tb1 = __fadd_rn(tb1, p11);
      pa[j >> 1][(j & 1) * 2 + 0] = pack(__fmul_rn(p00, vv.x), __fmul_rn(p01, vv.y));
      pa[j >> 1][(j & 1) * 2 + 1] = pack(__fmul_rn(p10, vv.x), __fmul_rn(p11, vv.y));
    }
    float ts0 = __fadd_rn(ta0, tb0), ts1 = __fadd_rn(ta1, tb1);
    // every p * vnorm of a row is <= its partial sum times the tile's max V norm: keep that <= 2^15 (finite FP16)
    constexpr float PMAX = 32768.f;
    int f0 = !(__fmul_rn(ts0, vmax) <= PMAX), f1 = !(__fmul_rn(ts1, vmax) <= PMAX);
    if (__any_sync(0xffffffffu, f0 | f1)) {
      float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float2 kk = *reinterpret_cast<const float2*>(nK + 8 * j + 2 * q);
        mx0 = fmaxf(mx0, fmaxf(__fmul_rn(s[4 * j + 0], kk.x), __fmul_rn(s[4 * j + 1], kk.y)));
        mx1 = fmaxf(mx1, fmaxf(__fmul_rn(s[4 * j + 2], kk.x), __fmul_rn(s[4 * j + 3], kk.y)));
      }
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
      f0 |= __shfl_xor_sync(0xffffffffu, f0, 1); f1 |= __shfl_xor_sync(0xffffffffu, f1, 1);
      f0 |= __shfl_xor_sync(0xffffffffu, f0, 2); f1 |= __shfl_xor_sync(0xffffffffu, f1, 2);
      // one row (r) of this thread with the tile's exact max: p <= 1, so p * vnorm <= vnorm (finite)
      auto row = [&](auto r_c, float nm) -> float {
        constexpr int r = decltype(r_c)::value;
        float ta = 0.f, tb = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float2 kk = *reinterpret_cast<const float2*>(nK + 8 * j + 2 * q);
          const float2 vv = *reinterpret_cast<const float2*>(nV + 8 * j + 2 * q);
          const float x0 = ex2(__fmaf_rn(s[4 * j + 2 * r + 0], kk.x, nm));
          const float x1 = ex2(__fmaf_rn(s[4 * j + 2 * r + 1], kk.y, nm));
          ta = __fadd_rn(ta, x0); tb = __fadd_rn(tb, x1);
          pa[j >> 1][(j & 1) * 2 + r] = pack(__fmul_rn(x0, vv.x), __fmul_rn(x1, vv.y));
        }
        return __fadd_rn(ta, tb);
      };
      if (f0) {
        const float n0 = fmaxf(fmaxf(m0, mx0), -1.0e20f);
        a0 = ex2(__fsub_rn(m0, n0)); m0 = n0;
        ts0 = row(IntC<0>{}, -m0);
      }
      if (f1) {
        const float n1 = fmaxf(fmaxf(m1, mx1), -1.0e20f);
        a1 = ex2(__fsub_rn(m1, n1)); m1 = n1;
        ts1 = row(IntC<1>{}, -m1);
      }
    }
    l0 = __fadd_rn(__fmul_rn(l0, a0), ts0);
    l1 = __fadd_rn(__fmul_rn(l1, a1), ts1);
  };
  auto store_p = [&]() {             // P fragments -> P tile (128B swizzle, K-major A operand of the O wgmma)
    const int mi = lane >> 3, rr = lane & 7;
    const uint32_t rowa = sbase + W3_P + (16 * w + (mi & 1) * 8 + rr) * 128;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
      stsm4(rowa + (((2 * kk + (mi >> 1)) ^ rr) << 4), pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3]);
  };

  // ---- prologue: barriers; blocks 0, 1 in flight; Q tile; V / P tiles zeroed (step 0 runs O += 0 * 0); K_0 unpacked
  if (tid == 0) {
    mbar_init(mbK, 1); mbar_init(mbK + 8, 1); mbar_init(mbV, 1); mbar_init(mbV + 8, 1);
    mbar_fence_init();
  }
  __syncthreads();
  if (nv > 0) { fill_k(0); fill_v(0); }
  if (nv > 1) { fill_k(1); fill_v(1); }
  {
    const __half* qb = Q + static_cast<int64_t>(kv) * ROWS * D;
    for (int c = tid; c < ROWS * 16; c += NTHR) {
      const int row = c >> 4, ch = c & 15;
      sts128(sbase + W3_Q + (ch >> 3) * (ROWS * 128) + row * 128 + (((ch & 7) ^ (row & 7)) << 4),
             *reinterpret_cast<const uint4*>(qb + row * D + ch * 8));
    }
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    for (int c = tid; c < (TILE + PT) / 16; c += NTHR) sts128(sbase + W3_V + c * 16, z);
  }
  __syncthreads();
  if (nv > 0) unpack_k(0);
  fence_async_smem();
  __syncthreads();

  // step vi (K_vi in the K tile + norms vi staged; P_{vi-1}, V_{vi-1} in the P / V tiles):
  //   O *= alpha_{vi-1} | issue S_vi, O += P_{vi-1} V_{vi-1} | refill rings (K block vi + 2, V block vi + 1) |
  //   wait S | softmax_vi | wait O | barrier | store P_vi, unpack K_{vi+1} (+ norms), V_vi | fence + barrier
  // Each warp's wgmma.wait only covers its own 16 rows, while every warp's slice reads all of the K / V tiles: the
  // first barrier keeps a fast warp from overwriting them under a slower warp's GEMM.
  auto step = [&](auto main_c, int vi) {
    rescale_o();
#pragma unroll
    for (int i = 0; i < 64; ++i) freg(o[i]);
#pragma unroll
    for (int i = 0; i < 32; ++i) freg(s[i]);
    wg_fence();
    issue_s();
    wg_commit();
    issue_o();
    wg_commit();
    // ring stages of blocks vi (K) and vi - 1 (V) were consumed before the last barrier
    if (vi + 2 < nv) fill_k(vi + 2);
    if (vi >= 1 && vi + 1 < nv) fill_v(vi + 1);
    wg_wait<1>();
#pragma unroll
    for (int i = 0; i < 32; ++i) freg(s[i]);
    softmax(main_c, vi);
    wg_wait<0>();
#pragma unroll
    for (int i = 0; i < 64; ++i) freg(o[i]);
    __syncthreads();
    store_p();
    if (vi + 1 < nv) unpack_k(vi + 1);
    unpack_v(vi);
    fence_async_smem();
    __syncthreads();
  };
  int vi = 0;
  for (; vi < itb; ++vi) step(BoolC<true>{}, vi);
  for (; vi < nv; ++vi) step(BoolC<false>{}, vi);
  rescale_o();
#pragma unroll
  for (int i = 0; i < 64; ++i) freg(o[i]);
  wg_fence();
  issue_o();                         // O += P_{nv-1} V_{nv-1} (nv = 0: the zeroed tiles)
  wg_commit();
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < 64; ++i) freg(o[i]);

  l0 = __fadd_rn(l0, __shfl_xor_sync(0xffffffffu, l0, 1));
  l1 = __fadd_rn(l1, __shfl_xor_sync(0xffffffffu, l1, 1));
  l0 = __fadd_rn(l0, __shfl_xor_sync(0xffffffffu, l0, 2));
  l1 = __fadd_rn(l1, __shfl_xor_sync(0xffffffffu, l1, 2));
  const int64_t ob = (static_cast<int64_t>(kv) * NS + split) * ROWS;
  float* p0 = PO + (ob + r0) * D;
  float* p1 = PO + (ob + r1) * D;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    *reinterpret_cast<float2*>(p0 + 8 * j + 2 * q) = make_float2(__fmul_rn(o[4 * j], vscale), __fmul_rn(o[4 * j + 1], vscale));
    *reinterpret_cast<float2*>(p1 + 8 * j + 2 * q) = make_float2(__fmul_rn(o[4 * j + 2], vscale),
                                                                 __fmul_rn(o[4 * j + 3], vscale));
  }
  if (q == 0) {
    PM[ob + r0] = m0; PL[ob + r0] = l0;
    PM[ob + r1] = m1; PL[ob + r1] = l1;
  }
}

template <bool PATHS>
void w3_launch(torch::Tensor qh, torch::Tensor kc, torch::Tensor kn, torch::Tensor vc, torch::Tensor vn, const int* pi,
               torch::Tensor pm, torch::Tensor pl, torch::Tensor po, torch::Tensor length, int T, int split_len,
               int NS, int G, float ks, float vs) {
  auto kern = wg3_kernel<PATHS>;
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, W3_SMEM));
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    attr = true;
  }
  dim3 grid(NS, kc.size(0));
  kern<<<grid, NTHR, W3_SMEM, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __half*>(qh.data_ptr()), kc.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(kn.data_ptr()), vc.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(vn.data_ptr()), pi, pm.data_ptr<float>(), pl.data_ptr<float>(),
      po.data_ptr<float>(), length.data_ptr<int64_t>(), kc.stride(0), kn.stride(0), vc.stride(0), vn.stride(0), T,
      split_len, NS, G, ks, vs);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

void wg3_partial(torch::Tensor qh, torch::Tensor kc, torch::Tensor kn, torch::Tensor vc, torch::Tensor vn,
                 c10::optional<torch::Tensor> paths_opt, torch::Tensor pm, torch::Tensor pl, torch::Tensor po,
                 torch::Tensor length, int64_t T, int64_t split_len, int64_t NS, int64_t G, double kscale,
                 double vscale) {
  const c10::cuda::CUDAGuard guard(qh.device());
  const float ks = static_cast<float>(kscale), vs = static_cast<float>(vscale);
  const auto al = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0; };
  TORCH_CHECK(al(kc.data_ptr()) && al(vc.data_ptr()) && al(kn.data_ptr()) && al(vn.data_ptr()) &&
              kn.stride(0) % 8 == 0 && vn.stride(0) % 8 == 0 && split_len % BN == 0, "wg3_partial: alignment");
  if (paths_opt.has_value())
    w3_launch<true>(qh, kc, kn, vc, vn, paths_opt.value().data_ptr<int>(), pm, pl, po, length, T, split_len, NS, G,
                    ks, vs);
  else
    w3_launch<false>(qh, kc, kn, vc, vn, nullptr, pm, pl, po, length, T, split_len, NS, G, ks, vs);
}
"""

_W3_CPP = """
#include <torch/extension.h>
void wg3_partial(torch::Tensor qh, torch::Tensor kc, torch::Tensor kn, torch::Tensor vc, torch::Tensor vn,
                 c10::optional<torch::Tensor> paths_opt, torch::Tensor pm, torch::Tensor pl, torch::Tensor po,
                 torch::Tensor length, int64_t T, int64_t split_len, int64_t NS, int64_t G, double kscale,
                 double vscale);
"""

W3_CTAS = 3


def wg3_source():
    head = _CUDA_SRC.split("template <bool B> struct BoolC")[0].replace(
        "@@WGMMA_FNS@@", _wg_fn_ss("wgmma_s_ss", 64, 0) + _wg_fn_ss("wgmma_o_ss", 128, 1))
    return (head + "template <bool B> struct BoolC { static constexpr bool value = B; };\n"
            "template <int I> struct IntC { static constexpr int value = I; };\n" + _W3_SRC)


_W3_EXT = {}
_W3_WARNED = []


def _w3_ext(device):
    cap = torch.cuda.get_device_capability(device)
    if cap not in _W3_EXT:
        if cap != (9, 0):
            raise RuntimeError("wg_read_v2 wg3 needs sm_90 (Hopper wgmma / bulk copy)")
        from torch.utils.cpp_extension import load_inline
        verbose = bool(os.environ.get("WG_V2_VERBOSE"))
        flags = ["-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a", "-fmad=false", "-lineinfo"]
        if verbose:
            flags.append("--ptxas-options=-v")
        _W3_EXT[cap] = load_inline(name="bb_wg_read_v2_wg3_1", cpp_sources=_W3_CPP, cuda_sources=wg3_source(),
                                   functions=["wg3_partial"], extra_cuda_cflags=flags, verbose=verbose)
    return _W3_EXT[cap]


def wg3_enabled():
    return os.environ.get("WG_V2_WG3", "0") == "1"


def wg3_layout_ok(kc, kn, vc, vn):
    """The bulk copies need 16-byte aligned code / norm rows: base pointers, and norm head strides (elements) % 8."""
    return (all(x.data_ptr() % 16 == 0 for x in (kc, kn, vc, vn)) and kn.stride(0) % 8 == 0
            and vn.stride(0) % 8 == 0)


def _build_flags():
    """Compile-time switches (dev / ablation): WG_V2_FAST, WG_V2_WS, WG_V2_LAZY, WG_V2_ROWSKIP, WG_V2_ONLY_PLAIN,
    WG_V2_MAINADDR (default 1; 0 = PATHS main tiles use the generic remapped prefetch, for the identity test)."""
    fast = int(os.environ.get("WG_V2_FAST", 0))
    lazy = int(os.environ.get("WG_V2_LAZY", 0))
    rowskip = int(os.environ.get("WG_V2_ROWSKIP", 1))
    only = int(os.environ.get("WG_V2_ONLY_PLAIN", 0))
    ws = os.environ.get("WG_V2_WS", "0")           # "0", "1" or "1:<regs softmax WG>:<regs O WG>"
    mainaddr = int(os.environ.get("WG_V2_MAINADDR", 1))
    return fast, lazy, rowskip, only, ws, mainaddr


def _ext(device):
    cap = torch.cuda.get_device_capability(device)
    fast, lazy, rowskip, only, ws, mainaddr = _build_flags()
    key = (cap, fast, lazy, rowskip, only, ws, mainaddr)
    if key not in _EXT:
        if cap != (9, 0):
            raise RuntimeError("wg_read_v2 needs sm_90 (Hopper wgmma)")
        from torch.utils.cpp_extension import load_inline
        verbose = bool(os.environ.get("WG_V2_VERBOSE"))
        flags = ["-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a", "-fmad=false", "-lineinfo"]
        if verbose:
            flags.append("--ptxas-options=-v")
        wsp = ws.split(":")
        wsdef = f"#define WG2_WS {int(wsp[0])}\n" + (
            f"#define WG2_WS_REG_S {int(wsp[1])}\n#define WG2_WS_REG_O {int(wsp[2])}\n" if len(wsp) == 3 else "")
        src = (f"#define WG2_FAST {fast}\n#define WG2_LAZY {lazy}\n#define WG2_ROWSKIP {rowskip}\n"
               f"#define WG2_MAINADDR {mainaddr}\n" + wsdef
               + ("#define WG2_ONLY_PLAIN 1\n" if only else "") + cuda_source())
        name = (f"bb_wg_read_v2_p3_f{fast}l{lazy}r{rowskip}" + ("_p" if only else "")
                + ("" if ws == "0" else "_ws" + ws.replace(":", "_")) + ("" if mainaddr else "_m0"))
        _EXT[key] = load_inline(name=name, cpp_sources=_CPP_SRC, cuda_sources=src,
                                functions=["wg2_partial", "wg2_prep_q", "wg2_merge"], extra_cuda_cflags=flags,
                                verbose=verbose)
    return _EXT[key]


def perm(d=128):
    """Kernel column k holds rotated dim perm[k] (an involution: (0,2,1,3,4,6,5,7) within each group of 8)."""
    return torch.tensor([(i & ~7) + [0, 2, 1, 3, 4, 6, 5, 7][i & 7] for i in range(d)])


def _rot_mats(rot):
    key = (rot.data_ptr(), str(rot.device))
    if key not in _ROT:
        p = perm(rot.shape[0]).to(rot.device)
        r = rot.float()
        _ROT[key] = (rot, r[:, p].contiguous(), r.T[p].contiguous())
    return _ROT[key][1:]


def plan(cap, hk, device, ctas=CTAS_PER_SM):
    """Splits depend only on capacity, KV heads and SM count (never on T): WAVES waves of `ctas` CTAs per SM.
    With the default WAVES = 2, ctas = 2 this is wg_read.plan (bit-identity with wg_read needs the same splits)."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _SMS:
        _SMS[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    sms = _SMS[idx]
    waves = int(os.environ.get("WG_V2_WAVES", WAVES))
    splits = max(1, min(-(-cap // (2 * HBLK)), -(-(waves * ctas * sms) // hk)))
    split_len = -(-(-(-max(cap, 1) // splits)) // HBLK) * HBLK
    return -(-max(cap, 1) // split_len), split_len


PATHS_LEN = 49 + 16 * 16


def paths_from_parents(parents, device="cpu"):
    """PATHS buffer (int32 [PATHS_LEN], see the kernel) for a tree given as parents[i] (< i; -1 for the root, node 0).
    Paths are the root-to-leaf chains in leaf order; each node is owned by the first path through it."""
    t = len(parents)
    assert t <= TPAD and parents[0] == -1 and all(0 <= parents[i] < i for i in range(1, t))
    kids = [0] * t
    for i in range(1, t):
        kids[parents[i]] += 1
    depth = [0] * t
    for i in range(1, t):
        depth[i] = depth[parents[i]] + 1
    own = [-1] * t
    pi = [0] * PATHS_LEN
    npath = 0
    for leaf in (i for i in range(t) if kids[i] == 0):
        chain, j = [], leaf
        while j >= 0:
            chain.append(j)
            j = parents[j]
        chain.reverse()
        for dpt, node in enumerate(chain):
            pi[49 + 16 * npath + dpt] = node
            if own[node] < 0:
                own[node] = npath
        pi[33 + npath] = len(chain)
        npath += 1
    pi[0] = npath
    for i in range(t):
        pi[1 + i], pi[17 + i] = own[i], depth[i]
    return torch.tensor(pi, dtype=torch.int32, device=device)


def wg_causal_decode(q, kc, kn, vc, vn, codebook, rot, *, scale, length, anc=None, harvest=False, blk_max=None,
                     return_lse=False, tile_mode=None, paths=None):
    """Same contract as wg_read.wg_causal_decode / fast_read.fast_causal_decode (q [T, H, 128] unrotated post-RoPE,
    T <= 16, G in (1, 2, 4); raw TurboKV codes and fp16 norms). `tile_mode` is accepted and ignored.
    paths: int32 [PATHS_LEN] tree layout (paths_from_parents or built on the GPU), node i's K / V at slot length + i;
    each row then equals the chain row at its depth on its own path."""
    from experiments.exp_23_turbo_tree.kernel import evenly_spaced
    t, h, d = q.shape
    hk, cap, _ = kc.shape
    g = h // hk
    if d != 128 or kc.shape[-1] != 64 or h % hk or t > TPAD or t * g > ROWS or g not in (1, 2, 4):
        raise ValueError("wg_read_v2: head dim 128, G in (1, 2, 4), T * G <= 64")
    if harvest and g != 4:
        raise ValueError("wg_read_v2: harvest needs G = 4 (its per-token max shuffles assume 4 rows per token)")
    if kc.stride(2) != 1 or vc.stride(2) != 1 or kn.stride(1) != 1 or vn.stride(1) != 1 or kc.stride(1) != 64 \
            or vc.stride(1) != 64 or length.dtype != torch.int64:
        raise ValueError("wg_read_v2 expects row-contiguous codes / norms and an int64 length")
    if anc is not None and paths is not None:
        raise ValueError("wg_read_v2: pass either anc or paths, not both")
    if paths is not None and (paths.dtype != torch.int32 or paths.numel() != PATHS_LEN):
        raise ValueError("wg_read_v2: paths must be int32[PATHS_LEN]")
    step, off = evenly_spaced(codebook)
    if abs(off - 7.5) > 1e-6:
        raise ValueError("wg_read_v2: 4-bit evenly spaced codebook only")
    rq, ru = _rot_mats(rot)
    ext = _ext(q.device)
    if q.stride(2) != 1:
        q = q.contiguous()
    kscale = step * scale * 1.4426950408889634 / math.sqrt(d)
    vscale = step / math.sqrt(d)
    if wg3_enabled() and anc is None and not harvest:
        if wg3_layout_ok(kc, kn, vc, vn):
            # flagged "wg3" read (not row-invariant; see _W3_SRC); plain causal or PATHS
            qh = torch.empty(hk, ROWS, d, device=q.device, dtype=torch.float16)
            ext.wg2_prep_q(q, rq, qh, g)
            ns, split_len = plan(cap, hk, q.device, W3_CTAS)
            pm = torch.empty(hk * ns * ROWS, device=q.device, dtype=torch.float32)
            pl = torch.empty_like(pm)
            po = torch.empty(hk * ns * ROWS, d, device=q.device, dtype=torch.float32)
            _w3_ext(q.device).wg3_partial(qh, kc, kn, vc, vn, paths.contiguous() if paths is not None else None, pm,
                                          pl, po, length, t, split_len, ns, g, kscale, vscale)
            out = torch.empty(t, h, d, device=q.device, dtype=q.dtype)
            lse = torch.empty(t, h, device=q.device, dtype=torch.float32) if return_lse else None
            ext.wg2_merge(pm, pl, po, ru, out, lse, ns, g)
            return (out, lse) if return_lse else out
        if not _W3_WARNED:
            import warnings
            warnings.warn("wg_read_v2: WG_V2_WG3=1 but the KV rows are not 16-byte aligned; using the default build")
            _W3_WARNED.append(1)
    if kt_enabled() and anc is None and paths is None and not harvest:
        # flagged "kt" read (not row-invariant; see _KT_SRC). prep / merge are the build-independent glue kernels.
        qh = torch.empty(hk, ROWS, d, device=q.device, dtype=torch.float16)
        ext.wg2_prep_q(q, _kt_rot(rot), qh, g)
        ns, split_len = plan(cap, hk, q.device, kt_minb(kt_n(t, g)))
        pm = torch.empty(hk * ns * ROWS, device=q.device, dtype=torch.float32)
        pl = torch.empty_like(pm)
        po = torch.empty(hk * ns * ROWS, d, device=q.device, dtype=torch.float32)
        _kt_ext(q.device).kt_partial(qh, kc, kn, vc, vn, pm, pl, po, length, t, split_len, ns, g, kscale, vscale)
        out = torch.empty(t, h, d, device=q.device, dtype=q.dtype)
        lse = torch.empty(t, h, device=q.device, dtype=torch.float32) if return_lse else None
        ext.wg2_merge(pm, pl, po, ru, out, lse, ns, g)
        return (out, lse) if return_lse else out
    qh = torch.empty(hk, ROWS, d, device=q.device, dtype=torch.float16)
    ext.wg2_prep_q(q, rq, qh, g)
    ns, split_len = plan(cap, hk, q.device)
    pm = torch.empty(hk * ns * ROWS, device=q.device, dtype=torch.float32)
    pl = torch.empty_like(pm)
    po = torch.empty(hk * ns * ROWS, d, device=q.device, dtype=torch.float32)
    ret_bmax = False
    if harvest:
        nblk_cap = (cap + HBLK - 1) // HBLK
        if blk_max is None:
            blk_max = torch.full((t, hk, nblk_cap), -1.0e20, device=q.device, dtype=torch.float32)
            ret_bmax = True
        else:
            blk_max.fill_(-1.0e20)
    else:
        blk_max = None
    ext.wg2_partial(qh, kc, kn, vc, vn, anc.contiguous() if anc is not None else None, pm, pl, po, blk_max, length,
                    t, split_len, ns, g, kscale, vscale, paths.contiguous() if paths is not None else None)
    out = torch.empty(t, h, d, device=q.device, dtype=q.dtype)
    lse = torch.empty(t, h, device=q.device, dtype=torch.float32) if return_lse else None
    ext.wg2_merge(pm, pl, po, ru, out, lse, ns, g)
    if return_lse and ret_bmax:
        return out, blk_max, lse
    if return_lse:
        return out, lse
    return (out, blk_max) if ret_bmax else out


# ---------------------------------------------------------------------------------------------------------------
# Microbench / check CLI (synthetic KV; no model):
#   python -m experiments.exp_31_fast_spec.wg_read_v2 bench --ns 131072 524288 1048576 --ts 1 4 8 12 16 --runs 3
#   python -m experiments.exp_31_fast_spec.wg_read_v2 check            # bit-equality with wg_read at 1M
# ---------------------------------------------------------------------------------------------------------------
def ref_fp64(q, kc, kn, vc, vn, quant, scale, L0, chunk=32768):
    """FP64 reference of the causal read (no tree): exact softmax over the dequantized rotated K / V (online over key
    chunks, so 1M fits). Returns out [T, H, D] float64 (unrotated, like wg_causal_decode) and the log2 LSE [T, H]."""
    dev = kc.device
    T, H, D = q.shape
    hk = kc.shape[0]
    G = H // hk
    N = L0 + T
    rot = quant.rot.double().to(dev)
    cb = quant.c.double().to(dev)
    qr = (q.double().to(dev) @ rot).view(T, hk, G, D)
    m = torch.full((T, hk, G), -math.inf, dtype=torch.float64, device=dev)
    l = torch.zeros((T, hk, G), dtype=torch.float64, device=dev)
    o = torch.zeros((T, hk, G, D), dtype=torch.float64, device=dev)
    lim = L0 + torch.arange(T, device=dev)
    for s0 in range(0, N, chunk):
        s1 = min(N, s0 + chunk)

        def deq(c, n):
            codes = torch.cat([c[:, s0:s1] & 15, c[:, s0:s1] >> 4], -1).long()
            return cb[codes] * (n[:, s0:s1].double()[..., None] / math.sqrt(D))
        yk, yv = deq(kc, kn), deq(vc, vn)
        sc = scale * torch.einsum("thgd,hnd->thgn", qr, yk)
        vis = torch.arange(s0, s1, device=dev)[None, :] <= lim[:, None]
        sc = sc.masked_fill(~vis[:, None, None, :], -math.inf)
        mn = torch.maximum(m, sc.amax(-1))
        alpha = torch.where(torch.isinf(m), torch.zeros_like(m), torch.exp(m - mn))
        p = torch.exp(sc - mn[..., None])
        l = l * alpha + p.sum(-1)
        o = o * alpha[..., None] + torch.einsum("thgn,hnd->thgd", p, yv)
        m = mn
        del yk, yv, sc, p
    out = (o / l[..., None]).reshape(T, H, D) @ rot.T
    lse2 = ((m + torch.log(l)) / math.log(2.0)).reshape(T, H)
    return out, lse2


def _cli():
    import argparse
    import gc
    import json
    import statistics
    from pathlib import Path

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["bench", "check", "numerics"])
    ap.add_argument("--qscales", type=float, nargs="+", default=[1.0, 16.0],
                    help="numerics: query scale factors (1 = near-uniform attention on random codes, 16 = peaked)")
    ap.add_argument("--ns", type=int, nargs="+", default=[131072, 524288, 1048576])
    ap.add_argument("--ts", type=int, nargs="+", default=[1, 4, 8, 12, 16])
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--arms", nargs="+", default=["old", "v8", "new", "fast"],
                    help="old = wg_read; v8 = exp25 fast_read tile v8; new = this kernel, exact build (WG_V2_FAST=0); "
                         "fast = this kernel, WG_V2_FAST=1 build; ws / wsfast = the warp-specialized builds "
                         "(WG_V2_WS, default 1) exact / FAST; kt = the keys-on-M read (WG_V2_KT=1, not row-invariant); "
                         "wg3 = the 3-CTA / SM bulk-copy read (WG_V2_WG3=1, not row-invariant)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from bigger_bird.attention.turbo_kv import TurboQuantizer
    from experiments.exp_31_fast_spec import wg_read

    def time_arms(fns):
        """Interleaved timing: every run times each arm in turn, so clock / power-cap drift hits all arms alike."""
        for fn in fns.values():
            for _ in range(4):
                fn()
        torch.cuda.synchronize()
        vals = {k: [] for k in fns}
        for _ in range(a.runs):
            for k, fn in fns.items():
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                for _ in range(a.iters):
                    fn()
                e1.record()
                torch.cuda.synchronize()
                vals[k].append(e0.elapsed_time(e1) * 1000.0 / a.iters)
        return {k: (statistics.mean(v), statistics.stdev(v) if len(v) > 1 else 0.0) for k, v in vals.items()}

    ws_env = os.environ.get("WG_V2_WS", "0")
    ws_on = ws_env if ws_env != "0" else "1"

    def with_build(fast, fn, ws="0", kt=0, w3=0):
        def run():
            os.environ["WG_V2_FAST"] = str(fast)
            os.environ["WG_V2_WS"] = ws
            os.environ["WG_V2_KT"] = str(kt)
            os.environ["WG_V2_WG3"] = str(w3)
            return fn()
        return run

    hk, h, d = 8, 32, 128
    scale = d ** -0.5
    if a.cmd == "numerics":
        _numerics(a, hk, h, d, scale)
        return
    quant = TurboQuantizer(d, 4, "cuda", seed=0)
    rot = quant.rot.float().contiguous()
    res = {"gpu": torch.cuda.get_device_name(0), "us": {}}
    with torch.inference_mode():
        for n in a.ns:
            cap = n + 32
            kc = torch.randint(0, 256, (hk, cap, d // 2), dtype=torch.uint8, device="cuda")
            vc = torch.randint(0, 256, (hk, cap, d // 2), dtype=torch.uint8, device="cuda")
            kn = (torch.rand(hk, cap, device="cuda") + 0.5).half()
            vn = (torch.rand(hk, cap, device="cuda") + 0.5).half()
            length = torch.tensor([n], dtype=torch.int64, device="cuda")
            tb = hk * n * (d + 4)
            if a.cmd == "check":
                for t in a.ts:
                    qq = torch.randn(t, h, d, device="cuda", dtype=torch.bfloat16)
                    o_old, lse_old = wg_read.wg_causal_decode(qq, kc, kn, vc, vn, quant.c_list, rot, scale=scale,
                                                              length=length, return_lse=True)
                    o_new, lse_new = wg_causal_decode(qq, kc, kn, vc, vn, quant.c_list, rot, scale=scale,
                                                      length=length, return_lse=True)
                    print(f"N={n} T={t}: out bit-equal {torch.equal(o_old, o_new)}, lse bit-equal "
                          f"{torch.equal(lse_old, lse_new)}, max|d| {(o_old.float() - o_new.float()).abs().max().item():.3g}",
                          flush=True)
            else:
                row = {}
                for t in a.ts:
                    qq = torch.randn(t, h, d, device="cuda", dtype=torch.bfloat16)
                    r = {}
                    mine = lambda: wg_causal_decode(qq, kc, kn, vc, vn, quant.c_list, rot, scale=scale, length=length)
                    fns = {
                        "old": lambda: wg_read.wg_causal_decode(qq, kc, kn, vc, vn, quant.c_list, rot, scale=scale,
                                                                length=length),
                        "new": with_build(0, mine),
                        "fast": with_build(1, mine),
                        "ws": with_build(0, mine, ws_on),
                        "wsfast": with_build(1, mine, ws_on),
                        "kt": with_build(0, mine, kt=1),
                        "wg3": with_build(0, mine, w3=1),
                    }
                    if "v8" in a.arms:
                        from experiments.exp_25_self_spec.fast_read import fast_causal_decode
                        fns["v8"] = lambda: fast_causal_decode(qq, kc, kn, vc, vn, quant.c_list, rot, scale=scale,
                                                               length=length, tile_mode="v8")
                    for arm, (mu, sd) in time_arms({k: fns[k] for k in a.arms}).items():
                        r[arm] = {"us": round(mu, 1), "sd": round(sd, 1), "tb_s": round(tb / (mu * 1e-6) / 1e12, 3)}
                    row[f"T{t}"] = r
                    print(f"N={n} T={t:2d}: " + "  ".join(f"{k} {v['us']:.1f}±{v['sd']:.1f} us ({v['tb_s']:.2f} TB/s)"
                                                          for k, v in r.items()), flush=True)
                res["us"][str(n)] = row
            del kc, vc, kn, vn
            gc.collect()
            torch.cuda.empty_cache()
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))


def _numerics(a, hk, h, d, scale):
    """Max / mean |error| of each arm against the FP64 reference (fp32 queries, so the output is fp32 and the error is
    the kernel's own, not the output dtype's). Arms as in `bench`; 'ref32' = the FP32 torch reference (CPU-runnable)."""
    import json
    from pathlib import Path
    from bigger_bird.attention.turbo_kv import TurboQuantizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    quant = TurboQuantizer(d, 4, dev, seed=0)
    rot = quant.rot.float().contiguous()
    res = []
    for n in a.ns:
        g = torch.Generator(device="cpu").manual_seed(1234 + n)
        cap = n + 32
        kc = torch.randint(0, 256, (hk, cap, d // 2), generator=g, dtype=torch.uint8).to(dev)
        vc = torch.randint(0, 256, (hk, cap, d // 2), generator=g, dtype=torch.uint8).to(dev)
        kn = (torch.rand(hk, cap, generator=g) * 1.5 + 0.5).half().to(dev)
        vn = (torch.rand(hk, cap, generator=g) * 1.5 + 0.5).half().to(dev)
        for t in a.ts:
            L0 = n - t
            length = torch.tensor([L0], dtype=torch.int64, device=dev)
            for qs in a.qscales:
                q = (torch.randn(t, h, d, generator=g) * qs).float().to(dev)
                ref, rlse = ref_fp64(q, kc, kn, vc, vn, quant, scale, L0)
                row = {"N": n, "T": t, "qscale": qs}
                for arm in a.arms:
                    if arm == "ref32":
                        from bigger_bird.attention.turbo_kv import rotated
                        if n > 262144:
                            continue
                        qr = (q @ quant.rot.float()).view(t, hk, h // hk, d)
                        yk = rotated(quant, kc[:, :n], kn[:, :n])
                        yv = rotated(quant, vc[:, :n], vn[:, :n])
                        sc = scale * torch.einsum("thgd,hnd->thgn", qr, yk)
                        vis = torch.arange(n, device=dev)[None, :] <= (L0 + torch.arange(t, device=dev))[:, None]
                        sc = sc.masked_fill(~vis[:, None, None, :], -math.inf)
                        o = torch.einsum("thgn,hnd->thgd", torch.softmax(sc, -1), yv).reshape(t, h, d) @ quant.rot.float().T
                        lse = torch.logsumexp(sc, -1).reshape(t, h) / math.log(2.0)
                    else:
                        try:
                            os.environ["WG_V2_FAST"] = "1" if arm in ("fast", "wsfast") else "0"
                            os.environ["WG_V2_KT"] = "1" if arm == "kt" else "0"
                            os.environ["WG_V2_WG3"] = "1" if arm == "wg3" else "0"
                            os.environ["WG_V2_WS"] = (os.environ.get("WG_V2_WS_CFG", "1")
                                                      if arm in ("ws", "wsfast") else "0")
                            if arm == "old":
                                from experiments.exp_31_fast_spec import wg_read
                                o, lse = wg_read.wg_causal_decode(q, kc, kn, vc, vn, quant.c_list, rot, scale=scale,
                                                                  length=length, return_lse=True)
                            elif arm == "v8":
                                from experiments.exp_25_self_spec.fast_read import fast_causal_decode
                                o, lse = fast_causal_decode(q, kc, kn, vc, vn, quant.c_list, rot, scale=scale,
                                                            length=length, return_lse=True, tile_mode="v8")
                            else:
                                o, lse = wg_causal_decode(q, kc, kn, vc, vn, quant.c_list, rot, scale=scale,
                                                          length=length, return_lse=True)
                        except Exception as e:      # noqa: BLE001 (report and keep the other arms)
                            print(f"  {arm}: {type(e).__name__}: {e}", flush=True)
                            continue
                    err = (o.double() - ref).abs()
                    lerr = (lse.double() - rlse).abs()
                    row[arm] = {"max": err.max().item(), "mean": err.mean().item(), "lse_max": lerr.max().item()}
                rms = ref.pow(2).mean().sqrt().item()
                row["ref_rms"] = rms
                res.append(row)
                print(f"N={n} T={t:2d} qs={qs:g} ref_rms={rms:.3g}: " + "  ".join(
                    f"{k} max {v['max']:.3g} mean {v['mean']:.3g} lse {v['lse_max']:.3g}"
                    for k, v in row.items() if isinstance(v, dict)), flush=True)
        del kc, vc, kn, vn
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    _cli()
