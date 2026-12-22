"""Exp 31 step 2: single-pass Hopper wgmma read of the 4-bit TurboKV cache for up to 16 tokens (64 query rows).

`wg_causal_decode` is a drop-in for fast_read.fast_causal_decode (same arguments and outputs) that always computes
all 64 rows (T <= 16 tokens x G = 4 query heads per KV head) in ONE pass over the cache, so its cost does not depend
on T. Row invariance holds by construction: every row runs the same instructions for any T (padding rows are zero
queries; the split plan depends only on cache capacity and SM count; fully masked keys are exact no-ops).

Kernel (sm_90a, one 128-thread warpgroup per (split, KV head), 2 CTAs per SM):
  * 4-bit K/V codes go global -> registers (prefetch distance 2, no SMEM staging), are unpacked to exact FP16
    (code - 7.5) values (3 shifts + 4 lop3 + 4 hfma2 per 8 values) and stored into 128B-swizzled SMEM tiles that are
    the wgmma B operands (K tile K-major for S = Q K^T, the same bytes MN-major for O = P V);
  * Q (64 x 128 FP16) and P live in registers (wgmma RS form); S = 8 x m64n64k16, O += 4 x m64n128k16;
  * 3 SMEM tile buffers -> one __syncthreads per 64 keys; unpack of block i+1 overlaps the async wgmmas of block i.
Its FP arithmetic differs from fast_read's mma.sync kernels (different reduction order), so a decoder must use this
kernel for BOTH its plain and its verify steps (FastSpecDecoder(read_kernel="wg")).
"""
import math
import os

import torch

TPAD = 16
ROWS = 64            # query rows per KV head (TPAD * G with G = 4)
BN = 64              # keys per pipeline step
HBLK = 128           # harvest block (same as fast_read.BS / verify_kernel.HARVEST_BLK)
CTAS_PER_SM = 2
WAVES = int(os.environ.get("WG_READ_WAVES", 2))
VARIANT = int(os.environ.get("WG_READ_VARIANT", 0))   # 0: one warpgroup per (split, head); 2: warp-specialized (2 producer + 2 consumer WGs)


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


def _wg_fn_ss(name, n):
    """wgmma m64n{n}k16 f32 += f16 (A SMEM descriptor, K-major) x f16 (B SMEM descriptor, K-major)."""
    nd = n // 2
    d = ",".join(f"%{i}" for i in range(nd))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
    asm = (f'"{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nd + 2}, 0;\\n'
           f'wgmma.mma_async.sync.aligned.m64n{n}k16.f32.f16.f16 {{{d}}}, %{nd}, %{nd + 1}, p, 1, 1, 0, 0;\\n}}\\n"')
    return f"""
__device__ __forceinline__ void {name}(float (&d)[{nd}], uint64_t da, uint64_t db, int acc) {{
  asm volatile({asm}
      : {outs}
      : "l"(da), "l"(db), "r"(acc));
}}
"""


_CUDA_SRC = r"""
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>

#ifndef WG_ONLY_PLAIN
#define WG_ONLY_PLAIN 0   // dev builds: compile only the plain (no tree / harvest / paths) wg_kernel
#endif
#ifndef WG_ABL
#define WG_ABL 0   // dev-only ablations (wrong results): 1 L2-resident keys, 2 no unpack, 4 no ex2, 8 no wgmma
#endif
namespace {

constexpr int D = 128, ROWS = 64, BN = 64, NTHR = 128, HBLK = 128;
constexpr int TILE = BN * D * 2;           // 16 KB FP16 tile: [2 atoms][BN keys][64 dims], 128 B rows, 128B swizzle
constexpr int BUF = 2 * TILE;              // K tile + V tile
constexpr int NBUF = 3;
constexpr int SN_OFF = NBUF * BUF;         // per-buffer key scale / value norm: [NBUF][2][BN] float
constexpr int SMEM = SN_OFF + NBUF * 2 * BN * 4 + 1024;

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
__device__ __forceinline__ uint4 ldg_nc(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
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
__device__ __forceinline__ void freg(float& r) { asm volatile("" : "+f"(r) :: "memory"); }
__device__ __forceinline__ void freg(uint32_t& r) { asm volatile("" : "+r"(r) :: "memory"); }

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
// ordered (0,2,1,3,4,6,5,7) (the involution folded into the query / output rotations).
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

// PATHS (tree verify with the committed-path key layout; TREE must be false). PI (int32):
//   [0] npath, [1 + node] own path, [17 + node] depth, [33 + path] path length, [49 + 16 path + depth] node index.
// Node i's K / V sit at slot L0 + i. Tiles entirely below L0 run once for all rows. Each boundary tile (any key
// >= L0) runs once per path p, with position L0 + j holding node pnode[p][j]; rows owned by p see positions
// < L0 + depth + 1, all other rows are fully masked (an exact no-op). So every node's row performs exactly the
// arithmetic of the one-token plain step at its depth on the committed path.
template <bool B> struct BoolC { static constexpr bool value = B; };

template <bool TREE, bool HARVEST, bool PATHS>
__global__ void __launch_bounds__(NTHR, 2)
wg_kernel(const __half* __restrict__ Q, const uint8_t* __restrict__ KC, const __half* __restrict__ KN,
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

  const int split = blockIdx.x, kv = blockIdx.y;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const int L0 = static_cast<int>(LP[0]);
  const int N = L0 + T;
  const int j0 = split * split_len;
  const int j1 = min(j0 + split_len, N);
  const int nst = j1 > j0 ? (j1 - j0 + BN - 1) / BN : 0;

  const int r0 = 16 * w + g, r1 = r0 + 8;
  const int t0 = r0 / G, t1 = r1 / G;
  const int lim0 = L0 + t0, lim1 = L0 + t1;
  uint64_t anc0 = 0, anc1 = 0;
  if constexpr (TREE) {
    anc0 = t0 < T ? static_cast<uint64_t>(ANC[t0]) : 0ULL;
    anc1 = t1 < T ? static_cast<uint64_t>(ANC[t1]) : 0ULL;
  }
  // PATHS: tiles [0, itb) run once (path -1); boundary tiles run once per path. own / depth / npath are read
  // from PI (L1) only where needed, so the main loop keeps the non-PATHS register budget.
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
  {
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
  float m0 = -1.0e20f, m1 = -1.0e20f, l0 = 0.f, l1 = 0.f;
  float hm0 = -1.0e20f, hm1 = -1.0e20f;

  // global -> register prefetch of codes (thread = key `un`, 32-byte half `uh`) and one norm per thread
  const int un = tid >> 1, uh = tid & 1;
  const uint8_t* kcb = KC + kv * skc0 + 32 * uh;
  const uint8_t* vcb = VC + kv * svc0 + 32 * uh;
  const __half* nb = uh ? VN + kv * svn0 : KN + kv * skn0;
  uint4 rkA[2], rvA[2], rkB[2], rvB[2];
  unsigned short rnA, rnB;          // raw fp16 norms (converted only when staged, so the load stays in flight)
  const unsigned short* nbu = reinterpret_cast<const unsigned short*>(nb);
  auto load = [&](int vi, uint4 (&k)[2], uint4 (&v)[2], unsigned short& nn) {
    int it, p;
    vmap(vi, it, p);
    const int key = j0 + it * BN + un;
    int slot = key;
    if constexpr (PATHS) {
      if (p >= 0 && key >= L0) {
        const int rel = key - L0;
        slot = rel < PI[33 + p] ? L0 + PI[49 + 16 * p + rel] : -1;
      }
    }
    if (vi < nv && key < j1 && slot >= 0) {
      const int sl = (WG_ABL & 1) ? (slot & 255) : slot;
      const int64_t o64 = static_cast<int64_t>(sl) * 64;
      k[0] = ldg_nc(kcb + o64); k[1] = ldg_nc(kcb + o64 + 16);
      v[0] = ldg_nc(vcb + o64); v[1] = ldg_nc(vcb + o64 + 16);
      nn = __ldg(nbu + sl);
    } else {
      k[0] = k[1] = v[0] = v[1] = make_uint4(0u, 0u, 0u, 0u);
      nn = 0;
    }
  };
  uint32_t saddr[4];                 // per-thread swizzled chunk addresses within a tile (fixed for the whole kernel)
#pragma unroll
  for (int i = 0; i < 4; ++i) saddr[i] = un * 128 + (((4 * uh + i) ^ (un & 7)) << 4);
  float* sNt = sN + uh * BN + un;
  const float nmul = uh ? 1.f : kscale;
  auto stage = [&](int b, const uint4 (&k)[2], const uint4 (&v)[2], unsigned short nraw) {
    const uint32_t tile = sbase + b * BUF;
    if constexpr (WG_ABL & 2) {
      sts128(tile + saddr[0], make_uint4(k[0].x ^ k[1].x, k[0].y ^ k[1].y, k[0].z ^ k[1].z, k[0].w ^ k[1].w));
      sts128(tile + TILE + saddr[0], make_uint4(v[0].x ^ v[1].x, v[0].y ^ v[1].y, v[0].z ^ v[1].z, v[0].w ^ v[1].w));
    } else {
      unpack_store(tile, saddr, k);
      unpack_store(tile + TILE, saddr, v);
    }
    sNt[b * 2 * BN] = __fmul_rn(__half2float(__ushort_as_half(nraw)), nmul);
  };

  load(0, rkA, rvA, rnA);
  load(1, rkB, rvB, rnB);
  if (nv > 0) stage(0, rkA, rvA, rnA);
  load(2, rkA, rvA, rnA);
  fence_async_smem();
  __syncthreads();

  int bcur = 0;                      // buffer of block it (it % 3)
  // MAIN (compile-time): the caller guarantees vi < itb, so the path index is the constant -1
  auto step = [&](auto main_c, int vi, uint4 (&nk)[2], uint4 (&nvv)[2], unsigned short& nnn) {
    constexpr bool MAIN = decltype(main_c)::value;
    int it, pp;
    if constexpr (MAIN) { it = vi; pp = -1; } else { vmap(vi, it, pp); }
    const int b = bcur;
    const int bn = b == NBUF - 1 ? 0 : b + 1;
    bcur = bn;
    const uint32_t tK = sbase + b * BUF, tV = tK + TILE;
    const uint64_t dK = gdesc(tK, 16, 1024), dV = gdesc(tV, BN * 128, 1024);

    // ---- S = Q K^T (async)
    float s[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) freg(s[i]);
    wg_fence();
    if constexpr (WG_ABL & 8) {
#pragma unroll
      for (int i = 0; i < 32; ++i) s[i] = __uint_as_float(qa[i & 7][i & 3]) * 1e-3f;
    } else {
#pragma unroll
      for (int ks = 0; ks < 8; ++ks)
        wgmma_s(s, qa[ks], dK + static_cast<uint64_t>(((ks >> 2) * (BN * 128) + (ks & 3) * 32) >> 4), ks > 0);
    }
    wg_commit();

    // ---- overlap: unpack block it+1 into buffer (it+1)%3 (free since the barrier ending it-1), prefetch it+3
    if (vi + 1 < nv) {
      stage(bn, nk, nvv, nnn);
      load(vi + 3, nk, nvv, nnn);
    }
    fence_async_smem();

    wg_wait<0>();
#pragma unroll
    for (int i = 0; i < 32; ++i) freg(s[i]);
#pragma unroll
    for (int i = 0; i < 64; ++i) freg(o[i]);

    // ---- scale, mask, online softmax
    const float* nK = sN + (b * 2) * BN;
    const float* nV = nK + BN;
    const int jb = j0 + it * BN;
    float vsc[16];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float2 kk = *reinterpret_cast<const float2*>(nK + 8 * j + 2 * q);
      const float2 vv = *reinterpret_cast<const float2*>(nV + 8 * j + 2 * q);
      vsc[2 * j] = vv.x; vsc[2 * j + 1] = vv.y;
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
      // per token (G = 4 rows = lanes with equal g >> 2): max over g & 3, flush per 128-key block
      float h0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 4));
      float h1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 4));
      h0 = fmaxf(h0, __shfl_xor_sync(0xffffffffu, h0, 8));
      h1 = fmaxf(h1, __shfl_xor_sync(0xffffffffu, h1, 8));
      hm0 = fmaxf(hm0, h0); hm1 = fmaxf(hm1, h1);
      const int blk = jb / HBLK;
      if ((MAIN || pp < 0 || pp == __ldg(PI) - 1) && (((jb + BN) % HBLK) == 0 || vi + 1 == nv)) {
        if ((lane & 15) == 0 && blk < nblk_cap) {
          if (t0 < T) BMAX[static_cast<int64_t>(t0) * sbmax_t + static_cast<int64_t>(kv) * sbmax_kv + blk] = hm0;
          if (t1 < T) BMAX[static_cast<int64_t>(t1) * sbmax_t + static_cast<int64_t>(kv) * sbmax_kv + blk] = hm1;
        }
        hm0 = hm1 = -1.0e20f;
      }
    }
    const float n0 = fmaxf(fmaxf(m0, mx0), -1.0e20f), n1 = fmaxf(fmaxf(m1, mx1), -1.0e20f);
    const float a0 = ex2(__fsub_rn(m0, n0)), a1 = ex2(__fsub_rn(m1, n1));
    m0 = n0; m1 = n1;
    l0 = __fmul_rn(l0, a0); l1 = __fmul_rn(l1, a1);
    if (__any_sync(0xffffffffu, a0 != 1.f || a1 != 1.f)) {
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        o[4 * j + 0] = __fmul_rn(o[4 * j + 0], a0); o[4 * j + 1] = __fmul_rn(o[4 * j + 1], a0);
        o[4 * j + 2] = __fmul_rn(o[4 * j + 2], a1); o[4 * j + 3] = __fmul_rn(o[4 * j + 3], a1);
      }
    }
    uint32_t pa[4][4];
    float l0b = 0.f, l1b = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float p[4];
      if constexpr (WG_ABL & 4) {
        p[0] = __fsub_rn(s[4 * j + 0], m0); p[1] = __fsub_rn(s[4 * j + 1], m0);
        p[2] = __fsub_rn(s[4 * j + 2], m1); p[3] = __fsub_rn(s[4 * j + 3], m1);
      } else {
        p[0] = ex2(__fsub_rn(s[4 * j + 0], m0)); p[1] = ex2(__fsub_rn(s[4 * j + 1], m0));
        p[2] = ex2(__fsub_rn(s[4 * j + 2], m1)); p[3] = ex2(__fsub_rn(s[4 * j + 3], m1));
      }
      l0 = __fadd_rn(l0, p[0]); l0b = __fadd_rn(l0b, p[1]);
      l1 = __fadd_rn(l1, p[2]); l1b = __fadd_rn(l1b, p[3]);
      const uint32_t x0 = pack(__fmul_rn(p[0], vsc[2 * j]), __fmul_rn(p[1], vsc[2 * j + 1]));
      const uint32_t x1 = pack(__fmul_rn(p[2], vsc[2 * j]), __fmul_rn(p[3], vsc[2 * j + 1]));
      pa[j >> 1][(j & 1) * 2 + 0] = x0;
      pa[j >> 1][(j & 1) * 2 + 1] = x1;
    }
    l0 = __fadd_rn(l0, l0b); l1 = __fadd_rn(l1, l1b);

    // ---- O += P V (async; completes before the next iteration's softmax)
#pragma unroll
    for (int i = 0; i < 64; ++i) freg(o[i]);
    wg_fence();
    if constexpr (WG_ABL & 8) {
#pragma unroll
      for (int i = 0; i < 64; ++i) o[i] += __uint_as_float(pa[(i >> 2) & 3][i & 3]);
    } else {
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) wgmma_o(o, pa[ks], dV + static_cast<uint64_t>((ks * 2048) >> 4), 1);
    }
    wg_commit();
#pragma unroll
    for (int i = 0; i < 64; ++i) freg(o[i]);
    __syncthreads();
  };
  // unrolled by 2 so the register prefetch slots are static (slot of block it+1: B for even it, A for odd it)
  int vi = 0;
  if constexpr (PATHS) {
    for (; vi < (itb & ~1); vi += 2) {
      step(BoolC<true>{}, vi, rkB, rvB, rnB);
      step(BoolC<true>{}, vi + 1, rkA, rvA, rnA);
    }
    for (; vi < nv; vi += 2) {
      step(BoolC<false>{}, vi, rkB, rvB, rnB);
      if (vi + 1 < nv) step(BoolC<false>{}, vi + 1, rkA, rvA, rnA);
    }
  } else {
    for (; vi < nv; vi += 2) {
      step(BoolC<true>{}, vi, rkB, rvB, rnB);
      if (vi + 1 < nv) step(BoolC<true>{}, vi + 1, rkA, rvA, rnA);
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
}

// ---- warp-specialized variant: WG0 = producer (global -> registers -> unpack -> SMEM tiles), WG1 / WG2 = consumers,
// each owning its own (split, KV head) item with the same per-row arithmetic as wg_kernel (bit-identical outputs).
// Sync: named barriers FULL(c, b) = 1 + 3c + b and EMPTY(c, b) = 7 + 3c + b (256 threads: producer + consumer c).
// setmaxnreg budgets must fit the launch allocation (.inc may only take what .dec freed):
//   NP=1 (384 thr, 168 regs at launch): 128*104 + 256*200 = 64512;  NP=2 (512 thr, 128 at launch): 256*88 + 256*168 = 65536
template <int NP> struct WsRegs;
template <> struct WsRegs<1> { static constexpr int P = 104, C = 200; };
template <> struct WsRegs<2> { static constexpr int P = 88, C = 168; };
// NP=1: 3 buffers per consumer, Q in registers. NP=2: 2 buffers per consumer, Q tile (A operand) in SMEM (frees 32 regs)
template <int NP> constexpr int ws_nb() { return NP == 2 ? 2 : NBUF; }
template <int NP> constexpr int ws_smem() {
  return 2 * ws_nb<NP>() * BUF + 2 * ws_nb<NP>() * 2 * BN * 4 + (NP == 2 ? 2 * TILE : 0) + 1024;
}

__device__ __forceinline__ void nbar_sync(int id) { asm volatile("bar.sync %0, 256;" :: "r"(id) : "memory"); }
__device__ __forceinline__ void nbar_arrive(int id) { asm volatile("bar.arrive %0, 256;" :: "r"(id) : "memory"); }

template <bool TREE, bool HARVEST, int NP>
__global__ void __launch_bounds__((NP + 2) * NTHR, 1)
ws_kernel(const __half* __restrict__ Q, const uint8_t* __restrict__ KC, const __half* __restrict__ KN,
          const uint8_t* __restrict__ VC, const __half* __restrict__ VN, const int64_t* __restrict__ ANC,
          float* __restrict__ PM, float* __restrict__ PL, float* __restrict__ PO,
          float* __restrict__ BMAX, const int64_t* __restrict__ LP,
          int64_t skc0, int64_t skn0, int64_t svc0, int64_t svn0, int64_t sbmax_t, int64_t sbmax_kv, int nblk_cap,
          int T, int split_len, int NS, int G, float kscale, float vscale) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t sraw = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  constexpr int NB = ws_nb<NP>();
  float* sNall = reinterpret_cast<float*>(smem_raw + (sbase - sraw) + 2 * NB * BUF);   // [2][NB][2][BN]
  const uint32_t sQ = sbase + 2 * NB * BUF + 2 * NB * 2 * BN * 4;                       // NP=2: [2 consumers] Q tiles

  const int L0 = static_cast<int>(LP[0]);
  const int N = L0 + T;
  const int wg = threadIdx.x / NTHR;
  int c_split[2], c_kv[2], c_j0[2], c_j1[2], c_nst[2];
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const int item = blockIdx.x * 2 + c;
    c_split[c] = item % NS; c_kv[c] = item / NS;
    c_j0[c] = c_split[c] * split_len;
    c_j1[c] = min(c_j0[c] + split_len, N);
    c_nst[c] = c_j1[c] > c_j0[c] ? (c_j1[c] - c_j0[c] + BN - 1) / BN : 0;
  }

  if (wg < NP) {
    // ================= producer(s): NP=1 feeds both consumers, NP=2 producer p feeds consumer p
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(WsRegs<NP>::P));
    const int tid = threadIdx.x - wg * NTHR;
    const int un = tid >> 1, uh = tid & 1;
    uint32_t saddr[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) saddr[i] = un * 128 + (((4 * uh + i) ^ (un & 7)) << 4);
    const float nmul = uh ? 1.f : kscale;
    const uint8_t* kcb[2]; const uint8_t* vcb[2]; const unsigned short* nbu[2];
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      kcb[c] = KC + c_kv[c] * skc0 + 32 * uh;
      vcb[c] = VC + c_kv[c] * svc0 + 32 * uh;
      nbu[c] = reinterpret_cast<const unsigned short*>(uh ? VN + c_kv[c] * svn0 : KN + c_kv[c] * skn0);
    }
    uint4 k0A[2], v0A[2], k0B[2], v0B[2], k1A[2], v1A[2], k1B[2], v1B[2];
    unsigned short n0A, n0B, n1A, n1B;
    auto load = [&](int c, int it, uint4 (&k)[2], uint4 (&v)[2], unsigned short& nn) {
      const int key = c_j0[c] + it * BN + un;
      if (it < c_nst[c] && key < c_j1[c]) {
        const int64_t o64 = static_cast<int64_t>(key) * 64;
        k[0] = ldg_nc(kcb[c] + o64); k[1] = ldg_nc(kcb[c] + o64 + 16);
        v[0] = ldg_nc(vcb[c] + o64); v[1] = ldg_nc(vcb[c] + o64 + 16);
        nn = __ldg(nbu[c] + key);
      } else {
        k[0] = k[1] = v[0] = v[1] = make_uint4(0u, 0u, 0u, 0u);
        nn = 0;
      }
    };
    int pb[2] = {0, 0};
    auto produce = [&](int c, int it, uint4 (&k)[2], uint4 (&v)[2], unsigned short& nn) {
      if (it >= c_nst[c]) return;
      const int b = pb[c];
      pb[c] = b == NB - 1 ? 0 : b + 1;
      if (it >= NB) nbar_sync(7 + 3 * c + b);
      const uint32_t tile = sbase + (c * NB + b) * BUF;
      unpack_store(tile, saddr, k);
      unpack_store(tile + TILE, saddr, v);
      sNall[((c * NB + b) * 2 + uh) * BN + un] = __fmul_rn(__half2float(__ushort_as_half(nn)), nmul);
      load(c, it + 2, k, v, nn);
      fence_async_smem();
      nbar_arrive(1 + 3 * c + b);
    };
    if constexpr (NP == 1) {
      load(0, 0, k0A, v0A, n0A); load(1, 0, k1A, v1A, n1A);
      load(0, 1, k0B, v0B, n0B); load(1, 1, k1B, v1B, n1B);
      const int nmax = max(c_nst[0], c_nst[1]);
      for (int it = 0; it < nmax; it += 2) {
        produce(0, it, k0A, v0A, n0A);
        produce(1, it, k1A, v1A, n1A);
        produce(0, it + 1, k0B, v0B, n0B);
        produce(1, it + 1, k1B, v1B, n1B);
      }
    } else {
      const int c = wg;
      load(c, 0, k0A, v0A, n0A); load(c, 1, k0B, v0B, n0B);
      for (int it = 0; it < c_nst[c]; it += 2) {
        produce(c, it, k0A, v0A, n0A);
        produce(c, it + 1, k0B, v0B, n0B);
      }
    }
    return;
  }

  // ================= consumers
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(WsRegs<NP>::C));
  const int c = wg - NP;
  const int split = c_split[c], kv = c_kv[c], j0 = c_j0[c], j1 = c_j1[c], nst = c_nst[c];
  const int tid = threadIdx.x - wg * NTHR, w = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const float* sN = sNall + c * NB * 2 * BN;
  const int r0 = 16 * w + g, r1 = r0 + 8;
  const int t0 = r0 / G, t1 = r1 / G;
  const int lim0 = L0 + t0, lim1 = L0 + t1;
  uint64_t anc0 = 0, anc1 = 0;
  if constexpr (TREE) {
    anc0 = t0 < T ? static_cast<uint64_t>(ANC[t0]) : 0ULL;
    anc1 = t1 < T ? static_cast<uint64_t>(ANC[t1]) : 0ULL;
  }
  constexpr int QREG = NP == 2 ? 1 : 8;
  uint32_t qa[QREG][4];
  const uint32_t tQ = sQ + c * TILE;
  {
    const __half* qb = Q + static_cast<int64_t>(kv) * ROWS * D;
    if constexpr (NP == 2) {
      // Q [64 rows][128 dims] -> K-major A tile, same [2 atoms][64][64] 128B-swizzled layout as the K tile
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int ch = tid + NTHR * i, r = ch >> 4, kc16 = ch & 15;      // 16-byte chunk kc16 of row r
        const uint4 v = *reinterpret_cast<const uint4*>(qb + r * D + 8 * kc16);
        sts128(tQ + (kc16 >> 3) * (BN * 128) + r * 128 + (((kc16 & 7) ^ (r & 7)) << 4), v);
      }
      fence_async_smem();
      asm volatile("bar.sync %0, 128;" :: "r"(13 + c) : "memory");
    } else {
#pragma unroll
      for (int s = 0; s < QREG; ++s) {
        qa[s][0] = *reinterpret_cast<const uint32_t*>(qb + r0 * D + 16 * s + 2 * q);
        qa[s][1] = *reinterpret_cast<const uint32_t*>(qb + r1 * D + 16 * s + 2 * q);
        qa[s][2] = *reinterpret_cast<const uint32_t*>(qb + r0 * D + 16 * s + 8 + 2 * q);
        qa[s][3] = *reinterpret_cast<const uint32_t*>(qb + r1 * D + 16 * s + 8 + 2 * q);
      }
    }
  }
  const uint64_t dQ = gdesc(tQ, 16, 1024);
  float o[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) o[i] = 0.f;
  float m0 = -1.0e20f, m1 = -1.0e20f, l0 = 0.f, l1 = 0.f;
  float hm0 = -1.0e20f, hm1 = -1.0e20f;
  int b = 0, bprev = NB - 1;
  for (int it = 0; it < nst; ++it) {
    const uint32_t tK = sbase + (c * NB + b) * BUF, tV = tK + TILE;
    const uint64_t dK = gdesc(tK, 16, 1024), dV = gdesc(tV, BN * 128, 1024);
    nbar_sync(1 + 3 * c + b);
    float s[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) freg(s[i]);
    wg_fence();
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const uint64_t ko = static_cast<uint64_t>(((ks >> 2) * (BN * 128) + (ks & 3) * 32) >> 4);
      if constexpr (NP == 2) wgmma_ss(s, dQ + ko, dK + ko, ks > 0);
      else wgmma_s(s, qa[ks], dK + ko, ks > 0);
    }
    wg_commit();
    wg_wait<0>();
#pragma unroll
    for (int i = 0; i < 32; ++i) freg(s[i]);
#pragma unroll
    for (int i = 0; i < 64; ++i) freg(o[i]);
    if (it >= 1 && it - 1 + NB < nst) nbar_arrive(7 + 3 * c + bprev);     // block it-1's buffer is free (PV(it-1) done)

    const float* nK = sN + (b * 2) * BN;
    const float* nV = nK + BN;
    const int jb = j0 + it * BN;
    float vsc[16];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float2 kk = *reinterpret_cast<const float2*>(nK + 8 * j + 2 * q);
      const float2 vv = *reinterpret_cast<const float2*>(nV + 8 * j + 2 * q);
      vsc[2 * j] = vv.x; vsc[2 * j + 1] = vv.y;
      s[4 * j + 0] = __fmul_rn(s[4 * j + 0], kk.x); s[4 * j + 1] = __fmul_rn(s[4 * j + 1], kk.y);
      s[4 * j + 2] = __fmul_rn(s[4 * j + 2], kk.x); s[4 * j + 3] = __fmul_rn(s[4 * j + 3], kk.y);
    }
    const bool full = TREE ? (jb + BN - 1 < L0 && jb + BN - 1 < j1) : (jb + BN - 1 <= L0 && jb + BN - 1 < j1);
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
      // per token (G = 4 rows = lanes with equal g >> 2): max over g & 3, flush per 128-key block
      float h0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 4));
      float h1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 4));
      h0 = fmaxf(h0, __shfl_xor_sync(0xffffffffu, h0, 8));
      h1 = fmaxf(h1, __shfl_xor_sync(0xffffffffu, h1, 8));
      hm0 = fmaxf(hm0, h0); hm1 = fmaxf(hm1, h1);
      const int blk = jb / HBLK;
      if (((jb + BN) % HBLK) == 0 || it + 1 == nst) {
        if ((lane & 15) == 0 && blk < nblk_cap) {
          if (t0 < T) BMAX[static_cast<int64_t>(t0) * sbmax_t + static_cast<int64_t>(kv) * sbmax_kv + blk] = hm0;
          if (t1 < T) BMAX[static_cast<int64_t>(t1) * sbmax_t + static_cast<int64_t>(kv) * sbmax_kv + blk] = hm1;
        }
        hm0 = hm1 = -1.0e20f;
      }
    }
    const float n0 = fmaxf(fmaxf(m0, mx0), -1.0e20f), n1 = fmaxf(fmaxf(m1, mx1), -1.0e20f);
    const float a0 = ex2(__fsub_rn(m0, n0)), a1 = ex2(__fsub_rn(m1, n1));
    m0 = n0; m1 = n1;
    l0 = __fmul_rn(l0, a0); l1 = __fmul_rn(l1, a1);
    if (__any_sync(0xffffffffu, a0 != 1.f || a1 != 1.f)) {
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        o[4 * j + 0] = __fmul_rn(o[4 * j + 0], a0); o[4 * j + 1] = __fmul_rn(o[4 * j + 1], a0);
        o[4 * j + 2] = __fmul_rn(o[4 * j + 2], a1); o[4 * j + 3] = __fmul_rn(o[4 * j + 3], a1);
      }
    }
    uint32_t pa[4][4];
    float l0b = 0.f, l1b = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float p[4];
      p[0] = ex2(__fsub_rn(s[4 * j + 0], m0)); p[1] = ex2(__fsub_rn(s[4 * j + 1], m0));
      p[2] = ex2(__fsub_rn(s[4 * j + 2], m1)); p[3] = ex2(__fsub_rn(s[4 * j + 3], m1));
      l0 = __fadd_rn(l0, p[0]); l0b = __fadd_rn(l0b, p[1]);
      l1 = __fadd_rn(l1, p[2]); l1b = __fadd_rn(l1b, p[3]);
      const uint32_t x0 = pack(__fmul_rn(p[0], vsc[2 * j]), __fmul_rn(p[1], vsc[2 * j + 1]));
      const uint32_t x1 = pack(__fmul_rn(p[2], vsc[2 * j]), __fmul_rn(p[3], vsc[2 * j + 1]));
      pa[j >> 1][(j & 1) * 2 + 0] = x0;
      pa[j >> 1][(j & 1) * 2 + 1] = x1;
    }
    l0 = __fadd_rn(l0, l0b); l1 = __fadd_rn(l1, l1b);

#pragma unroll
    for (int i = 0; i < 64; ++i) freg(o[i]);
    wg_fence();
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) wgmma_o(o, pa[ks], dV + static_cast<uint64_t>((ks * 2048) >> 4), 1);
    wg_commit();
#pragma unroll
    for (int i = 0; i < 64; ++i) freg(o[i]);
    bprev = b;
    b = b == NB - 1 ? 0 : b + 1;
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
}

// ---- glue (as fast_read: fixed-order FP32, one block per query row)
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

template <bool TREE, bool HARVEST, int NP>
void launch_ws(torch::Tensor qh, torch::Tensor kc, torch::Tensor kn, torch::Tensor vc, torch::Tensor vn,
               const int64_t* anc, torch::Tensor pm, torch::Tensor pl, torch::Tensor po, float* bmax, int64_t sbt,
               int64_t sbk, int nblk, torch::Tensor length, int T, int split_len, int NS, int G, float ks, float vs) {
  auto kern = ws_kernel<TREE, HARVEST, NP>;
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, ws_smem<NP>()));
    attr = true;
  }
  const int items = NS * static_cast<int>(kc.size(0));
  TORCH_CHECK(items % 2 == 0, "ws_kernel: NS * Hkv must be even");
  kern<<<items / 2, (NP + 2) * NTHR, ws_smem<NP>(), c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __half*>(qh.data_ptr()), kc.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(kn.data_ptr()), vc.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(vn.data_ptr()), anc, pm.data_ptr<float>(), pl.data_ptr<float>(),
      po.data_ptr<float>(), bmax, length.data_ptr<int64_t>(), kc.stride(0), kn.stride(0), vc.stride(0), vn.stride(0),
      sbt, sbk, nblk, T, split_len, NS, G, ks, vs);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool TREE, bool HARVEST, bool PATHS>
void launch(torch::Tensor qh, torch::Tensor kc, torch::Tensor kn, torch::Tensor vc, torch::Tensor vn,
            const int64_t* anc, const int* pi, torch::Tensor pm, torch::Tensor pl, torch::Tensor po, float* bmax,
            int64_t sbt, int64_t sbk, int nblk, torch::Tensor length, int T, int split_len, int NS, int G, float ks,
            float vs) {
  auto kern = wg_kernel<TREE, HARVEST, PATHS>;
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    attr = true;
  }
  dim3 grid(NS, kc.size(0));
  kern<<<grid, NTHR, SMEM, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __half*>(qh.data_ptr()), kc.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(kn.data_ptr()), vc.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(vn.data_ptr()), anc, pi, pm.data_ptr<float>(), pl.data_ptr<float>(),
      po.data_ptr<float>(), bmax, length.data_ptr<int64_t>(), kc.stride(0), kn.stride(0), vc.stride(0), vn.stride(0),
      sbt, sbk, nblk, T, split_len, NS, G, ks, vs);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

void wg_partial(torch::Tensor qh, torch::Tensor kc, torch::Tensor kn, torch::Tensor vc, torch::Tensor vn,
                c10::optional<torch::Tensor> anc_opt, torch::Tensor pm, torch::Tensor pl, torch::Tensor po,
                c10::optional<torch::Tensor> bmax_opt, torch::Tensor length, int64_t T, int64_t split_len,
                int64_t NS, int64_t G, double kscale, double vscale, int64_t variant,
                c10::optional<torch::Tensor> paths_opt) {
  const c10::cuda::CUDAGuard guard(qh.device());
  const int* pi = paths_opt.has_value() ? paths_opt.value().data_ptr<int>() : nullptr;
  const int64_t* anc = anc_opt.has_value() ? anc_opt.value().data_ptr<int64_t>() : nullptr;
  float* bmax = bmax_opt.has_value() ? bmax_opt.value().data_ptr<float>() : nullptr;
  const int64_t sbt = bmax ? bmax_opt.value().stride(0) : 0, sbk = bmax ? bmax_opt.value().stride(1) : 0;
  const int nblk = bmax ? static_cast<int>(bmax_opt.value().size(2)) : 0;
  const float ks = static_cast<float>(kscale), vs = static_cast<float>(vscale);
#define WG_ARGS qh, kc, kn, vc, vn, anc, pm, pl, po, bmax, sbt, sbk, nblk, length, T, split_len, NS, G, ks, vs
  TORCH_CHECK(variant == 0 || variant == 2, "wg_read: variant must be 0 or 2 (1 = one producer WG: 981 us at 1M, dropped)");
#if WG_ONLY_PLAIN
  TORCH_CHECK(variant == 0 && !pi && !anc && !bmax, "wg_read: WG_ONLY_PLAIN build");
  launch<false, false, false>(qh, kc, kn, vc, vn, anc, pi, pm, pl, po, bmax, sbt, sbk, nblk, length, T, split_len, NS, G, ks, vs);
#else
  if (variant == 2) {
    if (anc && bmax) launch_ws<true, true, 2>(WG_ARGS);
    else if (anc) launch_ws<true, false, 2>(WG_ARGS);
    else if (bmax) launch_ws<false, true, 2>(WG_ARGS);
    else launch_ws<false, false, 2>(WG_ARGS);
  } else {
#define WG_ARGS0 qh, kc, kn, vc, vn, anc, pi, pm, pl, po, bmax, sbt, sbk, nblk, length, T, split_len, NS, G, ks, vs
    TORCH_CHECK(!(pi && anc), "wg_read: paths and anc are exclusive");
    if (pi && bmax) launch<false, true, true>(WG_ARGS0);
    else if (pi) launch<false, false, true>(WG_ARGS0);
    else if (anc && bmax) launch<true, true, false>(WG_ARGS0);
    else if (anc) launch<true, false, false>(WG_ARGS0);
    else if (bmax) launch<false, true, false>(WG_ARGS0);
    else launch<false, false, false>(WG_ARGS0);
#undef WG_ARGS0
  }
#endif
#undef WG_ARGS
}

void wg_prep_q(torch::Tensor q, torch::Tensor rq, torch::Tensor qh, int64_t G) {
  const c10::cuda::CUDAGuard guard(q.device());
  const int T = q.size(0), hk = qh.size(0);
  TORCH_CHECK(q.stride(2) == 1 && rq.is_contiguous() && qh.is_contiguous() && q.size(2) == D && qh.size(1) == ROWS,
              "wg_prep_q layout");
  auto stream = c10::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16, q.scalar_type(), "wg_prep_q", [&] {
    prep_q_kernel<scalar_t><<<hk * ROWS, D * NQ, 0, stream>>>(q.data_ptr<scalar_t>(), rq.data_ptr<float>(),
        reinterpret_cast<__half*>(qh.data_ptr()), T, G, q.stride(0), q.stride(1));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void wg_merge(torch::Tensor pm, torch::Tensor pl, torch::Tensor po, torch::Tensor ru, torch::Tensor out,
              c10::optional<torch::Tensor> lse_opt, int64_t NS, int64_t G) {
  const c10::cuda::CUDAGuard guard(out.device());
  const int T = out.size(0), H = out.size(1);
  TORCH_CHECK(out.is_contiguous() && ru.is_contiguous() && out.size(2) == D && NS <= 4096, "wg_merge layout");
  float* lse = lse_opt.has_value() ? lse_opt.value().data_ptr<float>() : nullptr;
  auto stream = c10::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16, out.scalar_type(), "wg_merge", [&] {
    merge_out_kernel<scalar_t><<<T * H, D * NQ, 2 * NS * sizeof(float), stream>>>(
        pm.data_ptr<float>(), pl.data_ptr<float>(), po.data_ptr<float>(), ru.data_ptr<float>(),
        out.data_ptr<scalar_t>(), lse, NS, H, G);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

_CPP_SRC = """
#include <torch/extension.h>
void wg_partial(torch::Tensor qh, torch::Tensor kc, torch::Tensor kn, torch::Tensor vc, torch::Tensor vn,
                c10::optional<torch::Tensor> anc_opt, torch::Tensor pm, torch::Tensor pl, torch::Tensor po,
                c10::optional<torch::Tensor> bmax_opt, torch::Tensor length, int64_t T, int64_t split_len,
                int64_t NS, int64_t G, double kscale, double vscale, int64_t variant,
                c10::optional<torch::Tensor> paths_opt);
void wg_prep_q(torch::Tensor q, torch::Tensor rq, torch::Tensor qh, int64_t G);
void wg_merge(torch::Tensor pm, torch::Tensor pl, torch::Tensor po, torch::Tensor ru, torch::Tensor out,
              c10::optional<torch::Tensor> lse_opt, int64_t NS, int64_t G);
"""

_EXT = {}
_SMS = {}
_ROT = {}


def cuda_source():
    return _CUDA_SRC.replace("@@WGMMA_FNS@@", _wg_fn("wgmma_s", 64, 0) + _wg_fn("wgmma_o", 128, 1) + _wg_fn_ss("wgmma_ss", 64))


def _ext(device):
    cap = torch.cuda.get_device_capability(device)
    if cap not in _EXT:
        if cap != (9, 0):
            raise RuntimeError("wg_read needs sm_90 (Hopper wgmma)")
        from torch.utils.cpp_extension import load_inline
        verbose = bool(os.environ.get("WG_READ_VERBOSE"))
        flags = ["-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a", "-fmad=false",
                 "--ptxas-options=-v" if verbose else "-lineinfo"]
        abl = int(os.environ.get("WG_READ_ABL", 0))
        only = int(os.environ.get("WG_READ_ONLY_PLAIN", 0))
        src = (f"#define WG_ABL {abl}\n" if abl else "") + ("#define WG_ONLY_PLAIN 1\n" if only else "") + cuda_source()
        _EXT[cap] = load_inline(name="bb_wg_read_v10" + (f"_abl{abl}" if abl else "") + ("_p" if only else ""),
                                cpp_sources=_CPP_SRC,
                                cuda_sources=src,
                                functions=["wg_partial", "wg_prep_q", "wg_merge"], extra_cuda_cflags=flags,
                                verbose=verbose)
    return _EXT[cap]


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


def plan(cap, hk, device):
    """Splits depend only on capacity, KV heads and SM count (never on T): WAVES waves of 2 CTAs per SM."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _SMS:
        _SMS[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    sms = _SMS[idx]
    splits = max(1, min(-(-cap // (2 * HBLK)), -(-(WAVES * CTAS_PER_SM * sms) // hk)))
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
    """Same contract as fast_read.fast_causal_decode (q [T, H, 128] unrotated post-RoPE, T <= 16, G <= 4).
    `tile_mode` is accepted and ignored. paths: int32 [PATHS_LEN] tree layout (paths_from_parents or built on the
    GPU), node i's K / V at slot length + i; each row then equals the chain row at its depth on its own path."""
    from experiments.exp_23_turbo_tree.kernel import evenly_spaced
    t, h, d = q.shape
    hk, cap, _ = kc.shape
    g = h // hk
    if d != 128 or kc.shape[-1] != 64 or h % hk or t > TPAD or t * g > ROWS or g not in (1, 2, 4):
        raise ValueError("wg_read: head dim 128, G in (1, 2, 4), T * G <= 64")
    if harvest and g != 4:
        raise ValueError("wg_read: harvest needs G = 4 (its per-token max shuffles assume 4 rows per token)")
    if kc.stride(2) != 1 or vc.stride(2) != 1 or kn.stride(1) != 1 or vn.stride(1) != 1 or kc.stride(1) != 64 \
            or vc.stride(1) != 64 or length.dtype != torch.int64:
        raise ValueError("wg_read expects row-contiguous codes / norms and an int64 length")
    step, off = evenly_spaced(codebook)
    if abs(off - 7.5) > 1e-6:
        raise ValueError("wg_read: 4-bit evenly spaced codebook only")
    rq, ru = _rot_mats(rot)
    ext = _ext(q.device)
    if q.stride(2) != 1:
        q = q.contiguous()
    qh = torch.empty(hk, ROWS, d, device=q.device, dtype=torch.float16)
    ext.wg_prep_q(q, rq, qh, g)
    ns, split_len = plan(cap, hk, q.device)
    pm = torch.empty(hk * ns * ROWS, device=q.device, dtype=torch.float32)
    pl = torch.empty_like(pm)
    po = torch.empty(hk * ns * ROWS, d, device=q.device, dtype=torch.float32)
    kscale = step * scale * 1.4426950408889634 / math.sqrt(d)
    vscale = step / math.sqrt(d)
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
    ext.wg_partial(qh, kc, kn, vc, vn, anc.contiguous() if anc is not None else None, pm, pl, po, blk_max, length,
                   t, split_len, ns, g, kscale, vscale, 0 if paths is not None else VARIANT, paths)
    out = torch.empty(t, h, d, device=q.device, dtype=q.dtype)
    lse = torch.empty(t, h, device=q.device, dtype=torch.float32) if return_lse else None
    ext.wg_merge(pm, pl, po, ru, out, lse, ns, g)
    if return_lse and ret_bmax:
        return out, blk_max, lse
    if return_lse:
        return out, lse
    return (out, blk_max) if ret_bmax else out
