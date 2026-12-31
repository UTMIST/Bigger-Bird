"""Fast CUDA C++ head-selective 4-bit TurboKV attention kernel (`fast_head_selective_attend`).

Combines two 4-warp cooperative-unpack single-pass MMA kernels (T <= 16 = 64 rows in ONE CTA, 0 spills):
  1. `dense_coop_indexed`: scans the full 4-bit TurboKV cache ONLY for `dense_ids` (DuoAttention retrieval heads),
     scaling split-K across all SMs so even nd = 1/8 head saturates HBM3 bandwidth (~2.2-2.5 TB/s on H100).
  2. `stream_coop_indexed`: scans ONLY sink + window for `sparse_ids` in ONE CTA per head with ZERO split-K merge.
     It loads 128-token stages from L0's window block on; each row at position p masks to k < sink or k >= p - window
     (p = L0 + row, or L0 + depth in a tree), so row j of a T-row verify equals the one-token step at L0 + j bit for bit.

Both kernels support causal masks AND 64-bit tree ancestor masks (`anc`), and write rotated FP32 outputs into
a shared `OUT[tpad, H, D]` buffer before ONE un-rotation matmul `out @ rot.T`.
"""
import math
import os
from functools import lru_cache

import torch

TPAD = 16
BS = 128


def evenly_spaced(codebook):
    cb = codebook.tolist() if torch.is_tensor(codebook) else [float(c) for c in codebook]
    steps = [b - a for a, b in zip(cb, cb[1:])]
    if len(cb) > 16 or max(steps) - min(steps) >= 1e-5 * max(steps):
        raise NotImplementedError("evenly spaced codebook only")
    return steps[0], (len(cb) - 1) / 2


def split_head_ids(head_dense):
    """Precompute compact GPU index tensors (dense_ids, sparse_ids) from 1D bool/int mask [Hkv] (outside graph)."""
    m = head_dense.bool()
    dense_ids = torch.nonzero(m, as_tuple=False).view(-1).to(torch.int32).contiguous()
    sparse_ids = torch.nonzero(~m, as_tuple=False).view(-1).to(torch.int32).contiguous()
    return dense_ids, sparse_ids


_CUDA_SRC = r"""
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>

namespace {

__device__ __forceinline__ uint32_t lop_lo(uint32_t x) {
  uint32_t r; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(x), "n"(0x000F000F), "n"(0x64006400)); return r;
}
__device__ __forceinline__ uint32_t lop_hi(uint32_t x) {
  uint32_t r; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(x), "n"(0x00F000F0), "n"(0x64006400)); return r;
}
__device__ __forceinline__ uint32_t fix_lo(uint32_t h) {
  uint32_t r; asm("sub.f16x2 %0, %1, %2;" : "=r"(r) : "r"(h), "r"(0x64006400u)); return r;
}
__device__ __forceinline__ uint32_t fix_hi(uint32_t h) {
  uint32_t r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(h), "r"(0x2C002C00u), "r"(0xD400D400u)); return r;
}
__device__ __forceinline__ void mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
template <int D>
__device__ __forceinline__ int swz_c16(int row, int c16) {
  if constexpr (D == 128) return c16 ^ (row & 7);
  else return c16 ^ (((row & 1) << 2) | ((row >> 1) & 3));
}
__device__ __forceinline__ float ex2(float x) {
  float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src, int src_bytes) {
  uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(s), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }
__device__ __forceinline__ uint32_t pack(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&h);
}

template <int D, int STAGES>
struct CoopCfg {
  static constexpr int BS = 128, ROWB = D / 2, NT = D / 8, KSTEPS = D / 16, C16 = D / 8;
  static constexpr int CPK = ROWB / 16, NTHR = 128;
  static constexpr int KPI = NTHR / CPK, NCI = BS / KPI, NPT = (2 * BS) / NTHR;
  static constexpr int STAGE_BYTES = 2 * BS * ROWB + 8 * BS;
  static constexpr int PIPE_BYTES = STAGES * STAGE_BYTES;
  static constexpr bool SEP_KV = (STAGES == 3);
  static constexpr int SF16_BYTES = 32 * D * 2;
  static constexpr int SMEM = PIPE_BYTES + (SEP_KV ? 2 * SF16_BYTES : SF16_BYTES);
};

template <int D>
__device__ __forceinline__ void unpack_32_dev(const uint8_t* src32, uint4* dst, int tid) {
  constexpr int ROWB = D / 2, C16 = D / 8;
  const int ur = tid >> 2, uch = tid & 3;
  if constexpr (D == 128) {
    const uint4 raw = *reinterpret_cast<const uint4*>(src32 + ur * ROWB + uch * 16);
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
    uint32_t lo[8], hi[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t x = w[i], y = x >> 8;
      lo[2 * i]     = fix_lo(lop_lo(x));
      lo[2 * i + 1] = fix_lo(lop_lo(y));
      hi[2 * i]     = fix_hi(lop_hi(x));
      hi[2 * i + 1] = fix_hi(lop_hi(y));
    }
    dst[ur * C16 + swz_c16<128>(ur, 2 * uch)]         = make_uint4(lo[0], lo[1], lo[2], lo[3]);
    dst[ur * C16 + swz_c16<128>(ur, 2 * uch + 1)]     = make_uint4(lo[4], lo[5], lo[6], lo[7]);
    dst[ur * C16 + swz_c16<128>(ur, 8 + 2 * uch)]     = make_uint4(hi[0], hi[1], hi[2], hi[3]);
    dst[ur * C16 + swz_c16<128>(ur, 8 + 2 * uch + 1)] = make_uint4(hi[4], hi[5], hi[6], hi[7]);
  } else {
    const uint2 raw = *reinterpret_cast<const uint2*>(src32 + ur * ROWB + uch * 8);
    const uint32_t w[2] = {raw.x, raw.y};
    uint32_t lo[4], hi[4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint32_t x = w[i], y = x >> 8;
      lo[2 * i]     = fix_lo(lop_lo(x));
      lo[2 * i + 1] = fix_lo(lop_lo(y));
      hi[2 * i]     = fix_hi(lop_hi(x));
      hi[2 * i + 1] = fix_hi(lop_hi(y));
    }
    dst[ur * C16 + swz_c16<64>(ur, uch)]     = make_uint4(lo[0], lo[1], lo[2], lo[3]);
    dst[ur * C16 + swz_c16<64>(ur, 4 + uch)] = make_uint4(hi[0], hi[1], hi[2], hi[3]);
  }
}

// =========================================================================
// 1) Dense indexed 4-warp cooperative single-pass kernel (reads ONLY HEAD_IDS)
// =========================================================================
template <int D, int STAGES, int MINB, bool TREE, bool INDEXED>
__global__ void __launch_bounds__(128, MINB)
dense_coop_kernel(const __half* __restrict__ Q, const uint8_t* __restrict__ KC, const __half* __restrict__ KN,
                  const uint8_t* __restrict__ VC, const __half* __restrict__ VN,
                  const int32_t* __restrict__ HEAD_IDS, const int64_t* __restrict__ ANC,
                  float* __restrict__ PM, float* __restrict__ PL, float* __restrict__ PO,
                  const int64_t* __restrict__ LP,
                  int64_t skc0, int64_t skn0, int64_t svc0, int64_t svn0,
                  int T, int R, int RPT, int split_len, int NS, int G, float off, float kscale, float vscale) {
  using C = CoopCfg<D, STAGES>;
  extern __shared__ __align__(16) uint8_t smem[];
  const int rb = blockIdx.x, split = blockIdx.y, hslot = blockIdx.z;
  const int kv = INDEXED ? static_cast<int>(HEAD_IDS[hslot]) : hslot;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const int L0 = static_cast<int>(LP[0]);
  const int N = L0 + T;
  const int j0 = split * split_len;
  const int j1 = min(j0 + split_len, N);
  const int nst = j1 > j0 ? (j1 - j0 + C::BS - 1) / C::BS : 0;
  const uint8_t* kcb = KC + static_cast<int64_t>(kv) * skc0;
  const uint8_t* vcb = VC + static_cast<int64_t>(kv) * svc0;
  const __half* knb = KN + static_cast<int64_t>(kv) * skn0;
  const __half* vnb = VN + static_cast<int64_t>(kv) * svn0;

  uint4* sKF16 = reinterpret_cast<uint4*>(smem + C::PIPE_BYTES);
  uint4* sVF16 = C::SEP_KV ? (sKF16 + (C::SF16_BYTES / 16)) : sKF16;

  const int row0 = (rb * 4 + warp) * 16;
  const bool active = (row0 < R);
  uint32_t qa_reg[C::KSTEPS][4];
  float offq[2] = {0.f, 0.f};
  int lim[2] = {-1, -1};
  uint64_t anc_mask[2] = {0ULL, 0ULL};
  if (active) {
    const __half* qb = Q + (static_cast<int64_t>(kv) * RPT + row0) * D;
    float qs[2] = {0.f, 0.f};
#pragma unroll
    for (int s = 0; s < C::KSTEPS; ++s) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int r = g + 8 * (k & 1), col = s * 16 + 2 * q + 8 * (k >> 1);
        qa_reg[s][k] = *reinterpret_cast<const uint32_t*>(qb + r * D + col);
        __half2 h = *reinterpret_cast<__half2*>(&qa_reg[s][k]);
        qs[k & 1] = __fadd_rn(qs[k & 1], __low2float(h));
        qs[k & 1] = __fadd_rn(qs[k & 1], __high2float(h));
      }
    }
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      float v = qs[hr];
      v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
      v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
      offq[hr] = __fmul_rn(off, v);
      const int grow = row0 + g + 8 * hr;
      const int tok = grow / G;
      lim[hr] = min(L0 + tok, j1 - 1);
      if constexpr (TREE) {
        anc_mask[hr] = (grow < R) ? static_cast<uint64_t>(ANC[tok]) : 0ULL;
      }
    }
  }

  float acc[C::NT][4], aps[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int j = 0; j < C::NT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  float mx[2] = {-1.0e20f, -1.0e20f}, den[2] = {0.f, 0.f};

  const uint8_t* kp = kcb + static_cast<int64_t>(j0) * C::ROWB + tid * 16;
  const uint8_t* vp = vcb + static_cast<int64_t>(j0) * C::ROWB + tid * 16;
  int ibase = j0;
  auto issue = [&](int buf) {
    uint8_t* sb = smem + buf * C::STAGE_BYTES;
    if (ibase + C::BS <= j1) {
#pragma unroll
      for (int k = 0; k < C::NCI; ++k) {
        cp_async16(sb + tid * 16 + k * C::NTHR * 16, kp + k * C::NTHR * 16, 16);
        cp_async16(sb + C::BS * C::ROWB + tid * 16 + k * C::NTHR * 16, vp + k * C::NTHR * 16, 16);
      }
    } else {
#pragma unroll
      for (int k = 0; k < C::NCI; ++k) {
        const bool ok = ibase + k * C::KPI + tid / C::CPK < j1;
        cp_async16(sb + tid * 16 + k * C::NTHR * 16, ok ? kp + k * C::NTHR * 16 : kcb, ok ? 16 : 0);
        cp_async16(sb + C::BS * C::ROWB + tid * 16 + k * C::NTHR * 16, ok ? vp + k * C::NTHR * 16 : vcb, ok ? 16 : 0);
      }
    }
    kp += C::BS * C::ROWB;
    vp += C::BS * C::ROWB;
    ibase += C::BS;
  };

  const __half* np[C::NPT];
  int noff[C::NPT];
#pragma unroll
  for (int k = 0; k < C::NPT; ++k) {
    const int c = tid + k * C::NTHR;
    np[k] = (c >= C::BS ? vnb + c - C::BS : knb + c) + j0;
    noff[k] = c >= C::BS ? c - C::BS : c;
  }
  int nbase = j0;
  auto nload = [&](float* nr) {
#pragma unroll
    for (int k = 0; k < C::NPT; ++k) {
      const float x = (nbase + C::BS <= j1 || nbase + noff[k] < j1) ? __half2float(*np[k]) : 0.f;
      nr[k] = (tid + k * C::NTHR < C::BS) ? __fmul_rn(x, kscale) : x;
      np[k] += C::BS;
    }
    nbase += C::BS;
  };
  auto nstore = [&](int buf, const float* nr) {
    float* sn = reinterpret_cast<float*>(smem + buf * C::STAGE_BYTES + 2 * C::BS * C::ROWB);
#pragma unroll
    for (int k = 0; k < C::NPT; ++k) sn[tid + k * C::NTHR] = nr[k];
  };

  auto compute_stage = [&](int stage_base, int buf) {
    const uint8_t* sb = smem + buf * C::STAGE_BYTES;
    const uint8_t* sK = sb;
    const uint8_t* sV = sb + C::BS * C::ROWB;
    const float* sKN = reinterpret_cast<const float*>(sb + 2 * C::BS * C::ROWB);
    const float* sVN = sKN + C::BS;

#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const int sub_off = sub * 32;
      const int sub_base = stage_base + sub_off;
      if (sub > 0) __syncthreads();
      unpack_32_dev<D>(sK + sub_off * C::ROWB, sKF16, tid);
      if constexpr (C::SEP_KV) unpack_32_dev<D>(sV + sub_off * C::ROWB, sVF16, tid);
      __syncthreads();

      uint32_t pa[2][4];
      if (active) {
        float sa[2][2][4];
#pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
          sa[grp][0][0] = sa[grp][0][1] = sa[grp][0][2] = sa[grp][0][3] = 0.f;
          sa[grp][1][0] = sa[grp][1][1] = sa[grp][1][2] = sa[grp][1][3] = 0.f;
          const int lr = grp * 16 + ((lane >> 4) * 8) + (lane & 7);
          const int lc_off = (lane >> 3) & 1;
#pragma unroll
          for (int s = 0; s < C::KSTEPS; ++s) {
            uint32_t b0, b1, b2, b3;
            ldmatrix_x4(b0, b1, b2, b3, &sKF16[lr * C::C16 + swz_c16<D>(lr, 2 * s + lc_off)]);
            mma(sa[grp][0], qa_reg[s], b0, b1);
            mma(sa[grp][1], qa_reg[s], b2, b3);
          }
#pragma unroll
          for (int nt = 0; nt < 2; ++nt) {
            const float2 ksc2 = *reinterpret_cast<const float2*>(sKN + sub_off + grp * 16 + nt * 8 + 2 * q);
            const float ksc[2] = {ksc2.x, ksc2.y};
            float* c = sa[grp][nt];
#pragma unroll
            for (int e = 0; e < 2; ++e)
#pragma unroll
              for (int hr = 0; hr < 2; ++hr)
                c[2 * hr + e] = __fmul_rn(__fsub_rn(c[2 * hr + e], offq[hr]), ksc[e]);
          }
        }
        const bool full = TREE ? (sub_base + 31 < L0 && sub_base + 31 < j1)
                               : (sub_base + 31 <= min(lim[0], lim[1]));
        if (!full) {
#pragma unroll
          for (int grp = 0; grp < 2; ++grp)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
              for (int e = 0; e < 2; ++e) {
                const int pos = sub_base + grp * 16 + nt * 8 + 2 * q + e;
#pragma unroll
                for (int hr = 0; hr < 2; ++hr) {
                  bool vis;
                  if constexpr (TREE) {
                    if (pos >= j1) vis = false;
                    else if (pos < L0) vis = true;
                    else vis = ((anc_mask[hr] >> (pos - L0)) & 1ULL) != 0ULL;
                  } else {
                    vis = (pos <= lim[hr]);
                  }
                  if (!vis) sa[grp][nt][2 * hr + e] = -INFINITY;
                }
              }
        }
        float al[2];
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          float m = -INFINITY;
#pragma unroll
          for (int grp = 0; grp < 2; ++grp)
            m = fmaxf(m, fmaxf(fmaxf(sa[grp][0][2 * hr], sa[grp][0][2 * hr + 1]),
                               fmaxf(sa[grp][1][2 * hr], sa[grp][1][2 * hr + 1])));
          m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
          m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
          const float nw = fmaxf(fmaxf(mx[hr], m), -1.0e20f);
          al[hr] = ex2(__fsub_rn(mx[hr], nw));
          mx[hr] = nw;
          den[hr] = __fmul_rn(den[hr], al[hr]);
        }
        if (__any_sync(0xffffffffu, al[0] != 1.f || al[1] != 1.f)) {
#pragma unroll
          for (int j = 0; j < C::NT; ++j) {
            acc[j][0] = __fmul_rn(acc[j][0], al[0]); acc[j][1] = __fmul_rn(acc[j][1], al[0]);
            acc[j][2] = __fmul_rn(acc[j][2], al[1]); acc[j][3] = __fmul_rn(acc[j][3], al[1]);
          }
          aps[0] = __fmul_rn(aps[0], al[0]); aps[1] = __fmul_rn(aps[1], al[0]);
          aps[2] = __fmul_rn(aps[2], al[1]); aps[3] = __fmul_rn(aps[3], al[1]);
        }
#pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
          const float2 vn0 = *reinterpret_cast<const float2*>(sVN + sub_off + grp * 16 + 2 * q);
          const float2 vn1 = *reinterpret_cast<const float2*>(sVN + sub_off + grp * 16 + 8 + 2 * q);
          const float vf[2][2] = {{vn0.x, vn0.y}, {vn1.x, vn1.y}};
          float pv[2][2][2];
#pragma unroll
          for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int hr = 0; hr < 2; ++hr)
#pragma unroll
              for (int e = 0; e < 2; ++e) {
                const float p = ex2(__fsub_rn(sa[grp][nt][2 * hr + e], mx[hr]));
                den[hr] = __fadd_rn(den[hr], p);
                pv[nt][hr][e] = __fmul_rn(p, vf[nt][e]);
              }
          pa[grp][0] = pack(pv[0][0][0], pv[0][0][1]);
          pa[grp][1] = pack(pv[0][1][0], pv[0][1][1]);
          pa[grp][2] = pack(pv[1][0][0], pv[1][0][1]);
          pa[grp][3] = pack(pv[1][1][0], pv[1][1][1]);
          mma(aps, pa[grp], 0x3C003C00u, 0x3C003C00u);
        }
      }
      if constexpr (!C::SEP_KV) {
        __syncthreads();
        unpack_32_dev<D>(sV + sub_off * C::ROWB, sVF16, tid);
        __syncthreads();
      }
      if (active) {
#pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
          const int lr = grp * 16 + (((lane >> 3) & 1) * 8) + (lane & 7);
          const int lc_off = lane >> 4;
#pragma unroll
          for (int db = 0; db < C::KSTEPS; ++db) {
            uint32_t b0a, b0b, b1a, b1b;
            ldmatrix_x4_trans(b0a, b0b, b1a, b1b, &sVF16[lr * C::C16 + swz_c16<D>(lr, 2 * db + lc_off)]);
            mma(acc[2 * db],     pa[grp], b0a, b0b);
            mma(acc[2 * db + 1], pa[grp], b1a, b1b);
          }
        }
      }
    }
  };

#pragma unroll
  for (int st = 0; st < STAGES - 1; ++st) {
    if (st < nst) {
      issue(st);
      float nr[C::NPT];
      nload(nr);
      nstore(st, nr);
    }
    cp_commit();
  }
  int rbuf = 0, wbuf = STAGES - 1;
  for (int it = 0; it < nst; ++it) {
    const bool pre = it + STAGES - 1 < nst;
    float nr[C::NPT];
    if (pre) nload(nr);
    cp_wait<STAGES - 2>();
    __syncthreads();
    if (pre) issue(wbuf);
    cp_commit();
    compute_stage(j0 + it * C::BS, rbuf);
    if (pre) nstore(wbuf, nr);
    rbuf = rbuf + 1 == STAGES ? 0 : rbuf + 1;
    wbuf = wbuf + 1 == STAGES ? 0 : wbuf + 1;
  }
  cp_wait<0>();

  if (active) {
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int grow = row0 + g + 8 * hr;
      if (grow >= R) continue;
      const int64_t orow = (static_cast<int64_t>(hslot) * NS + split) * RPT + grow;
      float dv = den[hr];
      dv = __fadd_rn(dv, __shfl_xor_sync(0xffffffffu, dv, 1));
      dv = __fadd_rn(dv, __shfl_xor_sync(0xffffffffu, dv, 2));
      const float pv = aps[2 * hr];
      if (q == 0) { PM[orow] = mx[hr]; PL[orow] = dv; }
#pragma unroll
      for (int j = 0; j < C::NT; ++j) {
        const float o0 = __fmul_rn(__fsub_rn(acc[j][2 * hr], __fmul_rn(off, pv)), vscale);
        const float o1 = __fmul_rn(__fsub_rn(acc[j][2 * hr + 1], __fmul_rn(off, pv)), vscale);
        *reinterpret_cast<float2*>(PO + orow * D + 8 * j + 2 * q) = make_float2(o0, o1);
      }
    }
  }
}

// =========================================================================
// 2) Streaming indexed 4-warp cooperative single-pass kernel (NO split-K!)
//    Window start block `w0_blk` is anchored on `L0` (not L0+T) for 100%
//    bit-identical row invariance across T = 1..16!
// =========================================================================
template <int D, int STAGES, bool TREE, bool INDEXED>
__global__ void __launch_bounds__(128, 2)
stream_coop_kernel(const __half* __restrict__ Q, const uint8_t* __restrict__ KC, const __half* __restrict__ KN,
                   const uint8_t* __restrict__ VC, const __half* __restrict__ VN,
                   const int32_t* __restrict__ SPARSE_IDS, const int64_t* __restrict__ ANC,
                   float* __restrict__ OUT, float* __restrict__ PM, float* __restrict__ PL,
                   float* __restrict__ PO, const int64_t* __restrict__ LP,
                   int64_t skc0, int64_t skn0, int64_t svc0, int64_t svn0,
                   int T, int R, int RPT, int H, int G, int nsink, int window, int NSPL,
                   float off, float kscale, float vscale) {
  using C = CoopCfg<D, STAGES>;
  extern __shared__ __align__(16) uint8_t smem[];
  const int rb = blockIdx.x, split = blockIdx.y, hslot = blockIdx.z;
  const int kv = INDEXED ? static_cast<int>(SPARSE_IDS[hslot]) : hslot;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const int L0 = static_cast<int>(LP[0]);
  const int N = L0 + T;
  const int end_blk = (N + C::BS - 1) / C::BS;
  const int w0_blk = max(nsink, (L0 > window ? (L0 - window) / C::BS : 0));
  const int n_sink_active = min(nsink, end_blk);
  // NSPL > 1: CTA `split` takes the sink / window blocks whose ABSOLUTE index is = split (mod NSPL), so each split's
  // visible keys for a row at position p depend only on p (not on L0 or T) and the split partials stay row-invariant.
  const int cs = n_sink_active > split ? (n_sink_active - 1 - split) / NSPL + 1 : 0;
  const int bw0 = w0_blk + ((split - w0_blk % NSPL) % NSPL + NSPL) % NSPL;
  const int cw = bw0 < end_blk ? (end_blk - 1 - bw0) / NSPL + 1 : 0;
  const int nst = cs + cw;

  const uint8_t* kcb = KC + static_cast<int64_t>(kv) * skc0;
  const uint8_t* vcb = VC + static_cast<int64_t>(kv) * svc0;
  const __half* knb = KN + static_cast<int64_t>(kv) * skn0;
  const __half* vnb = VN + static_cast<int64_t>(kv) * svn0;

  uint4* sKF16 = reinterpret_cast<uint4*>(smem + C::PIPE_BYTES);
  uint4* sVF16 = C::SEP_KV ? (sKF16 + (C::SF16_BYTES / 16)) : sKF16;

  const int row0 = (rb * 4 + warp) * 16;
  const bool active = (row0 < R);
  uint32_t qa_reg[C::KSTEPS][4];
  float offq[2] = {0.f, 0.f};
  int lim[2] = {-1, -1};
  uint64_t anc_mask[2] = {0ULL, 0ULL};
  // Per-row window start: a row at position p sees keys k < sink_tok or k >= p - window (p = L0 + tok causal,
  // L0 + depth in a tree), so a verify row equals the one-token step at that position bit for bit.
  const int sink_tok = nsink * C::BS;
  int wst[2] = {0, 0};
  if (active) {
    const __half* qb = Q + (static_cast<int64_t>(kv) * RPT + row0) * D;
    float qs[2] = {0.f, 0.f};
#pragma unroll
    for (int s = 0; s < C::KSTEPS; ++s) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int r = g + 8 * (k & 1), col = s * 16 + 2 * q + 8 * (k >> 1);
        qa_reg[s][k] = *reinterpret_cast<const uint32_t*>(qb + r * D + col);
        __half2 h = *reinterpret_cast<__half2*>(&qa_reg[s][k]);
        qs[k & 1] = __fadd_rn(qs[k & 1], __low2float(h));
        qs[k & 1] = __fadd_rn(qs[k & 1], __high2float(h));
      }
    }
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      float v = qs[hr];
      v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
      v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
      offq[hr] = __fmul_rn(off, v);
      const int grow = row0 + g + 8 * hr;
      const int tok = grow / G;
      lim[hr] = min(L0 + tok, N - 1);
      wst[hr] = L0 + tok - window;
      if constexpr (TREE) {
        anc_mask[hr] = (grow < R) ? static_cast<uint64_t>(ANC[tok]) : 0ULL;
        wst[hr] = L0 + max(__popcll(anc_mask[hr]) - 1, 0) - window;
      }
    }
  }
  const int wst_max = max(wst[0], wst[1]);

  float acc[C::NT][4], aps[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int j = 0; j < C::NT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  float mx[2] = {-1.0e20f, -1.0e20f}, den[2] = {0.f, 0.f};

  auto stage_base_of = [&](int st) -> int {
    const int blk = (st < cs) ? (split + st * NSPL) : (bw0 + (st - cs) * NSPL);
    return blk * C::BS;
  };

  auto issue_st = [&](int st, int buf) {
    const int jbase = stage_base_of(st);
    uint8_t* sb = smem + buf * C::STAGE_BYTES;
    const uint8_t* kp = kcb + static_cast<int64_t>(jbase) * C::ROWB + tid * 16;
    const uint8_t* vp = vcb + static_cast<int64_t>(jbase) * C::ROWB + tid * 16;
    if (jbase + C::BS <= N) {
#pragma unroll
      for (int k = 0; k < C::NCI; ++k) {
        cp_async16(sb + tid * 16 + k * C::NTHR * 16, kp + k * C::NTHR * 16, 16);
        cp_async16(sb + C::BS * C::ROWB + tid * 16 + k * C::NTHR * 16, vp + k * C::NTHR * 16, 16);
      }
    } else {
#pragma unroll
      for (int k = 0; k < C::NCI; ++k) {
        const bool ok = jbase + k * C::KPI + tid / C::CPK < N;
        cp_async16(sb + tid * 16 + k * C::NTHR * 16, ok ? kp + k * C::NTHR * 16 : kcb, ok ? 16 : 0);
        cp_async16(sb + C::BS * C::ROWB + tid * 16 + k * C::NTHR * 16, ok ? vp + k * C::NTHR * 16 : vcb, ok ? 16 : 0);
      }
    }
  };
  auto nload_st = [&](int st, float* nr) {
    const int jbase = stage_base_of(st);
#pragma unroll
    for (int k = 0; k < C::NPT; ++k) {
      const int c = tid + k * C::NTHR;
      const int off_c = c >= C::BS ? c - C::BS : c;
      const __half* p = (c >= C::BS ? vnb : knb) + jbase + off_c;
      const float x = (jbase + off_c < N) ? __half2float(*p) : 0.f;
      nr[k] = (c < C::BS) ? __fmul_rn(x, kscale) : x;
    }
  };
  auto nstore = [&](int buf, const float* nr) {
    float* sn = reinterpret_cast<float*>(smem + buf * C::STAGE_BYTES + 2 * C::BS * C::ROWB);
#pragma unroll
    for (int k = 0; k < C::NPT; ++k) sn[tid + k * C::NTHR] = nr[k];
  };

  auto compute_stage = [&](int stage_base, int buf) {
    const uint8_t* sb = smem + buf * C::STAGE_BYTES;
    const uint8_t* sK = sb;
    const uint8_t* sV = sb + C::BS * C::ROWB;
    const float* sKN = reinterpret_cast<const float*>(sb + 2 * C::BS * C::ROWB);
    const float* sVN = sKN + C::BS;

#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const int sub_off = sub * 32;
      const int sub_base = stage_base + sub_off;
      if (sub > 0) __syncthreads();
      unpack_32_dev<D>(sK + sub_off * C::ROWB, sKF16, tid);
      if constexpr (C::SEP_KV) unpack_32_dev<D>(sV + sub_off * C::ROWB, sVF16, tid);
      __syncthreads();

      uint32_t pa[2][4];
      if (active) {
        float sa[2][2][4];
#pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
          sa[grp][0][0] = sa[grp][0][1] = sa[grp][0][2] = sa[grp][0][3] = 0.f;
          sa[grp][1][0] = sa[grp][1][1] = sa[grp][1][2] = sa[grp][1][3] = 0.f;
          const int lr = grp * 16 + ((lane >> 4) * 8) + (lane & 7);
          const int lc_off = (lane >> 3) & 1;
#pragma unroll
          for (int s = 0; s < C::KSTEPS; ++s) {
            uint32_t b0, b1, b2, b3;
            ldmatrix_x4(b0, b1, b2, b3, &sKF16[lr * C::C16 + swz_c16<D>(lr, 2 * s + lc_off)]);
            mma(sa[grp][0], qa_reg[s], b0, b1);
            mma(sa[grp][1], qa_reg[s], b2, b3);
          }
#pragma unroll
          for (int nt = 0; nt < 2; ++nt) {
            const float2 ksc2 = *reinterpret_cast<const float2*>(sKN + sub_off + grp * 16 + nt * 8 + 2 * q);
            const float ksc[2] = {ksc2.x, ksc2.y};
            float* c = sa[grp][nt];
#pragma unroll
            for (int e = 0; e < 2; ++e)
#pragma unroll
              for (int hr = 0; hr < 2; ++hr)
                c[2 * hr + e] = __fmul_rn(__fsub_rn(c[2 * hr + e], offq[hr]), ksc[e]);
          }
        }
        const bool in_win = sub_base + 31 < sink_tok || sub_base >= wst_max;
        const bool full = in_win && (TREE ? (sub_base + 31 < L0 && sub_base + 31 < N)
                                          : (sub_base + 31 <= min(lim[0], lim[1])));
        if (!full) {
#pragma unroll
          for (int grp = 0; grp < 2; ++grp)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
              for (int e = 0; e < 2; ++e) {
                const int pos = sub_base + grp * 16 + nt * 8 + 2 * q + e;
#pragma unroll
                for (int hr = 0; hr < 2; ++hr) {
                  bool vis;
                  if constexpr (TREE) {
                    if (pos >= N) vis = false;
                    else if (pos < L0) vis = true;
                    else vis = ((anc_mask[hr] >> (pos - L0)) & 1ULL) != 0ULL;
                  } else {
                    vis = (pos <= lim[hr]);
                  }
                  vis = vis && (pos < sink_tok || pos >= wst[hr]);
                  if (!vis) sa[grp][nt][2 * hr + e] = -INFINITY;
                }
              }
        }
        float al[2];
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          float m = -INFINITY;
#pragma unroll
          for (int grp = 0; grp < 2; ++grp)
            m = fmaxf(m, fmaxf(fmaxf(sa[grp][0][2 * hr], sa[grp][0][2 * hr + 1]),
                               fmaxf(sa[grp][1][2 * hr], sa[grp][1][2 * hr + 1])));
          m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
          m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
          const float nw = fmaxf(fmaxf(mx[hr], m), -1.0e20f);
          al[hr] = ex2(__fsub_rn(mx[hr], nw));
          mx[hr] = nw;
          den[hr] = __fmul_rn(den[hr], al[hr]);
        }
        if (__any_sync(0xffffffffu, al[0] != 1.f || al[1] != 1.f)) {
#pragma unroll
          for (int j = 0; j < C::NT; ++j) {
            acc[j][0] = __fmul_rn(acc[j][0], al[0]); acc[j][1] = __fmul_rn(acc[j][1], al[0]);
            acc[j][2] = __fmul_rn(acc[j][2], al[1]); acc[j][3] = __fmul_rn(acc[j][3], al[1]);
          }
          aps[0] = __fmul_rn(aps[0], al[0]); aps[1] = __fmul_rn(aps[1], al[0]);
          aps[2] = __fmul_rn(aps[2], al[1]); aps[3] = __fmul_rn(aps[3], al[1]);
        }
#pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
          const float2 vn0 = *reinterpret_cast<const float2*>(sVN + sub_off + grp * 16 + 2 * q);
          const float2 vn1 = *reinterpret_cast<const float2*>(sVN + sub_off + grp * 16 + 8 + 2 * q);
          const float vf[2][2] = {{vn0.x, vn0.y}, {vn1.x, vn1.y}};
          float pv[2][2][2];
#pragma unroll
          for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int hr = 0; hr < 2; ++hr)
#pragma unroll
              for (int e = 0; e < 2; ++e) {
                const float p = ex2(__fsub_rn(sa[grp][nt][2 * hr + e], mx[hr]));
                den[hr] = __fadd_rn(den[hr], p);
                pv[nt][hr][e] = __fmul_rn(p, vf[nt][e]);
              }
          pa[grp][0] = pack(pv[0][0][0], pv[0][0][1]);
          pa[grp][1] = pack(pv[0][1][0], pv[0][1][1]);
          pa[grp][2] = pack(pv[1][0][0], pv[1][0][1]);
          pa[grp][3] = pack(pv[1][1][0], pv[1][1][1]);
          mma(aps, pa[grp], 0x3C003C00u, 0x3C003C00u);
        }
      }
      if constexpr (!C::SEP_KV) {
        __syncthreads();
        unpack_32_dev<D>(sV + sub_off * C::ROWB, sVF16, tid);
        __syncthreads();
      }
      if (active) {
#pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
          const int lr = grp * 16 + (((lane >> 3) & 1) * 8) + (lane & 7);
          const int lc_off = lane >> 4;
#pragma unroll
          for (int db = 0; db < C::KSTEPS; ++db) {
            uint32_t b0a, b0b, b1a, b1b;
            ldmatrix_x4_trans(b0a, b0b, b1a, b1b, &sVF16[lr * C::C16 + swz_c16<D>(lr, 2 * db + lc_off)]);
            mma(acc[2 * db],     pa[grp], b0a, b0b);
            mma(acc[2 * db + 1], pa[grp], b1a, b1b);
          }
        }
      }
    }
  };

#pragma unroll
  for (int st = 0; st < STAGES - 1; ++st) {
    if (st < nst) {
      issue_st(st, st);
      float nr[C::NPT];
      nload_st(st, nr);
      nstore(st, nr);
    }
    cp_commit();
  }
  int rbuf = 0, wbuf = STAGES - 1;
  for (int it = 0; it < nst; ++it) {
    const bool pre = it + STAGES - 1 < nst;
    float nr[C::NPT];
    if (pre) nload_st(it + STAGES - 1, nr);
    cp_wait<STAGES - 2>();
    __syncthreads();
    if (pre) issue_st(it + STAGES - 1, wbuf);
    cp_commit();
    compute_stage(stage_base_of(it), rbuf);
    if (pre) nstore(wbuf, nr);
    rbuf = rbuf + 1 == STAGES ? 0 : rbuf + 1;
    wbuf = wbuf + 1 == STAGES ? 0 : wbuf + 1;
  }
  cp_wait<0>();

  if (PM != nullptr) {   // split partials -> PM/PL/PO[(hslot * NSPL + split) * RPT + row] (stream_merge_out_kernel)
    if (active) {
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        const int grow = row0 + g + 8 * hr;
        if (grow >= R) continue;
        const int64_t orow = (static_cast<int64_t>(hslot) * NSPL + split) * RPT + grow;
        float dv = den[hr];
        dv = __fadd_rn(dv, __shfl_xor_sync(0xffffffffu, dv, 1));
        dv = __fadd_rn(dv, __shfl_xor_sync(0xffffffffu, dv, 2));
        const float pv = aps[2 * hr];
        if (q == 0) { PM[orow] = mx[hr]; PL[orow] = dv; }
#pragma unroll
        for (int j = 0; j < C::NT; ++j) {
          const float o0 = __fmul_rn(__fsub_rn(acc[j][2 * hr], __fmul_rn(off, pv)), vscale);
          const float o1 = __fmul_rn(__fsub_rn(acc[j][2 * hr + 1], __fmul_rn(off, pv)), vscale);
          *reinterpret_cast<float2*>(PO + orow * D + 8 * j + 2 * q) = make_float2(o0, o1);
        }
      }
    }
    return;
  }
  // Write normalized rotated output DIRECTLY to OUT[tok, kv*G + g_loc, d] (ZERO merge kernel!)
  if (active) {
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int grow = row0 + g + 8 * hr;
      if (grow >= R) continue;
      const int tok = grow / G;
      const int g_loc = grow % G;
      const int out_h = kv * G + g_loc;
      float dv = den[hr];
      dv = __fadd_rn(dv, __shfl_xor_sync(0xffffffffu, dv, 1));
      dv = __fadd_rn(dv, __shfl_xor_sync(0xffffffffu, dv, 2));
      const float inv = (dv > 1.0e-30f) ? (vscale / dv) : 0.f;
      const float pv = aps[2 * hr];
      float* dst = OUT + (static_cast<int64_t>(tok) * H + out_h) * D;
#pragma unroll
      for (int j = 0; j < C::NT; ++j) {
        const float o0 = __fmul_rn(__fsub_rn(acc[j][2 * hr], __fmul_rn(off, pv)), inv);
        const float o1 = __fmul_rn(__fsub_rn(acc[j][2 * hr + 1], __fmul_rn(off, pv)), inv);
        *reinterpret_cast<float2*>(dst + 8 * j + 2 * q) = make_float2(o0, o1);
      }
    }
  }
}

// =========================================================================
// 3) Fast indexed split-K merge for dense heads -> OUT[tok, kv*G + g_loc, d]
// =========================================================================
template <int D, bool INDEXED>
__global__ void merge_indexed_kernel(const float* __restrict__ PM, const float* __restrict__ PL,
                                     const float* __restrict__ PO, const int32_t* __restrict__ HEAD_IDS,
                                     float* __restrict__ OUT, int NS, int H, int G, int RPT) {
  // Grid: (T, nd * G), Block: D threads (128 or 64)
  const int tok = blockIdx.x;
  const int qh = blockIdx.y;
  const int hslot = qh / G;
  const int g_loc = qh % G;
  const int kv = INDEXED ? static_cast<int>(HEAD_IDS[hslot]) : hslot;
  const int row = tok * G + g_loc;
  const int d = threadIdx.x;

  __shared__ float sm_max[256];
  __shared__ float sm_den[256];
  // Pass 1: find max across NS splits (each thread scans strided splits)
  float my_m = -INFINITY;
  const int64_t base_h = static_cast<int64_t>(hslot) * NS;
  for (int sp = d; sp < NS; sp += D) {
    my_m = fmaxf(my_m, PM[(base_h + sp) * RPT + row]);
  }
  sm_max[d] = my_m;
  __syncthreads();
  for (int s = D / 2; s > 0; s >>= 1) {
    if (d < s) sm_max[d] = fmaxf(sm_max[d], sm_max[d + s]);
    __syncthreads();
  }
  const float m_max = sm_max[0];

  // Pass 2: sum denominator and PO[:, d] across all NS splits
  float my_den = 0.f;
  float my_out = 0.f;
  for (int sp = 0; sp < NS; ++sp) {
    const int64_t idx = (base_h + sp) * RPT + row;
    const float w = ex2(__fsub_rn(PM[idx], m_max));
    if (d == 0) my_den = __fadd_rn(my_den, __fmul_rn(PL[idx], w));
    my_out = __fadd_rn(my_out, __fmul_rn(PO[idx * D + d], w));
  }
  if (d == 0) sm_den[0] = my_den;
  __syncthreads();
  const float inv = (sm_den[0] > 1.0e-30f) ? (1.0f / sm_den[0]) : 0.f;
  const int out_h = kv * G + g_loc;
  OUT[(static_cast<int64_t>(tok) * H + out_h) * D + d] = __fmul_rn(my_out, inv);
}

template <int D, int STAGES, bool TREE, bool INDEXED>
void launch_dense(torch::Tensor q, torch::Tensor kc, torch::Tensor kn, torch::Tensor vc, torch::Tensor vn,
                  const int32_t* head_ids_ptr, int nd, const int64_t* anc_ptr,
                  torch::Tensor pm, torch::Tensor pl, torch::Tensor po, torch::Tensor out,
                  torch::Tensor length, int T, int R, int RPT, int H, int G,
                  int split_len, int NS, double off, double kscale, double vscale) {
  using C = CoopCfg<D, STAGES>;
  auto kern = dense_coop_kernel<D, STAGES, 2, TREE, INDEXED>;
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM));
    attr = true;
  }
  auto stream = c10::cuda::getCurrentCUDAStream();
  const int nrb = (R + 63) / 64;
  dim3 grid(nrb, NS, nd);
  kern<<<grid, C::NTHR, C::SMEM, stream>>>(
      reinterpret_cast<const __half*>(q.data_ptr()), kc.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(kn.data_ptr()), vc.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(vn.data_ptr()), head_ids_ptr, anc_ptr,
      pm.data_ptr<float>(), pl.data_ptr<float>(), po.data_ptr<float>(),
      length.data_ptr<int64_t>(),
      kc.stride(0), kn.stride(0), vc.stride(0), vn.stride(0),
      T, R, RPT, split_len, NS, G, static_cast<float>(off), static_cast<float>(kscale), static_cast<float>(vscale));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  dim3 mgrid(T, nd * G);
  merge_indexed_kernel<D, INDEXED><<<mgrid, D, 0, stream>>>(
      pm.data_ptr<float>(), pl.data_ptr<float>(), po.data_ptr<float>(),
      head_ids_ptr, out.data_ptr<float>(), NS, H, G, RPT);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int D, int STAGES, bool TREE, bool INDEXED>
void launch_stream(torch::Tensor q, torch::Tensor kc, torch::Tensor kn, torch::Tensor vc, torch::Tensor vn,
                   const int32_t* sparse_ids_ptr, int ns_h, const int64_t* anc_ptr,
                   torch::Tensor out, torch::Tensor length, int T, int R, int RPT, int H, int G,
                   int nsink, int window, double off, double kscale, double vscale) {
  using C = CoopCfg<D, STAGES>;
  auto kern = stream_coop_kernel<D, STAGES, TREE, INDEXED>;
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM));
    attr = true;
  }
  auto stream = c10::cuda::getCurrentCUDAStream();
  const int nrb = (R + 63) / 64;
  dim3 grid(nrb, 1, ns_h);
  kern<<<grid, C::NTHR, C::SMEM, stream>>>(
      reinterpret_cast<const __half*>(q.data_ptr()), kc.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(kn.data_ptr()), vc.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(vn.data_ptr()), sparse_ids_ptr, anc_ptr,
      out.data_ptr<float>(), nullptr, nullptr, nullptr, length.data_ptr<int64_t>(),
      kc.stride(0), kn.stride(0), vc.stride(0), vn.stride(0),
      T, R, RPT, H, G, nsink, window, 1, static_cast<float>(off), static_cast<float>(kscale),
      static_cast<float>(vscale));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// =========================================================================
// 4) Stream-only path for head-sorted caches (prefix_attend): fused q rotation, split stream kernel, fused
//    un-rotation. Every row is computed by one fixed sequential dot product, so all three are row-invariant.
// =========================================================================
// One block per row (D x NQ threads, NQ column chunks summed in a fixed order), as in exp 25 fast_read's prep_q /
// merge_out: every row's math is independent of the grid, of T and of the other rows.
constexpr int ROT_NQ = 4;

template <int D, typename scalar_t>
__global__ void __launch_bounds__(D * ROT_NQ) rot_q_kernel(const scalar_t* __restrict__ Q, int64_t sq0,
                                                           const float* __restrict__ RQ, __half* __restrict__ QR,
                                                           int R, int RPT, int G) {
  // Grid hk * RPT. QR[kv, row, :] = fp16(Q[row / G, kv * G + row % G, :] @ RQ); rows >= R -> 0.
  __shared__ float qs[D];
  __shared__ float part[ROT_NQ][D];
  const int kv = blockIdx.x / RPT, r = blockIdx.x % RPT, p = threadIdx.x % D, qi = threadIdx.x / D;
  __half* dst = QR + (static_cast<int64_t>(kv) * RPT + r) * D;
  if (r >= R) { if (qi == 0) dst[p] = __float2half_rn(0.f); return; }
  if (qi == 0) qs[p] = static_cast<float>(Q[(r / G) * sq0 + static_cast<int64_t>(kv * G + r % G) * D + p]);
  __syncthreads();
  constexpr int CH = D / ROT_NQ;
  float acc = 0.f;
#pragma unroll
  for (int i = qi * CH; i < (qi + 1) * CH; ++i) acc = __fmaf_rn(qs[i], __ldg(RQ + i * D + p), acc);
  part[qi][p] = acc;
  __syncthreads();
  if (qi) return;
  acc = part[0][p];
#pragma unroll
  for (int i = 1; i < ROT_NQ; ++i) acc = __fadd_rn(acc, part[i][p]);
  dst[p] = __float2half_rn(acc);
}

template <int D, typename scalar_t>
__global__ void __launch_bounds__(D * ROT_NQ) stream_merge_out_kernel(
    const float* __restrict__ PM, const float* __restrict__ PL, const float* __restrict__ PO,
    const float* __restrict__ RU, scalar_t* __restrict__ Y, int NS, int H, int G, int RPT) {
  // Grid T * H. Merge the NS split partials of row (t, h) in split order, un-rotate, write Y[t, h, :] in q.dtype.
  __shared__ float os[D];
  __shared__ float part[ROT_NQ][D];
  const int p = threadIdx.x % D, qi = threadIdx.x / D, t = blockIdx.x / H, h = blockIdx.x % H;
  const int64_t base = static_cast<int64_t>(h / G) * NS * RPT + t * G + h % G;
  if (qi == 0) {
    float M = -INFINITY;
    for (int sp = 0; sp < NS; ++sp) M = fmaxf(M, PM[base + static_cast<int64_t>(sp) * RPT]);
    float O = 0.f, L = 0.f;
    for (int sp = 0; sp < NS; ++sp) {
      const int64_t o = base + static_cast<int64_t>(sp) * RPT;
      const float w = ex2(__fsub_rn(PM[o], M));
      L = __fadd_rn(L, __fmul_rn(PL[o], w));
      O = __fadd_rn(O, __fmul_rn(PO[o * D + p], w));
    }
    os[p] = L > 1.0e-30f ? __fdiv_rn(O, L) : 0.f;
  }
  __syncthreads();
  constexpr int CH = D / ROT_NQ;
  float acc = 0.f;
#pragma unroll
  for (int c = qi * CH; c < (qi + 1) * CH; ++c) acc = __fmaf_rn(os[c], __ldg(RU + c * D + p), acc);
  part[qi][p] = acc;
  __syncthreads();
  if (qi) return;
  acc = part[0][p];
#pragma unroll
  for (int i = 1; i < ROT_NQ; ++i) acc = __fadd_rn(acc, part[i][p]);
  Y[static_cast<int64_t>(blockIdx.x) * D + p] = static_cast<scalar_t>(acc);
}

template <int D, int STAGES, bool TREE>
void launch_stream_split(torch::Tensor qr, torch::Tensor kc, torch::Tensor kn, torch::Tensor vc, torch::Tensor vn,
                         int ns_h, const int64_t* anc_ptr, torch::Tensor pm, torch::Tensor pl, torch::Tensor po,
                         torch::Tensor length, int T, int R, int RPT, int H, int G, int nsink,
                         int window, int nspl, double off, double kscale, double vscale) {
  using C = CoopCfg<D, STAGES>;
  auto kern = stream_coop_kernel<D, STAGES, TREE, false>;
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM));
    attr = true;
  }
  auto stream = c10::cuda::getCurrentCUDAStream();
  const int nrb = (R + 63) / 64;
  dim3 grid(nrb, nspl, ns_h);
  kern<<<grid, C::NTHR, C::SMEM, stream>>>(
      reinterpret_cast<const __half*>(qr.data_ptr()), kc.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(kn.data_ptr()), vc.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(vn.data_ptr()), nullptr, anc_ptr,
      nullptr, pm.data_ptr<float>(), pl.data_ptr<float>(), po.data_ptr<float>(),
      length.data_ptr<int64_t>(), kc.stride(0), kn.stride(0), vc.stride(0), vn.stride(0),
      T, R, RPT, H, G, nsink, window, nspl, static_cast<float>(off), static_cast<float>(kscale),
      static_cast<float>(vscale));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

// q [T, H, D] (row stride q.stride(0), head stride D) -> y [T, H, D] (contiguous, q.dtype): the streaming heads of a
// head-sorted cache, reading sink + window, in 3 launches (rot_q, split stream, merge + un-rotation).
void stream_attend_launch(torch::Tensor q, torch::Tensor kc, torch::Tensor kn, torch::Tensor vc, torch::Tensor vn,
                          torch::Tensor anc, bool use_tree, torch::Tensor rq, torch::Tensor ru, torch::Tensor qr,
                          torch::Tensor pm, torch::Tensor pl, torch::Tensor po, torch::Tensor y,
                          torch::Tensor length, int T, int nsink, int window, int nspl,
                          double off, double kscale, double vscale, int stages) {
  c10::cuda::CUDAGuard guard(q.device());
  const int D = q.size(2), H = q.size(1), hk = kc.size(0), G = H / hk;
  const int R = T * G, RPT = qr.size(1);
  const int64_t* anc_ptr = use_tree ? anc.data_ptr<int64_t>() : nullptr;
  auto stream = c10::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16, q.scalar_type(), "rot_q", [&] {
    if (D == 128) rot_q_kernel<128, scalar_t><<<hk * RPT, 128 * ROT_NQ, 0, stream>>>(
        q.data_ptr<scalar_t>(), q.stride(0), rq.data_ptr<float>(), reinterpret_cast<__half*>(qr.data_ptr()), R, RPT, G);
    else rot_q_kernel<64, scalar_t><<<hk * RPT, 64 * ROT_NQ, 0, stream>>>(
        q.data_ptr<scalar_t>(), q.stride(0), rq.data_ptr<float>(), reinterpret_cast<__half*>(qr.data_ptr()), R, RPT, G);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
#define STREAM_SPLIT(DVAL, STG) \
  do { \
    if (use_tree) launch_stream_split<DVAL, STG, true>(qr, kc, kn, vc, vn, hk, anc_ptr, pm, pl, po, length, T, R, RPT, H, G, nsink, window, nspl, off, kscale, vscale); \
    else launch_stream_split<DVAL, STG, false>(qr, kc, kn, vc, vn, hk, anc_ptr, pm, pl, po, length, T, R, RPT, H, G, nsink, window, nspl, off, kscale, vscale); \
  } while (0)
  if (D == 128 && stages == 3) { STREAM_SPLIT(128, 3); }
  else if (D == 128 && stages == 2) { STREAM_SPLIT(128, 2); }
  else if (D == 64 && stages == 3) { STREAM_SPLIT(64, 3); }
  else if (D == 64 && stages == 2) { STREAM_SPLIT(64, 2); }
  else { TORCH_CHECK(false, "unsupported D/stages"); }
#undef STREAM_SPLIT
  AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16, y.scalar_type(), "merge_out", [&] {
    if (D == 128) stream_merge_out_kernel<128, scalar_t><<<T * H, 128 * ROT_NQ, 0, stream>>>(
        pm.data_ptr<float>(), pl.data_ptr<float>(), po.data_ptr<float>(), ru.data_ptr<float>(), y.data_ptr<scalar_t>(),
        nspl, H, G, RPT);
    else stream_merge_out_kernel<64, scalar_t><<<T * H, 64 * ROT_NQ, 0, stream>>>(
        pm.data_ptr<float>(), pl.data_ptr<float>(), po.data_ptr<float>(), ru.data_ptr<float>(), y.data_ptr<scalar_t>(),
        nspl, H, G, RPT);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void head_selective_launch(
    torch::Tensor q, torch::Tensor kc, torch::Tensor kn, torch::Tensor vc, torch::Tensor vn,
    torch::Tensor dense_ids, torch::Tensor sparse_ids, torch::Tensor anc, bool use_tree,
    torch::Tensor pm, torch::Tensor pl, torch::Tensor po, torch::Tensor out,
    torch::Tensor length, int T, int R, int RPT, int H, int G,
    int split_len, int NS, int nsink, int window, double off, double kscale, double vscale, int stages) {
  c10::cuda::CUDAGuard guard(q.device());
  const int D = q.size(2);
  const int nd = dense_ids.size(0);
  const int ns_h = sparse_ids.size(0);
  const int64_t* anc_ptr = use_tree ? anc.data_ptr<int64_t>() : nullptr;
  const int32_t* d_ptr = nd > 0 ? dense_ids.data_ptr<int32_t>() : nullptr;
  const int32_t* s_ptr = ns_h > 0 ? sparse_ids.data_ptr<int32_t>() : nullptr;
  const bool d_idx = (ns_h > 0);
  const bool s_idx = (nd > 0);

#define DISPATCH_D(DVAL, STG) \
  do { \
    if (nd > 0) { \
      if (use_tree) { \
        if (d_idx) launch_dense<DVAL, STG, true, true>(q, kc, kn, vc, vn, d_ptr, nd, anc_ptr, pm, pl, po, out, length, T, R, RPT, H, G, split_len, NS, off, kscale, vscale); \
        else       launch_dense<DVAL, STG, true, false>(q, kc, kn, vc, vn, d_ptr, nd, anc_ptr, pm, pl, po, out, length, T, R, RPT, H, G, split_len, NS, off, kscale, vscale); \
      } else { \
        if (d_idx) launch_dense<DVAL, STG, false, true>(q, kc, kn, vc, vn, d_ptr, nd, anc_ptr, pm, pl, po, out, length, T, R, RPT, H, G, split_len, NS, off, kscale, vscale); \
        else       launch_dense<DVAL, STG, false, false>(q, kc, kn, vc, vn, d_ptr, nd, anc_ptr, pm, pl, po, out, length, T, R, RPT, H, G, split_len, NS, off, kscale, vscale); \
      } \
    } \
    if (ns_h > 0) { \
      if (use_tree) { \
        if (s_idx) launch_stream<DVAL, STG, true, true>(q, kc, kn, vc, vn, s_ptr, ns_h, anc_ptr, out, length, T, R, RPT, H, G, nsink, window, off, kscale, vscale); \
        else       launch_stream<DVAL, STG, true, false>(q, kc, kn, vc, vn, s_ptr, ns_h, anc_ptr, out, length, T, R, RPT, H, G, nsink, window, off, kscale, vscale); \
      } else { \
        if (s_idx) launch_stream<DVAL, STG, false, true>(q, kc, kn, vc, vn, s_ptr, ns_h, anc_ptr, out, length, T, R, RPT, H, G, nsink, window, off, kscale, vscale); \
        else       launch_stream<DVAL, STG, false, false>(q, kc, kn, vc, vn, s_ptr, ns_h, anc_ptr, out, length, T, R, RPT, H, G, nsink, window, off, kscale, vscale); \
      } \
    } \
  } while (0)

  if (D == 128 && stages == 3) { DISPATCH_D(128, 3); }
  else if (D == 128 && stages == 2) { DISPATCH_D(128, 2); }
  else if (D == 64 && stages == 3) { DISPATCH_D(64, 3); }
  else if (D == 64 && stages == 2) { DISPATCH_D(64, 2); }
  else { TORCH_CHECK(false, "unsupported D/stages"); }
#undef DISPATCH_D
}
"""


@lru_cache(maxsize=1)
def _load_ext():
    from torch.utils.cpp_extension import load_inline

    cc_maj, cc_min = torch.cuda.get_device_capability()
    arch = f"sm_{cc_maj}{cc_min}"
    return load_inline(
        name=f"exp32_head_selective_{arch}_v6",
        cpp_sources=["void head_selective_launch(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
                     "torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, bool, torch::Tensor, "
                     "torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int, int, int, int, int, "
                     "int, int, int, int, double, double, double, int);\n"
                     "void stream_attend_launch(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
                     "torch::Tensor, torch::Tensor, bool, torch::Tensor, torch::Tensor, torch::Tensor, "
                     "torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
                     "int, int, int, int, double, double, double, int);"],
        cuda_sources=[_CUDA_SRC],
        functions=["head_selective_launch", "stream_attend_launch"],
        extra_cuda_cflags=["-O3", "-std=c++17", "-fmad=false", f"-gencode=arch=compute_{cc_maj}{cc_min},code={arch}"],
        verbose=False,
    )


_ROT_CACHE = {}


def _coop_rot_mats(rot, d):
    """Fold the [0, 2, 1, 3] nibble involution of unpack_32_dev into rot_q and rot_out (zero runtime cost)."""
    key = (rot.data_ptr(), str(rot.device), d)
    if key not in _ROT_CACHE:
        p = torch.tensor([(i & ~3) + ((i & 1) << 1) + ((i & 2) >> 1) for i in range(d)], device=rot.device)
        r = rot.float()
        _ROT_CACHE[key] = (rot, r[:, p].contiguous(), r.T[p].contiguous())
    return _ROT_CACHE[key][1], _ROT_CACHE[key][2]


_SMS = {}
_STAGES = {}


def _gpu_info(device):
    idx = device.index
    if idx not in _SMS:
        props = torch.cuda.get_device_properties(device)
        _SMS[idx] = props.multi_processor_count
        # 3 stages needs 3*16.5 + 16 = 65.5 KB SMEM -> fits sm_80/90 (>100KB); 2 stages needs 41 KB -> fits sm_86 (100KB)
        _STAGES[idx] = 3 if props.shared_memory_per_block_optin >= 131072 else 2
    return _SMS[idx], _STAGES[idx]


def plan_dense_splits(cap, nd, device):
    """Fixed split plan depending ONLY on cache capacity, nd, and SM count (graph-safe & row-invariant)."""
    if nd <= 0:
        return 1, BS
    sms, _ = _gpu_info(device)
    # 2 waves x 2 CTAs/SM across all SMs (capped at 512 splits so merge stays <5 us)
    target = min(512, max(1, math.ceil(4 * sms / nd)))
    splits = max(1, min(math.ceil(max(cap, 1) / (2 * BS)), target))
    split_len = math.ceil(math.ceil(max(cap, 1) / splits) / BS) * BS
    return math.ceil(max(cap, 1) / split_len), split_len


def fast_head_selective_attend(q, kc, kn, vc, vn, head_dense, codebook, rot, *, scale, length,
                               sink=128, window=512, anc=None, tpad=TPAD,
                               dense_ids=None, sparse_ids=None, scratch=None):
    """Fast CUDA head-selective 4-bit TurboKV attention for T <= 16 (causal or 64-bit tree mask).

    Pass precomputed `(dense_ids, sparse_ids)` from `split_head_ids(head_dense)` for zero-sync CUDA-graph safety!
    """
    if dense_ids is None or sparse_ids is None:
        dense_ids, sparse_ids = split_head_ids(head_dense)
    t, h, d = q.shape
    hk, cap, _ = kc.shape
    if kc.shape[-1] * 2 != d or h % hk or d not in (64, 128) or t > tpad:
        raise ValueError(f"unsupported shapes q={q.shape} kc={kc.shape}")
    g = h // hk
    nd, ns_h = dense_ids.numel(), sparse_ids.numel()
    step, off = evenly_spaced(codebook)
    kscale = step * (scale * (1.0 / math.log(2.0))) / math.sqrt(d)
    vscale = step / math.sqrt(d)

    # Pad to tpad before rotating so row t's matmul is 100% bit-identical across T = 1..tpad
    rq, ru = _coop_rot_mats(rot, d)
    qp = torch.zeros(tpad, h, d, device=q.device, dtype=torch.float32)
    qp[:t] = q
    qr_full = (qp.view(tpad * h, d) @ rq).view(tpad, h, d)
    r = t * g
    rpt = ((r + 63) // 64) * 64
    qr = torch.zeros(hk, rpt, d, device=q.device, dtype=torch.float16)
    qr[:, :r] = qr_full[:t].reshape(t, hk, g, d).permute(1, 0, 2, 3).reshape(hk, r, d).to(torch.float16)

    _, stages = _gpu_info(q.device)
    ns, split_len = plan_dense_splits(cap, nd, q.device)
    if scratch is not None:
        pm, pl, po, out = scratch
    else:
        n_part = max(nd, 1) * ns * rpt
        pm = torch.empty(n_part, device=q.device, dtype=torch.float32)
        pl = torch.empty(n_part, device=q.device, dtype=torch.float32)
        po = torch.empty(n_part, d, device=q.device, dtype=torch.float32)
        out = torch.zeros(tpad, h, d, device=q.device, dtype=torch.float32)

    nsink = max(1, (sink + BS - 1) // BS)
    use_tree = anc is not None
    anc_t = anc if use_tree else length

    ext = _load_ext()
    ext.head_selective_launch(
        qr, kc, kn, vc, vn, dense_ids, sparse_ids, anc_t, use_tree,
        pm, pl, po, out, length, t, r, rpt, h, g,
        split_len, ns, nsink, window, off, kscale, vscale, stages)

    return (out.view(tpad * h, d) @ ru).view(tpad, h, d)[:t].to(q.dtype)


STREAM_SPLITS = 8


def fast_stream_attend(q, kc, kn, vc, vn, codebook, rot, *, scale, length, sink=128, window=512, anc=None,
                       nsplit=STREAM_SPLITS, tpad=TPAD):
    """Every KV head of kc reads only sink + window (the streaming heads of a head-sorted cache, prefix_attend).

    Same masks as fast_head_selective_attend with all heads sparse, but in 3 launches: the q rotation, the stream
    kernel split over `nsplit` CTAs per head (block b goes to split b % nsplit, so each split's keys for a row
    depend only on its position), and one fixed-order split merge fused with the un-rotation into q.dtype.
    Row j of a T-row call equals the one-token call at L0 + j bit for bit."""
    t, h, d = q.shape
    hk, cap, _ = kc.shape
    if kc.shape[-1] * 2 != d or h % hk or d not in (64, 128) or t > tpad or q.stride(2) != 1 or q.stride(1) != d:
        raise ValueError(f"unsupported shapes q={q.shape}/{q.stride()} kc={kc.shape}")
    g = h // hk
    step, off = evenly_spaced(codebook)
    kscale = step * (scale * (1.0 / math.log(2.0))) / math.sqrt(d)
    vscale = step / math.sqrt(d)
    rq, ru = _coop_rot_mats(rot, d)
    rpt = ((t * g + 63) // 64) * 64
    dev = q.device
    qr = torch.empty(hk, rpt, d, device=dev, dtype=torch.float16)
    n_part = hk * nsplit * rpt
    pm = torch.empty(n_part, device=dev, dtype=torch.float32)
    pl = torch.empty(n_part, device=dev, dtype=torch.float32)
    po = torch.empty(n_part, d, device=dev, dtype=torch.float32)
    y = torch.empty(t, h, d, device=dev, dtype=q.dtype)
    _, stages = _gpu_info(dev)
    nsink = max(1, (sink + BS - 1) // BS)
    use_tree = anc is not None
    _load_ext().stream_attend_launch(q, kc, kn, vc, vn, anc if use_tree else length, use_tree, rq, ru, qr,
                                     pm, pl, po, y, length, t, nsink, window, nsplit, off, kscale, vscale,
                                     stages)
    return y


def head_selective_ref(quant, q, kc, kn, vc, vn, head_dense, length, scale, *, sink=128, window=512, anc=None):
    """Exact FP32 reference for head-selective attention (CPU or CUDA, used by unit tests)."""
    from bigger_bird.attention.turbo_kv import rotated

    t, h, d = q.shape
    hk = kc.shape[0]
    g = h // hk
    L0 = int(length)
    N = L0 + t
    rot = quant.rot.to(q.device).float()
    qr = (q.float() @ rot).view(t, hk, g, d)
    nsink = max(1, (sink + BS - 1) // BS)
    end_blk = (N + BS - 1) // BS
    w0_blk = max(nsink, (L0 - window) // BS if L0 > window else 0)
    hd = head_dense.bool().tolist()
    # Streaming heads: row at position p (L0 + t causal, L0 + depth in a tree) sees k < nsink * BS or k >= p - window
    if anc is not None:
        depth = torch.tensor([bin(int(x)).count("1") - 1 for x in anc.tolist()], device=q.device)
    else:
        depth = torch.arange(t, device=q.device)
    row_wst = L0 + depth - window
    out = torch.zeros(t, hk, g, d, device=q.device, dtype=torch.float32)

    for kv in range(hk):
        if hd[kv]:
            pos = torch.arange(N, device=q.device)
        else:
            blks = list(range(min(nsink, end_blk))) + list(range(w0_blk, end_blk))
            pos = torch.cat([torch.arange(b * BS, min((b + 1) * BS, N), device=q.device) for b in blks])
        yk = rotated(quant, kc[kv:kv + 1, pos], kn[kv:kv + 1, pos])[0]
        yv = rotated(quant, vc[kv:kv + 1, pos], vn[kv:kv + 1, pos])[0]
        s = scale * torch.einsum("tgd,md->tgm", qr[:, kv], yk)
        if anc is not None:
            rel = pos[None, :] - L0
            in_tree = (rel >= 0) & (rel < t)
            tbit = ((anc[:, None].to(q.device) >> torch.where(in_tree, rel, torch.zeros_like(rel))) & 1) != 0
            vis = (pos[None, :] < L0) | (in_tree & tbit)
        else:
            lim = L0 + torch.arange(t, device=q.device)
            vis = pos[None, :] <= lim[:, None]
        if not hd[kv]:
            vis = vis & ((pos[None, :] < nsink * BS) | (pos[None, :] >= row_wst[:, None]))
        s = s.masked_fill(~vis[:, None, :], -float("inf"))
        p = torch.softmax(s, dim=-1)
        out[:, kv] = torch.einsum("tgm,md->tgd", p, yv)
    return (out.reshape(t, h, d) @ rot.T).to(q.dtype)
