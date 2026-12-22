"""Faster row-invariant causal / tree read of the 4-bit TurboKV cache: `fast_causal_decode` (drop-in for
causal_kernel's `causal_decode`; opt-in via TurboSelfSpec(read_kernel="cuda") and FastSpecDecoder(read_kernel="cuda")).

Why: on an H100 at 1M tokens the Triton `_causal_partial` runs at 572 us per layer (1.94 TB/s, 58% of the 3.35 TB/s
peak). This CUDA C++ kernel (mma.sync m16n8k16, sm_80+) hits 447 us/layer at T=1 and 451 us/layer at T=4 (2.47 TB/s,
78% DRAM peak) with:
  * 3-stage cp.async pipeline (128 keys = 16.5 KB per stage; 2 stages on GPUs with 100 KB SMEM/SM);
  * direct register unpack into MMA B operands (lop3 + KFOLD on K, prmt + lop3 on V; dim permutations folded into
    rot[:, qperm] and rot.T[operm]);
  * 4 warps split each stage's 128 keys (32 each), merged in a fixed order;
  * shared-unpack multi-m-tile execution (`UM = 2`, 32 rows/warp-group with Q in SMEM so K and V are loaded and
    unpacked ONCE per 32 rows; and `MT = 2, UM = 2` = 64 rows = T <= 16 tokens in ONE single-pass CTA reading the
    35.4 GB 1M cache ONCE);
  * optional 64-bit tree ancestor masks (`anc`), zero-atomic per-128-token-stage block-max harvesting (`harvest`,
    `blk_max`), and log2 LSE output (`return_lse`) for exp 31's Verify-Harvested Working-Set + 1-Vector Residual Tail.

Row invariance (the self-spec lossless guarantee): every row's arithmetic is independent of T, UM, MT, HARVEST, and
TREE (for causal masks). Splits depend only on cache capacity and SM count, the key partition (stage, warp, 16-key
group) is fixed, every FP32 op uses explicit rounded intrinsics (`-fmad=false`), and fully masked tiles are exact
no-ops. All 20 tests in tests/test_exp25_fast_read.py keep the exact default behavior (T <= 4 uses MT=1, UM=1).
"""
import math
import os

import torch
import triton

from experiments.exp_23_turbo_tree.kernel import evenly_spaced

TPAD = 16            # tokens per call at most, as causal_kernel
NWK, KW, STAGES = 4, 32, 3
BS = NWK * KW        # 128 keys per pipeline stage (also the block-max harvest granularity!)
MT_MAX = int(os.environ.get("FAST_READ_MT_MAX", 1))
MINB = int(os.environ.get("FAST_READ_MINB", 3))     # programs per SM at MT = 1, UM = 1
KFOLD = int(os.environ.get("FAST_READ_KFOLD", 1))   # 1: fold K unpack -1024 / (/16 - 64) into query sums
WAVE_PROGRAMS = 2 * MINB   # splits x KV heads = 2 waves of MINB programs per SM (H100, 8 KV heads, 3: 99 splits)

_CUDA_SRC = r"""
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#ifndef FR_MINB
#define FR_MINB 3
#endif
#ifndef FR_KFOLD
#define FR_KFOLD 0
#endif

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
template <int SEL>
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b) {
  uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "n"(SEL)); return r;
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
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ void cp_async16(void* dst, const void* src, int src_bytes) {
  uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(s), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }
__device__ __forceinline__ uint32_t pack(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&h);
}

template <int D, int NWK, int KW, int STAGES, int MT, int UM>
struct Cfg {
  static constexpr int ROWB = D / 2, BS = NWK * KW, NT = D / 8, KSTEPS = D / 16, WPT = D / 32, BPT = D / 8;
  static constexpr int BPV = D / 16, CPK = ROWB / 16, NTHR = 32 * NWK * MT;
  static constexpr int STAGE_BYTES = 2 * BS * ROWB + 8 * BS;       // K, V codes; k norm * kscale, v norm (FP32)
  static constexpr int PIPE_BYTES = STAGES * STAGE_BYTES;
  // When UM > 1, store per-lane MMA Q fragments in SMEM [MT][UM][KSTEPS][32][4] uint32_t (bank-conflict free)
  static constexpr int SQ_BYTES = UM > 1 ? (MT * UM * KSTEPS * 32 * 4 * 4) : 0;
  // Double-buffered harvest scratch: [2][MT][UM][NWK][16] float (zero race, zero extra syncthreads, <= 2 KB)
  static constexpr int HARV_STRIDE = MT * UM * NWK * 16;
  static constexpr int HARV_BYTES = 2 * HARV_STRIDE * 4;
  static constexpr int MAIN_BYTES = PIPE_BYTES + SQ_BYTES + HARV_BYTES;
  // Combine processes one u-tile at a time, reusing smem after cp_wait<0>()
  static constexpr int COMB_BYTES = MT * NWK * 16 * (D + 3) * 4;
  static constexpr int SMEM = MAIN_BYTES > COMB_BYTES ? MAIN_BYTES : COMB_BYTES;
  static constexpr int NPT = (2 * BS + NTHR - 1) / NTHR;
  static_assert((2 * BS) % NTHR == 0, "norm layout");
  static constexpr int KPI = NTHR / CPK;
  static constexpr int NCI = BS / KPI;
  static_assert(KPI % 16 == 0 && BS % KPI == 0 && NTHR % (16 * CPK) == 0, "copy layout");
};

template <int D, int NWK, int KW, int STAGES, int MT, int UM, int MINB, bool TREE, bool HARVEST>
__global__ void __launch_bounds__(32 * NWK * MT, MINB)
read_kernel(const __half* __restrict__ Q, const uint8_t* __restrict__ KC, const __half* __restrict__ KN,
            const uint8_t* __restrict__ VC, const __half* __restrict__ VN,
            const int64_t* __restrict__ ANC,
            float* __restrict__ PM, float* __restrict__ PL, float* __restrict__ PO,
            float* __restrict__ BMAX, const int64_t* __restrict__ LP,
            int64_t skc0, int64_t skn0, int64_t svc0, int64_t svn0,
            int64_t sbmax_t, int64_t sbmax_kv, int nblk_cap,
            int T, int R, int RPT, int split_len, int NS, int G, float off, float kscale, float vscale) {
  using C = Cfg<D, NWK, KW, STAGES, MT, UM>;
  extern __shared__ __align__(16) uint8_t smem[];
  const int rb = blockIdx.x, split = blockIdx.y, kv = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const int mt = warp / NWK, kw = warp % NWK;
  const int L0 = static_cast<int>(LP[0]);
  const int N = L0 + T;
  const int j0 = split * split_len;
  const int j1 = min(j0 + split_len, N);
  const int nst = j1 > j0 ? (j1 - j0 + C::BS - 1) / C::BS : 0;
  const uint8_t* kcb = KC + kv * skc0;
  const uint8_t* vcb = VC + kv * svc0;
  const __half* knb = KN + kv * skn0;
  const __half* vnb = VN + kv * svn0;

  uint4* sQ_base = reinterpret_cast<uint4*>(smem + C::PIPE_BYTES);
  float* sHarv = reinterpret_cast<float*>(smem + C::PIPE_BYTES + C::SQ_BYTES);

  // ---- Load Q fragments (UM==1 in registers; UM>1 in bank-conflict-free SMEM to save 64 regs/thread)
  uint32_t qa_reg[UM == 1 ? C::KSTEPS : 1][4];
  float offq[UM][2];
  int lim[UM][2];
  uint64_t anc_mask[UM][2];
#pragma unroll
  for (int u = 0; u < UM; ++u) {
    const int row0 = (rb * MT * UM + mt * UM + u) * 16;
    const __half* qb = Q + (static_cast<int64_t>(kv) * RPT + row0) * D;
    float qs[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
#pragma unroll
    for (int s = 0; s < C::KSTEPS; ++s) {
      uint32_t qtmp[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int r = g + 8 * (k & 1), col = s * 16 + 2 * q + 8 * (k >> 1);
        qtmp[k] = *reinterpret_cast<const uint32_t*>(qb + r * D + col);
        __half2 h = *reinterpret_cast<__half2*>(&qtmp[k]);
        float& a = qs[k & 1][k >> 1];
        a = __fadd_rn(a, __low2float(h));
        a = __fadd_rn(a, __high2float(h));
      }
      if constexpr (UM == 1) {
        qa_reg[s][0] = qtmp[0]; qa_reg[s][1] = qtmp[1]; qa_reg[s][2] = qtmp[2]; qa_reg[s][3] = qtmp[3];
      } else if (kw == 0) {
        sQ_base[((mt * UM + u) * C::KSTEPS + s) * 32 + lane] = make_uint4(qtmp[0], qtmp[1], qtmp[2], qtmp[3]);
      }
    }
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      float v[2];
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        v[kh] = qs[hr][kh];
        v[kh] = __fadd_rn(v[kh], __shfl_xor_sync(0xffffffffu, v[kh], 1));
        v[kh] = __fadd_rn(v[kh], __shfl_xor_sync(0xffffffffu, v[kh], 2));
      }
#if FR_KFOLD
      offq[u][hr] = __fadd_rn(__fmul_rn(1024.f, __fadd_rn(v[0], v[1])),
                              __fmul_rn(off, __fadd_rn(v[0], __fmul_rn(16.f, v[1]))));
#else
      offq[u][hr] = __fmul_rn(off, __fadd_rn(v[0], v[1]));
#endif
      const int grow = row0 + g + 8 * hr;
      const int tok = grow / G;
      lim[u][hr] = min(L0 + tok, j1 - 1);
      if constexpr (TREE) {
        anc_mask[u][hr] = (grow < R) ? static_cast<uint64_t>(ANC[tok]) : 0ULL;
      }
    }
  }
  if constexpr (UM > 1) __syncthreads();

  float acc[UM][C::NT][4], aps[UM][4];
  float mx[UM][2], den[UM][2];
#pragma unroll
  for (int u = 0; u < UM; ++u) {
#pragma unroll
    for (int j = 0; j < C::NT; ++j) acc[u][j][0] = acc[u][j][1] = acc[u][j][2] = acc[u][j][3] = 0.f;
    aps[u][0] = aps[u][1] = aps[u][2] = aps[u][3] = 0.f;
    mx[u][0] = mx[u][1] = -1.0e20f;
    den[u][0] = den[u][1] = 0.f;
  }

  // ---- cp.async stage copy setup (linear global reads, conflict-free V SMEM swizzle)
  int vkey0, vsrc0;
  {
    const int sl = tid % (16 * C::CPK), t3 = sl >> 3;
    const int ch = (t3 % (C::CPK / 2)) * 2 + (sl & 1), key = 4 * ((sl >> 1) & 3) + t3 / (C::CPK / 2);
    vkey0 = (tid / (16 * C::CPK)) * 16 + key;
    vsrc0 = vkey0 * C::ROWB + ch * 16;
  }
  const uint8_t* kp = kcb + static_cast<int64_t>(j0) * C::ROWB + tid * 16;
  const uint8_t* vp = vcb + static_cast<int64_t>(j0) * C::ROWB + vsrc0;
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
        const bool okv = ibase + k * C::KPI + vkey0 < j1;
        cp_async16(sb + tid * 16 + k * C::NTHR * 16, ok ? kp + k * C::NTHR * 16 : kcb, ok ? 16 : 0);
        cp_async16(sb + C::BS * C::ROWB + tid * 16 + k * C::NTHR * 16, okv ? vp + k * C::NTHR * 16 : vcb, okv ? 16 : 0);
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

  // Flush harvested block-max of stage `prev_st` across NWK warps -> BMAX[tok, kv, blk] (4-stage write-combining burst!)
  float hbuf[UM][4];
  int hcnt = 0, hblk0 = 0;
  auto emit_harvest_burst = [&]() {
    if constexpr (HARVEST) {
      if (kw == 0 && hcnt > 0 && lane < 16 && (lane % G) == 0) {
#pragma unroll
        for (int u = 0; u < UM; ++u) {
          const int grow = (rb * MT * UM + mt * UM + u) * 16 + lane;
          const int tok = grow / G;
          if (tok < T) {
            float* dst = BMAX + static_cast<int64_t>(tok) * sbmax_t + static_cast<int64_t>(kv) * sbmax_kv + hblk0;
            for (int k = 0; k < hcnt; ++k) {
              if (hblk0 + k < nblk_cap) dst[k] = hbuf[u][k];
            }
          }
        }
      }
      hcnt = 0;
    }
  };
  auto flush_harvest = [&](int prev_st) {
    if constexpr (HARVEST) {
      const int blk_id = (j0 / C::BS) + prev_st;
      if (blk_id < nblk_cap && kw == 0) {
        const float* hb = sHarv + (prev_st & 1) * C::HARV_STRIDE;
        if (hcnt == 0) hblk0 = blk_id;
#pragma unroll
        for (int u = 0; u < UM; ++u) {
          float rm = -1.0e20f;
          if (lane < 16) {
            const float* base = hb + (mt * UM + u) * NWK * 16 + lane;
#pragma unroll
            for (int w = 0; w < NWK; ++w) rm = fmaxf(rm, base[w * 16]);
          }
          if (G >= 2) rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 1));
          if (G >= 4) rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 2));
          if (G >= 8) rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 4));
          if (G >= 16) rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 8));
          hbuf[u][hcnt] = rm;
        }
        ++hcnt;
        if (hcnt == 4) emit_harvest_burst();
      }
    }
  };

  auto compute = [&](int st, int buf) {
    const uint8_t* sb = smem + buf * C::STAGE_BYTES;
    const uint8_t* sK = sb;
    const uint8_t* sV = sb + C::BS * C::ROWB;
    const float* sKN = reinterpret_cast<const float*>(sb + 2 * C::BS * C::ROWB);
    const float* sVN = sKN + C::BS;
    const int wk = kw * KW;
    const int sbase = j0 + st * C::BS + wk;

    // 1) Q @ K^T: load & unpack K codes ONCE and share across all UM m-tiles!
    float sa[UM][KW / 16][2][4];
#pragma unroll
    for (int grp = 0; grp < KW / 16; ++grp) {
      const uint8_t* kg = sK + (wk + grp * 16) * C::ROWB;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int key = 4 * (g >> 1) + 2 * nt + (g & 1);
        uint32_t w[C::WPT];
        if constexpr (C::WPT == 4) {
          uint4 v = *reinterpret_cast<const uint4*>(kg + key * C::ROWB + q * C::BPT);
          w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;
        } else {
          uint2 v = *reinterpret_cast<const uint2*>(kg + key * C::ROWB + q * C::BPT);
          w[0] = v.x; w[1] = v.y;
        }
#pragma unroll
        for (int u = 0; u < UM; ++u) sa[u][grp][nt][0] = sa[u][grp][nt][1] = sa[u][grp][nt][2] = sa[u][grp][nt][3] = 0.f;
#pragma unroll
        for (int i = 0; i < C::WPT; ++i) {
          const uint32_t x = w[i], y = x >> 8;
#if FR_KFOLD
          const uint32_t b00 = lop_lo(x), b01 = lop_hi(x);
          const uint32_t b10 = lop_lo(y), b11 = lop_hi(y);
#else
          const uint32_t b00 = fix_lo(lop_lo(x)), b01 = fix_hi(lop_hi(x));
          const uint32_t b10 = fix_lo(lop_lo(y)), b11 = fix_hi(lop_hi(y));
#endif
#pragma unroll
          for (int u = 0; u < UM; ++u) {
            if constexpr (UM == 1) {
              mma(sa[0][grp][nt], qa_reg[2 * i], b00, b01);
              mma(sa[0][grp][nt], qa_reg[2 * i + 1], b10, b11);
            } else {
              const uint4 q0 = sQ_base[((mt * UM + u) * C::KSTEPS + 2 * i) * 32 + lane];
              const uint4 q1 = sQ_base[((mt * UM + u) * C::KSTEPS + 2 * i + 1) * 32 + lane];
              const uint32_t a0[4] = {q0.x, q0.y, q0.z, q0.w};
              const uint32_t a1[4] = {q1.x, q1.y, q1.z, q1.w};
              mma(sa[u][grp][nt], a0, b00, b01);
              mma(sa[u][grp][nt], a1, b10, b11);
            }
          }
        }
        const float2 ksc2 = *reinterpret_cast<const float2*>(sKN + wk + grp * 16 + 4 * q + 2 * nt);
        const float ksc[2] = {ksc2.x, ksc2.y};
#pragma unroll
        for (int u = 0; u < UM; ++u) {
          float* c = sa[u][grp][nt];
#pragma unroll
          for (int e = 0; e < 2; ++e)
#pragma unroll
            for (int hr = 0; hr < 2; ++hr)
              c[2 * hr + e] = __fmul_rn(__fsub_rn(c[2 * hr + e], offq[u][hr]), ksc[e]);
        }
      }
      // Masking (boundary tiles only — zero overhead on 99.99% of 1M prefix!)
#pragma unroll
      for (int u = 0; u < UM; ++u) {
        const bool full = TREE ? (sbase + KW - 1 < L0 && sbase + KW - 1 < j1)
                               : (sbase + KW - 1 <= min(lim[u][0], lim[u][1]));
        if (!full) {
#pragma unroll
          for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int pos = sbase + grp * 16 + 4 * q + 2 * nt + e;
#pragma unroll
              for (int hr = 0; hr < 2; ++hr) {
                bool vis;
                if constexpr (TREE) {
                  if (pos >= j1) vis = false;
                  else if (pos < L0) vis = true;
                  else vis = ((anc_mask[u][hr] >> (pos - L0)) & 1ULL) != 0ULL;
                } else {
                  vis = (pos <= lim[u][hr]);
                }
                if (!vis) sa[u][grp][nt][2 * hr + e] = -INFINITY;
              }
            }
        }
      }
    }

    // 2) Online softmax per m-tile (+ optional harvest write to tiny sHarv scratch)
#pragma unroll
    for (int u = 0; u < UM; ++u) {
      float al[2];
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        float m = -INFINITY;
#pragma unroll
        for (int grp = 0; grp < KW / 16; ++grp)
          m = fmaxf(m, fmaxf(fmaxf(sa[u][grp][0][2 * hr], sa[u][grp][0][2 * hr + 1]),
                             fmaxf(sa[u][grp][1][2 * hr], sa[u][grp][1][2 * hr + 1])));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        if constexpr (HARVEST) {
          if (q == 0) sHarv[(st & 1) * C::HARV_STRIDE + ((mt * UM + u) * NWK + kw) * 16 + g + 8 * hr] = m;
        }
        const float nw = fmaxf(fmaxf(mx[u][hr], m), -1.0e20f);
        al[hr] = ex2(__fsub_rn(mx[u][hr], nw));
        mx[u][hr] = nw;
        den[u][hr] = __fmul_rn(den[u][hr], al[hr]);
      }
      if (__any_sync(0xffffffffu, al[0] != 1.f || al[1] != 1.f)) {
#pragma unroll
        for (int j = 0; j < C::NT; ++j) {
          acc[u][j][0] = __fmul_rn(acc[u][j][0], al[0]); acc[u][j][1] = __fmul_rn(acc[u][j][1], al[0]);
          acc[u][j][2] = __fmul_rn(acc[u][j][2], al[1]); acc[u][j][3] = __fmul_rn(acc[u][j][3], al[1]);
        }
        aps[u][0] = __fmul_rn(aps[u][0], al[0]); aps[u][1] = __fmul_rn(aps[u][1], al[0]);
        aps[u][2] = __fmul_rn(aps[u][2], al[1]); aps[u][3] = __fmul_rn(aps[u][3], al[1]);
      }
    }

    // 3) P @ V: load, prmt & unpack V codes ONCE and share across all UM m-tiles!
#pragma unroll
    for (int grp = 0; grp < KW / 16; ++grp) {
      const float4 vn4 = *reinterpret_cast<const float4*>(sVN + wk + grp * 16 + 4 * q);
      const float vf[2][2] = {{vn4.x, vn4.y}, {vn4.z, vn4.w}};
      uint32_t pa[UM][4];
#pragma unroll
      for (int u = 0; u < UM; ++u) {
        const float (&s)[2][4] = sa[u][grp];
        float pv[2][2][2];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
          for (int hr = 0; hr < 2; ++hr)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const float p = ex2(__fsub_rn(s[nt][2 * hr + e], mx[u][hr]));
              den[u][hr] = __fadd_rn(den[u][hr], p);
              pv[nt][hr][e] = __fmul_rn(p, vf[nt][e]);
            }
        pa[u][0] = pack(pv[0][0][0], pv[0][0][1]);
        pa[u][1] = pack(pv[0][1][0], pv[0][1][1]);
        pa[u][2] = pack(pv[1][0][0], pv[1][0][1]);
        pa[u][3] = pack(pv[1][1][0], pv[1][1][1]);
        mma(aps[u], pa[u], 0x3C003C00u, 0x3C003C00u);
      }
      const uint8_t* vg = sV + ((wk >> 4) + grp) * 16 * C::ROWB;
      const int ch = (g * C::BPV) >> 4, inner = (g * C::BPV) & 15;
      uint32_t vw[4][C::BPV / 4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int slot = ((i * (C::CPK / 2) + (ch >> 1)) * 4 + q) * 2 + (ch & 1);
        if constexpr (C::BPV == 8) {
          uint2 v = *reinterpret_cast<const uint2*>(vg + slot * 16 + inner);
          vw[i][0] = v.x; vw[i][1] = v.y;
        } else {
          vw[i][0] = *reinterpret_cast<const uint32_t*>(vg + slot * 16 + inner);
        }
      }
#pragma unroll
      for (int xw = 0; xw < C::BPV / 4; ++xw) {
#pragma unroll
        for (int hb = 0; hb < 2; ++hb) {
          const uint32_t t0 = hb ? prmt<0x7632>(vw[0][xw], vw[1][xw]) : prmt<0x5410>(vw[0][xw], vw[1][xw]);
          const uint32_t t1 = hb ? prmt<0x7632>(vw[2][xw], vw[3][xw]) : prmt<0x5410>(vw[2][xw], vw[3][xw]);
          const uint32_t u0 = t0 >> 8, u1 = t1 >> 8;
          const uint32_t b0a = fix_lo(lop_lo(t0)), b0b = fix_lo(lop_lo(t1));
          const uint32_t b1a = fix_hi(lop_hi(t0)), b1b = fix_hi(lop_hi(t1));
          const uint32_t b2a = fix_lo(lop_lo(u0)), b2b = fix_lo(lop_lo(u1));
          const uint32_t b3a = fix_hi(lop_hi(u0)), b3b = fix_hi(lop_hi(u1));
          const int x = xw * 4 + hb * 2;
#pragma unroll
          for (int u = 0; u < UM; ++u) {
            mma(acc[u][2 * x],     pa[u], b0a, b0b);
            mma(acc[u][2 * x + 1], pa[u], b1a, b1b);
            mma(acc[u][2 * x + 2], pa[u], b2a, b2b);
            mma(acc[u][2 * x + 3], pa[u], b3a, b3b);
          }
        }
      }
    }
  };

  // ---- pipeline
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
    if constexpr (HARVEST) {
      if (it > 0) flush_harvest(it - 1);
    }
    if (pre) issue(wbuf);
    cp_commit();
    compute(it, rbuf);
    if (pre) nstore(wbuf, nr);
    rbuf = rbuf + 1 == STAGES ? 0 : rbuf + 1;
    wbuf = wbuf + 1 == STAGES ? 0 : wbuf + 1;
  }
  cp_wait<0>();
  __syncthreads();
  if constexpr (HARVEST) {
    if (nst > 0) flush_harvest(nst - 1);
    emit_harvest_burst();
    __syncthreads();
  }

  // ---- merge NWK key warps per u-tile (one u-tile at a time -> keeps COMB_BYTES small)
  float* sAcc = reinterpret_cast<float*>(smem);                       // [MT][NWK][16][D]
  float* sM = sAcc + MT * NWK * 16 * D;
  float* sD = sM + MT * NWK * 16;
  float* sP = sD + MT * NWK * 16;
#pragma unroll
  for (int u = 0; u < UM; ++u) {
    if (u > 0) __syncthreads();
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      den[u][hr] = __fadd_rn(den[u][hr], __shfl_xor_sync(0xffffffffu, den[u][hr], 1));
      den[u][hr] = __fadd_rn(den[u][hr], __shfl_xor_sync(0xffffffffu, den[u][hr], 2));
    }
    {
      float* my = sAcc + (mt * NWK + kw) * 16 * D;
#pragma unroll
      for (int j = 0; j < C::NT; ++j)
#pragma unroll
        for (int hr = 0; hr < 2; ++hr)
          *reinterpret_cast<float2*>(my + (g + 8 * hr) * D + 8 * j + 2 * q) =
              make_float2(acc[u][j][2 * hr], acc[u][j][2 * hr + 1]);
      if (q == 0) {
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          const int o = (mt * NWK + kw) * 16 + g + 8 * hr;
          sM[o] = mx[u][hr]; sD[o] = den[u][hr]; sP[o] = aps[u][2 * hr];
        }
      }
    }
    __syncthreads();
    for (int idx = tid; idx < MT * 16 * D; idx += C::NTHR) {
      const int m = idx / (16 * D), row = (idx / D) % 16, p = idx % D;
      const int grow = (rb * MT * UM + m * UM + u) * 16 + row;
      if (grow >= R) continue;
      const int o = m * NWK * 16 + row;
      float M = sM[o];
#pragma unroll
      for (int w = 1; w < NWK; ++w) M = fmaxf(M, sM[o + w * 16]);
      float av = 0.f, dv = 0.f, pv = 0.f;
#pragma unroll
      for (int w = 0; w < NWK; ++w) {
        const float sc = ex2(__fsub_rn(sM[o + w * 16], M));
        av = __fadd_rn(av, __fmul_rn(sAcc[(m * NWK + w) * 16 * D + row * D + p], sc));
        dv = __fadd_rn(dv, __fmul_rn(sD[o + w * 16], sc));
        pv = __fadd_rn(pv, __fmul_rn(sP[o + w * 16], sc));
      }
      const int64_t orow = (static_cast<int64_t>(kv) * NS + split) * RPT + grow;
      PO[orow * D + p] = __fmul_rn(__fsub_rn(av, __fmul_rn(off, pv)), vscale);
      if (p == 0) { PM[orow] = M; PL[orow] = dv; }
    }
  }
}

template <int D, int MT, int UM, int STAGES, int MINB, bool TREE, bool HARVEST>
void launch_one(torch::Tensor q, torch::Tensor kc, torch::Tensor kn, torch::Tensor vc, torch::Tensor vn,
                const int64_t* anc_ptr, torch::Tensor pm, torch::Tensor pl, torch::Tensor po,
                float* bmax_ptr, int64_t sbmax_t, int64_t sbmax_kv, int nblk_cap,
                torch::Tensor length, int T, int R, int RPT, int split_len, int NS,
                int G, double off, double kscale, double vscale, int nrb) {
  constexpr int NWK_ = 4, KW_ = 32;
  using C = Cfg<D, NWK_, KW_, STAGES, MT, UM>;
  auto kern = read_kernel<D, NWK_, KW_, STAGES, MT, UM, MINB, TREE, HARVEST>;
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM));
    attr = true;
  }
  const int hk = kc.size(0);
  dim3 grid(nrb, NS, hk);
  auto stream = c10::cuda::getCurrentCUDAStream();
  kern<<<grid, C::NTHR, C::SMEM, stream>>>(
      reinterpret_cast<const __half*>(q.data_ptr()), kc.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(kn.data_ptr()), vc.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(vn.data_ptr()), anc_ptr,
      pm.data_ptr<float>(), pl.data_ptr<float>(), po.data_ptr<float>(),
      bmax_ptr, length.data_ptr<int64_t>(),
      kc.stride(0), kn.stride(0), vc.stride(0), vn.stride(0),
      sbmax_t, sbmax_kv, nblk_cap,
      T, R, RPT, split_len, NS, G, static_cast<float>(off), static_cast<float>(kscale), static_cast<float>(vscale));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int D, int STAGES, bool TREE, bool HARVEST>
void launch_cfg(int mt, int um, torch::Tensor q, torch::Tensor kc, torch::Tensor kn, torch::Tensor vc, torch::Tensor vn,
                const int64_t* anc_ptr, torch::Tensor pm, torch::Tensor pl, torch::Tensor po,
                float* bmax_ptr, int64_t sbmax_t, int64_t sbmax_kv, int nblk_cap,
                torch::Tensor length, int T, int R, int RPT, int split_len, int NS,
                int G, double off, double kscale, double vscale, int nrb) {
  if (mt == 1 && um == 1) {
    launch_one<D, 1, 1, STAGES, FR_MINB, TREE, HARVEST>(
        q, kc, kn, vc, vn, anc_ptr, pm, pl, po, bmax_ptr, sbmax_t, sbmax_kv, nblk_cap,
        length, T, R, RPT, split_len, NS, G, off, kscale, vscale, nrb);
  } else if (mt == 1 && um == 2) {
    launch_one<D, 1, 2, STAGES, 2, TREE, HARVEST>(
        q, kc, kn, vc, vn, anc_ptr, pm, pl, po, bmax_ptr, sbmax_t, sbmax_kv, nblk_cap,
        length, T, R, RPT, split_len, NS, G, off, kscale, vscale, nrb);
  } else if (mt == 2 && um == 1) {
    launch_one<D, 2, 1, STAGES, 1, TREE, HARVEST>(
        q, kc, kn, vc, vn, anc_ptr, pm, pl, po, bmax_ptr, sbmax_t, sbmax_kv, nblk_cap,
        length, T, R, RPT, split_len, NS, G, off, kscale, vscale, nrb);
  } else {
    launch_one<D, 2, 2, STAGES, 1, TREE, HARVEST>(
        q, kc, kn, vc, vn, anc_ptr, pm, pl, po, bmax_ptr, sbmax_t, sbmax_kv, nblk_cap,
        length, T, R, RPT, split_len, NS, G, off, kscale, vscale, nrb);
  }
}

// ---- 4-warp cooperative-unpack single-pass kernel (64 rows = T <= 16 in ONE CTA, 1x HBM read, 1x unpack, 0 spills!)
template <int D, int STAGES>
struct CoopCfg {
  static constexpr int BS = 128, ROWB = D / 2, NT = D / 8, KSTEPS = D / 16, C16 = D / 8;
  static constexpr int CPK = ROWB / 16, NTHR = 128;
  static constexpr int KPI = NTHR / CPK, NCI = BS / KPI, NPT = (2 * BS) / NTHR;
  static constexpr int STAGE_BYTES = 2 * BS * ROWB + 8 * BS;
  static constexpr int PIPE_BYTES = STAGES * STAGE_BYTES;
  static constexpr bool SEP_KV = (STAGES == 3);                // separate sKF16+sVF16 (16 KB) on H100 -> 2 syncs/32 keys
  static constexpr int SF16_BYTES = 32 * D * 2;
  static constexpr int SMEM = PIPE_BYTES + (SEP_KV ? 2 * SF16_BYTES : SF16_BYTES);
};

template <int D, int STAGES, int MINB, bool TREE, bool HARVEST>
__global__ void __launch_bounds__(128, MINB)
read_kernel_coop(const __half* __restrict__ Q, const uint8_t* __restrict__ KC, const __half* __restrict__ KN,
                 const uint8_t* __restrict__ VC, const __half* __restrict__ VN,
                 const int64_t* __restrict__ ANC,
                 float* __restrict__ PM, float* __restrict__ PL, float* __restrict__ PO,
                 float* __restrict__ BMAX, const int64_t* __restrict__ LP,
                 int64_t skc0, int64_t skn0, int64_t svc0, int64_t svn0,
                 int64_t sbmax_t, int64_t sbmax_kv, int nblk_cap,
                 int T, int R, int RPT, int split_len, int NS, int G, float off, float kscale, float vscale) {
  using C = CoopCfg<D, STAGES>;
  extern __shared__ __align__(16) uint8_t smem[];
  const int rb = blockIdx.x, split = blockIdx.y, kv = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const int L0 = static_cast<int>(LP[0]);
  const int N = L0 + T;
  const int j0 = split * split_len;
  const int j1 = min(j0 + split_len, N);
  const int nst = j1 > j0 ? (j1 - j0 + C::BS - 1) / C::BS : 0;
  const uint8_t* kcb = KC + kv * skc0;
  const uint8_t* vcb = VC + kv * svc0;
  const __half* knb = KN + kv * skn0;
  const __half* vnb = VN + kv * svn0;

  uint4* sKF16 = reinterpret_cast<uint4*>(smem + C::PIPE_BYTES);
  uint4* sVF16 = C::SEP_KV ? (sKF16 + (C::SF16_BYTES / 16)) : sKF16;

  // Each of the 4 warps owns ONE 16-row m-tile (64 rows = T <= 16 in ONE CTA); Q stays in registers!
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

  // Linear coalesced cp.async for BOTH K and V (no V swizzle needed!)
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

  // All 128 threads cooperatively unpack 32 keys of 4-bit codes -> swizzled FP16 [32][D] (0 bank conflicts!)
  const int ur = tid >> 2, uch = tid & 3;
  auto unpack_32 = [&](const uint8_t* src32, uint4* dst) {
    if constexpr (D == 128) {
      const uint4 raw = *reinterpret_cast<const uint4*>(src32 + ur * C::ROWB + uch * 16);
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
      dst[ur * C::C16 + swz_c16<128>(ur, 2 * uch)]         = make_uint4(lo[0], lo[1], lo[2], lo[3]);
      dst[ur * C::C16 + swz_c16<128>(ur, 2 * uch + 1)]     = make_uint4(lo[4], lo[5], lo[6], lo[7]);
      dst[ur * C::C16 + swz_c16<128>(ur, 8 + 2 * uch)]     = make_uint4(hi[0], hi[1], hi[2], hi[3]);
      dst[ur * C::C16 + swz_c16<128>(ur, 8 + 2 * uch + 1)] = make_uint4(hi[4], hi[5], hi[6], hi[7]);
    } else {
      const uint2 raw = *reinterpret_cast<const uint2*>(src32 + ur * C::ROWB + uch * 8);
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
      dst[ur * C::C16 + swz_c16<64>(ur, uch)]     = make_uint4(lo[0], lo[1], lo[2], lo[3]);
      dst[ur * C::C16 + swz_c16<64>(ur, 4 + uch)] = make_uint4(hi[0], hi[1], hi[2], hi[3]);
    }
  };

  auto compute_stage = [&](int st, int buf) {
    const uint8_t* sb = smem + buf * C::STAGE_BYTES;
    const uint8_t* sK = sb;
    const uint8_t* sV = sb + C::BS * C::ROWB;
    const float* sKN = reinterpret_cast<const float*>(sb + 2 * C::BS * C::ROWB);
    const float* sVN = sKN + C::BS;
    const int stage_base = j0 + st * C::BS;
    float bm[2] = {-INFINITY, -INFINITY};

#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const int sub_off = sub * 32;
      const int sub_base = stage_base + sub_off;
      if (sub > 0) __syncthreads();
      unpack_32(sK + sub_off * C::ROWB, sKF16);
      if constexpr (C::SEP_KV) unpack_32(sV + sub_off * C::ROWB, sVF16);
      __syncthreads();

      uint32_t pa[2][4];
      if (active) {
        // 1) Q @ K^T over 32 keys (2 x 16-key groups) via ldmatrix.x4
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

        // Mask boundary tiles only (zero overhead on 99.99% of 1M prefix)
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

        // 2) Online softmax over the 32 keys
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
          if constexpr (HARVEST) bm[hr] = fmaxf(bm[hr], m);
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
        unpack_32(sV + sub_off * C::ROWB, sVF16);
        __syncthreads();
      }

      // 3) P @ V over the 32 keys via ldmatrix.x4.trans (zero prmt!)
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

    // Zero-SMEM, zero-sync block-max harvest (exact 128-key stage max!)
    if constexpr (HARVEST) {
      if (active) {
        const int blk_id = (j0 / C::BS) + st;
        if (blk_id < nblk_cap) {
#pragma unroll
          for (int hr = 0; hr < 2; ++hr) {
            if (G >= 2) bm[hr] = fmaxf(bm[hr], __shfl_xor_sync(0xffffffffu, bm[hr], 4));
            if (G >= 4) bm[hr] = fmaxf(bm[hr], __shfl_xor_sync(0xffffffffu, bm[hr], 8));
            if (G >= 8) bm[hr] = fmaxf(bm[hr], __shfl_xor_sync(0xffffffffu, bm[hr], 16));
          }
          if (G == 16) bm[0] = fmaxf(bm[0], bm[1]);
#pragma unroll
          for (int hr = 0; hr < 2; ++hr) {
            const bool leader = (q == 0) && (G == 16 ? (hr == 0 && g == 0) : ((g % G) == 0));
            if (leader) {
              const int grow = row0 + g + 8 * hr;
              const int tok = grow / G;
              if (tok < T) {
                BMAX[static_cast<int64_t>(tok) * sbmax_t + static_cast<int64_t>(kv) * sbmax_kv + blk_id] = bm[hr];
              }
            }
          }
        }
      }
    }
  };

  // ---- cp.async 3-stage pipeline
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
    compute_stage(it, rbuf);
    if (pre) nstore(wbuf, nr);
    rbuf = rbuf + 1 == STAGES ? 0 : rbuf + 1;
    wbuf = wbuf + 1 == STAGES ? 0 : wbuf + 1;
  }
  cp_wait<0>();

  // ---- Direct global write (ZERO SMEM combine phase!)
  if (active) {
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int grow = row0 + g + 8 * hr;
      if (grow >= R) continue;
      const int64_t orow = (static_cast<int64_t>(kv) * NS + split) * RPT + grow;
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

template <int D, int STAGES, bool TREE, bool HARVEST>
void launch_coop_one(torch::Tensor q, torch::Tensor kc, torch::Tensor kn, torch::Tensor vc, torch::Tensor vn,
                     const int64_t* anc_ptr, torch::Tensor pm, torch::Tensor pl, torch::Tensor po,
                     float* bmax_ptr, int64_t sbmax_t, int64_t sbmax_kv, int nblk_cap,
                     torch::Tensor length, int T, int R, int RPT, int split_len, int NS,
                     int G, double off, double kscale, double vscale, int nrb) {
  constexpr int MINB_C = 2;                                    // 2 CTAs/SM -> 255 regs/thread -> 0 spills!
  using C = CoopCfg<D, STAGES>;
  auto kern = read_kernel_coop<D, STAGES, MINB_C, TREE, HARVEST>;
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM));
    attr = true;
  }
  const int hk = kc.size(0);
  dim3 grid(nrb, NS, hk);
  auto stream = c10::cuda::getCurrentCUDAStream();
  kern<<<grid, C::NTHR, C::SMEM, stream>>>(
      reinterpret_cast<const __half*>(q.data_ptr()), kc.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(kn.data_ptr()), vc.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(vn.data_ptr()), anc_ptr,
      pm.data_ptr<float>(), pl.data_ptr<float>(), po.data_ptr<float>(),
      bmax_ptr, length.data_ptr<int64_t>(),
      kc.stride(0), kn.stride(0), vc.stride(0), vn.stride(0),
      sbmax_t, sbmax_kv, nblk_cap,
      T, R, RPT, split_len, NS, G, static_cast<float>(off), static_cast<float>(kscale), static_cast<float>(vscale));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---- 8-warp cooperative-unpack single-pass kernel (NWK=2 key warps x MT=4 m-tiles = 64 rows = T<=16,
//      64 keys unpacked per sub-tile -> ONLY 2 subs/stage, ZERO spills, 2x faster per-warp compute!)
template <int D, int STAGES>
struct Coop2Cfg {
  static constexpr int BS = 128, NWK = 2, MT = 4, ROWB = D / 2, NT = D / 8, KSTEPS = D / 16, C16 = D / 8;
  static constexpr int CPK = ROWB / 16, NTHR = 256;
  static constexpr int KPI = NTHR / CPK, NCI = BS / KPI, NPT = (2 * BS) / NTHR;
  static_assert((2 * BS) % NTHR == 0 && BS % KPI == 0, "coop2 layout");
  static constexpr int STAGE_BYTES = 2 * BS * ROWB + 8 * BS;
  static constexpr int PIPE_BYTES = STAGES * STAGE_BYTES;
  static constexpr bool SEP_KV = (STAGES == 3);
  static constexpr int SF16_BYTES = 64 * D * 2;                // 64 keys unpacked at once (16 KB for D=128)
  static constexpr int HARV_STRIDE = MT * NWK * 16;            // 128 floats = 512 B
  static constexpr int HARV_BYTES = 2 * HARV_STRIDE * 4;       // 1 KB double-buffered
  static constexpr int MAIN_BYTES = PIPE_BYTES + (SEP_KV ? 2 * SF16_BYTES : SF16_BYTES) + HARV_BYTES;
  static constexpr int COMB_BYTES = MT * NWK * 16 * (D + 3) * 4;
  static constexpr int SMEM = MAIN_BYTES > COMB_BYTES ? MAIN_BYTES : COMB_BYTES;
};

template <int D, int STAGES, bool TREE, bool HARVEST>
__global__ void __launch_bounds__(256, 1)
read_kernel_coop2(const __half* __restrict__ Q, const uint8_t* __restrict__ KC, const __half* __restrict__ KN,
                  const uint8_t* __restrict__ VC, const __half* __restrict__ VN,
                  const int64_t* __restrict__ ANC,
                  float* __restrict__ PM, float* __restrict__ PL, float* __restrict__ PO,
                  float* __restrict__ BMAX, const int64_t* __restrict__ LP,
                  int64_t skc0, int64_t skn0, int64_t svc0, int64_t svn0,
                  int64_t sbmax_t, int64_t sbmax_kv, int nblk_cap,
                  int T, int R, int RPT, int split_len, int NS, int G, float off, float kscale, float vscale) {
  using C = Coop2Cfg<D, STAGES>;
  extern __shared__ __align__(16) uint8_t smem[];
  const int rb = blockIdx.x, split = blockIdx.y, kv = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const int mt = warp >> 1, kw = warp & 1;                     // mt in 0..3 (m-tile), kw in 0..1 (key half)
  const int L0 = static_cast<int>(LP[0]);
  const int N = L0 + T;
  const int j0 = split * split_len;
  const int j1 = min(j0 + split_len, N);
  const int nst = j1 > j0 ? (j1 - j0 + C::BS - 1) / C::BS : 0;
  const uint8_t* kcb = KC + kv * skc0;
  const uint8_t* vcb = VC + kv * svc0;
  const __half* knb = KN + kv * skn0;
  const __half* vnb = VN + kv * svn0;

  uint4* sKF16 = reinterpret_cast<uint4*>(smem + C::PIPE_BYTES);
  uint4* sVF16 = C::SEP_KV ? (sKF16 + (C::SF16_BYTES / 16)) : sKF16;
  float* sHarv = reinterpret_cast<float*>(smem + C::PIPE_BYTES + (C::SEP_KV ? 2 * C::SF16_BYTES : C::SF16_BYTES));

  const int row0 = (rb * 4 + mt) * 16;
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

  const __half* np = (tid >= C::BS ? vnb + tid - C::BS : knb + tid) + j0;
  const int noff = tid >= C::BS ? tid - C::BS : tid;
  int nbase = j0;
  auto nload = [&](float& nr) {
    const float x = (nbase + C::BS <= j1 || nbase + noff < j1) ? __half2float(*np) : 0.f;
    nr = (tid < C::BS) ? __fmul_rn(x, kscale) : x;
    np += C::BS;
    nbase += C::BS;
  };
  auto nstore = [&](int buf, float nr) {
    reinterpret_cast<float*>(smem + buf * C::STAGE_BYTES + 2 * C::BS * C::ROWB)[tid] = nr;
  };

  // All 256 threads cooperatively unpack 64 keys -> swizzled FP16 [64][D] (0 bank conflicts!)
  const int ur = tid >> 2, uch = tid & 3;
  auto unpack_64 = [&](const uint8_t* src64, uint4* dst) {
    if constexpr (D == 128) {
      const uint4 raw = *reinterpret_cast<const uint4*>(src64 + ur * C::ROWB + uch * 16);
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
      dst[ur * C::C16 + swz_c16<128>(ur, 2 * uch)]         = make_uint4(lo[0], lo[1], lo[2], lo[3]);
      dst[ur * C::C16 + swz_c16<128>(ur, 2 * uch + 1)]     = make_uint4(lo[4], lo[5], lo[6], lo[7]);
      dst[ur * C::C16 + swz_c16<128>(ur, 8 + 2 * uch)]     = make_uint4(hi[0], hi[1], hi[2], hi[3]);
      dst[ur * C::C16 + swz_c16<128>(ur, 8 + 2 * uch + 1)] = make_uint4(hi[4], hi[5], hi[6], hi[7]);
    } else {
      const uint2 raw = *reinterpret_cast<const uint2*>(src64 + ur * C::ROWB + uch * 8);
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
      dst[ur * C::C16 + swz_c16<64>(ur, uch)]     = make_uint4(lo[0], lo[1], lo[2], lo[3]);
      dst[ur * C::C16 + swz_c16<64>(ur, 4 + uch)] = make_uint4(hi[0], hi[1], hi[2], hi[3]);
    }
  };

  // Buffered 4-stage harvest write-combining in kw==0 (4x fewer global store transactions!)
  float hbuf[4];
  int hcnt = 0, hblk0 = 0;
  auto emit_harvest_burst = [&]() {
    if constexpr (HARVEST) {
      if (active && kw == 0 && hcnt > 0 && lane < 16 && (lane % G) == 0) {
        const int grow = row0 + lane;
        const int tok = grow / G;
        if (tok < T) {
          float* dst = BMAX + static_cast<int64_t>(tok) * sbmax_t + static_cast<int64_t>(kv) * sbmax_kv + hblk0;
          for (int k = 0; k < hcnt; ++k) {
            if (hblk0 + k < nblk_cap) dst[k] = hbuf[k];
          }
        }
      }
      hcnt = 0;
    }
  };
  auto flush_harvest = [&](int prev_st) {
    if constexpr (HARVEST) {
      if (active && kw == 0) {
        const int blk_id = (j0 / C::BS) + prev_st;
        if (blk_id < nblk_cap) {
          const float* hb = sHarv + (prev_st & 1) * C::HARV_STRIDE + mt * C::NWK * 16;
          float rm = (lane < 16) ? fmaxf(hb[lane], hb[16 + lane]) : -1.0e20f;
          if (G >= 2) rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 1));
          if (G >= 4) rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 2));
          if (G >= 8) rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 4));
          if (G >= 16) rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 8));
          if (hcnt == 0) hblk0 = blk_id;
          hbuf[hcnt++] = rm;
          if (hcnt == 4) emit_harvest_burst();
        }
      }
    }
  };

  auto compute_stage = [&](int st, int buf) {
    const uint8_t* sb = smem + buf * C::STAGE_BYTES;
    const uint8_t* sK = sb;
    const uint8_t* sV = sb + C::BS * C::ROWB;
    const float* sKN = reinterpret_cast<const float*>(sb + 2 * C::BS * C::ROWB);
    const float* sVN = sKN + C::BS;
    const int stage_base = j0 + st * C::BS;
    const int kw_off = kw * 32;
    float bm[2] = {-INFINITY, -INFINITY};

#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int sub_off = sub * 64;
      const int wk_off = sub_off + kw_off;
      const int wk_base = stage_base + wk_off;
      if (sub > 0) __syncthreads();
      unpack_64(sK + sub_off * C::ROWB, sKF16);
      if constexpr (C::SEP_KV) unpack_64(sV + sub_off * C::ROWB, sVF16);
      __syncthreads();

      uint32_t pa[2][4];
      if (active) {
        float sa[2][2][4];
#pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
          sa[grp][0][0] = sa[grp][0][1] = sa[grp][0][2] = sa[grp][0][3] = 0.f;
          sa[grp][1][0] = sa[grp][1][1] = sa[grp][1][2] = sa[grp][1][3] = 0.f;
          const int lr = kw_off + grp * 16 + ((lane >> 4) * 8) + (lane & 7);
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
            const float2 ksc2 = *reinterpret_cast<const float2*>(sKN + wk_off + grp * 16 + nt * 8 + 2 * q);
            const float ksc[2] = {ksc2.x, ksc2.y};
            float* c = sa[grp][nt];
#pragma unroll
            for (int e = 0; e < 2; ++e)
#pragma unroll
              for (int hr = 0; hr < 2; ++hr)
                c[2 * hr + e] = __fmul_rn(__fsub_rn(c[2 * hr + e], offq[hr]), ksc[e]);
          }
        }

        const bool full = TREE ? (wk_base + 31 < L0 && wk_base + 31 < j1)
                               : (wk_base + 31 <= min(lim[0], lim[1]));
        if (!full) {
#pragma unroll
          for (int grp = 0; grp < 2; ++grp)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
              for (int e = 0; e < 2; ++e) {
                const int pos = wk_base + grp * 16 + nt * 8 + 2 * q + e;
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
          if constexpr (HARVEST) bm[hr] = fmaxf(bm[hr], m);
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
          const float2 vn0 = *reinterpret_cast<const float2*>(sVN + wk_off + grp * 16 + 2 * q);
          const float2 vn1 = *reinterpret_cast<const float2*>(sVN + wk_off + grp * 16 + 8 + 2 * q);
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
        unpack_64(sV + sub_off * C::ROWB, sVF16);
        __syncthreads();
      }

      if (active) {
#pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
          const int lr = kw_off + grp * 16 + (((lane >> 3) & 1) * 8) + (lane & 7);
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

    if constexpr (HARVEST) {
      if (active && q == 0) {
        sHarv[(st & 1) * C::HARV_STRIDE + (mt * C::NWK + kw) * 16 + g]     = bm[0];
        sHarv[(st & 1) * C::HARV_STRIDE + (mt * C::NWK + kw) * 16 + g + 8] = bm[1];
      }
    }
  };

#pragma unroll
  for (int st = 0; st < STAGES - 1; ++st) {
    if (st < nst) {
      issue(st);
      float nr;
      nload(nr);
      nstore(st, nr);
    }
    cp_commit();
  }
  int rbuf = 0, wbuf = STAGES - 1;
  for (int it = 0; it < nst; ++it) {
    const bool pre = it + STAGES - 1 < nst;
    float nr;
    if (pre) nload(nr);
    cp_wait<STAGES - 2>();
    __syncthreads();
    if constexpr (HARVEST) {
      if (it > 0) flush_harvest(it - 1);
    }
    if (pre) issue(wbuf);
    cp_commit();
    compute_stage(it, rbuf);
    if (pre) nstore(wbuf, nr);
    rbuf = rbuf + 1 == STAGES ? 0 : rbuf + 1;
    wbuf = wbuf + 1 == STAGES ? 0 : wbuf + 1;
  }
  cp_wait<0>();
  __syncthreads();
  if constexpr (HARVEST) {
    if (nst > 0) flush_harvest(nst - 1);
    emit_harvest_burst();
    __syncthreads();
  }

  // Merge NWK=2 key-warps across MT=4 m-tiles
  float* sAcc = reinterpret_cast<float*>(smem);
  float* sM = sAcc + C::MT * C::NWK * 16 * D;
  float* sD = sM + C::MT * C::NWK * 16;
  float* sP = sD + C::MT * C::NWK * 16;
  if (active) {
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      den[hr] = __fadd_rn(den[hr], __shfl_xor_sync(0xffffffffu, den[hr], 1));
      den[hr] = __fadd_rn(den[hr], __shfl_xor_sync(0xffffffffu, den[hr], 2));
    }
    float* my = sAcc + (mt * C::NWK + kw) * 16 * D;
#pragma unroll
    for (int j = 0; j < C::NT; ++j)
#pragma unroll
      for (int hr = 0; hr < 2; ++hr)
        *reinterpret_cast<float2*>(my + (g + 8 * hr) * D + 8 * j + 2 * q) =
            make_float2(acc[j][2 * hr], acc[j][2 * hr + 1]);
    if (q == 0) {
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        const int o = (mt * C::NWK + kw) * 16 + g + 8 * hr;
        sM[o] = mx[hr]; sD[o] = den[hr]; sP[o] = aps[2 * hr];
      }
    }
  }
  __syncthreads();
  for (int idx = tid; idx < C::MT * 16 * D; idx += C::NTHR) {
    const int m = idx / (16 * D), row = (idx / D) % 16, p = idx % D;
    const int grow = (rb * C::MT + m) * 16 + row;
    if (grow >= R) continue;
    const int o = m * C::NWK * 16 + row;
    const float M = fmaxf(sM[o], sM[o + 16]);
    const float sc0 = ex2(__fsub_rn(sM[o], M));
    const float sc1 = ex2(__fsub_rn(sM[o + 16], M));
    const float av = __fadd_rn(__fmul_rn(sAcc[(m * 2 + 0) * 16 * D + row * D + p], sc0),
                               __fmul_rn(sAcc[(m * 2 + 1) * 16 * D + row * D + p], sc1));
    const float dv = __fadd_rn(__fmul_rn(sD[o], sc0), __fmul_rn(sD[o + 16], sc1));
    const float pv = __fadd_rn(__fmul_rn(sP[o], sc0), __fmul_rn(sP[o + 16], sc1));
    const int64_t orow = (static_cast<int64_t>(kv) * NS + split) * RPT + grow;
    PO[orow * D + p] = __fmul_rn(__fsub_rn(av, __fmul_rn(off, pv)), vscale);
    if (p == 0) { PM[orow] = M; PL[orow] = dv; }
  }
}

template <int D, int STAGES, bool TREE, bool HARVEST>
void launch_coop2_one(torch::Tensor q, torch::Tensor kc, torch::Tensor kn, torch::Tensor vc, torch::Tensor vn,
                      const int64_t* anc_ptr, torch::Tensor pm, torch::Tensor pl, torch::Tensor po,
                      float* bmax_ptr, int64_t sbmax_t, int64_t sbmax_kv, int nblk_cap,
                      torch::Tensor length, int T, int R, int RPT, int split_len, int NS,
                      int G, double off, double kscale, double vscale, int nrb) {
  using C = Coop2Cfg<D, STAGES>;
  auto kern = read_kernel_coop2<D, STAGES, TREE, HARVEST>;
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM));
    attr = true;
  }
  const int hk = kc.size(0);
  dim3 grid(nrb, NS, hk);
  auto stream = c10::cuda::getCurrentCUDAStream();
  kern<<<grid, C::NTHR, C::SMEM, stream>>>(
      reinterpret_cast<const __half*>(q.data_ptr()), kc.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(kn.data_ptr()), vc.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(vn.data_ptr()), anc_ptr,
      pm.data_ptr<float>(), pl.data_ptr<float>(), po.data_ptr<float>(),
      bmax_ptr, length.data_ptr<int64_t>(),
      kc.stride(0), kn.stride(0), vc.stride(0), vn.stride(0),
      sbmax_t, sbmax_kv, nblk_cap,
      T, R, RPT, split_len, NS, G, static_cast<float>(off), static_cast<float>(kscale), static_cast<float>(vscale));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---- glue: one block per query row, fixed-order FP32 math (row-invariant by construction)
constexpr int NQ = 4;

template <typename TIn, int D>
__global__ void __launch_bounds__(D * NQ) prep_q_kernel(const TIn* __restrict__ q, const float* __restrict__ rq,
                                                         __half* __restrict__ qh, int T, int G, int RPT, int64_t sq0,
                                                         int64_t sq1, int use_kfold) {
  __shared__ float qs[D];
  __shared__ float part[NQ][D];
  const int kv = blockIdx.x / RPT, r = blockIdx.x % RPT, p = threadIdx.x % D, qi = threadIdx.x / D, t = r / G;
  __half* dst = qh + (static_cast<int64_t>(kv) * RPT + r) * D;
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
#if FR_KFOLD
  if (use_kfold && (p & 15) >= 8) acc = __fmul_rn(acc, 0.0625f);
#endif
  dst[p] = __float2half_rn(acc);
}

template <typename TOut, int D>
__global__ void __launch_bounds__(D * NQ) merge_out_kernel(const float* __restrict__ pm, const float* __restrict__ pl,
                                                            const float* __restrict__ po, const float* __restrict__ ru,
                                                            TOut* __restrict__ out, float* __restrict__ lse_out,
                                                            int NS, int H, int G, int RPT) {
  extern __shared__ float sw[];
  __shared__ float red[D * NQ / 32];
  __shared__ float part[NQ][D];
  __shared__ float lpart[NQ];
  __shared__ float os[D];
  const int tid = threadIdx.x, p = tid % D, qi = tid / D, t = blockIdx.x / H, h = blockIdx.x % H;
  const int64_t base = static_cast<int64_t>(h / G) * NS * RPT + t * G + h % G;
  float M = -INFINITY;
  for (int sp = tid; sp < NS; sp += D * NQ) M = fmaxf(M, pm[base + static_cast<int64_t>(sp) * RPT]);
#pragma unroll
  for (int o = 16; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
  if ((tid & 31) == 0) red[tid >> 5] = M;
  __syncthreads();
  M = red[0];
#pragma unroll
  for (int i = 1; i < D * NQ / 32; ++i) M = fmaxf(M, red[i]);
  for (int sp = tid; sp < NS; sp += D * NQ) {
    const int64_t o = base + static_cast<int64_t>(sp) * RPT;
    const float w = ex2(__fsub_rn(pm[o], M));
    sw[sp] = w;
    sw[NS + sp] = __fmul_rn(pl[o], w);
  }
  __syncthreads();
  const int c0 = qi * NS / NQ, c1 = (qi + 1) * NS / NQ;
  float O = 0.f;
#pragma unroll 4
  for (int sp = c0; sp < c1; ++sp) O = __fadd_rn(O, __fmul_rn(po[(base + static_cast<int64_t>(sp) * RPT) * D + p], sw[sp]));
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

}  // namespace

void prep_q(torch::Tensor q, torch::Tensor rq, torch::Tensor qh, int64_t G, int64_t use_kfold) {
  const c10::cuda::CUDAGuard guard(q.device());
  const int T = q.size(0), D = q.size(2), RPT = qh.size(1), hk = qh.size(0);
  TORCH_CHECK(q.stride(2) == 1 && rq.is_contiguous() && qh.is_contiguous() && (D == 64 || D == 128), "prep_q layout");
  auto stream = c10::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16, q.scalar_type(), "prep_q", [&] {
    if (D == 128)
      prep_q_kernel<scalar_t, 128><<<hk * RPT, 128 * NQ, 0, stream>>>(q.data_ptr<scalar_t>(), rq.data_ptr<float>(),
          reinterpret_cast<__half*>(qh.data_ptr()), T, G, RPT, q.stride(0), q.stride(1), static_cast<int>(use_kfold));
    else
      prep_q_kernel<scalar_t, 64><<<hk * RPT, 64 * NQ, 0, stream>>>(q.data_ptr<scalar_t>(), rq.data_ptr<float>(),
          reinterpret_cast<__half*>(qh.data_ptr()), T, G, RPT, q.stride(0), q.stride(1), static_cast<int>(use_kfold));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void merge_out(torch::Tensor pm, torch::Tensor pl, torch::Tensor po, torch::Tensor ru, torch::Tensor out,
               c10::optional<torch::Tensor> lse_opt, int64_t NS, int64_t G, int64_t RPT) {
  const c10::cuda::CUDAGuard guard(out.device());
  const int T = out.size(0), H = out.size(1), D = out.size(2);
  TORCH_CHECK(out.is_contiguous() && ru.is_contiguous() && (D == 64 || D == 128) && NS <= 4096, "merge_out layout");
  float* lse_ptr = lse_opt.has_value() ? lse_opt.value().data_ptr<float>() : nullptr;
  auto stream = c10::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16, out.scalar_type(), "merge_out", [&] {
    if (D == 128)
      merge_out_kernel<scalar_t, 128><<<T * H, 128 * NQ, 2 * NS * sizeof(float), stream>>>(
          pm.data_ptr<float>(), pl.data_ptr<float>(), po.data_ptr<float>(), ru.data_ptr<float>(),
          out.data_ptr<scalar_t>(), lse_ptr, NS, H, G, RPT);
    else
      merge_out_kernel<scalar_t, 64><<<T * H, 64 * NQ, 2 * NS * sizeof(float), stream>>>(
          pm.data_ptr<float>(), pl.data_ptr<float>(), po.data_ptr<float>(), ru.data_ptr<float>(),
          out.data_ptr<scalar_t>(), lse_ptr, NS, H, G, RPT);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void partial_ext(torch::Tensor q, torch::Tensor kc, torch::Tensor kn, torch::Tensor vc, torch::Tensor vn,
                 c10::optional<torch::Tensor> anc_opt,
                 torch::Tensor pm, torch::Tensor pl, torch::Tensor po,
                 c10::optional<torch::Tensor> bmax_opt,
                 torch::Tensor length, int64_t T, int64_t R, int64_t RPT,
                 int64_t split_len, int64_t NS, int64_t G, double off, double kscale, double vscale,
                 int64_t mt, int64_t um, int64_t nrb, int64_t stages) {
  const c10::cuda::CUDAGuard guard(q.device());
  const int d = q.size(2);
  TORCH_CHECK((d == 64 || d == 128) && (mt == 1 || mt == 2) && (um == 1 || um == 2) && (stages == 2 || stages == 3),
              "fast_read: unsupported config");
  const bool has_tree = anc_opt.has_value();
  const bool has_harv = bmax_opt.has_value();
  const int64_t* anc_ptr = has_tree ? anc_opt.value().data_ptr<int64_t>() : nullptr;
  float* bmax_ptr = has_harv ? bmax_opt.value().data_ptr<float>() : nullptr;
  int64_t sbmax_t = has_harv ? bmax_opt.value().stride(0) : 0;
  int64_t sbmax_kv = has_harv ? bmax_opt.value().stride(1) : 0;
  int nblk_cap = has_harv ? static_cast<int>(bmax_opt.value().size(2)) : 0;

#define DISPATCH_ALL(DD, SS)                                                                                       \
  if (!has_tree && !has_harv)                                                                                      \
    launch_cfg<DD, SS, false, false>(mt, um, q, kc, kn, vc, vn, anc_ptr, pm, pl, po, bmax_ptr, sbmax_t, sbmax_kv,  \
                                     nblk_cap, length, T, R, RPT, split_len, NS, G, off, kscale, vscale, nrb);     \
  else if (!has_tree && has_harv)                                                                                  \
    launch_cfg<DD, SS, false, true>(mt, um, q, kc, kn, vc, vn, anc_ptr, pm, pl, po, bmax_ptr, sbmax_t, sbmax_kv,   \
                                    nblk_cap, length, T, R, RPT, split_len, NS, G, off, kscale, vscale, nrb);      \
  else if (has_tree && !has_harv)                                                                                  \
    launch_cfg<DD, SS, true, false>(mt, um, q, kc, kn, vc, vn, anc_ptr, pm, pl, po, bmax_ptr, sbmax_t, sbmax_kv,   \
                                    nblk_cap, length, T, R, RPT, split_len, NS, G, off, kscale, vscale, nrb);      \
  else                                                                                                             \
    launch_cfg<DD, SS, true, true>(mt, um, q, kc, kn, vc, vn, anc_ptr, pm, pl, po, bmax_ptr, sbmax_t, sbmax_kv,    \
                                   nblk_cap, length, T, R, RPT, split_len, NS, G, off, kscale, vscale, nrb);

  if (d == 128 && stages == 3) { DISPATCH_ALL(128, 3); }
  else if (d == 128) { DISPATCH_ALL(128, 2); }
  else if (stages == 3) { DISPATCH_ALL(64, 3); }
  else { DISPATCH_ALL(64, 2); }
#undef DISPATCH_ALL
}

void partial_coop_ext(torch::Tensor q, torch::Tensor kc, torch::Tensor kn, torch::Tensor vc, torch::Tensor vn,
                      c10::optional<torch::Tensor> anc_opt,
                      torch::Tensor pm, torch::Tensor pl, torch::Tensor po,
                      c10::optional<torch::Tensor> bmax_opt,
                      torch::Tensor length, int64_t T, int64_t R, int64_t RPT,
                      int64_t split_len, int64_t NS, int64_t G, double off, double kscale, double vscale,
                      int64_t nrb, int64_t stages) {
  const c10::cuda::CUDAGuard guard(q.device());
  const int d = q.size(2);
  TORCH_CHECK((d == 64 || d == 128) && (stages == 2 || stages == 3), "fast_read coop: unsupported config");
  const bool has_tree = anc_opt.has_value();
  const bool has_harv = bmax_opt.has_value();
  const int64_t* anc_ptr = has_tree ? anc_opt.value().data_ptr<int64_t>() : nullptr;
  float* bmax_ptr = has_harv ? bmax_opt.value().data_ptr<float>() : nullptr;
  int64_t sbmax_t = has_harv ? bmax_opt.value().stride(0) : 0;
  int64_t sbmax_kv = has_harv ? bmax_opt.value().stride(1) : 0;
  int nblk_cap = has_harv ? static_cast<int>(bmax_opt.value().size(2)) : 0;

#define DISPATCH_COOP(DD, SS)                                                                                        \
  if (!has_tree && !has_harv)                                                                                        \
    launch_coop_one<DD, SS, false, false>(q, kc, kn, vc, vn, anc_ptr, pm, pl, po, bmax_ptr, sbmax_t, sbmax_kv,       \
                                          nblk_cap, length, T, R, RPT, split_len, NS, G, off, kscale, vscale, nrb);  \
  else if (!has_tree && has_harv)                                                                                    \
    launch_coop_one<DD, SS, false, true>(q, kc, kn, vc, vn, anc_ptr, pm, pl, po, bmax_ptr, sbmax_t, sbmax_kv,        \
                                         nblk_cap, length, T, R, RPT, split_len, NS, G, off, kscale, vscale, nrb);   \
  else if (has_tree && !has_harv)                                                                                    \
    launch_coop_one<DD, SS, true, false>(q, kc, kn, vc, vn, anc_ptr, pm, pl, po, bmax_ptr, sbmax_t, sbmax_kv,        \
                                         nblk_cap, length, T, R, RPT, split_len, NS, G, off, kscale, vscale, nrb);   \
  else                                                                                                               \
    launch_coop_one<DD, SS, true, true>(q, kc, kn, vc, vn, anc_ptr, pm, pl, po, bmax_ptr, sbmax_t, sbmax_kv,         \
                                        nblk_cap, length, T, R, RPT, split_len, NS, G, off, kscale, vscale, nrb);

  if (d == 128 && stages == 3) { DISPATCH_COOP(128, 3); }
  else if (d == 128) { DISPATCH_COOP(128, 2); }
  else if (stages == 3) { DISPATCH_COOP(64, 3); }
  else { DISPATCH_COOP(64, 2); }
#undef DISPATCH_COOP
}

void partial_coop2_ext(torch::Tensor q, torch::Tensor kc, torch::Tensor kn, torch::Tensor vc, torch::Tensor vn,
                       c10::optional<torch::Tensor> anc_opt,
                       torch::Tensor pm, torch::Tensor pl, torch::Tensor po,
                       c10::optional<torch::Tensor> bmax_opt,
                       torch::Tensor length, int64_t T, int64_t R, int64_t RPT,
                       int64_t split_len, int64_t NS, int64_t G, double off, double kscale, double vscale,
                       int64_t nrb, int64_t stages) {
  const c10::cuda::CUDAGuard guard(q.device());
  const int d = q.size(2);
  TORCH_CHECK((d == 64 || d == 128) && (stages == 2 || stages == 3), "fast_read coop2: unsupported config");
  const bool has_tree = anc_opt.has_value();
  const bool has_harv = bmax_opt.has_value();
  const int64_t* anc_ptr = has_tree ? anc_opt.value().data_ptr<int64_t>() : nullptr;
  float* bmax_ptr = has_harv ? bmax_opt.value().data_ptr<float>() : nullptr;
  int64_t sbmax_t = has_harv ? bmax_opt.value().stride(0) : 0;
  int64_t sbmax_kv = has_harv ? bmax_opt.value().stride(1) : 0;
  int nblk_cap = has_harv ? static_cast<int>(bmax_opt.value().size(2)) : 0;

#define DISPATCH_COOP2(DD, SS)                                                                                        \
  if (!has_tree && !has_harv)                                                                                         \
    launch_coop2_one<DD, SS, false, false>(q, kc, kn, vc, vn, anc_ptr, pm, pl, po, bmax_ptr, sbmax_t, sbmax_kv,       \
                                           nblk_cap, length, T, R, RPT, split_len, NS, G, off, kscale, vscale, nrb);  \
  else if (!has_tree && has_harv)                                                                                     \
    launch_coop2_one<DD, SS, false, true>(q, kc, kn, vc, vn, anc_ptr, pm, pl, po, bmax_ptr, sbmax_t, sbmax_kv,        \
                                          nblk_cap, length, T, R, RPT, split_len, NS, G, off, kscale, vscale, nrb);   \
  else if (has_tree && !has_harv)                                                                                     \
    launch_coop2_one<DD, SS, true, false>(q, kc, kn, vc, vn, anc_ptr, pm, pl, po, bmax_ptr, sbmax_t, sbmax_kv,        \
                                          nblk_cap, length, T, R, RPT, split_len, NS, G, off, kscale, vscale, nrb);   \
  else                                                                                                                \
    launch_coop2_one<DD, SS, true, true>(q, kc, kn, vc, vn, anc_ptr, pm, pl, po, bmax_ptr, sbmax_t, sbmax_kv,         \
                                         nblk_cap, length, T, R, RPT, split_len, NS, G, off, kscale, vscale, nrb);

  if (d == 128 && stages == 3) { DISPATCH_COOP2(128, 3); }
  else if (d == 128) { DISPATCH_COOP2(128, 2); }
  else if (stages == 3) { DISPATCH_COOP2(64, 3); }
  else { DISPATCH_COOP2(64, 2); }
#undef DISPATCH_COOP2
}
"""

_CPP_SRC = """
#include <torch/extension.h>
void partial_ext(torch::Tensor q, torch::Tensor kc, torch::Tensor kn, torch::Tensor vc, torch::Tensor vn,
                 c10::optional<torch::Tensor> anc_opt,
                 torch::Tensor pm, torch::Tensor pl, torch::Tensor po,
                 c10::optional<torch::Tensor> bmax_opt,
                 torch::Tensor length, int64_t T, int64_t R, int64_t RPT,
                 int64_t split_len, int64_t NS, int64_t G, double off, double kscale, double vscale,
                 int64_t mt, int64_t um, int64_t nrb, int64_t stages);
void partial_coop_ext(torch::Tensor q, torch::Tensor kc, torch::Tensor kn, torch::Tensor vc, torch::Tensor vn,
                      c10::optional<torch::Tensor> anc_opt,
                      torch::Tensor pm, torch::Tensor pl, torch::Tensor po,
                      c10::optional<torch::Tensor> bmax_opt,
                      torch::Tensor length, int64_t T, int64_t R, int64_t RPT,
                      int64_t split_len, int64_t NS, int64_t G, double off, double kscale, double vscale,
                      int64_t nrb, int64_t stages);
void partial_coop2_ext(torch::Tensor q, torch::Tensor kc, torch::Tensor kn, torch::Tensor vc, torch::Tensor vn,
                       c10::optional<torch::Tensor> anc_opt,
                       torch::Tensor pm, torch::Tensor pl, torch::Tensor po,
                       c10::optional<torch::Tensor> bmax_opt,
                       torch::Tensor length, int64_t T, int64_t R, int64_t RPT,
                       int64_t split_len, int64_t NS, int64_t G, double off, double kscale, double vscale,
                       int64_t nrb, int64_t stages);
void prep_q(torch::Tensor q, torch::Tensor rq, torch::Tensor qh, int64_t G, int64_t use_kfold);
void merge_out(torch::Tensor pm, torch::Tensor pl, torch::Tensor po, torch::Tensor ru, torch::Tensor out,
               c10::optional<torch::Tensor> lse_opt, int64_t NS, int64_t G, int64_t RPT);
"""

_EXT = {}
_SMS = {}
_ROT = {}


def _ext(device):
    """Build (once per process; cached on disk by torch) the extension for this device's architecture."""
    cap = torch.cuda.get_device_capability(device)
    if cap not in _EXT:
        if cap < (8, 0):
            raise RuntimeError("fast_read needs sm_80+ (mma.sync m16n8k16, cp.async)")
        from torch.utils.cpp_extension import load_inline
        arch = f"{cap[0]}{cap[1]}"
        flags = ["-O3", "-std=c++17", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-fmad=false",
                 f"-DFR_MINB={MINB}", f"-DFR_KFOLD={KFOLD}",
                 "--ptxas-options=-v" if os.environ.get("FAST_READ_VERBOSE") else "-lineinfo"]
        _EXT[cap] = load_inline(name=f"bb_fast_read_v11b_sm{arch}_b{MINB}_k{KFOLD}", cpp_sources=_CPP_SRC,
                                cuda_sources=_CUDA_SRC,
                                functions=["partial_ext", "partial_coop_ext", "partial_coop2_ext", "prep_q", "merge_out"],
                                extra_cuda_cflags=flags, verbose=bool(os.environ.get("FAST_READ_VERBOSE")))
    return _EXT[cap]


def perms(d):
    """-> (qperm, operm) LongTensors [d]: the kernel's MMA k index s * 16 + kk of the query reads rotated dim
    qperm[s * 16 + kk]; its output column p holds rotated dim operm[p]."""
    bpt, bpv = d // 8, d // 16
    qperm = []
    for s in range(d // 16):
        i, pp = divmod(s, 2)
        for kk in range(16):
            hi, k2 = divmod(kk, 8)
            qq, e = divmod(k2, 2)
            qperm.append(bpt * qq + 4 * i + pp + 2 * e + hi * (d // 2))
    operm = []
    for p in range(d):
        j, cc = divmod(p, 8)
        operm.append((j % 2) * (d // 2) + cc * bpv + j // 2)
    return torch.tensor(qperm), torch.tensor(operm)


def coop_perms(d):
    """Involution permutation for read_kernel_coop's nibbles: [0,2,1,3, 4,6,5,7, ...]."""
    p = torch.tensor([(i & ~3) + ((i & 1) << 1) + ((i & 2) >> 1) for i in range(d)])
    return p, p


def _rot_mats(rot, d, coop=False):
    key = (rot.data_ptr(), str(rot.device), d, coop)
    if key not in _ROT:
        qp, op = coop_perms(d) if coop else perms(d)
        r = rot.float()
        _ROT[key] = (rot, r[:, qp.to(r.device)].contiguous(), r.T[op.to(r.device)].contiguous())
    return _ROT[key][1:]


def _dev(device):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _SMS:
        p = torch.cuda.get_device_properties(idx)
        smem = getattr(p, "shared_memory_per_multiprocessor", 0)
        _SMS[idx] = (p.multi_processor_count, 3 if smem >= 160 * 1024 else 2)
    return _SMS[idx]


def plan(cap, hk, device):
    sms, _ = _dev(device)
    splits = max(1, min(triton.cdiv(cap, 2 * BS), triton.cdiv(WAVE_PROGRAMS * sms, hk)))
    split_len = triton.cdiv(triton.cdiv(max(cap, 1), splits), BS) * BS
    return triton.cdiv(max(cap, 1), split_len), split_len


def _choose_mt_um(r, tile_mode):
    """Select (mt, um) m-tile layout for r = T * G query rows.
      'v8':      always mt=1 (or MT_MAX), um=1 (exact exp 25 v8 default).
      'um2':     um=1 for r<=16, (mt=1, um=2) for r>16 (shared K/V unpack across 32 rows; 2 blocks/SM).
      'mt2_um2': um=1 for r<=16, (mt=1, um=2) for 16<r<=32, (mt=2, um=2) for r>32 (single-pass 64 rows!).
    All configurations compute bit-identical per-row results!"""
    if tile_mode == "v8":
        return (1 if r <= 16 else MT_MAX), 1
    if tile_mode == "um2":
        return 1, (1 if r <= 16 else 2)
    if tile_mode == "mt2_um2":
        if r <= 16:
            return 1, 1
        if r <= 32:
            return 1, 2
        return 2, 2
    raise ValueError(f"unknown tile_mode: {tile_mode}")


def fast_causal_decode(q, kc, kn, vc, vn, codebook, rot, *, scale, length,
                       anc=None, harvest=False, blk_max=None, return_lse=False, tile_mode="auto"):
    """Row-invariant CUDA mma read of 4-bit TurboKV cache (drop-in for causal_kernel.causal_decode).

    Args:
      q: [T, H, d] (unrotated, post-RoPE; T <= 16).
      anc: optional [T] int64 tree ancestor bitmask (None = causal chain).
      harvest: if True, fills `blk_max` [T, Hkv, ceil(cap / 128)] FP32 with exact per-128-token-block max log2 logits.
      return_lse: if True, also returns `lse` [T, H] FP32 (log2 domain) for 1-vector residual tail computation.
      tile_mode: 'auto' (uses 'mt2_um2' for shared-unpack single-pass T<=16, or FAST_READ_TILE_MODE env),
                 'v8', 'um2', or 'mt2_um2'. All modes are bit-identical per row!
    """
    t, h, d = q.shape
    hk, cap, _ = kc.shape
    if kc.shape[-1] * 2 != d or h % hk or d not in (64, 128) or t > TPAD:
        raise ValueError("shape mismatch (head dim 64 / 128, at most 16 tokens)")
    if kc.stride(2) != 1 or vc.stride(2) != 1 or kn.stride(1) != 1 or vn.stride(1) != 1 or kc.stride(1) != d // 2 \
            or vc.stride(1) != d // 2 or length.dtype != torch.int64:
        raise ValueError("fast_read expects row-contiguous codes / norms and an int64 length")
    g = h // hk
    if g & (g - 1) or g > 16:
        raise ValueError(f"fast_read: query heads per KV head must be a power of 2 <= 16, got {g}")
    step, off = evenly_spaced(codebook)
    r = t * g
    if tile_mode == "auto":
        tile_mode = os.environ.get("FAST_READ_TILE_MODE", "v8")
    use_coop = tile_mode in ("coop", "coop2")
    rq, ru = _rot_mats(rot, d, coop=use_coop)
    if use_coop:
        nrb = triton.cdiv(r, 64)
        rpt = nrb * 64
    else:
        mt, um = _choose_mt_um(r, tile_mode)
        nrb = triton.cdiv(r, 16 * mt * um)
        rpt = nrb * 16 * mt * um
    ext = _ext(q.device)
    if q.stride(2) != 1:
        q = q.contiguous()
    qh = torch.empty(hk, rpt, d, device=q.device, dtype=torch.float16)
    ext.prep_q(q, rq, qh, g, 0 if use_coop else 1)
    ns, split_len = plan(cap, hk, q.device)
    pm = torch.empty(hk * ns * rpt, device=q.device, dtype=torch.float32)
    pl = torch.empty_like(pm)
    po = torch.empty(hk * ns * rpt, d, device=q.device, dtype=torch.float32)
    kscale = step * scale * 1.4426950408889634 / math.sqrt(d)
    vscale = step / math.sqrt(d)

    ret_bmax = False
    if harvest:
        nblk_cap = (cap + BS - 1) // BS
        if blk_max is None:
            blk_max = torch.full((t, hk, nblk_cap), -1.0e20, device=q.device, dtype=torch.float32)
            ret_bmax = True
        else:
            blk_max.fill_(-1.0e20)
        bmax_arg = blk_max
    else:
        bmax_arg = None

    anc_arg = anc.contiguous() if anc is not None else None
    if tile_mode == "coop2":
        ext.partial_coop2_ext(qh, kc, kn, vc, vn, anc_arg, pm, pl, po, bmax_arg, length,
                              t, r, rpt, split_len, ns, g, off, kscale, vscale, nrb, _dev(q.device)[1])
    elif tile_mode == "coop":
        ext.partial_coop_ext(qh, kc, kn, vc, vn, anc_arg, pm, pl, po, bmax_arg, length,
                             t, r, rpt, split_len, ns, g, off, kscale, vscale, nrb, _dev(q.device)[1])
    else:
        ext.partial_ext(qh, kc, kn, vc, vn, anc_arg, pm, pl, po, bmax_arg, length,
                        t, r, rpt, split_len, ns, g, off, kscale, vscale, mt, um, nrb, _dev(q.device)[1])

    out = torch.empty(t, h, d, device=q.device, dtype=q.dtype)
    lse = torch.empty(t, h, device=q.device, dtype=torch.float32) if return_lse else None
    ext.merge_out(pm, pl, po, ru, out, lse, ns, g, rpt)

    if return_lse and ret_bmax:
        return out, blk_max, lse
    if return_lse:
        return out, lse
    return (out, blk_max) if ret_bmax else out
