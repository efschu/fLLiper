// jit_kernel/csrc/gemm/bf16_f16gemm.cuh -- qwen-uebertrag-1223 (FORMHP-DENSE-H): a PROMPT pass's dense products, BF16 rows [M, K] x BF16 weight rows [N, K], W16A16, with the tensor cores adding in
// FP16 and the partial sums folded into FP32 every FOLD values of K.
//
// WHY: a GeForce 5090 adds BF16 products in FP32 at 512 FLOP / clock / SM and FP16 products in FP16 at 1024 (NVIDIA RTX Blackwell whitepaper, appendix A). cuBLAS reaches the first figure on the
// mixers' and the attention's projections (~205 TFLOPS at the 400 W the card may take), they are ~370 ms of its ~850 a pass of 14 336 rows (run 11, 23.12.2026): nothing is left there but the kind of
// sum. At 400 W the clock falls with every FLOP, so the gain is a few per cent, not two times (v100's bench of the 95B's projections, 22.12.: 4 - 5 %): the boot times both and takes the faster.
//
// WHAT KEEPS FP16 HONEST. A row's power of two leaves |x| < 2, exact for every value of at least 2^-17 of the row's largest (smaller: off by 2^-25 of it at most). A weight is used as it is, exact from
// 2^-14 on (smaller: off by 2^-25). FOLD products stay below FOLD * 2 * max |w|, which the launcher holds under FP16's 65504 with the matrix's own largest value (``wmax``): no partial sum overflows,
// whatever the order the hardware adds in. What is new is the rounding of FOLD / 16 additions a partial sum.
//
// FRAME: ml5_w8a16_f16gemm.cuh (v100, 22.12.2026), itself ADAPTED from NInfer src/ops/linear/kernels/fp8/fp8_a8_tma_mma.cuh (Apache-2.0) as Basalt v0.10.0 (a4cfc94) carries it: shared memory filled by
// one producer thread through tensor maps, their mbarriers, eight consumer warps. OURS here: BF16 weights turned into FP16 behind their load, three stages of 64 values of K, and blocks that STAY -- as
// many as the card has SMs, each with its even share of the (128 rows x 128 weight rows) tiles; the producer runs ahead into the next tile, so no tile waits for its first bytes.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace bfh {

struct alignas(64) TmaMap {  // a CUtensorMap's bytes at the 64-byte boundary the hardware needs
  unsigned long long w[16];
};
static_assert(sizeof(TmaMap) == sizeof(CUtensorMap), "a map argument is the descriptor's size");
struct alignas(64) Maps {
  TmaMap x, w;
};

constexpr int BT = 128, BR = 128, KS = 64;                      // a tile: activation rows, weight rows; values of K a stage
constexpr int STAGES = 3, WT = 2, WR = 4, CONSUMERS = WT * WR;  // consumer warps: 64 activation rows x 32 weight rows each
constexpr int STAGE = 128 * 128, RING = 2 * STAGES * STAGE, SMEM = RING + 2 * STAGES * 8;
constexpr int THREADS = 32 * (CONSUMERS + 1), WIDEN = 256;
static_assert(SMEM <= 99 * 1024);

__device__ __forceinline__ unsigned saddr(const void* p) { return static_cast<unsigned>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" : : "r"(saddr(b)), "r"(n) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t phase) {
  asm volatile(
      "{\n.reg .pred done;\nwait_loop_%=: \nmbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n@done bra wait_done_%=;\n"
      "bra wait_loop_%=;\nwait_done_%=: \n}\n"
      : : "r"(saddr(b)), "r"(phase), "r"(0x989680u) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" : : "r"(saddr(b)) : "memory"); }
__device__ __forceinline__ void mbar_expect(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" : : "r"(saddr(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void tma_2d(void* dst, const TmaMap* map, int c0, int c1, uint64_t* b) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               : : "r"(saddr(dst)), "l"(map), "r"(c0), "r"(c1), "r"(saddr(b)) : "memory");
}
__device__ __forceinline__ void ldm_x4(uint32_t (&r)[4], unsigned a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
/// c += a b, 16 x 8 x 16, FP16 operands, FP16 sums: lane (g, q) holds in c[0] the row g, in c[1] g + 8: columns 2 q (low half), + 1.
__device__ __forceinline__ void mma(uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
               : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float h_f(uint32_t h) {
  float f;
  asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"((unsigned short) h));
  return f;
}
__device__ __forceinline__ uint32_t hf2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint32_t bf2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float lo_f(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float hi_f(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
/// The place of a row's byte in a stage: the bulk copies' 128-byte swizzle (address bits 4 .. 6 xor the row's low bits).
__device__ __forceinline__ int swz(int row, int byte) { return row * 128 + (byte ^ ((row & 7) << 4)); }

/// xh[t] = fp16(x[t] 2^-e), back[t] = 2^e with 2^e <= max |x[t]| < 2^(e + 1). One block a row.
__global__ void __launch_bounds__(WIDEN) widen_kernel(const uint32_t* __restrict__ x, int64_t ldx_words, int k, uint32_t* __restrict__ xh, float* __restrict__ back) {
  __shared__ uint32_t wmax[WIDEN / 32], emax;
  const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5, chunks = k / 8;
  const uint4* const row = reinterpret_cast<const uint4*>(x + (int64_t) blockIdx.x * ldx_words);
  uint32_t m = 0;
#pragma unroll 1
  for (int r = tid; r < chunks; r += WIDEN) {
    const uint4 v = row[r];
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) m = max(m, max(w[j] & 0x7FFFu, (w[j] >> 16) & 0x7FFFu));
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
  if (lane == 0) wmax[warp] = m;
  __syncthreads();
  if (tid == 0) {
#pragma unroll
    for (int w = 1; w < WIDEN / 32; ++w) m = max(m, wmax[w]);
    const uint32_t e = m >> 7;                                   // BF16's exponent field of the row's largest magnitude
    emax = e == 0u || e == 255u ? 127u : e == 254u ? 253u : e;   // a zero (or subnormal) and a non-finite row keep 2^0: NaN and infinity pass through
    back[blockIdx.x] = __uint_as_float(emax << 23);
  }
  __syncthreads();
  const float s = __uint_as_float((254u - emax) << 23);
  uint4* const out = reinterpret_cast<uint4*>(xh + (int64_t) blockIdx.x * (k / 2));
#pragma unroll 1
  for (int r = tid; r < chunks; r += WIDEN) {
    const uint4 v = row[r];
    out[r] = make_uint4(hf2(lo_f(v.x) * s, hi_f(v.x) * s), hf2(lo_f(v.y) * s, hi_f(v.y) * s), hf2(lo_f(v.z) * s, hi_f(v.z) * s), hf2(lo_f(v.w) * s, hi_f(v.w) * s));
  }
}

/// y[t][r] = bf16(back[t] sum_k xh[t][k] w[r][k]) for the tiles ``blockIdx.x``'s share holds: tile j = weight rows 128 (j % row_tiles) .., activation rows 128 (j / row_tiles) ..
template <int FOLD>
__global__ void __launch_bounds__(THREADS, 1) gemm_kernel(const __grid_constant__ Maps maps, const float* __restrict__ back, uint32_t* __restrict__ y, int tokens, int row_tiles, int nspan,
                                                       int64_t ldy, int blocks) {
  static_assert(FOLD == 64 || FOLD == 128 || FOLD == 256);
  constexpr int SPANS = FOLD / KS;                              // stages a partial sum holds
  extern __shared__ __align__(128) unsigned char smem[];
  unsigned char* const xs = smem;
  unsigned char* const ws = xs + STAGES * STAGE;
  uint64_t* const full = reinterpret_cast<uint64_t*>(smem + RING);
  uint64_t* const empty = full + STAGES;
  const int64_t tiles = (int64_t) ((tokens + BT - 1) / BT) * row_tiles;
  const int from = (int) (tiles * blockIdx.x / blocks), to = (int) (tiles * (blockIdx.x + 1) / blocks);
  if (threadIdx.x == 0) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(full + s, 1);
      mbar_init(empty + s, CONSUMERS);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
  }
  __syncthreads();
  if (threadIdx.x < 32) {                                       // the producer warp: its first thread moves the operands
    if (threadIdx.x == 0) {
      int n = 0;
#pragma unroll 1
      for (int j = from; j < to; ++j)
#pragma unroll 1
        for (int span = 0; span < nspan; ++span, ++n) {
          const int s = n % STAGES;
          mbar_wait(empty + s, 1u ^ ((n / STAGES) & 1u));
          mbar_expect(full + s, 2 * STAGE);
          tma_2d(xs + s * STAGE, &maps.x, span * 128, j / row_tiles * BT, full + s);
          tma_2d(ws + s * STAGE, &maps.w, span * 128, j % row_tiles * BR, full + s);
        }
    }
    return;
  }
  const int tid = (int) threadIdx.x - 32, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const int wt = warp / WR, wr = warp % WR, l16 = lane & 15, half = lane >> 4, l8 = (lane & 7) + ((lane >> 4) << 3), b_half = (lane >> 3) & 1;
  int n = 0;
#pragma unroll 1
  for (int j = from; j < to; ++j) {
    float acc[4][4][4];
    uint32_t part[4][4][2];
#pragma unroll
    for (int i = 0; i < 64; ++i) acc[i >> 4][(i >> 2) & 3][i & 3] = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) part[i >> 3][(i >> 1) & 3][i & 1] = 0u;
#pragma unroll 1
    for (int span = 0; span < nspan; ++span, ++n) {
      const int s = n % STAGES;
      mbar_wait(full + s, (n / STAGES) & 1u);
      const unsigned char* const xst = xs + s * STAGE;
      const unsigned char* const wst = ws + s * STAGE;
#pragma unroll
      for (int kk = 0; kk < KS / 16; ++kk) {
        uint32_t a[4][4], b[2][4];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) ldm_x4(a[mt], saddr(xst + swz(wt * 64 + mt * 16 + l16, kk * 32 + half * 16)));
#pragma unroll
        for (int i = 0; i < 2; ++i) {                           // two tiles of 8 weight rows a load
          ldm_x4(b[i], saddr(wst + swz(wr * 32 + i * 16 + l8, kk * 32 + b_half * 16)));
#pragma unroll
          for (int e = 0; e < 4; ++e) b[i][e] = hf2(lo_f(b[i][e]), hi_f(b[i][e]));
        }
#pragma unroll
        for (int mr = 0; mr < 4; ++mr)
#pragma unroll
          for (int mt = 0; mt < 4; ++mt) mma(part[mt][mr], a[mt], b[mr >> 1][2 * (mr & 1)], b[mr >> 1][2 * (mr & 1) + 1]);
      }
      asm volatile("fence.proxy.async.shared::cta;" : : : "memory");   // these reads before the bulk copies that write here next
      __syncwarp();
      if (lane == 0) mbar_arrive(empty + s);
      if (span % SPANS == SPANS - 1 || span == nspan - 1) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          float* const c = acc[i >> 2][i & 3];
          uint32_t* const p = part[i >> 2][i & 3];
          c[0] += h_f(p[0]), c[1] += h_f(p[0] >> 16), c[2] += h_f(p[1]), c[3] += h_f(p[1] >> 16);
          p[0] = p[1] = 0u;
        }
      }
    }
    const int tok0 = j / row_tiles * BT, row0 = j % row_tiles * BR;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int t = tok0 + wt * 64 + mt * 16 + g + 8 * h;
        if (t >= tokens) continue;
        const float f = back[t];
        uint32_t* const o = y + ((t * ldy + row0 + wr * 32) >> 1) + q;
#pragma unroll
        for (int mr = 0; mr < 4; ++mr) o[4 * mr] = bf2(acc[mt][mr][2 * h] * f, acc[mt][mr][2 * h + 1] * f);
      }
  }
}

}  // namespace bfh

namespace {

uint8_t* bfh_at(tvm::ffi::TensorView t) { return static_cast<uint8_t*>(t.data_ptr()) + t.byte_offset(); }   // a DLPack view may carry its offset in byte_offset

using BfhEncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                 CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
BfhEncodeFn bfh_encode() {
  static const BfhEncodeFn f = [] {
    void* fp = nullptr;
    cudaDriverEntryPointQueryResult q{};
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &q) != cudaSuccess || q != cudaDriverEntryPointSuccess) {
      cudaGetLastError();
      return (BfhEncodeFn) nullptr;
    }
    return reinterpret_cast<BfhEncodeFn>(fp);
  }();
  return f;
}

/// ``rows`` rows of ``bytes`` bytes back to back, boxes of 128 rows x 128 bytes, the 128-byte swizzle, zeros past the last row.
bfh::TmaMap bfh_map(const void* p, int64_t rows, int64_t bytes) {
  using namespace host;
  CUtensorMap m{};
  const cuuint64_t dims[2] = {(cuuint64_t) bytes, (cuuint64_t) rows}, strides[1] = {(cuuint64_t) bytes};
  const cuuint32_t box[2] = {128, 128}, steps[2] = {1, 1};
  const BfhEncodeFn f = bfh_encode();
  RuntimeCheck(f != nullptr, "bf16_f16gemm: the driver has no cuTensorMapEncodeTiled");
  RuntimeCheck(f(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(p), dims, strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                 CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS, "bf16_f16gemm: cuTensorMapEncodeTiled failed");
  bfh::TmaMap r;
  std::memcpy(&r, &m, sizeof m);
  return r;
}

/// y [M, N] BF16 = x [M, K] BF16 x W^T, w [N, K] BF16 without gaps, wmax its largest magnitude; scratch: M * (2 K + 4) bytes on the card (the rows as FP16, their scales). ``sms``: the card's SMs.
void bf16_f16gemm(tvm::ffi::TensorView w, tvm::ffi::TensorView x, tvm::ffi::TensorView y, tvm::ffi::TensorView scratch, double wmax, int64_t fold, int64_t sms) {
  using namespace host;
  using namespace bfh;
  const int64_t n = w.size(0), k = w.size(1), m = x.size(0);
  RuntimeCheck(w.device().device_type == kDLCUDA && w.ndim() == 2 && w.dtype().code == kDLBfloat && w.dtype().bits == 16 && w.is_contiguous() && n % BR == 0 && k % KS == 0,
               "w: BF16 CUDA rows without gaps, N a multiple of 128, K of 64");
  RuntimeCheck(x.dtype().code == kDLBfloat && x.dtype().bits == 16 && x.ndim() == 2 && x.size(1) == k && x.stride(1) == 1 && m >= 1, "x: BF16 [M, K], unit column stride");
  RuntimeCheck(y.dtype().code == kDLBfloat && y.dtype().bits == 16 && y.ndim() == 2 && y.size(0) == m && y.size(1) == n && y.stride(1) == 1, "y: BF16 [M, N], unit column stride");
  RuntimeCheck(scratch.ndim() == 1 && scratch.is_contiguous() && scratch.size(0) * scratch.dtype().bits / 8 >= m * (2 * k + 4), "scratch: M (2 K + 4) bytes");
  RuntimeCheck((fold == 64 || fold == 128 || fold == 256) && wmax >= 0.0 && (double) fold * 2.0 * wmax < 65504.0 && sms > 0, "a partial sum could leave FP16's range");
  uint8_t *pw = bfh_at(w), *px = bfh_at(x), *py = bfh_at(y), *ps = bfh_at(scratch);
  RuntimeCheck(((reinterpret_cast<uintptr_t>(pw) | reinterpret_cast<uintptr_t>(px) | (uintptr_t) (2 * x.stride(0)) | reinterpret_cast<uintptr_t>(py) | (uintptr_t) (2 * y.stride(0)) |
                 reinterpret_cast<uintptr_t>(ps)) & 15) == 0, "rows aligned to 16 bytes");
  const cudaStream_t st = LaunchKernel::resolve_device(y.device());
  float* const back = reinterpret_cast<float*>(ps + m * 2 * k);
  widen_kernel<<<(unsigned) m, WIDEN, 0, st>>>(reinterpret_cast<const uint32_t*>(px), x.stride(0) / 2, (int) k, reinterpret_cast<uint32_t*>(ps), back);
  RuntimeDeviceCheck(cudaGetLastError());
  Maps maps;
  maps.x = bfh_map(ps, m, 2 * k), maps.w = bfh_map(pw, n, 2 * k);
  const int64_t row_tiles = n / BR, tiles = (m + BT - 1) / BT * row_tiles;
  const unsigned blocks = (unsigned) std::min<int64_t>(sms, tiles);
#define BFH_RUN(F)                                                                                                                                                    \
  if (fold == F) {                                                                                                                                                    \
    RuntimeDeviceCheck(cudaFuncSetAttribute(gemm_kernel<F>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));                                                       \
    gemm_kernel<F><<<blocks, THREADS, SMEM, st>>>(maps, back, reinterpret_cast<uint32_t*>(py), (int) m, (int) row_tiles, (int) (k / KS), (int64_t) y.stride(0), (int) blocks); \
  }
  BFH_RUN(64)
  BFH_RUN(128)
  BFH_RUN(256)
#undef BFH_RUN
  RuntimeDeviceCheck(cudaGetLastError());
}

}  // namespace
