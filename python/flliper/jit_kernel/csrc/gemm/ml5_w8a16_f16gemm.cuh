// nemochonk-1222 (v100, prefill; the decision vi):
// MXFP8 weight rows (E4M3 codes [N, K] row-major, UE8M0 block scales in the 128x4 blocked layout) x BF16 activation rows for a PREFILL
// pass, the tensor cores adding in FP16 and the partial sums folded into FP32 every FOLD (<= 64) K values. The decode window never comes here
// (ml5_w8a16_mmv.cuh: FP32 sums).
//
// TWO WAYS to feed the tensor cores at twice the BF16 rate, both W8A16:
//   FOLD = 64 / 32 / 16  FP16 activations, FP16 sums folded into FP32 (below);
//   FOLD = 0 "halves"    every BF16 activation (8 significant bits) as the sum of two E4M3 numbers of 4 bits each, hi + lo, under a power of two a run of
//                        32 values; each half multiplied with the weights as stored by the block-scaled FP8 instruction, both into the same FP32
//                        sums: the products are exact, no activation is rounded to 8 bits, no partial sum overflows. EXACT for every value down to
//                        2^-13 of its run's largest; what is smaller is off by at most 2^-22 of that largest one (halves_kernel). The block-scaled FP8 instruction with FP32 sums runs at 2048
//                        FLOP / clock / SM on this card (bench window 2, 22.12.: 948 TFLOPS against 504 of the plain FP8 form), two of them a
//                        product: 1024, as FP16 with FP16 sums.
//
// WHY: the tensor cores of a GeForce 5090 add BF16 products in FP32 at 512 FLOP / clock / SM and FP16 products in FP16 at 1024 (NVIDIA RTX Blackwell
// whitepaper, appendix A; measured on this card 22.12.2026, karte/v100/mxfp8-bench/out_w16b_1222_072225). The weights are read as they are stored:
// no unpacked copy.
//
// NO PARTIAL SUM CAN OVERFLOW for finite activations: a row's power of two leaves |x| < 2, the matrix's largest block scale leaves |w| <= 448 (E4M3's
// largest), and FOLD <= 64 products of them stay below 64 * 2 * 448 = 57344 < 65504 in whatever order the hardware adds them (the PTX manual leaves
// order and rounding open). A block that meets a non-finite sum nevertheless (non-finite activations, a stale ``sref``) is computed AGAIN with FP32
// sums over the same operands and counted (``counts``): an overflow never reaches an output silently.
//
// FRAME, ADAPTED from NInfer src/ops/linear/kernels/fp8/fp8_a8_tma_mma.cuh (Apache-2.0) as Basalt v0.10.0 (a4cfc94) carries it
// (include/basalt/kernels/fp8_tma/{common,fp8_gemm}.cuh; THIRD_PARTY_LICENSES there): two stages of shared memory filled by one producer thread through
// tensor maps, their mbarriers, eight consumer warps, the BF16 output tile staged in shared memory. OURS: the operand formats (FP16 activations beside
// E4M3 weights), the block scales copied beside the weights, the FP16 partial sums and their fold, the second pass. Folding FP16 sums into FP32 is what
// Basalt does in src/models/deepseek41/kernels/prefill_attn.cu:72 ("2x-rate FP16-accumulate MMA ... flushed to FP32 per 32-dim pair").
//
// K PERMUTATION: ldmatrix gives lane (g, t) the codes 4 t .. 4 t + 3 of row g; they widen to the two FP16 pairs of one k16 step, fragment slots 2 t,
// 2 t + 1 (codes 4 t, 4 t + 1) and 2 t + 8, 2 t + 9 (codes 4 t + 2, 4 t + 3). The widening kernel stores the activations in that order (slot s of a run
// of 16 holds K value perm16(s)): both operands meet the same K.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ml5f16 {

struct alignas(64) TmaMap {  // a CUtensorMap's bytes at the 64-byte boundary the hardware needs (the type's own alignment is no kernel argument's)
  unsigned long long w[16];
};
static_assert(sizeof(TmaMap) == sizeof(CUtensorMap), "a map argument is the descriptor's size");
struct alignas(64) Maps {
  TmaMap x, w;
};

constexpr int BT = 128, BR = 128, BK = 128;                     // a block: activation rows, weight rows, K values a stage
constexpr int STAGES = 2, WT = 2, WR = 4, CONSUMERS = WT * WR;  // consumer warps: 64 activation rows x 32 weight rows each
constexpr int X_STAGE = 2 * BT * BK, W_STAGE = BR * BK, S_STAGE = 512;
constexpr int RING_BYTES = STAGES * (X_STAGE + W_STAGE + 2 * S_STAGE), SMEM_BYTES = RING_BYTES + 2 * STAGES * 8 + 8;  // S_STAGE: a tile's scale bytes
constexpr int WIDEN_THREADS = 256, HALVES_THREADS = 128;
static_assert(SMEM_BYTES <= 99 * 1024);

// ---------------------------------------------------------------------------------------------------------------------- device primitives (the frame's)
__device__ __forceinline__ unsigned saddr(const void* p) { return static_cast<unsigned>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" : : "r"(saddr(b)), "r"(n) : "memory");
}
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
__device__ __forceinline__ void bulk_1d(void* dst, const void* src, int bytes, uint64_t* b) {
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               : : "r"(saddr(dst)), "l"(src), "r"(bytes), "r"(saddr(b)) : "memory");
}
__device__ __forceinline__ void ldm_x2(uint32_t& r0, uint32_t& r1, unsigned a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void ldm_x4(uint32_t (&r)[4], unsigned a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
/// c += a b, FP16 operands, FP16 sums (two registers: rows g and g + 8, columns 2 t + {0, 1}).
__device__ __forceinline__ void mma_acc16(uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
      : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
/// The same product with FP32 sums (four registers, the same places).
__device__ __forceinline__ void mma_acc32(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
/// c += (a * 2^(sa - 127)) (b * 2^(sb - 127)) on mma.m16n8k32 with block scales: a, b E4M3; sa: byte ``j`` of the words of the lanes 4 g (row g) and 4 g + 1
/// (row g + 8); sb: byte ``j`` of the word of the lane 4 g (column g). PTX manual, "Block Scaling for mma.sync", scale_vec::1X. Needs sm_120a.
__device__ __forceinline__ void mma_mx(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb, int j) {
  asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "h"((unsigned short) j), "h"((unsigned short) 0), "r"(sb), "h"((unsigned short) j),
        "h"((unsigned short) 0));
}
__device__ __forceinline__ uint32_t f32x2_e4m3x2(float lo, float hi) {
  unsigned short r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint32_t e4m3x2_f16x2(uint32_t w) {
  uint32_t r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"((unsigned short) w));
  return r;
}
__device__ __forceinline__ uint32_t mul_f16x2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ float f16_f32(uint32_t h) {
  float f;
  asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"((unsigned short) h));
  return f;
}
__device__ __forceinline__ uint32_t f32x2_bf16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint32_t f32x2_f16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ bool nonfinite(float v) { return (__float_as_uint(v) & 0x7F800000u) == 0x7F800000u; }

/// 2^(s - sref) as an FP16 pair: exact down to FP16's subnormals (2^-24), 0 below; s > sref (a stale sref) up to 2^15, infinity above -- the
/// second pass and the count are behind it.
__device__ __forceinline__ uint32_t scale16(uint32_t s, uint32_t sref) {
  const int d = (int) sref - (int) s;
  const uint32_t h = d < -15 ? 0x7C00u : d <= 14 ? (uint32_t) (15 - d) << 10 : d <= 24 ? 1u << (24 - d) : 0u;
  return h * 0x10001u;
}
/// The place of a row's byte in a stage: the bulk copies' 128-byte swizzle (address bits 4 .. 6 xor the row's low bits).
__device__ __forceinline__ int swz(int row, int byte) { return row * 128 + (byte ^ ((row & 7) << 4)); }

/// The K value the slot s of a run of 16 holds.
__host__ __device__ constexpr int perm16(int s) { return s < 8 ? 2 * (s & 6) + (s & 1) : 2 * (s & 6) + 2 + (s & 1); }

// ------------------------------------------------------------------------------------------------------------------------------------ the widening
/// x16[t] = fp16(x[t] * 2^-e) in the permuted K order, back[t] = 2^e with 2^e <= max |x[t]| < 2^(e + 1): exact for every value whose BF16 digits reach
/// FP16's subnormal range (2^-17 of the row's largest and more); smaller ones round to 2^-25 of it at most. One block a row.
__global__ void __launch_bounds__(WIDEN_THREADS) widen_kernel(const uint32_t* __restrict__ x, int64_t ldx_words, int k, uint32_t* __restrict__ x16,
                                                            float* __restrict__ back) {
  __shared__ uint32_t wmax[WIDEN_THREADS / 32];
  __shared__ uint32_t emax;
  const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5, runs = k / 16;
  const uint32_t* row = x + (int64_t) blockIdx.x * ldx_words;
  uint32_t m = 0;
#pragma unroll 1
  for (int r = tid; r < runs; r += WIDEN_THREADS) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(row + 8 * r + 4 * i));
      const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) m = max(m, max(w[j] & 0x7FFFu, (w[j] >> 16) & 0x7FFFu));
    }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
  if (lane == 0) wmax[warp] = m;
  __syncthreads();
  if (tid == 0) {
#pragma unroll
    for (int w = 1; w < WIDEN_THREADS / 32; ++w) m = max(m, wmax[w]);
    const uint32_t e = m >> 7;                                  // BF16's exponent field of the row's largest magnitude
    emax = e == 0u || e == 255u ? 127u : e == 254u ? 253u : e;  // a zero (or subnormal) and a non-finite row keep 2^0: NaN and infinity pass through
    back[blockIdx.x] = __uint_as_float(emax << 23);
  }
  __syncthreads();
  const float s = __uint_as_float((254u - emax) << 23);
  uint32_t* out = x16 + (int64_t) blockIdx.x * (k / 2);
#pragma unroll 1
  for (int r = tid; r < runs; r += WIDEN_THREADS) {
    const uint4 p = __ldg(reinterpret_cast<const uint4*>(row + 8 * r)), q = __ldg(reinterpret_cast<const uint4*>(row + 8 * r + 4));
    const uint32_t w[8] = {p.x, p.y, p.z, p.w, q.x, q.y, q.z, q.w};
    uint32_t o[8];                                              // word i: slots 2 i, 2 i + 1 = the K values perm16(2 i), + 1 = word perm16(2 i) / 2
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t u = w[perm16(2 * i) / 2];
      o[i] = f32x2_f16x2(__uint_as_float(u << 16) * s, __uint_as_float(u & 0xFFFF0000u) * s);
    }
    *reinterpret_cast<uint4*>(out + 8 * r) = make_uint4(o[0], o[1], o[2], o[3]);
    *reinterpret_cast<uint4*>(out + 8 * r + 4) = make_uint4(o[4], o[5], o[6], o[7]);
  }
}

/// The halves of a row, run by run of 32 values: codes[t][0 .. k) = hi, codes[t][k .. 2 k) = lo (E4M3 in reading order), scales[tile of t][span][t % 128][j] = the
/// UE8M0 byte S of the span's run j:   x = (hi + lo / 16) * 2^(S - 127),   2^7 <= the run's largest |x| 2^(127 - S) < 2^8.
/// hi is the nearest E4M3 number (4 significant bits); the rest has at most 4 more and is E4M3 itself. EXACT for every value of at least 2^-6 in these units
/// (2^-13 .. 2^-14 of the run's largest); below, the rest is rounded to a multiple of 2^-13: off by 2^-14 at most, 2^-21 .. 2^-22 of the run's largest. A run
/// of zeros: codes 0. A run with a non-finite value: S = 255, UE8M0's NaN -- the row's outputs are NaN, as a BF16 GEMM's would be -- counted in counts[1].
__global__ void __launch_bounds__(HALVES_THREADS) halves_kernel(const uint32_t* __restrict__ x, int64_t ldx_words, int k, uint8_t* __restrict__ codes,
                                                             uint32_t* __restrict__ scales, uint32_t* counts) {
  const int t = (int) blockIdx.x, nspan = k / BK;
  const uint32_t* row = x + (int64_t) t * ldx_words;
  uint8_t* out = codes + (int64_t) t * (2 * k);
  uint32_t* sc = scales + (int64_t) (t / BT) * nspan * (S_STAGE / 4) + t % BT;
#pragma unroll 1
  for (int i = (int) threadIdx.x; i < nspan; i += HALVES_THREADS) {  // a thread takes a span: four runs
    uint32_t word = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t* p = row + 64 * i + 16 * j;
      const uint4 v[4] = {__ldg(reinterpret_cast<const uint4*>(p)), __ldg(reinterpret_cast<const uint4*>(p + 4)), __ldg(reinterpret_cast<const uint4*>(p + 8)),
                          __ldg(reinterpret_cast<const uint4*>(p + 12))};
      uint32_t w[16], m = 0;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        w[4 * q] = v[q].x;
        w[4 * q + 1] = v[q].y;
        w[4 * q + 2] = v[q].z;
        w[4 * q + 3] = v[q].w;
      }
#pragma unroll
      for (int q = 0; q < 16; ++q) m = max(m, max(w[q] & 0x7FFFu, (w[q] >> 16) & 0x7FFFu));
      const uint32_t e = m >> 7;                                 // BF16's exponent field of the run's largest magnitude
      const uint32_t emax = e == 0u ? 134u : e == 255u ? 254u : max(e, 11u);  // both scale bytes (S and S - 4) stay >= 0
      if (e == 255u) atomicAdd(counts + 1, 1u);
      word |= (e == 255u ? 255u : emax - 7u) << (8 * j);
      const float s = __uint_as_float((261u - emax) << 23);       // 2^(127 - S)
      uint32_t hi[8], lo[8];
#pragma unroll
      for (int q = 0; q < 16; ++q) {
        const float a = __uint_as_float(w[q] << 16) * s, b = __uint_as_float(w[q] & 0xFFFF0000u) * s;
        const uint32_t h = f32x2_e4m3x2(a, b), f = e4m3x2_f16x2(h);
        const uint32_t l = f32x2_e4m3x2((a - f16_f32(f)) * 16.0f, (b - f16_f32(f >> 16)) * 16.0f);
        hi[q >> 1] = q & 1 ? hi[q >> 1] | h << 16 : h;
        lo[q >> 1] = q & 1 ? lo[q >> 1] | l << 16 : l;
      }
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        *reinterpret_cast<uint4*>(out + 128 * i + 32 * j + 16 * q) = make_uint4(hi[4 * q], hi[4 * q + 1], hi[4 * q + 2], hi[4 * q + 3]);
        *reinterpret_cast<uint4*>(out + k + 128 * i + 32 * j + 16 * q) = make_uint4(lo[4 * q], lo[4 * q + 1], lo[4 * q + 2], lo[4 * q + 3]);
      }
    }
    sc[(int64_t) i * (S_STAGE / 4)] = word;
  }
}

// ------------------------------------------------------------------------------------------------------------------------------------- the product
/// Block = weight rows [128 r, + 128) x activation rows [128 t, + 128), all K: y[t][r] = bf16(sum_k x16[t][k] w'[r][k] * back[t] * wback), w' = the code's
/// value * 2^(its block's scale byte - sref), wback = 2^(sref - 127). ``counts``: [0] += 1 a block computed again with FP32 sums, [1] += 1 when that one's
/// sums are not finite either (then its activations are not).
/// ``back``: back[t] of widen_kernel. FOLD = 0 (the halves): x16 = the codes, ``back`` = the scale bytes of halves_kernel; the weights' block scales as stored;
/// y = bf16(sum), FP32 sums from the start, no second pass (sref, wback unused).
template <int FOLD>
__global__ void __launch_bounds__((CONSUMERS + 1) * 32, 1)
gemm_kernel(const __grid_constant__ Maps maps, const uint8_t* __restrict__ S, const float* __restrict__ back, uint32_t* __restrict__ y, uint32_t* counts,
            int tokens, int token_tiles, int nspan, int64_t ldy, uint32_t sref, float wback) {
  static_assert(FOLD == 0 || FOLD == 16 || FOLD == 32 || FOLD == 64);
  constexpr bool HALVES = FOLD == 0;
  constexpr int STEPS = HALVES ? 2 : FOLD / 16;                 // k16 steps a partial sum holds
  extern __shared__ __align__(128) unsigned char smem[];
  unsigned char* xs = smem;
  unsigned char* ws = xs + STAGES * X_STAGE;
  unsigned char* ss = ws + STAGES * W_STAGE;
  unsigned char* as = ss + STAGES * S_STAGE;                    // the halves: the activations' scale bytes [row][run]
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + RING_BYTES);
  uint64_t* empty = full + STAGES;
  volatile uint32_t* again = reinterpret_cast<volatile uint32_t*>(empty + STAGES);
  const int row_tile = (int) blockIdx.x / token_tiles, token_tile = (int) blockIdx.x - row_tile * token_tiles;
  const int row0 = row_tile * BR, tok0 = token_tile * BT;
  if (threadIdx.x == 0) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(full + s, 1);
      mbar_init(empty + s, CONSUMERS);
    }
    *again = 0u;
    asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
  }
  __syncthreads();
  if (threadIdx.x < 32) {  // the producer warp: its first thread moves the operands, once more when a block is computed again
    int kt = 0;
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
      if (threadIdx.x == 0) {
#pragma unroll 1
        for (int e = kt + nspan; kt < e; ++kt) {
          const int s = kt % STAGES, span = kt - pass * nspan;
          mbar_wait(empty + s, 1u ^ ((kt / STAGES) & 1u));
          mbar_expect(full + s, X_STAGE + W_STAGE + (HALVES ? 2 : 1) * S_STAGE);
          // the stage's two 128-byte halves: 64 FP16 values each, or 128 hi codes and 128 lo codes
          tma_2d(xs + s * X_STAGE, &maps.x, span * (HALVES ? 128 : 256), tok0, full + s);
          tma_2d(xs + s * X_STAGE + X_STAGE / 2, &maps.x, HALVES ? (nspan + span) * 128 : span * 256 + 128, tok0, full + s);
          tma_2d(ws + s * W_STAGE, &maps.w, span * 128, row0, full + s);
          bulk_1d(ss + s * S_STAGE, S + ((int64_t) row_tile * nspan + span) * S_STAGE, S_STAGE, full + s);
          if (HALVES)
            bulk_1d(as + s * S_STAGE, reinterpret_cast<const uint8_t*>(back) + ((int64_t) token_tile * nspan + span) * S_STAGE, S_STAGE, full + s);
        }
      }
      if (HALVES) break;
      if (pass == 0) {
        __syncthreads();  // behind the consumers' first pass
        if (*again == 0u) break;
      }
    }
    return;
  }
  const int tid = (int) threadIdx.x - 32, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wt = warp / WR, wr = warp % WR, lr = lane & 7, m0 = (lane >> 3) & 1, m1 = lane >> 4;
  float acc[4][4][4];
  auto pass = [&]<bool WIDE>(int k0) {
#pragma unroll
    for (int i = 0; i < 64; ++i) acc[i >> 4][(i >> 2) & 3][i & 3] = 0.0f;
#pragma unroll 1
    for (int kt = k0; kt < k0 + nspan; ++kt) {
      const int s = kt % STAGES;
      mbar_wait(full + s, (kt / STAGES) & 1u);
      const unsigned char* xst = xs + s * X_STAGE;
      const unsigned char* wst = ws + s * W_STAGE;
      const unsigned char* sst = ss + s * S_STAGE;
      uint32_t sc[4];
#pragma unroll
      for (int mr = 0; mr < 4; ++mr) {
        const int r = wr * 32 + mr * 8 + g;  // the row's four scale bytes of this span: [r % 32][r / 32][0 .. 3]
        sc[mr] = *reinterpret_cast<const uint32_t*>(sst + (r & 31) * 16 + (r >> 5) * 4);
      }
      uint32_t p16[4][4][2];
      uint32_t wf[4][2];
      if constexpr (HALVES) {
        uint32_t sa[4];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) sa[mt] = *reinterpret_cast<const uint32_t*>(as + s * S_STAGE + 4 * (wt * 64 + mt * 16 + g + 8 * (t & 1)));
#pragma unroll
        for (int j = 0; j < 4; ++j) {  // a run of 32 K values a step
          uint32_t hi[4][4], lo[4][4];
#pragma unroll
          for (int mt = 0; mt < 4; ++mt) {
            const int at = swz(wt * 64 + mt * 16 + m0 * 8 + lr, j * 32 + m1 * 16);
            ldm_x4(hi[mt], saddr(xst + at));
            ldm_x4(lo[mt], saddr(xst + X_STAGE / 2 + at));
          }
#pragma unroll
          for (int mr = 0; mr < 4; ++mr) ldm_x2(wf[mr][0], wf[mr][1], saddr(wst + swz(wr * 32 + mr * 8 + lr, j * 32 + m0 * 16)));
#pragma unroll
          for (int mr = 0; mr < 4; ++mr)
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
              mma_mx(acc[mt][mr], hi[mt], wf[mr][0], wf[mr][1], sa[mt], sc[mr], j);
              mma_mx(acc[mt][mr], lo[mt], wf[mr][0], wf[mr][1], sa[mt] - 0x04040404u, sc[mr], j);  // lo / 16
            }
        }
      }
#pragma unroll
      for (int j = 0; j < (HALVES ? 0 : 8); ++j) {
        if (!WIDE && j % STEPS == 0) {
#pragma unroll
          for (int i = 0; i < 16; ++i) p16[i >> 2][i & 3][0] = p16[i >> 2][i & 3][1] = 0u;
        }
        uint32_t a[4][4];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt)
          ldm_x4(a[mt], saddr(xst + (j >> 2) * (X_STAGE / 2) + swz(wt * 64 + mt * 16 + m0 * 8 + lr, (j & 3) * 32 + m1 * 16)));
        if ((j & 1) == 0) {
#pragma unroll
          for (int mr = 0; mr < 4; ++mr) ldm_x2(wf[mr][0], wf[mr][1], saddr(wst + swz(wr * 32 + mr * 8 + lr, j * 16 + m0 * 16)));
        }
#pragma unroll
        for (int mr = 0; mr < 4; ++mr) {
          const uint32_t w = wf[mr][j & 1], s2 = scale16((sc[mr] >> (8 * (j >> 1))) & 0xFFu, sref);
          const uint32_t b0 = mul_f16x2(e4m3x2_f16x2(w), s2), b1 = mul_f16x2(e4m3x2_f16x2(w >> 16), s2);
#pragma unroll
          for (int mt = 0; mt < 4; ++mt) {
            if constexpr (WIDE)
              mma_acc32(acc[mt][mr], a[mt], b0, b1);
            else
              mma_acc16(p16[mt][mr], a[mt], b0, b1);
          }
        }
        if (!WIDE && j % STEPS == STEPS - 1) {
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            float* c = acc[i >> 2][i & 3];
            const uint32_t *p = p16[i >> 2][i & 3];
            c[0] += f16_f32(p[0]);
            c[1] += f16_f32(p[0] >> 16);
            c[2] += f16_f32(p[1]);
            c[3] += f16_f32(p[1] >> 16);
          }
        }
      }
      asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
      __syncwarp();
      if (lane == 0) mbar_arrive(empty + s);
    }
  };
  auto bad = [&]() {
    bool b = false;
#pragma unroll
    for (int i = 0; i < 64; ++i) b |= nonfinite(acc[i >> 4][(i >> 2) & 3][i & 3]);
    return b;
  };
  pass.template operator()<false>(0);
  if (!HALVES && bad()) *again = 1u;  // a non-finite partial sum stays non-finite in the FP32 sum: the last value tells
  __syncthreads();
  if (!HALVES && *again != 0u) {
    pass.template operator()<true>(nspan);
    if (tid == 0) atomicAdd(counts, 1u);
    if (bad()) *again = 2u;
    __syncthreads();
    if (tid == 0 && *again == 2u) atomicAdd(counts + 1, 1u);
    __syncthreads();
  }
  // the tile's BF16 outputs through shared memory (rows of 128 + 8 values), then whole 16-byte vectors
  uint32_t* so = reinterpret_cast<uint32_t*>(smem);
  constexpr int LD = BR / 2 + 4;
#pragma unroll
  for (int mt = 0; mt < 4; ++mt) {
    const int t0 = wt * 64 + mt * 16 + g;
    const float f0 = HALVES ? 1.0f : (tok0 + t0 < tokens ? __ldg(back + tok0 + t0) : 0.0f) * wback;
    const float f1 = HALVES ? 1.0f : (tok0 + t0 + 8 < tokens ? __ldg(back + tok0 + t0 + 8) : 0.0f) * wback;
#pragma unroll
    for (int mr = 0; mr < 4; ++mr) {
      const int c = (wr * 32 + mr * 8 + 2 * t) / 2;
      so[t0 * LD + c] = f32x2_bf16x2(acc[mt][mr][0] * f0, acc[mt][mr][1] * f0);
      so[(t0 + 8) * LD + c] = f32x2_bf16x2(acc[mt][mr][2] * f1, acc[mt][mr][3] * f1);
    }
  }
  __syncthreads();
#pragma unroll 1
  for (int i = tid; i < BT * (BR / 8); i += CONSUMERS * 32) {
    const int tk = i / (BR / 8), v = i % (BR / 8);
    if (tok0 + tk < tokens)
      *reinterpret_cast<uint4*>(y + (((int64_t) (tok0 + tk) * ldy + row0) >> 1) + 4 * v) = *reinterpret_cast<const uint4*>(so + tk * LD + 4 * v);
  }
}

}  // namespace ml5f16

// ------------------------------------------------------------------------------------------------------------------------------------ the launcher
// The folds built; jit_kernel/ml5_w8a16_f16gemm.py's FOLDS names the same list (a test holds the two together).
// A launch with more than 48 KB of dynamic shared memory is refused ("invalid argument") unless the kernel's attribute asked for it before
// (cudaFuncAttributeMaxDynamicSharedMemorySize; bench window 2, 22.12.): the attribute is set per launch, a host-side flag of the kernel.
#define ML5_F16_FOLDS ML5_F16(64) ML5_F16(32) ML5_F16(16) ML5_F16(0)

namespace {

uint8_t* ml5_f16_at(tvm::ffi::TensorView t) {  // the view's first element (a DLPack view may carry its offset in byte_offset)
  return static_cast<uint8_t*>(t.data_ptr()) + t.byte_offset();
}

using Ml5EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*, const cuuint32_t*,
                                 const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
Ml5EncodeFn ml5_f16_encode() {
  static const Ml5EncodeFn f = [] {
    void* fp = nullptr;
    cudaDriverEntryPointQueryResult q{};
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &q) != cudaSuccess || q != cudaDriverEntryPointSuccess) {
      cudaGetLastError();
      return (Ml5EncodeFn) nullptr;
    }
    return reinterpret_cast<Ml5EncodeFn>(fp);
  }();
  return f;
}

/// ``rows`` rows of ``bytes`` bytes back to back, boxes of 128 rows x 128 bytes, the 128-byte swizzle, zeros past the last row.
ml5f16::TmaMap ml5_f16_map(const void* p, int64_t rows, int64_t bytes) {
  using namespace host;
  CUtensorMap m{};
  const cuuint64_t dims[2] = {(cuuint64_t) bytes, (cuuint64_t) rows}, strides[1] = {(cuuint64_t) bytes};
  const cuuint32_t box[2] = {128, 128}, steps[2] = {1, 1};
  const Ml5EncodeFn f = ml5_f16_encode();
  RuntimeCheck(f != nullptr, "ml5_w8a16_f16gemm: the driver has no cuTensorMapEncodeTiled");
  RuntimeCheck(f(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(p), dims, strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                 CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS, "ml5_w8a16_f16gemm: cuTensorMapEncodeTiled failed");
  ml5f16::TmaMap r;
  std::memcpy(&r, &m, sizeof m);
  return r;
}

/// y [M, N] BF16 = x [M, K] BF16 x W^T, W the MXFP8 weight (codes uint8 [N, K] without gaps, sw its blocked scale bytes, sref the largest of them), in
/// launches of ``chunk`` rows: each prepares its rows in ``scratch`` (chunk * (2 K + 4) bytes; the halves: chunk * (2 K + K / 32)), then multiplies. ``fold``:
/// 64 / 32 / 16, or 0 = the halves. ``counts``: two uint32 (gemm_kernel).
void ml5_w8a16_f16gemm(tvm::ffi::TensorView codes, tvm::ffi::TensorView sw, tvm::ffi::TensorView x, tvm::ffi::TensorView y, tvm::ffi::TensorView scratch,
                       tvm::ffi::TensorView counts, int64_t sref, int64_t fold, int64_t chunk) {
  using namespace host;
  using namespace ml5f16;
  const int64_t n = codes.size(0), k = codes.size(1), m = x.size(0);
  RuntimeCheck(codes.device().device_type == kDLCUDA && codes.ndim() == 2 && codes.dtype().bits == 8 && codes.is_contiguous(), "codes: 8-bit CUDA rows without gaps");
  RuntimeCheck(n % BR == 0 && k % BK == 0 && sw.dtype().bits == 8 && sw.is_contiguous() && sw.size(0) >= n * (k / 32),
               "codes: N and K multiples of 128; sw: their 128x4 blocked scale bytes");
  RuntimeCheck(x.dtype().code == kDLBfloat && x.dtype().bits == 16 && x.ndim() == 2 && x.size(1) == k && x.stride(1) == 1 && m >= 1, "x: BF16 [M, K], unit column stride");
  RuntimeCheck(y.dtype().code == kDLBfloat && y.dtype().bits == 16 && y.ndim() == 2 && y.size(0) == m && y.size(1) == n && y.stride(1) == 1,
               "y: BF16 [M, N], unit column stride");
  RuntimeCheck(sref >= 0 && sref <= 254 && counts.dtype().bits == 32 && counts.is_contiguous() && counts.size(0) >= 2, "sref: a scale byte; counts: two 32-bit integers");
  const int64_t have = scratch.size(0) * scratch.dtype().bits / 8;
  RuntimeCheck(chunk > 0 && chunk % BT == 0 && scratch.ndim() == 1 && scratch.is_contiguous() && chunk * (2 * k + (fold == 0 ? k / 32 : 4)) <= have, "chunk: whole tiles of 128 rows the scratch holds");
  uint8_t *pw = ml5_f16_at(codes), *ps = ml5_f16_at(sw), *px = ml5_f16_at(x), *py = ml5_f16_at(y), *pb = ml5_f16_at(scratch);
  RuntimeCheck(((reinterpret_cast<uintptr_t>(pw) | reinterpret_cast<uintptr_t>(ps) | reinterpret_cast<uintptr_t>(px) | (uintptr_t) (2 * x.stride(0)) |
                 reinterpret_cast<uintptr_t>(py) | (uintptr_t) (2 * y.stride(0)) | reinterpret_cast<uintptr_t>(pb)) & 15) == 0, "rows aligned to 16 bytes");
  const cudaStream_t st = LaunchKernel::resolve_device(y.device());
  float* back = reinterpret_cast<float*>(pb + chunk * 2 * k);
  Maps maps;
  maps.w = ml5_f16_map(pw, n, k);
  const float wback = fold == 0 ? 1.0f : std::ldexp(1.0f, (int) sref - 127);
  for (int64_t t = 0; t < m; t += chunk) {
    const int c = (int) (m - t < chunk ? m - t : chunk), tt = (c + BT - 1) / BT;
    const uint32_t* xx = reinterpret_cast<const uint32_t*>(px + 2 * t * x.stride(0));
    if (fold == 0)
      halves_kernel<<<(unsigned) c, HALVES_THREADS, 0, st>>>(xx, x.stride(0) / 2, (int) k, pb, reinterpret_cast<uint32_t*>(back), reinterpret_cast<uint32_t*>(ml5_f16_at(counts)));
    else
      widen_kernel<<<(unsigned) c, WIDEN_THREADS, 0, st>>>(xx, x.stride(0) / 2, (int) k, reinterpret_cast<uint32_t*>(pb), back);
    RuntimeDeviceCheck(cudaGetLastError());
    maps.x = ml5_f16_map(pb, c, 2 * k);
    const dim3 grid((unsigned) (n / BR * tt)), block((CONSUMERS + 1) * 32);
    uint32_t* yy = reinterpret_cast<uint32_t*>(py + 2 * t * y.stride(0));
    bool built = false;
#define ML5_F16(F)                                                                                                                                       \
  if (fold == F) {                                                                                                                                       \
    RuntimeDeviceCheck(cudaFuncSetAttribute(gemm_kernel<F>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));                                    \
    gemm_kernel<F><<<grid, block, SMEM_BYTES, st>>>(maps, ps, back, yy, reinterpret_cast<uint32_t*>(ml5_f16_at(counts)), c, tt, (int) (k / BK),            \
                                                    (int64_t) y.stride(0), (uint32_t) sref, wback);                                                      \
    built = true;                                                                                                                                        \
  }
    ML5_F16_FOLDS
#undef ML5_F16
    RuntimeCheck(built, "ml5_w8a16_f16gemm: this fold is not built");
    RuntimeDeviceCheck(cudaGetLastError());
  }
}

}  // namespace
