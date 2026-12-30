// Mistral Large 5's routed experts of a
// prefill pass -- W2 act(W1 x) for many rows and many experts -- with W4A16 on the block-scaled FP8 instruction: every BF16 activation as the sum of TWO E4M3 numbers under a power of two a
// run of 32 values (hi + lo / 16, exact down to 2^-13 of the run's largest; the rule and its proof: ml5_w8a16_f16gemm.cuh, halves_kernel), both multiplied with the 4-bit weights as they are.
// Beside the tree's Marlin kernel (marlin_moe/), never instead of it: same operands, same meaning, and the boot measures which of the two a pass width takes (srt/layers/moe/ml5_experts_way.py).
//
// WHY: a GeForce adds BF16 products in FP32 at 512 FLOP / clock / SM, the block-scaled FP8 instruction at 2048 (karte/v100/mxfp8-bench/out_w16d_1222_081622: 252 and 948 TFLOPS); two halves
// make 1024. The price is power: at the 400 W the card is set to, a first form with 8-bit weights drew 359 W at 1425 MHz where Marlin draws 222 W at 2400 (card probe). Hence
// here: the weights are read with 4 bits (Marlin's own packed layout, no second copy), the operand is E2M1 itself, and rows that only pad an expert's last tile are not multiplied.
//
// THE WEIGHTS, as gptq_marlin_repack.cuh writes them for 4 bits: [K / 16][N / 64][32 threads][4 sub-tiles of 16 columns] uint32. The word of thread th (g = th / 4, t = th % 4) and
// sub-tile s holds, nibble 0 .. 7, the values (column 16 s + g: K = 2t, 2t + 8), (column + 8: the same two), (column: K = 2t + 1, 2t + 9), (column + 8: the same two) -- a run of 16 K values.
// Two such words (two runs of 16) are the B fragment of one m16n8k32 step when the ACTIVATIONS lie in the same K order: slot 4t + u of a run of 16 holds K = 2t + {0, 8, 1, 9}[u]. An
// E2M1 operand sits in the middle four bits of its byte (PTX ISA 9.5, mma, .kind::mxf8f6f4): nibble << 2, nothing is decoded.
// THE SCALES (E8M0 bytes): [K / 32][N], the columns of every 64 in the order p = 8 (c % 8) + c / 8, bytes 1 and 2 of every four exchanged (marlin_permute_scales, mxfp4_marlin_process_scales):
// the four bytes at 8 g + 4 h are the columns g + 8 (4 h + {0, 2, 1, 3}).
//
// THE FRAME (two stages of shared memory filled by one producer thread through tensor maps and bulk copies, their mbarriers, eight consumer warps) is ml5_w8a16_f16gemm.cuh's, ADAPTED from
// NInfer src/ops/linear/kernels/fp8/fp8_a8_tma_mma.cuh (Apache-2.0) as Basalt v0.10.0 (a4cfc94) carries it. The interface (sorted_token_ids, expert_ids, num_tokens_post_padded) is Marlin
// MoE's (vLLM, Apache-2.0); the activation is marlin_template.h's marlin_act_clamped_relu2, op for op.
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

namespace ml5xh {

struct alignas(64) TmaMap {
  unsigned long long w[16];
};
static_assert(sizeof(TmaMap) == sizeof(CUtensorMap), "a map argument is the descriptor's size");

constexpr int BT = 64, BC = 256, BK = 128;               // a tile: activation rows (Marlin's block size of a wide pass), output columns, K values a stage
constexpr int STAGES = 2, CONSUMERS = BC / 32;           // consumer warps: all 64 rows x 32 columns each
constexpr int X_STAGE = 2 * BT * BK;                     // hi and lo codes
constexpr int W_STAGE = BC * BK / 2;                     // 4 bits a weight
constexpr int S_STAGE = BC * BK / 32, A_STAGE = BT * 4;  // scale bytes: a column and run of 32; an activation row and run of 32
constexpr int OUT_BYTES = BT * BC * 2;
constexpr int RING_BYTES = STAGES * (X_STAGE + W_STAGE + S_STAGE + A_STAGE);
constexpr int SMEM_BYTES = RING_BYTES + OUT_BYTES + 2 * STAGES * 8;
constexpr int ROW_THREADS = 128;
static_assert(SMEM_BYTES <= 99 * 1024);

/// Bytes a row of ``k`` activations takes: its codes (hi, lo) and one scale byte a run of 32.
__host__ __device__ constexpr int64_t code_bytes(int k) { return 2 * (int64_t) k; }
__host__ __device__ constexpr int64_t scale_bytes(int k) { return k / 32; }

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
/// The consumer warps alone (the producer warp is behind, still copying): barrier 1 of the block.
__device__ __forceinline__ void sync_consumers() { asm volatile("bar.sync 1, %0;" : : "n"(CONSUMERS * 32) : "memory"); }
__device__ __forceinline__ void ldm_x4(uint32_t (&r)[4], unsigned a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
/// c += (a 2^(sa - 127)) (b 2^(sb - 127)), a E4M3, b E2M1: mma.m16n8k32 with block scales (PTX ISA, "Block Scaling for mma.sync", scale_vec::1X; sm_120a). sa: byte ``run`` of the words of
/// the lanes 4 g (row g) and 4 g + 1 (row g + 8); sb: byte ``col`` of the word of the lane 4 g (column g).
__device__ __forceinline__ void mma_84(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb, int run, int col) {
  asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "h"((unsigned short) run), "h"((unsigned short) 0), "r"(sb), "h"((unsigned short) col),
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
__device__ __forceinline__ float bf16_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
/// The place of a row's byte in a stage of the tensor maps: their 128-byte swizzle.
__device__ __forceinline__ int swz(int row, int byte) { return row * 128 + (byte ^ ((row & 7) << 4)); }

/// A run of 32 BF16 values (16 words) as codes in the weights' K order: hi[t], lo[t] (words 0 .. 3: K 0 .. 15, words 4 .. 7: K 16 .. 31), and the run's scale byte S:
/// x = (hi + lo / 16) 2^(S - 127). ml5_w8a16_f16gemm.cuh halves_kernel's rule, bit for bit; a run with a non-finite value: S = 255, UE8M0's NaN.
__device__ __forceinline__ uint32_t split_run(const uint32_t (&w)[16], uint32_t (&hi)[8], uint32_t (&lo)[8]) {
  uint32_t m = 0;
#pragma unroll
  for (int q = 0; q < 16; ++q) m = max(m, max(w[q] & 0x7FFFu, (w[q] >> 16) & 0x7FFFu));
  const uint32_t e = m >> 7, emax = e == 0u ? 134u : e == 255u ? 254u : max(e, 11u);
  const float s = __uint_as_float((261u - emax) << 23);  // 2^(127 - S)
  uint32_t h[16], l[16];
#pragma unroll
  for (int q = 0; q < 16; ++q) {                          // the K values 2 q, 2 q + 1
    const float a = bf16_lo(w[q]) * s, b = bf16_hi(w[q]) * s;
    h[q] = f32x2_e4m3x2(a, b);
    const uint32_t f = e4m3x2_f16x2(h[q]);
    l[q] = f32x2_e4m3x2((a - f16_f32(f)) * 16.0f, (b - f16_f32(f >> 16)) * 16.0f);
  }
#pragma unroll
  for (int r = 0; r < 2; ++r)
#pragma unroll
    for (int t = 0; t < 4; ++t) {                         // slots 4 t .. 4 t + 3: K = 2 t, 2 t + 8, 2 t + 1, 2 t + 9
      hi[4 * r + t] = __byte_perm(h[8 * r + t], h[8 * r + t + 4], 0x5140u);
      lo[4 * r + t] = __byte_perm(l[8 * r + t], l[8 * r + t + 4], 0x5140u);
    }
  return e == 255u ? 255u : emax - 7u;
}

/// marlin_template.h's marlin_act_clamped_relu2 on a pair of BF16 values: bf16(relu(bf16(c tanh(x / c)))^2). x / c as x * (1 / c): the same float for the model's c = 16 (any power of two), and
/// a division a value less -- 64 of them a thread and tile.
__device__ __forceinline__ uint32_t act_pair(uint32_t w, float c, float inv) {
  const uint32_t r = f32x2_bf16x2(c * tanhf(bf16_lo(w) * inv), c * tanhf(bf16_hi(w) * inv));
  float a = bf16_lo(r), b = bf16_hi(r);
  a = a < 0.0f ? 0.0f : a;
  b = b < 0.0f ? 0.0f : b;
  return f32x2_bf16x2(a * a, b * b);
}

/// A chunk's tiles on the card: how many of the pass's tiles lie in [first, first + most).
__device__ __forceinline__ int tiles_here(const int* num_padded, int first, int most) {
  const int left = num_padded[0] / BT - first;
  return left < 0 ? 0 : left < most ? left : most;
}

// ------------------------------------------------------------------------------------------------------------------------------- the first operand
/// codes[t], scales of the padded row first * 64 + t: the activations of token sorted[..] / top_k. A block a row; a padding row is left as it is (nothing reads it).
__global__ void __launch_bounds__(ROW_THREADS) rows_kernel(const uint32_t* __restrict__ x, int64_t ldx_words, int k, const int* __restrict__ experts, const int* __restrict__ sorted,
                                                         const int* __restrict__ num_padded, int first, int lanes, int top_k, uint8_t* __restrict__ codes, uint32_t* __restrict__ scales) {
  const int t = (int) blockIdx.x, nspan = k / BK, at = first * BT + t;
  if (at >= num_padded[0] || experts[at / BT] < 0) return;
  const int id = sorted[at];
  if (id < 0 || id >= lanes) return;
  const uint32_t* row = x + (int64_t) (id / top_k) * ldx_words;
  uint8_t* out = codes + (int64_t) t * (2 * k);
#pragma unroll 1
  for (int i = (int) threadIdx.x; i < nspan; i += ROW_THREADS) {
    uint32_t word = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t w[16], hi[8], lo[8];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(row + 64 * i + 16 * j + 4 * q));
        w[4 * q] = v.x;
        w[4 * q + 1] = v.y;
        w[4 * q + 2] = v.z;
        w[4 * q + 3] = v.w;
      }
      word |= split_run(w, hi, lo) << (8 * j);
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        *reinterpret_cast<uint4*>(out + 128 * i + 32 * j + 16 * q) = make_uint4(hi[4 * q], hi[4 * q + 1], hi[4 * q + 2], hi[4 * q + 3]);
        *reinterpret_cast<uint4*>(out + k + 128 * i + 32 * j + 16 * q) = make_uint4(lo[4 * q], lo[4 * q + 1], lo[4 * q + 2], lo[4 * q + 3]);
      }
    }
    scales[((int64_t) (t / BT) * nspan + i) * BT + t % BT] = word;
  }
}

// ------------------------------------------------------------------------------------------------------------------------------------- the product
/// Every tile of a chunk: 64 padded rows of ONE expert x 256 output columns, all K. A block takes the tiles blockIdx, blockIdx + grid, ...: no launch per tile and none for a tile that is
/// not there; a tile whose expert is -1 (the lanes another card serves, moe_align_block_size's EP form) is stepped over by the producer and the consumers alike. ``FIRST``: the output is the
/// second product's operand (the activation, then codes and scales); else out[sorted id] = bf16(sum * topk weight).
template <bool FIRST>
__global__ void __launch_bounds__((CONSUMERS + 1) * 32, 1)
product_kernel(const __grid_constant__ TmaMap xmap, const uint8_t* __restrict__ acts, const uint8_t* __restrict__ w4, const uint8_t* __restrict__ ws, const int* __restrict__ experts,
               const int* __restrict__ sorted, const int* __restrict__ num_padded, const float* __restrict__ weight, int first, int most, int lanes, int n, int k, float clamp,
               uint8_t* __restrict__ codes, uint32_t* __restrict__ scales, uint32_t* __restrict__ out) {
  extern __shared__ __align__(128) unsigned char smem[];
  unsigned char* const xs = smem;
  unsigned char* const wb = xs + STAGES * X_STAGE;
  unsigned char* const sb = wb + STAGES * W_STAGE;
  unsigned char* const ab = sb + STAGES * S_STAGE;
  uint32_t* const so = reinterpret_cast<uint32_t*>(smem + RING_BYTES);  // the tile's outputs, BF16 [64][256]
  uint64_t* const full = reinterpret_cast<uint64_t*>(smem + RING_BYTES + OUT_BYTES);
  uint64_t* const empty = full + STAGES;
  const int cols = n / BC, nspan = k / BK, grid = (int) gridDim.x;
  const int total = tiles_here(num_padded, first, most) * cols;
  if ((int) blockIdx.x >= total) return;
  if (threadIdx.x == 0) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(full + s, 1);
      mbar_init(empty + s, CONSUMERS);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
  }
  __syncthreads();
  const int64_t expert_w = (int64_t) n * k / 2, expert_s = (int64_t) n * (k / 32);
  if (threadIdx.x < 32) {  // the producer: one thread, ahead of the consumers by up to STAGES stages, over all of the block's tiles
    if (threadIdx.x == 0) {
      int kt = 0;
#pragma unroll 1
      for (int id = (int) blockIdx.x; id < total; id += grid) {
        const int tile = id / cols, col = (id - tile * cols) * BC;
        const int64_t e = experts[first + tile];
        if (e < 0) continue;
        const uint8_t *w0 = w4 + e * expert_w + (int64_t) col * 8, *s0 = ws + e * expert_s + col;
        const uint8_t* a0 = acts + (int64_t) tile * nspan * A_STAGE;
#pragma unroll 1
        for (int span = 0; span < nspan; ++span, ++kt) {
          const int s = kt % STAGES;
          mbar_wait(empty + s, 1u ^ ((kt / STAGES) & 1u));
          mbar_expect(full + s, X_STAGE + W_STAGE + S_STAGE + A_STAGE);
          tma_2d(xs + s * X_STAGE, &xmap, span * 128, tile * BT, full + s);
          tma_2d(xs + s * X_STAGE + X_STAGE / 2, &xmap, k + span * 128, tile * BT, full + s);
#pragma unroll
          for (int j = 0; j < 8; ++j)                     // the runs of 16: 256 columns lie back to back, 4 tiles of 512 bytes
            bulk_1d(wb + s * W_STAGE + j * (W_STAGE / 8), w0 + (int64_t) (8 * span + j) * n * 8, W_STAGE / 8, full + s);
#pragma unroll
          for (int j = 0; j < 4; ++j) bulk_1d(sb + s * S_STAGE + j * (S_STAGE / 4), s0 + (int64_t) (4 * span + j) * n, S_STAGE / 4, full + s);
          bulk_1d(ab + s * A_STAGE, a0 + (int64_t) span * A_STAGE, A_STAGE, full + s);
        }
      }
    }
    return;
  }
  const int tid = (int) threadIdx.x - 32, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int lr = lane & 7, m0 = (lane >> 3) & 1, m1 = lane >> 4;
  // this warp's 32 columns: half h of the 64-column tile ``nt`` of the weights' layout
  const int nt = warp >> 1, h = warp & 1;
  const float inv = 1.0f / clamp;
  int kt = 0;
#pragma unroll 1
  for (int id = (int) blockIdx.x; id < total; id += grid) {
    const int tile = id / cols, col0 = (id - tile * cols) * BC, row0 = (first + tile) * BT;
    if (experts[first + tile] < 0) continue;
    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 64; ++i) acc[i >> 4][(i >> 2) & 3][i & 3] = 0.0f;
    bool live[4];                                         // a group of 16 rows: an expert's rows stand in front, so its first row tells
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      const int v = sorted[row0 + 16 * mt];
      live[mt] = v >= 0 && v < lanes;
    }
#pragma unroll 1
    for (int span = 0; span < nspan; ++span, ++kt) {
      const int s = kt % STAGES;
      mbar_wait(full + s, (kt / STAGES) & 1u);
      const unsigned char *xst = xs + s * X_STAGE, *wst = wb + s * W_STAGE, *sst = sb + s * S_STAGE, *ast = ab + s * A_STAGE;
      uint32_t sa[4];
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) sa[mt] = *reinterpret_cast<const uint32_t*>(ast + 4 * (mt * 16 + g + 8 * (t & 1)));
#pragma unroll
      for (int j = 0; j < 4; ++j) {                       // a run of 32 K values
        const uint32_t sw = *reinterpret_cast<const uint32_t*>(sst + j * (S_STAGE / 4) + nt * 64 + 8 * g + 4 * h);
        uint32_t b[4][2];                                 // [columns 8 mr + g of the warp's 32][run of 16]
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          const uint2 v = *reinterpret_cast<const uint2*>(wst + (2 * j + q) * (W_STAGE / 8) + nt * 512 + lane * 16 + h * 8);
          const uint32_t w[2] = {v.x, v.y};
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const uint32_t even = (w[i] << 2) & 0x3C3C3C3Cu, odd = (w[i] >> 2) & 0x3C3C3C3Cu;  // the nibbles 0 2 4 6 and 1 3 5 7, each in the middle of its byte
            b[2 * i][q] = __byte_perm(even, odd, 0x6240u);
            b[2 * i + 1][q] = __byte_perm(even, odd, 0x7351u);
          }
        }
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
          if (!live[mt]) continue;
          uint32_t hi[4], lo[4];
          const int at = swz(mt * 16 + m0 * 8 + lr, j * 32 + m1 * 16);
          ldm_x4(hi, saddr(xst + at));
          ldm_x4(lo, saddr(xst + X_STAGE / 2 + at));
#pragma unroll
          for (int mr = 0; mr < 4; ++mr) {
            const int c = mr == 1 ? 2 : mr == 2 ? 1 : mr;  // the scale bytes' order
            mma_84(acc[mt][mr], hi, b[mr][0], b[mr][1], sa[mt], sw, j, c);
            mma_84(acc[mt][mr], lo, b[mr][0], b[mr][1], sa[mt] - 0x04040404u, sw, j, c);  // lo / 16
          }
        }
      }
      asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
      __syncwarp();
      if (lane == 0) mbar_arrive(empty + s);
    }
    // the tile's outputs through shared memory of their own (the next tile's operands are already on their way into the ring)
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      const int r0 = mt * 16 + g;
      float f0 = 1.0f, f1 = 1.0f;
      if constexpr (!FIRST) {
        const int i0 = sorted[row0 + r0], i1 = sorted[row0 + r0 + 8];
        f0 = i0 >= 0 && i0 < lanes ? weight[i0] : 0.0f;
        f1 = i1 >= 0 && i1 < lanes ? weight[i1] : 0.0f;
      }
#pragma unroll
      for (int mr = 0; mr < 4; ++mr) {
        const int c = (warp * 32 + mr * 8 + 2 * t) / 2;
        uint32_t u = f32x2_bf16x2(acc[mt][mr][0] * f0, acc[mt][mr][1] * f0), d = f32x2_bf16x2(acc[mt][mr][2] * f1, acc[mt][mr][3] * f1);
        if constexpr (FIRST) {
          u = act_pair(u, clamp, inv);
          d = act_pair(d, clamp, inv);
        }
        so[r0 * (BC / 2) + c] = u;
        so[(r0 + 8) * (BC / 2) + c] = d;
      }
    }
    sync_consumers();
    if constexpr (FIRST) {
      const int span_of = n / BK;                         // the second product's K: these columns
#pragma unroll
      for (int i = tid; i < BT * (BC / 32); i += CONSUMERS * 32) {  // a run of 32 columns of a row
        const int r = i / (BC / 32), q = i % (BC / 32);
        const int v = sorted[row0 + r];
        if (v < 0 || v >= lanes) continue;
        uint32_t w[16], hi[8], lo[8];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const uint4 f = *reinterpret_cast<const uint4*>(so + r * (BC / 2) + q * 16 + 4 * p);
          w[4 * p] = f.x;
          w[4 * p + 1] = f.y;
          w[4 * p + 2] = f.z;
          w[4 * p + 3] = f.w;
        }
        const uint32_t sc = split_run(w, hi, lo);
        const int run = col0 / 32 + q;
        uint8_t* dst = codes + (int64_t) (tile * BT + r) * (2 * n) + 32 * run;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          *reinterpret_cast<uint4*>(dst + 16 * p) = make_uint4(hi[4 * p], hi[4 * p + 1], hi[4 * p + 2], hi[4 * p + 3]);
          *reinterpret_cast<uint4*>(dst + n + 16 * p) = make_uint4(lo[4 * p], lo[4 * p + 1], lo[4 * p + 2], lo[4 * p + 3]);
        }
        reinterpret_cast<uint8_t*>(scales + ((int64_t) tile * span_of + run / 4) * BT + r)[run % 4] = (uint8_t) sc;
      }
    } else {
#pragma unroll 1
      for (int i = tid; i < BT * (BC / 8); i += CONSUMERS * 32) {
        const int r = i / (BC / 8), v = i % (BC / 8), lid = sorted[row0 + r];
        if (lid >= 0 && lid < lanes)
          *reinterpret_cast<uint4*>(out + (((int64_t) lid * n + col0) >> 1) + 4 * v) = *reinterpret_cast<const uint4*>(so + r * (BC / 2) + 4 * v);
      }
    }
    sync_consumers();                                     // before the next tile's outputs go where these were read
  }
}

}  // namespace ml5xh

// ------------------------------------------------------------------------------------------------------------------------------------ the launcher
namespace {

using Ml5xhEncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
                                   CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

/// ``rows`` rows of ``bytes`` bytes back to back, boxes of 64 rows x 128 bytes, the 128-byte swizzle, zeros past the last row.
ml5xh::TmaMap ml5xh_map(const void* p, int64_t rows, int64_t bytes) {
  using namespace host;
  static const Ml5xhEncodeFn f = [] {
    void* fp = nullptr;
    cudaDriverEntryPointQueryResult q{};
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &q) != cudaSuccess || q != cudaDriverEntryPointSuccess) {
      cudaGetLastError();
      return (Ml5xhEncodeFn) nullptr;
    }
    return reinterpret_cast<Ml5xhEncodeFn>(fp);
  }();
  RuntimeCheck(f != nullptr, "ml5_experts_halves: the driver has no cuTensorMapEncodeTiled");
  CUtensorMap m{};
  const cuuint64_t dims[2] = {(cuuint64_t) bytes, (cuuint64_t) rows}, strides[1] = {(cuuint64_t) bytes};
  const cuuint32_t box[2] = {128, ml5xh::BT}, steps[2] = {1, 1};
  RuntimeCheck(f(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(p), dims, strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                 CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS, "ml5_experts_halves: cuTensorMapEncodeTiled failed");
  ml5xh::TmaMap r;
  std::memcpy(&r, &m, sizeof m);
  return r;
}

uint8_t* ml5xh_at(tvm::ffi::TensorView t) { return static_cast<uint8_t*>(t.data_ptr()) + t.byte_offset(); }

/// out [lanes, K] BF16: the row of every lane sorted_token_ids names = topk_weight * W2 act(W1 x[lane / top_k]) of its expert; the other rows are left as they are (as Marlin leaves them).
/// x [M, K] BF16; w1 / s1 [E, ..] Marlin's packed MXFP4 K -> N, w2 / s2 N -> K; sorted, experts, num_padded: moe_align_block_size's or compact_align's for blocks of 64. ``scratch``: whole
/// tiles of (2 K + K / 32 + 2 N + N / 32) bytes a row; a pass that does not fit runs in chunks of it, one after the other. ``blocks``: how many blocks a launch has (the card's SMs).
void ml5_experts_halves(tvm::ffi::TensorView x, tvm::ffi::TensorView w1, tvm::ffi::TensorView s1, tvm::ffi::TensorView w2, tvm::ffi::TensorView s2, tvm::ffi::TensorView sorted,
                        tvm::ffi::TensorView experts, tvm::ffi::TensorView num_padded, tvm::ffi::TensorView weights, tvm::ffi::TensorView out, tvm::ffi::TensorView scratch, int64_t n,
                        int64_t top_k, double clamp, int64_t blocks) {
  using namespace host;
  using namespace ml5xh;
  const int64_t m = x.size(0), k = x.size(1), lanes = m * top_k;
  RuntimeCheck(x.device().device_type == kDLCUDA && x.dtype().code == kDLBfloat && x.dtype().bits == 16 && x.ndim() == 2 && x.stride(1) == 1, "x: BF16 CUDA rows [M, K]");
  RuntimeCheck(k % BC == 0 && n % BC == 0 && k % BK == 0 && n % BK == 0, "K and N: multiples of 256");
  const auto bytes = [](tvm::ffi::TensorView t) {
    int64_t b = t.dtype().bits / 8;
    for (int i = 0; i < t.ndim(); ++i) b *= t.size(i);
    return b;
  };
  const int64_t e = w1.size(0);
  RuntimeCheck(w1.is_contiguous() && w2.is_contiguous() && s1.is_contiguous() && s2.is_contiguous() && bytes(w1) == e * n * k / 2 && bytes(w2) == e * n * k / 2 &&
                   bytes(s1) == e * n * k / 32 && bytes(s2) == e * n * k / 32, "weights and scales: Marlin's packed MXFP4 experts");
  RuntimeCheck(out.is_contiguous() && out.dtype().bits == 16 && bytes(out) == lanes * k * 2, "out: BF16 [M * top_k, K]");
  RuntimeCheck(sorted.dtype().bits == 32 && experts.dtype().bits == 32 && num_padded.dtype().bits == 32 && weights.dtype().code == kDLFloat && weights.dtype().bits == 32 &&
                   weights.is_contiguous() && bytes(weights) == lanes * 4, "sorted, experts, num_padded: int32; weights: float32 [M, top_k]");
  RuntimeCheck(blocks > 0 && top_k > 0, "blocks, top_k");
  const int64_t row = code_bytes((int) k) + scale_bytes((int) k) + code_bytes((int) n) + scale_bytes((int) n);
  const int64_t most = bytes(scratch) / (row * BT), all = sorted.size(0) / BT;
  RuntimeCheck(most > 0 && scratch.is_contiguous(), "scratch: at least one tile of 64 rows");
  uint8_t* base = ml5xh_at(scratch);
  RuntimeCheck(((reinterpret_cast<uintptr_t>(base) | reinterpret_cast<uintptr_t>(ml5xh_at(w1)) | reinterpret_cast<uintptr_t>(ml5xh_at(w2)) | reinterpret_cast<uintptr_t>(ml5xh_at(s1)) |
                 reinterpret_cast<uintptr_t>(ml5xh_at(s2)) | reinterpret_cast<uintptr_t>(ml5xh_at(x)) | (uintptr_t) (2 * x.stride(0)) | reinterpret_cast<uintptr_t>(ml5xh_at(out))) & 15) == 0,
               "operands on the 16-byte grid");
  const cudaStream_t st = LaunchKernel::resolve_device(out.device());
  const int *so = reinterpret_cast<const int*>(ml5xh_at(sorted)), *ex = reinterpret_cast<const int*>(ml5xh_at(experts)), *np = reinterpret_cast<const int*>(ml5xh_at(num_padded));
  const float* tw = reinterpret_cast<const float*>(ml5xh_at(weights));
  uint8_t *c1 = base, *c2 = c1 + most * BT * code_bytes((int) k), *a1 = c2 + most * BT * code_bytes((int) n), *a2 = a1 + most * BT * scale_bytes((int) k);
  const TmaMap m1 = ml5xh_map(c1, most * BT, code_bytes((int) k)), m2 = ml5xh_map(c2, most * BT, code_bytes((int) n));
  RuntimeDeviceCheck(cudaFuncSetAttribute(product_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));
  RuntimeDeviceCheck(cudaFuncSetAttribute(product_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));
  const dim3 block((CONSUMERS + 1) * 32);
  for (int64_t f = 0; f < all; f += most) {
    const int first = (int) f, tiles = (int) (all - f < most ? all - f : most);
    const unsigned g1 = (unsigned) (blocks < tiles * (n / BC) ? blocks : tiles * (n / BC)), g2 = (unsigned) (blocks < tiles * (k / BC) ? blocks : tiles * (k / BC));
    rows_kernel<<<(unsigned) (tiles * BT), ROW_THREADS, 0, st>>>(reinterpret_cast<const uint32_t*>(ml5xh_at(x)), x.stride(0) / 2, (int) k, ex, so, np, first, (int) lanes, (int) top_k, c1,
                                                                reinterpret_cast<uint32_t*>(a1));
    product_kernel<true><<<g1, block, SMEM_BYTES, st>>>(m1, a1, ml5xh_at(w1), ml5xh_at(s1), ex, so, np, tw, first, tiles, (int) lanes, (int) n, (int) k, (float) clamp, c2,
                                                        reinterpret_cast<uint32_t*>(a2), nullptr);
    product_kernel<false><<<g2, block, SMEM_BYTES, st>>>(m2, a2, ml5xh_at(w2), ml5xh_at(s2), ex, so, np, tw, first, tiles, (int) lanes, (int) k, (int) n, (float) clamp, nullptr, nullptr,
                                                         reinterpret_cast<uint32_t*>(ml5xh_at(out)));
    RuntimeDeviceCheck(cudaGetLastError());
  }
}

}  // namespace
