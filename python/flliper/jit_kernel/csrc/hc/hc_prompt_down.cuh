// jit_kernel/csrc/hc/hc_prompt_down.cuh -- qwen-uebertrag-1223 (FORMHP-HC-DOWN): the hyper-connection read of a PROMPT pass and the mixer's down product as ONE kernel.
//
// WHAT RAN: hc_read writes the finished half into the four streams and a normed copy of them (20 KB a row each), then cuBLAS multiplies that copy with W_down. One boundary at 14 336 rows moves
// 294 MB of copy into the card's memory and out again, and the tensor cores stand still while hc_read runs: 0.58 + 0.55 ms, 96 times a pass (FORMHP-PFDENSE, run 11, 5090 at 400 W).
//
// NOW: 1 / rms of a stream is ONE factor a row and stream. So the product runs on z = bf16(x' (1 + w)), formed where the stream is read, and the factor is multiplied into a stream's sum when the
// whole stream has gone by -- the same reading as the decode window's (hc_read_queue.cuh, v100). No normed copy is written, the stream passes once, and the memory works while the tensor cores do.
//   hc_down   blocks that stay (one an SM), each with its even share of (16 rows x one stream); a tile is up to four of those of one stream: 64 rows x 2 560 columns x all of W_down.
//             x' = bf16(x + bo 2 sigmoid(inj / 4)) written; rs = 1 / rms of x'; part[t, c, l] = rs sum_k W_down[l, c N + k] z[k], and behind the LR of them the four injection dots
//             rs sum_k W_inject[j, c N + k] x'[k] (1 + w[k])
//   hc_fold   down = sum_c part, lo = bf16(silu(down / 4)); inj' = the dots' sum over c
//   hc_mix    the up product, sigmoid, gate and mean: hc_up_mix of hc_prompt_basalt.cuh with FP16 sums -- twice the products a clock of FP32 sums on a GeForce. lo is an FP16 number then (three
//             more bits than BF16; hc_fold leaves either), a weight is turned into one behind its load, exact down to 2^-17 (below: off by 2^-25 at most, where the gate's argument is of order one)
//
// ARITHMETIC against today's: x' the same bits; z misses the factor rs in front of its rounding (a rounding more or less even, as before one a value); the down product is no longer rounded to BF16
// before silu. Not bit-equal, by design.
//
// ORDER IN A BLOCK, stage s = 32 values of K: one bar.sync a stage. Behind it lie W(s), the raw rows of s + 1 and the finished rows A(s); the block asks for W(s + 2) and the raw rows of s + 3,
// makes A(s + 1), multiplies A(s) by W(s). A copy group g carries W(g) and the raw rows of g + 1; waiting for all but the last one leaves group s behind the block.
//   slots: W and raw rows 3 each (written s + 2 -> the slot of s - 1; s + 3 -> the slot of s, read in the stage before), A two.
// An item's last stage meets the next item's first ones: nothing stops between two items.
//
// Looked at first: Basalt v0.10.0 (MIT) and NInfer (Apache-2.0) keep the two steps apart (kernels_body_hc.inc:389-547, fused_prefill.cuh) and take the product's rows as 8-bit codes; the frame of the
// tile (cp.async stages, ldmatrix fragments, the chunk order that keeps eight rows out of each other's banks) is hc_up_mix's, taken over from Basalt with hc_prompt_basalt.cuh.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#ifndef HCD_N          // the width of one stream and the rank of the mix, from the model's configuration (hc_prompt_down.py)
#define HCD_N 2560
#endif
#ifndef HCD_LR
#define HCD_LR 320
#endif

namespace hcdown {

constexpr int N = HCD_N, LR = HCD_LR, HC = 4, D = N * HC;
constexpr int GR = 16, TG = 4, TR = TG * GR;             // a group of rows, groups and rows of a tile
constexpr int KS = 32, KC = N / KS;                      // values of K a stage, stages a stream
constexpr int WARPS = 16, THREADS = 32 * WARPS;          // a warp: one group x a quarter of W_down's rows
constexpr int QC = LR / 4, QB = QC / 16;                 // the quarter: columns of the result, pairs of 8 of them
constexpr int PR = LR + HC;                              // a row of ``part``: the down product's values, the injection dots
constexpr int EX = HC + 1;                               // beside the raw rows: W_inject's four rows and the norm's weights
constexpr int STAGES = 3, ROW = 2 * KS;                  // bytes of a staged row
constexpr int W_STAGE = LR * ROW, RAW_STAGE = (2 * TR + EX) * ROW, A_STAGE = TR * ROW;
constexpr int SMEM = STAGES * (W_STAGE + RAW_STAGE) + 2 * A_STAGE + TR * 4;
constexpr int CH = KS / 8;                               // chunks of 16 bytes a staged row
constexpr int LOADS_W = LR * CH, LOADS_X = TR * CH;
static_assert(N % KS == 0 && LR % 64 == 0 && KC >= STAGES + 1 && 2 * LOADS_X == THREADS, "hc_down tiles");
static_assert(SMEM <= 99 * 1024, "one SM's shared memory");

__device__ __forceinline__ unsigned saddr(const void* p) { return static_cast<unsigned>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cp16(void* s, const void* g, bool valid) {   // not valid: zeros
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" : : "r"(saddr(s)), "l"(g), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" : : : "memory"); }
template <int LEFT>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" : : "n"(LEFT) : "memory"); }
__device__ __forceinline__ void ldm_x4(uint32_t (&r)[4], unsigned a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
/// c += a b, 16 x 8 x 16, BF16 operands, FP32 sums: lane (g, q) holds of c the rows g and g + 8, columns 2 q, + 1.
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
/// c += a b, 16 x 8 x 16, FP16 operands, FP16 sums: lane (g, q) holds in c[0] the row g, in c[1] g + 8: columns 2 q (low half), + 1.
__device__ __forceinline__ void mma_h(uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
               : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t hf2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float h_f(uint32_t h) {
  float f;
  asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"((unsigned short) h));
  return f;
}
__device__ __forceinline__ float lo_f(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float hi_f(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
__device__ __forceinline__ uint32_t bf2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
/// Where chunk ``ch`` of a staged row lies: turned by the row's bits 1-2, so the eight rows of an ldmatrix read sit in different banks.
__device__ __forceinline__ int at(int row, int ch) { return row * ROW + ((ch ^ ((row >> 1) & (CH - 1))) << 4); }

/// Which rows of which stream a stage works on. The work in one line: tiles of TG groups, in a tile stream after stream, in a stream group after group; the last tile may hold fewer groups. A place
/// ``u`` in it is what a cursor carries (with the stage kt), the rest is worked out where it is needed: four cursors live through the whole kernel, and an SM has 128 registers a thread here.
struct Item {
  int tile, c, g0, g1;
  __device__ __forceinline__ Item(int u, int end, int groups) {
    const int whole = groups / TG * TG * HC, short_n = groups - groups / TG * TG;
    if (u < whole) {
      tile = u / (TG * HC), c = u / TG % HC, g0 = u % TG;
      g1 = min(TG, g0 + end - u);
    } else {
      const int v = u - whole;
      tile = groups / TG, c = v / short_n, g0 = v % short_n;
      g1 = min(short_n, g0 + end - u);
    }
  }
};
struct Cursor {
  int u, kt;
  __device__ __forceinline__ bool last() const { return kt == KC - 1; }
  __device__ __forceinline__ void step(const Item& it) {
    if (++kt == KC) kt = 0, u += it.g1 - it.g0;
  }
};

template <bool WRITE>
__global__ void __launch_bounds__(THREADS, 1) hc_down_kernel(const uint16_t* R, uint16_t* R_out, const uint16_t* __restrict__ bo, const float* __restrict__ inj, const uint16_t* __restrict__ w,
                                                             const uint16_t* __restrict__ wi, const uint16_t* __restrict__ wd, float eps, float* __restrict__ rs_out, float* __restrict__ part,
                                                             int T, int blocks) {
  extern __shared__ __align__(16) unsigned char smem[];
  unsigned char* const s_w = smem;
  unsigned char* const s_raw = s_w + STAGES * W_STAGE;   // a stage: x, bo, W_inject's rows, the norm's weights
  unsigned char* const s_a = s_raw + STAGES * RAW_STAGE;
  float* const s_rs = reinterpret_cast<float*>(s_a + 2 * A_STAGE);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int groups = (T + GR - 1) / GR;
  const int64_t units = (int64_t) groups * HC;
  const int from = (int) (units * blockIdx.x / blocks), to = (int) (units * (blockIdx.x + 1) / blocks);

  Cursor cw = {from, 0}, cr = cw, cv = cw, cm = cw;      // of the next load of W, the next load of raw rows, the rows being made, the product

  auto load_w = [&](int slot) {
    if (cw.u < to) {
      const Item it(cw.u, to, groups);
      const uint16_t* const g = wd + (int64_t) it.c * N + cw.kt * KS;
#pragma unroll
      for (int p = 0; p < (LOADS_W + THREADS - 1) / THREADS; ++p) {
        const int i = p * THREADS + tid;
        if (i < LOADS_W) cp16(s_w + slot * W_STAGE + at(i / CH, i % CH), g + (int64_t) (i / CH) * D + (i % CH) * 8, true);
      }
      cw.step(it);
    }
  };
  auto load_raw = [&](int slot) {
    if (cr.u < to) {
      const Item it(cr.u, to, groups);
      unsigned char* const s = s_raw + slot * RAW_STAGE;
      const int64_t k = (int64_t) it.c * N + cr.kt * KS;
      const int i = tid & (LOADS_X - 1), r = i / CH, ch = i % CH;
      const int64_t t = (int64_t) it.tile * TR + r;
      const bool ok = t < T && r >= it.g0 * GR && r < it.g1 * GR;
      if (tid >= LOADS_X) cp16(s + at(r, ch), R + (ok ? t * D + k : 0) + ch * 8, ok);     // the half of the threads that loads less of W
      if (WRITE && tid < LOADS_X) cp16(s + at(TR + r, ch), bo + (ok ? t * N + cr.kt * KS : 0) + ch * 8, ok);
      if (tid < HC * CH) cp16(s + at(2 * TR + r, ch), wi + r * (int64_t) D + k + ch * 8, true);
      else if (tid < EX * CH) cp16(s + at(2 * TR + HC, ch), w + k + ch * 8, true);
      cr.step(it);
    }
  };

  // the rows of A: a warp four rows, eight lanes a row, a lane four values
  const int vr = 4 * warp + (lane >> 3), vp = lane & 7, v8 = (vp & 1) * 8;
  float ss = 0.0f, dot[HC] = {0.0f, 0.0f, 0.0f, 0.0f}, gate = 0.0f;
  auto make = [&](int s) {                               // the raw rows of stage s -> A(s), x' into the card's memory
    if (cv.u >= to) return;
    const Item it(cv.u, to, groups);
    if (vr >= it.g0 * GR && vr < it.g1 * GR) {
      const int64_t t = (int64_t) it.tile * TR + vr;
      const unsigned char* const raw = s_raw + s % STAGES * RAW_STAGE;
      const uint32_t* const px = reinterpret_cast<const uint32_t*>(raw + at(vr, vp >> 1) + v8);
      const uint32_t* const pw = reinterpret_cast<const uint32_t*>(raw + at(2 * TR + HC, vp >> 1) + v8);
      if (WRITE && cv.kt == 0) gate = t < T ? 2.0f * sigm(inj[t * HC + it.c] / (float) HC) : 0.0f;
      uint32_t x[2] = {px[0], px[1]}, z[2];
      if (WRITE) {
        const uint32_t* const pb = reinterpret_cast<const uint32_t*>(raw + at(TR + vr, vp >> 1) + v8);
#pragma unroll
        for (int e = 0; e < 2; ++e) x[e] = bf2(fmaf(lo_f(pb[e]), gate, lo_f(x[e])), fmaf(hi_f(pb[e]), gate, hi_f(x[e])));
        if (t < T) *reinterpret_cast<uint2*>(R_out + (t * HC + it.c) * N + cv.kt * KS + vp * 4) = make_uint2(x[0], x[1]);
      }
      float v[4];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const float a = lo_f(x[e]), b = hi_f(x[e]);
        ss = fmaf(b, b, fmaf(a, a, ss));
        v[2 * e] = a * (1.0f + lo_f(pw[e])), v[2 * e + 1] = b * (1.0f + hi_f(pw[e]));
        z[e] = bf2(v[2 * e], v[2 * e + 1]);
      }
#pragma unroll
      for (int j = 0; j < HC; ++j) {
        const uint32_t* const pi = reinterpret_cast<const uint32_t*>(raw + at(2 * TR + j, vp >> 1) + v8);
#pragma unroll
        for (int e = 0; e < 2; ++e) dot[j] = fmaf(v[2 * e + 1], hi_f(pi[e]), fmaf(v[2 * e], lo_f(pi[e]), dot[j]));
      }
      *reinterpret_cast<uint2*>(s_a + (s & 1) * A_STAGE + at(vr, vp >> 1) + v8) = make_uint2(z[0], z[1]);
      if (cv.last()) {                                   // the stream has gone by: its scale, for the product's last stage (the next one), and the dots
#pragma unroll
        for (int o = 4; o; o >>= 1) {
          ss += __shfl_xor_sync(0xffffffffu, ss, o);
#pragma unroll
          for (int j = 0; j < HC; ++j) dot[j] += __shfl_xor_sync(0xffffffffu, dot[j], o);
        }
        const float rs = rsqrtf(ss / (float) N + eps);
        if (vp == 0) {
          s_rs[vr] = rs;
          if (t < T) {
            rs_out[t * HC + it.c] = rs;
            *reinterpret_cast<float4*>(part + (t * HC + it.c) * PR + LR) = make_float4(dot[0] * rs, dot[1] * rs, dot[2] * rs, dot[3] * rs);
          }
        }
        ss = 0.0f;
#pragma unroll
        for (int j = 0; j < HC; ++j) dot[j] = 0.0f;
      }
    }
    cv.step(it);
  };

  load_raw(0);
  cp_commit();
#pragma unroll
  for (int g = 0; g < STAGES - 1; ++g) {
    load_w(g);
    load_raw(g + 1);
    cp_commit();
  }
  cp_wait<STAGES - 1>();
  __syncthreads();
  make(0);

  const int mg = warp >> 2, q0 = (warp & 3) * QC;        // the four warps of a scheduler hold the four groups: an item of one group still keeps every one of the SM's tensor cores busy
  float acc[QB][2][4];
#pragma unroll
  for (int i = 0; i < QB * 8; ++i) acc[i >> 3][(i >> 2) & 1][i & 3] = 0.0f;
#pragma unroll 1
  for (int s = 0; cm.u < to; ++s) {
    const Item it(cm.u, to, groups);
    cp_wait<STAGES - 2>();
    __syncthreads();
    load_w((s + STAGES - 1) % STAGES);
    load_raw(s % STAGES);
    cp_commit();
    make(s + 1);
    if (mg >= it.g0 && mg < it.g1) {
#pragma unroll
      for (int kk = 0; kk < KS / 16; ++kk) {
        uint32_t a[4], b[4];
        ldm_x4(a, saddr(s_a + (s & 1) * A_STAGE + at(mg * GR + (lane & 15), 2 * kk + (lane >> 4))));
#pragma unroll
        for (int i = 0; i < QB; ++i) {
          ldm_x4(b, saddr(s_w + s % STAGES * W_STAGE + at(q0 + 16 * i + (lane & 7) + ((lane >> 4) << 3), 2 * kk + ((lane >> 3) & 1))));
          mma(acc[i][0], a, b[0], b[1]);
          mma(acc[i][1], a, b[2], b[3]);
        }
      }
      if (cm.last()) {                                   // rs lies there since the stage before (make), a bar.sync ago
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = mg * GR + (lane >> 2) + 8 * h;
          const int64_t t = (int64_t) it.tile * TR + r;
          const float rs = s_rs[r];
          if (t < T) {
#pragma unroll
            for (int i = 0; i < 2 * QB; ++i)
              *reinterpret_cast<float2*>(part + (t * HC + it.c) * PR + q0 + 8 * i + 2 * (lane & 3)) = make_float2(acc[i >> 1][i & 1][2 * h] * rs, acc[i >> 1][i & 1][2 * h + 1] * rs);
          }
        }
#pragma unroll
        for (int i = 0; i < QB * 8; ++i) acc[i >> 3][(i >> 2) & 1][i & 3] = 0.0f;
      }
    }
    cm.step(it);
  }
}

/// lo [T, LR] = silu(sum_c part / 4) as BF16 or (HALF) FP16, inj [T, 4] = the dots' sum: a thread four neighbouring values.
template <bool HALF>
__global__ void hc_fold_kernel(const float* __restrict__ part, uint16_t* __restrict__ lo, float* __restrict__ inj, int T) {
  static_assert(PR % 4 == 0, "whole float4s");
  const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (int64_t) T * (PR / 4)) return;
  const int64_t t = i / (PR / 4);
  const int l = (int) (i % (PR / 4)) * 4;
  float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
  for (int c = 0; c < HC; ++c) {
    const float4 v = *reinterpret_cast<const float4*>(part + (t * HC + c) * PR + l);
    s.x += v.x, s.y += v.y, s.z += v.z, s.w += v.w;
  }
  auto silu = [](float d) { const float x = d / (float) HC; return x / (1.0f + __expf(-x)); };
  auto two = [](float a, float b) { return HALF ? hf2(a, b) : bf2(a, b); };
  if (l < LR) *reinterpret_cast<uint2*>(lo + t * LR + l) = make_uint2(two(silu(s.x), silu(s.y)), two(silu(s.z), silu(s.w)));
  else *reinterpret_cast<float4*>(inj + t * HC) = s;
}

// ---- hc_up_mix of hc_prompt_basalt.cuh (Basalt v0.10.0, MIT, Copyright (c) 2026 Jesus Gulfo: the notice stands there), ADAPTED: FP16 operands and sums, the sums of all LR products in one FP16
// accumulator (LR / 16 roundings of 2^-12 of what stands there; the gate's argument needs 2^-9) ----------------------------------------------------------------------------------------------------
// A block takes MT tokens and MD columns d of all HC streams (rows c N + d of w_up).
constexpr int MT = 128, MD = 32, MN = HC * MD, MS = 3, MKT = LR / KS, MIX_SMEM = MS * (MT + MN) * ROW;
static_assert(N % MD == 0 && MKT >= MS - 1 && MIX_SMEM <= 48 * 1024, "hc_mix tiles");

__global__ void __launch_bounds__(256, 2) hc_mix_kernel(const uint16_t* __restrict__ lo, const uint16_t* __restrict__ w_up, const uint16_t* __restrict__ R, const float* __restrict__ rs,
                                                        const uint16_t* __restrict__ w, uint16_t* __restrict__ mixed, int T) {
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp & 3, wn = warp >> 2;               // a warp: 32 tokens x 16 columns d, all HC streams
  const int64_t t0 = (int64_t) blockIdx.y * MT;
  const int d0 = (int) blockIdx.x * MD;
  unsigned char* const s_l = smem;                       // [MS][MT] rows of lo
  unsigned char* const s_u = smem + MS * MT * ROW;       // [MS][MN]: row c MD + j = w_up's row c N + d0 + j
  auto load = [&](int st, int kt) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int id = tid + i * 256, row = id / CH, ch = id % CH;
      const bool ok = t0 + row < T;
      cp16(s_l + st * MT * ROW + at(row, ch), lo + (ok ? (t0 + row) * LR : 0) + kt * KS + ch * 8, ok);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int id = tid + i * 256, row = id / CH, ch = id % CH;
      cp16(s_u + st * MN * ROW + at(row, ch), w_up + ((int64_t) (row / MD) * N + d0 + row % MD) * LR + kt * KS + ch * 8, true);
    }
    cp_commit();
  };
#pragma unroll
  for (int i = 0; i < 2; ++i) {                          // the rows the mix reads, into the L2 while the product runs
    const int id = tid + i * 256;
    const int64_t t = t0 + (id >> 2);
    if (t < T) asm volatile("prefetch.global.L2 [%0];\n" : : "l"(R + t * D + (id & 3) * N + d0));
  }
  uint32_t acc[2][HC][2][2];
#pragma unroll
  for (int i = 0; i < 8 * HC; ++i) acc[i / (4 * HC)][i / 4 % HC][(i >> 1) & 1][i & 1] = 0u;
#pragma unroll
  for (int s = 0; s < MS - 1; ++s) load(s, s);
#pragma unroll 1
  for (int kt = 0; kt < MKT; ++kt) {
    cp_wait<MS - 2>();
    __syncthreads();
    if (kt + MS - 1 < MKT) load((kt + MS - 1) % MS, kt + MS - 1);
    else cp_commit();
    const unsigned char* const a_s = s_l + kt % MS * MT * ROW;
    const unsigned char* const b_s = s_u + kt % MS * MN * ROW;
#pragma unroll
    for (int kk = 0; kk < KS / 16; ++kk) {
      uint32_t a[2][4];
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) ldm_x4(a[mt], saddr(a_s + at(wm * 32 + mt * 16 + (lane & 15), 2 * kk + (lane >> 4))));
#pragma unroll
      for (int c = 0; c < HC; ++c) {
        uint32_t b[4];
        ldm_x4(b, saddr(b_s + at(c * MD + wn * 16 + (lane & 7) + ((lane >> 4) << 3), 2 * kk + ((lane >> 3) & 1))));
#pragma unroll
        for (int i = 0; i < 4; ++i) b[i] = hf2(lo_f(b[i]), hi_f(b[i]));
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
          for (int db = 0; db < 2; ++db) mma_h(acc[mt][c][db], a[mt], b[2 * db], b[2 * db + 1]);
      }
    }
  }
  // the mix: a thread holds tokens g and g + 8 of each 16-token tile and columns 2 q, 2 q + 1 of each 8-column tile, for every stream
  const int g = lane >> 2, q = lane & 3;
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int64_t t = t0 + wm * 32 + mt * 16 + rh * 8 + g;
      if (t >= T) continue;
      const float4 r4 = *reinterpret_cast<const float4*>(rs + t * HC);
      const float rsc[HC] = {r4.x, r4.y, r4.z, r4.w};
#pragma unroll
      for (int db = 0; db < 2; ++db) {
        const int d = d0 + wn * 16 + db * 8 + 2 * q;
        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
          const uint32_t r = *reinterpret_cast<const uint32_t*>(R + t * D + c * N + d), v = *reinterpret_cast<const uint32_t*>(w + c * N + d);
          s0 = fmaf(lo_f(r) * rsc[c] * (1.0f + lo_f(v)), sigm(h_f(acc[mt][c][db][rh])), s0);
          s1 = fmaf(hi_f(r) * rsc[c] * (1.0f + hi_f(v)), sigm(h_f(acc[mt][c][db][rh] >> 16)), s1);
        }
        *reinterpret_cast<uint32_t*>(mixed + t * N + d) = bf2(s0 / (float) HC, s1 / (float) HC);
      }
    }
}

}  // namespace hcdown

namespace {

namespace hd = hcdown;

template <typename T>
T* hcd_at(tvm::ffi::TensorView t) {   // the view's first element (a DLPack view may carry its offset in byte_offset)
  return reinterpret_cast<T*>(static_cast<char*>(t.data_ptr()) + t.byte_offset());
}

/// A contiguous CUDA tensor of ``count`` FP32 (kind 0), BF16 (1) or FP16 (2) values, aligned for the kernels' 16-byte accesses.
void hcd_check(tvm::ffi::TensorView t, const char* what, int kind, int64_t count) {
  using namespace host;
  RuntimeCheck(t.device().device_type == kDLCUDA, what, " must be a CUDA tensor");
  RuntimeCheck(t.dtype().code == (kind == 1 ? kDLBfloat : kDLFloat) && t.dtype().bits == (kind ? 16 : 32), what, kind == 1 ? " must be bfloat16" : kind ? " must be float16" : " must be float32");
  RuntimeCheck(t.is_contiguous(), what, " must be contiguous");
  int64_t n = 1;
  for (int i = 0; i < t.ndim(); ++i) n *= t.size(i);
  RuntimeCheck(n == count, what, " has the wrong size");
  RuntimeCheck(reinterpret_cast<uintptr_t>(hcd_at<char>(t)) % 16 == 0, what, " must be 16-byte aligned");
}

/// The stream x [T, 4 N] BF16; with a finished half (bo [T, N] BF16, inj [T, 4] FP32) it is written first, into x_out (x itself, or a buffer that does not overlap it). -> rs [T, 4], part [T, 4,
/// LR + 4], FP32. w_down [LR, 4 N], w_inject [4, 4 N], w_norm [4 N], BF16. Without a half x_out, bo and inj are not touched (pass x, x and rs). sms: the card's SMs.
void hc_prompt_down(tvm::ffi::TensorView x, tvm::ffi::TensorView x_out, tvm::ffi::TensorView bo, tvm::ffi::TensorView inj, bool write, tvm::ffi::TensorView w_norm, tvm::ffi::TensorView w_inject,
                    tvm::ffi::TensorView w_down, double eps, tvm::ffi::TensorView rs, tvm::ffi::TensorView part, int64_t sms) {
  using namespace host;
  const int64_t T = x.size(0);
  if (T <= 0) return;
  RuntimeCheck(T <= (int64_t) 1 << 24 && sms > 0, "rows or SMs out of range");
  hcd_check(x, "x", true, T * hd::D);
  hcd_check(w_norm, "w_norm", true, hd::D);
  hcd_check(w_inject, "w_inject", true, (int64_t) hd::HC * hd::D);
  hcd_check(w_down, "w_down", true, (int64_t) hd::LR * hd::D);
  hcd_check(rs, "rs", false, T * hd::HC);
  hcd_check(part, "part", false, T * hd::HC * hd::PR);
  const cudaStream_t st = LaunchKernel::resolve_device(x.device());
  const unsigned blocks = (unsigned) std::min<int64_t>(sms, (T + hd::GR - 1) / hd::GR * hd::HC);
  if (write) {
    hcd_check(x_out, "x_out", true, T * hd::D);
    hcd_check(bo, "bo", true, T * hd::N);
    hcd_check(inj, "inj", false, T * hd::HC);
    RuntimeDeviceCheck(cudaFuncSetAttribute(hd::hc_down_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, hd::SMEM));   // more than 48 KB has to be asked for
    hd::hc_down_kernel<true><<<blocks, hd::THREADS, hd::SMEM, st>>>(hcd_at<const uint16_t>(x), hcd_at<uint16_t>(x_out), hcd_at<const uint16_t>(bo), hcd_at<const float>(inj),
                                                                    hcd_at<const uint16_t>(w_norm), hcd_at<const uint16_t>(w_inject), hcd_at<const uint16_t>(w_down), (float) eps,
                                                                    hcd_at<float>(rs), hcd_at<float>(part), (int) T, (int) blocks);
  } else {
    RuntimeDeviceCheck(cudaFuncSetAttribute(hd::hc_down_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, hd::SMEM));
    hd::hc_down_kernel<false><<<blocks, hd::THREADS, hd::SMEM, st>>>(hcd_at<const uint16_t>(x), nullptr, nullptr, nullptr, hcd_at<const uint16_t>(w_norm), hcd_at<const uint16_t>(w_inject),
                                                                     hcd_at<const uint16_t>(w_down), (float) eps, hcd_at<float>(rs), hcd_at<float>(part), (int) T, (int) blocks);
  }
  RuntimeDeviceCheck(cudaGetLastError());
}

/// lo [T, LR] = silu(down / 4) as BF16 (half: FP16), inj_out [T, 4] FP32, from the streams' parts.
void hc_prompt_fold(tvm::ffi::TensorView part, tvm::ffi::TensorView lo, tvm::ffi::TensorView inj_out, bool half) {
  using namespace host;
  const int64_t T = inj_out.size(0);
  if (T <= 0) return;
  hcd_check(part, "part", false, T * hd::HC * hd::PR);
  hcd_check(lo, "lo", half ? 2 : 1, T * hd::LR);
  hcd_check(inj_out, "inj_out", false, T * hd::HC);
  const cudaStream_t st = LaunchKernel::resolve_device(lo.device());
  const unsigned blocks = (unsigned) ((T * (hd::PR / 4) + 255) / 256);
  if (half) hd::hc_fold_kernel<true><<<blocks, 256, 0, st>>>(hcd_at<const float>(part), hcd_at<uint16_t>(lo), hcd_at<float>(inj_out), (int) T);
  else hd::hc_fold_kernel<false><<<blocks, 256, 0, st>>>(hcd_at<const float>(part), hcd_at<uint16_t>(lo), hcd_at<float>(inj_out), (int) T);
  RuntimeDeviceCheck(cudaGetLastError());
}

/// mixed [T, N] BF16 = mean over the streams of z sigmoid(lo . w_up^T), z = x rs (1 + w_norm); lo [T, LR] FP16, w_up [4 N, LR] BF16 row-major.
void hc_prompt_mix(tvm::ffi::TensorView lo, tvm::ffi::TensorView w_up, tvm::ffi::TensorView x, tvm::ffi::TensorView rs, tvm::ffi::TensorView w_norm, tvm::ffi::TensorView mixed) {
  using namespace host;
  const int64_t T = lo.size(0);
  if (T <= 0) return;
  hcd_check(lo, "lo", 2, T * hd::LR);
  hcd_check(w_up, "w_up", true, (int64_t) hd::D * hd::LR);
  hcd_check(x, "x", true, T * hd::D);
  hcd_check(rs, "rs", false, T * hd::HC);
  hcd_check(w_norm, "w_norm", true, hd::D);
  hcd_check(mixed, "mixed", true, T * hd::N);
  const cudaStream_t st = LaunchKernel::resolve_device(lo.device());
  const dim3 grid(hd::N / hd::MD, (unsigned) ((T + hd::MT - 1) / hd::MT));
  hd::hc_mix_kernel<<<grid, 256, hd::MIX_SMEM, st>>>(hcd_at<const uint16_t>(lo), hcd_at<const uint16_t>(w_up), hcd_at<const uint16_t>(x), hcd_at<const float>(rs), hcd_at<const uint16_t>(w_norm),
                                                     hcd_at<uint16_t>(mixed), (int) T);
  RuntimeDeviceCheck(cudaGetLastError());
}

}  // namespace
