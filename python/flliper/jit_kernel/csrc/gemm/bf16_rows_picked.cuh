// csrc/gemm/bf16_rows_picked.cuh -- v100-1224 (FORMHP-DRAFT-VOCAB): the listed rows of a BF16 weight [N, K] x at most 64 BF16 activation rows, read in place; and the other rows, too, for those activation
// rows that ask for them -- by a byte on the card, so one recorded launch serves both.
//
// WHY. The Qwen's draft picks its candidates with the target's whole head: 248,320 x 2,560 BF16, 1.27 GB a round, 0.75 ms of its 1.87 (FORMHP-DRAFTCLOCK), whatever the number of sessions. That
// is the memory's bandwidth (cuBLAS 1,669 GB/s, card check), so only fewer bytes help. 105,600 of the tokens hold all but 0.02 to 0.13 % of code and 0.05 % of German text
// (srt/speculative/draft_vocab/qwen38_next_248320.bin.json); an answer in another script asks for the whole head.
//
// ADAPTED from csrc/gemm/bf16_rows.cuh of this repository, itself from csrc/gemm/ml5_w8a16_mmv.cuh and that from Basalt v0.10.0 (a4cfc94), src/kernels/cuda/native_mmvq_mx.cu, MIT,
// copyright (c) 2023-2026 The ggml authors and the Basalt authors; the permission notice is that of csrc/mamba/gdp_prompt_basalt.cuh. Theirs: a block of 16 RT weight rows, its RT x KW warps taking the
// rows' K spans in turn, the fragments of mma m16n8k16 loaded without shared memory by a K permutation both operands share, the warps' partial sums added through shared memory.
// HERE a weight row is named by a list (`order`: the listed rows first, then all the others), and a block has further turns: the tiles behind the list, `listed` tiles apart. There it computes what a
// flagged activation row asks for and writes -inf (what a top-k passes over) for the rest; with nobody asking it reads no weight. The grid is the list's, so the turns cost a barrier-free fill.
#pragma once

#ifndef FLLIPER_KERNEL_CPU_SIM
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cuda_runtime.h>
#endif

#include <cstddef>
#include <cstdint>

namespace bf16picked {

constexpr uint32_t NOBODY2 = 0xFF80FF80u;      // two BF16 -inf

#ifndef FLLIPER_KERNEL_CPU_SIM
__device__ __forceinline__ void ld256(uint32_t* v, const uint8_t* p) {
  asm volatile("ld.global.nc.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
               : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7])
               : "l"(p));
}

/// c += a b on mma.m16n8k16, BF16 operands, fp32 accumulation. a0 .. a3: rows (g, g + 8, g, g + 8), slots (2 t, 2 t, 2 t + 8, 2 t + 8) + {0, 1}.
__device__ __forceinline__ void mma_bf16_k16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint16_t bf16_rn(float v) {
  uint16_t r;
  asm("cvt.rn.bf16.f32 %0, %1;\n" : "=h"(r) : "f"(v));
  return r;
}
#endif

/// Tiles of 16 RT rows: tile i holds the weight rows order[16 RT i ..], and its products go to the columns 16 RT i .. of Y. Block (bx, by): the tiles bx, bx + listed, .. below `all`, for the activation rows
/// [8 CT by, + 8 CT). `whole` [m_rows]: not 0 = this row asks for the tiles behind the list, too.
template <int CT, int RT, int KW, int XS>
__global__ void __launch_bounds__(32 * RT * KW)
picked_kernel(const uint8_t* __restrict__ W, const uint8_t* __restrict__ X, uint16_t* __restrict__ Y, const int32_t* __restrict__ order, const uint8_t* __restrict__ whole, int m_rows, int nspan, int listed,
              int all, int64_t ldx_bytes, int64_t ldy, int64_t ldw_bytes) {
  static_assert(XS == 16 || XS == 8);
  __shared__ float part[RT * KW][CT * 128];
  __shared__ uint32_t asks[CT];                    // 8 rows' bytes as bits
  const int tid = (int) threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rt = RT == 1 ? 0 : wid / KW, kw = RT == 1 ? wid : wid % KW;
  const int col0 = (int) blockIdx.y * (8 * CT);
  if (tid < CT) {                                  // beside the first weights; read behind the barrier of the first turn
    uint32_t v = 0u;
#pragma unroll
    for (int c = 0; c < 8; ++c)
      if (col0 + 8 * tid + c < m_rows) v |= (whole[col0 + 8 * tid + c] != 0 ? 1u : 0u) << c;
    asks[tid] = v;
  }
  const uint8_t* xp[CT];
#pragma unroll
  for (int ct = 0; ct < CT; ++ct) {
    const int c = col0 + 8 * ct + g;
    xp[ct] = X + (int64_t) (c < m_rows ? c : m_rows - 1) * ldx_bytes + 64 * t;  // past the last row: the last row read again, never written
  }
  bool first = true;
#pragma unroll 1
  for (int tile = (int) blockIdx.x; tile < all; tile += listed, first = false) {
    const int row0 = tile * (16 * RT);
    uint32_t asked = 0u;                           // block-uniform: written ahead of the first turn's barrier
    if (!first)
#pragma unroll
      for (int ct = 0; ct < CT; ++ct) asked |= asks[ct];
    if (!first && asked == 0u) {
#pragma unroll 1
      for (int i = tid; i < 16 * CT * RT; i += 32 * RT * KW) {       // 8 columns of a row
        const int c = col0 + i / (2 * RT);
        if (c < m_rows) *reinterpret_cast<uint4*>(Y + (int64_t) c * ldy + row0 + 8 * (i % (2 * RT))) = make_uint4(NOBODY2, NOBODY2, NOBODY2, NOBODY2);
      }
      continue;
    }
    if (!first) __syncthreads();                   // the turn before has read its sums
    const int32_t* who = order + row0 + 16 * rt + g;
    const uint8_t* wa = W + (int64_t) who[0] * ldw_bytes + 64 * t;
    const uint8_t* wb = W + (int64_t) who[8] * ldw_bytes + 64 * t;
    float acc[CT][4] = {};
#pragma unroll 1
    for (int s = kw; s < nspan; s += KW) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {                // the lane's 32 values of the span, 16 at a time
        const int64_t at = 256 * (int64_t) s + 32 * h;
        uint32_t a[8], b[8];
        ld256(a, wa + at);
        ld256(b, wb + at);
        constexpr int JS = XS / 4;                 // MMA steps one activation load serves
#pragma unroll
        for (int q = 0; q < 4 / JS; ++q) {
          uint32_t x[CT][XS / 2];
#pragma unroll
          for (int ct = 0; ct < CT; ++ct) {
            const uint8_t* p = xp[ct] + at + 2 * XS * q;
            if constexpr (XS == 8) {
              const uint4 v = __ldg(reinterpret_cast<const uint4*>(p));
              x[ct][0] = v.x;
              x[ct][1] = v.y;
              x[ct][2] = v.z;
              x[ct][3] = v.w;
            } else {
              ld256(x[ct], p);
            }
          }
#pragma unroll
          for (int i = 0; i < JS; ++i) {
            const int j = q * JS + i;
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) mma_bf16_k16(acc[ct], a[2 * j], b[2 * j], a[2 * j + 1], b[2 * j + 1], x[ct][2 * i], x[ct][2 * i + 1]);
          }
        }
      }
    }
    // the warps' partial sums: fragment q of lane l holds row 8 (q / 2) + g, column 2 t + (q % 2)
#pragma unroll
    for (int ct = 0; ct < CT; ++ct)
#pragma unroll
      for (int q = 0; q < 4; ++q) part[wid][ct * 128 + q * 32 + lane] = acc[ct][q];
    __syncthreads();
#pragma unroll 1
    for (int i = tid; i < RT * CT * 128; i += 32 * RT * KW) {
      const int r = RT == 1 ? 0 : i / (CT * 128), idx = RT == 1 ? i : i % (CT * 128);
      float v = part[r * KW][idx];
#pragma unroll
      for (int w = 1; w < KW; ++w) v += part[r * KW + w][idx];
      const int ln = idx & 31, q = (idx >> 5) & 3, ct = idx >> 7, c = 2 * (ln & 3) + (q & 1);
      const int col = col0 + 8 * ct + c, row = row0 + 16 * r + 8 * (q >> 1) + (ln >> 2);
      if (col < m_rows) Y[(int64_t) col * ldy + row] = first || ((asks[ct] >> c) & 1u) != 0u ? bf16_rn(v) : (uint16_t) (NOBODY2 & 0xFFFFu);
    }
  }
}

}  // namespace bf16picked

#ifndef FLLIPER_KERNEL_CPU_SIM
// ------------------------------------------------------------------------------------------------------------------------------ the launcher
// The variants built (CT, RT, KW, XS); jit_kernel/bf16_rows_picked.py's VARIANTS names the same list (a test holds the two together).
#define BF16_PICKED_VARIANTS                                                                                                        \
  BF16P(1, 1, 20, 16) BF16P(1, 1, 10, 16) BF16P(1, 2, 10, 16) BF16P(1, 4, 5, 16) BF16P(2, 1, 20, 16) BF16P(2, 1, 10, 16)              \
  BF16P(2, 2, 5, 16) BF16P(4, 1, 20, 8) BF16P(4, 2, 5, 8) BF16P(4, 2, 10, 8) BF16P(8, 4, 2, 8) BF16P(8, 2, 4, 8) BF16P(8, 2, 5, 8)

namespace {

uint8_t* bf16_picked_at(tvm::ffi::TensorView t) { return static_cast<uint8_t*>(t.data_ptr()) + t.byte_offset(); }

template <int CT, int RT, int KW, int XS>
void bf16_picked_go(tvm::ffi::TensorView w, tvm::ffi::TensorView x, tvm::ffi::TensorView y, tvm::ffi::TensorView order, tvm::ffi::TensorView whole, int64_t listed) {
  using namespace host;
  const int64_t n = order.size(0), k = w.size(1), m = x.size(0);
  RuntimeCheck(n % (16 * RT) == 0 && listed % (16 * RT) == 0, "bf16_rows_picked: the list and all rows must fill whole row tiles");
  const cudaStream_t st = LaunchKernel::resolve_device(y.device());
  const dim3 grid((unsigned) (listed / (16 * RT)), (unsigned) ((m + 8 * CT - 1) / (8 * CT)));
  bf16picked::picked_kernel<CT, RT, KW, XS><<<grid, dim3(32 * RT * KW), 0, st>>>(
      bf16_picked_at(w), bf16_picked_at(x), reinterpret_cast<uint16_t*>(bf16_picked_at(y)), reinterpret_cast<const int32_t*>(bf16_picked_at(order)), bf16_picked_at(whole), (int) m, (int) (k / 128),
      (int) (listed / (16 * RT)), (int) (n / (16 * RT)), (int64_t) x.stride(0) * 2, (int64_t) y.stride(0), (int64_t) w.stride(0) * 2);
  RuntimeDeviceCheck(cudaGetLastError());
}

/// y [M, N'] BF16: column i = x [M, K] BF16 . the row order[i] of w [N, K] BF16, for i < listed; behind that the same for the rows of x whose byte in `whole` [>= M] is not 0, -inf for the others. By the
/// variant (ct, rt, kw, xs). Alignment: 32 bytes for the rows of w and x (256-bit loads), 16 for y's.
void bf16_rows_picked(tvm::ffi::TensorView w, tvm::ffi::TensorView x, tvm::ffi::TensorView y, tvm::ffi::TensorView order, tvm::ffi::TensorView whole, int64_t listed, int64_t ct, int64_t rt, int64_t kw,
                      int64_t xs) {
  using namespace host;
  const int64_t k = w.size(1), m = x.size(0), n = order.size(0);
  auto bf = [](tvm::ffi::TensorView t) { return t.dtype().code == kDLBfloat && t.dtype().bits == 16 && t.ndim() == 2 && t.stride(1) == 1; };
  RuntimeCheck(w.device().device_type == kDLCUDA && bf(w) && k % 128 == 0, "w: BF16 CUDA rows [N, K], K a multiple of 128");
  RuntimeCheck(bf(x) && x.size(1) == k && m >= 1 && m <= 64, "x: BF16 [1 .. 64, K], unit column stride");
  RuntimeCheck(order.ndim() == 1 && order.dtype().code == kDLInt && order.dtype().bits == 32 && order.stride(0) == 1 && n >= 16, "order: int32 [N'], contiguous");
  RuntimeCheck(whole.ndim() == 1 && whole.dtype().code == kDLUInt && whole.dtype().bits == 8 && whole.stride(0) == 1 && whole.size(0) >= m, "whole: a byte a row of x");
  RuntimeCheck(bf(y) && y.size(0) == m && y.size(1) == n, "y: BF16 [M, N'], unit column stride");
  RuntimeCheck(listed >= 16 && listed <= n, "listed: rows of the list, 16 .. N'");
  RuntimeCheck(((reinterpret_cast<uintptr_t>(bf16_picked_at(w)) | (uintptr_t) (2 * w.stride(0)) | reinterpret_cast<uintptr_t>(bf16_picked_at(x)) | (uintptr_t) (2 * x.stride(0))) & 31) == 0,
               "w / x: rows aligned to 32 bytes");
  RuntimeCheck(((reinterpret_cast<uintptr_t>(bf16_picked_at(y)) | (uintptr_t) (2 * y.stride(0))) & 15) == 0, "y: rows aligned to 16 bytes");
#define BF16P(CT, RT, KW, XS) \
  if (ct == CT && rt == RT && kw == KW && xs == XS) return bf16_picked_go<CT, RT, KW, XS>(w, x, y, order, whole, listed);
  BF16_PICKED_VARIANTS
#undef BF16P
  RuntimeCheck(false, "bf16_rows_picked: this variant is not built");
}

}  // namespace
#endif
