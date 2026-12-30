// pd-v100 1223 (and every BF16 matrix of a decode round beside it): BF16 weight rows [N, K] x at most 64 BF16 activation rows on tensor cores, the
// weights streamed from memory straight into registers.
//
// ADAPTED from csrc/gemm/ml5_w8a16_mmv.cuh of this repository (nemochonk-1222), itself adapted from Basalt v0.10.0 (a4cfc94) src/kernels/cuda/native_mmvq_mx.cu (MIT, copyright (c) 2023-2026 The ggml authors and
// the Basalt authors; the permission notice is that of csrc/mamba/gdp_prompt_basalt.cuh). The mechanism is theirs: a block of 16 RT weight rows, its RT x KW warps taking the rows' K spans in turn, the fragments
// of mma m16n8k16 loaded without shared memory by a K permutation both operands share, the warps' partial sums added through shared memory. HERE the weight is BF16 as it lies in memory: a lane's 32 values of a
// span are two 256-bit loads a row, and nothing is decoded.
//
// K PERMUTATION: a span is 128 K values, lane t (= lane & 3) holds the span's 32-block t. MMA step j (0 .. 7) takes the lane's values 4 j .. 4 j + 3 in the fragment slots 2 t, 2 t + 1 (values 4 j, 4 j + 1) and
// 2 t + 8, 2 t + 9 (values 4 j + 2, 4 j + 3): the same K values from both operands, so the product is the exact dot up to the order of the fp32 sums; one BF16 rounding at the end.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace bf16rows {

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

/// Weight rows [16 RT bx, + 16 RT) times activation rows [8 CT by, + 8 CT): RT row tiles x KW warps, warp (rt, kw) takes the spans kw, kw + KW, ... XS: the K values one activation load brings (16 or 8).
template <int CT, int RT, int KW, int XS>
__global__ void __launch_bounds__(32 * RT * KW)
rows_kernel(const uint8_t* __restrict__ W, const uint8_t* __restrict__ X, uint16_t* __restrict__ Y, int m_rows, int nspan, int64_t ldx_bytes, int64_t ldy, int64_t ldw_bytes) {
  static_assert(XS == 16 || XS == 8);
  __shared__ float part[RT * KW][CT * 128];
  const int tid = (int) threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rt = RT == 1 ? 0 : wid / KW, kw = RT == 1 ? wid : wid % KW;
  const int row0 = (int) blockIdx.x * (16 * RT), col0 = (int) blockIdx.y * (8 * CT);
  const uint8_t* wa = W + (int64_t) (row0 + 16 * rt + g) * ldw_bytes + 64 * t;
  const uint8_t* wb = wa + 8 * ldw_bytes;
  const uint8_t* xp[CT];
#pragma unroll
  for (int ct = 0; ct < CT; ++ct) {
    const int c = col0 + 8 * ct + g;
    xp[ct] = X + (int64_t) (c < m_rows ? c : m_rows - 1) * ldx_bytes + 64 * t;  // past the last row: the last row read again, never written
  }
  float acc[CT][4] = {};
#pragma unroll 1
  for (int s = kw; s < nspan; s += KW) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {                 // the lane's 32 values of the span, 16 at a time
      const int64_t at = 256 * (int64_t) s + 32 * h;
      uint32_t a[8], b[8];
      ld256(a, wa + at);
      ld256(b, wb + at);
      constexpr int JS = XS / 4;                  // MMA steps one activation load serves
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
    const int ln = idx & 31, q = (idx >> 5) & 3, ct = idx >> 7;
    const int col = col0 + 8 * ct + 2 * (ln & 3) + (q & 1), row = row0 + 16 * r + 8 * (q >> 1) + (ln >> 2);
    if (col < m_rows) Y[(int64_t) col * ldy + row] = bf16_rn(v);
  }
}

}  // namespace bf16rows

// ------------------------------------------------------------------------------------------------------------------------------ the launcher
// The variants built (CT, RT, KW, XS); jit_kernel/bf16_rows.py's VARIANTS names the same list (a test holds the two together).
#define BF16_ROWS_VARIANTS                                                                                                                                                  \
  BF16R(1, 1, 4, 16) BF16R(1, 1, 5, 16) BF16R(1, 1, 8, 16) BF16R(1, 1, 10, 16) BF16R(1, 1, 12, 16) BF16R(1, 1, 16, 16) BF16R(1, 1, 20, 16) BF16R(1, 1, 24, 16)          \
  BF16R(1, 2, 4, 16) BF16R(1, 2, 5, 16) BF16R(1, 2, 10, 16) BF16R(1, 4, 5, 16)                                                                                            \
  BF16R(2, 1, 5, 16) BF16R(2, 1, 10, 16) BF16R(2, 1, 20, 16) BF16R(2, 2, 4, 16) BF16R(2, 2, 5, 16)                                                                        \
  BF16R(4, 1, 5, 8) BF16R(4, 1, 10, 8) BF16R(4, 1, 20, 8) BF16R(4, 2, 4, 8) BF16R(4, 2, 5, 8) BF16R(4, 2, 10, 8)                                                          \
  BF16R(8, 1, 10, 8) BF16R(8, 2, 4, 8) BF16R(8, 2, 5, 8) BF16R(8, 4, 2, 8)

namespace {

uint8_t* bf16_rows_at(tvm::ffi::TensorView t) { return static_cast<uint8_t*>(t.data_ptr()) + t.byte_offset(); }

template <int CT, int RT, int KW, int XS>
void bf16_rows_go(tvm::ffi::TensorView w, tvm::ffi::TensorView x, tvm::ffi::TensorView y) {
  using namespace host;
  const int64_t n = w.size(0), k = w.size(1), m = x.size(0);
  RuntimeCheck(n % (16 * RT) == 0, "bf16_rows: the weight's rows must fill whole row tiles");
  const cudaStream_t st = LaunchKernel::resolve_device(y.device());
  const dim3 grid((unsigned) (n / (16 * RT)), (unsigned) ((m + 8 * CT - 1) / (8 * CT)));
  bf16rows::rows_kernel<CT, RT, KW, XS><<<grid, dim3(32 * RT * KW), 0, st>>>(
      bf16_rows_at(w), bf16_rows_at(x), reinterpret_cast<uint16_t*>(bf16_rows_at(y)), (int) m, (int) (k / 128), (int64_t) x.stride(0) * 2, (int64_t) y.stride(0), (int64_t) w.stride(0) * 2);
  RuntimeDeviceCheck(cudaGetLastError());
}

/// y [M, N] BF16 = x [M, K] BF16 x W^T, W [N, K] BF16 rows, by the variant (ct, rt, kw, xs). Alignment: 32 bytes for the rows of W and x (256-bit loads).
void bf16_rows(tvm::ffi::TensorView w, tvm::ffi::TensorView x, tvm::ffi::TensorView y, int64_t ct, int64_t rt, int64_t kw, int64_t xs) {
  using namespace host;
  const int64_t n = w.size(0), k = w.size(1), m = x.size(0);
  auto bf = [](tvm::ffi::TensorView t) { return t.dtype().code == kDLBfloat && t.dtype().bits == 16 && t.ndim() == 2 && t.stride(1) == 1; };
  RuntimeCheck(w.device().device_type == kDLCUDA && bf(w) && k % 128 == 0, "w: BF16 CUDA rows [N, K], K a multiple of 128");
  RuntimeCheck(bf(x) && x.size(1) == k && m >= 1 && m <= 64, "x: BF16 [1 .. 64, K], unit column stride");
  RuntimeCheck(bf(y) && y.size(0) == m && y.size(1) == n, "y: BF16 [M, N], unit column stride");
  RuntimeCheck(((reinterpret_cast<uintptr_t>(bf16_rows_at(w)) | (uintptr_t) (2 * w.stride(0)) | reinterpret_cast<uintptr_t>(bf16_rows_at(x)) | (uintptr_t) (2 * x.stride(0))) & 31) == 0,
               "w / x: rows aligned to 32 bytes");
#define BF16R(CT, RT, KW, XS) \
  if (ct == CT && rt == RT && kw == KW && xs == XS) return bf16_rows_go<CT, RT, KW, XS>(w, x, y);
  BF16_ROWS_VARIANTS
#undef BF16R
  RuntimeCheck(false, "bf16_rows: this variant is not built");
}

}  // namespace
