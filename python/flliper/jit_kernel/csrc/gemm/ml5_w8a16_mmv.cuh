// nemochonk-1222 (v100 W8A16, the decode window's W8A16 product at W8A8's level): MXFP8 weight rows (E4M3 codes [N, K] row-major,
// UE8M0 block scales in the 128x4 blocked layout) x at most 64 BF16 activation rows on tensor cores, the weights streamed from memory straight
// into registers.
//
// ADAPTED from Basalt v0.10.0 (a4cfc94) src/kernels/cuda/native_mmvq_mx.cu, mx_mmvq_stage / launch<46> (MIT, copyright (c) 2023-2026 The ggml
// authors and the Basalt authors; the permission notice is that of csrc/mamba/gdp_prompt_basalt.cuh). Basalt's mechanism: a block of 16 weight
// rows, its warps taking the rows' K spans in turn; the weight fragments of mma m16n8k16 loaded without shared memory by a K permutation both
// operands share; the number of warps a block fitted to the card's SMs; the warps' partial sums added through shared memory. OURS:
//   (1) the activations are BF16 rows read as they are (Basalt: Q8_1 int8 -- the rule here is 16-bit activations);
//   (2) this repository's storage (codes in whole rows, the scales apart): a lane reads 32 contiguous codes = one 32-block with ONE 256-bit load;
//   (3) the block's scale goes into the decode's one multiply, exact in BF16, so the MMAs chain in fp32 over all K.
//
// K PERMUTATION: a span is 128 K values, lane t (= lane & 3) holds the span's 32-block t. MMA step j (0 .. 7) takes the lane's codes 4 j .. 4 j + 3
// in the fragment slots 2 t, 2 t + 1 (codes 4 j, 4 j + 1) and 2 t + 8, 2 t + 9 (codes 4 j + 2, 4 j + 3): the same K values from both operands, so
// the product is the exact dot up to the order of the fp32 sums.
// DECODE: sign | (code & 0x7f) << 4 read as BF16 is the code's value * 2^-120 for EVERY code (E4M3's subnormal codes fall on BF16's subnormals), so
// value * 2^(S - 127) = that * 2^(S - 7): one packed BF16 multiply, exact for scale bytes S <= 134 (a block of magnitudes up to 448 * 2^7).
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ml5w16 {

__device__ __forceinline__ void ld256(uint32_t (&v)[8], const uint8_t* p) {
  asm volatile("ld.global.nc.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
               : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7])
               : "l"(p));
}

__device__ __forceinline__ uint32_t mul_bf16x2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

/// Two E4M3 codes of w (HI = 0: bytes 0, 1; HI = 1: bytes 2, 3) as a BF16 pair times 2^(S - 127); sc = scale_pair(S).
template <int HI>
__device__ __forceinline__ uint32_t dec2(uint32_t w, uint32_t sc) {
  const uint32_t p = __byte_perm(w, 0u, HI ? 0x4342u : 0x4140u);
  return mul_bf16x2(((p << 4) & 0x07F007F0u) | ((p << 8) & 0x80008000u), sc);
}
__device__ __forceinline__ uint32_t scale_pair(uint32_t s) {
  return ((s + 120u) << 7) * 0x10001u;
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

/// Weight rows [16 RT bx, + 16 RT) times activation rows [8 CT by, + 8 CT): RT row tiles x KW warps, warp (rt, kw) takes the spans kw, kw + KW, ...
/// XS: the K values of a lane's 32 one activation load brings (32: both halves at once; 16; 8 -- the registers of the wide column tiles).
template <int CT, int RT, int KW, int XS>
__global__ void __launch_bounds__(32 * RT * KW)
mmv_kernel(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const uint8_t* __restrict__ X, uint16_t* __restrict__ Y, int m_rows,
           int nspan, int64_t ldx_bytes, int64_t ldy, int64_t ldw) {
  static_assert(XS == 32 || XS == 16 || XS == 8);
  __shared__ float part[RT * KW][CT * 128];
  const int tid = (int) threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rt = RT == 1 ? 0 : wid / KW, kw = RT == 1 ? wid : wid % KW;
  const int row0 = (int) blockIdx.x * (16 * RT), ra = row0 + 16 * rt + g, rb = ra + 8, col0 = (int) blockIdx.y * (8 * CT);
  const uint8_t* wa = W + (int64_t) ra * ldw + 32 * t;
  const uint8_t* wb = wa + 8 * ldw;
  // the scale byte of (row r, 32-block 4 s + t): block row r / 128, block column s (512 bytes each), inside it [r % 32][(r % 128) / 32][t]
  const uint8_t* sa = S + (int64_t) (ra >> 7) * nspan * 512 + (ra & 31) * 16 + ((ra & 127) >> 5) * 4 + t;
  const uint8_t* sb = S + (int64_t) (rb >> 7) * nspan * 512 + (rb & 31) * 16 + ((rb & 127) >> 5) * 4 + t;
  const uint8_t* xp[CT];
#pragma unroll
  for (int ct = 0; ct < CT; ++ct) {
    const int c = col0 + 8 * ct + g;
    xp[ct] = X + (int64_t) (c < m_rows ? c : m_rows - 1) * ldx_bytes + 64 * t;  // past the last row: the last row read again, never written
  }
  float acc[CT][4] = {};
#pragma unroll 1
  for (int s = kw; s < nspan; s += KW) {
    uint32_t a[8], b[8];
    ld256(a, wa + 128 * (int64_t) s);
    ld256(b, wb + 128 * (int64_t) s);
    const uint32_t ea = __ldg(sa + 512 * (int64_t) s), eb = __ldg(sb + 512 * (int64_t) s);
    constexpr int JS = XS / 4;  // MMA steps one activation load serves
#pragma unroll
    for (int h = 0; h < 8 / JS; ++h) {
      uint32_t x[CT][XS / 2];
#pragma unroll
      for (int ct = 0; ct < CT; ++ct) {
        const uint8_t* p = xp[ct] + 256 * (int64_t) s + 2 * XS * h;
        if constexpr (XS == 8) {
          const uint4 q = __ldg(reinterpret_cast<const uint4*>(p));
          x[ct][0] = q.x;
          x[ct][1] = q.y;
          x[ct][2] = q.z;
          x[ct][3] = q.w;
        } else {
#pragma unroll
          for (int u = 0; u < XS / 16; ++u) ld256(reinterpret_cast<uint32_t(&)[8]>(x[ct][8 * u]), p + 32 * u);
        }
      }
      const uint32_t sca = scale_pair(ea), scb = scale_pair(eb);
#pragma unroll
      for (int i = 0; i < JS; ++i) {
        const int j = h * JS + i;
        const uint32_t a0 = dec2<0>(a[j], sca), a1 = dec2<0>(b[j], scb), a2 = dec2<1>(a[j], sca), a3 = dec2<1>(b[j], scb);
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) mma_bf16_k16(acc[ct], a0, a1, a2, a3, x[ct][2 * i], x[ct][2 * i + 1]);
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

}  // namespace ml5w16

// ------------------------------------------------------------------------------------------------------------------------------ the launcher
// The variants built (CT, RT, KW, XS); jit_kernel/ml5_w8a16_mmv.py's VARIANTS names the same list (a test holds the two together).
#define ML5_MMV_VARIANTS                                                                                         \
  ML5_MMV(1, 1, 4, 32) ML5_MMV(1, 1, 8, 32) ML5_MMV(1, 1, 12, 32) ML5_MMV(1, 1, 24, 32) ML5_MMV(2, 1, 12, 32)   \
  ML5_MMV(2, 2, 4, 32) ML5_MMV(2, 2, 8, 32) ML5_MMV(2, 4, 2, 32) ML5_MMV(4, 1, 12, 16) ML5_MMV(4, 1, 16, 8)     \
  ML5_MMV(4, 2, 8, 16) ML5_MMV(4, 8, 2, 16) ML5_MMV(8, 2, 4, 8)

namespace {

uint8_t* ml5_mmv_at(tvm::ffi::TensorView t) {  // the view's first element (a DLPack view may carry its offset in byte_offset)
  return static_cast<uint8_t*>(t.data_ptr()) + t.byte_offset();
}

template <int CT, int RT, int KW, int XS>
void ml5_mmv_go(tvm::ffi::TensorView codes, tvm::ffi::TensorView sw, tvm::ffi::TensorView x, tvm::ffi::TensorView y) {
  using namespace host;
  const int64_t n = codes.size(0), k = codes.size(1), m = x.size(0);
  RuntimeCheck(n % (16 * RT) == 0, "ml5_w8a16_mmv: the weight's rows must fill whole row tiles");
  const cudaStream_t st = LaunchKernel::resolve_device(y.device());
  const dim3 grid((unsigned) (n / (16 * RT)), (unsigned) ((m + 8 * CT - 1) / (8 * CT)));
  ml5w16::mmv_kernel<CT, RT, KW, XS><<<grid, dim3(32 * RT * KW), 0, st>>>(
      ml5_mmv_at(codes), ml5_mmv_at(sw), ml5_mmv_at(x), reinterpret_cast<uint16_t*>(ml5_mmv_at(y)), (int) m, (int) (k / 128),
      (int64_t) x.stride(0) * 2, (int64_t) y.stride(0), (int64_t) codes.stride(0));
  RuntimeDeviceCheck(cudaGetLastError());
}

/// y [M, N] BF16 = x [M, K] BF16 x W^T, W the MXFP8 weight (codes uint8 [N, K], sw its blocked scale bytes), by the variant (ct, rt, kw, xs).
/// Alignment: 32 bytes for the rows of codes and x (256-bit loads).
void ml5_w8a16_mmv(tvm::ffi::TensorView codes, tvm::ffi::TensorView sw, tvm::ffi::TensorView x, tvm::ffi::TensorView y, int64_t ct, int64_t rt,
                   int64_t kw, int64_t xs) {
  using namespace host;
  const int64_t n = codes.size(0), k = codes.size(1), m = x.size(0);
  RuntimeCheck(codes.device().device_type == kDLCUDA && codes.ndim() == 2 && codes.dtype().bits == 8 && codes.stride(1) == 1, "codes: 8-bit CUDA rows");
  RuntimeCheck(k % 128 == 0 && sw.dtype().bits == 8 && sw.is_contiguous() && sw.size(0) >= (n + 127) / 128 * 128 * (k / 32),
               "sw: the 128x4 blocked scale bytes of codes, K a multiple of 128");
  RuntimeCheck(x.dtype().code == kDLBfloat && x.dtype().bits == 16 && x.ndim() == 2 && x.size(1) == k && x.stride(1) == 1 && m >= 1 && m <= 64,
               "x: BF16 [1 .. 64, K], unit column stride");
  RuntimeCheck(y.dtype().code == kDLBfloat && y.dtype().bits == 16 && y.ndim() == 2 && y.size(0) == m && y.size(1) == n && y.stride(1) == 1,
               "y: BF16 [M, N], unit column stride");
  RuntimeCheck(((reinterpret_cast<uintptr_t>(ml5_mmv_at(codes)) | (uintptr_t) codes.stride(0) | reinterpret_cast<uintptr_t>(ml5_mmv_at(x)) |
                 (uintptr_t) (2 * x.stride(0))) & 31) == 0, "codes / x: rows aligned to 32 bytes");
#define ML5_MMV(CT, RT, KW, XS) \
  if (ct == CT && rt == RT && kw == KW && xs == XS) return ml5_mmv_go<CT, RT, KW, XS>(codes, sw, x, y);
  ML5_MMV_VARIANTS
#undef ML5_MMV
  RuntimeCheck(false, "ml5_w8a16_mmv: this variant is not built");
}

}  // namespace
