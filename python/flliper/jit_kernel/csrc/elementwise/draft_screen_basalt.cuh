// jit_kernel/csrc/elementwise/draft_screen_basalt.cuh -- nemochonk-1223 (v100; Basalt's kernel, MIT, see below): the approximate scores of the
// drafter's vocabulary from the head's 2-bit copy, the way Basalt reads that copy.
//
// The copy lies so that a warp's 32 lanes read 32 rows' 16 bytes side by side, a block reads its whole tile (32 rows) into registers first, and four warps split a row's length. This
// tree's own kernel (srt/speculative/formhp_mtp_draft_vocab.py) computes the same sums from a planar copy, one dependent load after the other: 95 us a draft row on the 5090, 180 us
// for four (trace of 22.12.), against 24 us in Basalt's profile of 21.12. for the same 65 792 x 3072.
//
// TAKEN OVER from Basalt v0.10.0, commit a4cfc94, MIT, Copyright (c) 2026 Jesús Gulfo:
//   * include/basalt/kernels/head_proxy.cuh, score_tile: the copy's layout, the loads before anything else, the sums (__dp4a of 2-bit levels and int8 codes, a 32-weight group's scale),
//     the shuffles that find a tile's best rows with the lower row first on a tie
// ADAPTED (marked where they stand):
//   * one to four draft rows a launch over ONE read of the copy (Basalt launches once a row); warp r finds row r's best
//   * the draft rows come as int8 codes, a group's scale and scale x sum of codes, all as this tree's _q8_rows_kernel writes them (Basalt: X81 blocks with an fp16 scale)
//   * two rows kept a tile instead of four, no map, no softmax partial: the rows picked from here are scored exactly afterwards, as before
// OURS (flliper, below the copy): the tvm-ffi launcher; launched the PLAIN way (this tree keeps PDL off on sm_12x, jit_kernel/utils.py pdl_on_sm12_opted_in).
//
// MIT License
//
// Copyright (c) 2026 Jesús Gulfo
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::px {
namespace {

constexpr int kTile = 32;    // rows of a tile, one a lane
constexpr int kKeep = 2;     // ADAPTED (Basalt kPer = 4): rows kept of a tile
constexpr int kRows = 4;     // ADAPTED: draft rows of a launch at most, one a warp in the last step

template <int N_IN, int ROWS>
struct alignas(16) ScreenShared {
  int xi[ROWS][N_IN / 4];
  float xs[ROWS][N_IN / 32], xdd[ROWS][N_IN / 32];
  float red[ROWS][4][kTile];
};

// Tile blockIdx.x (32 rows of the copy) by 128 threads: lane = row, a warp a quarter of the row's length. (score_tile, ADAPTED as said above.)
template <int N_IN, int ROWS>
__global__ void __launch_bounds__(128) draft_screen_kernel(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc, const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                                           const float* __restrict__ xsum, int64_t ld_q, int64_t ld_d, int rows, int n_rows, float* __restrict__ cv,
                                                           int64_t* __restrict__ ci, int64_t ld_c) {
  static_assert(N_IN % 256 == 0 && N_IN / 32 <= 128 && ROWS >= 1 && ROWS <= kRows, "rows of whole uint4 quarters, one group a thread, one draft row a warp");
  constexpr int kNw4 = N_IN / 64, NW = kNw4 / 4, NB = N_IN / 32;
  __shared__ ScreenShared<N_IN, ROWS> sh;
  const int tile = (int) blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const size_t base = ((size_t) tile * kNw4 + warp * NW) * kTile + lane;
  uint4 w[NW];
  uint32_t s[NW];
#pragma unroll
  for (int j = 0; j < NW; ++j) {   // the copy first: every load is under way before the first is used
    w[j] = __ldcs(wq + base + (size_t) j * kTile);
    s[j] = __ldcs(sc + base + (size_t) j * kTile);
  }
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    if (r >= rows) break;
    const int* q = reinterpret_cast<const int*>(xq + (size_t) r * ld_q);
    for (int i = tid; i < N_IN / 4; i += 128) sh.xi[r][i] = q[i];
    if (tid < NB) {
      sh.xdd[r][tid] = xd[(size_t) r * ld_d + tid];
      sh.xs[r][tid] = xsum[(size_t) r * ld_d + tid];
    }
  }
  __syncthreads();
  float acc[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
#pragma unroll
  for (int j = 0; j < NW; ++j) {
    const int w4 = warp * NW + j;
    const uint32_t ww[4] = {w[j].x, w[j].y, w[j].z, w[j].w};
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int g = 2 * w4 + h;
      const float sg = __half2float(__ushort_as_half((unsigned short) (h ? (s[j] >> 16) : (s[j] & 0xffff))));
#pragma unroll
      for (int r = 0; r < ROWS; ++r) {
        if (r >= rows) break;
        int P = 0;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const uint32_t v = ww[2 * h + c];
          const int4 x0 = *reinterpret_cast<const int4*>(&sh.xi[r][g * 8 + c * 4]);
          P = __dp4a((int) (v & 0x03030303u), x0.x, P);
          P = __dp4a((int) ((v >> 2) & 0x03030303u), x0.y, P);
          P = __dp4a((int) ((v >> 4) & 0x03030303u), x0.z, P);
          P = __dp4a((int) ((v >> 6) & 0x03030303u), x0.w, P);
        }
        acc[r] += sg * (sh.xdd[r][g] * (float) P - 1.5f * sh.xs[r][g]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < ROWS; ++r) sh.red[r][warp][lane] = acc[r];
  __syncthreads();
  if (warp >= ROWS || warp >= rows) return;
  const int row = tile * kTile + lane;
  float v = sh.red[warp][0][lane] + sh.red[warp][1][lane] + sh.red[warp][2][lane] + sh.red[warp][3][lane];
  if (row >= n_rows) v = __int_as_float(0xff800000);
#pragma unroll
  for (int k = 0; k < kKeep; ++k) {
    float bv = v;
    int bi = lane;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) {
      cv[(size_t) warp * ld_c + tile * kKeep + k] = bv;
      ci[(size_t) warp * ld_c + tile * kKeep + k] = tile * kTile + bi;
    }
    if (lane == bi) v = __int_as_float(0xff800000);
  }
}

}  // namespace
}  // namespace basalt::kernels::px

// ---- OURS: the launcher -----------------------------------------------------------------------------------------------------------------------------------
namespace {

template <typename T>
T* at(tvm::ffi::TensorView t) {   // the view's first element (a DLPack view may carry its offset in byte_offset)
  return reinterpret_cast<T*>(static_cast<char*>(t.data_ptr()) + t.byte_offset());
}

void check_2d(tvm::ffi::TensorView t, int code, int bits, int64_t rows, int64_t cols, const char* what) {
  using namespace host;
  RuntimeCheck(t.device().device_type == kDLCUDA && t.dtype().code == code && t.dtype().bits == bits && t.ndim() == 2 && t.size(0) == rows && t.size(1) == cols &&
               (cols <= 1 || t.stride(1) == 1), what);
}

/// The two best approximate scores of every 32 rows of the 2-bit copy for each draft row, the lower row first on a tie, -inf behind `n_rows`.
/// `wq` int32 [tiles, H / 64, 32, 4], `sc` int32 [tiles, H / 64, 32] (jit_kernel.draft_screen_basalt.pack); `xq` int8 [rows, H], `xd` / `xsum` float32 [rows, H / 32] (a group's scale,
/// scale x sum of its codes); `cv` float32 and `ci` int64 [rows, 2 x tiles]. Four draft rows share one read of the copy.
void draft_screen(tvm::ffi::TensorView wq, tvm::ffi::TensorView sc, tvm::ffi::TensorView xq, tvm::ffi::TensorView xd, tvm::ffi::TensorView xsum, int64_t n_rows, tvm::ffi::TensorView cv,
                  tvm::ffi::TensorView ci) {
  using namespace host;
  namespace px = basalt::kernels::px;
  RuntimeCheck(wq.ndim() == 4 && wq.size(2) == px::kTile && wq.size(3) == 4 && wq.is_contiguous() && wq.dtype().bits == 32, "wq must be int32 [tiles, H / 64, 32, 4]");
  const int64_t tiles = wq.size(0), h = wq.size(1) * 64, rows = xq.size(0);
  RuntimeCheck(sc.ndim() == 3 && sc.size(0) == tiles && sc.size(1) == wq.size(1) && sc.size(2) == px::kTile && sc.is_contiguous() && sc.dtype().bits == 32,
               "sc must be int32 [tiles, H / 64, 32]");
  RuntimeCheck(n_rows > (tiles - 1) * px::kTile && n_rows <= tiles * px::kTile, "n_rows must end in the last tile");
  check_2d(xq, kDLInt, 8, rows, h, "xq must be int8 [rows, H], unit column stride");
  check_2d(xd, kDLFloat, 32, rows, h / 32, "xd must be float32 [rows, H / 32], unit column stride");
  check_2d(xsum, kDLFloat, 32, rows, h / 32, "xsum must be float32 [rows, H / 32], unit column stride");
  check_2d(cv, kDLFloat, 32, rows, tiles * px::kKeep, "cv must be float32 [rows, 2 x tiles], unit column stride");
  check_2d(ci, kDLInt, 64, rows, tiles * px::kKeep, "ci must be int64 [rows, 2 x tiles], unit column stride");
  RuntimeCheck(xd.stride(0) == xsum.stride(0) && cv.stride(0) == ci.stride(0), "xd and xsum, cv and ci must share their row strides");
  // a block copies the codes as words and the copy as uint4: a torch allocation's rows are aligned for both
  RuntimeCheck(reinterpret_cast<uintptr_t>(at<char>(wq)) % 16 == 0 && reinterpret_cast<uintptr_t>(at<char>(xq)) % 4 == 0 && xq.stride(0) % 4 == 0, "wq must be 16-byte, xq's rows 4-byte aligned");
  if (rows <= 0) return;
  const cudaStream_t st = LaunchKernel::resolve_device(xq.device());
  const auto go = [&](auto kernel, int64_t r0, int n) {
    kernel<<<dim3((unsigned) tiles), dim3(128), 0, st>>>(at<const uint4>(wq), at<const uint32_t>(sc), at<const int8_t>(xq) + r0 * xq.stride(0), at<const float>(xd) + r0 * xd.stride(0),
                                                        at<const float>(xsum) + r0 * xsum.stride(0), (int64_t) xq.stride(0), (int64_t) xd.stride(0), n, (int) n_rows,
                                                        at<float>(cv) + r0 * cv.stride(0), at<int64_t>(ci) + r0 * ci.stride(0), (int64_t) cv.stride(0));
  };
  const auto width = [&](auto one, auto two, auto four) {
    for (int64_t r0 = 0; r0 < rows; r0 += px::kRows) {
      const int n = (int) (rows - r0 < px::kRows ? rows - r0 : px::kRows);
      if (n == 1) go(one, r0, n);
      else if (n == 2) go(two, r0, n);
      else go(four, r0, n);
    }
  };
  if (h == 2048) width(px::draft_screen_kernel<2048, 1>, px::draft_screen_kernel<2048, 2>, px::draft_screen_kernel<2048, 4>);
  else if (h == 3072) width(px::draft_screen_kernel<3072, 1>, px::draft_screen_kernel<3072, 2>, px::draft_screen_kernel<3072, 4>);
  else if (h == 4096) width(px::draft_screen_kernel<4096, 1>, px::draft_screen_kernel<4096, 2>, px::draft_screen_kernel<4096, 4>);
  else RuntimeCheck(false, "draft_screen: rows of 2048, 3072 or 4096 values");
  RuntimeDeviceCheck(cudaGetLastError());
}

}  // namespace
