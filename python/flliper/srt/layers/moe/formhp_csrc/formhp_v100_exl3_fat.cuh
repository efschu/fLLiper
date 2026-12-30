// SPDX-License-Identifier: Apache-2.0
//
// formhp_v100_exl3_fat.cuh (v100-1224): up to 64 rows of ONE expert for ONE decoding of its weights, on the Tesla V100 (sm_70).
//
// WHY. x_gemv_runs_kernel decodes an expert's strip anew for every EIGHT rows. In a prompt of the 422B a V100 gets about 41 rows an expert and sub-chunk (one run, 65 passes of
// 4 081 rows): the same 22 million 3-bit weights are taken apart five to six times, 8 us a (row, expert) pair against 1.9 on a 3080, whose kernel (ExLlamaV3, exl3_moe) decodes once for up to 256
// rows -- and the 5090 waits for the two V100s 1.6 of a pass's 2.64 s. Taking a weight apart costs about 13 instructions, multiplying it with eight more rows less than one.
//
// WHAT COMES FROM WHERE.
//   * The plan -- a k-tile is decoded once, then a loop over blocks of rows multiplies it, each block's sums in registers of its own: exl3_fat_gemm, Mia's AI Lab,
//     GLM-5.3-Flash-EXL3-2x-DGX-Sparks, overlay/exl3_fat_gemm.cu at commit 4b8d3c7, Copyright (c) 2026 Mia's AI Lab, MIT License (its text at the end of this file).
//   * The bit windows, the decoding, the lanes' rows and columns: x_gemv_runs_kernel as it stands (1Cat-vLLM, Apache-2.0; formhp_v100_exl3_kernels.cuh names every change).
// WHAT COULD NOT BE TAKEN. The model multiplies with mma.m16n8k16 (sm_80) from operands it stages in shared memory and reads with ldmatrix (sm_75); the V100 has neither (PTX ISA, Target ISA Notes of mma
// and ldmatrix). Here a block of rows is the 8 rows of mma.m8n8k4, which the same manual calls optimized for sm_70, and a lane loads its own row's 16 activations straight into registers.
//
// THE NUMBERS: the same decoding, fp16 operands and fp32 sums as in x_gemv_runs_kernel. They are held against that kernel by the tolerance contract (formhp_tolerance), in the tests and on the card.
#ifndef FORMHP_V100_EXL3_FAT_CUH
#define FORMHP_V100_EXL3_FAT_CUH

#include "formhp_v100_exl3_kernels.cuh"

namespace formhp_v100x {

// ---- what the card has (CUDA C++ Programming Guide 12.9, Table 28 and 17.6.4, compute capability 7.0), and what a block of this kernel takes of it. The compiler's own figure for the registers is held against
// fat_regs_most by test_v100_exl3_fat_1224 (ptxas -v).
constexpr int kV100RegsPerSm = 65536;           // 32-bit registers
constexpr int kV100RegsPerThread = 255;
constexpr int kV100SharedPerSm = 96 * 1024;     // bytes
constexpr int kV100SharedStatic = 48 * 1024;    // of a block's __shared__ arrays; more is dynamic and asked for by name
constexpr int kFatPrefetch = 4;                 // k-tiles whose weight words are in flight per warp
constexpr int kFatAhead = 4;                    // blocks of 8 rows whose activations are in flight while a tile is decoded
constexpr int kFatThreads = kWarps * 32;
constexpr int kFatShared = kWarps * 8 * 32 * 4; // the warps' parts of ONE block of rows, used again for the next
constexpr int fat_blocks_per_sm(int groups) { return groups > 4 ? 2 : 3; }               // so many blocks at once: 8 or 12 warps, 2 or 3 a scheduler, cover the wait for memory
constexpr int fat_regs_most(int groups) {                                                 // registers a thread may take for it (given out in eights)
  return kV100RegsPerSm / (kFatThreads * fat_blocks_per_sm(groups)) / 8 * 8 < kV100RegsPerThread ? kV100RegsPerSm / (kFatThreads * fat_blocks_per_sm(groups)) / 8 * 8 : kV100RegsPerThread;
}
static_assert(kFatShared <= kV100SharedStatic && kFatShared * 3 <= kV100SharedPerSm, "the sums of one block of rows do not fit a V100");
static_assert(fat_regs_most(4) == 168 && fat_regs_most(8) == 255, "the figures formhp_v100_exl3.FAT_REGS names");

#ifndef FORMHP_HOST_SIM
// a k-tile's 16 activations of one row: 8 words of two fp16 (p: 16-byte aligned -- a slot's row begins at a multiple of 256 bytes, the launch checks the base)
__device__ __forceinline__ void x_ld8(const uint16_t* __restrict__ p, uint32_t (&a)[8]) {
  const uint4 l = *reinterpret_cast<const uint4*>(p), h = *reinterpret_cast<const uint4*>(p + 8);
  a[0] = l.x;
  a[1] = l.y;
  a[2] = l.z;
  a[3] = l.w;
  a[4] = h.x;
  a[5] = h.y;
  a[6] = h.z;
  a[7] = h.w;
}
#endif

// The B operands of one 16-row k-tile of this lane's column (x_tile_mma's decoding): run u holds the tile's rows 2u, 2u + 1, 2u + 8, 2u + 9.
template <int KH, int CB>
__device__ __forceinline__ void x_decode_tile(uint32_t (&b)[4][2], const XLaneWords<KH>& lw, const XWindow<KH>& win) {
  const int o0 = win.o & 31;
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    constexpr int kStep = 4 * KH;
    const int ml = (kStep * u) >> 5, ol = (kStep * u) & 31;
    const int ou = o0 + ol;
    const bool carry = ou >= 32;
    x_decode_run<KH, CB, 4>(carry ? lw.w[ml + 1] : lw.w[ml], carry ? lw.w[ml + 2] : lw.w[ml + 1], ou & 31, b[u]);
  }
}

__device__ __forceinline__ void x_block_mma(float (&d)[8], const uint32_t (&a)[8], const uint32_t (&b)[4][2]) {
#pragma unroll
  for (int u = 0; u < 4; ++u) FORMHP_SM70_MMA_8N8K4(d, a[u], a[u + 4], b[u][0], b[u][1]);
}

// Grid (n / 32, R or 2 R), block kWarps warps, each a k-slice. Run r = up to 8 G slots that route to ONE local expert: runs[8 G r + j] = slot or -1, filled from j = 0 on; run_loc[r] = the expert's local
// slot, -1 = an unused run (formhp_v100_exl3.build_runs). Blocks r >= R: the second projection of a fused gate + up launch, as in x_gemv_runs_kernel.
template <int KH, int CB, int G>
__global__ void x_gemv_fat_kernel(const uint32_t* __restrict__ trellis, long long slot_words, long long off2_words, const int32_t* __restrict__ runs, const int32_t* __restrict__ run_loc,
                                  const uint16_t* __restrict__ x, float* __restrict__ y, int k, int n, int ktiles_per_warp, int R, const uint16_t* __restrict__ x2, float* __restrict__ y2) {
  static_assert(G > kFatAhead / 2 && G <= 2 * kFatAhead, "blocks of 8 rows a run");
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int r = blockIdx.y;
  long long off = 0;
  if (r >= R) {
    r -= R;
    off = off2_words;
    x = x2;
    y = y2;
  }
  const int loc = run_loc[r];
  if (loc < 0) return;                                  // an unused run: the whole block leaves
  const int32_t* __restrict__ slots = runs + static_cast<long long>(r) * (8 * G);
  int ng = 1;                                           // the blocks of rows this run fills: a block has a slot if its first row has one
#pragma unroll
  for (int g = 1; g < G; ++g)
    if (slots[8 * g] >= 0) ng = g + 1;
  const int n0 = blockIdx.x * 32;
  const int q = (lane >> 2) & 3;
  const int row = (lane >> 4) * 4 + lane % 4;           // this lane's A row in every block of rows; its B column is 8 q + row
  const int nw = 8 * q + row;
  const int t = nw >> 4, c = nw & 15;
  const int tk0 = warp * ktiles_per_warp;
  constexpr int kTW = 4 * KH;
  const int ntiles = n >> 4;
  const uint32_t* tr = trellis + static_cast<long long>(loc) * slot_words + off + static_cast<long long>(n0 >> 4) * kTW;
  const long long tk_step = static_cast<long long>(ntiles) * kTW;
  const uint16_t* xr[G];                                // an empty row multiplies slot 0's activations: its sums go nowhere (the rows of an mma are independent)
#pragma unroll
  for (int g = 0; g < G; ++g) {
    const int s = g < ng ? slots[8 * g + row] : 0;
    xr[g] = x + static_cast<long long>(s >= 0 ? s : 0) * k + static_cast<long long>(tk0) * 16;
  }
  XWindow<KH> win(t, c);

  float d[G][8];
#pragma unroll
  for (int g = 0; g < G; ++g)
#pragma unroll
    for (int i = 0; i < 8; ++i) d[g][i] = 0.f;
  for (int it0 = 0; it0 < ktiles_per_warp; it0 += kFatPrefetch) {
    XLaneWords<KH> lw[kFatPrefetch];
#pragma unroll
    for (int p = 0; p < kFatPrefetch; ++p) {
      if (it0 + p < ktiles_per_warp) {
        lw[p].load(tr + (tk0 + it0 + p) * tk_step, win);
      } else {
        lw[p].zero();
      }
    }
#pragma unroll
    for (int p = 0; p < kFatPrefetch; ++p) {
      if (it0 + p >= ktiles_per_warp) break;
      const int at = (it0 + p) * 16;
      uint32_t a[kFatAhead][8], b[4][2];
#pragma unroll
      for (int g = 0; g < kFatAhead && g < G; ++g)      // the first blocks' activations travel while the tile is decoded
        if (g < ng) x_ld8(xr[g] + at, a[g]);
      x_decode_tile<KH, CB>(b, lw[p], win);
#pragma unroll
      for (int g = 0; g < kFatAhead && g < G; ++g)
        if (g < ng) x_block_mma(d[g], a[g], b);
      if (ng > kFatAhead) {
#pragma unroll
        for (int g = kFatAhead; g < G; ++g)
          if (g < ng) x_ld8(xr[g] + at, a[g - kFatAhead]);
#pragma unroll
        for (int g = kFatAhead; g < G; ++g)
          if (g < ng) x_block_mma(d[g], a[g - kFatAhead], b);
      }
    }
  }

  // one block of rows after another through the same 4 KB: D fragment, lane L, reg i -> row (L & 1) + (i & 2) + (L >= 16 ? 4 : 0), col 8 q + (i & 1) + (L & 2) + ((i >> 2) & 1) * 4; then thread T writes
  // column T & 31 of the rows T >> 5 and (T >> 5) + 4 (kWarps = 4)
  __shared__ float red[kWarps][8][32];
  static_assert(sizeof(red) == kFatShared, "the figure above");
  const int col = threadIdx.x & 31;
#pragma unroll
  for (int g = 0; g < G; ++g) {
    if (g >= ng) break;
#pragma unroll
    for (int i = 0; i < 8; ++i) red[warp][(lane & 1) + (i & 2) + ((lane & 16) ? 4 : 0)][8 * q + (i & 1) + (lane & 2) + ((i >> 2) & 1) * 4] = d[g][i];
    __syncthreads();
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int ro = (threadIdx.x >> 5) + 4 * hh;
      const int s = slots[8 * g + ro];
      if (s >= 0) {
        float acc = 0.f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) acc += red[w][ro][col];
        y[static_cast<long long>(s) * n + n0 + col] = acc;
      }
    }
    __syncthreads();
  }
}

}  // namespace formhp_v100x

#endif  // FORMHP_V100_EXL3_FAT_CUH

// The licence of the plan's origin (https://github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks):
//
// MIT License
//
// Copyright (c) 2026 Mia's AI Lab
//
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including
// without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to
// the following conditions:
//
// The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN
// NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
// SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
