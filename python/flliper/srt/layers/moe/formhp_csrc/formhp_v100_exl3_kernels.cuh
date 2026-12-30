// SPDX-License-Identifier: Apache-2.0
//
// formhp-exl3-1121 (v100): the EXL3 routed-expert kernels of the Tesla V100 (sm_70) -- ExLlamaV3's trellis rows decoded on the fly and multiplied with
// mma.m8n8k4 (fp32 accumulate); nothing is dequantised to memory.
//
//
// Fremdprojekt (the kernel bodies): 1Cat-vLLM, branch sm70-exl3-moe, csrc/sm70_turbomind/ops/exl3_moe_sm70.cu (Apache-2.0, Copyright contributors to the
// vLLM project) -- the lane / window geometry of the gemv (tile_mma, Window, LaneWords, the fragment maps), the register Walsh-Hadamard (fwht128) and the
// four-stage split pre / gemv / mid / post are taken from there. Changed here, each for a named reason:
//   * the mul1 CODEBOOK beside mcg (the checkpoint turboderp/Qwen3.8-Flash-Next-exl3 is mul1; 1Cat's op knows mcg only) -- definition: ExLlamaV3 (MIT)
//     quant/codebook.cuh: state * 0x83DCD12D, byte sum + 0x6400 read as fp16 (= 1024 + sum), one fp16 fma with 0x1eee / 0xc931;
//   * the MASK of Form B: a card holds a SUBSET of a layer's experts. The kernels take the GLOBAL expert ids and the layer's g2l row (local slot or -1) and
//     map on the card; a slot whose expert is elsewhere reads no weight, writes nothing and adds exactly 0 (post never reads its scratch);
//   * the ARENA of Form B instead of contiguous per-projection tensors: base pointers of the six row fields of expfmt's Exl3ArenaBlock (w13 gate|up, w2,
//     su13, sv13, su2, sv2) with the slot strides those shapes give;
//   * the checkpoint's own TILE ORDER ([k/16, n/16, 16 K]) is read directly -- 1Cat re-sorts the tiles "strip-major" at load; here every tier holds the
//     SAME bytes (one form file, raw card <-> card moves), so the two tiles of a 32-column strip are addressed as (tk * n/16 + n0/16) * 8K words;
//   * the input is the exchange's bf16 [T, H] (converted in the pre kernel), as the V100's other expert libraries take it;
//   * the glue kernels accept a number of 128-blocks that is no multiple of the 4 warps of a block (inter 640 = 5 blocks; 1Cat asks for multiples of 512).
// The element order inside a tile is ExLlamaV3's default (1Cat's "sm80" path); "colmajor" is dropped (the checkpoints do not ship it).
//
// One slot = one (token, route) assignment, s = t * topk + j; e = g2l[ids[s]].
//   pre  : Xg'[s] = had128(x[t] * suh_g[e]),  Xu'[s] = had128(x[t] * suh_u[e])                 fp16 [S, H]
//   gemv : Yg'[s] = Xg'[s] @ Tg[e],  Yu'[s] = Xu'[s] @ Tu[e]                                   fp32 [S, I]     (one launch, grid.y = 2 S)
//   mid  : Hm[s]  = had128( silu(had128(Yg') * svh_g[e]) * (had128(Yu') * svh_u[e]) * suh_d[e] )  fp16 [S, I]
//   gemv : Yd'[s] = Hm[s] @ Td[e]                                                              fp32 [S, H]
//   post : out[t] = sum_j w[s] * had128(Yd'[s]) * svh_d[e]                                     fp32 [T, H]
// W = diag(suh) H T H diag(svh), H = blockwise Sylvester-128 / sqrt(128). Five starts per layer call, every one shape-static per (T, topk) and reading
// the ids on the device: recordable into a CUDA graph.
//
// The unmodified source also compiles on the host (-DFORMHP_HOST_SIM, formhp_v100_exl3_sim.cpp): CPU tests run the REAL kernels against the numpy codec.
#ifndef FORMHP_V100_EXL3_KERNELS_CUH
#define FORMHP_V100_EXL3_KERNELS_CUH

#ifndef FORMHP_HOST_SIM
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#endif

namespace formhp_v100x {

constexpr int kWarps = 4;      // gemv: warps per block, each a k-slice
constexpr int kPrefetch = 8;   // gemv: k-tiles whose window words are in flight per warp
constexpr int kGlueWarps = 4;  // glue kernels: one warp per 128-chunk
constexpr int kMaxGridY = 65535;
constexpr int kCbMcg = 1, kCbMul1 = 2;   // ExLlamaV3's codebook ids (0 = 3INST is not shipped for these checkpoints and not built here)

// ------------------------------------------------------------------------------------------------------------------ device / host primitives
#ifndef FORMHP_HOST_SIM
#ifndef FORMHP_SM70_MMA_8N8K4
#define FORMHP_SM70_MMA_8N8K4(C, A0, A1, B0, B1)                                       \
  asm volatile(                                                                        \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "                               \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "                                \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                                   \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), "+f"(C[5]),        \
        "+f"(C[6]), "+f"(C[7])                                                         \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))
#endif
__device__ __forceinline__ float x_shfl_xor(float v, int mask) { return __shfl_xor_sync(0xffffffffu, v, mask); }
__device__ __forceinline__ float x_h2f(uint16_t bits) { return __half2float(__ushort_as_half(bits)); }
__device__ __forceinline__ uint16_t x_f2h(float f) { return __half_as_ushort(__float2half_rn(f)); }
__device__ __forceinline__ float x_exp(float f) { return __expf(f); }
__device__ __forceinline__ float x_tanh(float f) { return tanhf(f); }
__device__ __forceinline__ uint32_t x_ldg(const uint32_t* p) { return __ldg(p); }
// two states -> two fp16 values in one register (low half = s0's value): the mma B operand
__device__ __forceinline__ uint32_t x_code2_mcg(uint32_t s0, uint32_t s1) {
  uint32_t x0 = s0 * 0xCBAC1FEDu, x1 = s1 * 0xCBAC1FEDu;
  x0 = (x0 & 0x8fff8fffu) ^ 0x3b603b60u;
  x1 = (x1 & 0x8fff8fffu) ^ 0x3b603b60u;
  const half2 h0 = *reinterpret_cast<const half2*>(&x0), h1 = *reinterpret_cast<const half2*>(&x1);
  const half2 r = __hadd2(__lows2half2(h0, h1), __highs2half2(h0, h1));
  return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t x_code2_mul1(uint32_t s0, uint32_t s1) {
  uint32_t x0 = s0 * 0x83DCD12Du, x1 = s1 * 0x83DCD12Du;
  x0 = (x0 & 0x00ff00ffu) + ((x0 >> 8) & 0x00ff00ffu);                    // the byte sum (0..1020), portable (no dp4a / vabsdiff4 needed)
  x1 = (x1 & 0x00ff00ffu) + ((x1 >> 8) & 0x00ff00ffu);
  const uint32_t bits = (((x0 + (x0 >> 16)) & 0x7ffu) + 0x6400u) | ((((x1 + (x1 >> 16)) & 0x7ffu) + 0x6400u) << 16);   // fp16 bits of 1024 + sum
  const half2 h = *reinterpret_cast<const half2*>(&bits);
  const half2 r = __hfma2(h, __half2half2(__ushort_as_half(0x1eee)), __half2half2(__ushort_as_half(0xc931)));
  return *reinterpret_cast<const uint32_t*>(&r);
}
#endif  // the host simulation defines the same names (formhp_v100_exl3_sim.cpp)

template <int CB>
__device__ __forceinline__ uint32_t x_code2(uint32_t s0, uint32_t s1) {
  return CB == kCbMul1 ? x_code2_mul1(s0, s1) : x_code2_mcg(s0, s1);
}

// the local slot of slot s' expert: -1 for an id outside the layer's experts or an expert of another tier
__device__ __forceinline__ int x_local(const int32_t* __restrict__ ids, const int32_t* __restrict__ g2l, int n_experts, int s) {
  const int id = ids[s];
  return (static_cast<unsigned>(id) < static_cast<unsigned>(n_experts)) ? g2l[id] : -1;
}

// ------------------------------------------------------------------------------------------------------------------ gemv
// The rate is counted in HALF bits: KH = 2 K, odd = a half step (1.5 / 2.5 / 3.5 bits, mul1 only). The window of position e ends at bit floor((e + 1) KH / 2) of the tile's
// stream (ExLlamaV3 v1.7.6, exl3_dq.cuh dq8_half: the odd positions carry the extra bit); every run below starts at an even position.
// N consecutive positions from the window starting at bit o of (wa, wb): position i begins floor((i + 1) KH / 2) - floor(KH / 2) bits after the first.
template <int KH, int CB, int N>
__device__ __forceinline__ void x_decode_run(uint32_t wa, uint32_t wb, int o, uint32_t (&b)[N / 2]) {
  const unsigned long long v = (static_cast<unsigned long long>(wa) << 32) | wb;
  uint32_t st[N];
#pragma unroll
  for (int i = 0; i < N; ++i) st[i] = static_cast<uint32_t>(v >> (48 - o - (((i + 1) * KH) / 2 - KH / 2))) & 0xffffu;
#pragma unroll
  for (int j = 0; j < N / 2; ++j) b[j] = x_code2<CB>(st[2 * j], st[2 * j + 1]);
}

// Lane-constant window geometry for tile t (0 / 1 within the strip), column c: the base run (rows 0, 1, 8, 9 of column c) starts at position
// 32 (c & 7) + 4 (c >> 3) of the tile's stream (ExLlamaV3's fragment order); runs 1..3 follow 8 K bits apart.
template <int KH>
struct XWindow {
  int ja, o;
  __device__ __forceinline__ XWindow(int t, int c) {
    constexpr int kTW = 4 * KH, kLB = 128 * KH;
    const int pos0 = 32 * (c & 7) + 4 * (c >> 3);
    const int s = ((((pos0 + 1) * KH) / 2 - 16) % kLB + kLB) % kLB;
    ja = t * kTW + (s >> 5);
    o = s & 31;
  }
};

// The words of the two-tile block this lane's windows need (cyclic inside its tile).
template <int KH>
struct XLaneWords {
  static constexpr int kTW = 4 * KH;
  static constexpr int kCount = ((12 * KH) >> 5) + 3;
  uint32_t w[kCount];
  __device__ __forceinline__ void load(const uint32_t* __restrict__ blk, const XWindow<KH>& win) {
    const int base = win.ja % kTW, t0 = win.ja - base;
#pragma unroll
    for (int m = 0; m < kCount; ++m) w[m] = x_ldg(blk + t0 + (base + m) % kTW);
  }
  __device__ __forceinline__ void zero() {
#pragma unroll
    for (int m = 0; m < kCount; ++m) w[m] = 0;
  }
};

// One 16-row k-tile of this lane's column. xr = the tile's 16 activations as 8 fp16 pairs (the A operand's row 0; other rows pass on = false).
template <int KH, int CB>
__device__ __forceinline__ void x_tile_mma(float (&d)[8], const XLaneWords<KH>& lw, const XWindow<KH>& win, const uint32_t* __restrict__ xr, bool on) {
  uint32_t xw[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) xw[i] = on ? xr[i] : 0u;
  const int o0 = win.o & 31;
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    // run u holds rows (2u, 2u + 1, 2u + 8, 2u + 9): A = activation pairs u and u + 4
    constexpr int kStep = 4 * KH;
    const int ml = (kStep * u) >> 5, ol = (kStep * u) & 31;
    const int ou = o0 + ol;
    const bool carry = ou >= 32;
    uint32_t b[2];
    x_decode_run<KH, CB, 4>(carry ? lw.w[ml + 1] : lw.w[ml], carry ? lw.w[ml + 2] : lw.w[ml + 1], ou & 31, b);
    FORMHP_SM70_MMA_8N8K4(d, xw[u], xw[u + 4], b[0], b[1]);
  }
}

// grid (n / 32, S or 2 S), block kWarps warps. y[s] = x[s] @ T[local(s)] in the trellis basis; blocks s >= S compute the SECOND projection of a fused
// gate + up launch (the trellis off2 words behind the first inside the slot, x2 -> y2). slot_words = uint32 words from one slot to the next.
template <int KH, int CB>
__global__ void x_gemv_kernel(const uint32_t* __restrict__ trellis, long long slot_words, long long off2_words, const int32_t* __restrict__ ids,
                              const int32_t* __restrict__ g2l, int n_experts, const uint16_t* __restrict__ x, float* __restrict__ y, int k, int n,
                              int ktiles_per_warp, int S, const uint16_t* __restrict__ x2, float* __restrict__ y2) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int s = blockIdx.y;
  long long off = 0;
  if (s >= S) {
    s -= S;
    off = off2_words;
    x = x2;
    y = y2;
  }
  const int loc = x_local(ids, g2l, n_experts, s);
  if (loc < 0) return;   // another tier's expert: the whole block leaves (no weight read, y[s] untouched; mid / post skip the slot too)
  const int n0 = blockIdx.x * 32;
  const int q = (lane >> 2) & 3;
  const int nw = 8 * q + (lane >> 4) * 4 + lane % 4;
  const int t = nw >> 4, c = nw & 15;
  const int row = (lane >> 4) * 4 + lane % 4;
  const int tk0 = warp * ktiles_per_warp;
  constexpr int kTW = 4 * KH;
  const int ntiles = n >> 4;
  // the checkpoint's tile order: tile (tk, nt) at (tk * ntiles + nt) * kTW words; the strip's two tiles (nt = n0 / 16, + 1) are neighbours
  const uint32_t* tr = trellis + static_cast<long long>(loc) * slot_words + off + static_cast<long long>(n0 >> 4) * kTW;
  const long long tk_step = static_cast<long long>(ntiles) * kTW;
  const uint32_t* xr = reinterpret_cast<const uint32_t*>(x + static_cast<long long>(s) * k);
  XWindow<KH> win(t, c);

  float d[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int it0 = 0; it0 < ktiles_per_warp; it0 += kPrefetch) {
    XLaneWords<KH> lw[kPrefetch];
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      if (it0 + p < ktiles_per_warp) {
        lw[p].load(tr + (tk0 + it0 + p) * tk_step, win);
      } else {
        lw[p].zero();
      }
    }
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      if (it0 + p >= ktiles_per_warp) break;
      const int tk = tk0 + it0 + p;
      x_tile_mma<KH, CB>(d, lw[p], win, xr + tk * 8, row == 0);
    }
  }

  // D fragment: lane L, reg i -> row (L & 1) + ((i >> 1) & 1) * 2 + (L >= 16 ? 4 : 0), col ((i >> 2) & 1) * 4 + (L & 2) + (i & 1); row 0 is the slot
  __shared__ float red[kWarps][32];
  if (lane < 16 && !(lane & 1)) {
    red[warp][8 * q + (lane & 2)] = d[0];
    red[warp][8 * q + (lane & 2) + 1] = d[1];
    red[warp][8 * q + 4 + (lane & 2)] = d[4];
    red[warp][8 * q + 4 + (lane & 2) + 1] = d[5];
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    float acc = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) acc += red[w][threadIdx.x];
    y[static_cast<long long>(s) * n + n0 + threadIdx.x] = acc;
  }
}

// The GROUPED gemv of a prefill piece: grid (n / 32, R or 2 R), block kWarps warps. Run r = up to 8 slots that route to ONE local expert
// (runs[8 r + j] = slot or -1, run_loc[r] = the expert's local slot, -1 = an unused run -- the table is built on the card, formhp_v100_exl3.build_runs).
// The block decodes the expert's strip ONCE and multiplies it with the run's activations as the 8 rows of the mma; x_gemv_kernel fills row 0 only and
// decodes the strip once per SLOT. FINDING boot X3A23 (22.11.): a 13 236-token prefill piece took 7.76 s, the 5090 waited 3.88 s of it for the
// partners while both 3080 had finished after 0.7 s -- the V100 ran x_gemv_kernel over ALL 20 480 slots of every 2048-row step (2.4 million blocks a
// layer, 97 % of them another tier's) and decoded an expert again for every row that routes to it. Here the grid is the runs (at most slots / 8 +
// experts), blocks past the last run leave at once. Blocks r >= R: the second projection of the fused gate + up launch, as there. The rows of an mma
// are independent and a row's partial sums are added in x_gemv_kernel's order, so y[s] is that kernel's y[s] bit for bit.
template <int KH, int CB>
__global__ void x_gemv_runs_kernel(const uint32_t* __restrict__ trellis, long long slot_words, long long off2_words, const int32_t* __restrict__ runs,
                                   const int32_t* __restrict__ run_loc, const uint16_t* __restrict__ x, float* __restrict__ y, int k, int n,
                                   int ktiles_per_warp, int R, const uint16_t* __restrict__ x2, float* __restrict__ y2) {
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
  if (loc < 0) return;   // an unused run: the whole block leaves
  const int n0 = blockIdx.x * 32;
  const int q = (lane >> 2) & 3;
  const int row = (lane >> 4) * 4 + lane % 4;   // this lane's A row = slot `row` of the run; its B column is 8 q + row
  const int nw = 8 * q + row;
  const int t = nw >> 4, c = nw & 15;
  const int srow = runs[8 * r + row];
  const bool on = srow >= 0;
  const int tk0 = warp * ktiles_per_warp;
  constexpr int kTW = 4 * KH;
  const int ntiles = n >> 4;
  const uint32_t* tr = trellis + static_cast<long long>(loc) * slot_words + off + static_cast<long long>(n0 >> 4) * kTW;
  const long long tk_step = static_cast<long long>(ntiles) * kTW;
  const uint32_t* xr = reinterpret_cast<const uint32_t*>(x + static_cast<long long>(on ? srow : 0) * k);   // row 0's bytes are never read when off
  XWindow<KH> win(t, c);

  float d[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int it0 = 0; it0 < ktiles_per_warp; it0 += kPrefetch) {
    XLaneWords<KH> lw[kPrefetch];
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      if (it0 + p < ktiles_per_warp) {
        lw[p].load(tr + (tk0 + it0 + p) * tk_step, win);
      } else {
        lw[p].zero();
      }
    }
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      if (it0 + p >= ktiles_per_warp) break;
      const int tk = tk0 + it0 + p;
      x_tile_mma<KH, CB>(d, lw[p], win, xr + tk * 8, on);
    }
  }

  // D fragment: lane L, reg i -> row (L & 1) + (i & 2) + (L >= 16 ? 4 : 0), col 8 q + (i & 1) + (L & 2) + ((i >> 2) & 1) * 4: every (row, col) once
  __shared__ float red[kWarps][8][32];
#pragma unroll
  for (int i = 0; i < 8; ++i) red[warp][(lane & 1) + (i & 2) + ((lane & 16) ? 4 : 0)][8 * q + (i & 1) + (lane & 2) + ((i >> 2) & 1) * 4] = d[i];
  __syncthreads();
  // kWarps * 32 threads, 8 x 32 sums: thread T writes column T & 31 of the rows T >> 5 and (T >> 5) + 4 (kWarps = 4)
  const int col = threadIdx.x & 31;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int ro = (threadIdx.x >> 5) + 4 * hh;
    const int s = runs[8 * r + ro];
    if (s >= 0) {
      float acc = 0.f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) acc += red[w][ro][col];
      y[static_cast<long long>(s) * n + n0 + col] = acc;
    }
  }
}

// ------------------------------------------------------------------------------------------------------------------ glue
// 128-point Walsh-Hadamard (Sylvester order) in registers: one warp per 128-chunk, lane l holds elements 4l .. 4l + 3.
__device__ __forceinline__ void x_fwht128(float (&v)[4]) {
  const int lane = threadIdx.x & 31;
  const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
  v[0] = a + c;
  v[1] = b + d;
  v[2] = a - c;
  v[3] = b - d;
#pragma unroll
  for (int dl = 1; dl < 32; dl <<= 1) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float o = x_shfl_xor(v[i], dl);
      v[i] = (lane & dl) ? o - v[i] : v[i] + o;
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] *= 0.08838834764831845f;   // 1 / sqrt(128)
}

__device__ __forceinline__ void x_load4h(const uint16_t* __restrict__ p, float (&v)[4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = x_h2f(p[i]);
}

__device__ __forceinline__ void x_store4h(uint16_t* __restrict__ p, const float (&v)[4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) p[i] = x_f2h(v[i]);
}

// the element offset of this lane's four values; a warp past the row's end (a block count that is no multiple of kGlueWarps) gets width
__device__ __forceinline__ int x_glue_offset() { return (blockIdx.x * kGlueWarps + (threadIdx.x >> 5)) * 128 + (threadIdx.x & 31) * 4; }

__device__ __forceinline__ float x_bf16(uint16_t bits) {
  const uint32_t u = static_cast<uint32_t>(bits) << 16;
  return *reinterpret_cast<const float*>(&u);
}

// grid (ceil(H / 512), G S): blocks s < S the first matrix' input, s >= S the second's (G = 2: gate, up; formhp-422b-1222 G = 1: a one-matrix expert's up
// alone, into xg). su13 = fp16 [slots, G, H].
__global__ void x_pre_kernel(const uint16_t* __restrict__ h_bf16, const int32_t* __restrict__ ids, const int32_t* __restrict__ g2l, int n_experts,
                             const uint16_t* __restrict__ su13, uint16_t* __restrict__ xg, uint16_t* __restrict__ xu, int H, int topk, int S, int G) {
  int s = blockIdx.y;
  const bool up = s >= S;
  if (up) s -= S;
  const int o = x_glue_offset();
  if (o >= H) return;                                       // the whole warp (a warp is one 128-chunk)
  const int loc = x_local(ids, g2l, n_experts, s);
  if (loc < 0) return;                                      // the whole block
  float v[4], g[4];
  const uint16_t* xr = h_bf16 + static_cast<long long>(s / topk) * H + o;
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = x_bf16(xr[i]);
  x_load4h(su13 + (static_cast<long long>(loc) * G + (up ? 1 : 0)) * H + o, g);
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] *= g[i];
  x_fwht128(v);
  x_store4h((up ? xu : xg) + static_cast<long long>(s) * H + o, v);
}

// grid (ceil(I / 512), S). sv13 = fp16 [slots, 2, I], su2 = fp16 [slots, I].
__global__ void x_mid_kernel(const float* __restrict__ yg, const float* __restrict__ yu, const int32_t* __restrict__ ids,
                             const int32_t* __restrict__ g2l, int n_experts, const uint16_t* __restrict__ sv13, const uint16_t* __restrict__ su2,
                             uint16_t* __restrict__ hm, int I, float clamp) {
  const int s = blockIdx.y;
  const int o = x_glue_offset();
  if (o >= I) return;
  const int loc = x_local(ids, g2l, n_experts, s);
  if (loc < 0) return;
  float g[4], u[4], sg[4], su[4], sd[4];
  const float* pg = yg + static_cast<long long>(s) * I + o;
  const float* pu = yu + static_cast<long long>(s) * I + o;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    g[i] = pg[i];
    u[i] = pu[i];
  }
  x_fwht128(g);
  x_fwht128(u);
  x_load4h(sv13 + static_cast<long long>(loc) * 2 * I + o, sg);
  x_load4h(sv13 + (static_cast<long long>(loc) * 2 + 1) * I + o, su);
  x_load4h(su2 + static_cast<long long>(loc) * I + o, sd);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float gg = g[i] * sg[i], uu = u[i] * su[i];
    if (clamp > 0.f) {                                      // DeepSeek V4 / V4.1 swiglu_limit: silu(min(g, c)) * clip(u, -c, c); a NaN passes on
      gg = gg > clamp ? clamp : gg;
      uu = uu > clamp ? clamp : (uu < -clamp ? -clamp : uu);
    }
    g[i] = gg / (1.f + x_exp(-gg)) * uu * sd[i];
  }
  x_fwht128(g);
  x_store4h(hm + static_cast<long long>(s) * I + o, g);
}

// The middle of a ONE-MATRIX expert (formhp-422b-1222, NemoChonk): hm = had128((c tanh(relu(u) / c))^2 * suh_d) with u = had128(y) * svh_u --
// ExLlamaV3 1.7.5 MOE_COOP_ACT_CLAMPED_RELU2, fp32 without a rounding point. Grid (ceil(I / 512), S); sv13 = fp16 [slots, 1, I].
__global__ void x_mid1_kernel(const float* __restrict__ yu, const int32_t* __restrict__ ids, const int32_t* __restrict__ g2l, int n_experts,
                              const uint16_t* __restrict__ sv13, const uint16_t* __restrict__ su2, uint16_t* __restrict__ hm, int I, float clamp) {
  const int s = blockIdx.y;
  const int o = x_glue_offset();
  if (o >= I) return;
  const int loc = x_local(ids, g2l, n_experts, s);
  if (loc < 0) return;
  float u[4], su[4], sd[4];
  const float* pu = yu + static_cast<long long>(s) * I + o;
#pragma unroll
  for (int i = 0; i < 4; ++i) u[i] = pu[i];
  x_fwht128(u);
  x_load4h(sv13 + static_cast<long long>(loc) * I + o, su);
  x_load4h(su2 + static_cast<long long>(loc) * I + o, sd);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float v = u[i] * su[i];
    const float r = v <= 0.f ? 0.f : clamp * x_tanh(v / clamp);   // (NaN passes on: the comparison is false)
    u[i] = r * r * sd[i];
  }
  x_fwht128(u);
  x_store4h(hm + static_cast<long long>(s) * I + o, u);
}

// grid (ceil(H / 512), T). out[t] = sum over the token's LOCAL routes of w * had128(yd[s]) * svh_d[local]; a token without a local route gets zeros.
__global__ void x_post_kernel(const float* __restrict__ yd, const int32_t* __restrict__ ids, const int32_t* __restrict__ g2l, int n_experts,
                              const float* __restrict__ w, const uint16_t* __restrict__ sv2, float* __restrict__ out, int H, int topk) {
  const int t = blockIdx.y;
  const int o = x_glue_offset();
  if (o >= H) return;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int j = 0; j < topk; ++j) {
    const int s = t * topk + j;
    const int loc = x_local(ids, g2l, n_experts, s);
    if (loc < 0) continue;                                  // the same for every lane of the block: no shuffle is skipped by a part of a warp
    float v[4], sv[4];
    const float* p = yd + static_cast<long long>(s) * H + o;
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = p[i];
    x_fwht128(v);
    x_load4h(sv2 + static_cast<long long>(loc) * H + o, sv);
    const float ww = w[s];
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] += ww * v[i] * sv[i];
  }
  float* po = out + static_cast<long long>(t) * H + o;
#pragma unroll
  for (int i = 0; i < 4; ++i) po[i] = acc[i];
}

// ---- nemochonk-422b-1223: the zero-copy assist of the CPU tier on this card (formhp_v100_zc.py) ----------------------------------------------
// One window's share. The host announced the round (ring[round % 64] = ((round + 1) << 1) | table) and wrote the owner table it switched to, both in the
// shared board (page-locked host memory): VOLATILE loads, never a cached line of an earlier round. item_row[i] = the i-th DISTINCT row of this card (-1 =
// none), ids[s] = the item of lane s, z = not this card's. meta = {items, items beyond z (a defect of the plan), lanes}.
constexpr int kZcRing = 64;
constexpr int kZcLanes = 1024;
template <typename T>
__device__ __forceinline__ T x_vload(const T* p) { return *reinterpret_cast<const volatile T*>(p); }

__global__ void x_zc_split_kernel(const int32_t* __restrict__ cpu_slots, int n, int n_tab, int layer, int n_layers, int me, const long long* ring,
                                  const long long* round_dev, const signed char* owner_tabs, int z, int32_t* __restrict__ ids, int32_t* __restrict__ item_row,
                                  int32_t* __restrict__ meta) {
  __shared__ int sel_s;
  __shared__ int row[kZcLanes];
  __shared__ int first[kZcLanes];
  const int nt = blockDim.x;
  if (threadIdx.x == 0) {
    const long long rnd = *round_dev;
    const long long e = rnd >= 0 ? x_vload(ring + (rnd % kZcRing)) : 0;
    sel_s = (rnd >= 0 && (e >> 1) == rnd + 1) ? static_cast<int>(e & 1) : -1;
  }
  __syncthreads();
  const int sel = sel_s;
  for (int s = threadIdx.x; s < n; s += nt) {
    const int v = cpu_slots[s];
    bool mine = false;
    if (sel >= 0 && v >= 0 && v < n_tab)
      mine = x_vload(owner_tabs + (static_cast<size_t>(sel) * n_layers + layer) * n_tab + v) == static_cast<signed char>(me);
    row[s] = mine ? v : -1;
  }
  __syncthreads();
  for (int s = threadIdx.x; s < n; s += nt) {
    int f = -1;
    if (row[s] >= 0)
      for (f = 0; row[f] != row[s];) ++f;
    first[s] = f;
  }
  __syncthreads();
  for (int s = threadIdx.x; s < n; s += nt) {
    const int f = first[s];
    int it = z;
    if (f >= 0) {
      int r = 0;
      for (int j = 0; j < f; ++j) r += first[j] == j;
      if (r < z) it = r;
      if (f == s && r < z) item_row[r] = row[s];
    }
    ids[s] = it;
  }
  if (threadIdx.x == 0) {
    int items = 0, lanes = 0;
    for (int s = 0; s < n && sel >= 0; ++s) {
      items += first[s] == s;
      lanes += first[s] >= 0;
    }
    for (int i = items; i < z; ++i) item_row[i] = -1;
    meta[0] = items < z ? items : z;
    meta[1] = items > z ? items - z : 0;
    meta[2] = lanes;
  }
}

// The items' rows out of host RAM into this card's CONTIGUOUS fields (the gemv walks one base address per field): block (piece, item), 16-byte loads. A row
// of the mapped arena starts at src + row * pitch; field f = nb[f] bytes at off[f] in it, at dst[f] + item * nb[f] here. Every nb is a multiple of 16.
constexpr int kZcPiece = 32768;
struct XZcCopy {
  const char* src;
  long long pitch;
  long long off[6];
  long long nb[6];
  char* dst[6];
};
__device__ __forceinline__ int x_zc_pieces(long long nb) { return static_cast<int>((nb + kZcPiece - 1) / kZcPiece); }

__global__ void x_zc_stage_kernel(const XZcCopy c, const int32_t* __restrict__ item_row) {
  const int row = item_row[blockIdx.y];
  if (row < 0) return;
  int p = blockIdx.x, f = 0;
  while (f < 6 && p >= x_zc_pieces(c.nb[f])) p -= x_zc_pieces(c.nb[f++]);
  if (f == 6) return;
  const long long a = static_cast<long long>(p) * kZcPiece, b = a + kZcPiece < c.nb[f] ? a + kZcPiece : c.nb[f];
  const char* src = c.src + row * c.pitch + c.off[f];
  char* dst = c.dst[f] + blockIdx.y * c.nb[f];
  for (long long i = a + threadIdx.x * 16; i < b; i += blockDim.x * 16) *reinterpret_cast<uint4*>(dst + i) = *reinterpret_cast<const uint4*>(src + i);
}

}  // namespace formhp_v100x

#endif  // FORMHP_V100_EXL3_KERNELS_CUH
