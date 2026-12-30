// jit_kernel/csrc/hc/hc_read_queue.cuh -- qwen-v100-1223: a hyper-connection READ of a decode window (1 .. 64 rows) as ONE kernel whose two weight matrices come out of the card's memory AT THE
// SAME TIME. The same read as layers/hc_read_fused.py (Triton), which it stands beside: the pending half written into the four streams, the RMS norm, the low-rank down product, silu, the up
// product, the gate and the mean over the streams -- and in the FFN read the router, the shared expert's gate and the top-k.
//
// WHY. FORMHP-HCCLOCK of the Triton kernel, Qwen, 23.11.2026, 16 rows, medians over 48 layers in the captured graph: attention read 26.2 - 30.0 us = norm 2, down 11, up + mix 12 - 16; FFN read
// 24.3 - 27.4 us = 2 + 6 + 8 - 12 + router 4 + top-k 3. The bytes of one product (6.55 MB of BF16) take 3.7 us. Its phases follow each other, the up product's weights are asked for when the
// down product is folded, and each of its items waits for its own load before the next one is claimed. Two such reads a layer, 96 a round.
//
// HOW. A kernel this short is made of round trips to the memory, so:
//   1. Every stage SENDS for all it needs before it uses any of it (a load costs its thread nothing until the value is used; a bar.sync behind the batch keeps ptxas from spreading it), and
//      all four queues' first tickets are drawn together.
//   2. A block's slice of the UP matrix is asked into the L2 (cp.async.bulk.prefetch.L2, one instruction a 5 KB range) as soon as the block's part of the DOWN matrix has arrived: the down
//      weights, on which everybody waits, keep the memory to themselves, and it never idles. Not straight into registers: ptxas ties loads that are under way together to ONE scoreboard, the
//      first use of a down weight would wait for the up weights too (seen in the SASS, 23.12.). In the FFN read the router's weights follow the same way.
//   3. The norm is no phase: 1 / rms of a stream is ONE factor a row and stream, so the down product runs on x' (1 + w) and the factor is multiplied into its sum when it is folded; every item
//      brings its own part of the sum of squares.
//   4. The work is a queue. A block waits only for work that a RUNNING block has claimed: nobody waits before the queue he waits for is empty. CUDA C++ execution model (Programming Guide 5.9): a
//      thread that has executed a step makes progress, a block that has not started need not -- so never on an unstarted block.
//   Order between blocks (PTX ISA 9.5, 8.8 and 8.9.4): a release covers what precedes it in ITS thread, an acquire what follows it there, bar.sync carries both to the block's other threads. So:
//   the threads store, bar.sync, ONE thread counts with atom.acq_rel.gpu; the waiting block's thread reads the count with ld.acquire.gpu, bar.sync, the threads load. A fence before the
//   bar.sync would order nothing for the thread that counts. What the kernel itself produces is never read with ld.global.nc, which that model leaves out.
//
// ARITHMETIC. x' = bf16(x + bo 2 sigmoid(inj / 4)); z = bf16(x' (1 + w)); down = bf16(sum_c rs_c sum_k W_down z), a = bf16(down / 4), sw = bf16(silu(a)); up = bf16(sw . W_up),
// mixed = bf16(mean_c bf16(bf16(sigmoid(up)) bf16(x' rs (1 + w)))): the Triton read's, but for the place of rs in the down product (one rounding less in front of it) and the order of the sums. Not
// bit-equal, by design; the boot self-test holds both to the same tolerance against an FP64 form.
//
// TEMPLATE: Basalt v0.10.0 (a4cfc94), MIT, Copyright (c) 2026 Jesus Gulfo, src/models/qwen4exp/kernels/hc_fused*.cuh and hc_fused.hpp:11-16 -- the queue in dependency order, the half-stream down
// items that form x' themselves, the up slices held by the blocks while the down product runs. NOT taken over: its 8-bit copies of the matrices (the mixers stay BF16 here, 29.10.), its tensor
// copies and roles per block. No line is copied.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#ifndef HRQ_N          // the width of one stream and the rank of the mix, from the model's configuration (hc_read_queue.py)
#define HRQ_N 2560
#endif
#ifndef HRQ_LR
#define HRQ_LR 320
#endif

namespace hcqueue {

constexpr int N = HRQ_N, LR = HRQ_LR, HC = 4, D = HC * N;
constexpr int WARPS = 8, THREADS = 32 * WARPS;
constexpr int ROWS = 64;                                   // token rows at most
constexpr int HS = N / 2, NHS = D / HS;                    // an item of a wide product: 16 rows of its matrix x half a stream
constexpr int KS = HS / WARPS, KT = KS / 16;               // a warp's columns of it, in steps of 16
constexpr int NKB = LR / 16, ND = (NKB + 1) * NHS;         // the down product's items; block NKB = the injection rows
constexpr int NUP = N / 16, UT = LR / 16;                  // the up product's slices: 16 columns of all four streams
constexpr int NQ = 4, QS = N / NQ, QT = QS / WARPS / 16;   // the router's items: 16 experts x a quarter of the width
constexpr int SWP = LR + 8;                                // a staged low-rank row, padded: eight neighbouring rows start in different banks
constexpr int MAXSPIN = 1 << 24;
static_assert(N % (NQ * 16 * WARPS) == 0 && LR % 16 == 0, "the stream's width: a multiple of 512, the rank: of 16");

// The counters of one launch, each on lines of its own (some are polled while others are counted); the last block out zeroes all but ERR.
constexpr int LINE = 64, NCNT = 8;
enum { C_DOWN = 0, C_UP = 1 * LINE, C_ROUTE = 2 * LINE, C_TOPK = 3 * LINE, C_FOLD = 4 * LINE, C_MIXED = 5 * LINE, C_LOGITS = 6 * LINE, C_OUT = 7 * LINE, C_ERR = NCNT * LINE, C_ARR = 9 * LINE,
       C_RARR = 10 * LINE, C_END = 12 * LINE };
static_assert(NKB + 1 <= LINE && 1024 / 16 + 1 <= 2 * LINE, "an arrival count a block");

__device__ __forceinline__ float lo_f(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float hi_f(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
__device__ __forceinline__ uint32_t bf2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float bf(float f) { return lo_f(bf2(f, 0.0f)); }
__device__ __forceinline__ float sigm(float x) { return __fdividef(1.0f, 1.0f + __expf(-x)); }
/// c += a b: a's rows g, g + 8, b's column pair of the thread; the 16 K values lie as 4 q .. 4 q + 3 with the thread q of a quad on BOTH sides (any order does, the two must agree).
__device__ __forceinline__ void mma(float (&c)[4], uint2 a0, uint2 a1, uint2 b) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0.x), "r"(a1.x), "r"(a0.y), "r"(a1.y), "r"(b.x), "r"(b.y));
}
/// Loads that are SENT here (volatile: they stay where they stand) and waited for where the value is used.
__device__ __forceinline__ uint32_t send1(const void* p) {
  uint32_t v;
  asm volatile("ld.global.b32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ float sendf(const float* p) { return __uint_as_float(send1(p)); }
__device__ __forceinline__ uint2 send2(const uint16_t* p) {
  uint2 v;
  asm volatile("ld.global.v2.b32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
__device__ __forceinline__ uint4 send4(const uint16_t* p) {
  uint4 v;
  asm volatile("ld.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint2 get2(const uint16_t* p) { return *reinterpret_cast<const uint2*>(p); }
/// Asks the L2 for ``bytes`` (a multiple of 16) from ``p`` (16-byte aligned) on; a hint.
__device__ __forceinline__ void hint_l2(const uint16_t* p, int bytes) { asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" : : "l"(p), "r"(bytes)); }

/// What a stage gets behind the last load of its batch. ptxas spreads loads over their uses to save registers and then waits for one after the other (seen in the SASS, 23.12.). A bar.sync holds
/// the loads in front of it, and the arithmetic stays behind it because it needs what only shared memory knows: where the upper half of a BF16 pair lies (``s_c``: 16, a kernel argument --
/// a constant the compiler would see through).
struct Pair {
  uint32_t shift, mask;
  __device__ __forceinline__ float lo(uint32_t w) const { return __uint_as_float(w << shift); }
  __device__ __forceinline__ float hi(uint32_t w) const { return __uint_as_float(w & mask); }
  __device__ __forceinline__ float zero() const { return __uint_as_float(shift ^ 16u); }
};
__device__ __forceinline__ Pair sent(const uint32_t* s_c) {
  __syncthreads();
  const uint32_t at = *s_c;
  return {at, 0xFFFFu << at};
}

/// + 1 with acquire and release at device scope: what this thread knows is there for whoever reads the count, what the earlier counters knew is there for this thread.
__device__ __forceinline__ int count_up(int* p) {
  int v;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(v) : "l"(p) : "memory");
  return v;
}

/// The block's next ticket of a queue (every thread gets it). Orders nothing.
__device__ __forceinline__ int ticket(int* p, int* s) {
  __syncthreads();
  if (threadIdx.x == 0) *s = atomicAdd(p, 1);
  __syncthreads();
  return *s;
}
/// How many blocks arrived here before; what they stored before their arrival is there for this one.
__device__ __forceinline__ int arrive(int* p, int* s) {
  __syncthreads();
  if (threadIdx.x == 0) *s = count_up(p);
  __syncthreads();
  return *s;
}
/// The block's part is stored: counts it at ``done`` (``before``: how many came earlier; what they stored is there now) and draws the next ticket of ``queue``.
__device__ __forceinline__ int turn(int* done, int* queue, int* s, int& before) {
  __syncthreads();
  if (threadIdx.x == 0) {
    const int next = atomicAdd(queue, 1);
    s[1] = count_up(done);
    s[0] = next;
  }
  __syncthreads();
  before = s[1];
  return s[0];
}
/// What the block has stored is there for whoever sees the count.
__device__ __forceinline__ void publish(int* p) {
  __syncthreads();
  if (threadIdx.x == 0) count_up(p);
}
/// Until ``n`` are published at ``p``; relaxed looks, one acquire of the value that ended them. ``late``: it never came (never a hang; the block leaves a mark at its end).
__device__ __forceinline__ void await(const int* p, int n, bool& late) {
  if (threadIdx.x == 0) {
    int v, i = 0;
    do {
      asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    } while (v < n && ++i < MAXSPIN);
    late |= v < n;
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  }
  __syncthreads();
}

/// Sends for the 16 rows ``row0`` .. of a matrix (fewer: ``mask`` = their number - 1, the rows repeat) x the warp's 16 S columns behind ``col0``, as the B side of the products.
template <int S>
__device__ __forceinline__ void send_rows(uint2 (&w)[2][S], const uint16_t* m, int row0, int mask, int64_t cols, int col0) {
  const int lane = threadIdx.x & 31, at = col0 + (int) (threadIdx.x >> 5) * (16 * S) + 4 * (lane & 3);
#pragma unroll
  for (int nb = 0; nb < 2; ++nb) {
    const uint16_t* r = m + (int64_t) (row0 + ((nb * 8 + (lane >> 2)) & mask)) * cols + at;
#pragma unroll
    for (int s = 0; s < S; ++s) w[nb][s] = send2(r + 16 * s);
  }
}
/// Item ``i`` of the down product: 16 rows of W_down (behind them: the injection rows) x half a stream.
__device__ __forceinline__ void send_down(uint2 (&w)[2][KT], const uint16_t* wd, const uint16_t* wi, int i) {
  const int kb = i / NHS;
  send_rows(w, kb < NKB ? wd : wi, kb < NKB ? kb * 16 : 0, kb < NKB ? 15 : HC - 1, D, (i - kb * NHS) * HS);
}
/// Item ``i`` of the router product: 16 rows of W_router (behind them: the shared expert's gate row) x a quarter of the width.
__device__ __forceinline__ void send_router(uint2 (&w)[2][QT], const uint16_t* wr, const uint16_t* wg, int i, int ne) {
  const int rb = i / NQ;
  const bool gate = rb == ne / 16;
  send_rows(w, gate ? wg : wr, gate ? 0 : rb * 16, gate ? 0 : 15, N, (i - rb * NQ) * QS);
}
__device__ __forceinline__ void hint_router(const uint16_t* wr, const uint16_t* wg, int i, int ne) {
  const int tid = threadIdx.x, rb = i / NQ;
  const bool gate = rb == ne / 16;
  if (tid < (gate ? 1 : 16)) hint_l2((gate ? wg : wr + (int64_t) (rb * 16 + tid) * N) + (i - rb * NQ) * QS, 2 * QS);
}
/// The up slice ``u``: a warp's 8 columns (stream warp / 2, columns 16 u + 8 (warp & 1) ..) with their whole low-rank rows.
__device__ __forceinline__ const uint16_t* slice_at(const uint16_t* wu, int u) {
  const int warp = threadIdx.x >> 5;
  return wu + (int64_t) ((warp >> 1) * N + 16 * u + 8 * (warp & 1)) * LR;
}
__device__ __forceinline__ void send_slice(uint2 (&w)[UT], const uint16_t* wu, int u) {
  const int lane = threadIdx.x & 31;
  const uint16_t* r = slice_at(wu, u) + (lane >> 2) * LR + 4 * (lane & 3);
#pragma unroll
  for (int s = 0; s < UT; ++s) w[s] = send2(r + 16 * s);
}
/// ``seen``: a value whose load must be back first (no pair of BF16 weights is all ones: the range is always the whole one).
__device__ __forceinline__ void hint_slice(const uint16_t* wu, int u, uint32_t seen) {
  const int skip = seen == 0xFFFFFFFFu ? 8 : 0;
  if ((threadIdx.x & 31) == 0) hint_l2(slice_at(wu, u) + skip, 2 * (8 * LR - skip));
}

/// The warps' sums of an item [8][rows][16] -> their total in ``part`` [rows][16].
template <int MT>
__device__ __forceinline__ void close_item(const float (&acc)[2][MT][4], float* s_acc, float* part, int T) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, q = lane & 3;
#pragma unroll
  for (int nb = 0; nb < 2; ++nb)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float* d = s_acc + ((warp * MT * 16 + mt * 16 + 8 * h + g) * 16 + nb * 8 + 2 * q);
        d[0] = acc[nb][mt][2 * h];
        d[1] = acc[nb][mt][2 * h + 1];
      }
  __syncthreads();
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    const int i = m * THREADS + tid;
    float v = 0.0f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) v += s_acc[w * MT * 256 + i];
    if (i < T * 16) part[i] = v;
  }
}

/// Item ``item`` of the down product: W [16 rows] . z [half stream] of every token row and that half stream's sum of squares. The items of block 0 also write x'. Rows behind the last repeat it
/// and are dropped. ``hint``: the up slice to ask for once this item's weights are here (NUP: none).
template <int MT, bool WRITE>
__device__ __forceinline__ void down_item(const uint2 (&w)[2][KT], int item, const uint16_t* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ bo, const float* __restrict__ inj,
                                          uint16_t* xo, const uint16_t* __restrict__ wn, const uint16_t* __restrict__ wu, float* dp, float* dn, float* s_acc, float* s_sq, const uint32_t* s_c, int T, int hint) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2;
  const int kb = item / NHS, hs = item - kb * NHS, c = hs >> 1, col = hs * HS + warp * KS + 4 * (lane & 3);
  float acc[2][MT][4], sq[MT][2], a[MT][2];
  uint2 nw[KT];
#pragma unroll
  for (int s = 0; s < KT; ++s) nw[s] = send2(wn + col + 16 * s);
#pragma unroll
  for (int i = 0; i < 2 * MT; ++i) {
    const int t = 8 * i + g;
    if constexpr (WRITE) a[i >> 1][i & 1] = sendf(inj + (t < T ? t : T - 1) * HC + c);
  }
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    uint2 r[2][KT], b[2][KT];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int row = mt * 16 + 8 * h + g, t = row < T ? row : T - 1;
#pragma unroll
      for (int s = 0; s < KT; ++s) r[h][s] = send2(x + t * ldx + col + 16 * s);
      if constexpr (WRITE) {
#pragma unroll
        for (int s = 0; s < KT; ++s) b[h][s] = send2(bo + (int64_t) t * N + (col - c * N) + 16 * s);
      }
    }
    const Pair e = sent(s_c);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int t = mt * 16 + 8 * h + g;
      const float f = WRITE ? 2.0f * sigm((e.zero() + a[mt][h]) * (1.0f / HC)) : 0.0f;
      sq[mt][h] = 0.0f;
      acc[0][mt][2 * h] = acc[0][mt][2 * h + 1] = acc[1][mt][2 * h] = acc[1][mt][2 * h + 1] = 0.0f;
#pragma unroll
      for (int s = 0; s < KT; ++s) {
        uint2& v = r[h][s];
        if constexpr (WRITE) {
          v.x = bf2(e.lo(v.x) + f * e.lo(b[h][s].x), e.hi(v.x) + f * e.hi(b[h][s].x));
          v.y = bf2(e.lo(v.y) + f * e.lo(b[h][s].y), e.hi(v.y) + f * e.hi(b[h][s].y));
          if (kb == 0 && t < T) *reinterpret_cast<uint2*>(xo + (int64_t) t * D + col + 16 * s) = v;
        }
        const float r0 = e.lo(v.x), r1 = e.hi(v.x), r2 = e.lo(v.y), r3 = e.hi(v.y);
        sq[mt][h] += (r0 * r0 + r1 * r1) + (r2 * r2 + r3 * r3);
        v = make_uint2(bf2(r0 * (1.0f + e.lo(nw[s].x)), r1 * (1.0f + e.hi(nw[s].x))), bf2(r2 * (1.0f + e.lo(nw[s].y)), r3 * (1.0f + e.hi(nw[s].y))));
      }
    }
#pragma unroll
    for (int s = 0; s < KT; ++s) {
      mma(acc[0][mt], r[0][s], r[1][s], w[0][s]);
      mma(acc[1][mt], r[0][s], r[1][s], w[1][s]);
    }
    if (mt == 0 && hint < NUP) hint_slice(wu, hint, w[1][KT - 1].y);
  }
#pragma unroll
  for (int i = 0; i < 2 * MT; ++i) {                       // a row's four threads
    float v = sq[i >> 1][i & 1];
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    if ((lane & 3) == 0) s_sq[warp * MT * 16 + 8 * i + g] = v;
  }
  close_item<MT>(acc, s_acc, dp + (int64_t) item * (ROWS * 16), T);
  if (tid < T) {
    float v = 0.0f;
#pragma unroll
    for (int i = 0; i < WARPS; ++i) v += s_sq[i * MT * 16 + tid];
    dn[item * ROWS + tid] = v;
  }
}

/// The last of a block's eight items: the parts of the four streams, each times its 1 / rms -> silu(down / 4), or the injection dots.
template <int MT>
__device__ __forceinline__ void fold_down(int kb, const float* dp, const float* dn, float* rs, uint16_t* sw, float* inj_out, float* s_rs, const uint32_t* s_c, int T, float eps) {
  const int tid = threadIdx.x, t0 = (tid >> 2) % (MT * 16), c0 = tid & 3;
  float p[MT][NHS];
  const float n0 = sendf(dn + (kb * NHS + 2 * c0) * ROWS + t0), n1 = sendf(dn + (kb * NHS + 2 * c0 + 1) * ROWS + t0);
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int j = 0; j < NHS; ++j) p[m][j] = sendf(dp + (int64_t) (kb * NHS + j) * (ROWS * 16) + m * THREADS + tid);
  const float o = sent(s_c).zero();
  const float r = rsqrtf(((o + n0) + n1) * (1.0f / N) + eps);
  if (tid < MT * 16 * HC) s_rs[tid] = r;
  if (kb == 0 && tid < T * HC) rs[tid] = r;
  __syncthreads();
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    const int i = m * THREADS + tid, t = i >> 4, k = i & 15;
    float v = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) v += s_rs[t * HC + c] * ((o + p[m][2 * c]) + p[m][2 * c + 1]);
    if (t >= T) continue;
    if (kb < NKB) {
      const float a = bf(bf(v) * (1.0f / HC));
      sw[t * LR + kb * 16 + k] = (uint16_t) bf2(a * sigm(a), 0.0f);
    } else if (k < HC) {
      inj_out[t * HC + k] = v;
    }
  }
}

/// Slice ``u`` of the up product, the gate and the mean over the streams: mixed[.., 16 u ..]. ``fresh``: the low-rank rows are not staged yet.
template <int MT, bool WRITE>
__device__ __forceinline__ void up_slice(const uint2 (&w)[UT], int u, bool fresh, const uint16_t* sw, uint16_t* s_sw, uint32_t* s_part, const uint32_t* s_c, const uint16_t* x, int64_t ldx, const uint16_t* xo,
                                         const uint16_t* __restrict__ wn, const float* rs, uint16_t* mixed, int T) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, q = lane & 3, c = warp >> 1;
  const int d8 = 8 * (warp & 1) + 2 * q, col = c * N + 16 * u + d8;       // the thread's two columns
  constexpr int SP = LR / 8, NS = (MT * 16 * SP + THREADS - 1) / THREADS; // 16-byte pieces of a low-rank row, of a thread
  uint32_t r[MT][2];
  float k[MT][2];
  const uint32_t nw = send1(wn + col);
#pragma unroll
  for (int i = 0; i < 2 * MT; ++i) {
    const int row = 8 * i + g, t = row < T ? row : T - 1;
    r[i >> 1][i & 1] = send1(WRITE ? xo + (int64_t) t * D + col : x + t * ldx + col);
    k[i >> 1][i & 1] = sendf(rs + t * HC + c);
  }
  if (fresh) {
    uint4 a[NS];
#pragma unroll
    for (int i = 0; i < NS; ++i) {
      const int j = i * THREADS + tid;
      if (j < MT * 16 * SP) a[i] = send4(sw + 8 * j);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < NS; ++i) {
      const int j = i * THREADS + tid;
      if (j < MT * 16 * SP) *reinterpret_cast<uint4*>(s_sw + (j / SP) * SWP + 8 * (j % SP)) = a[i];
    }
  }
  const Pair e = sent(s_c);
  const float n0 = 1.0f + e.lo(nw), n1 = 1.0f + e.hi(nw);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint16_t *a0 = s_sw + (mt * 16 + g) * SWP + 4 * q, *a1 = a0 + 8 * SWP;
#pragma unroll
    for (int s = 0; s < UT; ++s) mma(acc, get2(a0 + 16 * s), get2(a1 + 16 * s), w[s]);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t z = bf2(e.lo(r[mt][h]) * k[mt][h] * n0, e.hi(r[mt][h]) * k[mt][h] * n1), v = bf2(acc[2 * h], acc[2 * h + 1]), y = bf2(sigm(lo_f(v)), sigm(hi_f(v)));
      s_part[(c * 16 + 8 * h + g) * 8 + (d8 >> 1)] = bf2(lo_f(y) * lo_f(z), hi_f(y) * hi_f(z));
    }
    __syncthreads();
    const int t = mt * 16 + (tid >> 3);
    if (tid < 128 && t < T) {                              // two columns of a row
      float v0 = 0.0f, v1 = 0.0f;
#pragma unroll
      for (int j = 0; j < HC; ++j) {
        const uint32_t p = s_part[j * 128 + tid];
        v0 += lo_f(p);
        v1 += hi_f(p);
      }
      *reinterpret_cast<uint32_t*>(mixed + (int64_t) t * N + 16 * u + 2 * (tid & 7)) = bf2(v0 * (1.0f / HC), v1 * (1.0f / HC));
    }
    __syncthreads();
  }
}

/// Item ``item`` of the router product x the mixed rows.
template <int MT>
__device__ __forceinline__ void router_item(const uint2 (&w)[2][QT], int item, const uint16_t* mixed, float* rp, float* s_acc, const uint32_t* s_c, int T) {
  const int lane = threadIdx.x & 31, g = lane >> 2, col = (item % NQ) * QS + (int) (threadIdx.x >> 5) * (16 * QT) + 4 * (lane & 3);
  float acc[2][MT][4];
  uint2 z[MT][2][QT];
#pragma unroll
  for (int i = 0; i < 2 * MT; ++i) {
    const int row = 8 * i + g, t = row < T ? row : T - 1;
#pragma unroll
    for (int s = 0; s < QT; ++s) z[i >> 1][i & 1][s] = send2(mixed + (int64_t) t * N + col + 16 * s);
  }
  const float o = sent(s_c).zero();
#pragma unroll
  for (int i = 0; i < 8 * MT; ++i) acc[i & 1][(i >> 1) & (MT - 1)][i / (2 * MT)] = o;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int s = 0; s < QT; ++s) {
      mma(acc[0][mt], z[mt][0][s], z[mt][1][s], w[0][s]);
      mma(acc[1][mt], z[mt][0][s], z[mt][1][s], w[1][s]);
    }
  close_item<MT>(acc, s_acc, rp + (int64_t) item * (ROWS * 16), T);
}
/// The last of a router block's items: its 16 logits a row, or the gate.
template <int MT>
__device__ __forceinline__ void fold_router(int rb, const float* rp, float* logits, uint16_t* gate_out, const uint32_t* s_c, int T, int ne) {
  const int tid = threadIdx.x;
  float p[MT][NQ];
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int j = 0; j < NQ; ++j) p[m][j] = sendf(rp + (int64_t) (rb * NQ + j) * (ROWS * 16) + m * THREADS + tid);
  const float o = sent(s_c).zero();
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    const int i = m * THREADS + tid, t = i >> 4, e = i & 15;
    const float l = bf(((o + p[m][0]) + p[m][1]) + ((o + p[m][2]) + p[m][3]));
    if (t >= T) continue;
    if (rb < ne / 16) logits[(int64_t) t * ne + rb * 16 + e] = l;
    else if (e == 0) gate_out[t] = (uint16_t) bf2(sigm(l), 0.0f);
  }
}

/// Row ``t``: softmax of its ``ne`` logits, the ``k`` largest (equal ones: the lowest id first), their weights (``renorm``: over their own sum).
__device__ __forceinline__ void topk_row(const float* logits, int t, int ne, int k, bool renorm, int* ids, float* weights, float* s_f, unsigned long long* s_key) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  constexpr int M = 4;                                     // experts a thread holds at most
  float p[M];
  float m = -INFINITY;
#pragma unroll
  for (int i = 0; i < M; ++i) p[i] = tid + i * THREADS < ne ? sendf(logits + (int64_t) t * ne + tid + i * THREADS) : -INFINITY;
#pragma unroll
  for (int i = 0; i < M; ++i) m = fmaxf(m, p[i]);
  const auto over_block = [&](float v, bool sum) {         // the same value on every thread
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float u = __shfl_xor_sync(0xffffffffu, v, o);
      v = sum ? v + u : fmaxf(v, u);
    }
    if (lane == 0) s_f[warp] = v;
    __syncthreads();
    v = s_f[0];
#pragma unroll
    for (int i = 1; i < WARPS; ++i) v = sum ? v + s_f[i] : fmaxf(v, s_f[i]);
    __syncthreads();
    return v;
  };
  m = over_block(m, false);
  float total = 0.0f;
#pragma unroll
  for (int i = 0; i < M; ++i) {
    p[i] = tid + i * THREADS < ne ? __expf(p[i] - m) : 0.0f;
    total += p[i];
  }
  total = over_block(total, true);
  unsigned long long key[M];                               // p's bits order like p (p >= 0), behind them the lower id is the larger
#pragma unroll
  for (int i = 0; i < M; ++i) {
    const int e = tid + i * THREADS;
    key[i] = e < ne ? ((unsigned long long) (__float_as_uint(__fdividef(p[i], total)) + 1u) << 32) | (0xFFFFFFFFu - (unsigned) e) : 0ull;
  }
  float own = 0.0f, sum = 0.0f;
  int mine = -1;
#pragma unroll 1
  for (int j = 0; j < k; ++j) {
    unsigned long long b = key[0];
#pragma unroll
    for (int i = 1; i < M; ++i) b = key[i] > b ? key[i] : b;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const unsigned long long u = __shfl_xor_sync(0xffffffffu, b, o);
      b = u > b ? u : b;
    }
    if (lane == 0) s_key[warp] = b;
    __syncthreads();
    b = s_key[0];
#pragma unroll
    for (int i = 1; i < WARPS; ++i) b = s_key[i] > b ? s_key[i] : b;
    __syncthreads();
    const float v = __uint_as_float((unsigned) (b >> 32) - 1u);
    const int e = (int) (0xFFFFFFFFu - (unsigned) b);
    sum += v;
    if (tid == j) own = v, mine = e;
#pragma unroll
    for (int i = 0; i < M; ++i)
      if (key[i] == b) key[i] = 0ull;
  }
  if (tid < k) {
    ids[t * k + tid] = mine;
    weights[t * k + tid] = renorm ? __fdividef(own, sum) : own;
  }
}

template <int MT, bool WRITE, bool ROUTER>
__global__ void __launch_bounds__(THREADS, 1)
read_kernel(const uint16_t* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ bo, const float* __restrict__ inj, uint16_t* xo, const uint16_t* __restrict__ wn,
            const uint16_t* __restrict__ wd, const uint16_t* __restrict__ wu, const uint16_t* __restrict__ wi, float eps, uint16_t* mixed, float* inj_out, const uint16_t* __restrict__ wr,
            const uint16_t* __restrict__ wg, float* logits, int* ids, float* weights, uint16_t* gate_out, float* dp, float* dn, float* rs, uint16_t* sw, float* rp, int* cnt, int T, int ne,
            int blocks_r, int k, int renorm, uint32_t upper) {
  constexpr int SUMS = WARPS * MT * 16 * 17 + MT * 16 * HC;                // floats: the warps' sums, their squares, 1 / rms
  constexpr int STAGE = MT * 16 * SWP * 2 + HC * 16 * 16 * 2;              // bytes: the low-rank rows, a slice's parts
  constexpr int SMEM = (4 * SUMS > STAGE ? 4 * SUMS : STAGE);
  static_assert(SMEM <= 48 * 1024 - 256, "two blocks an SM, no opt-in");
  __shared__ __align__(16) unsigned char smem[SMEM];
  __shared__ int s_t[4];
  __shared__ uint32_t s_c[1];
  __shared__ float s_f[ROUTER ? WARPS : 1];
  __shared__ unsigned long long s_key[ROUTER ? WARPS : 1];
  float* const s_acc = reinterpret_cast<float*>(smem);
  float* const s_sq = s_acc + WARPS * MT * 256;
  float* const s_rs = s_sq + WARPS * MT * 16;
  uint16_t* const s_sw = reinterpret_cast<uint16_t*>(smem);
  uint32_t* const s_part = reinterpret_cast<uint32_t*>(smem + MT * 16 * SWP * 2);
  const int tid = threadIdx.x, routes = NQ * blocks_r;

  if (tid == 0) {
    s_c[0] = upper;
    s_t[0] = atomicAdd(cnt + C_DOWN, 1);
    s_t[1] = atomicAdd(cnt + C_UP, 1);
    if constexpr (ROUTER) {
      s_t[2] = atomicAdd(cnt + C_ROUTE, 1);
      s_t[3] = atomicAdd(cnt + C_TOPK, 1);
    }
  }
  __syncthreads();
  int item = s_t[0], up = s_t[1], route = ROUTER ? s_t[2] : 0, row = ROUTER ? s_t[3] : 0;
  bool late = false;
  // Every stage takes its first piece OUTSIDE the loop over the further ones (rare: about as many pieces as blocks): in the loop its loads would share their scoreboard with the previous
  // round's, and the first address behind them would wait for all of them.
  // ---- the down product
  const auto down = [&](int i, int hint) {
    const int kb = i / NHS;
    uint2 w[2][KT];
    send_down(w, wd, wi, i);
    down_item<MT, WRITE>(w, i, x, ldx, bo, inj, xo, wn, wu, dp, dn, s_acc, s_sq, s_c, T, hint);
    int before;
    const int next = turn(cnt + C_ARR + kb, cnt + C_DOWN, s_t, before);
    if (before == NHS - 1) {
      fold_down<MT>(kb, dp, dn, rs, sw, inj_out, s_rs, s_c, T, eps);
      if (tid == 0) cnt[C_ARR + kb] = 0;                   // for the next launch
      if (kb < NKB) publish(cnt + C_FOLD);
      __syncthreads();
    }
    return next;
  };
  if (item < ND) item = down(item, up);
#pragma unroll 1
  while (item < ND) item = down(item, NUP);
  if constexpr (ROUTER) {
    if (route < routes) hint_router(wr, wg, route, ne);
  }
  // ---- the up product
  const auto slice = [&](int u, bool first) {
    uint2 w[UT];
    send_slice(w, wu, u);
    if (first) await(cnt + C_FOLD, NKB, late);
    up_slice<MT, WRITE>(w, u, first, sw, s_sw, s_part, s_c, x, ldx, xo, wn, rs, mixed, T);
    int before;
    return turn(cnt + C_MIXED, cnt + C_UP, s_t, before);
  };
  if (up < NUP) up = slice(up, true);
#pragma unroll 1
  while (up < NUP) up = slice(up, false);
  // ---- the router, the shared expert's gate, the top-k
  if constexpr (ROUTER) {
    const auto logit = [&](int i, bool first) {
      const int rb = i / NQ;
      uint2 w[2][QT];
      send_router(w, wr, wg, i, ne);
      if (first) await(cnt + C_MIXED, NUP, late);
      router_item<MT>(w, i, mixed, rp, s_acc, s_c, T);
      int before;
      const int next = turn(cnt + C_RARR + rb, cnt + C_ROUTE, s_t, before);
      if (before == NQ - 1) {
        fold_router<MT>(rb, rp, logits, gate_out, s_c, T, ne);
        if (tid == 0) cnt[C_RARR + rb] = 0;
        publish(cnt + C_LOGITS);
        __syncthreads();
      }
      return next;
    };
    if (route < routes) route = logit(route, true);
#pragma unroll 1
    while (route < routes) route = logit(route, false);
    if (row < T) await(cnt + C_LOGITS, blocks_r, late);
#pragma unroll 1
    while (row < T) {
      topk_row(logits, row, ne, k, renorm != 0, ids, weights, s_f, s_key);
      row = ticket(cnt + C_TOPK, s_t);
    }
  }
  if (late) atomicExch(cnt + C_ERR, 1);                    // the self-test and the round's check read it
  // ---- the last block out leaves the counters as it found them (a captured graph launches the same kernel again)
  if (arrive(cnt + C_OUT, s_t) == (int) gridDim.x - 1 && tid < NCNT) cnt[tid * LINE] = 0;
}

}  // namespace hcqueue

// ------------------------------------------------------------------------------------------------------------------------------------ the launcher
namespace {

template <typename T>
T* hrq_at(tvm::ffi::TensorView t) {
  return reinterpret_cast<T*>(static_cast<char*>(t.data_ptr()) + t.byte_offset());
}

/// A CUDA tensor of [rows, cols] elements, rows back to back unless ``strided``; ``kind``: 'b' BF16, 'f' FP32, 'i' int32.
void hrq_check(tvm::ffi::TensorView t, const char* what, char kind, int64_t rows, int64_t cols, bool strided = false) {
  using namespace host;
  RuntimeCheck(t.device().device_type == kDLCUDA, what, ": a CUDA tensor");
  const int code = t.dtype().code, bits = t.dtype().bits;
  RuntimeCheck(kind == 'b' ? code == kDLBfloat && bits == 16 : kind == 'f' ? code == kDLFloat && bits == 32 : code == kDLInt && bits == 32, what, ": the wrong dtype");
  int64_t n = 1;
  for (int i = 0; i < t.ndim(); ++i) n *= t.size(i);
  RuntimeCheck(n == rows * cols && (strided ? t.ndim() == 2 && t.stride(1) == 1 && t.size(1) == cols : t.is_contiguous()), what, ": the wrong shape");
  RuntimeCheck(reinterpret_cast<uintptr_t>(hrq_at<char>(t)) % (kind == 'b' ? 16 : 4) == 0, what, ": off the 16-byte grid");
}

/// Floats of scratch a launch works in (``work``).
int64_t hc_read_queue_work() {
  using namespace hcqueue;
  return (int64_t) ND * ROWS * 17 + ROWS * HC + ROWS * LR / 2 + (int64_t) (NQ * (1024 / 16 + 1)) * ROWS * 16;
}
/// int32 counters (``cnt``): zeroed once, zero again behind every launch; [512] (C_ERR) stays 1 when a wait ran out.
int64_t hc_read_queue_counters() { return hcqueue::C_END; }

/// See the head of this file. x [T, 4 N] BF16 (its rows may be strided), x_out [T, 4 N] a buffer of its own when ``write`` (else x); bo [T, N] BF16, inj [T, 4] FP32: the pending half (``write``);
/// w_norm [4 N], w_down [LR, 4 N], w_up [4 N, LR], w_inject [4, 4 N] BF16; mixed [T, N] BF16, inj_out [T, 4] FP32. ``router``: w_router [E, N], w_gate [N] BF16 (``gate``), logits [T, E] FP32, ids
/// [T, k] int32, weights [T, k] FP32, gate_out [T] BF16; without it these are not touched. ``blocks``: how many blocks a launch has at most (the card's SMs).
void hc_read_queue(tvm::ffi::TensorView x, tvm::ffi::TensorView x_out, tvm::ffi::TensorView bo, tvm::ffi::TensorView inj, bool write, tvm::ffi::TensorView w_norm, tvm::ffi::TensorView w_down,
                   tvm::ffi::TensorView w_up, tvm::ffi::TensorView w_inject, double eps, tvm::ffi::TensorView mixed, tvm::ffi::TensorView inj_out, bool router, tvm::ffi::TensorView w_router,
                   tvm::ffi::TensorView w_gate, bool gate, tvm::ffi::TensorView logits, tvm::ffi::TensorView ids, tvm::ffi::TensorView weights, tvm::ffi::TensorView gate_out, int64_t top_k,
                   bool renorm, tvm::ffi::TensorView work, tvm::ffi::TensorView cnt, int64_t blocks) {
  using namespace host;
  using namespace hcqueue;
  const int64_t T = x.size(0);
  RuntimeCheck(T >= 1 && T <= ROWS && blocks >= 1, "1 .. 64 rows");
  hrq_check(x, "x", 'b', T, D, true);
  RuntimeCheck((x.stride(0) & 3) == 0, "x: rows on the 8-byte grid");
  hrq_check(w_norm, "w_norm", 'b', 1, D);
  hrq_check(w_down, "w_down", 'b', LR, D);
  hrq_check(w_up, "w_up", 'b', D, LR);
  hrq_check(w_inject, "w_inject", 'b', HC, D);
  hrq_check(mixed, "mixed", 'b', T, N);
  hrq_check(inj_out, "inj_out", 'f', T, HC);
  if (write) {
    hrq_check(x_out, "x_out", 'b', T, D);
    hrq_check(bo, "bo", 'b', T, N);
    hrq_check(inj, "inj", 'f', T, HC);
    RuntimeCheck(x_out.data_ptr() != x.data_ptr() && inj.data_ptr() != inj_out.data_ptr(), "x_out and inj_out: buffers of their own");
  }
  int64_t ne = 0;
  if (router) {
    ne = w_router.size(0);
    RuntimeCheck(ne % 16 == 0 && ne >= 16 && ne <= 1024 && top_k >= 1 && top_k <= 16 && top_k <= ne, "the router: 16 .. 1024 experts, up to 16 picks");
    hrq_check(w_router, "w_router", 'b', ne, N);
    if (gate) hrq_check(w_gate, "w_gate", 'b', 1, N), hrq_check(gate_out, "gate_out", 'b', T, 1);
    hrq_check(logits, "logits", 'f', T, ne);
    hrq_check(ids, "ids", 'i', T, top_k);
    hrq_check(weights, "weights", 'f', T, top_k);
  }
  hrq_check(work, "work", 'f', 1, hc_read_queue_work());
  hrq_check(cnt, "cnt", 'i', 1, hc_read_queue_counters());
  const cudaStream_t st = LaunchKernel::resolve_device(x.device());
  float *dp = hrq_at<float>(work), *dn = dp + (int64_t) ND * ROWS * 16, *rs = dn + (int64_t) ND * ROWS, *sw = rs + ROWS * HC, *rp = sw + ROWS * LR / 2;
  const int blocks_r = router ? (int) (ne / 16) + (gate ? 1 : 0) : 0;
  const int64_t items = ND > NUP ? ND : NUP;
  const unsigned grid = (unsigned) (blocks < items ? blocks : items);
  const auto go = [&](auto mt, auto wr, auto ro) {
    read_kernel<decltype(mt)::value, decltype(wr)::value, decltype(ro)::value><<<grid, THREADS, 0, st>>>(
        hrq_at<const uint16_t>(x), x.stride(0), hrq_at<const uint16_t>(bo), hrq_at<const float>(inj), hrq_at<uint16_t>(x_out), hrq_at<const uint16_t>(w_norm), hrq_at<const uint16_t>(w_down),
        hrq_at<const uint16_t>(w_up), hrq_at<const uint16_t>(w_inject), (float) eps, hrq_at<uint16_t>(mixed), hrq_at<float>(inj_out), hrq_at<const uint16_t>(w_router),
        hrq_at<const uint16_t>(w_gate), hrq_at<float>(logits), hrq_at<int>(ids), hrq_at<float>(weights), hrq_at<uint16_t>(gate_out), dp, dn, rs, reinterpret_cast<uint16_t*>(sw), rp, hrq_at<int>(cnt),
        (int) T, (int) ne, blocks_r, (int) top_k, renorm ? 1 : 0, 16u);
  };
  const auto rows = [&](auto wr, auto ro) {
    if (T <= 16) go(std::integral_constant<int, 1>{}, wr, ro);
    else if (T <= 32) go(std::integral_constant<int, 2>{}, wr, ro);
    else go(std::integral_constant<int, 4>{}, wr, ro);
  };
  if (router) write ? rows(std::true_type{}, std::true_type{}) : rows(std::false_type{}, std::true_type{});
  else write ? rows(std::true_type{}, std::false_type{}) : rows(std::false_type{}, std::false_type{});
  RuntimeDeviceCheck(cudaGetLastError());
}

}  // namespace
