// nemochonk-1224 (FORMHP-PENALTY): repetition, frequency and presence penalty, the least number of new tokens and the logit bias on the rows of a verify window, each row with the tokens in front of it.
//
// THE RULE is SGLang's (sgl-project/sglang PRs 52035 and 52054, Apache-2.0, csrc/sampling/verify_penalties.cuh and penalty_counts.cuh), as Basalt has it, too (MIT, include/basalt/kernels/sampler.hpp
// penalty_rows): row j of a window decides what follows the window's token j, so it counts the answer so far and the window's tokens 1..j -- exactly what plain decoding counts when it picks that token, and
// a draft cannot change which tokens are penalised. Token 0 is the last one decided, it is in the count already. After the accept the accepted drafts and the token behind them are counted on the card.
//
// NOT TAKEN is their kernel: it walks a token tree of up to 2048 nodes (bitmaps, a list of touched entries, staged rows, two barriers). A window here is a chain of at most kRowsMax rows. A thread takes 16
// bytes of vocabulary and all rows of its request: one read of the counts, and from row to row one comparison with the token that joined. No shared memory, no barrier; the bias in the same pass.
//
// The arithmetic is theirs to the rounding: the additive part in fp32, rounded to the logits' format once, then the repetition, then the bias.
#pragma once

#ifndef FLLIPER_KERNEL_CPU_SIM
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>
#endif

#include <cmath>
#include <cstdint>

namespace device::rowpen {

constexpr int kThreads = 128;
constexpr int kRowsMax = 16;

// one entry a seat (counts, bias: a row of `vocab`)
struct Tables {
  int32_t* counts;         // how often the answer holds a token
  int32_t* lens;           // tokens of the answer
  const float* frequency;  // 0 = none
  const float* presence;   // 0 = none
  const float* repetition; // 1 = none
  const int32_t* least;    // no stop token before the answer has so many; 0 = none
  const int64_t* stops;    // [seats, n_stops], < 0 = none
  const float* bias;
  const int32_t* biased;   // 0: this seat's row of `bias` is empty, it is not read
  int32_t n_stops, vocab;
};

struct ApplyArgs {
  void* logits;
  int64_t ld;            // logits from row to row
  const void* window;    // [requests * rows]
  const int64_t* seats;  // [requests]
  Tables t;
  int32_t rows;
  bool window64;
};

__device__ __forceinline__ float rp_f32(float v) { return v; }
__device__ __forceinline__ float rp_f32(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ void rp_put(float& d, float v) { d = v; }
__device__ __forceinline__ void rp_put(__nv_bfloat16& d, float v) { d = __float2bfloat16_rn(v); }
template <typename T>
__device__ __forceinline__ float rp_round(float v) {
  T t;
  rp_put(t, v);
  return rp_f32(t);
}

template <typename T, int N>
struct alignas(16) Vec {
  T e[N];
};

// grid (chunks of the vocabulary, requests); a thread: 16 bytes of every row
template <typename T>
__global__ void __launch_bounds__(kThreads) row_penalties_kernel(const ApplyArgs a) {
  constexpr int N = 16 / sizeof(T);
  const int64_t v0 = (int64_t) (blockIdx.x * kThreads + threadIdx.x) * N;
  if (v0 >= a.t.vocab) return;
  const int b = blockIdx.y;
  const int64_t s = a.seats[b];
  const float freq = a.t.frequency[s], pres = a.t.presence[s], rep = a.t.repetition[s];
  const int least = a.t.least[s], len = a.t.lens[s];
  const bool has_bias = a.t.biased[s] != 0;
  if (freq == 0.0f && pres == 0.0f && rep == 1.0f && len >= least && !has_bias) return;  // a request without any of it in a mixed batch

  const int32_t* counts = a.t.counts + s * a.t.vocab + v0;
  int c[N];
  for (int i = 0; i < N; i += 4) {
    const Vec<int32_t, 4> q = *reinterpret_cast<const Vec<int32_t, 4>*>(counts + i);
    for (int k = 0; k < 4; ++k) c[i + k] = q.e[k];
  }
  float bias[N];
  if (has_bias) {
    const float* bp = a.t.bias + s * a.t.vocab + v0;
    for (int i = 0; i < N; i += 4) {
      const Vec<float, 4> q = *reinterpret_cast<const Vec<float, 4>*>(bp + i);
      for (int k = 0; k < 4; ++k) bias[i + k] = q.e[k];
    }
  }
  unsigned stop = 0;  // which of this thread's tokens would end the answer; asked only while it may not end yet
  if (len < least) {
    for (int k = 0; k < a.t.n_stops; ++k) {
      const int64_t t = a.t.stops[s * a.t.n_stops + k] - v0;
      if (t >= 0 && t < N) stop |= 1u << (int) t;
    }
  }

  T* row = static_cast<T*>(a.logits) + (int64_t) b * a.rows * a.ld + v0;
  for (int j = 0; j < a.rows; ++j, row += a.ld) {
    if (j > 0) {
      const int64_t i = (int64_t) b * a.rows + j;
      const int64_t t = (a.window64 ? static_cast<const int64_t*>(a.window)[i] : (int64_t) static_cast<const int32_t*>(a.window)[i]) - v0;
      if (t >= 0 && t < N) ++c[(int) t];
    }
    const bool early = len + j < least;
    Vec<T, N> x = *reinterpret_cast<const Vec<T, N>*>(row);
    for (int i = 0; i < N; ++i) {
      float l = rp_f32(x.e[i]);
      if (c[i] > 0) {
        l = rp_round<T>(l - (freq * (float) c[i] + pres));
        l = l < 0.0f ? l * rep : l / rep;
      }
      if (early && (stop >> i & 1u)) l = -INFINITY;
      if (has_bias) l = rp_round<T>(l) + bias[i];
      rp_put(x.e[i], l);
    }
    *reinterpret_cast<Vec<T, N>*>(row) = x;
  }
}

// ONE row a request that a drafter is about to pick from: the same rule, so that it proposes what the target will say. Its columns may be a list of its own (`ids`: the token of each), and where its head
// scores a few candidates only the rest is -inf: those columns are left as they are, nothing is looked up for them. `drafts`: the tokens it has proposed behind the last accept so far.
struct DraftArgs {
  void* logits;            // [requests, cols]
  int64_t ld;
  const void* ids;         // [cols]; null: column = token
  const int64_t* drafts;   // [requests * n_drafts]
  const int64_t* seats;
  Tables t;
  int32_t cols, n_drafts;
  bool ids64;
};

constexpr int kDraftSpan = 8;  // columns a thread, 128 apart: every load of a block is one piece

// grid (chunks of the columns, requests)
template <typename T>
__global__ void __launch_bounds__(kThreads) draft_penalties_kernel(const DraftArgs a) {
  const int b = blockIdx.y;
  const int64_t s = a.seats[b];
  const float freq = a.t.frequency[s], pres = a.t.presence[s], rep = a.t.repetition[s];
  const bool early = a.t.lens[s] + a.n_drafts < a.t.least[s], has_bias = a.t.biased[s] != 0;
  if (freq == 0.0f && pres == 0.0f && rep == 1.0f && !early && !has_bias) return;
  T* row = static_cast<T*>(a.logits) + (int64_t) b * a.ld;
  const int32_t* counts = a.t.counts + s * a.t.vocab;
  for (int k = 0; k < kDraftSpan; ++k) {
    const int64_t col = ((int64_t) blockIdx.x * kDraftSpan + k) * kThreads + threadIdx.x;
    if (col >= a.cols) return;
    float l = rp_f32(row[col]);
    if (l == -INFINITY) continue;
    const int64_t t = a.ids == nullptr ? col : a.ids64 ? static_cast<const int64_t*>(a.ids)[col] : (int64_t) static_cast<const int32_t*>(a.ids)[col];
    int c = counts[t];
    for (int j = 0; j < a.n_drafts; ++j) c += a.drafts[(int64_t) b * a.n_drafts + j] == t;
    if (c > 0) {
      l = rp_round<T>(l - (freq * (float) c + pres));
      l = l < 0.0f ? l * rep : l / rep;
    }
    if (early)
      for (int j = 0; j < a.t.n_stops; ++j)
        if (a.t.stops[s * a.t.n_stops + j] == t) l = -INFINITY;
    if (has_bias) l = rp_round<T>(l) + a.t.bias[s * a.t.vocab + t];
    rp_put(row[col], l);
  }
}

struct CommitArgs {
  const void* tokens;     // [requests * rows]: what every row decided
  const int32_t* taken;   // [requests]: the first `taken` of them are the answer's
  const int64_t* seats;
  int32_t* counts;
  int32_t* lens;
  int32_t requests, rows, vocab;
  bool tokens64;
};

// a thread a row
__global__ void row_penalties_commit_kernel(const CommitArgs a) {
  const int i = blockIdx.x * kThreads + threadIdx.x;
  if (i >= a.requests * a.rows) return;
  const int b = i / a.rows, j = i % a.rows, n = a.taken[b];
  const int64_t s = a.seats[b];
  if (j == 0) atomicAdd(a.lens + s, n);
  if (j >= n) return;
  const int64_t t = a.tokens64 ? static_cast<const int64_t*>(a.tokens)[i] : (int64_t) static_cast<const int32_t*>(a.tokens)[i];
  if (t >= 0 && t < a.vocab) atomicAdd(a.counts + s * a.vocab + t, 1);  // a request's own tokens can repeat
}

}  // namespace device::rowpen

#ifndef FLLIPER_KERNEL_CPU_SIM

namespace host {

// logits [requests * rows, vocab] (float32 or bfloat16) in place; window [requests, rows]; seats int64 [requests]; the tables: device::rowpen::Tables
inline void row_penalties(const tvm::ffi::TensorView logits, const tvm::ffi::TensorView window, const tvm::ffi::TensorView seats, const tvm::ffi::TensorView counts, const tvm::ffi::TensorView lens,
                          const tvm::ffi::TensorView frequency, const tvm::ffi::TensorView presence, const tvm::ffi::TensorView repetition, const tvm::ffi::TensorView least,
                          const tvm::ffi::TensorView stops, const tvm::ffi::TensorView bias, const tvm::ffi::TensorView biased) {
  using namespace device::rowpen;
  const int64_t n = seats.size(0), rows = window.size(1), v = counts.size(1), ld = logits.size(0) > 1 ? logits.stride(0) : v;
  const bool wide = logits.dtype().bits == 32;
  const int per = wide ? 4 : 8;
  RuntimeCheck(rows >= 1 && rows <= kRowsMax && logits.size(0) == n * rows && logits.size(1) == v && window.size(0) == n, "row_penalties: ", logits.size(0), " rows for ", n, " requests of ", rows);
  RuntimeCheck(v % per == 0 && ld % per == 0 && reinterpret_cast<uintptr_t>(logits.data_ptr()) % 16 == 0 && counts.is_contiguous(), "row_penalties: vocabulary ", v, " stride ", ld);
  RuntimeCheck(window.stride(1) == 1 && (n == 1 || window.stride(0) == rows), "row_penalties: the window is not in one piece");
  const ApplyArgs a{logits.data_ptr(), ld, window.data_ptr(), static_cast<const int64_t*>(seats.data_ptr()),
                    Tables{static_cast<int32_t*>(counts.data_ptr()), static_cast<int32_t*>(lens.data_ptr()), static_cast<const float*>(frequency.data_ptr()),
                           static_cast<const float*>(presence.data_ptr()), static_cast<const float*>(repetition.data_ptr()), static_cast<const int32_t*>(least.data_ptr()),
                           static_cast<const int64_t*>(stops.data_ptr()), static_cast<const float*>(bias.data_ptr()), static_cast<const int32_t*>(biased.data_ptr()),
                           static_cast<int32_t>(stops.size(1)), static_cast<int32_t>(v)},
                    static_cast<int32_t>(rows), window.dtype().bits == 64};
  const dim3 grid(static_cast<unsigned>(div_ceil(v, static_cast<int64_t>(kThreads * per))), static_cast<unsigned>(n));
  if (wide)
    LaunchKernel(grid, dim3(kThreads), logits.device())(row_penalties_kernel<float>, a);
  else
    LaunchKernel(grid, dim3(kThreads), logits.device())(row_penalties_kernel<__nv_bfloat16>, a);
}

// logits [requests, cols] (float32 or bfloat16) in place; ids [cols] (empty: column = token); drafts int64 [requests, k >= 0]; seats int64 [requests]
inline void draft_penalties(const tvm::ffi::TensorView logits, const tvm::ffi::TensorView ids, const tvm::ffi::TensorView drafts, const tvm::ffi::TensorView seats, const tvm::ffi::TensorView counts,
                            const tvm::ffi::TensorView lens, const tvm::ffi::TensorView frequency, const tvm::ffi::TensorView presence, const tvm::ffi::TensorView repetition,
                            const tvm::ffi::TensorView least, const tvm::ffi::TensorView stops, const tvm::ffi::TensorView bias, const tvm::ffi::TensorView biased) {
  using namespace device::rowpen;
  const int64_t n = seats.size(0), cols = logits.size(1), k = drafts.numel() / n;
  RuntimeCheck(logits.size(0) == n && k <= kRowsMax && counts.is_contiguous(), "draft_penalties: ", logits.size(0), " rows for ", n, " requests, ", k, " drafts");
  RuntimeCheck(ids.numel() == cols || (ids.numel() == 0 && cols <= counts.size(1)), "draft_penalties: ", ids.numel(), " tokens for ", cols, " columns");
  const DraftArgs a{logits.data_ptr(), n > 1 ? logits.stride(0) : cols, ids.numel() > 0 ? ids.data_ptr() : nullptr, static_cast<const int64_t*>(drafts.data_ptr()),
                    static_cast<const int64_t*>(seats.data_ptr()),
                    Tables{static_cast<int32_t*>(counts.data_ptr()), static_cast<int32_t*>(lens.data_ptr()), static_cast<const float*>(frequency.data_ptr()),
                           static_cast<const float*>(presence.data_ptr()), static_cast<const float*>(repetition.data_ptr()), static_cast<const int32_t*>(least.data_ptr()),
                           static_cast<const int64_t*>(stops.data_ptr()), static_cast<const float*>(bias.data_ptr()), static_cast<const int32_t*>(biased.data_ptr()),
                           static_cast<int32_t>(stops.size(1)), static_cast<int32_t>(counts.size(1))},
                    static_cast<int32_t>(cols), static_cast<int32_t>(k), ids.numel() > 0 && ids.dtype().bits == 64};
  const dim3 grid(static_cast<unsigned>(div_ceil(cols, static_cast<int64_t>(kThreads * kDraftSpan))), static_cast<unsigned>(n));
  if (logits.dtype().bits == 32)
    LaunchKernel(grid, dim3(kThreads), logits.device())(draft_penalties_kernel<float>, a);
  else
    LaunchKernel(grid, dim3(kThreads), logits.device())(draft_penalties_kernel<__nv_bfloat16>, a);
}

// tokens int32 or int64 [requests * rows], taken int32 [requests]
inline void row_penalties_commit(const tvm::ffi::TensorView tokens, const tvm::ffi::TensorView taken, const tvm::ffi::TensorView seats, const tvm::ffi::TensorView counts,
                                 const tvm::ffi::TensorView lens) {
  using namespace device::rowpen;
  const int64_t n = taken.size(0), all = tokens.numel();
  RuntimeCheck(n >= 1 && all % n == 0 && seats.size(0) == n && taken.dtype().bits == 32, "row_penalties_commit: ", all, " tokens for ", n, " requests");
  const CommitArgs a{tokens.data_ptr(), static_cast<const int32_t*>(taken.data_ptr()), static_cast<const int64_t*>(seats.data_ptr()),
                     static_cast<int32_t*>(counts.data_ptr()), static_cast<int32_t*>(lens.data_ptr()), static_cast<int32_t>(n), static_cast<int32_t>(all / n), static_cast<int32_t>(counts.size(1)),
                     tokens.dtype().bits == 64};
  LaunchKernel(dim3(static_cast<unsigned>(div_ceil(all, static_cast<int64_t>(kThreads)))), dim3(kThreads), tokens.device())(row_penalties_commit_kernel, a);
}

}  // namespace host

#endif
