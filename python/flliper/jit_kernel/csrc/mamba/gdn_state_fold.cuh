// jit_kernel/csrc/mamba/gdn_state_fold.cuh -- qwen-v100-1223 (FORMHP-GDN-ASIDE): the rows a check pass had accepted, folded into the GDN states of all layers by a FEW blocks, so that the draft of
// the next round runs beside it.
//
// WHY. FORMHP-TAILCLOCK, 23.12.2026: the fold is 160 us a session and round, 1.29 ms with eight, and the draft waits for it. It is a copy: 108 MiB of states a session read, 108 written. The Triton
// kernel of layers/attention/fla/gdn_replayssm_spec_decode.py (gdn_replayssm_compact_commit_kernel) does it with 4608 blocks a session, and a grid of that size leaves nothing of the card to a
// kernel of another stream until its last block has been handed out (Gilman et al. 2020, "Demystifying the Placement Policies of the NVIDIA GPU Thread Block Scheduler"). Beside the draft the fold
// has two milliseconds: it needs memory, not blocks.
//
// HOW. ``blocks`` blocks stay for the whole job, each takes every ``blocks``-th item; an item is 32 value rows of one head of one layer of one session, 16 KiB in one piece of memory, a thread a key
// column. All of an item's loads go out before the first is used. Nothing is claimed, counted or waited for: which block does what follows from its number.
//
// ARITHMETIC, as the Triton kernel's: S' = S e^(g_0 + .. + g_n-1) + sum_t k_t u_t e^(g_t+1 + .. + g_n-1), k_t and u_t the ring's BF16 pairs (value + low part). There the pairs are multiplied part by
// part in BF16 products; here their sum is formed in FP32 first, which holds it exactly, and the sum over t is a chain of fused multiply-adds: a rounding or two less, not bit-equal, by design. A
// session that crosses a cache boundary leaves the state BEHIND that row in a slot of its own: the sum stops there, is stored, decays on and goes on.
//
// TEMPLATE: Basalt v0.10.0 (a4cfc94), MIT, Copyright (c) 2026 Jesus Gulfo, src/models/qwen4exp/kernels/verify_kernels_gdn.cuh:180-360 (gdn_step_commit_block, commit_drain) and
// src/models/qwen4exp/decode/verify/commit.cpp:234-300: the commit on a stream of its own from 32 blocks that walk over the items, an item a quarter of a head. NOT taken over: the counter the items
// are claimed from (they cost the same here, and a counter wants a reset in front of every launch), the finisher in the next check pass. No line is copied.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#ifndef GSF_K  // the state of a head is GSF_V x GSF_K, the ring holds GSF_L rows (gdn_state_fold.py, from the pool's tensors)
#define GSF_K 128
#endif
#ifndef GSF_V
#define GSF_V 128
#endif
#ifndef GSF_L
#define GSF_L 16
#endif

namespace gdnfold {

constexpr int K = GSF_K, V = GSF_V, L = GSF_L;
constexpr int THREADS = K, WARPS = K / 32;
constexpr int VR = 32, PARTS = V / VR;   // an item: VR value rows of a head
constexpr int MINE = L / WARPS;          // the ring rows whose updates a warp brings
constexpr int MAX_ROWS = 64;             // sessions of a commit
static_assert(K % 32 == 0 && V % VR == 0 && (L & (L - 1)) == 0 && L % WARPS == 0 && THREADS >= MAX_ROWS && THREADS <= 1024, "a head of this shape is not what the kernel is written for");

/// One index a session, int32 or int64, ``step`` elements apart.
struct Ints {
  const void* p;
  int64_t step;
  bool wide;
};

struct Fold {
  float* state;                    // [layers, slots, heads, V, K]
  const uint16_t *d, *k, *dl, *kl; // the ring: updates [layers, ring rows, heads, L, V], keys [layers, ring rows, key heads, L, K], and their low parts (null: none)
  const float* g;                  // log decays [layers, ring rows, heads, L]
  int64_t state_layer, state_slot, d_layer, d_row, k_layer, k_row, dl_layer, dl_row, kl_layer, kl_row, g_layer, g_row;
  const int32_t *held, *first;     // by ring row: the rows it holds, the cell of the first
  const int8_t* due;               // by ring row: fold now
  Ints slot, row, kept, snap, step;
  int layers, rows, heads, key_heads;
};

__device__ __forceinline__ int64_t at(const Ints& x, int i) {
  return x.wide ? static_cast<const int64_t*>(x.p)[i * x.step] : static_cast<int64_t>(static_cast<const int32_t*>(x.p)[i * x.step]);
}

__device__ __forceinline__ float bf(uint16_t x) { return __uint_as_float(static_cast<uint32_t>(x) << 16); }

/// h += the ring rows ``from`` .. ``to`` - 1.
__device__ __forceinline__ void add(float (&h)[VR], const float (&key)[L], const float4 (*up)[VR / 4], int from, int to) {
#pragma unroll
  for (int t = 0; t < L; ++t) {
    if (t < from || t >= to) continue;
#pragma unroll
    for (int q = 0; q < VR / 4; ++q) {
      const float4 u = up[t][q];
      h[4 * q] = fmaf(key[t], u.x, h[4 * q]);
      h[4 * q + 1] = fmaf(key[t], u.y, h[4 * q + 1]);
      h[4 * q + 2] = fmaf(key[t], u.z, h[4 * q + 2]);
      h[4 * q + 3] = fmaf(key[t], u.w, h[4 * q + 3]);
    }
  }
}

__global__ void __launch_bounds__(THREADS) gdn_state_fold_kernel(const Fold f) {
  __shared__ float4 s_up[2][L][VR / 4];  // the updates of an item, decayed to the end of their stretch; the next item has the other half
  __shared__ int s_of[6][MAX_ROWS];      // a session's: state slot, ring row, first cell, rows to fold, snapshot's slot, rows in front of the snapshot
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (tid < f.rows) {
    const int64_t slot = at(f.slot, tid), row = at(f.row, tid);
    const int held = f.held[row];
    int cut = 0;
    int64_t to = -1;
    if (f.snap.p != nullptr) {
      const int64_t step = at(f.step, tid);
      to = at(f.snap, tid);
      if (slot >= 0 && to >= 0 && step >= 0) cut = held - static_cast<int>(at(f.kept, tid)) + static_cast<int>(step) + 1;
    }
    s_of[0][tid] = static_cast<int>(slot);
    s_of[1][tid] = static_cast<int>(row);
    s_of[2][tid] = f.first[row];
    s_of[3][tid] = slot >= 0 && f.due[row] != 0 ? held : 0;
    s_of[4][tid] = static_cast<int>(to);
    s_of[5][tid] = cut > 0 ? cut : 0;
  }
  __syncthreads();

  const int total = f.layers * f.rows * f.heads * PARTS;
  int half = 0;
  for (int i = blockIdx.x; i < total; i += gridDim.x) {
    const int part = i % PARTS, of_heads = i / PARTS, head = of_heads % f.heads, of_rows = of_heads / f.heads, b = of_rows % f.rows, layer = of_rows / f.rows;
    const int n = s_of[3][b], cut = s_of[5][b], cells = n > cut ? n : cut;
    if (cells == 0) continue;
    const int64_t row = s_of[1][b];
    const int first = s_of[2][b], key_head = head / (f.heads / f.key_heads);
    const int64_t in_head = static_cast<int64_t>(head * V + part * VR) * K + tid;
    float* const st = f.state + layer * f.state_layer + s_of[0][b] * f.state_slot + in_head;
    const int64_t key_at = static_cast<int64_t>(key_head * L) * K + tid, up_at = static_cast<int64_t>(head * L) * V + part * VR + lane;
    const uint16_t *const kh = f.k + layer * f.k_layer + row * f.k_row + key_at, *const kl = f.kl == nullptr ? nullptr : f.kl + layer * f.kl_layer + row * f.kl_row + key_at;
    const uint16_t *const dh = f.d + layer * f.d_layer + row * f.d_row + up_at, *const dl = f.dl == nullptr ? nullptr : f.dl + layer * f.dl_layer + row * f.dl_row + up_at;
    const float* const gh = f.g + layer * f.g_layer + row * f.g_row + head * L;

    float h[VR], key[L], up[MINE], ends[MINE];
#pragma unroll
    for (int r = 0; r < VR; ++r) h[r] = st[r * K];
#pragma unroll
    for (int t = 0; t < L; ++t) {
      const int c = (first + t) & (L - 1);
      key[t] = 0.0f;
      if (t < cells) key[t] = kl == nullptr ? bf(kh[c * K]) : bf(kh[c * K]) + bf(kl[c * K]);
    }
#pragma unroll
    for (int j = 0; j < MINE; ++j) {
      const int t = j * WARPS + warp, c = (first + t) & (L - 1);
      up[j] = 0.0f;
      if (t < cells) up[j] = dl == nullptr ? bf(dh[c * V]) : bf(dh[c * V]) + bf(dl[c * V]);
    }
    float sum = 0.0f, sum_cut = 0.0f;    // the log decays up to and with a row
#pragma unroll
    for (int t = 0; t < L; ++t) {
      if (t < cells) sum += gh[(first + t) & (L - 1)];
      if (t + 1 == cut) sum_cut = sum;
      if (t % WARPS == warp) ends[t / WARPS] = sum;
    }
#pragma unroll
    for (int j = 0; j < MINE; ++j) {
      const int t = j * WARPS + warp;
      if (t < cells) reinterpret_cast<float*>(s_up[half][t])[lane] = up[j] * expf((t < cut ? sum_cut : sum) - ends[j]);
    }
    __syncthreads();

    const float fade = expf(cut > 0 ? sum_cut : sum);
#pragma unroll
    for (int r = 0; r < VR; ++r) h[r] *= fade;
    if (cut > 0) {
      add(h, key, s_up[half], 0, cut);
      float* const sn = f.state + layer * f.state_layer + s_of[4][b] * f.state_slot + in_head;
      const float on = expf(sum - sum_cut);
#pragma unroll
      for (int r = 0; r < VR; ++r) {
        sn[r * K] = h[r];
        h[r] *= on;
      }
    }
    if (n > 0) {
      add(h, key, s_up[half], cut, n);
#pragma unroll
      for (int r = 0; r < VR; ++r) st[r * K] = h[r];
    }
    half ^= 1;
  }
}

}  // namespace gdnfold

namespace {

template <typename T>
T* gsf_at(tvm::ffi::TensorView t) {
  return reinterpret_cast<T*>(static_cast<char*>(t.data_ptr()) + t.byte_offset());
}

void gsf_check(tvm::ffi::TensorView t, const char* what, DLDataTypeCode code, int bits) {
  using namespace host;
  RuntimeCheck(t.device().device_type == kDLCUDA, what, ": a CUDA tensor");
  RuntimeCheck(t.dtype().code == code && t.dtype().bits == bits, what, ": the wrong dtype");
}

/// A tensor of the pool, [layers, slots or ring rows, ...]: what lies behind the second dimension is in one piece.
void gsf_pool(tvm::ffi::TensorView t, const char* what, DLDataTypeCode code, int bits, int64_t layers, int64_t a, int64_t b, int64_t c) {
  using namespace host;
  gsf_check(t, what, code, bits);
  RuntimeCheck(t.ndim() == (c > 0 ? 5 : 4) && t.size(0) == layers && t.size(2) == a && t.size(3) == b && (c <= 0 || t.size(4) == c), what, ": the wrong shape");
  RuntimeCheck(c > 0 ? t.stride(4) == 1 && t.stride(3) == c && t.stride(2) == b * c : t.stride(3) == 1 && t.stride(2) == b, what, ": a head is not in one piece");
}

gdnfold::Ints gsf_ints(tvm::ffi::TensorView t, const char* what, int64_t rows) {
  using namespace host;
  RuntimeCheck(t.device().device_type == kDLCUDA && t.dtype().code == kDLInt && (t.dtype().bits == 32 || t.dtype().bits == 64), what, ": int32 or int64 on the card");
  RuntimeCheck(t.ndim() == 1 && t.size(0) == rows, what, ": one a session");
  return {gsf_at<const void>(t), t.stride(0), t.dtype().bits == 64};
}

/// See the head of this file. state [layers, slots, heads, V, K] FP32; d [layers, ring rows, heads, L, V], k [layers, ring rows, key heads, L, K] BF16, d_low / k_low like them (both or none); g
/// [layers, ring rows, heads, L] FP32; held, first [ring rows] int32 and due [ring rows] int8: the ring's cursors, already advanced by ``kept``; slots, rows, kept [sessions]: state slot (< 0: no
/// session), ring row, rows just accepted; snaps, steps [sessions] (both or none): the slot that takes the state behind accepted row ``steps`` (< 0: none). The cursors are only read.
void gdn_state_fold(tvm::ffi::TensorView state, tvm::ffi::TensorView d, tvm::ffi::TensorView k, tvm::ffi::TensorView g, tvm::ffi::Optional<tvm::ffi::TensorView> d_low,
                    tvm::ffi::Optional<tvm::ffi::TensorView> k_low, tvm::ffi::TensorView held, tvm::ffi::TensorView first, tvm::ffi::TensorView due, tvm::ffi::TensorView slots,
                    tvm::ffi::TensorView rows, tvm::ffi::TensorView kept, tvm::ffi::Optional<tvm::ffi::TensorView> snaps, tvm::ffi::Optional<tvm::ffi::TensorView> steps, int64_t blocks) {
  using namespace host;
  using namespace gdnfold;
  RuntimeCheck(state.ndim() == 5 && k.ndim() == 5, "state and keys: five dimensions");
  const int64_t layers = state.size(0), heads = state.size(2), key_heads = k.size(2), ring = d.size(1), n = slots.size(0);
  RuntimeCheck(n >= 1 && n <= MAX_ROWS, "1 .. ", MAX_ROWS, " sessions, got ", n);
  RuntimeCheck(key_heads >= 1 && heads % key_heads == 0, "value heads ", heads, " of key heads ", key_heads);
  gsf_pool(state, "state", kDLFloat, 32, layers, heads, V, K);
  gsf_pool(d, "d", kDLBfloat, 16, layers, heads, L, V);
  gsf_pool(k, "k", kDLBfloat, 16, layers, key_heads, L, K);
  gsf_pool(g, "g", kDLFloat, 32, layers, heads, L, 0);
  RuntimeCheck(d_low.has_value() == k_low.has_value() && snaps.has_value() == steps.has_value(), "low parts and snapshots come in pairs");
  gsf_check(held, "held", kDLInt, 32);
  gsf_check(first, "first", kDLInt, 32);
  gsf_check(due, "due", kDLInt, 8);
  RuntimeCheck(k.size(1) >= ring && g.size(1) >= ring && held.is_contiguous() && first.is_contiguous() && due.is_contiguous() && held.numel() >= ring && first.numel() >= ring && due.numel() >= ring,
               "the ring's cursors: one a ring row");
  Fold f{};
  f.state = gsf_at<float>(state);
  f.d = gsf_at<const uint16_t>(d);
  f.k = gsf_at<const uint16_t>(k);
  f.g = gsf_at<const float>(g);
  f.state_layer = state.stride(0), f.state_slot = state.stride(1), f.d_layer = d.stride(0), f.d_row = d.stride(1), f.k_layer = k.stride(0), f.k_row = k.stride(1), f.g_layer = g.stride(0),
  f.g_row = g.stride(1);
  if (d_low.has_value()) {
    gsf_pool(d_low.value(), "d_low", kDLBfloat, 16, layers, heads, L, V);
    gsf_pool(k_low.value(), "k_low", kDLBfloat, 16, layers, key_heads, L, K);
    f.dl = gsf_at<const uint16_t>(d_low.value());
    f.kl = gsf_at<const uint16_t>(k_low.value());
    f.dl_layer = d_low.value().stride(0), f.dl_row = d_low.value().stride(1), f.kl_layer = k_low.value().stride(0), f.kl_row = k_low.value().stride(1);
  }
  f.held = gsf_at<const int32_t>(held);
  f.first = gsf_at<const int32_t>(first);
  f.due = gsf_at<const int8_t>(due);
  f.slot = gsf_ints(slots, "slots", n);
  f.row = gsf_ints(rows, "rows", n);
  f.kept = gsf_ints(kept, "kept", n);
  if (snaps.has_value()) {
    f.snap = gsf_ints(snaps.value(), "snaps", n);
    f.step = gsf_ints(steps.value(), "steps", n);
  }
  f.layers = static_cast<int>(layers), f.rows = static_cast<int>(n), f.heads = static_cast<int>(heads), f.key_heads = static_cast<int>(key_heads);
  const int64_t items = layers * n * heads * PARTS;
  RuntimeCheck(blocks >= 1 && items < (int64_t{1} << 30), "blocks ", blocks, ", items ", items);
  LaunchKernel(dim3(static_cast<unsigned>(blocks < items ? blocks : items)), dim3(THREADS), state.device())(gdn_state_fold_kernel, f);
}

}  // namespace
