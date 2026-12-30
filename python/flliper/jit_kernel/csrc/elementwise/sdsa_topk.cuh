// SDSA indexer top-k with the page-table gather fused (nemochonk-1221, line experten, task d).
//
// The selection primitives (order_key, the 11 + 11 + 10 bit radix passes, the warp-aggregated histogram, the reverse suffix scans, the
// ordered 4-wide compaction, the f32 / register-cached / packed-candidate stages) and the chunk / merge / group kernels are Basalt v0.1.0's,
// src/models/mistral5/kernels/sdsa_topk.cuh and sdsa.cu (idx_topk_*), MIT License, Copyright (c) 2026 Jesus Gulfo -- taken over unchanged
// in their arithmetic: bit-exact with a full 32-bit order_key radix select, a tie at the k-th key goes to the LOWER position, the picks come
// out in ascending position order. Changed here:
//   * a row's causal length is pos[r] + 1 clamped to the score width L (the pool path scores a request's whole page-table width);
//   * the stage that writes a row's picks writes the page-table SLOT of each picked position (page[i]) -- the post-processing the model ran
//     as three torch kernels (dead test, where, page gather) -- and a row whose causal length is <= K takes every position 0 .. n-1 in order,
//     then -1 up to K (what the pool path's dead test leaves of a top-k over a row with fewer causal keys than K);
//   * no PDL (the model's graphs replay these launches as recorded).
#include <sgl_kernel_next/tensor.h>
#include <sgl_kernel_next/utils.h>

#include <sgl_kernel_next/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

namespace sdsa_topk_detail {

constexpr int kTopThreads = 1024;
constexpr int kTopHistBins = 2048;  // 11 bits (passes 0 & 1); 1024 bins (10 bits) for pass 2
constexpr int kTopMergeFan = 8;     // chunks a group block merges (Basalt idx_topk_group_kernel)

__device__ __forceinline__ uint32_t order_key(float f) {
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

struct TopRadixShared {
  uint32_t hist[kTopHistBins];
  int32_t wsum[32];
  int32_t wt[32];
  uint32_t thr_bin;
  uint32_t need;
  uint32_t eq_total;
};

__device__ __forceinline__ void hist_add_warp(uint32_t* hist, bool valid, uint32_t bin, int lane) {
  const uint32_t k = valid ? bin : 0xffffffffu;
  const uint32_t m = __match_any_sync(0xffffffffu, k);
  if (valid && lane == (__ffs(m) - 1)) atomicAdd(&hist[bin], (uint32_t)__popc(m));
}

// Parallel reverse suffix scan over 2048 bins (2 bins/thread across 1024 threads).
__device__ __forceinline__ void find_thr_bin_2048(TopRadixShared& sm, uint32_t want) {
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  const int b0 = tid * 2, b1 = b0 + 1;
  const uint32_t c0 = sm.hist[b0], c1 = sm.hist[b1];
  uint32_t pair_above = c0 + c1;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const uint32_t y = __shfl_down_sync(0xffffffffu, pair_above, o);
    if (lane + o < 32) pair_above += y;
  }
  if (lane == 0) sm.wsum[warp] = (int32_t)pair_above;
  __syncthreads();
  uint32_t wv = (uint32_t)sm.wsum[lane];
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const uint32_t y = __shfl_down_sync(0xffffffffu, wv, o);
    if (lane + o < 32) wv += y;
  }
  const uint32_t hi_val = __shfl_sync(0xffffffffu, wv, warp < 31 ? warp + 1 : 31);
  const uint32_t hi_warps = warp < 31 ? hi_val : 0u;
  const uint32_t above_b0 = pair_above + hi_warps;
  const uint32_t above_b1 = above_b0 - c0;
  const uint32_t strict_b1 = above_b1 - c1;
  if (above_b1 >= want && strict_b1 < want) {
    sm.thr_bin = (uint32_t)b1;
    sm.need = want - strict_b1;
    sm.eq_total = c1;
  } else if (above_b0 >= want && above_b1 < want) {
    sm.thr_bin = (uint32_t)b0;
    sm.need = want - above_b1;
    sm.eq_total = c0;
  }
  __syncthreads();
}

// Parallel reverse suffix scan over 1024 bins (1 bin/thread across 1024 threads).
__device__ __forceinline__ void find_thr_bin_1024(TopRadixShared& sm, uint32_t want) {
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  const uint32_t c0 = sm.hist[tid];
  uint32_t above = c0;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const uint32_t y = __shfl_down_sync(0xffffffffu, above, o);
    if (lane + o < 32) above += y;
  }
  if (lane == 0) sm.wsum[warp] = (int32_t)above;
  __syncthreads();
  uint32_t wv = (uint32_t)sm.wsum[lane];
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const uint32_t y = __shfl_down_sync(0xffffffffu, wv, o);
    if (lane + o < 32) wv += y;
  }
  const uint32_t hi_val = __shfl_sync(0xffffffffu, wv, warp < 31 ? warp + 1 : 31);
  const uint32_t hi_warps = warp < 31 ? hi_val : 0u;
  const uint32_t at_or_above = above + hi_warps;
  const uint32_t strict_above = at_or_above - c0;
  if (at_or_above >= want && strict_above < want) {
    sm.thr_bin = (uint32_t)tid;
    sm.need = want - strict_above;
    sm.eq_total = c0;
  }
  __syncthreads();
}

__device__ __forceinline__ int block_excl_scan(int32_t* scratch, int cnt, int& total) {
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  int inc = cnt;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, inc, o);
    if (lane >= o) inc += y;
  }
  if (lane == 31) scratch[warp] = inc;
  __syncthreads();
  int wv = scratch[lane];
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, wv, o);
    if (lane >= o) wv += y;
  }
  total = __shfl_sync(0xffffffffu, wv, 31);
  const int prev = __shfl_sync(0xffffffffu, wv, warp > 0 ? warp - 1 : 0);
  const int before = warp > 0 ? prev : 0;
  return before + (inc - cnt);
}

// Compact 4 contiguous elements [base_idx .. base_idx + 3] per thread in ascending order.
template <class Out>
__device__ __forceinline__ void emit_4x_ordered(TopRadixShared& sm, const uint32_t (&ks)[4], uint8_t vmask, int64_t base_idx,
                                                uint32_t thr, uint32_t mask, uint32_t want_ties, int& ties_taken,
                                                int& out_base, Out out) {
  uint8_t above_m = 0, tie_m = 0;
  int n_tie = 0;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    if ((vmask >> q) & 1u) {
      const uint32_t km = ks[q] & mask;
      if (km > thr) {
        above_m |= (uint8_t)(1u << q);
      } else if (km == thr) {
        tie_m |= (uint8_t)(1u << q);
        ++n_tie;
      }
    }
  }
  int all_t = 0;
  const int tie_off = block_excl_scan(sm.wt, n_tie, all_t);
  uint8_t keep_m = above_m;
  int t_cur = ties_taken + tie_off;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    if ((tie_m >> q) & 1u) {
      if (t_cur < (int)want_ties) keep_m |= (uint8_t)(1u << q);
      ++t_cur;
    }
  }
  const int n_keep = __popc((unsigned)keep_m);
  int total_keep = 0;
  const int out_off = block_excl_scan(sm.wsum, n_keep, total_keep);
  int r_cur = out_base + out_off;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    if ((keep_m >> q) & 1u) out(r_cur++, base_idx + q, ks[q]);
  }
  ties_taken += all_t;
  out_base += total_keep;
  __syncthreads();
}

// Single-read register-cached 11+11+10 bit top-k for n <= 8192 (8 floats/thread).
template <class Out>
__device__ void top_select_f32_reg8k_stage(TopRadixShared& sm, const float* __restrict__ s, int n, uint32_t take, Out out) {
  if (take == 0u) return;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  uint32_t rk0[4] = {0u, 0u, 0u, 0u}, rk1[4] = {0u, 0u, 0u, 0u};
  uint8_t vm0 = 0u, vm1 = 0u;
  const bool aligned16 = (((uintptr_t)s) & 15u) == 0u;
  const int base0 = tid << 2;
  const int base1 = (tid + kTopThreads) << 2;
  if (aligned16) {
    const float4* __restrict__ s4 = reinterpret_cast<const float4*>(s);
    const int n4 = n >> 2;
    if (tid < n4) {
      const float4 fv = s4[tid];
      rk0[0] = order_key(fv.x); rk0[1] = order_key(fv.y); rk0[2] = order_key(fv.z); rk0[3] = order_key(fv.w);
      vm0 = 0xFu;
    } else {
#pragma unroll
      for (int q = 0; q < 4; ++q)
        if (base0 + q < n) { rk0[q] = order_key(s[base0 + q]); vm0 |= (uint8_t)(1u << q); }
    }
    if (tid + kTopThreads < n4) {
      const float4 fv = s4[tid + kTopThreads];
      rk1[0] = order_key(fv.x); rk1[1] = order_key(fv.y); rk1[2] = order_key(fv.z); rk1[3] = order_key(fv.w);
      vm1 = 0xFu;
    } else {
#pragma unroll
      for (int q = 0; q < 4; ++q)
        if (base1 + q < n) { rk1[q] = order_key(s[base1 + q]); vm1 |= (uint8_t)(1u << q); }
    }
  } else {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      if (base0 + q < n) { rk0[q] = order_key(s[base0 + q]); vm0 |= (uint8_t)(1u << q); }
      if (base1 + q < n) { rk1[q] = order_key(s[base1 + q]); vm1 |= (uint8_t)(1u << q); }
    }
  }

  sm.hist[tid] = 0u;
  sm.hist[tid + kTopThreads] = 0u;
  __syncthreads();
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const bool ok0 = ((vm0 >> q) & 1u) != 0u;
    hist_add_warp(sm.hist, ok0, ok0 ? (rk0[q] >> 21) : 0u, lane);
  }
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const bool ok1 = ((vm1 >> q) & 1u) != 0u;
    hist_add_warp(sm.hist, ok1, ok1 ? (rk1[q] >> 21) : 0u, lane);
  }
  __syncthreads();
  find_thr_bin_2048(sm, take);
  uint32_t pre = sm.thr_bin << 21;
  uint32_t mask = 0xFFE00000u;
  uint32_t want = sm.need;

  if (want < sm.eq_total) {
    sm.hist[tid] = 0u;
    sm.hist[tid + kTopThreads] = 0u;
    __syncthreads();
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const bool ok0 = (((vm0 >> q) & 1u) != 0u) && ((rk0[q] & mask) == pre);
      hist_add_warp(sm.hist, ok0, ok0 ? ((rk0[q] >> 10) & 0x7FFu) : 0u, lane);
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const bool ok1 = (((vm1 >> q) & 1u) != 0u) && ((rk1[q] & mask) == pre);
      hist_add_warp(sm.hist, ok1, ok1 ? ((rk1[q] >> 10) & 0x7FFu) : 0u, lane);
    }
    __syncthreads();
    find_thr_bin_2048(sm, want);
    pre |= sm.thr_bin << 10;
    mask |= 0x001FFC00u;
    want = sm.need;
  }

  if (want < sm.eq_total) {
    sm.hist[tid] = 0u;
    __syncthreads();
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const bool ok0 = (((vm0 >> q) & 1u) != 0u) && ((rk0[q] & mask) == pre);
      hist_add_warp(sm.hist, ok0, ok0 ? (rk0[q] & 0x3FFu) : 0u, lane);
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const bool ok1 = (((vm1 >> q) & 1u) != 0u) && ((rk1[q] & mask) == pre);
      hist_add_warp(sm.hist, ok1, ok1 ? (rk1[q] & 0x3FFu) : 0u, lane);
    }
    __syncthreads();
    find_thr_bin_1024(sm, want);
    pre |= sm.thr_bin;
    mask = 0xFFFFFFFFu;
    want = sm.need;
  }

  int ties_taken = 0, out_base = 0;
  emit_4x_ordered(sm, rk0, vm0, base0, pre, mask, want, ties_taken, out_base, out);
  if (n > 4096) emit_4x_ordered(sm, rk1, vm1, base1, pre, mask, want, ties_taken, out_base, out);
}

// General 3-pass (11+11+10 bit) coalesced float4 top-k over arbitrary n scores s[0..n).
template <class Out>
__device__ void top_select_f32_stage(TopRadixShared& sm, const float* __restrict__ s, int64_t n, uint32_t take, Out out) {
  if (take == 0u) return;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const bool aligned16 = (((uintptr_t)s) & 15u) == 0u;
  const float4* __restrict__ s4 = reinterpret_cast<const float4*>(s);
  const int64_t n4 = n >> 2;

  auto scan_hist = [&](uint32_t cur_mask, uint32_t cur_pre, int shift, uint32_t bmask) {
    for (int64_t c0 = 0; c0 < n; c0 += 4 * kTopThreads) {
      const int64_t i4 = (c0 >> 2) + tid;
      const int64_t bidx = i4 << 2;
      uint32_t ks[4] = {0u, 0u, 0u, 0u};
      uint8_t vm = 0u;
      if (aligned16 && i4 < n4) {
        const float4 fv = s4[i4];
        ks[0] = order_key(fv.x); ks[1] = order_key(fv.y); ks[2] = order_key(fv.z); ks[3] = order_key(fv.w);
        vm = 0xFu;
      } else {
#pragma unroll
        for (int q = 0; q < 4; ++q)
          if (bidx + q < n) { ks[q] = order_key(s[bidx + q]); vm |= (uint8_t)(1u << q); }
      }
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const bool ok = (((vm >> q) & 1u) != 0u) && ((ks[q] & cur_mask) == cur_pre);
        hist_add_warp(sm.hist, ok, ok ? ((ks[q] >> shift) & bmask) : 0u, lane);
      }
    }
    __syncthreads();
  };

  sm.hist[tid] = 0u;
  sm.hist[tid + kTopThreads] = 0u;
  __syncthreads();
  scan_hist(0u, 0u, 21, 0x7FFu);
  find_thr_bin_2048(sm, take);
  uint32_t pre = sm.thr_bin << 21;
  uint32_t mask = 0xFFE00000u;
  uint32_t want = sm.need;

  if (want < sm.eq_total) {
    sm.hist[tid] = 0u;
    sm.hist[tid + kTopThreads] = 0u;
    __syncthreads();
    scan_hist(mask, pre, 10, 0x7FFu);
    find_thr_bin_2048(sm, want);
    pre |= sm.thr_bin << 10;
    mask |= 0x001FFC00u;
    want = sm.need;
  }

  if (want < sm.eq_total) {
    sm.hist[tid] = 0u;
    __syncthreads();
    scan_hist(mask, pre, 0, 0x3FFu);
    find_thr_bin_1024(sm, want);
    pre |= sm.thr_bin;
    mask = 0xFFFFFFFFu;
    want = sm.need;
  }

  int ties_taken = 0, out_base = 0;
  for (int64_t c0 = 0; c0 < n; c0 += 4 * kTopThreads) {
    const int64_t i4 = (c0 >> 2) + tid;
    const int64_t bidx = i4 << 2;
    uint32_t ks[4] = {0u, 0u, 0u, 0u};
    uint8_t vm = 0u;
    if (aligned16 && i4 < n4) {
      const float4 fv = s4[i4];
      ks[0] = order_key(fv.x); ks[1] = order_key(fv.y); ks[2] = order_key(fv.z); ks[3] = order_key(fv.w);
      vm = 0xFu;
    } else {
#pragma unroll
      for (int q = 0; q < 4; ++q)
        if (bidx + q < n) { ks[q] = order_key(s[bidx + q]); vm |= (uint8_t)(1u << q); }
    }
    emit_4x_ordered(sm, ks, vm, bidx, pre, mask, want, ties_taken, out_base, out);
  }
}

// Fast 3-pass (11+11+10 bit) top-k over contiguous packed uint64_t candidates ((order_key << 32) | orig_pos).
template <class Out>
__device__ void top_select_cand_stage(TopRadixShared& sm, const uint64_t* __restrict__ cr, int64_t total_valid, uint32_t take,
                                      Out out) {
  if (take == 0u) return;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const ulonglong2* __restrict__ cr2 = reinterpret_cast<const ulonglong2*>(cr);
  const bool aligned16 = (((uintptr_t)cr) & 15u) == 0u;
  const int64_t n4 = total_valid >> 2;

  auto load4 = [&](int64_t i4, int64_t bidx, uint32_t (&ks)[4], uint8_t& vm) {
    if (aligned16 && i4 < n4) {
      const ulonglong2 a = cr2[2 * i4];
      const ulonglong2 b = cr2[2 * i4 + 1];
      ks[0] = (uint32_t)(a.x >> 32);
      ks[1] = (uint32_t)(a.y >> 32);
      ks[2] = (uint32_t)(b.x >> 32);
      ks[3] = (uint32_t)(b.y >> 32);
      vm = 0xFu;
    } else {
      vm = 0u;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        if (bidx + q < total_valid) {
          ks[q] = (uint32_t)(cr[bidx + q] >> 32);
          vm |= (uint8_t)(1u << q);
        } else {
          ks[q] = 0u;
        }
      }
    }
  };

  auto scan_hist = [&](uint32_t cur_mask, uint32_t cur_pre, int shift, uint32_t bmask) {
    for (int64_t c0 = 0; c0 < total_valid; c0 += 4 * kTopThreads) {
      const int64_t i4 = (c0 >> 2) + tid;
      const int64_t bidx = i4 << 2;
      uint32_t ks[4];
      uint8_t vm = 0u;
      load4(i4, bidx, ks, vm);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const bool ok = (((vm >> q) & 1u) != 0u) && ((ks[q] & cur_mask) == cur_pre);
        hist_add_warp(sm.hist, ok, ok ? ((ks[q] >> shift) & bmask) : 0u, lane);
      }
    }
    __syncthreads();
  };

  sm.hist[tid] = 0u;
  sm.hist[tid + kTopThreads] = 0u;
  __syncthreads();
  scan_hist(0u, 0u, 21, 0x7FFu);
  find_thr_bin_2048(sm, take);
  uint32_t pre = sm.thr_bin << 21;
  uint32_t mask = 0xFFE00000u;
  uint32_t want = sm.need;

  if (want < sm.eq_total) {
    sm.hist[tid] = 0u;
    sm.hist[tid + kTopThreads] = 0u;
    __syncthreads();
    scan_hist(mask, pre, 10, 0x7FFu);
    find_thr_bin_2048(sm, want);
    pre |= sm.thr_bin << 10;
    mask |= 0x001FFC00u;
    want = sm.need;
  }

  if (want < sm.eq_total) {
    sm.hist[tid] = 0u;
    __syncthreads();
    scan_hist(mask, pre, 0, 0x3FFu);
    find_thr_bin_1024(sm, want);
    pre |= sm.thr_bin;
    mask = 0xFFFFFFFFu;
    want = sm.need;
  }

  int ties_taken = 0, out_base = 0;
  for (int64_t c0 = 0; c0 < total_valid; c0 += 4 * kTopThreads) {
    const int64_t i4 = (c0 >> 2) + tid;
    const int64_t bidx = i4 << 2;
    uint32_t ks[4];
    uint8_t vm = 0u;
    load4(i4, bidx, ks, vm);
    emit_4x_ordered(sm, ks, vm, bidx, pre, mask, want, ties_taken, out_base, out);
  }
}

// ---- the kernels (Basalt sdsa.cu idx_topk_*), the row's causal length and the page-table slot added -----------------------------------

__device__ __forceinline__ int64_t row_len(const int32_t* __restrict__ pos, int r, int64_t width) {
  const int64_t n = (int64_t)pos[r] + 1;
  return n < 0 ? 0 : (n > width ? width : n);
}

// what a pick writes: the page-table slot of its position, or the position itself when no page is given (nullptr)
__device__ __forceinline__ int32_t slot_of(const int32_t* __restrict__ page, int64_t i) { return page ? page[i] : (int32_t)i; }

// v100 p3 (as Basalt's decode reads its page table): the request's row of the runtime's page
// TABLE, read in place -- ``prow`` points at the request's entry of req_pool_indices (int64, on the device; in a captured pass a view into
// the capture's static buffer, so its address holds across replays) and ``pstride`` is the table's row stride. nullptr ``prow`` = ``page`` is
// the row itself (the form before p3, unchanged); nullptr ``page`` = the positions. The host cannot check *prow without a sync: the boot
// self-test (kernels/ops/elementwise/sdsa_topk.py ``selftest``) holds the table form against the copied row with a row index != 0.
__device__ __forceinline__ const int32_t* page_row_of(const int32_t* __restrict__ page, const int64_t* __restrict__ prow, int64_t pstride) {
  return (page != nullptr && prow != nullptr) ? page + (*prow) * pstride : page;
}

// a row with <= K causal keys takes every one of them, in position order, then -1 (the dead picks of a top-k over fewer keys than K)
__device__ __forceinline__ void fill_all(int32_t* __restrict__ out, const int32_t* __restrict__ page, int64_t n, int k) {
  for (int j = (int)threadIdx.x; j < k; j += kTopThreads) out[j] = (int64_t)j < n ? slot_of(page, j) : -1;
}

// v100 p3 g: ``prow`` / ``pstride`` come LAST and default to the row form -- formhp_pdv100_kern composes this device part into its sm_70
// library and launches rows_kernel with the seven arguments of the row form (scores, ld, width, pos, page, k, out)
template <bool REG8K>
__global__ void __launch_bounds__(kTopThreads) rows_kernel(const float* __restrict__ scores, int64_t ld, int64_t width,
                                                           const int32_t* __restrict__ pos, const int32_t* __restrict__ page_in,
                                                           int k, int32_t* __restrict__ out, const int64_t* __restrict__ prow = nullptr,
                                                           int64_t pstride = 0) {
  const int r = blockIdx.x;
  const int32_t* page = page_row_of(page_in, prow, pstride);
  const int64_t n = row_len(pos, r, width);
  int32_t* o = out + (size_t)r * k;
  if (n <= k) {
    fill_all(o, page, n, k);
    return;
  }
  const float* s = scores + (size_t)r * ld;
  __shared__ TopRadixShared sm;
  auto emit = [&](int rank, int64_t i, uint32_t) { o[rank] = slot_of(page, i); };
  if constexpr (REG8K) top_select_f32_reg8k_stage(sm, s, (int)n, (uint32_t)k, emit);
  else top_select_f32_stage(sm, s, n, (uint32_t)k, emit);
}

template <bool REG8K>
__global__ void __launch_bounds__(kTopThreads) chunk_kernel(const float* __restrict__ scores, int64_t ld, int64_t width,
                                                            const int32_t* __restrict__ pos, int k, int chunk, int chunks,
                                                            uint64_t* __restrict__ cand, int* __restrict__ count) {
  const int c = blockIdx.x, r = blockIdx.y;
  const int64_t n = row_len(pos, r, width), c0 = (int64_t)c * chunk;
  if (n <= k || c0 >= n) return;
  const int64_t m = min((int64_t)chunk, n - c0);
  const uint32_t take = (uint32_t)min((int64_t)k, m);
  const float* s = scores + (size_t)r * ld + c0;
  if (threadIdx.x == 0) count[(size_t)r * chunks + c] = (int)take;
  if (m <= (int64_t)take) {
    uint64_t* o = cand + ((size_t)r * chunks + c) * k;
    const uint32_t c0_u = (uint32_t)c0;
    for (int64_t i = threadIdx.x; i < m; i += kTopThreads) o[i] = ((uint64_t)order_key(s[i]) << 32) | (c0_u + (uint32_t)i);
    return;
  }
  __shared__ TopRadixShared sm;
  auto emit = [&](int rank, int64_t i, uint32_t key) {
    const size_t base = ((size_t)blockIdx.y * chunks + blockIdx.x) * k;
    const uint32_t off = (uint32_t)((int64_t)blockIdx.x * chunk);
    cand[base + rank] = ((uint64_t)key << 32) | (off + (uint32_t)i);
  };
  if constexpr (REG8K) top_select_f32_reg8k_stage(sm, s, (int)m, take, emit);
  else top_select_f32_stage(sm, s, m, take, emit);
}

__global__ void __launch_bounds__(kTopThreads) merge_kernel(const int32_t* __restrict__ pos, int64_t width, int k, int chunk,
                                                            int chunks, const uint64_t* __restrict__ cand,
                                                            const int* __restrict__ count, const int32_t* __restrict__ page_in,
                                                            int32_t* __restrict__ out, const int64_t* __restrict__ prow = nullptr,
                                                            int64_t pstride = 0) {
  const int r = blockIdx.x;
  const int32_t* page = page_row_of(page_in, prow, pstride);
  const int64_t n = row_len(pos, r, width);
  int32_t* o = out + (size_t)r * k;
  if (n <= k) {
    fill_all(o, page, n, k);
    return;
  }
  const int used = (int)((n + chunk - 1) / chunk);
  const uint64_t* cr = cand + (size_t)r * chunks * k;
  const int* nr = count + (size_t)r * chunks;
  const int64_t total_valid = (int64_t)(used - 1) * k + (int64_t)nr[used - 1];
  __shared__ TopRadixShared sm;
  top_select_cand_stage(sm, cr, total_valid, (uint32_t)k,
                        [&](int rank, int64_t i, uint32_t) { o[rank] = slot_of(page, (int64_t)(uint32_t)(cr[i] & 0xffffffffu)); });
}

// The merge in two levels once there are more chunks than one block merges well: each block takes the top-k of up to kTopMergeFan
// consecutive chunks' candidates, then one block per row the top-k of those lists. A candidate list is in ascending position order and a
// tie goes to the lower candidate, so both levels keep the lower position: the selection is the one a single merge makes (Basalt).
__global__ void __launch_bounds__(kTopThreads) group_kernel(const int32_t* __restrict__ pos, int64_t width, int k, int chunk,
                                                            int chunks, int groups, const uint64_t* __restrict__ cand,
                                                            const int* __restrict__ count, uint64_t* __restrict__ gcand,
                                                            int* __restrict__ gcount) {
  const int g = blockIdx.x, r = blockIdx.y;
  const int64_t n = row_len(pos, r, width);
  if (n <= k) return;
  const int used = (int)((n + chunk - 1) / chunk);
  const int c0 = g * kTopMergeFan;
  if (c0 >= used) return;
  const int c1 = min(used, c0 + kTopMergeFan);
  const uint64_t* cr = cand + ((size_t)r * chunks + c0) * k;
  const int64_t total_valid = (int64_t)(c1 - c0 - 1) * k + count[(size_t)r * chunks + c1 - 1];
  const uint32_t take = (uint32_t)min((int64_t)k, total_valid);
  uint64_t* o = gcand + ((size_t)r * groups + g) * k;
  if (threadIdx.x == 0) gcount[(size_t)r * groups + g] = (int)take;
  if (total_valid <= (int64_t)take) {
    for (int64_t i = threadIdx.x; i < total_valid; i += kTopThreads) o[i] = cr[i];
    return;
  }
  __shared__ TopRadixShared sm;
  top_select_cand_stage(sm, cr, total_valid, take, [&](int rank, int64_t i, uint32_t) { o[rank] = cr[i]; });
}

__global__ void __launch_bounds__(kTopThreads) merge_groups_kernel(const int32_t* __restrict__ pos, int64_t width, int k,
                                                                   int chunk, int groups, const uint64_t* __restrict__ gcand,
                                                                   const int* __restrict__ gcount,
                                                                   const int32_t* __restrict__ page_in, int32_t* __restrict__ out,
                                                                   const int64_t* __restrict__ prow = nullptr, int64_t pstride = 0) {
  const int r = blockIdx.x;
  const int32_t* page = page_row_of(page_in, prow, pstride);
  const int64_t n = row_len(pos, r, width);
  int32_t* o = out + (size_t)r * k;
  if (n <= k) {
    fill_all(o, page, n, k);
    return;
  }
  const int used = (int)((n + chunk - 1) / chunk);
  const int used_groups = (used + kTopMergeFan - 1) / kTopMergeFan;
  const uint64_t* cr = gcand + (size_t)r * groups * k;
  const int64_t total_valid = (int64_t)(used_groups - 1) * k + gcount[(size_t)r * groups + used_groups - 1];
  __shared__ TopRadixShared sm;
  top_select_cand_stage(sm, cr, total_valid, (uint32_t)k,
                        [&](int rank, int64_t i, uint32_t) { o[rank] = slot_of(page, (int64_t)(uint32_t)(cr[i] & 0xffffffffu)); });
}

}  // namespace sdsa_topk_detail

/**
 * \brief The SDSA indexer's top-k of every row of a fp32 score matrix [B, L] (row b: its causal keys 0 .. pos[b], clamped to L), written as
 * the page-table SLOTS of the picked positions (page[i]) in ascending position order, -1 behind a row's causal keys. Entry points (the host
 * side, kernels/ops/elementwise/sdsa_topk.py, picks them by L, B and the card's SM count -- Basalt's top_chunks rule):
 *   rows          one block a row (L <= 8192: the register-cached stage);
 *   chunks        the first level of the chunked select: the k best of every chunk of a row, packed (order_key << 32) | position;
 *   merge         one block a row: the k best of the row's chunk candidates -> slots;
 *   group         the middle level when a row has more than kTopMergeFan chunks;
 *   merge_groups  one block a row: the k best of the group lists -> slots.
 */
struct SdsaTopKKernel {
  // the page argument: the row form (``prow`` empty: ``page`` [0] = positions, or the row [>= width]) or (v100 p3) the table form (``prow`` =
  // ONE int64 entry, the request's row index on the device; ``page`` = the runtime's table flattened, ``pstride`` its row stride >= width and
  // a divisor of its size). *prow is not readable here without a sync: the boot self-test holds the table form against the copied row.
  static const int64_t* page_args(const tvm::ffi::TensorView page, const tvm::ffi::TensorView prow, int64_t pstride, int64_t width,
                                  host::SymbolicDevice& device) {
    using namespace host;
    auto P = SymbolicSize{"page"};
    auto R = SymbolicSize{"prow"};
    TensorMatcher({P}).with_dtype<int32_t>().with_device(device).verify(page);
    TensorMatcher({R}).with_dtype<int64_t>().with_device(device).verify(prow);
    RuntimeCheck(R.unwrap() <= 1, "sdsa_topk: prow holds ONE int64 row index (the request's entry of req_pool_indices) or none");
    if (R.unwrap() == 0) {
      RuntimeCheck(P.unwrap() == 0 || P.unwrap() >= width, "sdsa_topk: the page table is shorter than the score width");
      return nullptr;
    }
    RuntimeCheck(P.unwrap() > 0 && pstride >= width && P.unwrap() % pstride == 0,
                 "sdsa_topk: the table form needs the flat table, a row stride >= the score width and dividing the table's size");
    return static_cast<const int64_t*>(prow.data_ptr());
  }

  static void rows(const tvm::ffi::TensorView scores, const tvm::ffi::TensorView pos, const tvm::ffi::TensorView page,
                   const tvm::ffi::TensorView out, const tvm::ffi::TensorView prow, int64_t pstride) {
    using namespace host;
    auto B = SymbolicSize{"rows"};
    auto L = SymbolicSize{"width"};
    auto S = SymbolicSize{"ld"};
    auto K = SymbolicSize{"k"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({B, L}).with_strides({S, 1}).with_dtype<fp32_t>().with_device(device).verify(scores);
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(pos);
    TensorMatcher({B, K}).with_dtype<int32_t>().with_device(device).verify(out);
    const int64_t width = L.unwrap();
    const int64_t* pr = page_args(page, prow, pstride, width, device);
    const auto nrows = static_cast<uint32_t>(B.unwrap());
    if (nrows == 0) return;
    const auto* s = static_cast<const float*>(scores.data_ptr());
    const auto* p = static_cast<const int32_t*>(pos.data_ptr());
    const auto* pg = page.numel() == 0 ? nullptr : static_cast<const int32_t*>(page.data_ptr());
    auto* o = static_cast<int32_t*>(out.data_ptr());
    const int k = static_cast<int>(K.unwrap());
    if (width <= 8192) {
      LaunchKernel(nrows, sdsa_topk_detail::kTopThreads, device.unwrap())(sdsa_topk_detail::rows_kernel<true>, s, S.unwrap(), width,
                                                                          p, pg, k, o, pr, pstride);
    } else {
      LaunchKernel(nrows, sdsa_topk_detail::kTopThreads, device.unwrap())(sdsa_topk_detail::rows_kernel<false>, s, S.unwrap(), width,
                                                                          p, pg, k, o, pr, pstride);
    }
  }

  static void chunks(const tvm::ffi::TensorView scores, const tvm::ffi::TensorView pos, const tvm::ffi::TensorView cand,
                     const tvm::ffi::TensorView count, int64_t chunk) {
    using namespace host;
    auto B = SymbolicSize{"rows"};
    auto L = SymbolicSize{"width"};
    auto S = SymbolicSize{"ld"};
    auto C = SymbolicSize{"chunks"};
    auto K = SymbolicSize{"k"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({B, L}).with_strides({S, 1}).with_dtype<fp32_t>().with_device(device).verify(scores);
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(pos);
    TensorMatcher({B, C, K}).with_dtype<uint64_t>().with_device(device).verify(cand);
    TensorMatcher({B, C}).with_dtype<int32_t>().with_device(device).verify(count);
    const auto nrows = static_cast<unsigned>(B.unwrap());
    const auto nch = static_cast<unsigned>(C.unwrap());
    if (nrows == 0 || nch == 0) return;
    const dim3 grid(nch, nrows);
    const auto* s = static_cast<const float*>(scores.data_ptr());
    const auto* p = static_cast<const int32_t*>(pos.data_ptr());
    auto* cd = static_cast<uint64_t*>(cand.data_ptr());
    auto* ct = static_cast<int*>(count.data_ptr());
    if (chunk <= 8192) {
      LaunchKernel(grid, sdsa_topk_detail::kTopThreads, device.unwrap())(sdsa_topk_detail::chunk_kernel<true>, s, S.unwrap(),
                                                                         L.unwrap(), p, static_cast<int>(K.unwrap()),
                                                                         static_cast<int>(chunk), static_cast<int>(nch), cd, ct);
    } else {
      LaunchKernel(grid, sdsa_topk_detail::kTopThreads, device.unwrap())(sdsa_topk_detail::chunk_kernel<false>, s, S.unwrap(),
                                                                         L.unwrap(), p, static_cast<int>(K.unwrap()),
                                                                         static_cast<int>(chunk), static_cast<int>(nch), cd, ct);
    }
  }

  static void merge(const tvm::ffi::TensorView pos, const tvm::ffi::TensorView cand, const tvm::ffi::TensorView count,
                    const tvm::ffi::TensorView page, const tvm::ffi::TensorView out, int64_t width, int64_t chunk,
                    const tvm::ffi::TensorView prow, int64_t pstride) {
    using namespace host;
    auto B = SymbolicSize{"rows"};
    auto C = SymbolicSize{"chunks"};
    auto K = SymbolicSize{"k"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(pos);
    TensorMatcher({B, C, K}).with_dtype<uint64_t>().with_device(device).verify(cand);
    TensorMatcher({B, C}).with_dtype<int32_t>().with_device(device).verify(count);
    TensorMatcher({B, K}).with_dtype<int32_t>().with_device(device).verify(out);
    const int64_t* pr = page_args(page, prow, pstride, width, device);
    const auto nrows = static_cast<uint32_t>(B.unwrap());
    if (nrows == 0) return;
    LaunchKernel(nrows, sdsa_topk_detail::kTopThreads, device.unwrap())(
        sdsa_topk_detail::merge_kernel, static_cast<const int32_t*>(pos.data_ptr()), width, static_cast<int>(K.unwrap()),
        static_cast<int>(chunk), static_cast<int>(C.unwrap()), static_cast<const uint64_t*>(cand.data_ptr()),
        static_cast<const int*>(count.data_ptr()), page.numel() == 0 ? nullptr : static_cast<const int32_t*>(page.data_ptr()),
        static_cast<int32_t*>(out.data_ptr()), pr, pstride);
  }

  static void group(const tvm::ffi::TensorView pos, const tvm::ffi::TensorView cand, const tvm::ffi::TensorView count,
                    const tvm::ffi::TensorView gcand, const tvm::ffi::TensorView gcount, int64_t width, int64_t chunk) {
    using namespace host;
    auto B = SymbolicSize{"rows"};
    auto C = SymbolicSize{"chunks"};
    auto G = SymbolicSize{"groups"};
    auto K = SymbolicSize{"k"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(pos);
    TensorMatcher({B, C, K}).with_dtype<uint64_t>().with_device(device).verify(cand);
    TensorMatcher({B, C}).with_dtype<int32_t>().with_device(device).verify(count);
    TensorMatcher({B, G, K}).with_dtype<uint64_t>().with_device(device).verify(gcand);
    TensorMatcher({B, G}).with_dtype<int32_t>().with_device(device).verify(gcount);
    const auto nrows = static_cast<unsigned>(B.unwrap());
    const auto ng = static_cast<unsigned>(G.unwrap());
    if (nrows == 0 || ng == 0) return;
    LaunchKernel(dim3(ng, nrows), sdsa_topk_detail::kTopThreads, device.unwrap())(
        sdsa_topk_detail::group_kernel, static_cast<const int32_t*>(pos.data_ptr()), width, static_cast<int>(K.unwrap()),
        static_cast<int>(chunk), static_cast<int>(C.unwrap()), static_cast<int>(ng), static_cast<const uint64_t*>(cand.data_ptr()),
        static_cast<const int*>(count.data_ptr()), static_cast<uint64_t*>(gcand.data_ptr()), static_cast<int*>(gcount.data_ptr()));
  }

  static void merge_groups(const tvm::ffi::TensorView pos, const tvm::ffi::TensorView gcand, const tvm::ffi::TensorView gcount,
                           const tvm::ffi::TensorView page, const tvm::ffi::TensorView out, int64_t width, int64_t chunk,
                           const tvm::ffi::TensorView prow, int64_t pstride) {
    using namespace host;
    auto B = SymbolicSize{"rows"};
    auto G = SymbolicSize{"groups"};
    auto K = SymbolicSize{"k"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(pos);
    TensorMatcher({B, G, K}).with_dtype<uint64_t>().with_device(device).verify(gcand);
    TensorMatcher({B, G}).with_dtype<int32_t>().with_device(device).verify(gcount);
    TensorMatcher({B, K}).with_dtype<int32_t>().with_device(device).verify(out);
    const int64_t* pr = page_args(page, prow, pstride, width, device);
    const auto nrows = static_cast<uint32_t>(B.unwrap());
    if (nrows == 0) return;
    LaunchKernel(nrows, sdsa_topk_detail::kTopThreads, device.unwrap())(
        sdsa_topk_detail::merge_groups_kernel, static_cast<const int32_t*>(pos.data_ptr()), width, static_cast<int>(K.unwrap()),
        static_cast<int>(chunk), static_cast<int>(G.unwrap()), static_cast<const uint64_t*>(gcand.data_ptr()),
        static_cast<const int*>(gcount.data_ptr()), page.numel() == 0 ? nullptr : static_cast<const int32_t*>(page.data_ptr()),
        static_cast<int32_t*>(out.data_ptr()), pr, pstride);
  }
};

}  // namespace sglang
