// qwen-uebertrag-1223 (FORMHP-SEATPUT): a prompt's rows for a card that takes only the rows with a place on one of its experts (srt/layers/moe/formhp_prefill_compact.py, "a compact seat").
//
// WHY (23.12.2026, run 9a82c284cd, passes of 14 336 rows = 336 sub-chunks): such a seat cost the 5090's host thread ~126 ms a pass more to send than one that takes every row, ~290 ms more to
// collect from. Its rows were looked up, sorted, counted and copied by some twenty kernels a sub-chunk, each its own call out of Python; 1.5 - 2.5 us of work apiece on the card.
//   * scan_kernel, once a range of rows (a whole pass's half): of every sub-chunk the numbers of the rows that go, ascending, behind them the others', and how many go. One block a sub-chunk.
//   * pack_kernel, once a sub-chunk: header and those rows, with their ids and weights, straight into the card's request slot across the switch. How many go is read on the card: no host wait.
// The bytes in the slot are formhp_prefill_compact.pack_reference's: [seq | chunk | chunks | COMPACT | c << 16 | n] [n x H bf16] [n x K int32] [n x K fp32].
//
// A posted write is on its way when the store has left; a read of the same card's window does not pass the writes in front of it. So every block reads its last word back before it ends: when the
// kernel is over every byte has landed, and the arrival flag behind it on the stream says what is true (the Triton kernel in formhp_prefill_compact.py does the same, FORMHP-PEER-ORDER).
#pragma once

#ifndef SRP_ON_HOST
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#endif

namespace srp {

constexpr int SCAN_THREADS = 256, STRIP = 32;           // a thread of the scan looks at up to 32 rows of the sub-chunk that lie side by side
constexpr int PACK_THREADS = 256, PACK_ROWS = 8;        // a block of the pack writes up to eight rows that lie side by side in the slot, a warp 512 bytes in a row
constexpr uint32_t COMPACT = 0x80000000u;

/// Of sub-chunk b (rows b * sub .. of ``ids`` [rows, topk]): ridx = the rows with a place on tier ``code``, then the others, both ascending and counted from the sub-chunk's first row;
/// n_dev[b] = n_host[b] = how many have one. An id outside 0 .. experts - 1 (a masked place) lies on no tier.
__global__ void __launch_bounds__(SCAN_THREADS)
scan_kernel(const int32_t* __restrict__ ids, const uint8_t* __restrict__ tier, int experts, int code, int rows, int topk, int sub, int64_t* __restrict__ ridx, int32_t* __restrict__ n_dev,
            int32_t* __restrict__ n_host) {
  extern __shared__ int32_t upto[];                      // rows that go, up to and with this thread's strip
  const int t = threadIdx.x, first = (int) blockIdx.x * sub, c = min(sub, rows - first), strip = (c + SCAN_THREADS - 1) / SCAN_THREADS;
  const int r0 = min(t * strip, c), r1 = min(r0 + strip, c);
  uint32_t go = 0;
  for (int r = r0; r < r1; ++r) {
    const int32_t* const at = ids + (int64_t) (first + r) * topk;
    bool any = false;
    for (int k = 0; k < topk; ++k) {
      const int e = at[k];
      if (e >= 0 && e < experts) any |= tier[e] == code;
    }
    go |= (uint32_t) any << (r - r0);
  }
  const int mine = __popc(go);
  upto[t] = mine;
  for (int d = 1; d < SCAN_THREADS; d *= 2) {            // Sklansky: the upper half of every 2 d threads adds what the lower half's last one has
    __syncthreads();
    if (t & d) upto[t] += upto[(t & ~(2 * d - 1)) + d - 1];
  }
  __syncthreads();
  const int n = upto[SCAN_THREADS - 1];
  int before = upto[t] - mine;
  for (int r = r0; r < r1; ++r) {
    if (go >> (r - r0) & 1u) ridx[first + before++] = r;
    else ridx[first + n + r - before] = r;
  }
  if (t == 0) {
    n_dev[blockIdx.x] = n;
    n_host[blockIdx.x] = n;
  }
}

/// Header and the rows ridx[0 .. *n) of the sub-chunk h [c, 8 * units] bf16, ids / w [c, topk] into ``slot``. The blocks share the strips of PACK_ROWS rows: block b writes b, b + blocks, .. (as many
/// blocks as strips: one each). ``sink``: where the read-back goes, so that it is waited for.
///
/// WHY FEW BLOCKS (FORMHP-SEATPUT-BLOCKS): a block that writes across the bus stands and holds its place on the card meanwhile, and one a strip, 256 for 2 048 rows, is one on every SM
/// of a 5090. 380 sendings of 0.38 ms a pass: the sums beside them took 0.32 - 0.46 ms instead of 0.075, the card's own experts lost 0.66 ms a ms of sending. The bus is slower than a handful of SMs.
__global__ void __launch_bounds__(PACK_THREADS)
pack_kernel(unsigned char* __restrict__ slot, const uint4* __restrict__ h, const int32_t* __restrict__ ids, const int32_t* __restrict__ w, const int64_t* __restrict__ ridx, const int32_t* n_ptr,
            int32_t* sink, int c, int units, int topk, uint32_t w0, uint32_t w1, uint32_t w2) {
  const int t = threadIdx.x, n = *n_ptr, step = (int) gridDim.x * PACK_ROWS;
  int p0 = (int) blockIdx.x * PACK_ROWS, end = 0;          // ``end``: behind the last row this block writes
  if (p0 != 0 && p0 >= n) return;
  if (t == 0 && p0 == 0) *reinterpret_cast<uint4*>(slot) = make_uint4(w0, w1, w2, COMPACT | (uint32_t) c << 16 | (uint32_t) n);
  int32_t* const to_ids = reinterpret_cast<int32_t*>(slot + 16 + (int64_t) n * units * 16);
  int32_t* const to_w = to_ids + (int64_t) n * topk;
  for (; p0 < n; p0 += step) {
    const int rows = min(n - p0, PACK_ROWS);
    uint4* const to = reinterpret_cast<uint4*>(slot + 16) + (int64_t) p0 * units;
    for (int u = t; u < rows * units; u += PACK_THREADS) to[u] = h[ridx[p0 + u / units] * units + u % units];
    for (int u = t; u < rows * topk; u += PACK_THREADS) {
      const int64_t from = ridx[p0 + u / topk] * topk + u % topk, at = (int64_t) p0 * topk + u;
      to_ids[at] = ids[from];
      to_w[at] = w[from];
    }
    end = p0 + rows;
  }
  __threadfence_system();
  __syncthreads();
  if (t == 0) *sink = *const_cast<const volatile int32_t*>(end > 0 ? to_w + (int64_t) end * topk - 1 : reinterpret_cast<const int32_t*>(slot) + 3);
}

}  // namespace srp

#ifndef SRP_ON_HOST
// ------------------------------------------------------------------------------------------------------------------------------------------- the launchers
namespace {

template <typename T>
T* srp_at(const tvm::ffi::TensorView& t) {
  return reinterpret_cast<T*>(static_cast<char*>(t.data_ptr()) + t.byte_offset());
}
void srp_is(const tvm::ffi::TensorView& t, int code, int bits, std::initializer_list<int64_t> shape, const char* what, int on) {
  using namespace host;
  RuntimeCheck(t.device().device_type == kDLCUDA && t.dtype().code == code && t.dtype().bits == bits, what, ": a CUDA tensor of another type");
  RuntimeCheck(t.ndim() == (int) shape.size() && t.is_contiguous(), what, ": other dimensions, or gaps");
  int i = 0;
  for (const int64_t n : shape) {
    RuntimeCheck(t.size(i) == n, what, ": size ", t.size(i), " instead of ", n, " in dimension ", i);
    ++i;
  }
  RuntimeCheck(reinterpret_cast<uintptr_t>(srp_at<char>(t)) % on == 0, what, ": not on ", on, " bytes");
}

/// ids int32 [rows, topk], tier uint8 [experts] (the layer's row of the tier map), ridx int64 [rows], n int32 [sub-chunks]; ``n_host``: as many int32 of pinned memory. One launch, no host wait.
void seat_rows_scan(tvm::ffi::TensorView ids, tvm::ffi::TensorView tier, int64_t code, int64_t sub, tvm::ffi::TensorView ridx, tvm::ffi::TensorView n, int64_t n_host) {
  using namespace host;
  const int64_t rows = ids.size(0), topk = ids.size(1), experts = tier.size(0);
  RuntimeCheck(rows > 0 && sub > 0 && sub <= srp::SCAN_THREADS * srp::STRIP && topk > 0 && experts > 0 && code >= 0 && code < 256 && rows * topk < (int64_t) 1 << 31, "a shape the scan is not built for");
  const int64_t chunks = (rows + sub - 1) / sub;
  srp_is(ids, kDLInt, 32, {rows, topk}, "ids", 4);
  srp_is(tier, kDLUInt, 8, {experts}, "tier", 1);
  srp_is(ridx, kDLInt, 64, {rows}, "ridx", 8);
  srp_is(n, kDLInt, 32, {chunks}, "n", 4);
  RuntimeCheck(n_host != 0 && n_host % 4 == 0, "n_host: no pinned int32");
  const cudaStream_t st = LaunchKernel::resolve_device(ids.device());
  srp::scan_kernel<<<dim3((unsigned) chunks), dim3(srp::SCAN_THREADS), srp::SCAN_THREADS * 4, st>>>(srp_at<const int32_t>(ids), srp_at<const uint8_t>(tier), (int) experts, (int) code, (int) rows,
                                                                                                    (int) topk, (int) sub, srp_at<int64_t>(ridx), srp_at<int32_t>(n),
                                                                                                    reinterpret_cast<int32_t*>(n_host));
  RuntimeDeviceCheck(cudaGetLastError());
}

/// ``slot`` / ``slot_bytes``: the request slot as this card addresses it (another card's window, or any memory of its own); h bf16 [c, H], ids int32 / w fp32 [c, topk], ridx int64 [c] and
/// n int32 [1] as the scan left them; w0 .. w2: seq, chunk, chunks; ``blocks``: how many write (0 = one a strip). One launch on the caller's stream, no host wait.
void seat_rows_put(int64_t slot, int64_t slot_bytes, tvm::ffi::TensorView h, tvm::ffi::TensorView ids, tvm::ffi::TensorView w, tvm::ffi::TensorView ridx, tvm::ffi::TensorView n,
                   tvm::ffi::TensorView sink, int64_t w0, int64_t w1, int64_t w2, int64_t blocks) {
  using namespace host;
  const int64_t c = h.size(0), H = h.size(1), topk = ids.size(1);
  RuntimeCheck(c > 0 && c < 1 << 15 && H > 0 && H % 8 == 0 && topk > 0, "a shape the pack is not built for");
  srp_is(h, kDLBfloat, 16, {c, H}, "h", 16);
  srp_is(ids, kDLInt, 32, {c, topk}, "ids", 4);
  srp_is(w, kDLFloat, 32, {c, topk}, "w", 4);
  srp_is(ridx, kDLInt, 64, {c}, "ridx", 8);
  srp_is(n, kDLInt, 32, {1}, "n", 4);
  srp_is(sink, kDLInt, 32, {1}, "sink", 4);
  RuntimeCheck(slot != 0 && slot % 16 == 0 && slot_bytes >= 16 + c * (2 * H + 8 * topk), "the slot cannot hold the sub-chunk");
  const cudaStream_t st = LaunchKernel::resolve_device(h.device());
  const int64_t strips = (c + srp::PACK_ROWS - 1) / srp::PACK_ROWS;
  srp::pack_kernel<<<dim3((unsigned) (blocks > 0 ? std::min(blocks, strips) : strips)), dim3(srp::PACK_THREADS), 0, st>>>(
      reinterpret_cast<unsigned char*>(slot), srp_at<const uint4>(h), srp_at<const int32_t>(ids), srp_at<const int32_t>(w), srp_at<const int64_t>(ridx), srp_at<const int32_t>(n),
      srp_at<int32_t>(sink), (int) c, (int) (H / 8), (int) topk, (uint32_t) w0, (uint32_t) w1, (uint32_t) w2);
  RuntimeDeviceCheck(cudaGetLastError());
}

}  // namespace
#endif
