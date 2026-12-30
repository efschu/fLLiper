// desk/formhp-d1overlap-1031 (D1b): L2 prefetch of the next layer's dense weights, issued from a side stream while the card's DRAM is idle.
//
// Pattern (searched before written, all of them the same shape): Basalt (MIT, src/kernels/cuda/hc_fused.cu hc_l2_prefetch_kernel, verify.cpp:2904-2937:
// "the next layer's projection weights into L2 while this layer's combine waits", 8 CTAs x thread 0, cp.async.bulk.prefetch.L2.global in 64 KiB
// requests, fork / join with events on a side stream), kindlingai/gr8 PR 108 (side-stream bulk prefetch in the idle-DRAM windows of a decode step),
// local-inference-lab/vllm PR 875 (side stream forked inside the FULL CUDA-graph decode capture on SM120, rejoined once after the last layer),
// gittensor-ai-lab/sparkinfer PR 1352 (per-line prefetch.global.L2 is partly dropped by the hardware; the bulk form is not).
//
// A prefetch is a cache HINT: it writes nothing, reads nothing a kernel could observe and faults on nothing, so every result stays bit-identical; only the
// start order of memory traffic moves. The bulk form (PTX ISA 8.0, sm_90+) has no registers, no shared memory and nothing to wait for: one thread issues
// the requests and the kernel exits; the fills continue in hardware. Below sm_90 (the 3080s: they never run this kernel) a per-line prefetch.global.L2
// loop is compiled instead, so the file builds for every card.
//
// ranges: int64 [n, 2] = (device address, bytes) per range, address and byte count multiples of 16 (the caller rounds). CTA c takes the c-th share of every
// range (so the CTAs issue in parallel).
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <cstdint>

namespace device::l2pf {

__device__ __forceinline__ void prefetch_range(const char* c, uint64_t bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  for (uint64_t o = 0; o < bytes; o += 65536) {
    const unsigned sz = static_cast<unsigned>(bytes - o < 65536 ? bytes - o : 65536);
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(c + o), "r"(sz) : "memory");
  }
#else
  for (uint64_t o = 0; o < bytes; o += 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(c + o));
#endif
}

__global__ void __launch_bounds__(32) l2_prefetch_kernel(const int64_t* __restrict__ ranges, int n) {
  if (threadIdx.x != 0) return;
  for (int r = 0; r < n; ++r) {
    const char* p = reinterpret_cast<const char*>(ranges[2 * r]);
    const uint64_t bytes = static_cast<uint64_t>(ranges[2 * r + 1]);
    if (p == nullptr || bytes < 16) continue;
    const uint64_t n16 = bytes / 16;
    const uint64_t lo16 = static_cast<uint64_t>(blockIdx.x) * n16 / gridDim.x;
    const uint64_t hi16 = static_cast<uint64_t>(blockIdx.x + 1) * n16 / gridDim.x;
    if (hi16 > lo16) prefetch_range(p + lo16 * 16, (hi16 - lo16) * 16);
  }
}


// ---------------------------------------------------------------------------------------------------------------------------------------------------
// qwen-v100-1223 (FORMHP-L2PF, ahead): the same requests a step at a time, with an end. The kernel above sends for everything at once: 32 MiB of requests lie in front of whatever the next kernel asks the
// memory for. Here a lane (one thread) has one step of 64 KiB under way, reads the step's last word -- it comes when that part has -- and looks whether to go on:
//   * ctl[0], the most bytes. A word on the card, so that a running server's recorded rounds follow it.
//   * the wait it runs beside has ended, and ctl[1] ns have gone by since: *over is the stamp the wait kernel makes when its partners' answers are there, *put the one of the same layer's request (made
//     before this kernel was let in): over < put = this round's wait still runs. The kernels behind the wait get the memory for themselves. put == null: only the bytes end it.
// Pattern: Basalt (MIT), src/models/qwen4exp/kernels/verify_kernels_gdn.cuh:437-481 (gdn_commit_lazy_kernel: the next layer's weights while the combine waits, 128 KiB a block, the last word read, the
// combine's word looked at) and src/models/ernie55/kernels/ops_elementwise.cuh:70-101 (l2_read_ahead_block); ernie55/session_moe.cpp:351-357: at most 7/12 of the L2, "so their tail does not evict their
// own head". Not taken: its 32 blocks -- a block holds an SM's split of shared memory and L1 as it was when it came, and a kernel that needs more shared memory cannot start there until it leaves; here
// few blocks with four lanes each, which ask for the split with the most shared memory (cudaFuncAttributePreferredSharedMemoryCarveout, a hint: CUDA runtime API, cudaFuncSetAttribute).
// PTX ISA 9.5, cp.async.bulk.prefetch: "a non-blocking instruction which may initiate an asynchronous prefetch"; size and address are multiples of 16.
constexpr int kAheadRanges = 12;
constexpr int kAheadLanes = 4;
constexpr uint64_t kAheadStep = 64 << 10;
constexpr uint64_t kAheadPiece = 32 << 10;

struct Ahead {
  int64_t p[kAheadRanges];   // address
  int64_t n[kAheadRanges];   // bytes (0 = no more)
  const uint64_t* ctl;
  const uint64_t* put;
  const uint64_t* over;
  uint64_t* said;            // null, or: bytes asked for, launches
};

__device__ __forceinline__ uint64_t ld_u64(const uint64_t* p) {
  uint64_t v;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ uint32_t ld_u32(const char* p) {
  uint32_t v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ uint64_t ahead_now() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__global__ void __launch_bounds__(32) l2_ahead_kernel(const Ahead a) {
  if (threadIdx.x >= kAheadLanes) return;
  const uint64_t lane = blockIdx.x * kAheadLanes + threadIdx.x, lanes = gridDim.x * kAheadLanes;
  uint64_t total = 0;
#pragma unroll
  for (int r = 0; r < kAheadRanges; ++r) total += static_cast<uint64_t>(a.n[r]);
  const uint64_t most = ld_u64(a.ctl);
  if (most < total) total = most & ~15ull;
  const uint64_t asked_at = a.put != nullptr ? ld_u64(a.put) : 0, more = a.put != nullptr ? ld_u64(a.ctl + 1) : 0;
  uint64_t got = 0;
  uint32_t acc = 0;
  for (uint64_t o0 = lane * kAheadStep; o0 < total; o0 += lanes * kAheadStep) {
    if (asked_at != 0) {
      const uint64_t ended = ld_u64(a.over);
      if (ended >= asked_at && ahead_now() >= ended + more) break;
    }
    const uint64_t o1 = o0 + kAheadStep < total ? o0 + kAheadStep : total;
    const char* last = nullptr;
    for (uint64_t o = o0; o < o1;) {
      const char* src = nullptr;
      uint64_t left = 0, ro = o;
#pragma unroll
      for (int r = 0; r < kAheadRanges; ++r) {
        const uint64_t n = static_cast<uint64_t>(a.n[r]);
        if (src == nullptr) {
          if (ro < n) {
            src = reinterpret_cast<const char*>(a.p[r]) + ro;
            left = n - ro;
          } else {
            ro -= n;
          }
        }
      }
      uint64_t take = o1 - o < kAheadPiece ? o1 - o : kAheadPiece;
      if (left < take) take = left;
      prefetch_range(src, take);
      last = src + take - 16;
      o += take;
    }
    acc ^= ld_u32(last);
    got += o1 - o0;
    if (acc == 0x9e3779b9u) break;   // (one step in four thousand million ends it early: the branch is what makes the lane wait for the word)
  }
  if (a.said != nullptr) {
    atomicAdd(reinterpret_cast<unsigned long long*>(a.said), static_cast<unsigned long long>(got));
    if (lane == 0) atomicAdd(reinterpret_cast<unsigned long long*>(a.said) + 1, 1ull);
  }
}

// A wait as the window's tail has it, for the boot's self-test: stamps *put, stands for ``ns``, stamps *over.
__global__ void l2_wait_kernel(uint64_t* put, uint64_t* over, uint64_t ns) {
  if (threadIdx.x != 0) return;
  const uint64_t t0 = ahead_now();
  asm volatile("st.release.gpu.global.u64 [%0], %1;" ::"l"(put), "l"(t0) : "memory");
  while (ahead_now() < t0 + ns) __nanosleep(64);
  asm volatile("st.release.gpu.global.u64 [%0], %1;" ::"l"(over), "l"(ahead_now()) : "memory");
}

// Every 32 bytes (a sector of the L2) of [p, p + bytes) read once by the whole card: how long that takes tells what a read-ahead left there.
__global__ void l2_touch_kernel(const char* __restrict__ p, uint64_t bytes, uint32_t* __restrict__ out) {
  uint32_t acc = 0;
  const uint64_t step = static_cast<uint64_t>(gridDim.x) * blockDim.x * 32;
  for (uint64_t o = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 32; o + 4 * step <= bytes; o += 4 * step) {
    const uint32_t v0 = *reinterpret_cast<const uint32_t*>(p + o), v1 = *reinterpret_cast<const uint32_t*>(p + o + step);
    const uint32_t v2 = *reinterpret_cast<const uint32_t*>(p + o + 2 * step), v3 = *reinterpret_cast<const uint32_t*>(p + o + 3 * step);
    acc ^= v0 ^ v1 ^ v2 ^ v3;
  }
  if (acc == 0x9e3779b9u) *out = acc;   // keeps the reads
}

}  // namespace device::l2pf

// ranges int64 [n, 2] on the device; launched on the CURRENT stream (the caller's side stream)
inline void l2_prefetch(tvm::ffi::TensorView ranges, int64_t n, int64_t ctas) {
  using namespace host;
  using namespace device::l2pf;
  RuntimeCheck(ranges.ndim() == 2 && ranges.size(1) == 2 && ranges.dtype().bits == 64, "ranges must be int64 [n, 2]");
  RuntimeCheck(n >= 0 && n <= ranges.size(0), "n ranges ", n, " of ", ranges.size(0));
  RuntimeCheck(ctas >= 1 && ctas <= 1024, "ctas must be in [1, 1024], got ", ctas);
  if (n == 0) return;
  const DLDevice device = ranges.device();
  LaunchKernel(dim3(static_cast<unsigned>(ctas)), dim3(32), device)(
      l2_prefetch_kernel, static_cast<const int64_t*>(ranges.data_ptr()), static_cast<int>(n));
}

// ranges int64 [n <= 12, 2] on the HOST = (address on the card, bytes), multiples of 16; ctl int64 [2] on the card; put / over: addresses of the exchange's stamps on the card (0 = none); said int64 [2] on the
// card. On the CURRENT stream (the caller's side stream).
inline void l2_ahead(tvm::ffi::TensorView ranges, tvm::ffi::TensorView ctl, int64_t put, int64_t over, tvm::ffi::TensorView said, int64_t blocks) {
  using namespace host;
  using namespace device::l2pf;
  RuntimeCheck(ranges.ndim() == 2 && ranges.size(1) == 2 && ranges.dtype().bits == 64 && ranges.size(0) <= kAheadRanges, "ranges must be int64 [n <= ", kAheadRanges, ", 2]");
  RuntimeCheck(ranges.device().device_type == kDLCPU, "the ranges are launch arguments: they lie on the host");
  RuntimeCheck(ctl.numel() >= 2 && ctl.dtype().bits == 64 && ctl.device().device_type == kDLCUDA, "ctl must be int64 [2] on the card");
  RuntimeCheck(said.numel() >= 2 && said.dtype().bits == 64 && said.device().device_type == kDLCUDA, "said must be int64 [2] on the card");
  RuntimeCheck(blocks >= 1 && blocks <= 128, "blocks must be in [1, 128], got ", blocks);
  RuntimeCheck((put == 0) == (over == 0) && put % 8 == 0 && over % 8 == 0, "the two stamps come together, 8-byte aligned");
  Ahead a{};
  const int64_t* r = static_cast<const int64_t*>(ranges.data_ptr());
  for (int64_t i = 0; i < ranges.size(0); ++i) {
    RuntimeCheck(r[2 * i] % 16 == 0 && r[2 * i + 1] % 16 == 0 && r[2 * i + 1] >= 0 && r[2 * i + 1] < (int64_t{1} << 32), "range ", i, " is off the 16-byte grid");
    a.p[i] = r[2 * i];
    a.n[i] = r[2 * i + 1];
  }
  a.ctl = static_cast<const uint64_t*>(ctl.data_ptr());
  a.put = reinterpret_cast<const uint64_t*>(put);
  a.over = reinterpret_cast<const uint64_t*>(over);
  a.said = static_cast<uint64_t*>(said.data_ptr());
  static const bool split = [] {
    return cudaFuncSetAttribute(l2_ahead_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared) == cudaSuccess;
  }();
  (void)split;
  LaunchKernel(dim3(static_cast<unsigned>(blocks)), dim3(32), ctl.device())(l2_ahead_kernel, a);
}

// address, bytes on the card; out int32 [1] on the card
inline void l2_touch(int64_t address, int64_t bytes, tvm::ffi::TensorView out, int64_t blocks) {
  using namespace host;
  using namespace device::l2pf;
  RuntimeCheck(address % 16 == 0 && bytes >= 0 && blocks >= 1 && blocks <= 1024, "l2_touch: address ", address, " bytes ", bytes, " blocks ", blocks);
  RuntimeCheck(out.numel() >= 1 && out.dtype().bits == 32 && out.device().device_type == kDLCUDA, "out must be int32 [1] on the card");
  LaunchKernel(dim3(static_cast<unsigned>(blocks)), dim3(256), out.device())(
      l2_touch_kernel, reinterpret_cast<const char*>(address), static_cast<uint64_t>(bytes), static_cast<uint32_t*>(out.data_ptr()));
}

// words int64 [2] on the card (put, over): one thread stands for ``ns`` nanoseconds between the two stamps
inline void l2_wait(tvm::ffi::TensorView words, int64_t ns) {
  using namespace host;
  using namespace device::l2pf;
  RuntimeCheck(words.numel() >= 2 && words.dtype().bits == 64 && words.device().device_type == kDLCUDA, "words must be int64 [2] on the card");
  RuntimeCheck(ns >= 0 && ns <= 1000000000, "a wait of at most a second");
  uint64_t* w = static_cast<uint64_t*>(words.data_ptr());
  LaunchKernel(dim3(1), dim3(32), words.device())(l2_wait_kernel, w, w + 1, static_cast<uint64_t>(ns));
}
