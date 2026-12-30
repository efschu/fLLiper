// formhp-ggufpf-1031: llama.cpp's MoE MMQ (int8 tensor-core MMA, column tiles up to 128 per expert, stream-k) for the Form B GGUF
// tier call at prefill sizes. JIT module, one per ggml type (FLLIPER_LLAMA_MMQ_TYPE = the ggml type id).
//
// Why: the GGUF tier call ran the PR #36122 / vLLM moe_q kernels (iq_moe_q / sgl-kernel moe_q*: dp4a, 4 assignments x 32 rows per
// CTA, the weight tile re-decoded for every 4 tokens). formb225 (boot_..._dkrnfggufbbar1sw310311322_..._1031_132322) host_tier_ms
// 1021.6 for 3008 rows against NVFP4's 135 for 10752 (boot_..._dkrnfnvfp4..._1031_142155): ~27x per row on the same card.
// llama.cpp mainline computes the same mul_mat_id with mmq.cuh (PR #13199 "batched+noncont MMQ, refactor bs>1 MoE code" and its
// successors): per expert a compact, expert-sorted q8_1 activation block (mm_ids_helper + quantize_mmq_q8_1 with ids) and tiles of
// up to 128 columns, int8 MMA on sm_75+ (sm_86 3080, sm_120 5090).
//
// Vendored, byte-identical: ggml/ (ggml-org/llama.cpp 0ec4027a2a0183de87c007069adddc06e665f7de, 2026-10-30, MIT, see LICENSE in
// this directory; sha256 pinned by test_formhp_ggufpf_llama_mmq_1031.py). Only THIS file is new: the shim of the five ggml-cuda
// host symbols the kernels reference (ggml_cuda_info, ggml_cuda_get_device / set_device, ggml_cuda_error, ggml_abort, the context's
// pool / destructor) and the launcher, which is the MUL_MAT_ID branch of ggml_cuda_mul_mat_q (mmq.cu) on raw pointers:
//   * no ggml graph, no ggml allocator: every buffer comes from ONE torch workspace the caller allocates (``ws_bytes``) -- the
//     q8_1 activations and the stream-k fixup (the context's pool hands out the workspace's tail, nothing is cudaMalloc'ed);
//   * the routing (``route``) is computed once per tier call and reused by both GEMMs: gate/up quantise by token (ids_src1, the
//     broadcast form ne11 = 1), the down GEMM by lane (its ids_src1 equals ids_dst: it * K + iex);
//   * Form B tiers have DEAD lanes (an expert on another tier, id -1): the helper counts `expert_used < expert` for every lane, so a
//     -1 would shift every expert's bounds -- ``route`` maps dead / out-of-range ids to INT_MAX (never < an expert, never equal) and
//     zero-fills ids_src1 / ids_dst first (the quantiser reads ne_get_rows entries, the compact list has only the live ones; the
//     tail reads row 0 into padding nobody reads). The dead lanes' output rows stay unwritten -- exactly the contract of the lane-
//     skipping MMQ families before (gguf_fuse.swiglu / ksum read them as 0 through ids_live).
//   * the broadcast quantisation dedup (quantize_scatter_*, write_inverse) is NOT used: it writes every slot of a token, dead ones
//     included.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/utils.h>

#include <climits>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>

#include "common.cuh"
#include "mmq.cuh"
#include "quantize.cuh"
#include "mmid.cuh"
#include "quantize.cu"
#include "mmid.cu"

#ifndef FLLIPER_LLAMA_MMQ_TYPE
#error "FLLIPER_LLAMA_MMQ_TYPE (the ggml type id of this module) must be defined"
#endif

#define FLLIPER_LLAMA_MMQ_GGML_TYPE ((ggml_type)(FLLIPER_LLAMA_MMQ_TYPE))

// The one MMQ instantiation of this module (template-instances/mmq-instance-<type>.cu does exactly this).
template void mul_mat_q_case<FLLIPER_LLAMA_MMQ_GGML_TYPE, GGML_PREC_Q8>(
    ggml_backend_cuda_context& ctx, const mmq_args& args, cudaStream_t stream);

// ---- shim: the ggml-cuda host symbols the vendored kernels reference ---------------------------------------------------------
static ggml_cuda_device_info flliper_llama_mmq_make_info() {
  ggml_cuda_device_info info = {};
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess) {
    n = 0;
  }
  n = n > GGML_CUDA_MAX_DEVICES ? GGML_CUDA_MAX_DEVICES : n;
  info.device_count = n;
  info.physical_device_count = n;
  for (int id = 0; id < n; ++id) {
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, id) != cudaSuccess) {
      continue;
    }
    auto& d = info.devices[id];
    d.cc = 100 * prop.major + 10 * prop.minor;
    d.nsm = prop.multiProcessorCount;
    d.smpb = prop.sharedMemPerBlock;
    d.smpbo = prop.sharedMemPerBlockOptin;
    d.integrated = prop.integrated != 0;
    d.vmm = false;
    d.vmm_granularity = 0;
    d.total_vram = prop.totalGlobalMem;
    d.warp_size = prop.warpSize;
    d.supports_cooperative_launch = prop.cooperativeLaunch != 0;
    d.physical_device = id;
    d.physical_share_count = 1;
    d.virtual_index = 0;
  }
  return info;
}

const ggml_cuda_device_info& ggml_cuda_info() {
  static const ggml_cuda_device_info info = flliper_llama_mmq_make_info();
  return info;
}

int ggml_cuda_get_device() {
  int id = 0;
  CUDA_CHECK(cudaGetDevice(&id));
  return id;
}

void ggml_cuda_set_device(int device) {
  int cur = -1;
  CUDA_CHECK(cudaGetDevice(&cur));
  if (cur != device) {
    CUDA_CHECK(cudaSetDevice(device));
  }
}

void ggml_cuda_error(const char* stmt, const char* func, const char* file, int line, const char* msg) {
  throw std::runtime_error(std::string("llama.cpp MMQ CUDA error: ") + (msg ? msg : "?") + " in " + (func ? func : "?") + " at " +
                           (file ? file : "?") + ":" + std::to_string(line) + ": " + (stmt ? stmt : "?"));
}

extern "C" void ggml_abort(const char* file, int line, const char* fmt, ...) {
  char buf[1024];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(buf, sizeof(buf), fmt, ap);
  va_end(ap);
  throw std::runtime_error(std::string("llama.cpp MMQ abort at ") + (file ? file : "?") + ":" + std::to_string(line) + ": " + buf);
}

// The workspace pool: a LIFO bump allocator over the caller's torch workspace (the stream-k fixup is its only client here).
struct flliper_llama_mmq_ws_pool : ggml_cuda_pool {
  char* base;
  size_t size;
  size_t used = 0;
  flliper_llama_mmq_ws_pool(void* p, size_t n) : base(static_cast<char*>(p)), size(n) {}
  void* alloc(size_t n, size_t* actual) override {
    // 256-byte aligned ADDRESSES (the base is the workspace's tail behind the q8_1 block, not itself aligned)
    const uintptr_t at = (reinterpret_cast<uintptr_t>(base) + used + 255) & ~uintptr_t(255);
    const size_t off = static_cast<size_t>(at - reinterpret_cast<uintptr_t>(base));
    if (off + n > size) {
      throw std::runtime_error("llama.cpp MMQ: workspace too small (" + std::to_string(off + n) + " > " + std::to_string(size) +
                               " B) -- ws_bytes undercounts");
    }
    used = off + n;
    *actual = n;
    return base + off;
  }
  void free(void* ptr, size_t n) override {
    char* p = static_cast<char*>(ptr);
    if (p + n == base + used) {
      used = static_cast<size_t>(p - base);
    }
  }
};

ggml_backend_cuda_context::~ggml_backend_cuda_context() {}

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(ggml_backend_cuda_context&, int, int) {
  throw std::runtime_error("llama.cpp MMQ: no pool for this context (the launcher installs the workspace pool)");
}

namespace gguf_llama_mmq {

constexpr ggml_type kType = FLLIPER_LLAMA_MMQ_GGML_TYPE;

// Bytes of one ggml block of this module's type (ggml_type_size; ggml.c is not part of this module).
constexpr int64_t block_bytes() {
  switch (kType) {
    case GGML_TYPE_Q4_0: return sizeof(block_q4_0);
    case GGML_TYPE_Q4_1: return sizeof(block_q4_1);
    case GGML_TYPE_Q5_0: return sizeof(block_q5_0);
    case GGML_TYPE_Q5_1: return sizeof(block_q5_1);
    case GGML_TYPE_Q8_0: return sizeof(block_q8_0);
    case GGML_TYPE_Q2_K: return sizeof(block_q2_K);
    case GGML_TYPE_Q3_K: return sizeof(block_q3_K);
    case GGML_TYPE_Q4_K: return sizeof(block_q4_K);
    case GGML_TYPE_Q5_K: return sizeof(block_q5_K);
    case GGML_TYPE_Q6_K: return sizeof(block_q6_K);
    case GGML_TYPE_IQ2_XXS: return sizeof(block_iq2_xxs);
    case GGML_TYPE_IQ2_XS: return sizeof(block_iq2_xs);
    case GGML_TYPE_IQ2_S: return sizeof(block_iq2_s);
    case GGML_TYPE_IQ3_XXS: return sizeof(block_iq3_xxs);
    case GGML_TYPE_IQ3_S: return sizeof(block_iq3_s);
    case GGML_TYPE_IQ1_S: return sizeof(block_iq1_s);
    case GGML_TYPE_IQ4_NL: return sizeof(block_iq4_nl);
    case GGML_TYPE_IQ4_XS: return sizeof(block_iq4_xs);
    default: return 0;
  }
}
static_assert(block_bytes() > 0, "FLLIPER_LLAMA_MMQ_TYPE: not a ggml type this module computes");

constexpr int64_t qk() {
  return ggml_cuda_type_traits<kType>::qk;
}

// mmq.cu ggml_cuda_mmq_get_J_best (static there), verbatim: the tile width with the fewest tiles that fits into shared memory.
static int get_J_best(const int64_t ncols, const bool fallback, const int cc, const size_t smpbo, int* nthreads_best) {
  int J_best = 0;
  int ntiles_J_best = INT_MAX;
  for (int J = 8; J <= 128 && ntiles_J_best > 1; J += 8) {
    const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(kType, J, fallback, cc, GGML_PREC_Q8);
    if (config.type == GGML_TYPE_COUNT) {
      continue;
    }
    if (mmq_get_nbytes_shared(config, cc) > smpbo) {
      continue;
    }
    const int ntiles_x = (ncols + config.J - 1) / config.J;
    if (ntiles_x < ntiles_J_best) {
      J_best = J;
      if (nthreads_best) {
        *nthreads_best = config.nthreads;
      }
      ntiles_J_best = ntiles_x;
    }
  }
  return J_best;
}

struct Plan {
  int J_best = 0;
  int nthreads = 0;
  bool fallback = false;
  int64_t ne10_padded = 0;
  int64_t q8_bytes = 0;
  int64_t fixup_bytes = 0;
};

static Plan plan(int64_t ncols, int64_t nrows, int64_t tokens, int64_t top_k) {
  const int id = ggml_cuda_get_device();
  const auto& dev = ggml_cuda_info().devices[id];
  Plan p;
  p.fallback = ggml_cuda_mmq_needs_fallback(nrows);
  p.J_best = get_J_best(tokens, p.fallback, dev.cc, dev.smpbo, &p.nthreads);
  if (p.J_best <= 0) {
    return p;
  }
  p.ne10_padded = GGML_PAD(ncols, MATRIX_ROW_PADDING);
  const size_t chunk = static_cast<size_t>(p.nthreads) * sizeof(int);
  const size_t pad = ((p.J_best * sizeof(block_q8_1_mmq) + chunk - 1) / chunk) * chunk;
  p.q8_bytes = tokens * top_k * p.ne10_padded * static_cast<int64_t>(sizeof(block_q8_1)) / QK8_1 + static_cast<int64_t>(pad);
  const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(kType, p.J_best, p.fallback, dev.cc, GGML_PREC_Q8);
  // launch_mul_mat_q: the fixup holds block_nums_stream_k.x * J * I floats, block_nums_stream_k.x <= nsm whenever a fixup runs
  p.fixup_bytes = static_cast<int64_t>(dev.nsm) * config.J * config.I * static_cast<int64_t>(sizeof(float));
  return p;
}

// int32 entries of a routing buffer: ids_fixed [T*K] | ids_src1 [T*K] | ids_dst [T*K + 128] | expert_bounds [E + 1].
inline int64_t route_len(int64_t tokens, int64_t top_k, int64_t n_experts) {
  return 3 * tokens * top_k + 128 + n_experts + 1;
}

// Workspace bytes of one gemm (q8_1 activations + the stream-k fixup + alignment); 0 = no tile fits (the caller keeps the old kernel).
inline int64_t ws_bytes(int64_t ncols, int64_t nrows, int64_t tokens, int64_t top_k) {
  if (tokens <= 0 || top_k <= 0) {
    return 0;
  }
  const Plan p = plan(ncols, nrows, tokens, top_k);
  if (p.J_best <= 0) {
    return 0;
  }
  return p.q8_bytes + p.fixup_bytes + 2 * 256;
}

__global__ void route_prep_kernel(const int32_t* __restrict__ ids, int32_t* __restrict__ fixed, int32_t* __restrict__ src1,
                                  int32_t* __restrict__ dst, const int64_t n, const int64_t ndst, const int n_experts) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const int e = ids[i];
    fixed[i] = (e < 0 || e >= n_experts) ? INT_MAX : e;  // a dead lane / an out-of-range id: never < an expert, never equal
    src1[i] = 0;
  }
  if (i < ndst) {
    dst[i] = 0;
  }
}

// The sums beside the activation blocks, for a type whose blocks have an offset times that sum (IQ1_S: grid value + delta): the scale times the sum of the block's CODES. ggml puts the sum of the values as they were there; its error is
// then not the one of the products next to it and the two do not cancel: 1.8 % from the exact result for a DeepSeek-V4.1 expert instead of 1.1 %, and 1.4 % from the decode kernel of the same rows (formhp_gguf_routed.cuh), which takes the codes.
__global__ void code_sums_kernel(block_q8_1_mmq* __restrict__ y, const int64_t n_blocks) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= 4 * n_blocks) {
    return;
  }
  block_q8_1_mmq& b = y[i >> 2];
  const int part = static_cast<int>(i & 3);
  const int* q = reinterpret_cast<const int*>(b.qs) + 8 * part;
  int sum = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    sum = ggml_cuda_dp4a(q[j], 0x01010101, sum);
  }
  const float2 ds = __half22float2(b.ds4[part]);
  b.ds4[part] = make_half2(ds.x, ds.x * sum);
}

// ids [T, K] int32 (dead lanes < 0) -> route int32 [route_len(T, K, E)] (expert-sorted compact lists + bounds).
inline void route(tvm::ffi::TensorView ids, tvm::ffi::TensorView route, int64_t n_experts) {
  using namespace host;
  RuntimeCheck(ids.device().device_type == kDLCUDA && route.device() == ids.device(), "route: CUDA tensors on one device");
  RuntimeCheck(ids.dim() == 2 && is_type<int32_t>(ids.dtype()), "route: ids must be int32 [T, K]");
  RuntimeCheck(ids.stride(1) == 1 && ids.stride(0) == ids.size(1), "route: ids must be contiguous");
  RuntimeCheck(route.dim() == 1 && is_type<int32_t>(route.dtype()), "route: route must be int32 1-d");
  const int64_t T = ids.size(0), K = ids.size(1);
  RuntimeCheck(n_experts > 0 && n_experts < (1 << 20), "route: bad expert count");
  RuntimeCheck(T > 0 && T < (1 << 22) && K > 0 && K < (1 << 10), "route: T / K out of the helper's bit fields");
  RuntimeCheck(route.size(0) >= route_len(T, K, n_experts), "route: buffer too small");
  RuntimeCheck(ids.device().device_id == ggml_cuda_get_device(), "route: ids are not on the current device");
  const auto& dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
  RuntimeCheck(static_cast<size_t>(T) * sizeof(int32_t) <= dev.smpbo, "route: ", T, " tokens exceed the helper's shared memory");
  const cudaStream_t stream = LaunchKernel::resolve_device(ids.device());
  int32_t* r = static_cast<int32_t*>(route.data_ptr());
  int32_t* fixed = r;
  int32_t* src1 = r + T * K;
  int32_t* dst = r + 2 * T * K;
  int32_t* bounds = r + 3 * T * K + 128;
  const int64_t ndst = T * K + 128;
  const int threads = 256;
  const int64_t blocks = (ndst + threads - 1) / threads;
  route_prep_kernel<<<static_cast<unsigned>(blocks), threads, 0, stream>>>(
      static_cast<const int32_t*>(ids.data_ptr()), fixed, src1, dst, T * K, ndst, static_cast<int>(n_experts));
  RuntimeDeviceCheck(cudaGetLastError());
  // gate/up form (ne11 = 1): ids_src1 = token, ids_dst = token * K + slot
  ggml_cuda_launch_mm_ids_helper(fixed, src1, dst, bounds, static_cast<int>(n_experts), static_cast<int>(T), static_cast<int>(K),
                                 /*nchannels_y=*/1, /*si1=*/static_cast<int>(K), /*sis1=*/1, /*write_inverse=*/false, stream);
  RuntimeDeviceCheck(cudaGetLastError());
}

// One mul_mat_id: y [T*K, nrows] (fp32; the dead lanes' rows unwritten) = x . w[expert of lane] with q8_1 activations.
// x fp32 contiguous: [T, ncols] (lane_rows 0: gate/up, every lane reads its token) | [T*K, ncols] (lane_rows 1: down, its lane's row);
// w uint8 [E, nrows, row_bytes] (rows contiguous; the expert stride any multiple of the block size -- the zero-copy assist's mapped
// host rows included); route from ``route``; ws uint8 >= ws_bytes(ncols, nrows, T, K).
inline void gemm(tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView route, tvm::ffi::TensorView y,
                 tvm::ffi::TensorView ws, int64_t tokens, int64_t top_k, int64_t lane_rows) {
  using namespace host;
  RuntimeCheck(x.device().device_type == kDLCUDA, "gemm: x must be a CUDA tensor");
  RuntimeCheck(route.device() == x.device() && y.device() == x.device() && ws.device() == x.device(), "gemm: tensors on different devices");
  RuntimeCheck(x.device().device_id == ggml_cuda_get_device(), "gemm: x is not on the current device");
  RuntimeCheck(x.dim() == 2 && is_type<fp32_t>(x.dtype()) && x.stride(1) == 1 && x.stride(0) == x.size(1), "gemm: x fp32 contiguous [rows, ncols]");
  RuntimeCheck(w.dim() == 3 && is_type<uint8_t>(w.dtype()) && w.stride(2) == 1 && w.stride(1) == w.size(2), "gemm: w uint8 [E, nrows, row_bytes], rows contiguous");
  RuntimeCheck(y.dim() == 2 && is_type<fp32_t>(y.dtype()) && y.stride(1) == 1 && y.stride(0) == y.size(1), "gemm: y fp32 contiguous");
  RuntimeCheck(route.dim() == 1 && is_type<int32_t>(route.dtype()), "gemm: route int32 1-d");
  RuntimeCheck(ws.dim() == 1 && is_type<uint8_t>(ws.dtype()), "gemm: ws uint8 1-d");
  const int64_t T = tokens, K = top_k;
  const int64_t E = w.size(0), nrows = w.size(1), row_bytes = w.size(2), ncols = x.size(1);
  const int64_t bb = block_bytes();
  RuntimeCheck(T > 0 && K > 0 && T < (1 << 22) && K < (1 << 10), "gemm: bad T / K");
  RuntimeCheck(ncols % qk() == 0 && ncols % 4 == 0, "gemm: ncols ", ncols, " not a multiple of the type's block (", qk(), ")");
  RuntimeCheck(row_bytes == (ncols / qk()) * bb, "gemm: w row bytes ", row_bytes, " != blocks x block bytes for ncols ", ncols);
  RuntimeCheck(w.stride(0) % bb == 0, "gemm: the expert stride ", w.stride(0), " B is no multiple of the block (", bb, " B)");
  RuntimeCheck(x.size(0) == (lane_rows ? T * K : T), "gemm: x rows ", x.size(0), " != ", (lane_rows ? T * K : T));
  RuntimeCheck(y.size(0) == T * K && y.size(1) == nrows, "gemm: y must be [T*K, nrows]");
  RuntimeCheck(route.size(0) >= route_len(T, K, E), "gemm: route shorter than route_len(T, K, E)");
  const Plan p = plan(ncols, nrows, T, K);
  RuntimeCheck(p.J_best > 0, "gemm: no MMQ tile fits this card's shared memory");
  const int64_t need = p.q8_bytes + p.fixup_bytes + 2 * 256;
  RuntimeCheck(ws.size(0) >= need, "gemm: workspace ", ws.size(0), " B < ", need, " B");
  const cudaStream_t stream = LaunchKernel::resolve_device(x.device());
  const int id = ggml_cuda_get_device();

  const int32_t* r = static_cast<const int32_t*>(route.data_ptr());
  const int32_t* src1 = r + T * K;
  const int32_t* dst_ids = r + 2 * T * K;
  const int32_t* bounds = r + 3 * T * K + 128;
  const int64_t ne_get_rows = T * K;
  char* wsp = static_cast<char*>(ws.data_ptr());
  char* q8 = reinterpret_cast<char*>((reinterpret_cast<uintptr_t>(wsp) + 255) & ~uintptr_t(255));
  char* pool_base = q8 + p.q8_bytes;
  const size_t pool_bytes = static_cast<size_t>(wsp + ws.size(0) - pool_base);

  // the down GEMM reads its lane's own row: ids_src1 of that form (it * K + iex) is ids_dst
  const int32_t* qids = lane_rows ? dst_ids : src1;
  quantize_mmq_q8_1_cuda(static_cast<const float*>(x.data_ptr()), qids, q8, kType, ncols, /*s01=*/ncols, /*s02=*/ncols * x.size(0),
                         /*s03=*/ncols * x.size(0), p.ne10_padded, ne_get_rows, 1, 1, stream);
  RuntimeDeviceCheck(cudaGetLastError());
  if constexpr (kType == GGML_TYPE_IQ1_S) {
    const int64_t n_blocks = ne_get_rows * p.ne10_padded / QK8_1_MMQ;
    code_sums_kernel<<<static_cast<unsigned>((4 * n_blocks + 255) / 256), 256, 0, stream>>>(reinterpret_cast<block_q8_1_mmq*>(q8), n_blocks);
    RuntimeDeviceCheck(cudaGetLastError());
  }

  const int64_t ne11 = lane_rows ? K : 1;
  const int64_t s12 = ne11 * p.ne10_padded * static_cast<int64_t>(sizeof(block_q8_1)) / (QK8_1 * static_cast<int64_t>(sizeof(int)));
  const int64_t s01 = row_bytes / bb;
  const int64_t s02 = w.stride(0) / bb;
  const mmq_args args = {
      static_cast<const char*>(w.data_ptr()), kType, reinterpret_cast<const int*>(q8), dst_ids, bounds,
      static_cast<float*>(y.data_ptr()), nullptr,
      ncols, nrows, ne_get_rows, s01, ne_get_rows, /*nrows_dst=*/nrows,
      E, E, s02, s12, /*stride_channel_dst=*/K * nrows,
      1, 1, E * s02, T * s12, /*stride_sample_dst=*/T * K * nrows,
      /*ncols_max=*/T, p.J_best, {}};
  ggml_backend_cuda_context ctx(id);
  ctx.pools[id][0] = std::make_unique<flliper_llama_mmq_ws_pool>(pool_base, pool_bytes);
  mul_mat_q_case<kType, GGML_PREC_Q8>(ctx, args, stream);
  RuntimeDeviceCheck(cudaGetLastError());
}

inline int64_t route_entries(int64_t tokens, int64_t top_k, int64_t n_experts) {
  return route_len(tokens, top_k, n_experts);
}


// ---- formhp-ggufpeer-1031: live-lane MMVQ (decode sizes) --------------------------------------------------------------------
// The tier call of a decode / verify window owns a FEW lanes (T x K lanes, ~1/3 of them live on one tier, a handful of experts
// with one token each). llama.cpp runs such a mul_mat_id through mmvq.cu (mul_mat_vec_q_moe, ggml-org/llama.cpp 0ec4027a2a, MIT):
// one warp per output row and lane, every lane's activation row quantised to q8_1 (the same quantise kernel as above), the vendored
// vec_dot_*_q8_1 of vecdotq.cuh over the same blocks (iqs = vdr * (lane % (qi / vdr)), kbx strided by vdr * 32 / qi), fp32 warp
// reduction. The loop below IS that kernel's loop; what differs is the lane list: ``live`` compacts the live lanes (ids >= 0) in
// lane order into [n_live | lane ...] in ONE launch, and the grid walks that list (grid.y lanes at a time) instead of one block row
// per lane of T x K -- a dead lane costs nothing (the plain mmvq grid spent ~200 000 one-warp CTAs per layer on the dead lanes).
// Arithmetic: q8_1 activations x ggml-block int32 dots, fp32 scale and sum -- the same as the MMQ / dp4a kernels, a different
// fp32 summation order (checked by the load-time self-test, gguf_llama_mmq.selftest).
static constexpr __device__ int flliper_mmvq_vdr() {
  switch (kType) {
    case GGML_TYPE_Q4_0: return VDR_Q4_0_Q8_1_MMVQ;
    case GGML_TYPE_Q4_1: return VDR_Q4_1_Q8_1_MMVQ;
    case GGML_TYPE_Q5_0: return VDR_Q5_0_Q8_1_MMVQ;
    case GGML_TYPE_Q5_1: return VDR_Q5_1_Q8_1_MMVQ;
    case GGML_TYPE_Q8_0: return VDR_Q8_0_Q8_1_MMVQ;
    case GGML_TYPE_Q2_K: return VDR_Q2_K_Q8_1_MMVQ;
    case GGML_TYPE_Q3_K: return VDR_Q3_K_Q8_1_MMVQ;
    case GGML_TYPE_Q4_K: return VDR_Q4_K_Q8_1_MMVQ;
    case GGML_TYPE_Q5_K: return VDR_Q5_K_Q8_1_MMVQ;
    case GGML_TYPE_Q6_K: return VDR_Q6_K_Q8_1_MMVQ;
    case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
    case GGML_TYPE_IQ2_XS: return VDR_IQ2_XS_Q8_1_MMVQ;
    case GGML_TYPE_IQ2_S: return VDR_IQ2_S_Q8_1_MMVQ;
    case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
    case GGML_TYPE_IQ3_S: return VDR_IQ3_S_Q8_1_MMVQ;
    case GGML_TYPE_IQ4_NL: return VDR_IQ4_NL_Q8_1_MMVQ;
    case GGML_TYPE_IQ4_XS: return VDR_IQ4_XS_Q8_1_MMVQ;
    default: return 1;  // IQ1_S (upstream's default)
  }
}

static __device__ __forceinline__ float flliper_mmvq_dot(const void* vx, const block_q8_1* y, const int& kbx, const int& iqs) {
  switch (kType) {
    case GGML_TYPE_Q4_0: return vec_dot_q4_0_q8_1(vx, y, kbx, iqs);
    case GGML_TYPE_Q4_1: return vec_dot_q4_1_q8_1(vx, y, kbx, iqs);
    case GGML_TYPE_Q5_0: return vec_dot_q5_0_q8_1(vx, y, kbx, iqs);
    case GGML_TYPE_Q5_1: return vec_dot_q5_1_q8_1(vx, y, kbx, iqs);
    case GGML_TYPE_Q8_0: return vec_dot_q8_0_q8_1(vx, y, kbx, iqs);
    case GGML_TYPE_Q2_K: return vec_dot_q2_K_q8_1(vx, y, kbx, iqs);
    case GGML_TYPE_Q3_K: return vec_dot_q3_K_q8_1(vx, y, kbx, iqs);
    case GGML_TYPE_Q4_K: return vec_dot_q4_K_q8_1(vx, y, kbx, iqs);
    case GGML_TYPE_Q5_K: return vec_dot_q5_K_q8_1(vx, y, kbx, iqs);
    case GGML_TYPE_Q6_K: return vec_dot_q6_K_q8_1(vx, y, kbx, iqs);
    case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1(vx, y, kbx, iqs);
    case GGML_TYPE_IQ2_XS: return vec_dot_iq2_xs_q8_1(vx, y, kbx, iqs);
    case GGML_TYPE_IQ2_S: return vec_dot_iq2_s_q8_1(vx, y, kbx, iqs);
    case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1(vx, y, kbx, iqs);
    case GGML_TYPE_IQ3_S: return vec_dot_iq3_s_q8_1(vx, y, kbx, iqs);
    case GGML_TYPE_IQ1_S: return vec_dot_iq1_s_q8_1(vx, y, kbx, iqs);
    case GGML_TYPE_IQ4_NL: return vec_dot_iq4_nl_q8_1(vx, y, kbx, iqs);
    case GGML_TYPE_IQ4_XS: return vec_dot_iq4_xs_q8_1(vx, y, kbx, iqs);
    default: return 0.0f;
  }
}

constexpr int kMvWarps = 4;       // output rows per CTA (one warp each)
constexpr int kMvMaxLanes = 1024;  // the compaction is one block of 1024 threads

// ids [n] int32 (dead < 0 or >= n_experts) -> lanes [1 + n]: lanes[0] = n_live, lanes[1 + j] = the j-th live lane (ascending).
__global__ void __launch_bounds__(kMvMaxLanes, 1) live_kernel(const int32_t* __restrict__ ids, int32_t* __restrict__ lanes, const int n,
                                                              const int n_experts) {
  __shared__ int wcnt[32];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  int e = tid < n ? ids[tid] : -1;
  const bool live = e >= 0 && e < n_experts;
  const unsigned m = __ballot_sync(0xffffffffu, live);
  if (lane == 0) {
    wcnt[warp] = __popc(m);
  }
  __syncthreads();
  int before = 0;
  int total = 0;
  for (int w = 0; w < 32; ++w) {
    const int c = wcnt[w];
    before += w < warp ? c : 0;
    total += c;
  }
  if (live) {
    lanes[1 + before + __popc(m & ((1u << lane) - 1u))] = tid;
  }
  if (tid == 0) {
    lanes[0] = total;
  }
}

__global__ void __launch_bounds__(32 * kMvWarps) mv_kernel(const char* __restrict__ vx, const block_q8_1* __restrict__ vy,
                                                           const int32_t* __restrict__ ids, const int32_t* __restrict__ lanes,
                                                           float* __restrict__ dst, const int ncols, const int nrows,
                                                           const int stride_row_blk, const int stride_exp_blk, const int y_row_blocks,
                                                           const int top_k, const int lane_rows) {
  constexpr int qk_ = ggml_cuda_type_traits<kType>::qk;
  constexpr int qi_ = ggml_cuda_type_traits<kType>::qi;
  constexpr int vdr = flliper_mmvq_vdr();
  constexpr int blocks_per_iter = vdr * 32 / qi_;
  const int row = blockIdx.x * kMvWarps + threadIdx.y;
  if (row >= nrows) {
    return;  // whole warp
  }
  const int n_live = lanes[0];
  const int blocks_per_row = ncols / qk_;
  for (int j = blockIdx.y; j < n_live; j += gridDim.y) {
    const int lane = lanes[1 + j];
    const int e = ids[lane];
    const block_q8_1* y = vy + static_cast<int64_t>(lane_rows ? lane : lane / top_k) * y_row_blocks;
    const int kbx_offset = e * stride_exp_blk + row * stride_row_blk;
    float tmp = 0.0f;
    for (int kbx = threadIdx.x / (qi_ / vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
      const int kby = kbx * (qk_ / QK8_1);
      const int kqs = vdr * (threadIdx.x % (qi_ / vdr));
      const int kb = kbx_offset + kbx;
      tmp += flliper_mmvq_dot(vx, &y[kby], kb, kqs);
    }
    tmp = warp_reduce_sum<32>(tmp);
    if (threadIdx.x == 0) {
      dst[static_cast<int64_t>(lane) * nrows + row] = tmp;
    }
  }
}

inline int64_t live_len(int64_t tokens, int64_t top_k) {
  return 1 + tokens * top_k;
}

// q8_1 bytes of the activations of one gemv (rows = T gate/up | T*K down), 256-aligned.
inline int64_t mv_ws_bytes(int64_t ncols, int64_t tokens, int64_t top_k, int64_t lane_rows) {
  const int64_t rows = lane_rows ? tokens * top_k : tokens;
  return ((rows * (ncols / QK8_1) * static_cast<int64_t>(sizeof(block_q8_1)) + 255) / 256) * 256 + 256;
}

inline void live(tvm::ffi::TensorView ids, tvm::ffi::TensorView lanes, int64_t n_experts) {
  using namespace host;
  RuntimeCheck(ids.device().device_type == kDLCUDA && lanes.device() == ids.device(), "live: CUDA tensors on one device");
  RuntimeCheck(ids.dim() == 2 && is_type<int32_t>(ids.dtype()), "live: ids must be int32 [T, K]");
  RuntimeCheck(ids.stride(1) == 1 && ids.stride(0) == ids.size(1), "live: ids must be contiguous");
  RuntimeCheck(lanes.dim() == 1 && is_type<int32_t>(lanes.dtype()), "live: lanes must be int32 1-d");
  const int64_t n = ids.size(0) * ids.size(1);
  RuntimeCheck(n > 0 && n <= kMvMaxLanes, "live: ", n, " lanes exceed the compaction block (", kMvMaxLanes, ")");
  RuntimeCheck(lanes.size(0) >= live_len(ids.size(0), ids.size(1)), "live: lanes buffer too small");
  RuntimeCheck(ids.device().device_id == ggml_cuda_get_device(), "live: ids are not on the current device");
  const cudaStream_t stream = LaunchKernel::resolve_device(ids.device());
  live_kernel<<<1, kMvMaxLanes, 0, stream>>>(static_cast<const int32_t*>(ids.data_ptr()), static_cast<int32_t*>(lanes.data_ptr()),
                                             static_cast<int>(n), static_cast<int>(n_experts));
  RuntimeDeviceCheck(cudaGetLastError());
}

// One mul_mat_id by the live-lane MMVQ: y [T*K, nrows] fp32 (dead lanes' rows unwritten); x fp32 [T, ncols] | [T*K, ncols];
// w uint8 [E, nrows, row_bytes] (any expert stride that is a whole number of blocks); ids int32 [T, K]; lanes from ``live``.
inline void gemv(tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView ids, tvm::ffi::TensorView lanes,
                 tvm::ffi::TensorView y, tvm::ffi::TensorView ws, int64_t lane_rows, int64_t grid_y) {
  using namespace host;
  RuntimeCheck(x.device().device_type == kDLCUDA, "gemv: x must be a CUDA tensor");
  RuntimeCheck(w.device() == x.device() && ids.device() == x.device() && lanes.device() == x.device() && y.device() == x.device() &&
                   ws.device() == x.device(),
               "gemv: tensors on different devices");
  RuntimeCheck(x.device().device_id == ggml_cuda_get_device(), "gemv: x is not on the current device");
  RuntimeCheck(x.dim() == 2 && is_type<fp32_t>(x.dtype()) && x.stride(1) == 1 && x.stride(0) == x.size(1), "gemv: x fp32 contiguous");
  RuntimeCheck(w.dim() == 3 && is_type<uint8_t>(w.dtype()) && w.stride(2) == 1 && w.stride(1) == w.size(2),
               "gemv: w uint8 [E, nrows, row_bytes], rows contiguous");
  RuntimeCheck(ids.dim() == 2 && is_type<int32_t>(ids.dtype()) && ids.stride(1) == 1 && ids.stride(0) == ids.size(1), "gemv: ids int32 [T, K]");
  RuntimeCheck(lanes.dim() == 1 && is_type<int32_t>(lanes.dtype()), "gemv: lanes int32 1-d");
  RuntimeCheck(y.dim() == 2 && is_type<fp32_t>(y.dtype()) && y.stride(1) == 1 && y.stride(0) == y.size(1), "gemv: y fp32 contiguous");
  RuntimeCheck(ws.dim() == 1 && is_type<uint8_t>(ws.dtype()), "gemv: ws uint8 1-d");
  const int64_t T = ids.size(0), K = ids.size(1);
  const int64_t E = w.size(0), nrows = w.size(1), row_bytes = w.size(2), ncols = x.size(1);
  const int64_t bb = block_bytes();
  RuntimeCheck(T > 0 && K > 0 && T * K <= kMvMaxLanes, "gemv: bad T / K");
  RuntimeCheck(ncols % qk() == 0, "gemv: ncols ", ncols, " not a multiple of the type's block (", qk(), ")");
  RuntimeCheck(row_bytes == (ncols / qk()) * bb, "gemv: w row bytes ", row_bytes, " != blocks x block bytes for ncols ", ncols);
  RuntimeCheck(w.stride(0) % bb == 0, "gemv: the expert stride ", w.stride(0), " B is no multiple of the block (", bb, " B)");
  RuntimeCheck(x.size(0) == (lane_rows ? T * K : T), "gemv: x rows ", x.size(0), " != ", (lane_rows ? T * K : T));
  RuntimeCheck(y.size(0) == T * K && y.size(1) == nrows, "gemv: y must be [T*K, nrows]");
  RuntimeCheck(lanes.size(0) >= live_len(T, K), "gemv: lanes shorter than live_len(T, K)");
  RuntimeCheck(ws.size(0) >= mv_ws_bytes(ncols, T, K, lane_rows), "gemv: workspace too small");
  const int64_t s01 = row_bytes / bb, s02 = w.stride(0) / bb;
  RuntimeCheck(E * s02 + nrows * s01 < (int64_t(1) << 31), "gemv: block index overflows int32 (", E, " experts)");
  RuntimeCheck(grid_y >= 1 && grid_y <= 65535, "gemv: bad grid");
  const cudaStream_t stream = LaunchKernel::resolve_device(x.device());
  const int64_t qrows = lane_rows ? T * K : T;
  char* wsp = static_cast<char*>(ws.data_ptr());
  char* q8 = reinterpret_cast<char*>((reinterpret_cast<uintptr_t>(wsp) + 255) & ~uintptr_t(255));
  quantize_row_q8_1_cuda(static_cast<const float*>(x.data_ptr()), nullptr, q8, kType, ncols, /*s01=*/ncols, /*s02=*/ncols * qrows,
                         /*s03=*/ncols * qrows, /*ne0=*/ncols, qrows, 1, 1, stream);
  RuntimeDeviceCheck(cudaGetLastError());
  const dim3 grid(static_cast<unsigned>((nrows + kMvWarps - 1) / kMvWarps), static_cast<unsigned>(grid_y), 1);
  const dim3 block(32, kMvWarps, 1);
  mv_kernel<<<grid, block, 0, stream>>>(static_cast<const char*>(w.data_ptr()), reinterpret_cast<const block_q8_1*>(q8),
                                        static_cast<const int32_t*>(ids.data_ptr()), static_cast<const int32_t*>(lanes.data_ptr()),
                                        static_cast<float*>(y.data_ptr()), static_cast<int>(ncols), static_cast<int>(nrows),
                                        static_cast<int>(s01), static_cast<int>(s02), static_cast<int>(ncols / QK8_1), static_cast<int>(K),
                                        static_cast<int>(lane_rows));
  RuntimeDeviceCheck(cudaGetLastError());
}

}  // namespace gguf_llama_mmq
