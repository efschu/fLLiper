// SPDX-License-Identifier: Apache-2.0
// formhp-exl3-1121 (v100): the C ABI (ctypes) of the EXL3 expert kernels of the V100 (formhp_v100_exl3_kernels.cuh), sm_70. FIVE starts per layer call:
//   pre (gate + up) , gemv (gate + up) , mid , gemv (down) , post.
// All pointers are device pointers the caller shaped (the arena's row fields of ONE layer, the work buffers); the stream is torch's current stream
// (capturable, no side stream, no sync, no allocation). slots = tokens * topk. Return = cudaGetLastError() (0 = ok), cudaErrorInvalidValue for a shape
// the kernels do not compute.
//   int formhp_v100_exl3_abi(void)                                                                                                    -> 6
//   int formhp_v100_exl3_gemv_runs(trellis, slot_words, off2_words, runs, run_loc, x, y, x2, y2, k, n, bits, codebook, n_runs, stream)
//         the gemv of a prefill piece over RUNS of up to 8 slots of one expert (x_gemv_runs_kernel) in place of a block per slot
//   int formhp_v100_exl3_gemv_fat(trellis, slot_words, off2_words, runs, run_loc, x, y, x2, y2, k, n, bits, codebook, n_runs, run_rows, stream)
//         the same over runs of up to run_rows = 32 or 64 slots: the expert's weights are decoded once a run (x_gemv_fat_kernel, formhp_v100_exl3_fat.cuh)
//   int formhp_v100_exl3_pre (h_bf16, ids, g2l, n_experts, su13, xg, xu, hidden, tokens, topk, shards, stream)      shards 1 = one matrix (xu null)
//   int formhp_v100_exl3_mid1(yu, ids, g2l, n_experts, sv13, su2, hm, inter, slots, clamp, stream)                    the middle of a one-matrix expert
//   int formhp_v100_exl3_gemv(trellis, slot_words, off2_words, ids, g2l, n_experts, x, y, x2, y2, k, n, bits, codebook, slots, stream)
//         x2 / y2 null = ONE projection (down: trellis = w2, k = inter, n = hidden); else the fused gate + up launch (trellis = w13, off2_words = the up
//         trellis' offset inside the slot)
//   int formhp_v100_exl3_mid (yg, yu, ids, g2l, n_experts, sv13, su2, hm, inter, slots, clamp, stream)      clamp 0 = no activation limit
// bits = the rate in HALF bits (2.5 bits = 5).
//   int formhp_v100_exl3_post(yd, ids, g2l, n_experts, topk_w, sv2, out, hidden, tokens, topk, stream)
// Build (the nvcc command of formhp_v100_moe_launch.cu): formhp_v100_exl3.build().
#include "formhp_v100_exl3_fat.cuh"

namespace {
using namespace formhp_v100x;

inline bool bad_width(int w) { return w <= 0 || w % 128 != 0; }
inline unsigned chunks(int w) { return static_cast<unsigned>((w / 128 + kGlueWarps - 1) / kGlueWarps); }

template <int CB>
int launch_gemv(int KH, dim3 grid, cudaStream_t st, const uint32_t* tr, long long sw, long long o2, const int32_t* ids, const int32_t* g2l, int ne,
                const uint16_t* x, float* y, int k, int n, int S, const uint16_t* x2, float* y2) {
  const int kt = k / 16 / kWarps;
#define FORMHP_X_LAUNCH(KK) x_gemv_kernel<KK, CB><<<grid, kWarps * 32, 0, st>>>(tr, sw, o2, ids, g2l, ne, x, y, k, n, kt, S, x2, y2)
  if (KH % 2 != 0) {                                        // half steps: mul1 only
    if constexpr (CB == kCbMul1) {
      switch (KH) {
        case 3: FORMHP_X_LAUNCH(3); break;
        case 5: FORMHP_X_LAUNCH(5); break;
        case 7: FORMHP_X_LAUNCH(7); break;
        default: return static_cast<int>(cudaErrorInvalidValue);
      }
      return static_cast<int>(cudaGetLastError());
    } else {
      return static_cast<int>(cudaErrorInvalidValue);
    }
  }
  switch (KH) {
    case 4: FORMHP_X_LAUNCH(4); break;
    case 6: FORMHP_X_LAUNCH(6); break;
    case 8: FORMHP_X_LAUNCH(8); break;
    case 10: FORMHP_X_LAUNCH(10); break;
    default: return static_cast<int>(cudaErrorInvalidValue);
  }
#undef FORMHP_X_LAUNCH
  return static_cast<int>(cudaGetLastError());
}
template <int CB>
int launch_gemv_runs(int KH, dim3 grid, cudaStream_t st, const uint32_t* tr, long long sw, long long o2, const int32_t* runs, const int32_t* run_loc,
                     const uint16_t* x, float* y, int k, int n, int R, const uint16_t* x2, float* y2) {
  const int kt = k / 16 / kWarps;
#define FORMHP_X_LAUNCH(KK) x_gemv_runs_kernel<KK, CB><<<grid, kWarps * 32, 0, st>>>(tr, sw, o2, runs, run_loc, x, y, k, n, kt, R, x2, y2)
  if (KH % 2 != 0) {                                        // half steps: mul1 only
    if constexpr (CB == kCbMul1) {
      switch (KH) {
        case 3: FORMHP_X_LAUNCH(3); break;
        case 5: FORMHP_X_LAUNCH(5); break;
        case 7: FORMHP_X_LAUNCH(7); break;
        default: return static_cast<int>(cudaErrorInvalidValue);
      }
      return static_cast<int>(cudaGetLastError());
    } else {
      return static_cast<int>(cudaErrorInvalidValue);
    }
  }
  switch (KH) {
    case 4: FORMHP_X_LAUNCH(4); break;
    case 6: FORMHP_X_LAUNCH(6); break;
    case 8: FORMHP_X_LAUNCH(8); break;
    case 10: FORMHP_X_LAUNCH(10); break;
    default: return static_cast<int>(cudaErrorInvalidValue);
  }
#undef FORMHP_X_LAUNCH
  return static_cast<int>(cudaGetLastError());
}
template <int CB, int G>
int launch_gemv_fat(int KH, dim3 grid, cudaStream_t st, const uint32_t* tr, long long sw, long long o2, const int32_t* runs, const int32_t* run_loc, const uint16_t* x, float* y, int k, int n, int R,
                    const uint16_t* x2, float* y2) {
  const int kt = k / 16 / kWarps;
#define FORMHP_X_LAUNCH(KK) x_gemv_fat_kernel<KK, CB, G><<<grid, kFatThreads, 0, st>>>(tr, sw, o2, runs, run_loc, x, y, k, n, kt, R, x2, y2)
  if (KH % 2 != 0) {                                        // half steps: mul1 only
    if constexpr (CB == kCbMul1) {
      switch (KH) {
        case 3: FORMHP_X_LAUNCH(3); break;
        case 5: FORMHP_X_LAUNCH(5); break;
        case 7: FORMHP_X_LAUNCH(7); break;
        default: return static_cast<int>(cudaErrorInvalidValue);
      }
      return static_cast<int>(cudaGetLastError());
    } else {
      return static_cast<int>(cudaErrorInvalidValue);
    }
  }
  switch (KH) {
    case 4: FORMHP_X_LAUNCH(4); break;
    case 6: FORMHP_X_LAUNCH(6); break;
    case 8: FORMHP_X_LAUNCH(8); break;
    case 10: FORMHP_X_LAUNCH(10); break;
    default: return static_cast<int>(cudaErrorInvalidValue);
  }
#undef FORMHP_X_LAUNCH
  return static_cast<int>(cudaGetLastError());
}
}  // namespace

extern "C" {

int formhp_v100_exl3_abi(void) { return 6; }

int formhp_v100_exl3_pre(const void* h_bf16, const void* ids, const void* g2l, int n_experts, const void* su13, void* xg, void* xu, int hidden, int tokens,
                         int topk, int shards, void* stream) {
  const long long S = static_cast<long long>(tokens) * topk;
  if (bad_width(hidden) || tokens < 1 || topk < 1 || (shards != 1 && shards != 2) || shards * S > kMaxGridY || n_experts < 1) return static_cast<int>(cudaErrorInvalidValue);
  x_pre_kernel<<<dim3(chunks(hidden), static_cast<unsigned>(shards * S)), kGlueWarps * 32, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(h_bf16), static_cast<const int32_t*>(ids), static_cast<const int32_t*>(g2l), n_experts,
      static_cast<const uint16_t*>(su13), static_cast<uint16_t*>(xg), static_cast<uint16_t*>(xu), hidden, topk, static_cast<int>(S), shards);
  return static_cast<int>(cudaGetLastError());
}

int formhp_v100_exl3_gemv(const void* trellis, long long slot_words, long long off2_words, const void* ids, const void* g2l, int n_experts, const void* x,
                          void* y, const void* x2, void* y2, int k, int n, int bits, int codebook, int slots, void* stream) {
  const bool fused = x2 != nullptr;
  if (fused != (y2 != nullptr) || bad_width(k) || bad_width(n) || (k / 16) % kWarps != 0 || slots < 1 || (fused ? 2 : 1) * static_cast<long long>(slots) >
      kMaxGridY || n_experts < 1 || slot_words < 1) return static_cast<int>(cudaErrorInvalidValue);
  const dim3 grid(static_cast<unsigned>(n / 32), static_cast<unsigned>((fused ? 2 : 1) * slots));
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  if (codebook == kCbMul1)
    return launch_gemv<kCbMul1>(bits, grid, st, static_cast<const uint32_t*>(trellis), slot_words, off2_words, static_cast<const int32_t*>(ids),
                                static_cast<const int32_t*>(g2l), n_experts, static_cast<const uint16_t*>(x), static_cast<float*>(y), k, n, slots,
                                static_cast<const uint16_t*>(x2), static_cast<float*>(y2));
  if (codebook == kCbMcg)
    return launch_gemv<kCbMcg>(bits, grid, st, static_cast<const uint32_t*>(trellis), slot_words, off2_words, static_cast<const int32_t*>(ids),
                               static_cast<const int32_t*>(g2l), n_experts, static_cast<const uint16_t*>(x), static_cast<float*>(y), k, n, slots,
                               static_cast<const uint16_t*>(x2), static_cast<float*>(y2));
  return static_cast<int>(cudaErrorInvalidValue);
}

// the grouped gemv of a prefill piece: runs int32 [8 n_runs] (slot or -1), run_loc int32 [n_runs] (local expert or -1 = unused), grid.y = n_runs
// (twice for the fused gate + up launch)
int formhp_v100_exl3_gemv_runs(const void* trellis, long long slot_words, long long off2_words, const void* runs, const void* run_loc, const void* x,
                               void* y, const void* x2, void* y2, int k, int n, int bits, int codebook, int n_runs, void* stream) {
  const bool fused = x2 != nullptr;
  if (fused != (y2 != nullptr) || bad_width(k) || bad_width(n) || (k / 16) % kWarps != 0 || n_runs < 1 || (fused ? 2 : 1) * static_cast<long long>(n_runs) >
      kMaxGridY || slot_words < 1 || kWarps != 4) return static_cast<int>(cudaErrorInvalidValue);
  const dim3 grid(static_cast<unsigned>(n / 32), static_cast<unsigned>((fused ? 2 : 1) * n_runs));
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  if (codebook == kCbMul1)
    return launch_gemv_runs<kCbMul1>(bits, grid, st, static_cast<const uint32_t*>(trellis), slot_words, off2_words, static_cast<const int32_t*>(runs),
                                     static_cast<const int32_t*>(run_loc), static_cast<const uint16_t*>(x), static_cast<float*>(y), k, n, n_runs,
                                     static_cast<const uint16_t*>(x2), static_cast<float*>(y2));
  if (codebook == kCbMcg)
    return launch_gemv_runs<kCbMcg>(bits, grid, st, static_cast<const uint32_t*>(trellis), slot_words, off2_words, static_cast<const int32_t*>(runs),
                                    static_cast<const int32_t*>(run_loc), static_cast<const uint16_t*>(x), static_cast<float*>(y), k, n, n_runs,
                                    static_cast<const uint16_t*>(x2), static_cast<float*>(y2));
  return static_cast<int>(cudaErrorInvalidValue);
}

// the same over runs of 32 or 64 slots: runs int32 [run_rows n_runs], filled from the run's first entry on. x / x2 are read 16 bytes at a time.
int formhp_v100_exl3_gemv_fat(const void* trellis, long long slot_words, long long off2_words, const void* runs, const void* run_loc, const void* x, void* y, const void* x2, void* y2, int k, int n,
                              int bits, int codebook, int n_runs, int run_rows, void* stream) {
  const bool fused = x2 != nullptr;
  if (fused != (y2 != nullptr) || bad_width(k) || bad_width(n) || (k / 16) % kWarps != 0 || n_runs < 1 || (fused ? 2 : 1) * static_cast<long long>(n_runs) > kMaxGridY || slot_words < 1 ||
      kWarps != 4 || (run_rows != 32 && run_rows != 64) || (codebook != kCbMul1 && codebook != kCbMcg) || (reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(x2)) % 16 != 0)
    return static_cast<int>(cudaErrorInvalidValue);
  const dim3 grid(static_cast<unsigned>(n / 32), static_cast<unsigned>((fused ? 2 : 1) * n_runs));
  cudaStream_t st = static_cast<cudaStream_t>(stream);
#define FORMHP_X_FAT(CC, GG)                                                                                                                                                          \
  launch_gemv_fat<CC, GG>(bits, grid, st, static_cast<const uint32_t*>(trellis), slot_words, off2_words, static_cast<const int32_t*>(runs), static_cast<const int32_t*>(run_loc),      \
                          static_cast<const uint16_t*>(x), static_cast<float*>(y), k, n, n_runs, static_cast<const uint16_t*>(x2), static_cast<float*>(y2))
  if (run_rows == 64) return codebook == kCbMul1 ? FORMHP_X_FAT(kCbMul1, 8) : FORMHP_X_FAT(kCbMcg, 8);
  return codebook == kCbMul1 ? FORMHP_X_FAT(kCbMul1, 4) : FORMHP_X_FAT(kCbMcg, 4);
#undef FORMHP_X_FAT
}

int formhp_v100_exl3_mid(const void* yg, const void* yu, const void* ids, const void* g2l, int n_experts, const void* sv13, const void* su2, void* hm,
                         int inter, int slots, float clamp, void* stream) {
  if (bad_width(inter) || slots < 1 || slots > kMaxGridY || n_experts < 1 || !(clamp >= 0.f)) return static_cast<int>(cudaErrorInvalidValue);
  x_mid_kernel<<<dim3(chunks(inter), static_cast<unsigned>(slots)), kGlueWarps * 32, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(yg), static_cast<const float*>(yu), static_cast<const int32_t*>(ids), static_cast<const int32_t*>(g2l), n_experts,
      static_cast<const uint16_t*>(sv13), static_cast<const uint16_t*>(su2), static_cast<uint16_t*>(hm), inter, clamp);
  return static_cast<int>(cudaGetLastError());
}

int formhp_v100_exl3_mid1(const void* yu, const void* ids, const void* g2l, int n_experts, const void* sv13, const void* su2, void* hm, int inter,
                          int slots, float clamp, void* stream) {
  if (bad_width(inter) || slots < 1 || slots > kMaxGridY || n_experts < 1 || !(clamp > 0.f)) return static_cast<int>(cudaErrorInvalidValue);
  x_mid1_kernel<<<dim3(chunks(inter), static_cast<unsigned>(slots)), kGlueWarps * 32, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(yu), static_cast<const int32_t*>(ids), static_cast<const int32_t*>(g2l), n_experts, static_cast<const uint16_t*>(sv13),
      static_cast<const uint16_t*>(su2), static_cast<uint16_t*>(hm), inter, clamp);
  return static_cast<int>(cudaGetLastError());
}

int formhp_v100_exl3_post(const void* yd, const void* ids, const void* g2l, int n_experts, const void* topk_w, const void* sv2, void* out, int hidden,
                          int tokens, int topk, void* stream) {
  if (bad_width(hidden) || tokens < 1 || tokens > kMaxGridY || topk < 1 || n_experts < 1) return static_cast<int>(cudaErrorInvalidValue);
  x_post_kernel<<<dim3(chunks(hidden), static_cast<unsigned>(tokens)), kGlueWarps * 32, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(yd), static_cast<const int32_t*>(ids), static_cast<const int32_t*>(g2l), n_experts, static_cast<const float*>(topk_w),
      static_cast<const uint16_t*>(sv2), static_cast<float*>(out), hidden, topk);
  return static_cast<int>(cudaGetLastError());
}

// nemochonk-422b-1223: the zero-copy assist (formhp_v100_zc.py): this card's share of a window, then its rows out of mapped host RAM
int formhp_v100_exl3_zc_split(const void* cpu_slots, int n, int n_tab, int layer, int n_layers, int me, const void* ring, const void* round_dev,
                              const void* owner_tabs, int z, void* ids, void* item_row, void* meta, void* stream) {
  if (n < 1 || n > kZcLanes || z < 1 || layer < 0 || layer >= n_layers) return static_cast<int>(cudaErrorInvalidValue);
  x_zc_split_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const int32_t*>(cpu_slots), n, n_tab, layer, n_layers, me, static_cast<const long long*>(ring), static_cast<const long long*>(round_dev),
      static_cast<const signed char*>(owner_tabs), z, static_cast<int32_t*>(ids), static_cast<int32_t*>(item_row), static_cast<int32_t*>(meta));
  return static_cast<int>(cudaGetLastError());
}

int formhp_v100_exl3_zc_stage(const void* src, long long pitch, const long long* off, const long long* nb, const long long* dst, const void* item_row, int z,
                              void* stream) {
  XZcCopy c;
  c.src = static_cast<const char*>(src);
  c.pitch = pitch;
  int pieces = 0;
  for (int f = 0; f < 6; ++f) {
    c.off[f] = off[f];
    c.nb[f] = nb[f];
    c.dst[f] = reinterpret_cast<char*>(dst[f]);
    if (nb[f] <= 0 || nb[f] % 16 || (reinterpret_cast<unsigned long long>(c.src) + off[f]) % 16 || dst[f] % 16) return static_cast<int>(cudaErrorInvalidValue);
    pieces += static_cast<int>((nb[f] + kZcPiece - 1) / kZcPiece);
  }
  if (z < 1 || pitch % 16) return static_cast<int>(cudaErrorInvalidValue);
  x_zc_stage_kernel<<<dim3(pieces, z), 128, 0, static_cast<cudaStream_t>(stream)>>>(c, static_cast<const int32_t*>(item_row));
  return static_cast<int>(cudaGetLastError());
}

// the card's address of a page-locked, mapped host address (0 = the driver does not map it)
unsigned long long formhp_v100_exl3_devptr(void* host) {
  void* d = nullptr;
  if (cudaHostGetDevicePointer(&d, host, 0) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return reinterpret_cast<unsigned long long>(d);
}

}  // extern "C"
