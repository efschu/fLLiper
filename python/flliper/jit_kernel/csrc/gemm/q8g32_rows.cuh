// pd-v100 1223 (the drafter's OWN weights may be 8 bit with a fine scale, activations stay 16 bit): an INT8 weight with one FP16 scale per 32 values (GGUF Q8_0's scheme, codes [N, K]
// row-major, scales [N, K / 32]) x BF16 activation rows, on tensor cores.
//
// ADAPTED from Basalt v0.10.0 (a4cfc94) src/kernels/cuda/q8_mma.cu (MIT, Copyright (c) 2026 Jesus Gulfo), itself adapted from NInfer (Neroued and contributors), Apache-2.0: src/ops/linear/kernels/q8/
// q8_a16_mma.cuh, q8_a16_sliced_k_mma.cuh, q8_schedule.cuh. Mechanism (theirs, unchanged): a few tokens = a block owns 16 weight rows, its KW warps each a 64-wide slice of a K group of KW x 64; the codes
// widen to BF16 in registers (exact: |code| <= 128), the products add up in FP32 and take the group's FP16 scale there, the warps' partial sums meet once at the end through shared memory; two stages where they
// fit. Many tokens = tiles of weight rows x tokens, the codes staged and widened in shared memory. OURS: (0) the tiles too take the scale after the product, in FP32; (1) the output is BF16 rows (Basalt: FP32), one rounding at the store; (2) one matrix a
// launch, no segments; (3) no programmatic dependent launch (a replayed graph of ours has none); (4) any K that fills whole K groups (KW x 64), their tables ask K % 1024 -- this drafter has K = 2 560.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace q8g32 {

__device__ __forceinline__ int swizzle_xor_64(int row, int col) { return col ^ ((row & 7) << 3); }
__device__ __forceinline__ unsigned smem_addr(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async_cg(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(dst)), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }
__device__ __forceinline__ void ldmatrix_x4(unsigned& a, unsigned& b, unsigned& c, unsigned& d, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                 : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x2(unsigned& a, unsigned& b, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a), "=r"(b) : "r"(addr));
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}


template <int BlockRows, int BlockTokens, int BlockK, int WarpRows, int WarpTokens, int ActivationStages, int MinBlocksPerSm>
struct Schedule {
    static constexpr int kBlockRows = BlockRows, kBlockTokens = BlockTokens, kBlockK = BlockK;
    static constexpr int kWarpRows = WarpRows, kWarpTokens = WarpTokens;
    static constexpr int kActivationStages = ActivationStages, kStages = 2, kMinBlocksPerSm = MinBlocksPerSm;
    static constexpr int kWarpGridRows = BlockRows / WarpRows, kWarpGridTokens = BlockTokens / WarpTokens;
    static constexpr int kThreads = kWarpGridRows * kWarpGridTokens * 32;
    static constexpr int kMmaRows = WarpRows / 16, kMmaTokens = WarpTokens / 8, kMmaKSteps = BlockK / 16;
    static constexpr int kScaleCacheBytes = 16;
    static constexpr int kSharedBytes =
        BlockRows * BlockK * 3 + ActivationStages * BlockTokens * BlockK * 2 + BlockRows * kScaleCacheBytes;
    static_assert(BlockRows % WarpRows == 0 && BlockTokens % WarpTokens == 0);
    static_assert(WarpRows % 16 == 0 && WarpTokens % 8 == 0);
    static_assert(BlockK == 64 || BlockK == 128);
    static_assert(kThreads <= 1024 && kSharedBytes <= 99 * 1024);
};

template <class Cfg>
__global__ __launch_bounds__(Cfg::kThreads, Cfg::kMinBlocksPerSm) void tile_kernel(
    const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ y, int m, int k, int n, int64_t ld_x, int64_t ld_y) {
    constexpr int BM = Cfg::kBlockRows, BN = Cfg::kBlockTokens, BK = Cfg::kBlockK;
    constexpr int WM = Cfg::kWarpRows, WN = Cfg::kWarpTokens;
    constexpr int MT = Cfg::kMmaRows, NT = Cfg::kMmaTokens, KSUB = Cfg::kMmaKSteps;

    struct OperandStorage {
        alignas(16) __nv_bfloat16 weights[BM * BK];
        alignas(16) __nv_bfloat16 activations[Cfg::kActivationStages][BN * BK];
        alignas(16) uint8_t codes[BM * BK];
        alignas(16) uint8_t scales[BM * Cfg::kScaleCacheBytes];
    };
    extern __shared__ __align__(16) unsigned char scratch[];
    auto& shared = *reinterpret_cast<OperandStorage*>(scratch);
    auto& As = shared.weights;
    auto& Bs = shared.activations;
    auto& Cr = shared.codes;
    auto& Sr = shared.scales;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp / Cfg::kWarpGridTokens;
    const int wn = warp % Cfg::kWarpGridTokens;
    const int gid = lane >> 2;
    const int lid = lane & 3;

    const int m0 = (int) blockIdx.x * BM;
    const int n0 = (int) blockIdx.y * BN;
    const int kg = k / 32;

    float acc[MT][NT][4];
#pragma unroll
    for (int mi = 0; mi < MT; ++mi)
#pragma unroll
        for (int ni = 0; ni < NT; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    const int a_mat = lane >> 3;
    const int a_rin = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_rin = lane & 7;
    const int b_koff = ((lane >> 3) & 1) << 3;

    auto stage_x = [&](int stage, int kt) {
        const int k0 = kt * BK;
#pragma unroll 1
        for (int item = tid; item < BN * (BK / 8); item += Cfg::kThreads) {
            const int nl = item / (BK / 8);
            const int k8 = item - nl * (BK / 8);
            const int nn = n0 + nl;
            cp_async_cg(&Bs[stage][nl * BK + swizzle_xor_64(nl, k8 * 8)], &x[(int64_t) (nn < n ? nn : 0) * ld_x + k0 + k8 * 8],
                        nn < n ? 16 : 0);
        }
    };

    auto stage_w = [&](int kt) {
        constexpr int GROUPS = BK / 32;
        constexpr int SCALE_CACHE_TILES = 8 / GROUPS;
        const int g0 = kt * GROUPS;
#pragma unroll 1
        for (int item = tid; item < BM * (BK / 16); item += Cfg::kThreads) {
            const int row = item / (BK / 16);
            const int chunk = item - row * (BK / 16);
            const int grow = m0 + row;
            const bool valid = grow < m;
            cp_async_cg(&Cr[row * BK + chunk * 16], &codes[((int64_t) (valid ? grow : 0) * kg + g0) * 32 + chunk * 16],
                        valid ? 16 : 0);
        }
        if ((kt % SCALE_CACHE_TILES) == 0) {
            for (int row = tid; row < BM; row += Cfg::kThreads) {
                const int grow = m0 + row;
                const bool valid = grow < m;
                cp_async_cg(&Sr[row * Cfg::kScaleCacheBytes], &scales[((int64_t) (valid ? grow : 0) * kg + g0) * 2],
                            valid ? 16 : 0);
            }
        }
    };

    // OURS (card check 23.12.): the codes widen to BF16 as they are -- exact -- and the group's scale meets the group's FP32 sum, as in the sliced kernel; Basalt widens code x scale to BF16 here, one
    // rounding of 8 bits a weight. A thread's own output rows' scales go to registers in the same phase: the next tile's loads write over the staged ones.
    float sc[MT][2][BK / 32];
    auto widen_w = [&](int kt) {
        constexpr int GROUPS = BK / 32;
        constexpr int SCALE_CACHE_TILES = 8 / GROUPS;
        constexpr int kChunksPerRow = BK / 8;
        const int scale_tile_offset = (kt % SCALE_CACHE_TILES) * GROUPS * 2;
        for (int item = tid; item < BM * kChunksPerRow; item += Cfg::kThreads) {
            const int row = item / kChunksPerRow;
            const int chunk = item - row * kChunksPerRow;
            const int col = chunk * 8;
            const uint2 packed = *reinterpret_cast<const uint2*>(&Cr[row * BK + col]);
            union alignas(16) {
                uint4 raw;
                __nv_bfloat162 pair[4];
            } decoded;
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const unsigned word = (pair < 2 ? packed.x : packed.y) >> ((pair & 1) * 16);
                decoded.pair[pair] = __floats2bfloat162_rn((float) (int8_t) (word & 0xffu), (float) (int8_t) ((word >> 8) & 0xffu));
            }
            *reinterpret_cast<uint4*>(&As[row * BK + swizzle_xor_64(row, col)]) = decoded.raw;
        }
#pragma unroll
        for (int mi = 0; mi < MT; ++mi)
#pragma unroll
            for (int half = 0; half < 2; ++half)
#pragma unroll
                for (int gg = 0; gg < GROUPS; ++gg)
                    sc[mi][half][gg] = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(
                        &Sr[(wm * WM + mi * 16 + gid + half * 8) * Cfg::kScaleCacheBytes + scale_tile_offset + gg * 2])));
    };

    const int nkt = k / BK;
    stage_w(0);
    stage_x(0, 0);
    cp_commit();

#pragma unroll 1
    for (int kt = 0; kt < nkt; ++kt) {
        const int stage = kt % Cfg::kStages;
        cp_wait_all();
        __syncthreads();
        widen_w(kt);
        __syncthreads();

        const int next = kt + 1;
        if (next < nkt) {
            if constexpr (Cfg::kActivationStages == Cfg::kStages) stage_x(next % Cfg::kStages, next);
            stage_w(next);
            cp_commit();
        }

        unsigned af[2][MT][4];
        unsigned bf[2][NT][2];
        auto load_fragments = [&](int slot, int ks) {
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                const int ar = wm * WM + mi * 16 + a_rowoff;
                const int ac = ks * 16 + a_coloff;
                ldmatrix_x4(af[slot][mi][0], af[slot][mi][1], af[slot][mi][2], af[slot][mi][3],
                            smem_addr(&As[ar * BK + swizzle_xor_64(ar, ac)]));
            }
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                const int br = wn * WN + ni * 8 + b_rin;
                const int bc = ks * 16 + b_koff;
                ldmatrix_x2(bf[slot][ni][0], bf[slot][ni][1],
                            smem_addr(&Bs[Cfg::kActivationStages == 1 ? 0 : stage][br * BK + swizzle_xor_64(br, bc)]));
            }
        };

        load_fragments(0, 0);
#pragma unroll
        for (int gg = 0; gg < KSUB / 2; ++gg) {   // the 32 columns one scale belongs to = two K steps
            float sum[MT][NT][4];
#pragma unroll
            for (int mi = 0; mi < MT; ++mi)
#pragma unroll
                for (int ni = 0; ni < NT; ++ni) sum[mi][ni][0] = sum[mi][ni][1] = sum[mi][ni][2] = sum[mi][ni][3] = 0.0f;
#pragma unroll
            for (int ki = 0; ki < 2; ++ki) {
                const int ks = 2 * gg + ki, slot = ks & 1;
                if (ks + 1 < KSUB) load_fragments(slot ^ 1, ks + 1);
#pragma unroll
                for (int mi = 0; mi < MT; ++mi)
#pragma unroll
                    for (int ni = 0; ni < NT; ++ni) mma_bf16(sum[mi][ni], af[slot][mi], bf[slot][ni][0], bf[slot][ni][1]);
            }
#pragma unroll
            for (int mi = 0; mi < MT; ++mi)
#pragma unroll
                for (int ni = 0; ni < NT; ++ni) {
                    acc[mi][ni][0] = fmaf(sum[mi][ni][0], sc[mi][0][gg], acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(sum[mi][ni][1], sc[mi][0][gg], acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(sum[mi][ni][2], sc[mi][1][gg], acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(sum[mi][ni][3], sc[mi][1][gg], acc[mi][ni][3]);
                }
        }

        if constexpr (Cfg::kActivationStages == 1) {
            if (next < nkt) {
                __syncthreads();
                stage_x(0, next);
                cp_commit();
            }
        }
    }

    const auto store = [&](int row, int token, float value) {
        if (row < m && token < n) y[(int64_t) token * ld_y + row] = __float2bfloat16(value);
    };
#pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
        const int r0 = m0 + wm * WM + mi * 16 + gid;
#pragma unroll
        for (int ni = 0; ni < NT; ++ni) {
            const int c0 = n0 + wn * WN + ni * 8 + 2 * lid;
            const float* a = acc[mi][ni];
            store(r0, c0, a[0]);
            store(r0, c0 + 1, a[1]);
            store(r0 + 8, c0, a[2]);
            store(r0 + 8, c0 + 1, a[3]);
        }
    }
}

template <int Cap, int KW, int MinBlocks, bool SharedScales>
struct Sliced {
    static constexpr int kCap = Cap, kKWarps = KW, kThreads = KW * 32, kWarpK = 64, kBlockK = KW * 64, kRows = 16;
    static constexpr int kRowsPerLoaderWarp = KW > kRows ? 1 : kRows / KW;
    static constexpr int kScaleBytesPerRow = kBlockK / 16;
    static constexpr int kStageBytes = kRows * kBlockK + KW * Cap * kWarpK * 2 + kRows * kScaleBytesPerRow;
    static constexpr int kStages = 2 * kStageBytes <= 99 * 1024 ? 2 : 1;
};

template <class S>
struct SlicedStorage {
    union alignas(16) {
        struct {
            uint8_t codes[S::kStages][S::kRows][S::kBlockK];
            __nv_bfloat16 activations[S::kStages][S::kKWarps][S::kCap * S::kWarpK];
            uint8_t scales[S::kStages][S::kRows][S::kScaleBytesPerRow];
        } staging;
        float partial[S::kKWarps * (S::kCap / 8) * 32 * 4];
    };
};

__device__ __forceinline__ void cp_async_ca16(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(dst)), "l"(src), "r"(bytes));
}
__device__ __forceinline__ unsigned i8x2_bf16x2(unsigned w) {
    const __nv_bfloat162 p = __floats2bfloat162_rn((float) (int8_t) (w & 0xffu), (float) (int8_t) ((w >> 8) & 0xffu));
    return *reinterpret_cast<const unsigned*>(&p);
}

template <class S, bool SharedScales>
__global__ __launch_bounds__(S::kThreads) void sliced_kernel(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ scales, __nv_bfloat16* __restrict__ y, int k, int n, int64_t ld_x, int64_t ld_y) {
    constexpr int kTileK = S::kWarpK, kWarps = S::kKWarps, kRowsPerCta = S::kRows, kGroupK = S::kBlockK, kTileCols = S::kCap;
    constexpr int kNt = kTileCols / 8;
    const int cta_row0 = (int) blockIdx.x * kRowsPerCta;
    const int column_offset = (int) blockIdx.y * kTileCols;
    const int live_columns = min(kTileCols, n - column_offset);
    const int kGroups = k / kGroupK;

    extern __shared__ __align__(16) unsigned char sliced_smem[];
    auto& shared = *reinterpret_cast<SlicedStorage<S>*>(sliced_smem);
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, lid = lane & 3;

    const auto stage_x = [&](int slot, int group_k0) {
        auto& b_shared = shared.staging.activations;
        const int items = kTileCols * (kTileK / 8);
        for (int item = lane; item < items; item += 32) {
            const int col = item / (kTileK / 8);
            const int k8 = item - col * (kTileK / 8);
            const int kk = group_k0 + warp * kTileK + k8 * 8;
            const int src_col = col < live_columns ? col : 0;
            cp_async_ca16(&b_shared[slot][warp][col * kTileK + swizzle_xor_64(col, k8 * 8)],
                          &x[(int64_t) (column_offset + src_col) * ld_x + kk], col < live_columns ? 16 : 0);
        }
    };
    const auto stage_codes = [&](int slot, int group_k0) {
        constexpr int loader_warps = kWarps > kRowsPerCta ? kWarps / kRowsPerCta : 1;
#pragma unroll
        for (int row_item = 0; row_item < S::kRowsPerLoaderWarp; ++row_item) {
            const int row = (warp / loader_warps) * S::kRowsPerLoaderWarp + row_item;
            for (int chunk = lane + (warp % loader_warps) * 32; chunk < kGroupK / 16; chunk += loader_warps * 32)
                cp_async_cg(&shared.staging.codes[slot][row][(chunk ^ (row & 7)) * 16],
                            codes + (int64_t) (cta_row0 + row) * k + group_k0 + chunk * 16, 16);
        }
        if constexpr (SharedScales) {
            constexpr int chunk_bytes = S::kScaleBytesPerRow >= 16 ? 16 : 8;
            constexpr int chunks = S::kScaleBytesPerRow / chunk_bytes;
            for (int item = tid; item < kRowsPerCta * chunks; item += kWarps * 32) {
                const int row = item / chunks, chunk = item % chunks;
                const int group = group_k0 / 32 + chunk * (chunk_bytes / 2);
                const uint8_t* src = scales + (int64_t) (cta_row0 + row) * (k / 16) + group * 2;
                uint8_t* dst = &shared.staging.scales[slot][row][chunk * chunk_bytes];
                if constexpr (chunk_bytes == 16)
                    cp_async_cg(dst, src, 16);
                else
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_addr(dst)), "l"(src));
            }
        }
    };

    const int b_rin = lane & 7, b_koff = ((lane >> 3) & 1) << 3, warp_koff = warp * kTileK;
    float acc[kNt][4];
#pragma unroll
    for (int ni = 0; ni < kNt; ++ni) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;
    stage_codes(0, 0);
    stage_x(0, 0);
    cp_commit();
#pragma unroll 1
    for (int group_index = 0; group_index < kGroups; ++group_index) {
        const int group_k0 = group_index * kGroupK;
        const int slot = S::kStages == 2 ? group_index & 1 : 0;
        if (S::kStages == 2 && group_index + 1 < kGroups) {   // the next group into the other slot, then this one's wait
            stage_codes(slot ^ 1, group_k0 + kGroupK);
            stage_x(slot ^ 1, group_k0 + kGroupK);
            cp_commit();
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            cp_wait_all();
        }
        __syncthreads();
        unsigned lane_scale_pair = 0;
        if (lid < 2) {
            if constexpr (SharedScales)
                lane_scale_pair = *reinterpret_cast<const unsigned*>(&shared.staging.scales[slot][gid + lid * 8][warp_koff / 16]);
            else
                lane_scale_pair = __ldg(reinterpret_cast<const unsigned*>(scales + (int64_t) (cta_row0 + gid + lid * 8) * (k / 16) +
                                                                         (group_k0 + warp_koff) / 16));
        }
        const unsigned top_scale_pair = __shfl_sync(0xffffffffu, lane_scale_pair, lane & ~3);
        const unsigned bot_scale_pair = __shfl_sync(0xffffffffu, lane_scale_pair, (lane & ~3) + 1);
#pragma unroll
        for (int group = 0; group < 2; ++group) {
            float group_acc[kNt][4];
#pragma unroll
            for (int ni = 0; ni < kNt; ++ni) group_acc[ni][0] = group_acc[ni][1] = group_acc[ni][2] = group_acc[ni][3] = 0.0f;
#pragma unroll
            for (int ki = 0; ki < 2; ++ki) {
                const int ks = group * 2 + ki;
                const int code_col = ks * 16 + lid * 2;
                const auto load_code_pair = [&](int code_row, int col) {
                    const int chunk = (warp_koff + col) >> 4;
                    const int offset = (chunk ^ (code_row & 7)) * 16 + (col & 15);
                    return (unsigned) *reinterpret_cast<const unsigned short*>(&shared.staging.codes[slot][code_row][offset]);
                };
                const unsigned af[4] = {i8x2_bf16x2(load_code_pair(gid, code_col)), i8x2_bf16x2(load_code_pair(gid + 8, code_col)),
                                        i8x2_bf16x2(load_code_pair(gid, code_col + 8)),
                                        i8x2_bf16x2(load_code_pair(gid + 8, code_col + 8))};
#pragma unroll
                for (int ni = 0; ni < kNt; ++ni) {
                    unsigned bf0, bf1;
                    const int br = ni * 8 + b_rin;
                    ldmatrix_x2(bf0, bf1, smem_addr(&shared.staging.activations[slot][warp][br * kTileK + swizzle_xor_64(br, ks * 16 + b_koff)]));
                    mma_bf16(group_acc[ni], af, bf0, bf1);
                }
            }
            const float top_scale = __half2float(__ushort_as_half((unsigned short) (group == 0 ? top_scale_pair & 0xffffu : top_scale_pair >> 16)));
            const float bot_scale = __half2float(__ushort_as_half((unsigned short) (group == 0 ? bot_scale_pair & 0xffffu : bot_scale_pair >> 16)));
#pragma unroll
            for (int ni = 0; ni < kNt; ++ni) {
                acc[ni][0] = fmaf(group_acc[ni][0], top_scale, acc[ni][0]);
                acc[ni][1] = fmaf(group_acc[ni][1], top_scale, acc[ni][1]);
                acc[ni][2] = fmaf(group_acc[ni][2], bot_scale, acc[ni][2]);
                acc[ni][3] = fmaf(group_acc[ni][3], bot_scale, acc[ni][3]);
            }
        }
        __syncthreads();   // the slot is free for the group after next
        if (S::kStages == 1 && group_index + 1 < kGroups) {
            stage_codes(0, group_k0 + kGroupK);
            stage_x(0, group_k0 + kGroupK);
            cp_commit();
        }
    }
    __syncthreads();
    float* partial = shared.partial;
    if ((warp & 1) != 0) {
#pragma unroll
        for (int ni = 0; ni < kNt; ++ni)
            *reinterpret_cast<float4*>(partial + ((warp * kNt + ni) * 32 + lane) * 4) = make_float4(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3]);
    }
    __syncthreads();
    if ((warp & 1) == 0) {
#pragma unroll
        for (int ni = 0; ni < kNt; ++ni) {
            const float4 partner = *reinterpret_cast<const float4*>(partial + (((warp + 1) * kNt + ni) * 32 + lane) * 4);
            acc[ni][0] += partner.x;
            acc[ni][1] += partner.y;
            acc[ni][2] += partner.z;
            acc[ni][3] += partner.w;
            if (warp != 0)
                *reinterpret_cast<float4*>(partial + ((warp * kNt + ni) * 32 + lane) * 4) = make_float4(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3]);
        }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int ni = 0; ni < kNt; ++ni) {
            float4 sum = make_float4(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3]);
#pragma unroll
            for (int split = 2; split < kWarps; split += 2) {
                const float4 v = *reinterpret_cast<const float4*>(partial + ((split * kNt + ni) * 32 + lane) * 4);
                sum.x += v.x;
                sum.y += v.y;
                sum.z += v.z;
                sum.w += v.w;
            }
            const int col0 = ni * 8 + 2 * lid;
            const int r0 = cta_row0 + gid;
            if (col0 < live_columns) {
                y[(int64_t) (column_offset + col0) * ld_y + r0] = __float2bfloat16(sum.x);
                y[(int64_t) (column_offset + col0) * ld_y + r0 + 8] = __float2bfloat16(sum.z);
            }
            if (col0 + 1 < live_columns) {
                y[(int64_t) (column_offset + col0 + 1) * ld_y + r0] = __float2bfloat16(sum.y);
                y[(int64_t) (column_offset + col0 + 1) * ld_y + r0 + 8] = __float2bfloat16(sum.w);
            }
        }
    }
}

}  // namespace q8g32

// the variants that are built: SLICED(tokens a block, K warps, scales staged), TILES(weight rows, tokens, K, warp rows, warp tokens, activation stages, min blocks a SM) -- NInfer's tables for its drafter's
// shapes on the RTX 5090 (Basalt q8_mma.cu split_small / swiglu_small / add_small / fc_small, split / swiglu / R64x32T64K128A1) for up to 64 tokens
#define Q8G32_SLICED_VARIANTS                                                                                                                                                             \
  Q8S(8, 4, true) Q8S(8, 8, false) Q8S(8, 8, true) Q8S(8, 16, true) Q8S(16, 4, true) Q8S(16, 8, true) Q8S(16, 16, true) Q8S(24, 8, true) Q8S(32, 4, true) Q8S(32, 8, true) Q8S(40, 4, true) Q8S(48, 4, true) Q8S(64, 4, true)
#define Q8G32_TILE_VARIANTS Q8T(32, 64, 64, 32, 16, 2, 3) Q8T(64, 64, 64, 64, 16, 2, 2) Q8T(64, 128, 64, 64, 16, 2, 2) Q8T(64, 64, 128, 32, 16, 1, 2)

namespace {

uint8_t* q8g32_at(tvm::ffi::TensorView t) { return static_cast<uint8_t*>(t.data_ptr()) + t.byte_offset(); }

template <class K>
void q8g32_smem(K kernel, int bytes) {
  using namespace host;
  RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
}

/// y [T, N] BF16 = x [T, K] BF16 x W^T, W [N, K] = codes x scales (int8 codes, one FP16 scale per 32 of a row). mode 0 = sliced (a, b, c) = (tokens a block, K warps, scales staged), mode 1 = tiles
/// (a, b, c) = (weight rows, tokens, K of a tile). Rows aligned to 16 bytes; N a multiple of 16; K of whole groups.
void q8g32_rows(tvm::ffi::TensorView codes, tvm::ffi::TensorView scales, tvm::ffi::TensorView x, tvm::ffi::TensorView y, int64_t mode, int64_t a, int64_t b, int64_t c) {
  using namespace host;
  const int64_t n = codes.size(0), k = codes.size(1), t = x.size(0);
  RuntimeCheck(codes.device().device_type == kDLCUDA && codes.ndim() == 2 && codes.dtype().bits == 8 && codes.is_contiguous(), "codes: int8 CUDA [N, K], contiguous");
  RuntimeCheck(k % 32 == 0 && n % 16 == 0 && scales.ndim() == 2 && scales.dtype().bits == 16 && scales.is_contiguous() && scales.size(0) == n && scales.size(1) == k / 32, "scales: FP16 [N, K / 32], contiguous");
  RuntimeCheck(x.dtype().code == kDLBfloat && x.dtype().bits == 16 && x.ndim() == 2 && x.size(1) == k && x.stride(1) == 1 && t >= 1, "x: BF16 [T, K], unit column stride");
  RuntimeCheck(y.dtype().code == kDLBfloat && y.dtype().bits == 16 && y.ndim() == 2 && y.size(0) == t && y.size(1) == n && y.stride(1) == 1, "y: BF16 [T, N], unit column stride");
  RuntimeCheck(((reinterpret_cast<uintptr_t>(q8g32_at(codes)) | reinterpret_cast<uintptr_t>(q8g32_at(scales)) | reinterpret_cast<uintptr_t>(q8g32_at(x)) | (uintptr_t) (2 * x.stride(0))) & 15) == 0,
               "codes, scales, x: rows aligned to 16 bytes");
  const cudaStream_t st = LaunchKernel::resolve_device(y.device());
  const auto* xp = reinterpret_cast<const __nv_bfloat16*>(q8g32_at(x));
  auto* yp = reinterpret_cast<__nv_bfloat16*>(q8g32_at(y));
#define Q8S(CAP, KW, SH)                                                                                                                                    \
  if (mode == 0 && a == CAP && b == KW && (c != 0) == SH) {                                                                                                 \
    using S = q8g32::Sliced<CAP, KW, 1, SH>;                                                                                                                \
    RuntimeCheck(k % S::kBlockK == 0, "q8g32 sliced: K does not fill whole K groups of this variant");                                                      \
    constexpr int smem = (int) sizeof(q8g32::SlicedStorage<S>);                                                                                             \
    q8g32_smem(q8g32::sliced_kernel<S, SH>, smem);                                                                                                          \
    q8g32::sliced_kernel<S, SH><<<dim3((unsigned) (n / 16), (unsigned) ((t + CAP - 1) / CAP)), dim3(S::kThreads), smem, st>>>(                              \
        xp, q8g32_at(codes), q8g32_at(scales), yp, (int) k, (int) t, (int64_t) x.stride(0), (int64_t) y.stride(0));                                         \
    RuntimeDeviceCheck(cudaGetLastError());                                                                                                                 \
    return;                                                                                                                                                 \
  }
  Q8G32_SLICED_VARIANTS
#undef Q8S
#define Q8T(BR, BT, BK, WR, WT, AS, MB)                                                                                                                     \
  if (mode == 1 && a == BR && b == BT && c == BK) {                                                                                                         \
    using C = q8g32::Schedule<BR, BT, BK, WR, WT, AS, MB>;                                                                                                  \
    RuntimeCheck(k % 256 == 0, "q8g32 tiles: K a multiple of 256");                                                                                         \
    q8g32_smem(q8g32::tile_kernel<C>, C::kSharedBytes);                                                                                                     \
    q8g32::tile_kernel<C><<<dim3((unsigned) ((n + BR - 1) / BR), (unsigned) ((t + BT - 1) / BT)), dim3(C::kThreads), C::kSharedBytes, st>>>(                 \
        xp, q8g32_at(codes), q8g32_at(scales), yp, (int) n, (int) k, (int) t, (int64_t) x.stride(0), (int64_t) y.stride(0));                                \
    RuntimeDeviceCheck(cudaGetLastError());                                                                                                                 \
    return;                                                                                                                                                 \
  }
  Q8G32_TILE_VARIANTS
#undef Q8T
  RuntimeCheck(false, "q8g32_rows: this variant is not built");
}

}  // namespace
