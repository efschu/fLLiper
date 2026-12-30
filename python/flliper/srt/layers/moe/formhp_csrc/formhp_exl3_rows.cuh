// SPDX-License-Identifier: MIT
//
// formhp_exl3_rows.cuh -- products of 6 to 12 rows with packed EXL3 matrices (five or six bits a weight, codebook mul1), as fast as the card reads the matrix (models/deepseek_v41_exl3_rows.py).
//
// FROM ExLlamaV3 1.7.5 (https://github.com/turboderp-org/exllamav3, MIT License, Copyright (c) 2025 Turboderp; licenses/exllamav3-MIT.txt), exllamav3_ext/quant/exl3_gemv_fp32.cu: ``exl3_mgemm_fp32_kernel_m`` with all it is
// made of (make_lane_const, ext8_fast, mul1_w_fp32, had128_reg, mul1_tile_step_m, gemv_pair_accum_m, stage_input_had_m, store_had128_out, pick_ksplit_chunks, pick_ksplit_wave), and cp_async, cp_async_fence, cp_async_wait,
// FSHF_IMM and BFE16_IMM of exllamav3_ext/ptx.cuh. Its kernel takes four rows at the most, because each of a block's four warps writes one of them.
//
// CHANGED here: the warps write their rows in turns of four, so there may be more; the parts of the sums are fetched for all rows together, a slice at a time, not a row at a time; the matrices, their vectors and the answers'
// places are named in the launch's own arguments, up to eight, instead of in tables on the card; the workspace is the caller's, so that two of these launches with a workspace each may run side by side; a build for the host.
//
// A block has 128 columns of the answer and a slice of the matrix' rows: it turns its part of the input by the Hadamard matrix into shared memory, streams the matrix through a ring of four tiles a warp, and adds up in fp32. The
// last block that is through with 128 columns adds the slices up, turns them back and writes them.
#pragma once
#include <cstddef>
#include <cstdint>

namespace formhp_exl3_rows {

constexpr int kThreads = 128, kRing = 4, kMats = 8;             // four warps; tiles a warp has under way; matrices of a launch
constexpr int kColumns = 4096;                                  // counters a workspace has: 128 columns of a launch each
constexpr int kSliceCap = 64, kSlicePref = 16, kSplits = 32;    // parts of 128 input values of a slice, at the most and rather, both for one row; slices at the most
constexpr float kScale = 0.088388347648f;                       // 128^-0.5
// codebook mul1: value = kInv (byte sum of state * kMul - 510) + kRest
constexpr uint32_t kMul = 0x83DCD12Du, kMagic = 0x4B000000u;
constexpr float kMagicF = 8389118.0f, kInv = 0.00676727294921875f, kRest = -0.0018157958984375f;

struct Rows {
    const uint16_t* B[kMats];  // [k / 16][n / 16][16 bits]
    const uint16_t* suh[kMats];  // fp16 [k]
    const uint16_t* svh[kMats];  // fp16 [n]
    void* C[kMats];            // [M][ld] fp32 or fp16
    const uint16_t* A;         // fp16 [M][k], or [mats][M][k]
    int32_t* counters;         // [columns / 128], zeros between two launches
    float* partials;           // [room]
    int32_t n[kMats], ld[kMats];
    int64_t room;              // floats
    int32_t mats, M, k, widest, bits, apart, fp32, split;      // apart: every matrix has rows of its own; split: slices, 0 = chosen by the launch
};

__device__ __forceinline__ float state_value(uint32_t w) { return __uint_as_float(byte_sum(w * kMul, kMagic)) - kMagicF; }

__device__ __forceinline__ float add_warp(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Hadamard matrix of 128, scaled: four values a lane
__device__ __forceinline__ void had128(float (&v)[4], int lane) {
    const float s0 = v[0] + v[1], d0 = v[0] - v[1], s1 = v[2] + v[3], d1 = v[2] - v[3];
    v[0] = s0 + s1;
    v[1] = d0 + d1;
    v[2] = s0 - s1;
    v[3] = d0 - d1;
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float o = __shfl_xor_sync(0xffffffffu, v[i], mask);
            v[i] = (lane & mask) ? o - v[i] : v[i] + o;
        }
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= kScale;
}

struct Window {
    int i0, i1, i2, sh;
};
// where a lane's eight states of a tile stand
template <int bits>
__device__ __forceinline__ Window window_of(int lane) {
    Window c;
    constexpr int kWords = 8 * bits;
    c.i2 = ((8 * bits * lane + 264 * bits - 1) >> 5) - kWords;  // (the last bit's word; the stream goes round once)
    c.i1 = c.i2 - 1;
    c.i0 = c.i1 ? c.i1 - 1 : kWords - 1;
    c.sh = bits == 5 ? (24 - (lane << 3)) & 31 : (lane & 1) ? 0 : 16;
    return c;
}
template <int bits>
__device__ __forceinline__ void states(const uint32_t* p, const Window& c, uint32_t (&w)[8]) {
    const uint32_t u0 = p[c.i0], u1 = p[c.i1], u2 = p[c.i2];
    const uint32_t lo = __funnelshift_r(u2, u1, c.sh), mid = __funnelshift_r(u1, u0, c.sh);
    uint32_t m;
    if constexpr (bits == 5) {
        FRX_SHF(m, lo, mid, 20);
        w[7] = lo & 0xffffu;
        FRX_BFE16(w[6], lo, 5);
        FRX_BFE16(w[5], lo, 10);
        FRX_BFE16(w[4], lo, 15);
        w[3] = m & 0xffffu;
        FRX_BFE16(w[2], m, 5);
        FRX_BFE16(w[1], m, 10);
        FRX_BFE16(w[0], m, 15);
    } else {
        FRX_SHF(m, lo, mid, 18);
        w[7] = lo & 0xffffu;
        FRX_BFE16(w[6], lo, 6);
        FRX_BFE16(w[5], lo, 12);
        w[4] = m & 0xffffu;
        FRX_BFE16(w[3], m, 6);
        FRX_BFE16(w[2], m, 12);
        FRX_BFE16(w[1], mid, 4);
        FRX_BFE16(w[0], mid, 10);
    }
}

template <int bits, int M>
__device__ __forceinline__ void tile(const uint32_t* p, const Window& c, const float2 (&a)[M], const float2 (&b)[M], float (&s0)[M], float (&s1)[M]) {
    uint32_t w[8];
    states<bits>(p, c, w);
    float f[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) f[i] = state_value(w[i]);
#pragma unroll
    for (int m = 0; m < M; ++m) {
        s0[m] = fmaf(b[m].y, f[3], fmaf(b[m].x, f[2], fmaf(a[m].y, f[1], fmaf(a[m].x, f[0], s0[m]))));
        s1[m] = fmaf(b[m].y, f[7], fmaf(b[m].x, f[6], fmaf(a[m].y, f[5], fmaf(a[m].x, f[4], s1[m]))));
    }
}

__device__ __forceinline__ void halves(const uint16_t* p, float (&v)[4]) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    v[0] = half_value((uint16_t) (u.x & 0xffffu));
    v[1] = half_value((uint16_t) (u.x >> 16));
    v[2] = half_value((uint16_t) (u.y & 0xffffu));
    v[3] = half_value((uint16_t) (u.y >> 16));
}

// Grid slices x (matrices x widest / 128); shared memory: M x (a slice's input) floats, then kRing tile pairs a warp.
template <int bits, int M, bool fp32>
__global__ void __launch_bounds__(kThreads) rows(Rows a) {
    constexpr int kTile = 8 * bits, kPair = 2 * kTile;          // words
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int per = a.widest >> 7, columns = a.mats * per, parts = a.k >> 7;
    const int slice = (int) blockIdx.x / columns, g = (int) blockIdx.x % columns, mat = g / per, nb = g % per, n = a.n[mat];
    if (nb >= (n >> 7)) return;
    const int c0 = parts * slice / a.split, mine = parts * (slice + 1) / a.split - c0, most = (parts + a.split - 1) / a.split, stride = most * 128;
    uint32_t* smem = FRX_SMEM;
    float* in = reinterpret_cast<float*>(smem);                 // [M][stride]
    uint32_t* ring = smem + M * stride;

    // the input, turned
    float total[M];
#pragma unroll
    for (int m = 0; m < M; ++m) total[m] = 0.0f;
    {
        const uint16_t* A = a.A + (a.apart ? (size_t) mat * M * a.k : 0);
        for (int ch = warp; ch < mine; ch += 4) {
            const int base = (c0 + ch) * 128 + lane * 4;
            float s[4];
            halves(a.suh[mat] + base, s);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                float v[4];
                halves(A + (size_t) m * a.k + base, v);
#pragma unroll
                for (int i = 0; i < 4; ++i) v[i] *= s[i];
                had128(v, lane);
                total[m] += v[0] + v[1] + v[2] + v[3];
                reinterpret_cast<float4*>(in + m * stride + ch * 128)[lane] = make_float4(v[0], v[1], v[2], v[3]);
            }
        }
        float* sums = reinterpret_cast<float*>(ring);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            total[m] = add_warp(total[m]);
            if (lane == 0) sums[m * 4 + warp] = total[m];
        }
        __syncthreads();
#pragma unroll
        for (int m = 0; m < M; ++m) total[m] = kRest * (sums[m * 4] + sums[m * 4 + 1] + sums[m * 4 + 2] + sums[m * 4 + 3]);
        __syncthreads();
    }

    // the matrix, a pair of tiles a warp and step
    const size_t step = (size_t) (n >> 4) * kTile;
    const uint32_t* from = reinterpret_cast<const uint32_t*>(a.B[mat]) + (size_t) (c0 * 8) * step + (size_t) (nb * 4 + warp) * kPair;
    uint32_t* mring = ring + warp * (kRing * kPair);
    const Window win = window_of<bits>(lane);
    const int tiles = mine * 8, at = 2 * (lane & 3);
    float s0[M], s1[M], s2[M], s3[M];
#pragma unroll
    for (int m = 0; m < M; ++m) s0[m] = s1[m] = s2[m] = s3[m] = 0.0f;
#pragma unroll
    for (int r = 0; r < kRing - 1; ++r) {
        if (r < tiles && lane < kPair / 4) copy_ahead(mring + r * kPair + lane * 4, from + (size_t) r * step + lane * 4);
        copies_end();
    }
    for (int r = 0; r < tiles; ++r) {
        copies_wait<kRing - 2>();
        __syncwarp();
        const int next = r + kRing - 1;
        if (next < tiles && lane < kPair / 4) copy_ahead(mring + (next % kRing) * kPair + lane * 4, from + (size_t) next * step + lane * 4);
        copies_end();
        float2 x[M], y[M];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float* row = in + m * stride + r * 16 + at;
            x[m] = *reinterpret_cast<const float2*>(row);
            y[m] = *reinterpret_cast<const float2*>(row + 8);
        }
        const uint32_t* p = mring + (r % kRing) * kPair;
        tile<bits, M>(p, win, x, y, s0, s1);
        tile<bits, M>(p + kTile, win, x, y, s2, s3);
    }
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int o = 1; o < 4; o <<= 1) {
            s0[m] += __shfl_xor_sync(0xffffffffu, s0[m], o);
            s1[m] += __shfl_xor_sync(0xffffffffu, s1[m], o);
            s2[m] += __shfl_xor_sync(0xffffffffu, s2[m], o);
            s3[m] += __shfl_xor_sync(0xffffffffu, s3[m], o);
        }

    // [M][128] sums where the input stood
    __syncthreads();
    if (a.split == 1) {
        if ((lane & 3) == 0) {
            const int c = warp * 32 + (lane >> 2);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                in[m * 128 + c] = fmaf(kInv, s0[m], total[m]);
                in[m * 128 + c + 8] = fmaf(kInv, s1[m], total[m]);
                in[m * 128 + c + 16] = fmaf(kInv, s2[m], total[m]);
                in[m * 128 + c + 24] = fmaf(kInv, s3[m], total[m]);
            }
        }
        __syncthreads();
    } else {
        const size_t all = (size_t) columns * 128;
        if ((lane & 3) == 0) {
            const int c = warp * 32 + (lane >> 2);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                float* p = a.partials + ((size_t) slice * M + m) * all + g * 128 + c;
                p[0] = fmaf(kInv, s0[m], total[m]);
                p[8] = fmaf(kInv, s1[m], total[m]);
                p[16] = fmaf(kInv, s2[m], total[m]);
                p[24] = fmaf(kInv, s3[m], total[m]);
            }
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) smem[0] = atomicAdd(a.counters + g, 1) == a.split - 1 ? 1u : 0u;
        __syncthreads();
        const bool last = smem[0] != 0u;
        __syncthreads();
        if (!last) return;
        float s[M];
#pragma unroll
        for (int m = 0; m < M; ++m) s[m] = 0.0f;
        for (int sl = 0; sl < a.split; ++sl) {
            float v[M];
#pragma unroll
            for (int m = 0; m < M; ++m) v[m] = __ldcg(a.partials + ((size_t) sl * M + m) * all + g * 128 + tid);
#pragma unroll
            for (int m = 0; m < M; ++m) s[m] += v[m];
        }
#pragma unroll
        for (int m = 0; m < M; ++m) in[m * 128 + tid] = s[m];
        if (tid == 0) a.counters[g] = 0;
        __syncthreads();
    }

    // turned back and written, a row a warp
    float s[4];
    halves(a.svh[mat] + nb * 128 + lane * 4, s);
    for (int m = warp; m < M; m += 4) {
        const float4 u = reinterpret_cast<const float4*>(in + m * 128)[lane];
        float v[4] = {u.x, u.y, u.z, u.w};
        had128(v, lane);
        const size_t to = (size_t) m * a.ld[mat] + nb * 128 + lane * 4;
        if constexpr (fp32) {
            *reinterpret_cast<float4*>(static_cast<float*>(a.C[mat]) + to) = make_float4(v[0] * s[0], v[1] * s[1], v[2] * s[2], v[3] * s[3]);
        } else {
            *reinterpret_cast<uint2*>(static_cast<uint16_t*>(a.C[mat]) + to) =
                make_uint2((uint32_t) half_bits(v[0] * s[0]) | ((uint32_t) half_bits(v[1] * s[1]) << 16), (uint32_t) half_bits(v[2] * s[2]) | ((uint32_t) half_bits(v[3] * s[3]) << 16));
        }
    }
}

// ---- the launch's side
inline int up(int a, int b) { return (a + b - 1) / b; }
inline size_t shared_bytes(int most, int bits, int M) { return ((size_t) M * most * 128 + 4 * kRing * (2 * 8 * bits)) * 4; }

inline bool refuses(const Rows* a) {
    if (!a || a->mats < 1 || a->mats > kMats || (a->bits != 5 && a->bits != 6) || a->k < 128 || a->k % 128 || a->widest < 128 || a->widest % 128 || a->mats * (int64_t) (a->widest >> 7) > kColumns || !a->A || !a->counters || !a->partials || ((uintptr_t) a->A & 7)) return true;
    for (int i = 0; i < a->mats; ++i)
        if (!a->B[i] || !a->suh[i] || !a->svh[i] || !a->C[i] || a->n[i] < 128 || a->n[i] % 128 || a->n[i] > a->widest || a->ld[i] < a->n[i] || ((uintptr_t) a->B[i] & 15) || (((uintptr_t) a->suh[i] | (uintptr_t) a->svh[i]) & 7)
            || ((uintptr_t) a->C[i] & 15) || a->ld[i] % 8) return true;
    return false;
}
// slices the shared memory and the workspace allow: {least, most}, least > most = none
inline void bounds(const Rows* a, int& least, int& most) {
    const int parts = a->k / 128;
    const int64_t room = a->room / ((int64_t) a->M * a->mats * a->widest);
    least = up(parts, kSliceCap / a->M < 1 ? 1 : kSliceCap / a->M);
    most = parts < kSplits ? parts : kSplits;
    if (room < most) most = least == 1 && room < 1 ? 1 : (int) room;                        // (one slice needs no room)
}
// ``seats(parts of a slice)`` = blocks that run at once on the card. ExLlamaV3's choice: enough blocks for three an SM, in one wave if it can be had.
template <typename F>
inline int choose(const Rows* a, int sms, F&& seats) {
    const int parts = a->k / 128, nb = a->mats * (a->widest / 128), rather = kSlicePref / a->M < 1 ? 1 : kSlicePref / a->M;
    int least, most;
    bounds(a, least, most);
    if (most < least) return 0;
    auto even = [&](int s) { return up(parts, up(parts, s)); };                             // (the fewest slices with as many parts at the most)
    auto within = [&](int s) { return s < least ? least : s > most ? most : s; };
    const int first = nb >= 3 * sms && least == 1 ? 1 : within(even(within(up(3 * sms, nb))));
    const int cap = seats(up(parts, first)) * sms;
    if (nb * first <= cap) {
        if (up(parts, first) > rather) {
            const int more = within(even(within(up(parts, rather))));
            if (more > first && nb * more <= seats(up(parts, more)) * sms) return more;
        }
        return first;
    }
    auto worth = [&](int s, int c, int& waves) {
        waves = up(nb * s, c);
        return (float) (nb * s) / (float) (waves * c) * ((float) parts / (float) (s * up(parts, s)));
    };
    int best = first, waves;
    float score = worth(first, cap, waves);
    const int high = most < (first * 3 > up(parts, rather) ? first * 3 : up(parts, rather)) ? most : (first * 3 > up(parts, rather) ? first * 3 : up(parts, rather));
    for (int c = first + 1, last = first; c <= high; ++c) {
        const int s = even(c);
        if (s <= last || s > most) continue;
        last = s;
        int w;
        const float v = worth(s, seats(up(parts, s)) * sms, w);
        if ((w == 1 && waves > 1) || ((w == 1) == (waves == 1) && v > score + 0.05f)) best = s, waves = w, score = v;
    }
    return best;
}

}  // namespace formhp_exl3_rows
