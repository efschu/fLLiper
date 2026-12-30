// SPDX-License-Identifier: MIT
//
// A DeepSeek-V4.1 prompt's attention: every token's 64 heads over its window of raw rows and its picked compressed rows, one launch.
//
// FROM BASALT v0.10.0, src/models/deepseek41/kernels/prefill_attn.cu ``mqa_tc_fused_kernel`` with mqa_tc_helpers.cuh and the row format of cache_rows.cuh:
// two blocks a token (32 heads, 16 warps), the tile of 32 rows read once into shared memory as K and V, the products on the tensor cores, the softmax a lane a
// row against a running maximum, the sums in registers. Its licence:
//
//   MIT License
//   Copyright (c) 2023-2026 The ggml authors
//
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal
//   in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
//   of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
//
//   The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
//   FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
//   IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
//
// OURS: the queries come in fp16 as the packed product writes them and are turned here by the angles the caller has; the window lies in one piece (no ring); row
// numbers and limits are int64; the sums are rounded to e4m3 (a power of two a 32 values) in the registers and stored fp16, output group by output group; and the
// products may add up in fp32 (kAcc = 32). Basalt's add up in fp16 (kAcc = 16), 32 values at a time, on a tensor core twice as fast on these cards.
//
// The body compiles with g++ over formhp_host_sim.h too (formhp_ds41_attn_sim.cpp): the CPU tests run it as it stands.
#pragma once
#include <cstddef>
#include <cstdint>

namespace formhp_ds41 {

constexpr int kHeads = 64, kDim = 512, kTurn = 64;   // heads, their width, how many of its last values turn
constexpr int kM = 32;                               // heads of a block
constexpr int kN = 32;                               // rows of a tile
constexpr int kThreads = 512;                        // 16 warps, four a sub-core
constexpr int kLd = kDim + 8, kPLd = kN + 8;         // rows of shared memory, in halves: no two of an ldmatrix in one bank
constexpr int kRowBytes = kDim / 2 + kDim / 16;      // a compressed row: e2m1 codes, the even value in the low nibble, then an e4m3 scale a 16 values
constexpr size_t kSmem = (size_t) (kM * kLd + kN * kLd + kM * kPLd) * 2 + (2 * (size_t) kM * kN + 2 * kM) * sizeof(float) + kN * sizeof(int);

struct Args {
    const void* q;             // fp16 [T][64][512], not turned
    const float* c;            // [T][32] cos and
    const float* s;            // [T][32] sin of the token's angles
    const void* near;          // fp16 [n][512] raw rows
    const void* table;         // compressed rows, kRowBytes each
    const int64_t* pick;       // [T][own] rows of it, < 0 = none
    const int64_t* seen;       // [T] a row from here on = none
    const float* sink;         // [64]
    void* out;                 // fp16 [64 / G][T][G][512]
    int64_t first;             // token t's own raw row is first + t
    int32_t T, own, window, G; // tokens, picks a token, how many raw rows a token sees at the most, heads of an output group
    float scale;
    int32_t acc;               // 32 or 16: what the products add up in
};

__device__ __forceinline__ __half2 half2_of(uint32_t b) { return *reinterpret_cast<const __half2*>(&b); }
__device__ __forceinline__ uint32_t bits_of(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }

// 2^ceil(log2(x)) of a positive normal x (Basalt cache_rows.cuh pow2_ceil)
__device__ __forceinline__ int pow2_ceil_exp(float x) {
    const uint32_t b = __float_as_uint(x);
    return (int) (b >> 23) + ((b & 0x7fffffu) != 0u ? 1 : 0);
}
__device__ __forceinline__ float pow2(int e) { return __uint_as_float((uint32_t) e << 23); }   // 2^(e - 127)

// the nearest e4m3 value of v, |v| <= 448, ties to even
__device__ __forceinline__ float e4m3(float v) {
    const int e = (int) ((__float_as_uint(v) >> 23) & 0xffu);
    const int g = (e > 121 ? e : 121) - 3;           // the step's exponent: three bits behind the leading one, 2^-9 at the least
    return rintf(v * pow2(254 - g)) * pow2(g);
}

// a scale byte (e4m3, never NaN here) as an fp16 pair: its bits are fp16's own with another bias
__device__ __forceinline__ __half2 scale_of(uint32_t b) {
    const uint32_t h = ((b & 127u) << 7) | ((b & 128u) << 8);
    return __hmul2(half2_of(h | (h << 16)), __float2half2_rn(256.0f));
}

// eight e2m1 codes times their scale (Basalt mqa_tc_helpers.cuh fp4x8_to_h8): a code is an fp16's sign, last exponent bits and first mantissa bit, 2^14 too small
__device__ __forceinline__ uint4 codes8(uint32_t codes, __half2 scale) {
    const uint32_t lo = codes & 0x0f0f0f0fu, hi = (codes >> 4) & 0x0f0f0f0fu;
    const uint32_t l = ((lo & 0x07070707u) << 1) | ((lo & 0x08080808u) << 4);
    const uint32_t h = ((hi & 0x07070707u) << 1) | ((hi & 0x08080808u) << 4);
    const uint32_t a = __byte_perm(l, h, 0x5140), b = __byte_perm(l, h, 0x7362);
    const __half2 up = __float2half2_rn(16384.0f);
    uint32_t v[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) v[p] = bits_of(__hmul2(__hmul2(half2_of(__byte_perm(p < 2 ? a : b, 0u, (p & 1) ? 0x3424 : 0x1404)), up), scale));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

#ifndef FORMHP_DS41_HELPERS_ONLY                      // (formhp_ds41_attn_sm70.cuh has a launch of its own and shares what stands above)
template <int kAcc>
__global__ void __launch_bounds__(kThreads, 1) attend(Args a) {
    FORMHP_DS41_SMEM(smraw, kSmem);
    // Fp16 sums of 32 products stay far from fp16's end when the queries go in 32 times smaller; an exact step, taken back in the scale
    constexpr float kDown = kAcc == 16 ? 0.03125f : 1.0f;
    uint16_t* qh = reinterpret_cast<uint16_t*>(smraw);        // [32][520] the queries
    uint16_t* ks = qh + kM * kLd;                             // [32][520] the tile's rows, K and V
    uint16_t* ph = ks + kN * kLd;                             // [32][40]  their weights
    float* sp = reinterpret_cast<float*>(ph + kM * kPLd);     // [2][32][32] the scores by halves of the width
    float* alpha_s = sp + 2 * kM * kN;
    float* l_s = alpha_s + kM;
    int* row_ok = reinterpret_cast<int*>(l_s + kM);

    const int tid = (int) threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int h0 = (int) blockIdx.x * kM, t = (int) blockIdx.y;
    const int id = lane >> 3, r8 = lane & 7;
    const int rg = w & 1;                                     // 16 heads of the 32
    const int kh = (w >> 1) & 1;                              // half of the width (scores)
    const int cp = w >> 2;                                    // 8 rows of the 32 (scores)
    const int dq = w >> 1;                                    // 64 values of the width (sums)
    const int row = tid >> 4, l16 = tid & 15;                 // loading: 16 threads a row, 32 values each
    const float unit = a.scale / kDown;

    {   // the queries: eight values a step, the last 64 of a head turned
        const uint4* src = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(a.q) + ((size_t) t * kHeads + h0) * kDim);
        const float *cs = a.c + (size_t) t * (kTurn / 2), *sn = a.s + (size_t) t * (kTurn / 2);
#pragma unroll
        for (int i = tid; i < kM * (kDim / 8); i += kThreads) {
            const uint4 v = src[i];
            const int h = i >> 6, e8 = i & 63;
            uint32_t b[4] = {v.x, v.y, v.z, v.w};
            const bool turned = e8 >= (kDim - kTurn) / 8;
            if (turned || kDown != 1.0f) {
                const int k = turned ? (e8 - (kDim - kTurn) / 8) * 4 : 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 x = __half22float2(half2_of(b[j]));
                    const float co = turned ? cs[k + j] : 1.0f, si = turned ? sn[k + j] : 0.0f;
                    b[j] = bits_of(__floats2half2_rn((x.x * co - x.y * si) * kDown, (x.x * si + x.y * co) * kDown));
                }
            }
            *reinterpret_cast<uint4*>(qh + h * kLd + e8 * 8) = make_uint4(b[0], b[1], b[2], b[3]);
        }
    }

    float m[2] = {a.sink[h0 + w * 2], a.sink[h0 + w * 2 + 1]}, l[2] = {1.0f, 1.0f};      // (the head's sink: a weight with no row)
    if (tid < kM) l_s[tid] = 1.0f;
    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    // the tile that stands in ks / row_ok into the running softmax and the sums
    auto tile = [&]() {
        {   // S = Q K^T, half of the width a warp
            float cf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int kb = (kh * 16 + kk * 2) * 16;
                uint32_t b[4], a0[4], a1[4];
                ldsm4(b, ks + (cp * 8 + r8) * kLd + kb + id * 8);
                ldsm4(a0, qh + (rg * 16 + (id & 1) * 8 + r8) * kLd + kb + (id >> 1) * 8);
                ldsm4(a1, qh + (rg * 16 + (id & 1) * 8 + r8) * kLd + kb + 16 + (id >> 1) * 8);
                if constexpr (kAcc == 32) {
                    mma32(cf, a0, b[0], b[1]);
                    mma32(cf, a1, b[2], b[3]);
                } else {
                    uint32_t ch[2] = {0u, 0u};
                    mma16(ch, a0, b[0], b[1]);
                    mma16(ch, a1, b[2], b[3]);
                    const float2 f0 = __half22float2(half2_of(ch[0])), f1 = __half22float2(half2_of(ch[1]));
                    cf[0] += f0.x; cf[1] += f0.y; cf[2] += f1.x; cf[3] += f1.y;
                }
            }
            const int r = rg * 16 + (lane >> 2), col = cp * 8 + (lane & 3) * 2;
            sp[(kh * kM + r) * kN + col] = cf[0];
            sp[(kh * kM + r) * kN + col + 1] = cf[1];
            sp[(kh * kM + r + 8) * kN + col] = cf[2];
            sp[(kh * kM + r + 8) * kN + col + 1] = cf[3];
        }
        __syncthreads();
        const bool ok = row_ok[lane] != 0;                    // the softmax: two heads a warp, a row a lane
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int h = w * 2 + hh;
            const float sc = ok ? (sp[h * kN + lane] + sp[(kM + h) * kN + lane]) * unit : -INFINITY;
            float mx = sc;
#pragma unroll
            for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float nm = fmaxf(m[hh], mx), keep = __expf(m[hh] - nm), p = ok ? __expf(sc - nm) : 0.0f;
            float sum = p;
#pragma unroll
            for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            l[hh] = l[hh] * keep + sum;
            m[hh] = nm;
            ph[h * kPLd + lane] = __half_as_ushort(__float2half_rn(p));
            if (lane == 0) {
                alpha_s[h] = keep;
                l_s[h] = l[hh];
            }
        }
        __syncthreads();
        {   // O = O alpha + P V, 64 of the width a warp
            const float k0 = alpha_s[rg * 16 + (lane >> 2)], k1 = alpha_s[rg * 16 + (lane >> 2) + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j][0] *= k0; acc[j][1] *= k0;
                acc[j][2] *= k1; acc[j][3] *= k1;
            }
            uint32_t d[8][2];
            if constexpr (kAcc == 16) {
#pragma unroll
                for (int j = 0; j < 8; ++j) d[j][0] = d[j][1] = 0u;
            }
#pragma unroll
            for (int s2 = 0; s2 < 2; ++s2) {
                uint32_t p4[4];
                ldsm4(p4, ph + (rg * 16 + (id & 1) * 8 + r8) * kPLd + s2 * 16 + (id >> 1) * 8);
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    uint32_t b[4];
                    ldsm4t(b, ks + (s2 * 16 + (id & 1) * 8 + r8) * kLd + dq * 64 + jj * 16 + (id >> 1) * 8);
                    if constexpr (kAcc == 32) {
                        mma32(acc[2 * jj], p4, b[0], b[1]);
                        mma32(acc[2 * jj + 1], p4, b[2], b[3]);
                    } else {
                        mma16(d[2 * jj], p4, b[0], b[1]);
                        mma16(d[2 * jj + 1], p4, b[2], b[3]);
                    }
                }
            }
            if constexpr (kAcc == 16) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float2 f0 = __half22float2(half2_of(d[j][0])), f1 = __half22float2(half2_of(d[j][1]));
                    acc[j][0] += f0.x; acc[j][1] += f0.y;
                    acc[j][2] += f1.x; acc[j][3] += f1.y;
                }
            }
        }
    };
    const uint4 none = make_uint4(0u, 0u, 0u, 0u);
    uint4* dst = reinterpret_cast<uint4*>(ks + row * kLd + l16 * 32);          // (520 halves a row: every fourth of eight values stands on 16 bytes, and so does a row)

    const int64_t last = a.first + t, begin = last + 1 > a.window ? last + 1 - a.window : 0;
    const int wn = (int) (last + 1 - begin);
    for (int j0 = 0; j0 < wn; j0 += kN) {                                      // the raw rows
        __syncthreads();
        const int j = j0 + row;
        const bool ok = j < wn;
        if (l16 == 0) row_ok[row] = ok ? 1 : 0;
        const uint4* src = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(a.near) + (size_t) (begin + (ok ? j : 0)) * kDim) + l16 * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[i] = ok ? src[i] : none;
        __syncthreads();
        tile();
    }
    if (a.own > 0) {                                                           // the picked rows
        const int64_t* pick = a.pick + (size_t) t * a.own;
        const int64_t seen = a.seen[t];
        const uint8_t* table = static_cast<const uint8_t*>(a.table);
        for (int j0 = 0; j0 < a.own; j0 += kN) {
            const int j = j0 + row;
            const int64_t r = j < a.own ? pick[j] : -1;
            const bool ok = r >= 0 && r < seen;
            if (!__syncthreads_or(ok ? 1 : 0)) continue;
            if (l16 == 0) row_ok[row] = ok ? 1 : 0;
            if (ok) {
                const uint8_t* at = table + (size_t) r * kRowBytes;
                const uint4 v = reinterpret_cast<const uint4*>(at)[l16];
                const uint32_t s2 = reinterpret_cast<const uint16_t*>(at + kDim / 2)[l16];
                const __half2 s0 = scale_of(s2 & 0xffu), s1 = scale_of(s2 >> 8);
                dst[0] = codes8(v.x, s0);
                dst[1] = codes8(v.y, s0);
                dst[2] = codes8(v.z, s1);
                dst[3] = codes8(v.w, s1);
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) dst[i] = none;
            }
            __syncthreads();
            tile();
        }
    }
    __syncthreads();

    // the sums over the weights, turned back, rounded to e4m3 under a power of two a 32 values (four lanes hold a head's 32), stored
    const int r = rg * 16 + (lane >> 2);
    const float over[2] = {1.0f / l_s[r], 1.0f / l_s[r + 8]};
    const float *cs = a.c + (size_t) t * (kTurn / 2), *sn = a.s + (size_t) t * (kTurn / 2);
    uint16_t* out = static_cast<uint16_t*>(a.out);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int h = h0 + r + half * 8;
        uint16_t* to = out + ((size_t) (h / a.G) * a.T + t) * ((size_t) a.G * kDim) + (size_t) (h % a.G) * kDim;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            float x[4][2], most = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float x0 = acc[g * 4 + j][half * 2] * over[half], x1 = acc[g * 4 + j][half * 2 + 1] * over[half];
                if (dq == (kDim - kTurn) / 64) {
                    const int k = (g * 4 + j) * 4 + (lane & 3);
                    const float co = cs[k], si = sn[k], y0 = x0 * co + x1 * si;
                    x1 = x1 * co - x0 * si;
                    x0 = y0;
                }
                x[j][0] = x0;
                x[j][1] = x1;
                most = fmaxf(most, fmaxf(fabsf(x0), fabsf(x1)));
            }
            most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, 1));
            most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, 2));
            const int e = pow2_ceil_exp(fmaxf(most, 1e-4f) / 448.0f);
            const float up = pow2(e), down = pow2(254 - e);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float y0 = e4m3(fminf(fmaxf(x[j][0] * down, -448.0f), 448.0f)) * up, y1 = e4m3(fminf(fmaxf(x[j][1] * down, -448.0f), 448.0f)) * up;
                *reinterpret_cast<uint32_t*>(to + dq * 64 + (g * 4 + j) * 8 + (lane & 3) * 2) = bits_of(__floats2half2_rn(y0, y1));
            }
        }
    }
}

#endif  // FORMHP_DS41_HELPERS_ONLY

}  // namespace formhp_ds41
