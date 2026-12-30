// SPDX-License-Identifier: MIT
//
// A DeepSeek-V4.1 prompt's attention for the Tesla V100 (sm_70): formhp_ds41_attn.cuh's launch (from Basalt v0.10.0, MIT: the licence stands there), with the products laid out for the one
// tensor-core instruction that card has. Two blocks a token (32 heads, 16 warps, one block an SM); a tile of 32 rows is unpacked once into shared memory and read as K and V; the softmax a lane a row against a
// running maximum; the sums in registers; the queries turned here, the sums turned back and rounded to e4m3 here.
//
// WHAT IS OTHER THAN THERE. sm_70 has no ldmatrix and no mma.m16n8k16 (PTX ISA, Target ISA Notes), so a lane fetches the fragments itself, 16 bytes a load, and mma.m8n8k4 makes FOUR products of 8 x 8 x 4 at
// once, one for each quarter q of the warp (lanes 4 q .. 4 q + 3 and those + 16; "Matrix Fragments for mma.m8n8k4"). With r = lane % 4 + (lane >= 16 ? 4 : 0):
//   A .row = row r, 4 values;  B .col = column r, 4 values;  B .row = row lane % 4, the 4 values of columns 0..3 or, from lane 16 on, 4..7;
//   C = row lane % 2 + (i & 2) + (lane >= 16 ? 4 : 0), column (i & 1) + (lane & 2) + (i & 4).
//   * Scores: a warp takes 8 heads and a quarter of the width, its quarters 32 values each: a lane's piece of Q is 32 values and stays in registers for the whole block. The four quarters' sums are added on the
//     way out, each quarter keeping the rows of its own number (24 shuffles), so 4 partial tables stand in shared memory, not 16.
//   * Sums: a warp takes 32 values of the width, its quarters 8 heads each. A lane's P is a head's row (4 loads a tile), its V 16 neighbouring values of a row: columns 0..3 of the four n-blocks are the lower 16
//     of the warp's 32 values, columns 4..7 the upper 16.
//   * The next tile's picked rows are fetched while this one is computed (Volta: some 500 cycles from memory, a tile's products are 2 000).
#pragma once
#define FORMHP_DS41_HELPERS_ONLY 1
#include "formhp_ds41_attn.cuh"

namespace formhp_ds41 {

constexpr int kParts = 4;                                 // partial tables of the scores
constexpr size_t kSmemV = (size_t) (kN * kLd + kM * kPLd) * 2 + ((size_t) kParts * kM * kN + 2 * kM) * sizeof(float) + kN * sizeof(int);
static_assert(kSmemV <= 96 * 1024, "a V100's shared memory");

struct RawRow {
    uint4 v;                   // 32 values of a row, 4 bits each
    uint32_t s;                // their two scales
    int ok;
};

__global__ void __launch_bounds__(kThreads, 1) attend_sm70(Args a) {
    FORMHP_DS41_SMEM(smraw, kSmemV);
    uint16_t* ks = reinterpret_cast<uint16_t*>(smraw);        // [32][520] the tile's rows, K and V
    uint16_t* ph = ks + kN * kLd;                             // [32][40]  their weights
    float* sp = reinterpret_cast<float*>(ph + kM * kPLd);     // [4][32][32] the scores by quarters of the width
    float* alpha_s = sp + kParts * kM * kN;
    float* l_s = alpha_s + kM;
    int* row_ok = reinterpret_cast<int*>(l_s + kM);

    const int tid = (int) threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int h0 = (int) blockIdx.x * kM, t = (int) blockIdx.y;
    const int q = (lane >> 2) & 3, up = lane >> 4, r8 = (lane & 3) + up * 4;
    const int hb = w & 3, part = w >> 2;                      // scores: 8 heads, a quarter of the width
    const int row = tid >> 4, l16 = tid & 15;                 // loading: 16 threads a row, 32 values each
    const int c0 = lane & 2, r0 = (lane & 1) + up * 4;        // where a lane's sums stand in their 8 x 8
    const int sdim = part * 128 + q * 32;                     // this lane's 32 values of the width (scores)
    const int vdim = w * 32 + up * 16;                        // ... its 16 values of a row (sums)

    uint32_t qr[16];                                          // the lane's head, its 32 values, the last 64 of a head turned
    {
        const uint4* src = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(a.q) + ((size_t) t * kHeads + h0 + hb * 8 + r8) * kDim + sdim);
        const float *cs = a.c + (size_t) t * (kTurn / 2), *sn = a.s + (size_t) t * (kTurn / 2);
        const bool turned = sdim >= kDim - kTurn;
        const int k = turned ? (sdim - (kDim - kTurn)) / 2 : 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4 v = src[i];
            qr[4 * i] = v.x; qr[4 * i + 1] = v.y; qr[4 * i + 2] = v.z; qr[4 * i + 3] = v.w;
        }
        if (turned) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float2 x = __half22float2(half2_of(qr[j]));
                const float co = cs[k + j], si = sn[k + j];
                qr[j] = bits_of(__floats2half2_rn(x.x * co - x.y * si, x.x * si + x.y * co));
            }
        }
    }

    float m[2] = {a.sink[h0 + w * 2], a.sink[h0 + w * 2 + 1]}, l[2] = {1.0f, 1.0f};      // (the head's sink: a weight with no row)
    if (tid < kM) l_s[tid] = 1.0f;
    float acc[4][8];                                          // 8 heads a quarter x the warp's 32 values, by n-blocks
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[n][i] = 0.0f;

    // the tile that stands in ks / row_ok into the running softmax and the sums
    auto tile = [&]() {
        {   // S = Q K^T
            float cf[4][8];
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
                for (int i = 0; i < 8; ++i) cf[kb][i] = 0.0f;
                const uint4* at = reinterpret_cast<const uint4*>(ks + (kb * 8 + r8) * kLd + sdim);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint4 b = at[j];
                    mma884_rc(cf[kb], qr[4 * j], qr[4 * j + 1], b.x, b.y);
                    mma884_rc(cf[kb], qr[4 * j + 2], qr[4 * j + 3], b.z, b.w);
                }
            }
            // the quarters' sums added up, quarter q left with rows 8 q ..: first with the quarter two further on (it takes the other half of the rows), then with the neighbour
            const int hi = q >> 1, lo = q & 1;
            float two[2][8], one[8];
#pragma unroll
            for (int x = 0; x < 2; ++x)
#pragma unroll
                for (int i = 0; i < 8; ++i) two[x][i] = (hi ? cf[2 + x][i] : cf[x][i]) + __shfl_xor_sync(0xffffffffu, hi ? cf[x][i] : cf[2 + x][i], 8);
#pragma unroll
            for (int i = 0; i < 8; ++i) one[i] = (lo ? two[1][i] : two[0][i]) + __shfl_xor_sync(0xffffffffu, lo ? two[0][i] : two[1][i], 4);
            float* to = sp + (size_t) (part * kM + hb * 8) * kN + q * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) to[(r0 + (i & 2)) * kN + c0 + (i & 1) + (i & 4)] = one[i];
        }
        __syncthreads();
        const bool ok = row_ok[lane] != 0;                    // the softmax: two heads a warp, a row a lane
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int h = w * 2 + hh, e = h * kN + lane;
            const float sc = ok ? ((sp[e] + sp[kM * kN + e]) + (sp[2 * kM * kN + e] + sp[3 * kM * kN + e])) * a.scale : -INFINITY;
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
        {   // O = O alpha + P V
            const float k0 = alpha_s[q * 8 + r0], k1 = alpha_s[q * 8 + r0 + 2];
#pragma unroll
            for (int n = 0; n < 4; ++n)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[n][i] *= (i & 2) ? k1 : k0;
            const uint4* pr = reinterpret_cast<const uint4*>(ph + (q * 8 + r8) * kPLd);
#pragma unroll
            for (int mm = 0; mm < 4; ++mm) {
                const uint4 p = pr[mm];
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const uint4* at = reinterpret_cast<const uint4*>(ks + (mm * 8 + s * 4 + (lane & 3)) * kLd + vdim);
                    const uint4 v0 = at[0], v1 = at[1];
                    const uint32_t a0 = s ? p.z : p.x, a1 = s ? p.w : p.y;
                    mma884_rr(acc[0], a0, a1, v0.x, v0.y);
                    mma884_rr(acc[1], a0, a1, v0.z, v0.w);
                    mma884_rr(acc[2], a0, a1, v1.x, v1.y);
                    mma884_rr(acc[3], a0, a1, v1.z, v1.w);
                }
            }
        }
    };
    const uint4 none = make_uint4(0u, 0u, 0u, 0u);
    uint4* dst = reinterpret_cast<uint4*>(ks + row * kLd + l16 * 32);          // (520 halves a row: every eight values and every row stand on 16 bytes)

    const int64_t last = a.first + t, begin = last + 1 > a.window ? last + 1 - a.window : 0;
    const int wn = (int) (last + 1 - begin);
    for (int j0 = 0; j0 < wn; j0 += kN) {                                      // the raw rows
        const int j = j0 + row;
        const bool ok = j < wn;
        const uint4* src = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(a.near) + (size_t) (begin + (ok ? j : 0)) * kDim) + l16 * 4;
        uint4 v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = ok ? src[i] : none;
        __syncthreads();
        if (l16 == 0) row_ok[row] = ok ? 1 : 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[i] = v[i];
        __syncthreads();
        tile();
    }
    if (a.own > 0) {                                                           // the picked rows
        const int64_t* pick = a.pick + (size_t) t * a.own;
        const int64_t seen = a.seen[t];
        const uint8_t* table = static_cast<const uint8_t*>(a.table);
        auto fetch = [&](int j0) {
            const int j = j0 + row;
            const int64_t r = j < a.own ? pick[j] : -1;
            RawRow x = {none, 0u, r >= 0 && r < seen ? 1 : 0};
            if (x.ok) {
                const uint8_t* at = table + (size_t) r * kRowBytes;
                x.v = reinterpret_cast<const uint4*>(at)[l16];
                x.s = reinterpret_cast<const uint16_t*>(at + kDim / 2)[l16];
            }
            return x;
        };
        RawRow x = fetch(0);
        for (int j0 = 0; j0 < a.own; j0 += kN) {
            const RawRow now = x;
            if (j0 + kN < a.own) x = fetch(j0 + kN);
            if (!__syncthreads_or(now.ok)) continue;
            if (l16 == 0) row_ok[row] = now.ok;
            if (now.ok) {
                const __half2 s0 = scale_of(now.s & 0xffu), s1 = scale_of(now.s >> 8);
                dst[0] = codes8(now.v.x, s0);
                dst[1] = codes8(now.v.y, s0);
                dst[2] = codes8(now.v.z, s1);
                dst[3] = codes8(now.v.w, s1);
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) dst[i] = none;
            }
            __syncthreads();
            tile();
        }
    }
    __syncthreads();

    // the sums over the weights, turned back, rounded to e4m3 under a power of two a 32 values (this lane and the one two further on hold a head's 32), stored
    const float *cs = a.c + (size_t) t * (kTurn / 2), *sn = a.s + (size_t) t * (kTurn / 2);
    uint16_t* out = static_cast<uint16_t*>(a.out);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = q * 8 + r0 + half * 2, h = h0 + r;
        const float over = 1.0f / l_s[r];
        uint16_t* to = out + ((size_t) (h / a.G) * a.T + t) * ((size_t) a.G * kDim) + (size_t) (h % a.G) * kDim + w * 32;
        float x[8][2], most = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {                                          // j: the n-block and which side of its columns
            const int n = j >> 1, i = (j & 1) * 4 + half * 2;
            float x0 = acc[n][i] * over, x1 = acc[n][i + 1] * over;
            if (w >= (kDim - kTurn) / 32) {
                const int k = ((w * 32 - (kDim - kTurn)) + (j & 1) * 16 + n * 4 + c0) / 2;
                const float co = cs[k], si = sn[k], y0 = x0 * co + x1 * si;
                x1 = x1 * co - x0 * si;
                x0 = y0;
            }
            x[j][0] = x0;
            x[j][1] = x1;
            most = fmaxf(most, fmaxf(fabsf(x0), fabsf(x1)));
        }
        most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, 2));
        const int e = pow2_ceil_exp(fmaxf(most, 1e-4f) / 448.0f);
        const float big = pow2(e), down = pow2(254 - e);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float y0 = e4m3(fminf(fmaxf(x[j][0] * down, -448.0f), 448.0f)) * big, y1 = e4m3(fminf(fmaxf(x[j][1] * down, -448.0f), 448.0f)) * big;
            *reinterpret_cast<uint32_t*>(to + (j & 1) * 16 + (j >> 1) * 4 + c0) = bits_of(__floats2half2_rn(y0, y1));
        }
    }
}

}  // namespace formhp_ds41
