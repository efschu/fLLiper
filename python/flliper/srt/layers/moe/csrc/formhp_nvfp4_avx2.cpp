// SPDX-License-Identifier: MIT
//
// formhp_nvfp4_avx2.cpp - Form-B CPU tier: NVFP4 expert rows x Q8_0 activations in 256-bit lanes, plus a small
// per-CCD worker-pool group with a byte-balanced row split.
//
// The AVX2 dot kernels (ScaleLut, decode, rows_dot, gu_rows, down_rows) are adopted from Basalt,
//   https://github.com/jesdga95/basalt  @ 5ef17e2,  src/kernels/cpu/nvfp4_avx2.cpp
// Copyright (c) 2026 Jesus Gulfo, MIT License:
//
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
//   documentation files (the "Software"), to deal in the Software without restriction, including without limitation
//   the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and
//   to permit persons to whom the Software is furnished to do so, subject to the following conditions: The above
//   copyright notice and this permission notice shall be included in all copies or substantial portions of the
//   Software.  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
//   LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT
//   SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
//   OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
//   DEALINGS IN THE SOFTWARE.
//
// Changes against Basalt: the ggml headers are replaced by the two block structs and the E2M1 table defined below
// (identical layout: block_nvfp4 = 4 UE4M3 scales + 32 code bytes per 64 values, block_q8_0 = fp16 d + 32 int8),
// the dot kernels are unchanged, and everything below the kernels (activation quantiser, pool group, planner, C ABI)
// is new. Per token and row the arithmetic is Basalt's, i.e. ggml_vec_dot_nvfp4_q8_0's.
//
// Build:  g++ -O3 -mavx2 -mfma -mf16c -std=c++20 -shared -fPIC -pthread formhp_nvfp4_avx2.cpp -o libformhp_nvfp4_avx2.so
#include <immintrin.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cerrno>
#include <cstring>
#include <ctime>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

// The door poller header: FormhpTierCall / FormhpCpuTierFn are defined there and nowhere else (WP15a). Header-only use.
#include "../formhp_csrc/formhp_door_poller.hpp"
#include "../formhp_csrc/formhp_det_exp.h"  // formhp-zca16-1029 (Q1 MUSS 1): the SwiGLU exp the zero-copy assist computes too

namespace {

constexpr int QK_NVFP4 = 64;
constexpr int QK8_0 = 32;
struct block_nvfp4 {
    uint8_t d[4];    // UE4M3 sub-block scales (one per 16 values)
    uint8_t qs[32];  // E2M1 codes: byte j of a 16-value sub-block holds value j (low) and j+8 (high)
};
struct block_q8_0 {
    uint16_t d;      // fp16 scale
    int8_t qs[QK8_0];
};
static_assert(sizeof(block_nvfp4) == 36 && sizeof(block_q8_0) == 34, "block layout");
alignas(16) const int8_t kvalues_fp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};  // 2 x E2M1

// ---------------------------------------------------------------------------------------------------------------
// Basalt kernels (MIT), unchanged apart from the header substitution above.
// ---------------------------------------------------------------------------------------------------------------
struct ScaleLut {
    float v[128];
    constexpr ScaleLut() : v{} {
        for (uint32_t x = 0; x < 128; ++x) {
            const uint32_t e = x >> 3, m = x & 7;
            if (x == 0 || x == 0x7F) v[x] = 0.0f;
            else if (e == 0) v[x] = (float) m * (1.0f / 1024.0f);
            else v[x] = std::bit_cast<float>((uint32_t) (((e + 119) << 23) | (m << 20)));
        }
    }
};
constexpr ScaleLut kLut{};

constexpr int kMaxN = 16384;
constexpr int kMaxT = 8;

__m256* scale_buf() {
    alignas(32) static thread_local __m256 buf[kMaxT * kMaxN / 64];
    return buf;
}

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }

inline float hsum8(__m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

struct Blk {
    __m256i aa, ab, wa, wb;
    __m256 sa, sb;
};

inline Blk decode(const block_nvfp4* x) {
    const __m128i v128 = _mm_loadu_si128((const __m128i*) kvalues_fp4);
    const __m256i values = _mm256_inserti128_si256(_mm256_castsi128_si256(v128), v128, 1);
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i q = _mm256_loadu_si256((const __m256i*) x->qs);
    const __m256i lo = _mm256_and_si256(q, m4b);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4b);
    Blk b;
    b.wa = _mm256_shuffle_epi8(values, _mm256_unpacklo_epi64(lo, hi));
    b.wb = _mm256_shuffle_epi8(values, _mm256_unpackhi_epi64(lo, hi));
    b.aa = _mm256_sign_epi8(b.wa, b.wa);
    b.ab = _mm256_sign_epi8(b.wb, b.wb);
    const float s0 = kLut.v[x->d[0] & 0x7F], s1 = kLut.v[x->d[1] & 0x7F], s2 = kLut.v[x->d[2] & 0x7F],
                s3 = kLut.v[x->d[3] & 0x7F];
    b.sa = _mm256_setr_ps(s0, s0, s0, s0, s2, s2, s2, s2);
    b.sb = _mm256_setr_ps(s1, s1, s1, s1, s3, s3, s3, s3);
    return b;
}

template <int NT>
inline void token_scales(const block_q8_0* const* y, int nb, __m256* dv) {
    for (int t = 0; t < NT; ++t)
        for (int ib = 0; ib < nb; ++ib)
            dv[(size_t) t * nb + ib] = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(h2f(y[t][2 * ib].d))),
                                                            _mm_set1_ps(h2f(y[t][2 * ib + 1].d)), 1);
}

template <int R, int NT>
inline void rows_dot(const block_nvfp4* const* w, int nb, const block_q8_0* const* y, const __m256* dv,
                     float (*res)[kMaxT]) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc1[R][NT], acc2[R][NT];
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) acc1[k][t] = acc2[k][t] = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        Blk b[R];
        for (int k = 0; k < R; ++k) b[k] = decode(w[k] + ib);
        for (int t = 0; t < NT; ++t) {
            const __m256i y0 = _mm256_loadu_si256((const __m256i*) y[t][2 * ib].qs);
            const __m256i y1 = _mm256_loadu_si256((const __m256i*) y[t][2 * ib + 1].qs);
            const __m256i ya = _mm256_permute2x128_si256(y0, y1, 0x20);
            const __m256i yb = _mm256_permute2x128_si256(y0, y1, 0x31);
            const __m256 d = dv[(size_t) t * nb + ib];
            for (int k = 0; k < R; ++k) {
                const __m256i pa = _mm256_madd_epi16(_mm256_maddubs_epi16(b[k].aa, _mm256_sign_epi8(ya, b[k].wa)), ones);
                const __m256i pb = _mm256_madd_epi16(_mm256_maddubs_epi16(b[k].ab, _mm256_sign_epi8(yb, b[k].wb)), ones);
                acc1[k][t] = _mm256_fmadd_ps(_mm256_mul_ps(d, b[k].sa), _mm256_cvtepi32_ps(pa), acc1[k][t]);
                acc2[k][t] = _mm256_fmadd_ps(_mm256_mul_ps(d, b[k].sb), _mm256_cvtepi32_ps(pb), acc2[k][t]);
            }
        }
    }
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) res[k][t] = hsum8(_mm256_add_ps(acc1[k][t], acc2[k][t]));
}

template <int NT>
void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, const void* const* act,
             float* const* ff, int r0, int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int nb = n / QK_NVFP4;
    __m256* dv = scale_buf();
    token_scales<NT>(y, nb, dv);
    float res[2][kMaxT];
    for (int r = r0; r < r1; ++r) {
        const block_nvfp4* w[2] = {(const block_nvfp4*) (blob + (size_t) r * gu_row),
                                   (const block_nvfp4*) (blob + up_off + (size_t) r * gu_row)};
        rows_dot<2, NT>(w, nb, y, dv, res);
        for (int t = 0; t < NT; ++t) {
            const float g = res[0][t] * sg, u = res[1][t] * su;
            ff[t][r] = (g / (1.f + formhp_det_expf(-g))) * u;
        }
    }
}

template <int NT>
void down_rows(const uint8_t* w0, size_t row_bytes, int n, float sd, const void* const* act, float* const* out, int r0,
               int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int nb = n / QK_NVFP4;
    __m256* dv = scale_buf();
    token_scales<NT>(y, nb, dv);
    float res[2][kMaxT];
    int r = r0;
    for (; r + 2 <= r1; r += 2) {
        const block_nvfp4* w[2] = {(const block_nvfp4*) (w0 + (size_t) r * row_bytes),
                                   (const block_nvfp4*) (w0 + (size_t) (r + 1) * row_bytes)};
        rows_dot<2, NT>(w, nb, y, dv, res);
        for (int t = 0; t < NT; ++t) {
            out[t][r] = res[0][t] * sd;
            out[t][r + 1] = res[1][t] * sd;
        }
    }
    if (r < r1) {
        const block_nvfp4* w[1] = {(const block_nvfp4*) (w0 + (size_t) r * row_bytes)};
        rows_dot<1, NT>(w, nb, y, dv, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[0][t] * sd;
    }
}

void nvfp4_256_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su,
                       const void* const* act, int nt, float* const* ff, int r0, int r1) {
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = ff + t0;
        switch (k) {
            case 1: gu_rows<1>(blob, gu_row, up_off, n, sg, su, a, o, r0, r1); break;
            case 2: gu_rows<2>(blob, gu_row, up_off, n, sg, su, a, o, r0, r1); break;
            case 3: gu_rows<3>(blob, gu_row, up_off, n, sg, su, a, o, r0, r1); break;
            case 4: gu_rows<4>(blob, gu_row, up_off, n, sg, su, a, o, r0, r1); break;
            default: for (int t = 0; t < k; t += 4) {
                const int m = k - t < 4 ? k - t : 4;
                nvfp4_256_gu_rows(blob, gu_row, up_off, n, sg, su, a + t, m, o + t, r0, r1);
            }
        }
    }
}

void nvfp4_256_down_rows(const uint8_t* w, size_t row_bytes, int n, float sd, const void* const* act, int nt,
                         float* const* out, int r0, int r1) {
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = out + t0;
        switch (k) {
            case 1: down_rows<1>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 2: down_rows<2>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 3: down_rows<3>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 4: down_rows<4>(w, row_bytes, n, sd, a, o, r0, r1); break;
            default: for (int t = 0; t < k; t += 4) {
                const int m = k - t < 4 ? k - t : 4;
                nvfp4_256_down_rows(w, row_bytes, n, sd, a + t, m, o + t, r0, r1);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// New: Q8_0 activation quantiser (ggml quantize_row_q8_0_ref arithmetic: d = amax/127, q = round(x/d)).
// ---------------------------------------------------------------------------------------------------------------
void quantize_q8_0(const float* x, int n, block_q8_0* y) {
    for (int b = 0; b < n / QK8_0; ++b) {
        float amax = 0.f;
        for (int j = 0; j < QK8_0; ++j) amax = std::max(amax, std::fabs(x[b * QK8_0 + j]));
        const float d = amax / 127.f, id = d != 0.f ? 1.f / d : 0.f;
        y[b].d = (uint16_t) _cvtss_sh(d, 0);
        for (int j = 0; j < QK8_0; ++j) y[b].qs[j] = (int8_t) std::lround(x[b * QK8_0 + j] * id);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// New (formhp-r): the "fast" kernel path. Same arithmetic as the Basalt kernels above (bit-identical results, see the
// test), different data movement:
//   * activations are stored PRE-PERMUTED (one 96-byte record per 64 values: ya[32] yb[32] dv[8 floats]) so the inner
//     loop does 3 plain loads per token and block instead of 2 loads + 2 cross-lane permutes + a dv build;
//   * the four UE4M3 sub-block scales of a block are decoded with ONE vector sequence (shift/add/blend) instead of
//     four scalar LUT loads + a setr_ps (the scalar decode was ~40 uops per block, more than the dot itself at T=1);
//   * optional software prefetch of the weight stream (PF bytes ahead; the HW prefetcher restarts at every 4K page);
//   * for NT >= r1_min_nt the gate/up pair is done as two single-row passes (R=1): R=2 x NT=4 needs 16 accumulators
//     + 12 decode registers and spills; R=1 keeps the accumulators in registers.
// ---------------------------------------------------------------------------------------------------------------
constexpr size_t PREP_BLK = 96;

inline float hmax8(__m256 x) {
    __m128 r = _mm_max_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    r = _mm_max_ps(r, _mm_movehl_ps(r, r));
    r = _mm_max_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

// Same result as quantize_q8_0 (d = amax/127, q = lroundf(x/d) = round half away from zero), written pre-permuted.
void quantize_prep(const float* x, int n, uint8_t* P) {
    const __m256 sm = _mm256_set1_ps(-0.f), half = _mm256_set1_ps(0.5f), one = _mm256_set1_ps(1.f);
    const __m256i fix = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int ib = 0; ib < n / QK_NVFP4; ++ib) {
        alignas(32) int8_t q[2][32];
        float d[2];
        for (int h = 0; h < 2; ++h) {
            const float* xp = x + ib * QK_NVFP4 + h * QK8_0;
            const __m256 v0 = _mm256_loadu_ps(xp), v1 = _mm256_loadu_ps(xp + 8), v2 = _mm256_loadu_ps(xp + 16), v3 = _mm256_loadu_ps(xp + 24);
            const __m256 am = _mm256_max_ps(_mm256_max_ps(_mm256_andnot_ps(sm, v0), _mm256_andnot_ps(sm, v1)),
                                            _mm256_max_ps(_mm256_andnot_ps(sm, v2), _mm256_andnot_ps(sm, v3)));
            const float dd = hmax8(am) / 127.f, id = dd != 0.f ? 1.f / dd : 0.f;
            d[h] = h2f((uint16_t) _cvtss_sh(dd, 0));
            const __m256 vid = _mm256_set1_ps(id);
            auto rq = [&](__m256 v) {
                v = _mm256_mul_ps(v, vid);
                const __m256 t = _mm256_round_ps(v, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
                const __m256 ge = _mm256_cmp_ps(_mm256_andnot_ps(sm, _mm256_sub_ps(v, t)), half, _CMP_GE_OQ);
                const __m256 sg = _mm256_or_ps(_mm256_and_ps(v, sm), one);   // copysign(1, v)
                return _mm256_cvtps_epi32(_mm256_add_ps(t, _mm256_and_ps(ge, sg)));
            };
            const __m256i p01 = _mm256_packs_epi32(rq(v0), rq(v1)), p23 = _mm256_packs_epi32(rq(v2), rq(v3));
            _mm256_store_si256((__m256i*) q[h], _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), fix));
        }
        uint8_t* o = P + (size_t) ib * PREP_BLK;
        std::memcpy(o, q[0], 16); std::memcpy(o + 16, q[1], 16);          // ya = (y0.lo128, y1.lo128)
        std::memcpy(o + 32, q[0] + 16, 16); std::memcpy(o + 48, q[1] + 16, 16);   // yb = (y0.hi128, y1.hi128)
        const float dv[8] = {d[0], d[0], d[0], d[0], d[1], d[1], d[1], d[1]};
        std::memcpy(o + 64, dv, 32);
    }
}

// The four UE4M3 sub-block scales of a block at half value (== kLut), one vector sequence (also the W4A16 decode).
inline __m128 scales4(const uint8_t* dp) {
    uint32_t w;
    std::memcpy(&w, dp, 4);
    const __m128i x = _mm_and_si128(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int) w)), _mm_set1_epi32(0x7F));
    const __m128 norm = _mm_castsi128_ps(_mm_add_epi32(_mm_slli_epi32(x, 20), _mm_set1_epi32(119 << 23)));   // e >= 1
    const __m128 sub = _mm_mul_ps(_mm_cvtepi32_ps(x), _mm_set1_ps(1.0f / 1024.0f));                          // e == 0
    __m128 v = _mm_blendv_ps(norm, sub, _mm_castsi128_ps(_mm_cmpgt_epi32(_mm_set1_epi32(8), x)));
    return _mm_andnot_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(x, _mm_set1_epi32(0x7F))), v);                    // NaN code -> 0
}

inline void scales_vec(const uint8_t* dp, __m256& sa, __m256& sb) {
    const __m256 vv = _mm256_castps128_ps256(scales4(dp));
    sa = _mm256_permutevar8x32_ps(vv, _mm256_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2));
    sb = _mm256_permutevar8x32_ps(vv, _mm256_setr_epi32(1, 1, 1, 1, 3, 3, 3, 3));
}

inline Blk decode_fast(const block_nvfp4* x) {
    const __m128i v128 = _mm_loadu_si128((const __m128i*) kvalues_fp4);
    const __m256i values = _mm256_inserti128_si256(_mm256_castsi128_si256(v128), v128, 1);
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i q = _mm256_loadu_si256((const __m256i*) x->qs);
    const __m256i lo = _mm256_and_si256(q, m4b);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4b);
    Blk b;
    b.wa = _mm256_shuffle_epi8(values, _mm256_unpacklo_epi64(lo, hi));
    b.wb = _mm256_shuffle_epi8(values, _mm256_unpackhi_epi64(lo, hi));
    b.aa = _mm256_sign_epi8(b.wa, b.wa);
    b.ab = _mm256_sign_epi8(b.wb, b.wb);
    scales_vec(x->d, b.sa, b.sb);
    return b;
}

template <int R, int NT>
inline void rows_dot_fast(const block_nvfp4* const* w, int nb, const uint8_t* const* P, int pf, float (*res)[kMaxT]) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc1[R][NT], acc2[R][NT];
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) acc1[k][t] = acc2[k][t] = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        Blk b[R];
        for (int k = 0; k < R; ++k) {
            if (pf) _mm_prefetch((const char*) (w[k] + ib) + pf, _MM_HINT_T0);
            b[k] = decode_fast(w[k] + ib);
        }
        for (int t = 0; t < NT; ++t) {
            const uint8_t* yp = P[t] + (size_t) ib * PREP_BLK;
            const __m256i ya = _mm256_loadu_si256((const __m256i*) yp);
            const __m256i yb = _mm256_loadu_si256((const __m256i*) (yp + 32));
            const __m256 d = _mm256_loadu_ps((const float*) (yp + 64));
            for (int k = 0; k < R; ++k) {
                const __m256i pa = _mm256_madd_epi16(_mm256_maddubs_epi16(b[k].aa, _mm256_sign_epi8(ya, b[k].wa)), ones);
                const __m256i pb = _mm256_madd_epi16(_mm256_maddubs_epi16(b[k].ab, _mm256_sign_epi8(yb, b[k].wb)), ones);
                acc1[k][t] = _mm256_fmadd_ps(_mm256_mul_ps(d, b[k].sa), _mm256_cvtepi32_ps(pa), acc1[k][t]);
                acc2[k][t] = _mm256_fmadd_ps(_mm256_mul_ps(d, b[k].sb), _mm256_cvtepi32_ps(pb), acc2[k][t]);
            }
        }
    }
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) res[k][t] = hsum8(_mm256_add_ps(acc1[k][t], acc2[k][t]));
}

template <int NT>
void gu_rows_fast(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, const void* const* act,
                  float* const* ff, int r0, int r1, int pf, bool r1pass) {
    const uint8_t* P[NT];
    for (int t = 0; t < NT; ++t) P[t] = (const uint8_t*) act[t];
    const int nb = n / QK_NVFP4;
    float res[2][kMaxT];
    for (int r = r0; r < r1; ++r) {
        const block_nvfp4* w[2] = {(const block_nvfp4*) (blob + (size_t) r * gu_row),
                                   (const block_nvfp4*) (blob + up_off + (size_t) r * gu_row)};
        if (r1pass) {
            rows_dot_fast<1, NT>(w, nb, P, pf, res);
            float tmp[1][kMaxT];
            rows_dot_fast<1, NT>(w + 1, nb, P, pf, tmp);
            for (int t = 0; t < NT; ++t) res[1][t] = tmp[0][t];
        } else {
            rows_dot_fast<2, NT>(w, nb, P, pf, res);
        }
        for (int t = 0; t < NT; ++t) {
            const float g = res[0][t] * sg, u = res[1][t] * su;
            ff[t][r] = (g / (1.f + formhp_det_expf(-g))) * u;
        }
    }
}

template <int NT>
void down_rows_fast(const uint8_t* w0, size_t row_bytes, int n, float sd, const void* const* act, float* const* out,
                    int r0, int r1, int pf, bool r1pass) {
    const uint8_t* P[NT];
    for (int t = 0; t < NT; ++t) P[t] = (const uint8_t*) act[t];
    const int nb = n / QK_NVFP4;
    float res[2][kMaxT];
    int r = r0;
    if (!r1pass)
        for (; r + 2 <= r1; r += 2) {
            const block_nvfp4* w[2] = {(const block_nvfp4*) (w0 + (size_t) r * row_bytes),
                                       (const block_nvfp4*) (w0 + (size_t) (r + 1) * row_bytes)};
            rows_dot_fast<2, NT>(w, nb, P, pf, res);
            for (int t = 0; t < NT; ++t) {
                out[t][r] = res[0][t] * sd;
                out[t][r + 1] = res[1][t] * sd;
            }
        }
    for (; r < r1; ++r) {
        const block_nvfp4* w[1] = {(const block_nvfp4*) (w0 + (size_t) r * row_bytes)};
        rows_dot_fast<1, NT>(w, nb, P, pf, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[0][t] * sd;
    }
}

void fast_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, const void* const* act,
                  int nt, float* const* ff, int r0, int r1, int pf, int r1_min_nt) {
    for (int t0 = 0; t0 < nt;) {
        const int k = nt - t0 < 4 ? nt - t0 : 4;
        const void* const* a = act + t0;
        float* const* o = ff + t0;
        const bool rp = k >= r1_min_nt;
        switch (k) {
            case 1: gu_rows_fast<1>(blob, gu_row, up_off, n, sg, su, a, o, r0, r1, pf, rp); break;
            case 2: gu_rows_fast<2>(blob, gu_row, up_off, n, sg, su, a, o, r0, r1, pf, rp); break;
            case 3: gu_rows_fast<3>(blob, gu_row, up_off, n, sg, su, a, o, r0, r1, pf, rp); break;
            default: gu_rows_fast<4>(blob, gu_row, up_off, n, sg, su, a, o, r0, r1, pf, rp); break;
        }
        t0 += k;
    }
}

void fast_down_rows(const uint8_t* w, size_t row_bytes, int n, float sd, const void* const* act, int nt,
                    float* const* out, int r0, int r1, int pf, int r1_min_nt) {
    for (int t0 = 0; t0 < nt;) {
        const int k = nt - t0 < 4 ? nt - t0 : 4;
        const void* const* a = act + t0;
        float* const* o = out + t0;
        const bool rp = k >= r1_min_nt;
        switch (k) {
            case 1: down_rows_fast<1>(w, row_bytes, n, sd, a, o, r0, r1, pf, rp); break;
            case 2: down_rows_fast<2>(w, row_bytes, n, sd, a, o, r0, r1, pf, rp); break;
            case 3: down_rows_fast<3>(w, row_bytes, n, sd, a, o, r0, r1, pf, rp); break;
            default: down_rows_fast<4>(w, row_bytes, n, sd, a, o, r0, r1, pf, rp); break;
        }
        t0 += k;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// formhp-cpuw4a16-1029: the W4A16 kernel path (Knobs::kernel = KERNEL_W4A16, the default). The
// experts compute W4A16 everywhere -- NVFP4 weights, activations in 16 bit or more, no int8 activation quantisation.
// The activations stay fp32 (the door's bf16 x widened exactly; the SwiGLU intermediate is never rounded), the weights
// are decoded per block to fp32 and the dot runs as fp32 FMAs.
//
// Technique adopted from kt-kernel (kvcache-ai/ktransformers PR #2176, Apache-2.0, "NVFP4 routed experts on the AVX2 FP4
// backend": E2M1 nibbles through a byte-shuffle LUT, fp32 activations, _mm256_fmadd_ps, no int8 activation quantisation),
// on THIS tier's ggml block layout (block_nvfp4 above; the arena, the door ABI and the zero-copy assist keep it). The
// difference that matters for the device mirror: here the block scale is applied to the WEIGHT before the FMA, which is
// EXACT -- a doubled E2M1 code (|c| <= 12: at most 2 significant bits) times a UE4M3 half-value scale (at most 4
// significant bits) has at most 6 significant bits, a value fp32 holds without rounding. So per (row, token) the result
// is an fp32 dot of the EXACT dequantised weights with the activation, in ONE fixed order (formhp_zc_math.cuh mirrors it):
//
//   value v = 64*ib + 8*c + L (block ib, chunk c = 0..7, lane L = 0..7), wf(v) = code(v) * scale_half(v / 16)
//   acc[L] = fma(wf(v), a(v), acc[L])   for ib ascending, c ascending (ONE accumulator per row and token)
//   result = hsum8(acc) = ((a0+a4)+(a2+a6)) + ((a1+a5)+(a3+a7))
//
// The order depends on neither the row grouping (R), the token group (NT), the prefetch nor the pool split:
// every kernel variant and every thread count gives the same bits (tests). Cost per 64 weights and row: one decode (2
// shuffles, 8 x sign-extend + convert + scale multiply) shared over the token group, plus 8 FMAs per token. Single-thread
// that is ~1.2-1.3x the Q8_0 kernel's work (formhp_cpu_tier_bench --w16ab, compute ceiling); the pool stays DRAM-bound at
// T <= 2 (the decode door), see the commit for the numbers.
// ---------------------------------------------------------------------------------------------------------------
constexpr int KERNEL_W4A16 = 2;
// formhp-minachist-1029: the SAME W4A16 kernel on ggml-i4 blocks (INT4 symmetric group-128, compressed-tensors; layout in
// flliper/srt/layers/quantization/int4_expert_layouts.py): bytes 0..3 = the group's fp16 scale widened to fp32 (exact), the
// 32 code bytes in the NVFP4 ggml nibble order, value = (nibble - 8) * scale, projection factors sg = su = sd = 1. Only the
// block DECODE differs (a {-8..7} byte-shuffle LUT, the one fp32 scale broadcast to the four sub-block slots); the drivers,
// the row/token grouping and the fixed FMA order below are the NVFP4 path's (one template). Exactness: (q - 8) has at most 4
// significant bits, an fp16 scale at most 11, so code x scale is exact in fp32 and the result is again an fp32 dot of the
// EXACT dequantised weights in the one order (formhp_zc_math.cuh zc_row_dot_a16_i4 mirrors it).
constexpr int KERNEL_W4A16_I4 = 3;
// formhp-expfmt-gguf-1030: an EXTERNAL row kernel registered at run time (formhp_set_ext_kernel; the GGUF library
// expfmt/csrc/formhp_gguf_cpu.cpp: ggml's quantize_row_q8_* + vec_dot -- llama.cpp's number handling -- on the checkpoint's own
// ggml blocks). Its records are the fp32 rows (it quantises internally, once per token, as ggml-cpu does); rows whose format
// word (Item.pad / ExpertRef.fmt / CopyItem.fmt, bit 24 set) names ggml types run through it whatever the group's knob says.
constexpr int KERNEL_EXT = 4;
inline bool kernel_w16(int k) { return k == KERNEL_W4A16 || k == KERNEL_W4A16_I4 || k == KERNEL_EXT; }   // the record is the fp32 row

alignas(16) const int8_t kvalues_i4[16] = {-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7};  // nibble - 8

struct W16Blk {
    alignas(32) int8_t c[64];   // chunk 2k = c[8k .. 8k+8) (values 16k .. 16k+7), chunk 2k+1 = c[32+8k ..) (values 16k+8 ..)
    alignas(16) float s[4];     // NVFP4: UE4M3 sub-block scales at half value (ScaleLut); ggml-i4: the block's fp32 scale x 4
};

inline void w16_codes(const int8_t* lut, const block_nvfp4* x, W16Blk& b) {
    const __m128i v128 = _mm_loadu_si128((const __m128i*) lut);
    const __m256i values = _mm256_inserti128_si256(_mm256_castsi128_si256(v128), v128, 1);
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i q = _mm256_loadu_si256((const __m256i*) x->qs);
    _mm256_store_si256((__m256i*) b.c, _mm256_shuffle_epi8(values, _mm256_and_si256(q, m4b)));
    _mm256_store_si256((__m256i*) (b.c + 32), _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srli_epi16(q, 4), m4b)));
}

// formhp-awqway-1031: a decoder D brings its block size ``D::BB`` (bytes per 64-value block of a row) and ``D::decode(block, W16Blk&)``;
// the drivers below walk a row in steps of D::BB (the NVFP4 / ggml-i4 blocks are 36 bytes, as before).
struct DecNvfp4 {   // ggml NVFP4: doubled E2M1 codes, four UE4M3 half-value scales
    static constexpr int BB = 36;
    static inline void decode(const uint8_t* p, W16Blk& b) {
        const block_nvfp4* x = (const block_nvfp4*) p;
        w16_codes(kvalues_fp4, x, b);
        _mm_store_ps(b.s, scales4(x->d));
    }
};

struct DecI4 {      // ggml-i4: nibble - 8, one fp32 scale per block (the two blocks of a 128-group carry the same value)
    static constexpr int BB = 36;
    static inline void decode(const uint8_t* p, W16Blk& b) {
        const block_nvfp4* x = (const block_nvfp4*) p;
        w16_codes(kvalues_i4, x, b);
        float sc;
        std::memcpy(&sc, x->d, 4);
        _mm_store_ps(b.s, _mm_set1_ps(sc));
    }
};

// formhp-awqway-1031: the group formats' 4-bit integer rows on the NVFP4 way (AWQ / GPTQ int4: int-zp or int-sym, group 32 / >= 64 /
// channel) -- row form "q4w16" (python: expfmt/kernel_impl/grouped_cpu.py q4_blocks_from_projection), one 64-value block =
//   [0, NS*SB)        the scales of the block's groups as shipped (NS = 2 for group 32, else 1: a group of >= 64 values repeats its
//                     scale in each block; SB = 2 for f16 / bf16, 4 for f32)
//   [.., + NS)        int-zp: the groups' zero points (uint8; int-sym: none, the constant 8)
//   pad to H = a multiple of 4, then the 32 code bytes in the NVFP4 ggml nibble order (byte 8m + i: low nibble = value 16m + i,
//   high nibble = value 16m + 8 + i -- ``nvfp4_expert_layouts.native_to_ggml``), so the ONE W4A16 driver decodes it:
//   c = nibble - zp (|c| <= 15, exact int8), s[k] = the scale of the 16 values 16k.. (group 32: s0 s0 s1 s1), w = float(c) * s -- the
//   grouped-blk kernel's w32 bit for bit (float(q - zp) * scale, both exact), in the same per (row, token) FMA order (value 64ib + 8c +
//   L, lanes summed ((a0+a4)+(a2+a6))+((a1+a5)+(a3+a7))): the result equals formhp_grouped_blk.h's bit for bit (test_formhp_awqway_1031).
// The code bytes of lane 0 (bytes 0..15) are values 0..31 (group 0 of a 32-group block), lane 1 values 32..63: one zp per lane.
template <int ZP, int NS, int SDT>
struct DecQ4 {
    static constexpr int SB = SDT == 2 ? 4 : 2;
    static constexpr int H = (NS * SB + (ZP ? NS : 0) + 3) & ~3;
    static constexpr int BB = H + 32;
    static inline float scale(const uint8_t* p) {
        if (SDT == 2) { float f; std::memcpy(&f, p, 4); return f; }
        uint16_t h;
        std::memcpy(&h, p, 2);
        if (SDT == 1) { const uint32_t u = (uint32_t) h << 16; float f; std::memcpy(&f, &u, 4); return f; }
        return _cvtsh_ss(h);
    }
    static inline void decode(const uint8_t* x, W16Blk& b) {
        const __m256i m4 = _mm256_set1_epi8(0x0f);
        const __m256i q = _mm256_loadu_si256((const __m256i*) (x + H));
        __m256i zv;
        if (ZP) {
            const int z0 = x[NS * SB], z1 = NS == 2 ? x[NS * SB + 1] : z0;
            zv = _mm256_set_m128i(_mm_set1_epi8((char) z1), _mm_set1_epi8((char) z0));
        } else {
            zv = _mm256_set1_epi8(8);
        }
        _mm256_store_si256((__m256i*) b.c, _mm256_sub_epi8(_mm256_and_si256(q, m4), zv));
        _mm256_store_si256((__m256i*) (b.c + 32), _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(q, 4), m4), zv));
        const float s0 = scale(x), s1 = NS == 2 ? scale(x + SB) : s0;
        _mm_store_ps(b.s, _mm_setr_ps(s0, s0, s1, s1));
    }
};

template <int C>
inline __m256 w16_chunk(const W16Blk& b) {   // the 8 exact fp32 weights of chunk C (values 8C .. 8C+7 of the block)
    constexpr int k = C >> 1;
    const __m128i c8 = _mm_loadl_epi64((const __m128i*) (b.c + ((C & 1) ? 32 : 0) + 8 * k));
    return _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c8)), _mm256_broadcast_ss(b.s + k));
}

template <int R, int NT, int C>
__attribute__((always_inline)) inline void w16_step(const W16Blk* b, const float* const* X, size_t off, __m256 (*acc)[NT]) {
    __m256 wf[R];
    for (int k = 0; k < R; ++k) wf[k] = w16_chunk<C>(b[k]);
    for (int t = 0; t < NT; ++t) {
        const __m256 xv = _mm256_loadu_ps(X[t] + off + 8 * C);
        for (int k = 0; k < R; ++k) acc[k][t] = _mm256_fmadd_ps(wf[k], xv, acc[k][t]);
    }
}

template <class D, int R, int NT>
__attribute__((always_inline)) inline void rows_dot_w16_range(const uint8_t* const* w, int b0, int b1, const float* const* X,
                                                              int pf, __m256 (*acc)[NT]) {
    for (int ib = b0; ib < b1; ++ib) {
        W16Blk b[R];
        for (int k = 0; k < R; ++k) {
            const uint8_t* p = w[k] + (size_t) ib * D::BB;
            if (pf) _mm_prefetch((const char*) p + pf, _MM_HINT_T0);
            D::decode(p, b[k]);
        }
        const size_t off = (size_t) ib * QK_NVFP4;
        w16_step<R, NT, 0>(b, X, off, acc); w16_step<R, NT, 1>(b, X, off, acc);
        w16_step<R, NT, 2>(b, X, off, acc); w16_step<R, NT, 3>(b, X, off, acc);
        w16_step<R, NT, 4>(b, X, off, acc); w16_step<R, NT, 5>(b, X, off, acc);
        w16_step<R, NT, 6>(b, X, off, acc); w16_step<R, NT, 7>(b, X, off, acc);
    }
}

// R weight rows x NT tokens: one accumulator per (row, token), R*NT + R + 1 <= 16 ymm registers (no spill). Every x chunk
// is loaded ONCE per R rows. (Measured alternatives, single-thread, formb shape: codes kept in registers with an even/odd chunk
// order 1.4x SLOWER at T=1; K tiling of gate/up for an L1-resident x tile within noise -- neither is kept.)
template <class D, int R, int NT>
inline void rows_dot_w16(const uint8_t* const* w, int nb, const float* const* X, int pf, float* res /* [R][NT] */) {
    __m256 acc[R][NT];
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) acc[k][t] = _mm256_setzero_ps();
    rows_dot_w16_range<D, R, NT>(w, 0, nb, X, pf, acc);
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) res[k * NT + t] = hsum8(acc[k][t]);
}

// gate/up: P row pairs (gate r, up r, gate r+1, up r+1, ...) per pass -- P = 2 for NT <= 2 (R = 4), P = 1 for NT 3..4 (R = 2).
template <class D, int NT>
void gu_rows_w16(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, const void* const* act,
                 float* const* ff, int r0, int r1, int pf) {
    const float* X[NT];
    for (int t = 0; t < NT; ++t) X[t] = (const float*) act[t];
    const int nb = n / QK_NVFP4;
    constexpr int P = NT <= 2 ? 2 : 1;
    float res[2 * P * NT];
    auto emit = [&](int r, int p) {
        for (int t = 0; t < NT; ++t) {
            const float g = res[(2 * p) * NT + t] * sg, u = res[(2 * p + 1) * NT + t] * su;
            ff[t][r] = (g / (1.f + formhp_det_expf(-g))) * u;
        }
    };
    auto rows = [&](int r, const uint8_t** w, int np) {
        for (int p = 0; p < np; ++p) {
            w[2 * p] = blob + (size_t) (r + p) * gu_row;
            w[2 * p + 1] = blob + up_off + (size_t) (r + p) * gu_row;
        }
    };
    int r = r0;
    for (; r + P <= r1; r += P) {
        const uint8_t* w[2 * P];
        rows(r, w, P);
        rows_dot_w16<D, 2 * P, NT>(w, nb, X, pf, res);
        for (int p = 0; p < P; ++p) emit(r + p, p);
    }
    for (; r < r1; ++r) {
        const uint8_t* w[2];
        rows(r, w, 1);
        rows_dot_w16<D, 2, NT>(w, nb, X, pf, res);
        emit(r, 0);
    }
}

// down: R rows per pass -- 4 for NT <= 2, 3 for NT = 3, 2 for NT = 4; the tail of a slice row by row.
template <class D, int NT>
void down_rows_w16(const uint8_t* w0, size_t row_bytes, int n, float sd, const void* const* act, float* const* out, int r0,
                   int r1, int pf) {
    const float* X[NT];
    for (int t = 0; t < NT; ++t) X[t] = (const float*) act[t];
    const int nb = n / QK_NVFP4;
    constexpr int R = NT <= 2 ? 4 : (NT == 3 ? 3 : 2);
    float res[R * NT];
    int r = r0;
    for (; r + R <= r1; r += R) {
        const uint8_t* w[R];
        for (int k = 0; k < R; ++k) w[k] = w0 + (size_t) (r + k) * row_bytes;
        rows_dot_w16<D, R, NT>(w, nb, X, pf, res);
        for (int k = 0; k < R; ++k)
            for (int t = 0; t < NT; ++t) out[t][r + k] = res[k * NT + t] * sd;
    }
    for (; r < r1; ++r) {
        const uint8_t* w[1] = {w0 + (size_t) r * row_bytes};
        rows_dot_w16<D, 1, NT>(w, nb, X, pf, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[t] * sd;
    }
}

// Token groups of up to 4. The row grouping is fixed by the group size; neither it, the token grouping nor the prefetch
// changes a bit of the result (the per (row, token) order above is fixed). r1_min_nt is a Q8_0 knob and not read here.
template <class D>
void w16_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, const void* const* act, int nt,
                 float* const* ff, int r0, int r1, int pf, int /*r1_min_nt*/) {
    for (int t0 = 0; t0 < nt;) {
        const int k = nt - t0 < 4 ? nt - t0 : 4;
        const void* const* a = act + t0;
        float* const* o = ff + t0;
        switch (k) {
            case 1: gu_rows_w16<D, 1>(blob, gu_row, up_off, n, sg, su, a, o, r0, r1, pf); break;
            case 2: gu_rows_w16<D, 2>(blob, gu_row, up_off, n, sg, su, a, o, r0, r1, pf); break;
            case 3: gu_rows_w16<D, 3>(blob, gu_row, up_off, n, sg, su, a, o, r0, r1, pf); break;
            default: gu_rows_w16<D, 4>(blob, gu_row, up_off, n, sg, su, a, o, r0, r1, pf); break;
        }
        t0 += k;
    }
}

template <class D>
void w16_down_rows(const uint8_t* w, size_t row_bytes, int n, float sd, const void* const* act, int nt, float* const* out,
                   int r0, int r1, int pf, int /*r1_min_nt*/) {
    for (int t0 = 0; t0 < nt;) {
        const int k = nt - t0 < 4 ? nt - t0 : 4;
        const void* const* a = act + t0;
        float* const* o = out + t0;
        switch (k) {
            case 1: down_rows_w16<D, 1>(w, row_bytes, n, sd, a, o, r0, r1, pf); break;
            case 2: down_rows_w16<D, 2>(w, row_bytes, n, sd, a, o, r0, r1, pf); break;
            case 3: down_rows_w16<D, 3>(w, row_bytes, n, sd, a, o, r0, r1, pf); break;
            default: down_rows_w16<D, 4>(w, row_bytes, n, sd, a, o, r0, r1, pf); break;
        }
        t0 += k;
    }
}

// Run-time knobs of a group (A/B switches; defaults = the tuned production values, set in formhp_group_create).
struct Knobs {
    int fuse = 1;          // 1: ONE launch per call, phase 0 -> spin barrier -> phase 1 (down) inside the workers
    int kernel = KERNEL_W4A16;   // 2: W4A16 (fp32 activations, formhp-cpuw4a16-1029, default); 3: W4A16 on ggml-i4 blocks
                                 // (INT4 g128, formhp-minachist-1029); 1: fast Q8_0 path (pre-permuted activations, vector
                                 // scale decode); 0: Basalt Q8_0 kernels as adopted (0/1 read NVFP4 blocks only)
    int pf = 1024;         // software prefetch distance in BYTES ahead of the weight stream (0 = off)
    int r1_min_nt = 3;     // gate/up as two single-row passes when the token group has at least this many tokens
    int steal = 1;         // formhp-cpucold2: 1 = stealing run (chunk claims, the caller computes too, no barrier over threads)
    int chunk_bytes = 48 << 10;   // stealing run: weight bytes per claimed chunk (rounded to whole rows / row pairs)
    int rt_prio = 0;       // formhp-cpucost-1026: SCHED_FIFO priority a PINNED worker holds while it claims chunks (0 = off)
    int falling = 1;       // cpu-input-1228: 1 = an external kernel's experts are cut into large pieces first and small ones last (steal_cut_falling)
    int along = 1;         // cpu-input-1228: 1 = a run of few rows is cut along its experts' INPUT where the external kernel can do that (run_along)
};

// ---------------------------------------------------------------------------------------------------------------
// New: expert item, byte-balanced row planner, per-CCD pool group.
// ---------------------------------------------------------------------------------------------------------------
struct Item {                 // C ABI, keep in sync with formhp_cpu_nvfp4_avx2.py (Item)
    const uint8_t* gu;        // [2*n_ff rows][n_embd/64][36]: gate rows then up rows (up at gu + n_ff*gu_row)
    const uint8_t* down;      // [n_embd rows][n_ff/64][36]
    const float* x;           // [nt][n_embd] fp32 activations
    float* out;               // [nt][n_embd] fp32 result = sd * down(silu(sg*gate)*(su*up))
    float sg, su, sd;         // per-expert global scales (weight_scale_2)
    int32_t n_embd, n_ff, nt, pad;
};

struct CopyItem {             // C ABI: placement of an expert into pool-first-touched buffers
    uint8_t* dst_gu; const uint8_t* src_gu;
    uint8_t* dst_down; const uint8_t* src_down;
    int32_t n_embd, n_ff;
    int32_t fmt, pad;         // formhp-expfmt-gguf-1030: format word (0 = ggml NVFP4 / i4 36-byte blocks; bit 24 = ggml types)
};

// formhp-expfmt-gguf-1030: the external row kernel + the per-row geometry of a format word. fmt == 0: the 36-byte ggml block
// rows of this file (unchanged); bit 24 set: gate type in bits 0..7, up in 8..15, down in 16..23, rows sized by the kernel's own
// row_bytes(type, n) (gate rows at gu, up rows at gu + n_ff * gate_row_bytes).
typedef int (*ext_gu_fn)(int, const uint8_t*, size_t, int, const uint8_t*, size_t, int, const float* const*, int, float* const*,
                         int, int, int);
typedef int (*ext_down_fn)(int, const uint8_t*, size_t, int, const float* const*, int, float* const*, int, int, float, int);
typedef long long (*ext_rb_fn)(int, long long);
// formhp-exl3-1121: ``align`` = the external kernel's OUTPUT-ROW BLOCK (1 = none). An EXL3 row kernel computes whole 128-row blocks
// (the output rotation mixes a block): a row range that cuts a block makes the kernel compute that block once per range. The
// planners below cut external items at multiples of ``align`` (FINDING 21.11.: the 48-KiB steal chunks were 19 gate/up rows and
// 152 down rows of an EXL3 expert -- a gate/up block was computed ~7 times, a down block twice).
// cpu-input-1228: a kernel that can cut a matrix along its INPUT hands over two more (formhp_set_ext_along): one adds the stretch [k0, k1) of a
// matrix' input, in units of 16 values, to a thread's own sums over all rows of the output; the other closes bands of 128 rows from all
// threads' sums. Stage 0 = the first GEMM (matrix 0 = gate, 1 = up; without a gate matrix 0 alone), 1 = the second.
typedef int (*ext_slice_fn)(int stage, int mat, int type, const uint8_t* run, const float* const* act, int nt, int k0, int k1, float* const* acc,
                            float* sums, int add);
typedef int (*ext_close_fn)(int stage, int type, const uint8_t* run, int nt, const float* const* parts, const int* n_parts, int stride,
                            const float* sums, int b0, int b1, float* const* out, float scale);
// gguf-cpu16-1229: tells the kernel, in the thread that computes, that the calls to come have a new input and go on with it (1), or that each has its own again (0). It turns the activations into its own form once then, not once a piece:
// an expert is cut into some hundred pieces, and with six tokens a sixth of a piece's time went there (formhp_set_ext_keep)
typedef void (*ext_keep_fn)(int);
struct ExtKernel {
    ext_gu_fn gu = nullptr; ext_down_fn down = nullptr; ext_rb_fn rb = nullptr; int arith = 0; int prompt = 0; int align = 1;
    ext_slice_fn slice = nullptr; ext_close_fn close = nullptr; ext_keep_fn keep = nullptr;
    int fall = 1;   // gguf-cpu16-1229: a kernel that can end on any row says how small its falling pieces may get (steal_cut_falling); 1 = it is cut into pieces of one size
};
static ExtKernel g_ext;
inline int fall_unit() { return g_ext.align > 1 ? g_ext.align : g_ext.fall; }
extern "C" int formhp_nvfp4_fits(int n_embd, int n_ff);
inline bool fmt_ext(int32_t f) { return ((f >> 24) & 1) != 0; }
// gguf-cpu16-1229: bit 26 of an external item's word = it belongs to a prompt (formhp_tier_run_prompt): the kernel computes it with the arithmetic formhp_set_ext_prompt named, which may be finer than that of an answer's rounds
constexpr int32_t kFmtPrompt = 1 << 26;
inline int ext_arith(int32_t f) { return (f & kFmtPrompt) != 0 ? g_ext.prompt : g_ext.arith; }
inline int fmt_type(int32_t f, int i) { return (f >> (8 * i)) & 0xff; }
inline size_t ext_rb(int t, int n) {
    const long long r = g_ext.rb != nullptr ? g_ext.rb(t, n) : -1;
    return r > 0 ? (size_t) r : 0;
}
// nemochonk-1219 (e1): an external row format WITHOUT a gate matrix (a one-matrix expert kind: its first GEMM is the up rows alone).
// The kernel's row_bytes answers exactly 0 for such a gate type (an unknown type answers < 0): the gate rows are 0 bytes, so the up
// rows start at gu (gu + n_ff * 0) and every size, copy and read list below follows from the row bytes without a second layout.
inline bool ext_gate_absent(int32_t f, int n_embd) {
    return ((f >> 24) & 1) != 0 && g_ext.rb != nullptr && g_ext.rb((f >> 0) & 0xff, n_embd) == 0;
}
// formhp-awqway-1031: bit 25 = a W16 block format of THIS library other than the 36-byte blocks (the group formats' q4w16 rows,
// DecQ4): bits 0..7 = the block's bytes BB, bits 8..15 = the decoder word (bits 0..1 scale dtype 0 f16 / 1 bf16 / 2 f32, bit 2 two
// scales per block (group 32), bit 3 zero points). Rows of BB-byte blocks (n / 64 per row); every driver is the W4A16 one.
inline bool fmt_q4(int32_t f) { return ((f >> 25) & 1) != 0 && !fmt_ext(f); }
inline int q4_dec(int32_t f) { return (f >> 8) & 0xff; }
inline int q4_bb_of(int dec) {
    const int sb = (dec & 3) == 2 ? 4 : 2, ns = (dec & 4) ? 2 : 1, zp = (dec & 8) ? ns : 0;
    return ((ns * sb + zp + 3) & ~3) + 32;
}
inline bool q4_valid(int32_t f) { const int d = q4_dec(f); return (d & 3) != 3 && (d >> 4) == 0 && (f & 0xff) == q4_bb_of(d); }
template <class F>
inline void q4_dispatch(int32_t f, F&& fn) {
    const int d = q4_dec(f), sdt = d & 3;
    auto by_sdt = [&](auto z, auto n) {
        constexpr int Z = decltype(z)::value, N = decltype(n)::value;
        if (sdt == 1) fn(DecQ4<Z, N, 1>());
        else if (sdt == 2) fn(DecQ4<Z, N, 2>());
        else fn(DecQ4<Z, N, 0>());
    };
    auto by_ns = [&](auto z) {
        if (d & 4) by_sdt(z, std::integral_constant<int, 2>());
        else by_sdt(z, std::integral_constant<int, 1>());
    };
    if (d & 8) by_ns(std::integral_constant<int, 1>());
    else by_ns(std::integral_constant<int, 0>());
}
inline size_t blk_row_bytes(int n) { return (size_t) (n / QK_NVFP4) * sizeof(block_nvfp4); }
inline size_t w16_row_bytes(int32_t f, int n) { return fmt_q4(f) ? (size_t) (n / QK_NVFP4) * (size_t) (f & 0xff) : blk_row_bytes(n); }
inline size_t gate_row_bytes(int32_t f, int n_embd) { return fmt_ext(f) ? ext_rb(fmt_type(f, 0), n_embd) : w16_row_bytes(f, n_embd); }
inline size_t up_row_bytes(int32_t f, int n_embd) { return fmt_ext(f) ? ext_rb(fmt_type(f, 1), n_embd) : w16_row_bytes(f, n_embd); }
inline size_t down_row_bytes(int32_t f, int n_ff) { return fmt_ext(f) ? ext_rb(fmt_type(f, 2), n_ff) : w16_row_bytes(f, n_ff); }
inline bool fmt_fits(int32_t f, int n_embd, int n_ff) {
    if (fmt_q4(f)) return q4_valid(f) && formhp_nvfp4_fits(n_embd, n_ff) != 0;
    if (!fmt_ext(f)) return formhp_nvfp4_fits(n_embd, n_ff) != 0;
    return g_ext.gu != nullptr && g_ext.down != nullptr && n_embd > 0 && n_ff > 0 && n_embd <= 65536 && n_ff <= 65536 &&
           (gate_row_bytes(f, n_embd) > 0 || ext_gate_absent(f, n_embd)) && up_row_bytes(f, n_embd) > 0 && down_row_bytes(f, n_ff) > 0;
}

struct Slice { int item; int r0, r1; };

// Per-row byte weight of a phase of an item: gate-up reads two rows per output row, down reads one.
inline size_t phase_row_bytes(const Item& it, int phase) {
    return phase == 0 ? gate_row_bytes(it.pad, it.n_embd) + up_row_bytes(it.pad, it.n_embd)
                      : down_row_bytes(it.pad, it.n_ff);
}
inline int phase_rows(const Item& it, int phase) { return phase == 0 ? it.n_ff : it.n_embd; }

// Split the concatenated row space of all items (phase `phase`) into `shares.size()` consumers so that consumer c
// gets bytes proportional to shares[c]. Cut points are rounded to whole rows (down: even rows, so the 2-row kernel
// pairs stay intact). out[c] = slices of consumer c. Max imbalance: one row-pair of the largest row.
void plan_split(const Item* items, int n, int phase, const double* shares, int nc, std::vector<std::vector<Slice>>& out) {
    out.assign(nc, {});
    double total = 0, ssum = 0;
    for (int i = 0; i < n; ++i) total += (double) phase_rows(items[i], phase) * phase_row_bytes(items[i], phase);
    for (int c = 0; c < nc; ++c) ssum += shares[c];
    if (total <= 0 || ssum <= 0) return;
    std::vector<double> bound(nc);                  // byte position where consumer c ends
    double acc = 0;
    for (int c = 0; c < nc; ++c) { acc += shares[c]; bound[c] = total * acc / ssum; }
    bound[nc - 1] = total;
    double pos0 = 0;                                // byte position where the current item starts
    for (int i = 0; i < n; ++i) {
        const int rows = phase_rows(items[i], phase);
        const double rb = (double) phase_row_bytes(items[i], phase);
        // pair-aligned for the 2-row down kernels; an external kernel's row block for its items (formhp-exl3-1121)
        const int quant = (fmt_ext(items[i].pad) && g_ext.align > 1) ? g_ext.align : (phase == 1 ? 2 : 1);
        int prev = 0;
        for (int c = 0; c < nc; ++c) {
            int cut;
            if (c == nc - 1) cut = rows;
            else {
                const double rel = (bound[c] - pos0) / rb;              // fractional row of this boundary in the item
                if (rel <= 0) cut = 0;
                else if (rel >= rows) cut = rows;
                else cut = ((int) std::floor(rel + 0.5) / quant) * quant;   // nearest row boundary, pair-aligned
            }
            if (cut < prev) cut = prev;
            if (cut > prev) out[c].push_back({i, prev, cut});
            prev = cut;
        }
        pos0 += (double) rows * rb;
    }
}

inline uint64_t now_ns() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t) ts.tv_sec * 1000000000ull + (uint64_t) ts.tv_nsec;
}

// formhp-cpucost-1026: 1 on a pool thread whose one-cpu affinity took (set once at thread start).
thread_local int tl_pinned = 0;

// formhp-cpucost-1026 duty bound (see rt_enter): a worker cpu leaves >= 20 % of each 10 ms window to SCHED_OTHER.
constexpr uint64_t kRtDutyWindowNs = 10000000ull, kRtDutyMaxNs = 8000000ull;
// formhp-doorspin-1027: a pool thread's SCHED_FIFO state. FIFO is no longer taken and given back around every visit of a
// stealing run (~16 layers x 2 calls x 48 visits = ~1500 pthread_setschedparam per decode round): a worker that raised itself
// KEEPS FIFO through the idle spin between the runs of a decode window and gives it back only (a) before it sleeps on the
// condition variable (rt_drop in Pool), (b) when the duty bound is reached -- now counted as WALL time held, idle spin
// included, because a FIFO thread spinning idle starves the cpu's SCHED_OTHER threads exactly like a computing one --, (c) when
// the RT knob is switched off or refused (rt_enter). tl_rt_used = FIFO ns held in the window that started at tl_rt_win0.
thread_local uint64_t tl_rt_win0 = 0, tl_rt_used = 0, tl_rt_since = 0;
thread_local int tl_rt_held = 0, tl_rt_prio = 0;
// The group's RT counters (Group::Steal::rt): scheduler switches made (raises + drops) and pool threads holding FIFO right now.
struct RtCounters {
    std::atomic<uint64_t> switches{0};
    std::atomic<int> held{0};
};
thread_local RtCounters* tl_rt_ctr = nullptr;   // set by rt_enter (a pool thread belongs to one group for its life)
// Test hook (formhp_rt_test_fake): 1 = the scheduler calls succeed WITHOUT a syscall, so the hold / drop / duty logic runs where
// SCHED_FIFO is not permitted (a cgroup without RT budget). Never set in production.
std::atomic<int> g_rt_test_fake{0};
inline int rt_setsched(int policy, int prio) {
    if (g_rt_test_fake.load(std::memory_order_relaxed)) return 0;
    sched_param sp{};
    sp.sched_priority = prio;
    return pthread_setschedparam(pthread_self(), policy, &sp);
}

// Book the FIFO time held up to `t`; a window that is over starts afresh FIRST, so time held across a window edge is booked
// into the new window (never lost: conservative for the bound).
inline void rt_account(uint64_t t) {
    if (t - tl_rt_win0 > kRtDutyWindowNs) { tl_rt_win0 = t; tl_rt_used = 0; }
    if (tl_rt_held && t > tl_rt_since) { tl_rt_used += t - tl_rt_since; tl_rt_since = t; }
}
// Unconditionally back to SCHED_OTHER (the self-test calls it after its probe too).
inline void rt_leave() {
    if (tl_rt_held) rt_account(now_ns());
    rt_setsched(SCHED_OTHER, 0);
    if (tl_rt_ctr != nullptr) {
        tl_rt_ctr->switches.fetch_add(1, std::memory_order_relaxed);
        if (tl_rt_held) tl_rt_ctr->held.fetch_sub(1, std::memory_order_relaxed);
    }
    tl_rt_held = 0;
}
inline void rt_drop() { if (tl_rt_held) rt_leave(); }
// In the idle spin (every 64 pauses, `t` = the spin's own clock read): give FIFO back once the window's bound is used up.
inline void rt_tick(uint64_t t) {
    if (!tl_rt_held) return;
    rt_account(t);
    if (tl_rt_used > kRtDutyMaxNs) rt_leave();
}
// The same from code that has no clock read of its own (the warm-up job a held worker runs between two runs: its waits and
// reads are bounded by the next request, not by the duty window, so they check the bound too). Free when not held.
inline void rt_tick_now() { if (tl_rt_held) rt_tick(now_ns()); }

// Worker pool. Wake-up and completion are ATOMIC (no mutex, no futex on the hot path): a worker spins on `gen` for up
// to spin_ns after it finished work (a decode window issues one call per layer, <= ~0.5 ms apart), then sleeps on the
// futex; launch() only calls the kernel when somebody sleeps. spin_ns == 0 = always sleep (idle-friendly).
// formhp-doorspin-1027: the idle spin never yields (pause only) and a SCHED_FIFO worker gives FIFO back before it sleeps.
// The caller spins on `pending` (it is the door poller thread, which spins anyway).
//
// formhp-cpucold2-1026: a STEALING run (run_steal) does not wait for every worker to return -- a worker that is not on
// its cpu when the run starts (the cpu is shared with another runnable thread: measured 84 -> 441-592 us median per
// request with ONE competitor on ONE worker cpu) simply claims nothing. Such a late worker may still be inside `fn` when
// the caller launches again, so: `fn`/`ctx` are atomics read under a generation re-check (a worker never runs a
// half-published launch), `busy` counts workers inside `fn`, and every launch that DOES wait for `pending`
// (run_phase, place, probe) first quiesces the pool (busy == 0), so a late decrement can never count toward it.
// v100-1224: whoever publishes a job never waits for a thread that was woken for an earlier one. A condition variable does: a glibc broadcast takes turns with the waiters it woke before (it waits until
// the old group has left), and those run when their cpu's scheduler lets them. The door's poller stood in it for 1 - 3 ms in 2 of 100 launches of the warm-up's predictor (longest 48 ms), and the 5090
// waited for the poller's word (GRAPHCLOCK put_confirm). CPU bench, 4 threads woken every 240 us: p99 2.7 ms against 25 us.
inline void futex_sleep(std::atomic<uint32_t>& w, uint32_t seen) { syscall(SYS_futex, (uint32_t*) &w, FUTEX_WAIT_PRIVATE, seen, nullptr, nullptr, 0); }
inline void futex_wake_all(std::atomic<uint32_t>& w) { syscall(SYS_futex, (uint32_t*) &w, FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0); }
static_assert(sizeof(std::atomic<uint32_t>) == 4 && std::atomic<uint32_t>::is_always_lock_free, "the futex word is the atomic itself");
std::atomic<uint64_t> g_pool_test_nap_ns{0};   // test: how long a worker dawdles between "nothing to do" and its sleep (0 = never)

struct Pool {
    int nthreads = 0;
    std::vector<std::thread> th;
    std::atomic<uint32_t> wake{0};   // moves on with every launch: what the sleepers sleep on
    std::atomic<uint64_t> gen{0};
    std::atomic<int> pending{0};
    std::atomic<int> busy{0};
    std::atomic<int> sleepers{0};
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> spin_ns{2000000};
    std::atomic<void (*)(int, void*)> fn{nullptr};
    std::atomic<void*> ctx{nullptr};

    void start(const std::vector<int>& cpus) {
        nthreads = (int) cpus.size();
        for (int t = 0; t < nthreads; ++t) {
            th.emplace_back([this, t, cpu = cpus[t]] {
                cpu_set_t set; CPU_ZERO(&set); CPU_SET(cpu, &set);
                // failure = runs unpinned, reported by the caller (probe_cpus) and never raised to SCHED_FIFO (rt_enter)
                tl_pinned = pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0 ? 1 : 0;
                uint64_t seen = 0;
                for (;;) {
                    const uint64_t spin = spin_ns.load(std::memory_order_relaxed);
                    if (spin) {
                        const uint64_t t_end = now_ns() + spin;
                        unsigned it = 0;
                        // formhp-doorspin-1027: _mm_pause only, NO sched_yield (Basalt pool.cpp:144-158: pause-spin, bounded,
                        // then the condition variable). The yield handed this worker's cpu to any runnable stranger every 256
                        // pauses, and the stranger then held it for a scheduler slice right when the next request came (one
                        // foreign runnable thread on one worker cpu: 84 -> 441-592 us per request, run_steal). A worker that holds
                        // SCHED_FIFO checks the duty bound here (rt_tick) and drops to SCHED_OTHER once it is used up.
                        while (gen.load(std::memory_order_acquire) == seen && !stop.load(std::memory_order_relaxed)) {
                            _mm_pause();
                            if ((++it & 63) == 0) {
                                const uint64_t t = now_ns();
                                if (t > t_end) break;
                                rt_tick(t);
                            }
                        }
                    }
                    if (gen.load() == seen && !stop.load()) {
                        rt_drop();   // formhp-doorspin-1027: never sleep holding SCHED_FIFO
                        sleepers.fetch_add(1);   // seq_cst, before the word is read: a launch sees the sleeper, or the sleeper its word
                        for (;;) {
                            const uint32_t w = wake.load();
                            if (stop.load() || gen.load() != seen) break;
                            if (const uint64_t nap = g_pool_test_nap_ns.load(std::memory_order_relaxed)) {
                                const timespec ts{(time_t) (nap / 1000000000ull), (long) (nap % 1000000000ull)};
                                nanosleep(&ts, nullptr);
                            }
                            futex_sleep(wake, w);
                        }
                        sleepers.fetch_sub(1);
                    }
                    if (stop.load()) return;
                    busy.fetch_add(1);                       // seq_cst: a quiescer that reads busy == 0 after this sees us
                    const uint64_t g = gen.load(std::memory_order_acquire);
                    void (*f)(int, void*) = fn.load(std::memory_order_acquire);
                    void* c = ctx.load(std::memory_order_acquire);
                    if (gen.load(std::memory_order_acquire) != g) {   // a launch was being published: read it again
                        busy.fetch_sub(1);
                        continue;
                    }
                    seen = g;
                    f(t, c);
                    pending.fetch_sub(1, std::memory_order_acq_rel);
                    busy.fetch_sub(1, std::memory_order_acq_rel);
                }
            });
        }
    }
    void quiesce() {   // wait until no worker is inside fn (late stealing workers finish their claimed chunk and leave)
        unsigned it = 0;
        while (busy.load() != 0) {
            _mm_pause();
            if ((++it & 255) == 0) sched_yield();
        }
    }
    void launch(void (*f)(int, void*), void* c) {
        quiesce();
        publish(f, c);
    }
    void publish(void (*f)(int, void*), void* c) {   // no quiesce: the stealing launch (nobody waits for pending)
        fn.store(f, std::memory_order_relaxed);
        ctx.store(c, std::memory_order_relaxed);
        pending.store(nthreads, std::memory_order_relaxed);
        gen.fetch_add(1);   // seq_cst: publishes fn/ctx/pending; pairs with the sleeper's gen check
        wake.fetch_add(1);
        if (sleepers.load() > 0) futex_wake_all(wake);
    }
    void wait() {
        unsigned it = 0;
        while (pending.load(std::memory_order_acquire) != 0) {
            _mm_pause();
            if ((++it & 255) == 0) sched_yield();   // free (~0.3 us) when the cpu is ours; lets a descheduled worker run when it is not
        }
    }
    void join() {
        stop.store(true);
        wake.fetch_add(1);
        futex_wake_all(wake);
        for (auto& t : th) t.join();
    }
};

struct Group {
    std::vector<Pool*> pools;
    std::vector<double> capacity;            // relative bytes/s weight per pool (0 = parked)
    std::mutex cap_mu;                       // capacity is changed (seat hook) while a door poller may start a run
    Knobs kn;
    std::mutex run_mu;                       // one run at a time (the scratch below is shared)
    // in-run spin barrier over the participating threads (sense reversal)
    std::atomic<int> bar_arrived{0};
    std::atomic<unsigned> bar_sense{0};
    // scratch reused across runs (no malloc per call after warm-up)
    std::vector<uint8_t> xarena;             // prepared activations of all items
    std::vector<float> ffarena;              // gate/up result of all items [nt][n_ff]
    std::vector<size_t> x_off, ff_off;
    std::vector<std::vector<const void*>> act0;
    std::vector<std::vector<float*>> ffp, outp;
    // formhp-cpucold2-1026: the stealing run's state. Persistent (never on a stack): a late worker may still read it after
    // the caller returned. A claim word is (run generation << 32 | next chunk); a claim is a CAS that fails once the
    // generation moved on, so a late worker never takes a chunk of another run. Chunk tables, done counters and the
    // arenas above are rewritten only while no chunk of the previous run is claimed-but-unfinished (the caller returns
    // only after every phase-1 chunk is done, and a claimed chunk is always finished).
    // formhp-cpucost-1026: every word written by many threads per run sits on its OWN cache line (claim0, claim1, done1,
    // each item's done0, the instruments): they shared one line, so every claim CAS also invalidated the line the caller
    // spins on (done1) and the read-mostly counts (n0/n1) -- a cross-CCD round trip per chunk on top of the claim itself.
    // The heartbeat no longer needs its own per-chunk RMW: progress = claims + finished chunks (run_steal).
    struct alignas(64) PaddedInt { std::atomic<int> v{0}; };
    // formhp-cputuer-1027: ONE claim queue per pool (per CCD) and phase instead of one for all: pool p's queue holds the
    // chunks of the rows pool p OWNS (pool_bounds: the row space of every item split by pool capacity). A worker claims from
    // its own pool's queue first and steals from the others' only when it ran dry, so a row the warm-up read into CCD p's
    // L3 (split mode reads exactly pool p's rows into CCD p) is computed on CCD p -- before, any thread of any CCD claimed
    // any chunk, and a split read sat half in the wrong L3 (boot self-test formb69: split saved -7.0 us/expert, so the
    // warm-up read every expert into BOTH L3s: per_ccd, 137 instead of 85 us read per expert).
    static constexpr int kQ = 8;
    struct alignas(64) PaddedWord { std::atomic<uint64_t> v{0}; };
    struct alignas(64) PaddedN { std::atomic<uint32_t> v{0}; };
    struct Steal {
        PaddedWord claim0[kQ];                     // per queue: (generation << 32 | next chunk); [0] carries the generation
        PaddedWord claim1[kQ];
        alignas(64) std::atomic<int> done1{0};
        PaddedN n0[kQ], n1[kQ];                    // read-mostly: written by the caller only while the claim words are closed
        alignas(64) std::atomic<int> nq{1};        // queues of the current run (written only while the words are closed)
        int n1_total = 0;
        uint32_t gen = 0;                          // caller-side copy of the current generation
        std::vector<Slice> ch0[kQ], ch1[kQ];       // phase-0 / phase-1 chunks per queue, item-major
        std::vector<int> need0;                    // phase-0 chunks per item
        std::unique_ptr<PaddedInt[]> done0;        // phase-0 chunks finished per item, one line each
        int cap_items = 0;
        const Item* items = nullptr;
        // instruments (formhp_group_steal_stats)
        alignas(64) std::atomic<uint64_t> runs{0}, run_ns{0}, run_ns_max{0}, chunks_caller{0}, chunks_workers{0}, wait_ns{0}, prep_ns{0};
        std::atomic<uint64_t> protocol_errors{0};   // runs refused because a done count overshot (must stay 0)
        std::atomic<int> broken{0};
        // formhp-cpucost-1026: workers that held SCHED_FIFO while claiming (runs x workers), refusals (errno of the last)
        alignas(64) std::atomic<uint64_t> rt_raises{0};
        std::atomic<uint64_t> rt_duty_skips{0};   // visits computed as SCHED_OTHER because of the duty bound (rt_enter)
        std::atomic<int> rt_refused{0};           // != 0: pthread_setschedparam refused (that errno); no further attempts
        // formhp-doorspin-1027: pthread_setschedparam calls of the pool threads (raises + drops; with FIFO held across the runs
        // of a decode window a few per worker and window, not two per visit) and the threads holding FIFO now
        RtCounters rt;
    } st;
    // cpu-input-1228: a run cut along the experts' input (run_along). The claim words, the counters and who writes when are those of the
    // stealing run above; the lists and the sums are read and written only by whoever holds a claimed piece.
    struct Cut { int item, mat, u0, u1; };
    struct Along {
        PaddedWord claim[4];                       // a step: (generation << 32 | next piece); [0] carries the generation
        PaddedN n[4];
        std::vector<Cut> cut[4];
        std::unique_ptr<PaddedInt[]> done;         // [4][items] units of a step that are finished
        std::vector<int> units;                    // [4][items] units it has
        int cap_items = 0, n_items = 0, threads = 0;
        alignas(64) std::atomic<int> last{0};      // units of the last step that are finished, all items
        int last_total = 0;
        const Item* items = nullptr;
        std::unique_ptr<float, void (*)(void*)> sums{nullptr, std::free};   // every thread's part of every item, on lines of its own
        size_t cap_sums = 0;
        std::vector<size_t> off, part;             // [2][items]: where the parts of a stage begin, the floats of ONE thread's part
        std::vector<uint8_t> took;                 // [2][items][2 matrices][threads]: this thread has sums there
        alignas(64) std::atomic<uint64_t> runs{0};
        std::atomic<int> broken{0};
    } al;
    std::vector<int> tbase;                        // the first number of each pool's threads (the caller's is the last of all)
    // formhp-cpucold2: the door's heartbeat word while a door request runs (set/cleared by the caller under run_mu, written
    // only by the caller thread = the poller thread): ticked whenever the run made progress, so the GPU's DONE wait can
    // tell a SLOW request (beat advances) from a stuck or dead poller (beat stands). Null outside door requests.
    uint64_t* run_beat = nullptr;
    // formhp-cpuwarm-1026: the CPU warm-up's stop word and its participant count (the job itself lives in the door adapter,
    // see `Warm`). warm_id != the job's id = stop; every entry that runs work on the pools stores 0 here first (warm_halt), so
    // a warm-up never overlaps a run or a quiescing launch for longer than one expert row / one 4 KiB read.
    alignas(64) std::atomic<uint64_t> warm_id{0};
    alignas(64) std::atomic<int> warm_busy{0};
    // formhp-cputuer-1027: the stealing run's per-pool worker context (publish(steal_worker, &pctx[p])) and the home queue of
    // the CALLER thread per cpu (formhp_group_set_cpu_home; -1 / unknown cpu = queue 0)
    struct PoolCtx { Group* g; int pool; };
    std::vector<PoolCtx> pctx;
    std::vector<int> home_of_cpu;
};

// formhp-cputuer-1027: the rows [b[p], b[p+1]) of an item's phase that pool p owns: the row space cut by pool capacity
// (cap[p] <= 0 = the pool owns nothing), whole rows, down (quant 2) row pairs. The stealing run queues pool p's chunks from
// exactly these rows and the warm-up's split read reads exactly these rows into pool p's L3: ONE function, so the two agree.
inline void pool_bounds(int rows, int quant, const double* cap, int np, int* b) {
    double tot = 0;
    for (int p = 0; p < np; ++p) tot += cap[p] > 0 ? cap[p] : 0.0;
    b[0] = 0;
    if (tot <= 0) {   // no capacity anywhere: pool 0 owns everything
        for (int p = 1; p <= np; ++p) b[p] = rows;
        return;
    }
    double acc = 0;
    for (int p = 0; p < np; ++p) {
        acc += cap[p] > 0 ? cap[p] : 0.0;
        const int cut = acc >= tot ? rows : std::min(rows, (int) std::lround((double) rows * acc / tot / quant) * quant);
        b[p + 1] = std::max(cut, b[p]);
    }
}

inline void warm_halt(Group* g) { g->warm_id.store(0, std::memory_order_seq_cst); }

inline void beat_tick(uint64_t* beat) {
    if (beat != nullptr) __atomic_store_n(beat, __atomic_load_n(beat, __ATOMIC_RELAXED) + 1, __ATOMIC_RELAXED);
}

void barrier_wait(Group* g, int participants) {
    const unsigned s = g->bar_sense.load(std::memory_order_acquire);
    if (g->bar_arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == participants) {
        g->bar_arrived.store(0, std::memory_order_relaxed);
        g->bar_sense.store(s + 1, std::memory_order_release);
    } else {
        unsigned it = 0;
        while (g->bar_sense.load(std::memory_order_acquire) == s) {
            _mm_pause();
            if ((++it & 255) == 0) sched_yield();
        }
    }
}

// Activation record size / quantiser of the kernel path in force.
// W4A16 (kernel 2, and 3 on ggml-i4 blocks): the record IS the fp32 activation row (no quantisation; a plain copy).
inline size_t act_bytes(int kernel, int n) {
    if (kernel_w16(kernel)) return (size_t) n * sizeof(float);
    return kernel ? (size_t) (n / QK_NVFP4) * PREP_BLK : (size_t) (n / QK8_0) * sizeof(block_q8_0);
}
inline void quant_act(int kernel, const float* x, int n, uint8_t* dst) {
    if (kernel_w16(kernel)) std::memcpy(dst, x, (size_t) n * sizeof(float));
    else if (kernel) quantize_prep(x, n, dst);
    else quantize_q8_0(x, n, (block_q8_0*) dst);
}
inline void gu_any(const Knobs& kn, const Item& it, const void* const* act, float* const* ff, int r0, int r1) {
    if (fmt_ext(it.pad)) {   // formhp-expfmt-gguf-1030: ggml-typed rows -> the external kernel (fp32 records)
        const size_t rbg = gate_row_bytes(it.pad, it.n_embd), rbu = up_row_bytes(it.pad, it.n_embd);
        g_ext.gu(fmt_type(it.pad, 0), it.gu, rbg, fmt_type(it.pad, 1), it.gu + (size_t) it.n_ff * rbg, rbu, it.n_embd,
                 (const float* const*) act, it.nt, ff, r0, r1, ext_arith(it.pad));
        return;
    }
    if (fmt_q4(it.pad)) {   // formhp-awqway-1031: the group formats' q4w16 rows -> the W4A16 driver with their decoder
        const size_t gr = w16_row_bytes(it.pad, it.n_embd);
        q4_dispatch(it.pad, [&](auto dec) {
            w16_gu_rows<decltype(dec)>(it.gu, gr, (size_t) it.n_ff * gr, it.n_embd, it.sg, it.su, act, it.nt, ff, r0, r1, kn.pf,
                                       kn.r1_min_nt);
        });
        return;
    }
    const size_t gu_row = (size_t) (it.n_embd / QK_NVFP4) * sizeof(block_nvfp4);
    if (kn.kernel == KERNEL_W4A16_I4)
        w16_gu_rows<DecI4>(it.gu, gu_row, (size_t) it.n_ff * gu_row, it.n_embd, it.sg, it.su, act, it.nt, ff, r0, r1, kn.pf, kn.r1_min_nt);
    else if (kn.kernel == KERNEL_W4A16)
        w16_gu_rows<DecNvfp4>(it.gu, gu_row, (size_t) it.n_ff * gu_row, it.n_embd, it.sg, it.su, act, it.nt, ff, r0, r1, kn.pf, kn.r1_min_nt);
    else if (kn.kernel)
        fast_gu_rows(it.gu, gu_row, (size_t) it.n_ff * gu_row, it.n_embd, it.sg, it.su, act, it.nt, ff, r0, r1, kn.pf, kn.r1_min_nt);
    else
        nvfp4_256_gu_rows(it.gu, gu_row, (size_t) it.n_ff * gu_row, it.n_embd, it.sg, it.su, act, it.nt, ff, r0, r1);
}
inline void down_any(const Knobs& kn, const Item& it, const void* const* act, float* const* out, int r0, int r1) {
    if (fmt_ext(it.pad)) {   // formhp-expfmt-gguf-1030
        g_ext.down(fmt_type(it.pad, 2), it.down, down_row_bytes(it.pad, it.n_ff), it.n_ff, (const float* const*) act, it.nt, out, r0,
                   r1, it.sd, ext_arith(it.pad));
        return;
    }
    if (fmt_q4(it.pad)) {   // formhp-awqway-1031
        const size_t dr = w16_row_bytes(it.pad, it.n_ff);
        q4_dispatch(it.pad, [&](auto dec) {
            w16_down_rows<decltype(dec)>(it.down, dr, it.n_ff, it.sd, act, it.nt, out, r0, r1, kn.pf, kn.r1_min_nt);
        });
        return;
    }
    const size_t rb = (size_t) (it.n_ff / QK_NVFP4) * sizeof(block_nvfp4);
    if (kn.kernel == KERNEL_W4A16_I4)
        w16_down_rows<DecI4>(it.down, rb, it.n_ff, it.sd, act, it.nt, out, r0, r1, kn.pf, kn.r1_min_nt);
    else if (kn.kernel == KERNEL_W4A16)
        w16_down_rows<DecNvfp4>(it.down, rb, it.n_ff, it.sd, act, it.nt, out, r0, r1, kn.pf, kn.r1_min_nt);
    else if (kn.kernel)
        fast_down_rows(it.down, rb, it.n_ff, it.sd, act, it.nt, out, r0, r1, kn.pf, kn.r1_min_nt);
    else
        nvfp4_256_down_rows(it.down, rb, it.n_ff, it.sd, act, it.nt, out, r0, r1);
}

struct PhaseCtx {
    Group* g;
    const Item* items;
    int phase;
    std::vector<std::vector<Slice>> per_thread;   // flattened over all pools: index = pool offset + tid
    std::vector<int> base;                        // first flat index of each pool
    const std::vector<std::vector<const void*>>* act;
    const std::vector<std::vector<float*>>* ff;
    const std::vector<std::vector<float*>>* outp;
    const CopyItem* cp = nullptr;                 // set: the phase copies rows instead of computing
    // fused run only
    std::vector<std::vector<Slice>> per_thread1;  // phase-1 slices
    int participants = 0;
    bool fused = false;
};

struct PoolRun { PhaseCtx* pc; int pool; };

void copy_slice(const PhaseCtx& pc, const Slice& s) {   // placement: the thread that copies a row is the first to touch its pages
    const Item& it = pc.items[s.item];
    const size_t gu_row = gate_row_bytes(it.pad, it.n_embd), up_row = up_row_bytes(it.pad, it.n_embd);   // expfmt-gguf: per format
    const CopyItem& c = pc.cp[s.item];
    if (pc.phase == 0) {
        std::memcpy(c.dst_gu + (size_t) s.r0 * gu_row, c.src_gu + (size_t) s.r0 * gu_row, (size_t) (s.r1 - s.r0) * gu_row);
        const size_t up = (size_t) it.n_ff * gu_row;
        std::memcpy(c.dst_gu + up + (size_t) s.r0 * up_row, c.src_gu + up + (size_t) s.r0 * up_row, (size_t) (s.r1 - s.r0) * up_row);
    } else {
        const size_t dr = down_row_bytes(it.pad, it.n_ff);
        std::memcpy(c.dst_down + (size_t) s.r0 * dr, c.src_down + (size_t) s.r0 * dr, (size_t) (s.r1 - s.r0) * dr);
    }
}

void phase_worker(int tid, void* vp) {
    PoolRun* pr = (PoolRun*) vp;
    PhaseCtx& pc = *pr->pc;
    const int flat = pc.base[pr->pool] + tid;
    const Knobs& kn = pc.g->kn;
    if (pc.fused) {
        // phase 0: gate/up + SiLU*mul into the shared ff arena
        for (const Slice& s : pc.per_thread[flat])
            gu_any(kn, pc.items[s.item], (*pc.act)[s.item].data(), (*pc.ff)[s.item].data(), s.r0, s.r1);
        barrier_wait(pc.g, pc.participants);   // every row of every ff is final now
        // phase 1: this thread re-quantises the ff of the items it will read (<= nt*n_ff floats, ~1 us) and runs down
        thread_local std::vector<uint8_t> prep;
        thread_local std::vector<const void*> act;
        for (const Slice& s : pc.per_thread1[flat]) {
            const Item& it = pc.items[s.item];
            const size_t ab = act_bytes(kn.kernel, it.n_ff), need = (size_t) it.nt * ab;
            if (prep.size() < need) prep.resize(need);
            uint8_t* base = prep.data();
            act.resize(it.nt);
            const float* ffb = (*pc.ff)[s.item][0];
            for (int t = 0; t < it.nt; ++t) {
                quant_act(kn.kernel, ffb + (size_t) t * it.n_ff, it.n_ff, base + t * ab);
                act[t] = base + t * ab;
            }
            down_any(kn, it, act.data(), (*pc.outp)[s.item].data(), s.r0, s.r1);
        }
        return;
    }
    for (const Slice& s : pc.per_thread[flat]) {
        if (pc.cp) { copy_slice(pc, s); continue; }
        const Item& it = pc.items[s.item];
        if (pc.phase == 0) gu_any(kn, it, (*pc.act)[s.item].data(), (*pc.ff)[s.item].data(), s.r0, s.r1);
        else down_any(kn, it, (*pc.act)[s.item].data(), (*pc.outp)[s.item].data(), s.r0, s.r1);
    }
}

// shares of every thread of every pool (capacity snapshot taken once per run; parked pools get 0)
void thread_shares(Group* g, PhaseCtx& pc, std::vector<double>& cap, std::vector<double>& shares) {
    { std::lock_guard<std::mutex> lk(g->cap_mu); cap = g->capacity; }
    for (size_t p = 0; p < g->pools.size(); ++p) {
        pc.base.push_back((int) shares.size());
        for (int t = 0; t < g->pools[p]->nthreads; ++t)
            shares.push_back(cap[p] > 0 ? cap[p] / g->pools[p]->nthreads : 0.0);
    }
}

void launch_all(Group* g, PhaseCtx& pc, const std::vector<double>& cap, void (*worker)(int, void*)) {
    std::vector<PoolRun> runs(g->pools.size());
    for (size_t p = 0; p < g->pools.size(); ++p) {
        runs[p] = {&pc, (int) p};
        if (cap[p] > 0) g->pools[p]->launch(worker, &runs[p]);
    }
    for (size_t p = 0; p < g->pools.size(); ++p) {
        if (cap[p] <= 0) continue;
        if (g->run_beat == nullptr) { g->pools[p]->wait(); continue; }
        Pool* pl = g->pools[p];   // a door request: tick the heartbeat whenever a worker finished (progress = alive)
        int last = -1;
        unsigned it = 0;
        for (;;) {
            const int now = pl->pending.load(std::memory_order_acquire);
            if (now == 0) break;
            if (now != last) { last = now; beat_tick(g->run_beat); }
            _mm_pause();
            if ((++it & 255) == 0) sched_yield();
        }
    }
}

void run_phase(Group* g, const Item* items, int n, int phase, const std::vector<std::vector<const void*>>& act,
               const std::vector<std::vector<float*>>& ff, const std::vector<std::vector<float*>>& outp,
               const CopyItem* cp = nullptr) {
    PhaseCtx pc{g, items, phase, {}, {}, &act, &ff, &outp, cp};
    std::vector<double> cap, shares;
    thread_shares(g, pc, cap, shares);
    plan_split(items, n, phase, shares.data(), (int) shares.size(), pc.per_thread);
    launch_all(g, pc, cap, phase_worker);
}

// Activation tables handed in by the caller (formhp-cpucost-1026, the door adapter): act_ext[i][t] = the prepared record of
// token t of item i, in the format of the group's kernel knob (quant_act). A token several items share is quantised
// ONCE by the caller (Basalt: one activation per token, the jobs point at it) instead of once per item here.
using ActExt = const void* const* const*;

// Per call: quantise the activations of every item (or take act_ext), size the shared ff arena (scratch reused).
void run_prepare(Group* g, const Item* items, int n, ActExt act_ext = nullptr) {
    g->x_off.assign(n, 0); g->ff_off.assign(n, 0);
    size_t xt = 0, ft = 0;
    for (int i = 0; i < n; ++i) {
        g->x_off[i] = xt; g->ff_off[i] = ft;
        xt += (size_t) items[i].nt * ((act_bytes(g->kn.kernel, items[i].n_embd) + 31) & ~(size_t) 31);
        ft += (size_t) items[i].nt * items[i].n_ff;
    }
    if (g->xarena.size() < xt) g->xarena.resize(xt);
    if (g->ffarena.size() < ft) g->ffarena.resize(ft);
    g->act0.resize(n); g->ffp.resize(n); g->outp.resize(n);
    for (int i = 0; i < n; ++i) {
        const Item& it = items[i];
        const size_t ab = (act_bytes(g->kn.kernel, it.n_embd) + 31) & ~(size_t) 31;
        g->act0[i].clear(); g->ffp[i].clear(); g->outp[i].clear();
        for (int t = 0; t < it.nt; ++t) {
            if (act_ext != nullptr) {
                g->act0[i].push_back(act_ext[i][t]);
            } else {
                uint8_t* dst = g->xarena.data() + g->x_off[i] + t * ab;
                quant_act(g->kn.kernel, it.x + (size_t) t * it.n_embd, it.n_embd, dst);
                g->act0[i].push_back(dst);
            }
            g->ffp[i].push_back(g->ffarena.data() + g->ff_off[i] + (size_t) t * it.n_ff);
            g->outp[i].push_back(it.out + (size_t) t * it.n_embd);
        }
    }
}

// ONE launch per call: phase 0, spin barrier, phase 1. Saves a full wake/complete round trip and the caller-side
// re-quantisation between the phases (at T=1 the two round trips were ~half of the call).
int run_fused(Group* g, const Item* items, int n, ActExt act_ext = nullptr) {
    run_prepare(g, items, n, act_ext);
    PhaseCtx pc{g, items, 0, {}, {}, &g->act0, &g->ffp, &g->outp, nullptr};
    pc.fused = true;
    std::vector<double> cap, shares;
    thread_shares(g, pc, cap, shares);
    plan_split(items, n, 0, shares.data(), (int) shares.size(), pc.per_thread);
    plan_split(items, n, 1, shares.data(), (int) shares.size(), pc.per_thread1);
    for (size_t p = 0; p < g->pools.size(); ++p) if (cap[p] > 0) pc.participants += g->pools[p]->nthreads;
    launch_all(g, pc, cap, phase_worker);
    return 0;
}

// ---------------------------------------------------------------------------------------------------------------
// formhp-cpucold2-1026: the STEALING run (Knobs::steal = 1, default).
//
// Why. Measured on boot ..._1026_094751 (24 FORMHP-GRAPHCLOCK lines x the ROUND cold_counts, least squares): the door's
// AVX2 call costs ~730 us per NON-EMPTY request + ~25 us per unique cold expert -- a fixed stall, not bandwidth. The
// fused run hands every pinned worker a static slice and waits at a barrier for all of them; a worker whose cpu is
// shared with any runnable thread (swap staging, Python spin loops, the container's own processes on cpus 0-7) waits a whole
// scheduler slice and the request with it. Reproduced on CPU (4 workers, real expert, T=1, C-timed): 84 us median
// alone, 441-592 us with ONE spinning thread on ONE worker cpu, p10 unchanged.
//
// What. Both phases are cut into chunks of ~chunk_bytes of weights (whole rows; down: row pairs); every participant
// CLAIMS chunks with one CAS on a generation-tagged word (capy-flash host_moe_executor: static slices + stealing + one
// barrier, Apache-2.0 -- the pattern, not the code). The caller (the door poller, SCHED_FIFO pinned) computes too, so
// a request completes even if no worker is on its cpu. Phase 1 of an item waits only for THAT item's phase-0 chunks
// (per-item counters instead of a barrier over threads); each thread re-quantises an item's ff once per run. The
// caller returns when every phase-1 chunk is done -- not when every worker returned. Per row the arithmetic is the
// fused run's (same kernels, same row ranges never split inside a row pair), so the result is bit-identical.
// ---------------------------------------------------------------------------------------------------------------
constexpr int kStealMaxItems = 4096;
// Run generations are PROCESS-wide, not per group: a thread's cached quantised ff is keyed by (generation, item), and
// the same calling thread may drive several groups (tests, per_pool doors, the eager engine) -- a per-group counter
// would let group B's run 1 reuse group A's run-1 cache.
std::atomic<uint32_t> g_steal_gen{0};
// test hook (formhp_steal_test_gap): the caller idles this long right before it opens a run's claim words -- widens the
// window in which a late worker of the previous run is still claiming (the formb19b deadline_done race, see run_steal).
std::atomic<uint64_t> g_steal_test_gap_ns{0};

inline bool steal_claim(std::atomic<uint64_t>& w, const std::atomic<uint32_t>& n, uint32_t gen, uint32_t& idx) {
    uint64_t cur = w.load(std::memory_order_acquire);
    for (;;) {
        if ((uint32_t) (cur >> 32) != gen) return false;
        const uint32_t i = (uint32_t) cur;
        if (i >= n.load(std::memory_order_relaxed)) return false;
        if (w.compare_exchange_weak(cur, cur + 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
            idx = i;
            return true;
        }
    }
}

// One participant's share of run `gen`: phase-0 chunks while there are any, then phase-1 chunks. Returns chunks done.
// formhp-cputuer-1027: per phase its HOME queue (its pool's rows) first, then the other queues in order (stealing).
uint64_t steal_work(Group* g, uint32_t gen, int home = 0) {
    Group::Steal& S = g->st;
    const Knobs kn = g->kn;
    uint64_t done = 0, waited = 0;
    uint32_t i;
    const int nq = std::max(1, std::min(Group::kQ, S.nq.load(std::memory_order_acquire)));
    if (home < 0 || home >= nq) home = 0;
    int kept = -1;                         // the item whose input the external kernel has in its form, in this thread and this phase
    for (int k = 0; k < nq; ++k) {
        const int q = (home + k) % nq;
        while (steal_claim(S.claim0[q].v, S.n0[q].v, gen, i)) {
            const Slice s = S.ch0[q][i];
            if (g_ext.keep != nullptr && kept != s.item) g_ext.keep(1), kept = s.item;
            gu_any(kn, S.items[s.item], g->act0[s.item].data(), g->ffp[s.item].data(), s.r0, s.r1);
            S.done0[s.item].v.fetch_add(1, std::memory_order_release);
            ++done;
        }
    }
    thread_local std::vector<uint8_t> prep;
    thread_local std::vector<const void*> act;
    thread_local uint64_t q_key = ~0ull;   // (gen, item) whose ff this thread has quantised
    kept = -1;
    for (int k = 0, q = home; k < nq; ++k, q = (home + k) % nq)
    while (steal_claim(S.claim1[q].v, S.n1[q].v, gen, i)) {
        const Slice s = S.ch1[q][i];
        const Item& it = S.items[s.item];
        if (S.done0[s.item].v.load(std::memory_order_acquire) < S.need0[s.item]) {
            const uint64_t t0 = now_ns();
            unsigned spins = 0;
            while (S.done0[s.item].v.load(std::memory_order_acquire) < S.need0[s.item]) {
                _mm_pause();
                // the holder runs on another cpu; the yield only matters if it does not (a same-cpu SCHED_FIFO peer)
                if ((++spins & 4095u) == 0) sched_yield();
            }
            waited += now_ns() - t0;
        }
        if (S.done0[s.item].v.load(std::memory_order_acquire) != S.need0[s.item]) S.broken.store(1, std::memory_order_relaxed);
        const uint64_t key = ((uint64_t) gen << 32) | (uint32_t) s.item;
        if (q_key != key) {
            const size_t ab = act_bytes(kn.kernel, it.n_ff), need = (size_t) it.nt * ab;
            if (prep.size() < need) prep.resize(need);
            act.resize(it.nt);
            const float* ffb = g->ffp[s.item][0];
            for (int t = 0; t < it.nt; ++t) {
                quant_act(kn.kernel, ffb + (size_t) t * it.n_ff, it.n_ff, prep.data() + t * ab);
                act[t] = prep.data() + t * ab;
            }
            q_key = key;
        }
        if (g_ext.keep != nullptr && kept != s.item) g_ext.keep(1), kept = s.item;
        down_any(kn, it, act.data(), g->outp[s.item].data(), s.r0, s.r1);
        S.done1.fetch_add(1, std::memory_order_acq_rel);
        ++done;
    }
    if (waited) S.wait_ns.fetch_add(waited, std::memory_order_relaxed);
    if (g_ext.keep != nullptr) g_ext.keep(0);
    return done;
}

// formhp-cpucost-1026: SCHED_FIFO while a worker CLAIMS AND COMPUTES chunks of a run (pthread_setschedparam on the
// worker itself; formhp-doorspin-1027: held across the idle spin of a decode window, see below). Why: a run waits for every claimed chunk, so a worker that the
// kernel preempts INSIDE a chunk (any SCHED_OTHER thread on its cpu: kcompactd, the rank threads -- all affinity 0-31 --,
// host daemons) stalls the whole door request for a scheduler slice; that tail, not the bandwidth, is what separates the
// door's mean per-request time from its median (CPU bench, 7 workers: median 454 us, mean 502-970 us for the same 6
// experts; the spread is runs whose p1wait jumped from 0 to 0.5-1.2 ms). The poller (the run's caller) is SCHED_FIFO
// already (FORMHP-DOOR-POLLER-SCHED policy=fifo). Only a PINNED worker is raised (an unpinned RT thread could share a cpu
// with another spinning RT participant); formhp-doorspin-1027: a worker gives FIFO back before it sleeps, so no cpu is held RT
// beyond the idle spin (<= spin_us) after the last run of a window, and never beyond the duty bound. Refused
// (EPERM: no CAP_SYS_NICE / RLIMIT_RTPRIO) -> rt_refused holds the errno and no further attempt is made: plain CFS.
// Duty bound: back-to-back runs (a long prefill served by the CPU tier) would keep a worker SCHED_FIFO for seconds and starve
// the per-cpu kernel threads of its cpu (kworker, ksoftirqd, RCU) until RT throttling. A worker that already held FIFO for
// more than kRtDutyMaxNs of the current kRtDutyWindowNs window computes the next runs as SCHED_OTHER until the window
// turns over, so every worker cpu leaves >= 20 % of each 10 ms to SCHED_OTHER.
// formhp-doorspin-1027: FIFO is HELD from the first visit of a decode window through the idle spin between its runs (see
// tl_rt_held at the pool): no pthread_setschedparam per visit. The bound is unchanged but now counts the WALL time FIFO was held
// (idle spin included, rt_account): a held worker gives FIFO back in its idle spin as soon as the window's 8 ms are used
// (rt_tick), at the latest before it sleeps (rt_drop), so the >= 20 %-per-10-ms guarantee for SCHED_OTHER still holds.
inline bool rt_enter(Group* g, int prio) {
    if (prio <= 0 || !tl_pinned || g->st.rt_refused.load(std::memory_order_relaxed) != 0) {
        rt_drop();   // switched off / refused while held: give it back now
        return false;
    }
    const uint64_t t = now_ns();
    rt_account(t);
    if (tl_rt_used > kRtDutyMaxNs) {
        rt_drop();
        g->st.rt_duty_skips.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (tl_rt_held && tl_rt_prio == prio) return true;   // held since an earlier run of this window: no syscall
    tl_rt_ctr = &g->st.rt;
    const int rc = rt_setsched(SCHED_FIFO, prio);
    g->st.rt.switches.fetch_add(1, std::memory_order_relaxed);
    if (rc != 0) {
        g->st.rt_refused.store(rc, std::memory_order_relaxed);
        rt_drop();
        return false;
    }
    if (!tl_rt_held) {
        tl_rt_held = 1;
        tl_rt_since = t;
        g->st.rt.held.fetch_add(1, std::memory_order_relaxed);
    }
    tl_rt_prio = prio;
    return true;
}
// Is there anything left to claim in run `gen`? (a late worker pays no scheduler syscalls for an empty visit)
inline bool steal_open(const Group::Steal& S, uint32_t gen) {
    const int nq = std::max(1, std::min(Group::kQ, S.nq.load(std::memory_order_acquire)));
    for (int q = 0; q < nq; ++q) {
        const uint64_t c0 = S.claim0[q].v.load(std::memory_order_acquire), c1 = S.claim1[q].v.load(std::memory_order_acquire);
        if (((uint32_t) (c0 >> 32) == gen && (uint32_t) c0 < S.n0[q].v.load(std::memory_order_relaxed)) ||
            ((uint32_t) (c1 >> 32) == gen && (uint32_t) c1 < S.n1[q].v.load(std::memory_order_relaxed)))
            return true;
    }
    return false;
}

void steal_worker(int /*tid*/, void* vp) {
    const Group::PoolCtx& pc = *(const Group::PoolCtx*) vp;
    Group* g = pc.g;
    const uint32_t gen = (uint32_t) (g->st.claim0[0].v.load(std::memory_order_acquire) >> 32);
    if (!steal_open(g->st, gen)) return;
    // formhp-doorspin-1027: FIFO stays held after the visit (the pool's idle spin books it and gives it back, rt_tick / rt_drop)
    const bool rt = rt_enter(g, g->kn.rt_prio);
    const uint64_t n = steal_work(g, gen, pc.pool);
    if (rt) g->st.rt_raises.fetch_add(1, std::memory_order_relaxed);
    if (n) g->st.chunks_workers.fetch_add(n, std::memory_order_relaxed);
}

void steal_cut(const Item& it, int item, int phase, int chunk_bytes, std::vector<Slice>& out, int r_begin = 0, int r_end = -1) {
    const int rows = r_end < 0 ? phase_rows(it, phase) : r_end;
    const size_t rb = phase_row_bytes(it, phase);
    int c = (int) std::max<size_t>(1, (size_t) chunk_bytes / std::max<size_t>(1, rb));
    if (phase == 1) c = std::max(2, c & ~1);   // down runs row pairs: a chunk never splits a pair
    if (fmt_ext(it.pad) && g_ext.align > 1)    // formhp-exl3-1121: whole row blocks of the external kernel (nearest, at least one)
        c = std::max(g_ext.align, (c + g_ext.align / 2) / g_ext.align * g_ext.align);
    for (int r = r_begin; r < rows; r += c) out.push_back({item, r, std::min(rows, r + c)});
}

// cpu-input-1228: pieces that fall in size: each is what is left of all spans over twice the threads, whole units of one span, one unit at the
// least (guided self-scheduling, Polychronopoulos and Kuck 1987). `each` = what a unit of the span costs beside the others'.
struct Span { int item, r0, r1; long long each; };
template <class Push>
void cut_falling(const std::vector<Span>& spans, int unit, int threads, Push&& push) {
    auto units = [unit](int r0, int r1) { return (long long) ((r1 + unit - 1) / unit - r0 / unit); };
    long long rest = 0;
    for (const Span& s : spans) rest += units(s.r0, s.r1) * s.each;
    for (const Span& s : spans)
        for (int r = s.r0; r < s.r1;) {
            const long long k = std::max(1ll, rest / (2ll * std::max(1, threads)) / s.each);
            const int e = (int) std::min((long long) s.r1, (r / unit + k) * unit);
            push(s, r, e);
            rest -= units(r, e) * s.each;
            r = e;
        }
}

// The pieces of ONE queue and phase for an external kernel with row blocks. Why. Such a kernel turns the activations into its own form (sign
// and scale, a Hadamard transform a 128 values, int16) at the head of every call. steal_cut makes a call a row block, so an EXL3 expert's
// input was turned 18 to 56 times over: a quarter of the time with one row, a third with two and more (one thread, DeepSeek-V4.1's and the
// 422B's geometry). With enough experts in a run a piece is a whole one, the input turned once a phase; the small pieces at the end keep the
// threads busy to the last. With one or two experts nothing changes. The kernel passes over an expert's rows once for every four tokens.
inline Span row_span(const Item* items, int i, int r0, int r1) { return {i, r0, r1, (long long) (items[i].nt + 3) / 4}; }
void steal_cut_falling(const std::vector<Span>& spans, int threads, std::vector<Slice>& out) {
    cut_falling(spans, fall_unit(), threads, [&](const Span& s, int r0, int r1) { out.push_back({s.item, r0, r1}); });
}

int group_run_locked(Group* g, const Item* items, int n, uint64_t* beat, ActExt act_ext);

constexpr uint64_t kStealClosed = 0xFFFFFFFFull;   // generation 0 (never a run's), next = UINT32_MAX: nothing to claim

int run_steal(Group* g, const Item* items, int n, ActExt act_ext = nullptr) {
    const uint64_t t0 = now_ns();
    Group::Steal& S = g->st;
    // formb19b deadline_done (seq 40178): the claim words were reopened AFTER n0/n1 had been raised to the new
    // run's counts. A late worker of the previous run that still held the previous generation (it entered steal_worker
    // after that run ended, or sat between its load of the claim word and of n) saw "(old gen, old count) < new count"
    // and its CAS on the still-old word SUCCEEDED: it computed a chunk of the NEW tables and counted it, the new run
    // counted the same chunk again -> done0 / done1 overshoot -> phase-1 claimers and the caller wait for an exact count
    // forever (the poller never publishes DONE: deadline_done), and a phase 1 that starts on the overshoot reads an
    // incomplete ff. Fix: CLOSE both words before anything of the new run is written. A closed word has generation 0,
    // which no run uses, so a CAS that expects any old (gen, idx) value fails, and a worker that reads the closed word
    // as its generation finds nothing to claim; n0/n1 and the tables change only while the words are closed.
    for (int q = 0; q < Group::kQ; ++q) {
        S.claim0[q].v.store(kStealClosed, std::memory_order_seq_cst);
        S.claim1[q].v.store(kStealClosed, std::memory_order_seq_cst);
    }
    if (S.cap_items < n) {   // grows only here, under run_mu, while no chunk of an older run is claimed-but-unfinished
        S.done0.reset(new Group::PaddedInt[(size_t) n]);
        S.cap_items = n;
    }
    run_prepare(g, items, n, act_ext);
    const uint64_t t1 = now_ns();
    std::vector<double> cap;
    { std::lock_guard<std::mutex> lk(g->cap_mu); cap = g->capacity; }
    // formhp-cputuer-1027: one queue per pool (pool_bounds rows), unless the pools outnumber the queues (then one queue)
    const int np = (int) g->pools.size();
    const int nq = (np >= 1 && np <= Group::kQ) ? np : 1;
    for (int q = 0; q < Group::kQ; ++q) { S.ch0[q].clear(); S.ch1[q].clear(); }
    S.need0.assign(n, 0);
    int b0[Group::kQ + 1], b1[Group::kQ + 1];
    // cpu-input-1228: external row blocks in falling pieces; the caller counts as one more thread of every queue
    const int unit = fall_unit();
    bool falling = g->kn.falling != 0 && unit > 1;
    for (int i = 0; falling && i < n; ++i) falling = fmt_ext(items[i].pad);
    std::vector<Span> sp0[Group::kQ], sp1[Group::kQ];
    for (int i = 0; i < n; ++i) {
        if (nq > 1) {
            pool_bounds(phase_rows(items[i], 0), 1, cap.data(), nq, b0);
            pool_bounds(phase_rows(items[i], 1), 2, cap.data(), nq, b1);
        } else {
            b0[0] = b1[0] = 0; b0[1] = phase_rows(items[i], 0); b1[1] = phase_rows(items[i], 1);
        }
        if (falling)   // (a row block that two queues share would be computed by both)
            for (int q = 1; q < nq; ++q)
                for (int* b : {b0, b1}) b[q] = std::min(b[nq], (b[q] + unit / 2) / unit * unit);
        int need = 0;
        for (int q = 0; q < nq; ++q) {
            if (falling) {
                if (b0[q] < b0[q + 1]) sp0[q].push_back(row_span(items, i, b0[q], b0[q + 1]));
                if (b1[q] < b1[q + 1]) sp1[q].push_back(row_span(items, i, b1[q], b1[q + 1]));
                continue;
            }
            const size_t before = S.ch0[q].size();
            steal_cut(items[i], i, 0, g->kn.chunk_bytes, S.ch0[q], b0[q], b0[q + 1]);
            need += (int) (S.ch0[q].size() - before);
            steal_cut(items[i], i, 1, g->kn.chunk_bytes, S.ch1[q], b1[q], b1[q + 1]);
        }
        S.need0[i] = need;
        S.done0[i].v.store(0, std::memory_order_relaxed);
    }
    if (falling)
        for (int q = 0; q < nq; ++q) {
            int threads = 1;
            for (int p = 0; p < np; ++p) if ((nq == 1 || p == q) && cap[p] > 0) threads += g->pools[p]->nthreads;
            steal_cut_falling(sp0[q], threads, S.ch0[q]);
            steal_cut_falling(sp1[q], threads, S.ch1[q]);
            for (const Slice& s : S.ch0[q]) S.need0[s.item] += 1;
        }
    S.items = items;
    S.done1.store(0, std::memory_order_relaxed);
    int n1 = 0;
    for (int q = 0; q < Group::kQ; ++q) {
        S.n0[q].v.store(q < nq ? (uint32_t) S.ch0[q].size() : 0u, std::memory_order_relaxed);
        S.n1[q].v.store(q < nq ? (uint32_t) S.ch1[q].size() : 0u, std::memory_order_relaxed);
        if (q < nq) n1 += (int) S.ch1[q].size();
    }
    S.n1_total = n1;
    S.nq.store(nq, std::memory_order_release);
    uint32_t gen = g_steal_gen.fetch_add(1, std::memory_order_relaxed) + 1;
    if (gen == 0) gen = g_steal_gen.fetch_add(1, std::memory_order_relaxed) + 1;   // 0 = "never claimed" (initial words)
    S.gen = gen;
    if (const uint64_t gap = g_steal_test_gap_ns.load(std::memory_order_relaxed)) {
        const uint64_t until = now_ns() + gap;
        while (now_ns() < until) _mm_pause();
    }
    // the workers read the generation from claim0[0]: it is opened LAST, so every other word already carries it
    for (int q = 0; q < nq; ++q) S.claim1[q].v.store((uint64_t) gen << 32, std::memory_order_release);
    for (int q = nq - 1; q >= 0; --q) S.claim0[q].v.store((uint64_t) gen << 32, std::memory_order_release);
    for (int p = 0; p < np; ++p)
        if (cap[p] > 0) g->pools[p]->publish(steal_worker, &g->pctx[p]);
    int home = 0;
    {
        const int cpu = sched_getcpu();
        if (cpu >= 0 && cpu < (int) g->home_of_cpu.size() && g->home_of_cpu[cpu] >= 0 && g->home_of_cpu[cpu] < nq) home = g->home_of_cpu[cpu];
    }
    const uint64_t mine = steal_work(g, gen, home);
    beat_tick(g->run_beat);
    unsigned it = 0;
    // progress (the heartbeat source) = claims + finished chunks of this run; read every 1024 pauses, no per-chunk RMW
    auto progress = [&]() -> uint64_t {
        uint64_t p = (uint64_t) S.done1.load(std::memory_order_relaxed);
        for (int q = 0; q < nq; ++q)
            p += (uint32_t) S.claim0[q].v.load(std::memory_order_relaxed) + (uint64_t) (uint32_t) S.claim1[q].v.load(std::memory_order_relaxed);
        for (int i = 0; i < n; ++i) p += (uint64_t) S.done0[i].v.load(std::memory_order_relaxed);
        return p;
    };
    uint64_t seen = progress();
    while (S.done1.load(std::memory_order_acquire) < n1) {   // only chunks some running participant has claimed are left
        _mm_pause();
        if ((++it & 1023) == 0) {
            const uint64_t p = progress();
            if (p != seen) { seen = p; beat_tick(g->run_beat); }   // progress = alive; a stuck run leaves the beat standing
            sched_yield();
        }
    }
    // a count above the plan is a broken claim protocol: refuse by name (TIER_ERR_KERNEL -> the door's CPU_TIER abort)
    // instead of publishing a partial that may have been computed from an incomplete ff
    const bool broken = S.done1.load(std::memory_order_acquire) != n1 || S.broken.exchange(0) != 0;
    const uint64_t dt = now_ns() - t0;
    S.runs.fetch_add(1, std::memory_order_relaxed);
    S.run_ns.fetch_add(dt, std::memory_order_relaxed);
    S.prep_ns.fetch_add(t1 - t0, std::memory_order_relaxed);
    if (dt > S.run_ns_max.load(std::memory_order_relaxed)) S.run_ns_max.store(dt, std::memory_order_relaxed);
    S.chunks_caller.fetch_add(mine, std::memory_order_relaxed);
    if (broken) {
        S.protocol_errors.fetch_add(1, std::memory_order_relaxed);
        return -2;
    }
    return 0;
}

// ---------------------------------------------------------------------------------------------------------------
// cpu-input-1228: a run cut along its experts' INPUT.
//
// Why. In a decode round the processor has one to three EXL3 experts a layer with one row each, and the 5090 waits for it. Cut into blocks of
// 128 output rows, DeepSeek-V4.1's expert has 18 pieces in its first GEMM: 16 threads take 16, two go on alone, the others wait (1.3 to 1.5 ms
// of thread time a run, FORMHP-GRAPHCLOCK door_p1wait_us); the 422B's second GEMM has 12. And every piece turns the whole input for itself and
// reads 640 bytes of every 11 KiB of the trellis, whose tiles lie input by input.
//
// What. tqLLM cuts such a matrix the other way (Apache-2.0, third_party/tqllm cpu_x3.hpp, x3_matmul_kslice and x3_finalize_band): a thread takes
// a stretch of the input, turns that alone, reads one unbroken piece of the trellis and adds to sums of its own over all rows of the output;
// at the end the threads' sums are added band by band. Four steps an expert:
//     0  stretches of the first GEMM's input (gate, up)      2  the same of the second GEMM, whose input is step 1's result
//     1  its bands closed, the activation                    3  its bands closed: the expert's rows
// The pieces fall in size (cut_falling), so the threads end together whatever their number. A piece waits for the step before of ITS expert;
// all of that step's pieces are taken by then, so the wait ends with the last of them. The order of the additions depends on who took what:
// the rounding of a sum of 32-bit floats differs from run to run, far below what the int16 activations cost.
// ---------------------------------------------------------------------------------------------------------------
constexpr int kAlongItems = 64, kAlongTok = 8, kAlongUnit = 16, kAlongBand = 128, kAlongHead = 16;   // (Head: floats in front of a matrix' sums)
constexpr size_t kAlongFloats = (size_t) 16 << 20;   // 64 MiB of sums: a run that needs more keeps its row blocks
static_assert(kAlongTok <= kAlongHead);

inline int along_mats(const Item& it, int stage) { return stage || ext_gate_absent(it.pad, it.n_embd) ? 1 : 2; }
inline int along_in(const Item& it, int stage) { return stage ? it.n_ff : it.n_embd; }
inline int along_out(const Item& it, int stage) { return stage ? it.n_embd : it.n_ff; }
inline size_t along_part(const Item& it, int stage) {   // floats of one thread's part: a matrix' head and its sums, token by token
    return (size_t) along_mats(it, stage) * (kAlongHead + (size_t) it.nt * along_out(it, stage));
}

bool along_fits(const Group* g, const Item* items, int n) {
    if (!g->kn.along || g_ext.slice == nullptr || g_ext.close == nullptr || n > kAlongItems) return false;
    size_t f = 0;
    const size_t threads = (size_t) g->tbase.back() + 1;
    for (int i = 0; i < n; ++i) {
        const Item& it = items[i];
        if (!fmt_ext(it.pad) || it.nt > kAlongTok || it.n_embd % kAlongBand || it.n_ff % kAlongBand) return false;
        f += threads * (along_part(it, 0) + along_part(it, 1));
    }
    return f <= kAlongFloats;
}

void along_piece(Group* g, int step, const Group::Cut& c, int me) {
    Group::Along& A = g->al;
    const Item& it = A.items[c.item];
    const int stage = step >> 1, mats = along_mats(it, stage), nt = it.nt, rows = along_out(it, stage);
    const int type = fmt_type(it.pad, stage ? 2 : 1);
    const uint8_t* run = stage ? it.down : it.gu;
    const size_t at = A.off[(size_t) stage * A.n_items + c.item], part = A.part[(size_t) stage * A.n_items + c.item];
    const size_t one = kAlongHead + (size_t) nt * rows;                                    // a matrix' share of a part
    uint8_t* took = A.took.data() + ((size_t) stage * A.n_items + c.item) * 2 * A.threads;   // [2][threads]
    if ((step & 1) == 0) {
        float* head = A.sums.get() + at + (size_t) me * part + (size_t) c.mat * one;
        float* acc[kAlongTok];
        for (int t = 0; t < nt; ++t) acc[t] = head + kAlongHead + (size_t) t * rows;
        uint8_t& mine = took[(size_t) c.mat * A.threads + me];
        const float* const* x = stage ? (const float* const*) g->ffp[c.item].data() : (const float* const*) g->act0[c.item].data();
        if (g_ext.slice(stage, c.mat, type, run, x, nt, c.u0, c.u1, acc, head, mine) != 0) A.broken.store(1, std::memory_order_relaxed);
        if (!mine) mine = 1;                               // (the line is everybody's: written once)
        return;
    }
    thread_local std::vector<const float*> parts;
    parts.resize((size_t) mats * nt * A.threads);
    float sums[2 * kAlongTok] = {};
    int np[2] = {0, 0};
    for (int m = 0; m < mats; ++m)
        for (int p = 0; p < A.threads; ++p) {
            if (!took[(size_t) m * A.threads + p]) continue;
            const float* head = A.sums.get() + at + (size_t) p * part + (size_t) m * one;
            for (int t = 0; t < nt; ++t) {
                parts[(size_t) (m * nt + t) * A.threads + np[m]] = head + kAlongHead + (size_t) t * rows;
                sums[m * nt + t] += head[t];
            }
            ++np[m];
        }
    float* const* out = stage ? g->outp[c.item].data() : g->ffp[c.item].data();
    if (g_ext.close(stage, type, run, nt, parts.data(), np, A.threads, sums, c.u0, c.u1, out, it.sd) != 0) A.broken.store(1, std::memory_order_relaxed);
}

// One participant's share of run `gen`, step by step. Returns the pieces it did.
uint64_t along_work(Group* g, uint32_t gen, int me) {
    Group::Along& A = g->al;
    uint64_t did = 0, waited = 0;
    for (int step = 0; step < 4; ++step) {
        uint32_t i;
        while (steal_claim(A.claim[step].v, A.n[step].v, gen, i)) {
            const Group::Cut c = A.cut[step][i];
            if (step > 0) {
                const size_t before = (size_t) (step - 1) * A.n_items + c.item;
                if (A.done[before].v.load(std::memory_order_acquire) < A.units[before]) {
                    const uint64_t t0 = now_ns();
                    unsigned spins = 0;
                    while (A.done[before].v.load(std::memory_order_acquire) < A.units[before]) {
                        _mm_pause();
                        if ((++spins & 4095u) == 0) sched_yield();   // (only matters if the holder shares this cpu)
                    }
                    waited += now_ns() - t0;
                }
            }
            along_piece(g, step, c, me);
            A.done[(size_t) step * A.n_items + c.item].v.fetch_add(c.u1 - c.u0, std::memory_order_acq_rel);
            if (step == 3) A.last.fetch_add(c.u1 - c.u0, std::memory_order_acq_rel);
            ++did;
        }
    }
    if (waited) g->st.wait_ns.fetch_add(waited, std::memory_order_relaxed);
    return did;
}

void along_worker(int tid, void* vp) {
    const Group::PoolCtx& pc = *(const Group::PoolCtx*) vp;
    Group* g = pc.g;
    Group::Along& A = g->al;
    const uint32_t gen = (uint32_t) (A.claim[0].v.load(std::memory_order_acquire) >> 32);
    bool open = false;   // (a late worker pays no scheduler calls for an empty visit)
    for (int s = 0; s < 4 && !open; ++s) {
        const uint64_t w = A.claim[s].v.load(std::memory_order_acquire);
        open = (uint32_t) (w >> 32) == gen && (uint32_t) w < A.n[s].v.load(std::memory_order_relaxed);
    }
    if (!open) return;
    const bool rt = rt_enter(g, g->kn.rt_prio);
    const uint64_t n = along_work(g, gen, g->tbase[(size_t) pc.pool] + tid);
    if (rt) g->st.rt_raises.fetch_add(1, std::memory_order_relaxed);
    if (n) g->st.chunks_workers.fetch_add(n, std::memory_order_relaxed);
}

int run_along(Group* g, const Item* items, int n, ActExt act_ext = nullptr) {
    const uint64_t t0 = now_ns();
    Group::Along& A = g->al;
    // the words are closed before anything of the new run is written (run_steal: a late worker of the run before must not claim of this one)
    for (int s = 0; s < 4; ++s) A.claim[s].v.store(kStealClosed, std::memory_order_seq_cst);
    if (A.cap_items < n) {
        A.done.reset(new Group::PaddedInt[(size_t) 4 * n]);
        A.cap_items = n;
    }
    run_prepare(g, items, n, act_ext);
    std::vector<double> cap;
    { std::lock_guard<std::mutex> lk(g->cap_mu); cap = g->capacity; }
    int active = 1;                                        // the caller computes, too
    for (size_t p = 0; p < g->pools.size(); ++p) if (cap[p] > 0) active += g->pools[p]->nthreads;
    A.items = items; A.n_items = n; A.threads = g->tbase.back() + 1;
    A.units.assign((size_t) 4 * n, 0);
    A.off.resize((size_t) 2 * n); A.part.resize((size_t) 2 * n);
    A.took.assign((size_t) 4 * n * A.threads, 0);
    size_t need = 0;
    std::vector<Span> spans;
    std::vector<int> mat;                                  // (of a span)
    for (int step = 0; step < 4; ++step) {
        const int stage = step >> 1;
        spans.clear(); mat.clear(); A.cut[step].clear();
        for (int i = 0; i < n; ++i) {
            const Item& it = items[i];
            const int mats = along_mats(it, stage), in = along_in(it, stage) / kAlongUnit, bands = along_out(it, stage) / kAlongBand;
            A.units[(size_t) step * n + i] = step & 1 ? bands : mats * in;
            A.done[(size_t) step * n + i].v.store(0, std::memory_order_relaxed);
            for (int m = 0; m < (step & 1 ? 1 : mats); ++m) {
                spans.push_back({(int) mat.size(), 0, step & 1 ? bands : in, (long long) 2 + it.nt});   // (two rows cost 1.2, four 1.9 times one)
                mat.push_back(i * 2 + m);
            }
            if ((step & 1) == 0) {
                A.off[(size_t) stage * n + i] = need;
                A.part[(size_t) stage * n + i] = along_part(it, stage);
                need += (size_t) A.threads * along_part(it, stage);
            }
        }
        cut_falling(spans, 1, active, [&](const Span& s, int u0, int u1) { A.cut[step].push_back({mat[s.item] / 2, mat[s.item] % 2, u0, u1}); });
        A.n[step].v.store((uint32_t) A.cut[step].size(), std::memory_order_relaxed);
    }
    if (A.cap_sums < need) {                               // (not written here: a page is touched first by who computes on it)
        A.sums.reset((float*) std::aligned_alloc(64, (need * sizeof(float) + 63) & ~(size_t) 63));
        A.cap_sums = A.sums ? need : 0;
        if (!A.sums) return run_steal(g, items, n, act_ext);
    }
    A.last_total = 0;
    for (int i = 0; i < n; ++i) A.last_total += A.units[(size_t) 3 * n + i];
    A.last.store(0, std::memory_order_relaxed);
    const uint64_t t1 = now_ns();
    uint32_t gen = g_steal_gen.fetch_add(1, std::memory_order_relaxed) + 1;
    if (gen == 0) gen = g_steal_gen.fetch_add(1, std::memory_order_relaxed) + 1;
    if (const uint64_t gap = g_steal_test_gap_ns.load(std::memory_order_relaxed)) {
        const uint64_t until = now_ns() + gap;
        while (now_ns() < until) _mm_pause();
    }
    for (int s = 3; s >= 0; --s) A.claim[s].v.store((uint64_t) gen << 32, std::memory_order_release);   // (the workers read the generation from [0])
    for (size_t p = 0; p < g->pools.size(); ++p)
        if (cap[p] > 0) g->pools[p]->publish(along_worker, &g->pctx[p]);
    const uint64_t mine = along_work(g, gen, A.threads - 1);
    beat_tick(g->run_beat);
    unsigned it = 0;
    uint64_t seen = ~0ull;
    while (A.last.load(std::memory_order_acquire) < A.last_total) {   // only pieces somebody has taken are left
        _mm_pause();
        if ((++it & 1023) == 0) {
            uint64_t p = (uint64_t) A.last.load(std::memory_order_relaxed);
            for (int i = 0; i < 4 * n; ++i) p += (uint64_t) A.done[i].v.load(std::memory_order_relaxed);
            if (p != seen) { seen = p; beat_tick(g->run_beat); }      // progress = alive; a stuck run leaves the beat standing
            sched_yield();
        }
    }
    const bool broken = A.last.load(std::memory_order_acquire) != A.last_total || A.broken.exchange(0) != 0;
    Group::Steal& S = g->st;                               // the clocks are the stealing run's: FORMHP-GRAPHCLOCK reads one set
    const uint64_t dt = now_ns() - t0;
    A.runs.fetch_add(1, std::memory_order_relaxed);
    S.runs.fetch_add(1, std::memory_order_relaxed);
    S.run_ns.fetch_add(dt, std::memory_order_relaxed);
    S.prep_ns.fetch_add(t1 - t0, std::memory_order_relaxed);
    if (dt > S.run_ns_max.load(std::memory_order_relaxed)) S.run_ns_max.store(dt, std::memory_order_relaxed);
    S.chunks_caller.fetch_add(mine, std::memory_order_relaxed);
    if (broken) S.protocol_errors.fetch_add(1, std::memory_order_relaxed);
    return broken ? -2 : 0;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// C ABI
// ---------------------------------------------------------------------------------------------------------------
extern "C" {

int formhp_item_size() { return (int) sizeof(Item); }

int formhp_nvfp4_fits(int n_embd, int n_ff) {
    return n_embd % QK_NVFP4 == 0 && n_ff % QK_NVFP4 == 0 && n_embd <= kMaxN && n_ff <= kMaxN;
}

// formhp-int4gil-1031: the checkpoint's native nibble codes -> ggml 64-value blocks (36 bytes: 4 scale bytes + 32 qs) in ONE pass,
// outside the GIL (ctypes). Replaces the ~12 torch ops of nvfp4_expert_layouts.native_to_ggml / int4_expert_layouts.native_to_ggml_i4
// (nibble stack, shifts, cat, repeat_interleave: ~20 passes over the 2.6 MiB expert with temporaries, each op a GIL round trip).
// Byte for byte the torch reference:  nib[c] = c even ? w[c/2] & 15 : w[c/2] >> 4;  block b of a row: sub s (0..3) byte i (0..7) =
// nib[64b+16s+i] | nib[64b+16s+8+i] << 4 at qs[8s+i];  scale bytes of block b: kind 0 = the next 4 raw bytes (NVFP4: four e4m3 scales
// of 16 values), kind 1/2/3 = fp16/bf16/fp32 scale of the 128-group b/2 widened to fp32 (INT4 g128: both 64-blocks of a group).
static inline float formhp_half_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16, exp = (h >> 10) & 0x1f, man = h & 0x3ffu, bits;
    if (exp == 0) {
        if (man == 0) bits = sign;
        else {  // subnormal: normalise
            int e = -1;
            do { e++; man <<= 1; } while (!(man & 0x400u));
            bits = sign | ((uint32_t)(127 - 15 - e) << 23) | ((man & 0x3ffu) << 13);
        }
    } else if (exp == 31) bits = sign | 0x7f800000u | (man << 13);
    else bits = sign | ((exp + (127 - 15)) << 23) | (man << 13);
    float f; memcpy(&f, &bits, 4); return f;
}

// returns 0 on success, -1 on a bad argument
int formhp_ggml_from_native(const uint8_t* w, int64_t rows, int64_t cols, const uint8_t* scales, int kind, uint8_t* out) {
    if (cols <= 0 || cols % 64 || rows < 0 || kind < 0 || kind > 3) return -1;
    const int64_t nb = cols / 64, wrow = cols / 2;
    const int64_t srow = kind == 0 ? cols / 16 : (cols / 128) * (kind == 3 ? 4 : 2);
    if (kind != 0 && cols % 128) return -1;
    for (int64_t r = 0; r < rows; r++) {
        const uint8_t* wr = w + r * wrow;
        const uint8_t* sr = scales + r * srow;
        uint8_t* o = out + r * nb * 36;
        for (int64_t b = 0; b < nb; b++, o += 36) {
            if (kind == 0) memcpy(o, sr + b * 4, 4);
            else {
                float f;
                const int64_t g = b >> 1;
                if (kind == 3) memcpy(&f, sr + g * 4, 4);
                else {
                    uint16_t h; memcpy(&h, sr + g * 2, 2);
                    if (kind == 1) f = formhp_half_to_f32(h);
                    else { uint32_t bits = (uint32_t) h << 16; memcpy(&f, &bits, 4); }
                }
                memcpy(o, &f, 4);
            }
            // values 64b..64b+63 live in w bytes 32b..32b+31 (value 2j low nibble, 2j+1 high nibble of byte j)
            const uint8_t* wb = wr + b * 32;
            uint8_t nib[64];
            for (int j = 0; j < 32; j++) { nib[2 * j] = wb[j] & 0xF; nib[2 * j + 1] = wb[j] >> 4; }
            uint8_t* qs = o + 4;
            for (int s = 0; s < 4; s++)
                for (int i = 0; i < 8; i++) qs[8 * s + i] = (uint8_t)(nib[16 * s + i] | (nib[16 * s + 8 + i] << 4));
        }
    }
    return 0;
}

// Activation quantiser exposed for tests: x[n] -> q8[n/32 * 34 bytes].
void formhp_quantize_q8_0(const float* x, int n, uint8_t* q8) { quantize_q8_0(x, n, (block_q8_0*) q8); }

// Single-thread direct calls (no pool): used by tests and as the 1-core fallback.
void formhp_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su,
                    const uint8_t* q8, size_t q8_stride, int nt, float* ff, int ff_stride, int r0, int r1) {
    std::vector<const void*> a(nt); std::vector<float*> f(nt);
    for (int t = 0; t < nt; ++t) { a[t] = q8 + (size_t) t * q8_stride; f[t] = ff + (size_t) t * ff_stride; }
    nvfp4_256_gu_rows(blob, gu_row, up_off, n, sg, su, a.data(), nt, f.data(), r0, r1);
}
void formhp_down_rows(const uint8_t* w, size_t row_bytes, int n, float sd, const uint8_t* q8, size_t q8_stride, int nt,
                      float* out, int out_stride, int r0, int r1) {
    std::vector<const void*> a(nt); std::vector<float*> o(nt);
    for (int t = 0; t < nt; ++t) { a[t] = q8 + (size_t) t * q8_stride; o[t] = out + (size_t) t * out_stride; }
    nvfp4_256_down_rows(w, row_bytes, n, sd, a.data(), nt, o.data(), r0, r1);
}

// formhp-cpuw4a16-1029: the W4A16 kernel, single thread (tests, the numerics harness, the boot self-test's reference).
// x: fp32 rows (stride in floats); pf / r1_min_nt as the knobs (they never change a bit of the result).
void formhp_gu_rows_f32(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, const float* x,
                        size_t x_stride, int nt, float* ff, int ff_stride, int r0, int r1, int pf, int r1_min_nt) {
    std::vector<const void*> a(nt); std::vector<float*> f(nt);
    for (int t = 0; t < nt; ++t) { a[t] = x + (size_t) t * x_stride; f[t] = ff + (size_t) t * ff_stride; }
    w16_gu_rows<DecNvfp4>(blob, gu_row, up_off, n, sg, su, a.data(), nt, f.data(), r0, r1, pf, r1_min_nt < 1 ? 1 : r1_min_nt);
}
void formhp_down_rows_f32(const uint8_t* w, size_t row_bytes, int n, float sd, const float* x, size_t x_stride, int nt,
                          float* out, int out_stride, int r0, int r1, int pf, int r1_min_nt) {
    std::vector<const void*> a(nt); std::vector<float*> o(nt);
    for (int t = 0; t < nt; ++t) { a[t] = x + (size_t) t * x_stride; o[t] = out + (size_t) t * out_stride; }
    w16_down_rows<DecNvfp4>(w, row_bytes, n, sd, a.data(), nt, o.data(), r0, r1, pf, r1_min_nt < 1 ? 1 : r1_min_nt);
}
// formhp-minachist-1029: the same kernel on ggml-i4 blocks (Knobs::kernel = KERNEL_W4A16_I4), single thread.
void formhp_gu_rows_f32_i4(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, const float* x,
                           size_t x_stride, int nt, float* ff, int ff_stride, int r0, int r1, int pf, int r1_min_nt) {
    std::vector<const void*> a(nt); std::vector<float*> f(nt);
    for (int t = 0; t < nt; ++t) { a[t] = x + (size_t) t * x_stride; f[t] = ff + (size_t) t * ff_stride; }
    w16_gu_rows<DecI4>(blob, gu_row, up_off, n, sg, su, a.data(), nt, f.data(), r0, r1, pf, r1_min_nt < 1 ? 1 : r1_min_nt);
}
void formhp_down_rows_f32_i4(const uint8_t* w, size_t row_bytes, int n, float sd, const float* x, size_t x_stride, int nt,
                             float* out, int out_stride, int r0, int r1, int pf, int r1_min_nt) {
    std::vector<const void*> a(nt); std::vector<float*> o(nt);
    for (int t = 0; t < nt; ++t) { a[t] = x + (size_t) t * x_stride; o[t] = out + (size_t) t * out_stride; }
    w16_down_rows<DecI4>(w, row_bytes, n, sd, a.data(), nt, o.data(), r0, r1, pf, r1_min_nt < 1 ? 1 : r1_min_nt);
}
// formhp-awqway-1031: the same kernel on q4w16 rows of format word ``fmt`` (bit 25), single thread; -1 = not a valid q4w16 word.
int formhp_gu_rows_f32_q4(int32_t fmt, const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, const float* x,
                          size_t x_stride, int nt, float* ff, int ff_stride, int r0, int r1, int pf) {
    if (!fmt_q4(fmt) || !q4_valid(fmt)) return -1;
    std::vector<const void*> a(nt); std::vector<float*> f(nt);
    for (int t = 0; t < nt; ++t) { a[t] = x + (size_t) t * x_stride; f[t] = ff + (size_t) t * ff_stride; }
    q4_dispatch(fmt, [&](auto dec) { w16_gu_rows<decltype(dec)>(blob, gu_row, up_off, n, sg, su, a.data(), nt, f.data(), r0, r1, pf, 1); });
    return 0;
}
int formhp_down_rows_f32_q4(int32_t fmt, const uint8_t* w, size_t row_bytes, int n, float sd, const float* x, size_t x_stride, int nt,
                            float* out, int out_stride, int r0, int r1, int pf) {
    if (!fmt_q4(fmt) || !q4_valid(fmt)) return -1;
    std::vector<const void*> a(nt); std::vector<float*> o(nt);
    for (int t = 0; t < nt; ++t) { a[t] = x + (size_t) t * x_stride; o[t] = out + (size_t) t * out_stride; }
    q4_dispatch(fmt, [&](auto dec) { w16_down_rows<decltype(dec)>(w, row_bytes, n, sd, a.data(), nt, o.data(), r0, r1, pf, 1); });
    return 0;
}
// formhp-awqway-1031: the row bytes of a format word (0 = not a format this library computes), for Python to check its geometry.
long long formhp_fmt_row_bytes(int32_t fmt, int n) {
    if (fmt_q4(fmt)) return q4_valid(fmt) && n % QK_NVFP4 == 0 ? (long long) w16_row_bytes(fmt, n) : 0;
    if (fmt_ext(fmt)) return (long long) ext_rb(fmt_type(fmt, ext_gate_absent(fmt, n) ? 1 : 0), n);   // nemochonk-1219: no gate -> the up rows' bytes
    return n % QK_NVFP4 == 0 ? (long long) blk_row_bytes(n) : 0;
}
// The kernel id the build defaults to (Knobs::kernel), so Python names it instead of assuming it.
int formhp_kernel_w4a16_id() { return KERNEL_W4A16; }
int formhp_kernel_w4a16_i4_id() { return KERNEL_W4A16_I4; }

// Pool group: pool p runs on cpus[offs[p] .. offs[p+1]), one thread per listed cpu, each pinned to its cpu.
// Whether the pin took is read back with formhp_group_probe_cpus.
void* formhp_group_create(int npools, const int* offs, const int* cpus) {
    Group* g = new Group();
    for (int p = 0; p < npools; ++p) {
        Pool* pool = new Pool();
        pool->start(std::vector<int>(cpus + offs[p], cpus + offs[p + 1]));
        g->pools.push_back(pool);
        g->capacity.push_back(1.0);
    }
    g->pctx.resize((size_t) npools);   // never resized again: workers hold pointers into it
    for (int p = 0; p <= npools; ++p) g->tbase.push_back(offs[p] - offs[0]);
    for (int p = 0; p < npools; ++p) g->pctx[(size_t) p] = Group::PoolCtx{g, p};
    // a worker cpu's home is its own pool; other cpus (the door poller) are set by formhp_group_set_cpu_home
    for (int p = 0; p < npools; ++p)
        for (int j = offs[p]; j < offs[p + 1]; ++j) {
            if (cpus[j] < 0) continue;
            if ((int) g->home_of_cpu.size() <= cpus[j]) g->home_of_cpu.resize((size_t) cpus[j] + 1, -1);
            g->home_of_cpu[(size_t) cpus[j]] = p;
        }
    return g;
}
// formhp-cputuer-1027: the stealing run's home queue of a CALLER on each cpu (home[cpu] = pool, -1 = queue 0): the door
// poller sits on an SMT sibling of a worker core, i.e. inside one CCD, and should claim that CCD's rows first. Only cpus
// without a home are set (a worker cpu keeps its pool). Under run_mu.
int formhp_group_set_cpu_home(void* h, const int* home, int n) {
    Group* g = (Group*) h;
    std::lock_guard<std::mutex> run_lk(g->run_mu);
    if (n < 0 || n > 4096) return -1;
    if ((int) g->home_of_cpu.size() < n) g->home_of_cpu.resize((size_t) n, -1);
    for (int c = 0; c < n; ++c)   // a worker cpu keeps its own pool (set at create)
        if (g->home_of_cpu[(size_t) c] < 0 && home[c] >= -1 && home[c] < (int) g->pools.size()) g->home_of_cpu[(size_t) c] = home[c];
    return 0;
}
void formhp_group_set_capacity(void* h, const double* cap) {
    Group* g = (Group*) h;
    std::lock_guard<std::mutex> lk(g->cap_mu);
    for (size_t p = 0; p < g->pools.size(); ++p) g->capacity[p] = cap[p];
}
void formhp_group_destroy(void* h) {
    Group* g = (Group*) h;
    warm_halt(g);
    for (Pool* p : g->pools) { p->join(); delete p; }
    delete g;
}
// Which cpu each thread actually runs on is read back by the caller via thread_cpus (sched_getcpu in the worker).
static void cpu_probe(int tid, void* v) { ((int*) v)[tid] = sched_getcpu(); }
int formhp_group_probe_cpus(void* h, int pool, int* out) {
    Group* g = (Group*) h;
    std::lock_guard<std::mutex> run_lk(g->run_mu);
    warm_halt(g);
    Pool* p = g->pools[pool];
    p->launch(cpu_probe, out);
    p->wait();
    return p->nthreads;
}

// Run a batch of expert items on the group. Phase 0 = gate/up + SiLU*mul, phase 1 = down; each phase is split over
// all threads of all pools with capacity > 0, evenly by bytes (shares = pool capacity / threads of the pool).
// Knobs: fuse=1 (default) = one launch for both phases; fuse=0 = two launches (A/B). kernel: see Knobs.
int formhp_group_run_beat(void* h, const Item* items, int n, uint64_t* beat);
int formhp_group_run(void* h, const Item* items, int n) { return formhp_group_run_beat(h, items, n, nullptr); }

// formhp-cpucold2: the same run, ticking `beat` (the door's heartbeat word, may be null) whenever it progresses.
int formhp_group_run_beat(void* h, const Item* items, int n, uint64_t* beat) {
    Group* g = (Group*) h;
    if (n <= 0) return 0;
    for (int i = 0; i < n; ++i)
        if (!fmt_fits(items[i].pad, items[i].n_embd, items[i].n_ff) || items[i].nt < 1) return -1;
    std::lock_guard<std::mutex> run_lk(g->run_mu);
    return group_run_locked(g, items, n, beat, nullptr);
}
}  // extern "C"

namespace {
// The run body under run_mu (formhp_group_run_beat, and the door adapter which takes run_mu itself because it prepares
// the activations in the format of the kernel knob in force -- a knob change must not fall between the two).
int group_run_locked(Group* g, const Item* items, int n, uint64_t* beat, ActExt act_ext) {
    warm_halt(g);   // formhp-cpuwarm-1026: a run never overlaps a warm-up (the door adapter halted it already; other callers here)
    struct BeatScope { Group* g; BeatScope(Group* gg, uint64_t* b) : g(gg) { g->run_beat = b; } ~BeatScope() { g->run_beat = nullptr; } } bs(g, beat);
    if (g->kn.steal && along_fits(g, items, n)) return run_along(g, items, n, act_ext);
    if (g->kn.steal && n <= kStealMaxItems) return run_steal(g, items, n, act_ext);
    if (g->kn.fuse) return run_fused(g, items, n, act_ext);
    run_prepare(g, items, n, act_ext);
    std::vector<std::vector<float*>> none(n);
    run_phase(g, items, n, 0, g->act0, g->ffp, none);
    const int kernel = g->kn.kernel;
    std::vector<std::vector<uint8_t>> fq(n);
    std::vector<std::vector<const void*>> act1(n);
    for (int i = 0; i < n; ++i) {
        const size_t ab = act_bytes(kernel, items[i].n_ff);
        fq[i].resize((size_t) items[i].nt * ab);
        for (int t = 0; t < items[i].nt; ++t) {
            quant_act(kernel, g->ffp[i][t], items[i].n_ff, fq[i].data() + t * ab);
            act1[i].push_back(fq[i].data() + t * ab);
        }
    }
    run_phase(g, items, n, 1, act1, g->ffp, g->outp);
    return 0;
}
}  // namespace

extern "C" {

void formhp_group_set_knobs(void* h, int spin_us, int fuse, int kernel, int pf_bytes, int r1_min_nt) {
    Group* g = (Group*) h;
    std::lock_guard<std::mutex> run_lk(g->run_mu);
    g->kn.fuse = fuse; g->kn.kernel = kernel; g->kn.pf = pf_bytes; g->kn.r1_min_nt = r1_min_nt < 1 ? 1 : r1_min_nt;
    for (Pool* p : g->pools) p->spin_ns.store(spin_us < 0 ? 0 : (uint64_t) spin_us * 1000ull);
}

// formhp-cpucold2-1026: stealing run on/off and its chunk size (bytes of weights per claim; <= 0 keeps the current).
void formhp_group_set_steal(void* h, int steal, int chunk_bytes) {
    Group* g = (Group*) h;
    std::lock_guard<std::mutex> run_lk(g->run_mu);
    g->kn.steal = steal ? 1 : 0;
    if (chunk_bytes > 0) g->kn.chunk_bytes = chunk_bytes;
}
// cpu-input-1228: how an external kernel's experts are cut (Knobs::falling, Knobs::along); < 0 keeps the current one.
void formhp_group_set_cuts(void* h, int falling, int along) {
    Group* g = (Group*) h;
    std::lock_guard<std::mutex> run_lk(g->run_mu);
    if (falling >= 0) g->kn.falling = falling ? 1 : 0;
    if (along >= 0) g->kn.along = along ? 1 : 0;
}
// Runs of the group that were cut along the input.
uint64_t formhp_group_along_runs(void* h) { return ((Group*) h)->al.runs.load(); }
// out[0..9] = runs, run_ns (sum), run_ns_max, prep_ns (sum: activation quantisation + chunk tables), chunks done by the
// caller, chunks done by pool workers, ns spent by phase-1 claimers waiting for an item's phase 0, protocol errors,
// (formhp-cpucost-1026) worker visits that held SCHED_FIFO, the errno of an RT refusal (0 = none), visits kept SCHED_OTHER
// by the RT duty bound, (formhp-doorspin-1027) pthread_setschedparam calls of the pool threads (raises + drops). Returns 12.
void formhp_steal_test_gap(uint64_t ns) { g_steal_test_gap_ns.store(ns); }
void formhp_pool_test_nap(uint64_t ns) { g_pool_test_nap_ns.store(ns); }
int formhp_group_steal_stats(void* h, uint64_t* out, int n) {
    Group::Steal& S = ((Group*) h)->st;
    const uint64_t v[12] = {S.runs.load(), S.run_ns.load(), S.run_ns_max.load(), S.prep_ns.load(), S.chunks_caller.load(),
                            S.chunks_workers.load(), S.wait_ns.load(), S.protocol_errors.load(), S.rt_raises.load(),
                            (uint64_t) S.rt_refused.load(), S.rt_duty_skips.load(), S.rt.switches.load()};
    for (int i = 0; i < n && i < 12; ++i) out[i] = v[i];
    return 12;
}

// formhp-cpucost-1026: SCHED_FIFO priority of the workers while they claim chunks of a stealing run (0 = off). A new
// value clears an earlier refusal, so the next run (or formhp_group_rt_selftest) tries again.
void formhp_group_set_rt(void* h, int prio) {
    Group* g = (Group*) h;
    std::lock_guard<std::mutex> run_lk(g->run_mu);
    g->kn.rt_prio = prio < 0 ? 0 : (prio > 99 ? 99 : prio);
    g->st.rt_refused.store(0);
}
// Boot self-test of the RT-in-run path: every pool thread tries SCHED_FIFO `prio` once and drops back to SCHED_OTHER.
// out[flat thread] = 1 raised, 0 not pinned (never raised), -errno refused. Returns the number of threads written (<= cap).
// No thread could be raised -> the group's rt_refused holds the errno (EPERM if none was reported): runs stay CFS.
namespace { struct RtProbe { int prio; int* out; }; }
static void rt_probe(int tid, void* v) {
    RtProbe* p = (RtProbe*) v;
    int r = 0;
    if (tl_pinned) {
        const int rc = rt_setsched(SCHED_FIFO, p->prio);
        if (rc == 0) { rt_leave(); r = 1; } else r = -rc;   // formhp-doorspin-1027: rt_leave also ends a held FIFO's bookkeeping
    }
    p->out[tid] = r;
}
// formhp-doorspin-1027 test hooks: fake = the scheduler calls succeed without a syscall (process-wide; see g_rt_test_fake);
// held = pool threads of the group that hold SCHED_FIFO right now.
void formhp_rt_test_fake(int on) { g_rt_test_fake.store(on ? 1 : 0); }
int formhp_group_rt_held(void* h) { return ((Group*) h)->st.rt.held.load(); }
int formhp_group_rt_selftest(void* h, int prio, int* out, int cap) {
    Group* g = (Group*) h;
    std::lock_guard<std::mutex> run_lk(g->run_mu);
    warm_halt(g);
    int k = 0, ok = 0, err = 0;
    for (Pool* pl : g->pools) {
        std::vector<int> buf((size_t) pl->nthreads, 0);
        if (prio > 0) {
            RtProbe pr{prio, buf.data()};
            pl->launch(rt_probe, &pr);
            pl->wait();
        }
        for (int t = 0; t < pl->nthreads; ++t) {
            if (buf[t] == 1) ++ok;
            else if (buf[t] < 0 && err == 0) err = -buf[t];
            if (k < cap) out[k++] = buf[t];
        }
    }
    if (prio > 0 && ok == 0) g->st.rt_refused.store(err != 0 ? err : EPERM);
    return k;
}

// Bench helper (no Python in the timed loop): runs nb batches of n_per items (items[b*n_per ..]) through
// formhp_group_run, `reps` times over the whole list; out_ns[2*b] = fastest run of batch b, out_ns[2*b+1] = mean.
// gap_us > 0: the caller sleeps that long before every timed call (workers may fall asleep: wake-up cost is measured). One warm-up pass is not timed. The door adapter calls formhp_group_run the same way (no Python either).
int formhp_group_bench(void* h, const Item* items, int n_per, int nb, int reps, double* out_ns, int gap_us) {
    for (int b = 0; b < nb; ++b) if (formhp_group_run(h, items + (size_t) b * n_per, n_per) != 0) return -1;
    std::vector<double> best(nb, 1e30), sum(nb, 0.0);
    for (int r = 0; r < reps; ++r)
        for (int b = 0; b < nb; ++b) {
            if (gap_us > 0) {   // idle between calls like a decode window between two layers (the GPU computes meanwhile)
                const uint64_t until = now_ns() + (uint64_t) gap_us * 1000ull;
                timespec ts{0, (long) gap_us * 1000};
                nanosleep(&ts, nullptr);
                while (now_ns() < until) {}
            }
            const uint64_t t0 = now_ns();
            formhp_group_run(h, items + (size_t) b * n_per, n_per);
            const double dt = (double) (now_ns() - t0);
            best[b] = std::min(best[b], dt);
            sum[b] += dt;
        }
    for (int b = 0; b < nb; ++b) { out_ns[2 * b] = best[b]; out_ns[2 * b + 1] = sum[b] / reps; }
    return 0;
}

// Copy experts into destination buffers with the same byte-balanced split the compute uses; the copying pool thread
// first-touches the pages. Items only carry geometry (n_embd, n_ff) for the planner.
int formhp_group_place(void* h, const CopyItem* cp, int n) {
    Group* g = (Group*) h;
    std::vector<Item> items(n);
    for (int i = 0; i < n; ++i) {
        std::memset(&items[i], 0, sizeof(Item));
        items[i].n_embd = cp[i].n_embd; items[i].n_ff = cp[i].n_ff; items[i].nt = 1; items[i].pad = cp[i].fmt;
        if (!fmt_fits(cp[i].fmt, cp[i].n_embd, cp[i].n_ff)) return -1;
    }
    std::vector<std::vector<const void*>> e0(n); std::vector<std::vector<float*>> e1(n);
    std::lock_guard<std::mutex> run_lk(g->run_mu);   // the pools serve one launcher at a time (a door run may be in flight)
    warm_halt(g);
    run_phase(g, items.data(), n, 0, e0, e1, e1, cp);
    run_phase(g, items.data(), n, 1, e0, e1, e1, cp);
    return 0;
}
int formhp_copyitem_size() { return (int) sizeof(CopyItem); }

// formhp-expfmt-gguf-1030: register the external row kernel (function pointers of the GGUF library: fgguf_gu_rows, fgguf_rows_dot,
// fgguf_row_bytes) and its arithmetic word (0 = llama.cpp's q8 activations, 1 = A16 measurement). Null pointers unregister.
void formhp_set_ext_kernel(void* gu, void* down, void* rb, int arith) {
    g_ext.gu = (ext_gu_fn) gu;
    g_ext.down = (ext_down_fn) down;
    g_ext.rb = (ext_rb_fn) rb;
    g_ext.arith = arith;
    g_ext.prompt = arith;     // .. a prompt's items by the same one, unless formhp_set_ext_prompt says otherwise
    g_ext.align = 1;          // a kernel names its row block AFTER it registered (formhp_set_ext_row_align)
    g_ext.slice = nullptr;    // .. and what it can do beside (formhp_set_ext_along)
    g_ext.close = nullptr;
    g_ext.keep = nullptr;     // (formhp_set_ext_keep)
    g_ext.fall = 1;           // (formhp_set_ext_fall)
}
// gguf-cpu16-1229: how the registered external kernel hears that a thread's next pieces share an input (ext_keep_fn); null = every piece has its own
void formhp_set_ext_keep(void* keep) { g_ext.keep = (ext_keep_fn) keep; }
// .. and the rows of its smallest falling piece, for a kernel without a row block of its own; <= 1 = pieces of one size
void formhp_set_ext_fall(int rows) { g_ext.fall = rows > 1 ? rows : 1; }
int formhp_ext_fall() { return g_ext.fall; }
// gguf-cpu16-1229: the arithmetic word the registered external kernel gets for a prompt's items (formhp_tier_run_prompt)
void formhp_set_ext_prompt(int arith) { g_ext.prompt = arith; }
// cpu-input-1228: the registered external kernel's way along the input (ext_slice_fn, ext_close_fn); null = none
void formhp_set_ext_along(void* slice, void* close) {
    g_ext.slice = (ext_slice_fn) slice;
    g_ext.close = (ext_close_fn) close;
}
// formhp-exl3-1121: the registered external kernel's output-row block (see ExtKernel.align); <= 1 = none
void formhp_set_ext_row_align(int align) { g_ext.align = align > 1 ? align : 1; }
int formhp_ext_row_align() { return g_ext.align; }
// The stealing run's cut of ONE item, for a test: slices (r0, r1) of ``phase`` at ``chunk_bytes`` into out (capacity cap pairs).
// Returns the number of slices or -1 if cap is too small.
int formhp_steal_cut(const Item* item, int phase, int chunk_bytes, int* out_slices, int cap) {
    std::vector<Slice> v;
    steal_cut(*item, 0, phase, chunk_bytes, v);
    if ((int) v.size() > cap) return -1;
    for (size_t i = 0; i < v.size(); ++i) { out_slices[2 * i] = v[i].r0; out_slices[2 * i + 1] = v[i].r1; }
    return (int) v.size();
}
// cpu-input-1228: the falling pieces of ``n`` items (whole experts, one queue of ``threads``), for a test: triples (item, r0, r1), as above.
int formhp_steal_cut_falling(const Item* items, int n, int phase, int threads, int* out, int cap) {
    std::vector<Span> sp;
    for (int i = 0; i < n; ++i) sp.push_back(row_span(items, i, 0, phase_rows(items[i], phase)));
    std::vector<Slice> v;
    steal_cut_falling(sp, threads, v);
    if ((int) v.size() > cap) return -1;
    for (size_t i = 0; i < v.size(); ++i) { out[3 * i] = v[i].item; out[3 * i + 1] = v[i].r0; out[3 * i + 2] = v[i].r1; }
    return (int) v.size();
}
int formhp_kernel_ext_id() { return KERNEL_EXT; }

// Planner exposed for the balance test: consumers with relative shares -> slices per consumer.
// out_counts[c] = number of slices of consumer c; slices (item,r0,r1) are written consumer after consumer into
// out_slices (capacity cap triples). Returns the total number of slices or -1 if cap is too small.
int formhp_plan_split(const Item* items, int n, int phase, const double* shares, int nc, int* out_counts,
                      int* out_slices, int cap) {
    std::vector<std::vector<Slice>> plan;
    plan_split(items, n, phase, shares, nc, plan);
    int k = 0;
    for (int c = 0; c < nc; ++c) {
        out_counts[c] = (int) plan[c].size();
        for (const Slice& s : plan[c]) {
            if (k >= cap) return -1;
            out_slices[3 * k] = s.item; out_slices[3 * k + 1] = s.r0; out_slices[3 * k + 2] = s.r1;
            ++k;
        }
    }
    return k;
}

}  // extern "C"

// ---------------------------------------------------------------------------------------------------------------
// New (WP15c): door adapter = the poller's FormhpCpuTierFn. One adapter per door; it owns the (layer, expert) -> ggml
// expert table (raw pointers into buffers the Python side keeps alive), turns ONE door request into a batched
// (rows, expert) run on its Group, and combines the routing weights:
//     out[r] = sum_j  w[r][j] * expert(ids[r][j])(x[r])        (ids[r][j] < 0 = not mine; j ascending per row)
// It runs on the poller thread, never calls into Python (no GIL) and holds the adapter mutex for the whole call, so
// register/unregister cannot free a buffer while it is read (they block for at most one call).
// ---------------------------------------------------------------------------------------------------------------
namespace {

struct ExpertRef {            // C ABI, keep in sync with formhp_cpu_nvfp4_avx2.py (ExpertRef); gu == nullptr = absent
    const uint8_t* gu;
    const uint8_t* down;
    float sg, su, sd;
    int32_t n_embd, n_ff;
    int32_t fmt;              // formhp-expfmt-gguf-1030: format word (0 = 36-byte ggml blocks); fills the old tail padding
};

enum TierErr { TIER_OK = 0, TIER_ERR_LAYER = 1, TIER_ERR_ID_RANGE = 2, TIER_ERR_NO_EXPERT = 3, TIER_ERR_GEOMETRY = 4, TIER_ERR_KERNEL = 5, TIER_ERR_NOT_SENT = 6 };

enum { ST_CALLS, ST_ROWS, ST_UNIQUE_EXPERTS, ST_BYTES, ST_COMPUTE_NS, ST_MAX_COMPUTE_NS, ST_ERRORS, ST_LAST_ERR, ST_N };

// formhp-cpucost-1026: everything a door request needs besides the group, reused across requests (no malloc per request:
// the old body built ~6 vectors + 2 vectors per touched expert per call). One per adapter (the poller thread) and one per
// thread for the eager engine's direct call. item_of_expert stays all -1 between calls (only touched entries are reset).
struct TierScratch {
    std::vector<int32_t> item_of_expert;          // [n_refs] item index or -1
    std::vector<int32_t> expert_of_item, item_nt, item_last_row, item_off;
    std::vector<int32_t> use_item, use_tok;       // [R*K]
    std::vector<int32_t> item_rows;               // CSR [sum nt]: the distinct rows of each item, ascending
    std::vector<int32_t> tok_of_row;              // [R] prepared-activation index or -1
    std::vector<uint8_t> prep;                    // [tokens][ab] prepared activations (kernel knob format)
    std::vector<float> xf;                        // [H] one row widened bf16 -> f32
    std::vector<float> os;                        // [sum nt][H] per (item, token) expert outputs
    std::vector<Item> items;
    std::vector<const void*> actp;                // [sum nt] act pointers, item-major
    std::vector<const void* const*> act_tab;      // [items] -> actp + item_off
};

// formhp-cpucost-1026: per-request cost histogram of the door adapter, keyed by the request's DISTINCT experts (0..16, 16 =
// 16 or more) x log-spaced time bins (8 per octave of microseconds, bin 0 = < 1 us). Read by FORMHP-GRAPHCLOCK as interval
// deltas: the median and the mean request time per expert count -> "fixed + per expert" from the poller's own clock,
// separately for the typical request (median) and the tail-carrying one (mean). Written by the poller thread only.
constexpr int kCostN = 17, kCostBins = 136;
inline int cost_bin(uint64_t ns) {
    const double us = (double) ns / 1000.0;
    if (us < 1.0) return 0;
    const int b = 1 + (int) (std::log2(us) * 8.0);
    return b < kCostBins ? b : kCostBins - 1;
}

struct Warm;   // formhp-cpuwarm-1026: the CPU tier's next-layer warm-up (below)

struct TierAdapter {
    Group* g = nullptr;
    Warm* warm = nullptr;   // null = off (formhp_warm_config)
    TierScratch scr;
    uint64_t cost_hist[kCostN][kCostBins] = {};
    uint64_t cost_sum_ns[kCostN] = {};
    int n_layers = 0, n_experts = 0;
    std::vector<ExpertRef> refs;           // [layer][expert]
    std::mutex m;
    uint64_t st[ST_N] = {};
    std::atomic<int> registered{0};
    uint64_t* beat = nullptr;   // formhp-cpucold2: the door's heartbeat word (formhp_tier_adapter_set_beat), ticked while a request runs
};

inline uint64_t mono_ns() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t) ts.tv_sec * 1000000000ull + (uint64_t) ts.tv_nsec;
}

// ---------------------------------------------------------------------------------------------------------------
// formhp-cpuwarm-1026: the CPU tier's next-layer warm-up, after Basalt's CpuWarm (jesdga95/basalt @ 5ef17e2, MIT, notice at
// the top of this file; src/core/verify.cpp:73-79 struct CpuWarm, 191-223 warm_logits, 225-253 warm_select, 255-283
// warm_job, 312-340 router_int8, 3957-3969 the trigger after a layer's doorbell; the pool's idle hook
// src/kernels/cpu/pool.cpp:367-399).
//
// What Basalt does and what is kept: after layer l's CPU request the parked pool workers score layer l+1's router on layer
// l's FFN input -- the router rows in int8 with one fp32 scale per 32 values, the input quantised the same way (a
// prediction only) --, take every token's top k, softmax the k logits, sum the weights per predicted expert that only the
// CPU holds, and READ the likeliest expert's weight bytes into their caches (one load per 64-byte line, gate/up rows first,
// then down rows, so a read cut short has warmed the start of the computation). The next request stops the work; the
// experts are computed as before (nothing a run reads is written; a wrong prediction costs bandwidth, never a result).
//
// What differs, and why:
//   * Basalt reads ONE expert; here the predicted experts are read in score order up to `max_sel` (set by the caller from
//     the L3 size per CCD and the expert size), the next request cuts the list wherever the read stands. max_sel = 1 is
//     Basalt's behaviour.
//   * Basalt splits the router rows statically over the workers and waits for every one of them (arrive == W); a worker
//     that the kernel does not run stalls the warm-up until the next batch. Here every phase is CLAIMED (x rows, chunks of
//     router rows, 64 KiB read chunks): whoever is on a cpu does the work, the thread that finishes the last router chunk
//     selects. No participant is waited for that has not claimed anything.
//   * Zen 3 has one L3 per CCD and the stealing run lets ANY thread of ANY pool claim any chunk of an item. Two read modes:
//     `split` (Basalt's: its one pool spans every core, so each byte is read ONCE by whichever worker claims it -- on a two-CCD
//     host half of an item then sits in the other CCD's L3) and `per_ccd` (EACH pool reads every selected expert into its own
//     CCD's L3: twice the read traffic in the GPU's dense phase, every chunk of the run a local L3 hit). Which one saves more
//     request time per microsecond of read is host-dependent and MEASURED by the boot self-test (formhp_cpu_warm.py).
//   * Residency: Basalt asks the CUDA0/peer residency tables; here a [L][E] table global expert -> CPU arena row (< 0 =
//     held by a GPU), the host mirror the swap cascade edits in place (formhp_warm_set_rows re-points it).
//   * Measured, not assumed: the request that the warm-up targeted reports which of its distinct CPU experts were read in
//     full (hit), partly (part), predicted but not reached (cut) or not predicted (miss), and a least-squares fit of the
//     request time on (cold items, warm items) over all requests gives the saving per warm item (FORMHP-CPU-WARM line).
//   * formhp-cputuer-1027: Basalt triggers the warm-up after layer l's doorbell and its pool scores the router first; here the
//     job of l+1 is launched at the ENTRY of layer l's request and scored by predictor threads (SMT siblings) WHILE layer l
//     computes, so the reads start when the run ends (formb69: the router took 78-86 us of a ~150-200 us gap, read_done
//     0.07-0.23). `split` reads exactly the rows a pool computes (pool_bounds; the stealing run queues them per pool), and
//     free places after the router's picks take the layer's previous request (temporal reuse, measured in the line).
//   * formhp-e1-cpuwarm-1103 (Paket E1, E): three steps further toward Basalt's CpuWarm --
//     (1) the predictor's router in 4 BIT, Basalt's layout (Basalt @ b9f9b125 src/core/verify.cpp:74-79 struct CpuWarm,
//     router_codes 316-366: per 32 values one fp32 scale d = amax / 7, value i in the low nibble of byte i, value i + 16 in its high
//     nibble, each the code + 8): half the bytes of the int8 copy, so the scoring reads half from DRAM and evicts half as much of
//     the warmed experts from L3. The inner loop stays this file's int8 one (the nibbles are widened to int8 once per row block,
//     outside the token loop), so the per-token cost is unchanged. (2) `sel_eff` -- the experts a job reads -- from the MEASURED
//     gap (median of the time from the reads' start to the next request, the reads' own time per expert), bounded by the L3 cap
//     `max_sel`, instead of the fixed cap; (3) the recent fill only while its picks are requested at least as often per pick as the
//     router's (otherwise they are shadow picks: selected and accounted, never read). The booking runs in warm_snapshot and the
//     decision (warm_adapt) at the DOOR'S REQUEST ENTRY -- the request's critical path: one clock read + one float per request,
//     one nth_element over `period` floats per period (~5-10 us per 512 samples, measured: WS_ADAPT_NS, FEATURE-EFFECT adapt_us).
//     PRECISION: none of this reaches a result -- the selection only says which weight bytes are LOADED into a volatile sink;
//     every layer computes its real top k with the checkpoint's weights (test_formhp_e1_cpuwarm_1103.py pins bit-identical
//     door outputs for 4-bit, int8, an adversarial router and no warm-up).
// ---------------------------------------------------------------------------------------------------------------
constexpr int kWarmMaxTok = 16, kWarmMaxSel = 16, kWarmMaxPools = 8, kWarmMaxK = 16, kWarmRowsPerClaim = 8;
constexpr size_t kWarmChunk = 64u << 10;
// formhp-cputuer-1027: two job slots, alternating. The job of layer l+1 is launched at the ENTRY of layer l's request (its
// predictor runs WHILE layer l is computed); at that moment the job that targeted layer l (the other slot) may still have a
// reader leaving -- a slot is rewritten only once nobody of ITS job is inside, and with two slots that job is two requests old.
// formhp-cascadegrow-1027: 4 slots, and a launch takes the first FREE one after the current -- with 2 slots and "next slot or
// skip" one participant that cannot leave (a predictor thread waiting on a page fault under swap, formb75:
// 12 GB swapped, 26k major faults/min) skipped every launch for the rest of the interval (jobs=0 skip_busy=6016).
constexpr int kWarmSlots = 4;

struct Warm;
struct WarmCtx { Warm* w; int slot; int pool; };   // pool < 0: a predictor thread
struct WarmRd { const uint8_t* p; uint32_t len; int32_t b; };   // one read chunk of selected expert b

enum {
    WS_JOBS, WS_SKIP_BUSY, WS_WINDOWS, WS_WARM_REQS, WS_ITEMS, WS_HIT_FULL, WS_HIT_PART, WS_CUT, WS_MISS, WS_SEL, WS_WASTED,
    WS_ROUTER_NS, WS_READ_NS, WS_READ_JOBS, WS_BYTES, WS_RN, WS_RX1, WS_RX2, WS_RY, WS_RX1X1, WS_RX2X2, WS_RX1X2, WS_RX1Y,
    WS_RX2Y, WS_ORPHAN, WS_MAX_SEL, WS_ENABLED,
    // formhp-cputuer-1027
    WS_PRED_JOBS,      // jobs whose predictor went to the predictor threads at the request's entry
    WS_SEL_RUN_END,    // jobs whose selection was ready when the request that launched them had finished its run
    WS_RECUR,          // requested CPU items that the same layer's PREVIOUS request also had (temporal reuse, all requests)
    WS_RECUR_MISS,     // of the misses (not predicted by the router): those the previous request of the layer had
    WS_RECENT_SEL,     // experts selected from the layer's previous request (after the router's picks, never instead of them)
    WS_RECENT_HIT,     // of those: requested and read in full
    WS_PRED_THREADS,   // gauge: predictor threads (0 = the pool workers predict after the run, the 1026 order)
    WS_SPLIT,          // gauge: 1 = split read (each pool reads the rows it computes), 0 = per_ccd
    // formhp-cascadegrow-1027 (f): the warm-up's round-time control
    WS_CTL,            // gauge: 1 = the control decides (A/B on the round time), 0 = always on (the 1026/1027 behaviour)
    WS_CTL_ON,         // gauge: 1 = the warm-up runs now
    WS_CTL_GAIN_US,    // gauge: the last decision's measured round-time gain of ON over OFF (us, < 0 = ON costs)
    WS_CTL_DECIDE_ON,  // decisions for ON
    WS_CTL_DECIDE_OFF, // decisions for OFF
    WS_CTL_ROUNDS_ON,  // rounds run with the warm-up on
    WS_CTL_ROUNDS_OFF, // rounds run with it off
    // formhp-e1-cpuwarm-1103
    WS_ROUTER_BITS,    // gauge: the predictor's router width (4 = Basalt's, 8 = the int8 copy)
    WS_SEL_EFF,        // gauge: experts a job reads now (from the measured gap, <= WS_MAX_SEL)
    WS_GAP_US,         // gauge: median gap of the last adapt period (reads' start -> next request), us
    WS_TEXP_US,        // gauge: the reads' time per expert (completed jobs), us; 0 = not measured yet
    WS_GAP_N,          // gap samples (jobs that targeted a request)
    WS_GAP_ZERO,       // jobs whose selection was not ready at the next request: no read at any sel_eff, NOT in the gap quantile
    WS_ADAPT,          // adapt periods closed
    WS_RECENT_ON,      // gauge: 1 = the recent picks are read, 0 = shadow picks only
    WS_RECENT_SHADOW,  // shadow recent picks (selected, not read)
    WS_RECENT_REQ,     // recent picks (read ones) that the targeted request requested
    WS_RECENT_SHADOW_REQ, // shadow recent picks that the targeted request requested
    WS_ROUTER_SEL,     // router picks (read)
    WS_ROUTER_REQ,     // router picks the targeted request requested
    WS_RECENT_DECIDE_ON, WS_RECENT_DECIDE_OFF,
    WS_GAP_SEL_ON,     // gauge: 1 = sel_eff follows the gap, 0 = sel_eff = max_sel (the 1026-1103 behaviour)
    WS_RGATE_ON,       // gauge: 1 = the recent gate decides, 0 = recent picks always read
    WS_PREC_RECENT, WS_PREC_ROUTER,   // gauges: the last decision's requested share per pick
    WS_ADAPT_NS,       // time spent in warm_adapt (door request entry, critical path), ns
    WS_NONE_ON_CPU,    // v100-1224: launches left out because none of the layer's experts lies on the CPU
    WS_N
};

struct WarmJob {
    std::atomic<uint64_t> id{0};          // the job's id (0 = none); readers run only while g->warm_id == id
    alignas(64) std::atomic<uint64_t> pred_id{0};   // the predictor's stop word: != id = stop
    alignas(64) std::atomic<int> busy{0};          // participants of this slot inside (predictor threads + readers)
    // formhp-hostleak-1027: `layer` is the job's target, written ONLY by warm_launch while nobody is inside (busy == 0) and
    // read once per participant; `acct_layer` is the poller's own "this job still owes the accounting of `layer`" marker
    // (warm_snapshot / reset / self-test clear it). Before, warm_snapshot wrote layer = -1 into the job of slot `cur` while
    // its selector could still be inside: warm_select took row_of / refs at (size_t) -1 * E, i.e. the heap in front of both
    // tables, and warm_build_lists push_back'ed chunks of whatever n_ff / n_embd lay there (formb101: 1 -> 64 -> 128 GiB).
    int layer = -1, n_tok = 0;
    int acct_layer = -1;
    const uint16_t* x = nullptr;         // the request's bf16 rows (its door slot); consumed by phase A before the request returns
    uint64_t t_launch = 0, t_sel = 0, t_read = 0;
    uint32_t pool_mask = 0;
    double cap[kWarmMaxPools] = {};      // pool capacities at the launch: the read split (pool_bounds) of this job
    std::vector<int8_t> xq;              // [kWarmMaxTok][H]
    std::vector<float> xd;               // [kWarmMaxTok][NB]
    std::vector<float> logits;           // [kWarmMaxTok][E]
    std::vector<float> score;            // [E] (the selecting thread of this job only)
    int lg_chunks = 0;
    alignas(64) std::atomic<int> xq_claim{0};
    alignas(64) std::atomic<int> xq_done{0};
    alignas(64) std::atomic<int> lg_claim{0};
    alignas(64) std::atomic<int> lg_done{0};
    alignas(64) std::atomic<int> sel_ready{0};
    int nsel = 0;
    int nread = 0;                       // formhp-e1-cpuwarm-1103: picks [0, nread) are read; [nread, nsel) are shadow recent picks
    int sel_row[kWarmMaxSel] = {};
    int sel_recent[kWarmMaxSel] = {};    // 1 = selected from the layer's previous request (formhp-cputuer-1027)
    struct alignas(64) PoolRd {
        std::atomic<int> claim{0};
        std::atomic<int> done[kWarmMaxSel] = {};
        std::atomic<uint64_t> t_end{0};   // when this pool finished its last chunk (0 = not finished)
        std::atomic<int> finished{0};     // chunks finished in total
        std::vector<WarmRd> list;         // this pool's chunks, expert by expert in score order (built by the selector)
        int nchunks = 0;
        int need[kWarmMaxSel] = {}, first[kWarmMaxSel] = {};
    } rd[kWarmMaxPools];
    WarmCtx rctx[kWarmMaxPools];
    WarmCtx pctx;
};

struct Warm {
    TierAdapter* a = nullptr;
    Group* g = nullptr;
    // configuration (formhp_warm_config); the tables are owned by the caller and outlive the adapter
    const int8_t* rq = nullptr;          // [L][E][H] router rows, int8 (bits == 8)
    const uint8_t* rq4 = nullptr;        // formhp-e1-cpuwarm-1103: [L][E][H/2] router rows, 4 bit in Basalt's layout (bits == 4)
    int bits = 8;
    const float* rs = nullptr;           // [L][E][H/32] their scales
    std::atomic<const int32_t*> row_of{nullptr};   // [L][E] global expert -> CPU arena row, < 0 = a GPU holds it
    int L = 0, E = 0, H = 0, NB = 0, K = 0, max_sel = 1;   // max_sel = the cap (L3 / env); sel_eff <= max_sel is what a job reads
    // formhp-e1-cpuwarm-1103: written by the poller (adapt step), read by the selectors (relaxed: a stale value is one job's
    // different selection length, never a wrong read -- every selected row is checked again before its list is built)
    std::atomic<int> sel_eff{1};
    std::atomic<int> recent_on{1};
    // formhp-e1-cpuwarm-1103: the adapt state (gap -> sel_eff, recent gate), booked and decided at the door's request entry.
    // Period = `period` gap samples of jobs whose selection was ready (the others are counted in WS_GAP_ZERO only).
    struct Adapt {
        int gap_on = 1, gate_on = 1, period = 512, min_n = 64;
        std::vector<float> gap;          // this period's gap samples (us), reserved at config: no allocation on the request path
        double rd_ns = 0, rd_items = 0;  // completed jobs of this period: read time, items read
        double t_exp_us = 0;             // last measured read time per expert (0 = none yet)
        double base[4] = {0, 0, 0, 0};   // recent cand, recent req, router sel, router req at the period's start
    } ad;
    int npools = 0;
    int split = 0;                       // 1: each pool reads the rows IT computes (pool_bounds), 0: each pool reads everything
    WarmJob job[kWarmSlots];
    // formhp-cputuer-1027: per layer the distinct CPU rows of its last non-empty request (the poller writes at the account, a
    // selector of that layer's NEXT job reads; element-wise atomics: a torn list is a worse prediction, never an error)
    static constexpr int kRecent = 16;
    std::unique_ptr<std::atomic<int32_t>[]> recent;   // [L][kRecent]
    std::unique_ptr<std::atomic<int32_t>[]> recent_n;  // [L]
    int cur = -1;                        // slot of the most recently launched job (-1 = none yet)
    Pool* pred = nullptr;                // formhp-cputuer-1027: the predictor threads (SMT siblings), null = none
    int pred_threads = 0;
    // formhp-doorspin-1027: the predictor threads' idle spin. 0 (default) = they sleep on the pool's condition variable right
    // after their job and the request's entry wakes them (publish -> notify). Why not the pool default (2 ms): a job is
    // published once per door request (one per layer, ~0.5-0.7 ms apart in decode) and its scoring takes ~80 us, so with a
    // 2 ms spin the 4 threads NEVER slept during decode -- 4 SMT siblings of worker cores pause-spinning (plus a sched_yield
    // every 256 pauses) for the whole window, sharing the cores the run computes on. A spin shorter than the request gap buys
    // nothing (the next job comes after it ended), so it is 0, not "small". Cost: one futex wake on the poller per request
    // with sleepers (~us), and the predictor starts a wake-up later (~10-50 us) -- inside its slack: its selection is needed
    // when the run ENDS (hundreds of us later), and a late one is a worse prediction, never a wrong result.
    uint64_t pred_spin_ns = 0;
    alignas(64) std::atomic<uint64_t> bytes{0};
    std::atomic<uint64_t> sink{0};
    uint64_t seq = 0;
    int last_layer = 1 << 30;
    // formhp-hostleak-1027 test hooks (formhp_warm_test_pause): a selecting participant parks at program point `test_pause`
    // (1 = before the selection, 2 = between the scoring and the selection's row read) until the test clears it
    mutable std::atomic<int> test_pause{0};
    mutable std::atomic<int> test_paused{0};
    // poller-side statistics (the poller thread writes, formhp_warm_stats reads under the adapter mutex); doubles for the fit
    double st[WS_N] = {};
    // formhp-cascadegrow-1027 (f): does the warm-up pay on the ROUND time? Measured formb75 (bs1, same 18.7 ms GPU
    // window): with the reads on, the host's serial stretch grew a_acc 2.0->4.4, a_mamba 1.0->2.3, x_kv 1.7->4.1, s_rest
    // 2.7->4.8 ms (round 23.9->27.4 ms) while the warm-up saved 77-263 us per window -- net ~+3 ms per round. The control
    // alternates blocks of `blk` rounds ON / OFF (round = time between two layer-0 requests, on the poller thread), compares
    // the blocks' median round times pairwise and keeps the winner for `hold` blocks, then probes again. All on the poller.
    struct Ctl {
        int enabled = 1, blk = 24, hold = 8, margin_permille = 10;
        int phase = -1;           // -1 start, 0..3 probe blocks (ON, OFF, ON, OFF), 4 = hold
        int left = 0;             // rounds left in this block
        int hold_left = 0;        // blocks left in the hold
        bool on = true;           // the warm-up runs in this block
        uint64_t t_round = 0;     // monotonic time of the last layer-0 request
        std::vector<double> cur;  // this block's round times (us)
        double med[4] = {0, 0, 0, 0};
    } ctl;
};

inline uint64_t warm_now() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t) ts.tv_sec * 1000000000ull + (uint64_t) ts.tv_nsec;
}

// bf16 row -> int8 with one fp32 scale per 32 values (d = amax / 127, round to nearest even): the predictor's input.
// formhp-cputuer-1027: in 256-bit lanes (the scalar loop cost ~10 us per 2560-wide row -- on the poller, after an empty
// request's run, that was the request's whole time). cvtps_epi32 rounds by MXCSR (nearest even) exactly like lrintf did.
void warm_quant_row(const uint16_t* x, int H, int8_t* q, float* d) {
    const __m256 sign = _mm256_set1_ps(-0.0f);
    for (int b = 0; b < H / 32; ++b) {
        __m256 f[4];
        __m256 m = _mm256_setzero_ps();
        for (int k = 0; k < 4; ++k) {
            const __m256i v = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) (x + b * 32 + k * 8))), 16);
            f[k] = _mm256_castsi256_ps(v);
            m = _mm256_max_ps(m, _mm256_andnot_ps(sign, f[k]));
        }
        const float amax = hmax8(m);
        const float dd = amax / 127.f, id = dd > 0.f ? 1.f / dd : 0.f;
        d[b] = dd;
        const __m256 vid = _mm256_set1_ps(id);
        const __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(f[0], vid)), i1 = _mm256_cvtps_epi32(_mm256_mul_ps(f[1], vid));
        const __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(f[2], vid)), i3 = _mm256_cvtps_epi32(_mm256_mul_ps(f[3], vid));
        // packs interleave the 128-bit lanes: [0..3 8..11 | 4..7 12..15] -> the permute restores 0..31
        const __m256i w01 = _mm256_packs_epi32(i0, i1), w23 = _mm256_packs_epi32(i2, i3);
        const __m256i b8 = _mm256_packs_epi16(w01, w23);
        _mm256_storeu_si256((__m256i*) (q + b * 32), _mm256_permutevar8x32_epi32(b8, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)));
    }
}

// layer `layer`'s router rows [e0, e1) for every token of the job (Basalt's warm_logits loop order: a block of the row is
// loaded once and dotted with every token's block); false = stopped. |w| * sign(x, w): both in [-127, 127], so the pairwise
// int16 sums of maddubs cannot saturate (2 * 127 * 127 < 32767).
bool warm_logits_rows(const Warm& w, int layer, int e0, int e1, const int8_t* xq, const float* xd, int n_tok, float* out,
                      const std::atomic<uint64_t>* stop_word, uint64_t id) {
    const size_t base = (size_t) layer * w.E;
    const int NB = w.NB, H = w.H;
    const __m256i ones = _mm256_set1_epi16(1);
    for (int e = e0; e < e1; ++e) {
        if (stop_word != nullptr && stop_word->load(std::memory_order_relaxed) != id) return false;
        const int8_t* row = w.bits == 8 ? w.rq + (base + e) * (size_t) H : nullptr;
        const uint8_t* row4 = w.bits == 4 ? w.rq4 + (base + e) * (size_t) (H / 2) : nullptr;   // formhp-e1-cpuwarm-1103
        const float* sc = w.rs + (base + e) * (size_t) NB;
        const __m128i lo4 = _mm_set1_epi8(0x0f), off8 = _mm_set1_epi8(8);
        __m256 acc[kWarmMaxTok];
        for (int t = 0; t < n_tok; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < NB; ++b) {
            __m256i wv;
            if (row4 != nullptr) {
                // formhp-e1-cpuwarm-1103: Basalt's 4-bit block (16 bytes: value i low nibble of byte i, value i + 16 high nibble,
                // code + 8) widened once per row block to the int8 layout below: codes -7..7, so |w| * |x| <= 7 * 127 (no saturation)
                const __m128i q = _mm_loadu_si128((const __m128i*) (row4 + b * 16));
                const __m128i ql = _mm_sub_epi8(_mm_and_si128(q, lo4), off8);
                const __m128i qh = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), lo4), off8);
                wv = _mm256_set_m128i(qh, ql);
            } else {
                wv = _mm256_loadu_si256((const __m256i*) (row + b * 32));
            }
            const __m256i aw = _mm256_sign_epi8(wv, wv);
            const float ws = sc[b];
            for (int t = 0; t < n_tok; ++t) {
                const __m256i xv = _mm256_loadu_si256((const __m256i*) (xq + (size_t) t * H + b * 32));
                const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv, wv)), ones);
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(ws * xd[(size_t) t * NB + b]), acc[t]);
            }
        }
        for (int t = 0; t < n_tok; ++t) out[(size_t) t * w.E + e] = hsum8(acc[t]);
    }
    return true;
}

// formhp-cputuer-1027: pool p's read list of the selected experts. split: exactly the rows pool p computes in the stealing run
// (pool_bounds over the capacities of the launch: phase-0 output rows -> the gate AND up rows of that range, phase-1 rows ->
// the down rows), gate/up interleaved in half chunks so a read cut short has warmed WHOLE phase-0 rows; per_ccd: all rows.
// formhp-hostleak-1027: an expert is turned into read chunks only with the geometry the kernel itself accepts
// (formhp_nvfp4_fits: whole 64-blocks, <= kMaxN -- what formhp_tier_adapter_register admits). The bound is the kernel's,
// not a budget: a ref outside it is not an expert of this adapter (a stale or foreign slot), and its n_ff / n_embd must
// never bound a push_back loop.
inline bool warm_ref_ok(const ExpertRef& ref) {
    return ref.gu != nullptr && ref.down != nullptr && ref.n_embd > 0 && ref.n_ff > 0 && fmt_fits(ref.fmt, ref.n_embd, ref.n_ff);
}

// The chunks of expert `ref` (selection index b) over its phase-0 rows [r0, r1) and down rows [d0, d1).
void warm_ref_chunks(const ExpertRef& ref, int b, int r0, int r1, int d0, int d1, std::vector<WarmRd>& out) {
    if (!warm_ref_ok(ref)) return;
    const size_t gu_row = gate_row_bytes(ref.fmt, ref.n_embd), up_row = up_row_bytes(ref.fmt, ref.n_embd);   // expfmt-gguf
    const size_t dn_row = down_row_bytes(ref.fmt, ref.n_ff);
    {
        const int per = std::max<int>(1, (int) (kWarmChunk / 2 / std::max(gu_row, up_row)));
        for (int r = r0; r < r1; r += per) {
            const int rr = std::min(r1, r + per) - r;
            if (gu_row) out.push_back({ref.gu + (size_t) r * gu_row, (uint32_t) (rr * gu_row), b});                         // gate (nemochonk-1219: a one-matrix kind has none)
            out.push_back({ref.gu + (size_t) ref.n_ff * gu_row + (size_t) r * up_row, (uint32_t) (rr * up_row), b});        // up
        }
    }
    {
        const int per = std::max<int>(1, (int) (kWarmChunk / dn_row));
        for (int r = d0; r < d1; r += per) {
            const int rr = std::min(d1, r + per) - r;
            out.push_back({ref.down + (size_t) r * dn_row, (uint32_t) (rr * dn_row), b});
        }
    }
}

// formhp-hostleak-1027: `nsel` is the caller's own count of `sel_ref` (never re-read from the shared job).
void warm_build_lists(const Warm& w, WarmJob& j, const ExpertRef* const* sel_ref, int nsel) {
    for (int p = 0; p < w.npools; ++p) {
        WarmJob::PoolRd& rd = j.rd[p];
        rd.list.clear();
        rd.nchunks = 0;
        if (!(j.pool_mask & (1u << p))) continue;
        for (int b = 0; b < nsel; ++b) {
            const ExpertRef& ref = *sel_ref[b];
            rd.first[b] = (int) rd.list.size();
            int r0 = 0, r1 = ref.n_ff, d0 = 0, d1 = ref.n_embd;
            if (w.split && w.npools > 1 && warm_ref_ok(ref)) {
                int b0[kWarmMaxPools + 1], b1[kWarmMaxPools + 1];
                pool_bounds(ref.n_ff, 1, j.cap, w.npools, b0);
                pool_bounds(ref.n_embd, 2, j.cap, w.npools, b1);
                r0 = b0[p]; r1 = b0[p + 1]; d0 = b1[p]; d1 = b1[p + 1];
            }
            warm_ref_chunks(ref, b, r0, r1, d0, d1, rd.list);
            rd.need[b] = (int) rd.list.size() - rd.first[b];
        }
        rd.nchunks = (int) rd.list.size();
    }
}

// formhp-hostleak-1027 test hook: park here while the test holds program point `point` (formhp_warm_test_pause)
inline void warm_test_point(const Warm& w, int point) {
    if (w.test_pause.load(std::memory_order_acquire) != point) return;
    w.test_paused.store(point, std::memory_order_seq_cst);
    while (w.test_pause.load(std::memory_order_acquire) == point) _mm_pause();
    w.test_paused.store(0, std::memory_order_seq_cst);
}

// Basalt's warm_select: every token's top k (softmax over the k), summed per predicted expert only the CPU holds; then the
// `max_sel` best scores in order. Fills the job's read lists.
// formhp-hostleak-1027: `layer` is the participant's copy of the job's target (taken once, checked in range by the caller).
void warm_select(const Warm& w, WarmJob& j, int layer) {
    const int E = w.E, K = std::min(w.K, kWarmMaxK);
    std::fill(j.score.begin(), j.score.end(), 0.f);
    const int32_t* row_of = w.row_of.load(std::memory_order_acquire) + (size_t) layer * E;
    const TierAdapter& a = *w.a;
    const ExpertRef* refs = a.refs.data() + (size_t) layer * a.n_experts;
    for (int t = 0; t < j.n_tok; ++t) {
        const float* lg = j.logits.data() + (size_t) t * E;
        int top[kWarmMaxK];
        float val[kWarmMaxK];
        int m = 0;
        for (int e = 0; e < E; ++e) {
            const float v = lg[e];
            if (m == K && v <= val[K - 1]) continue;
            int jj = m < K ? m++ : K - 1;
            while (jj > 0 && val[jj - 1] < v) { val[jj] = val[jj - 1]; top[jj] = top[jj - 1]; --jj; }
            val[jj] = v;
            top[jj] = e;
        }
        float ww[kWarmMaxK], sum = 0.f;
        for (int q = 0; q < m; ++q) sum += (ww[q] = std::exp(val[q] - val[0]));
        for (int q = 0; q < m; ++q) {
            const int32_t r = row_of[top[q]];
            if (r < 0 || r >= a.n_experts || refs[r].gu == nullptr) continue;   // a GPU holds it (or no CPU row)
            j.score[top[q]] += ww[q] / sum;
        }
    }
    int n = 0;
    int best[kWarmMaxSel];
    // formhp-e1-cpuwarm-1103: the job's read length from the measured gap (<= the L3 cap), read ONCE per selection
    const int msel = std::max(1, std::min(w.max_sel, w.sel_eff.load(std::memory_order_relaxed)));
    const bool recent_read = w.recent_on.load(std::memory_order_relaxed) != 0;
    for (int e = 0; e < E; ++e) {
        const float s = j.score[e];
        if (s <= 0.f || (n == msel && s <= j.score[best[n - 1]])) continue;
        int q = n < msel ? n++ : n - 1;
        while (q > 0 && j.score[best[q - 1]] < s) { best[q] = best[q - 1]; --q; }
        best[q] = e;
    }
    warm_test_point(w, 2);
    // formhp-hostleak-1027: the row is read again here (the swap cascade edits the table in place, an expert scored above may
    // be on a card by now: r == -1 would be refs[-1], the previous layer's last row) -- the same check as the scoring
    const ExpertRef* sel_ref[kWarmMaxSel];
    const int n_best = n;
    n = 0;
    for (int i = 0; i < n_best; ++i) {
        const int32_t r = row_of[best[i]];
        if (r < 0 || r >= a.n_experts || refs[r].gu == nullptr) continue;
        j.sel_row[n] = r;
        j.sel_recent[n] = 0;
        sel_ref[n] = &refs[r];
        ++n;
    }
    // formhp-cputuer-1027: free places after the router's picks go to the CPU rows of this layer's previous request (temporal
    // reuse; read AFTER the router's picks, so they only use read time the picks left over -- FORMHP-CPU-WARM recur_rate /
    // recur_miss say how much they can catch)
    // formhp-e1-cpuwarm-1103: while the recent gate says no gain, the same picks are SHADOW picks: kept in sel_row after the read
    // ones (accounted against the request, so the gate keeps measuring), never in the read lists
    const int n_router = n;
    if (w.recent) {
        const int m = std::min(Warm::kRecent, std::max(0, (int) w.recent_n[(size_t) layer].load(std::memory_order_relaxed)));
        for (int q = 0; q < m && n < msel; ++q) {
            const int32_t r = w.recent[(size_t) layer * Warm::kRecent + q].load(std::memory_order_relaxed);
            if (r < 0 || r >= a.n_experts || refs[r].gu == nullptr) continue;
            bool dup = false;
            for (int i = 0; i < n && !dup; ++i) dup = j.sel_row[i] == r;
            if (dup) continue;
            j.sel_row[n] = r;
            j.sel_recent[n] = 1;
            sel_ref[n] = &refs[r];
            ++n;
        }
    }
    j.nsel = n;
    j.nread = recent_read ? n : n_router;
    warm_build_lists(w, j, sel_ref, j.nread);
}

// one read chunk: one load per 64-byte line, the stop word checked every 4 KiB; false = stopped
bool warm_read(Warm& w, const uint8_t* p, size_t n, uint64_t id) {
    uint64_t x = 0;
    for (size_t o = 0; o < n; o += 4096) {
        if (w.g->warm_id.load(std::memory_order_relaxed) != id) {
            if (x == 0x9e3779b97f4a7c15ull) w.sink.fetch_add(x, std::memory_order_relaxed);
            return false;
        }
        const size_t e = std::min<size_t>(4096, n - o);
        for (size_t q = 0; q + 8 <= e; q += 64) x += *(const volatile uint64_t*) (p + o + q);
    }
    if (x == 0x9e3779b97f4a7c15ull) w.sink.fetch_add(x, std::memory_order_relaxed);   // keeps the loads
    w.bytes.fetch_add(n, std::memory_order_relaxed);
    return true;
}

// phases A (input rows) and B (router rows; the thread that finishes the last claim selects) of job j under stop word `stop`
// (== id while the participant may work); false = stopped. Every phase is CLAIMED: predictor threads, the poller and late
// readers share it, nobody waits for a participant that has not claimed anything.
// formhp-hostleak-1027: `layer` = the participant's copy of j.layer, read once after its id check (j.layer is written only by
// warm_launch while the slot is empty, so the copy is the job's target for the participant's whole stay).
bool warm_predict(Warm& w, WarmJob& j, int layer, const std::atomic<uint64_t>& stop, uint64_t id) {
    if (layer < 0 || layer >= w.L) return false;
    int i;
    while ((i = j.xq_claim.fetch_add(1, std::memory_order_acq_rel)) < j.n_tok) {
        warm_quant_row(j.x + (size_t) i * w.H, w.H, j.xq.data() + (size_t) i * w.H, j.xd.data() + (size_t) i * w.NB);
        j.xq_done.fetch_add(1, std::memory_order_acq_rel);
    }
    for (unsigned spins = 0; j.xq_done.load(std::memory_order_acquire) < j.n_tok;) {
        if (stop.load(std::memory_order_relaxed) != id) return false;
        _mm_pause();
        if ((++spins & 63u) == 0) rt_tick_now();   // formhp-doorspin-1027: a held worker keeps to the duty bound here too
    }
    while ((i = j.lg_claim.fetch_add(1, std::memory_order_acq_rel)) < j.lg_chunks) {
        const int e0 = i * kWarmRowsPerClaim, e1 = std::min(w.E, e0 + kWarmRowsPerClaim);
        if (!warm_logits_rows(w, layer, e0, e1, j.xq.data(), j.xd.data(), j.n_tok, j.logits.data(), &stop, id)) return false;
        if (j.lg_done.fetch_add(1, std::memory_order_acq_rel) + 1 == j.lg_chunks) {
            warm_test_point(w, 1);
            warm_select(w, j, layer);
            j.t_sel = warm_now();
            j.sel_ready.store(1, std::memory_order_release);
        }
    }
    return true;
}

// formhp-cputuer-1027: a predictor thread's job (Pool::publish(warm_pred_job, &job.pctx)): phases A and B only, stopped by
// the job's own word (a run does not stop it: it runs WHILE the run computes, on the SMT siblings of the run's cores).
void warm_pred_job(int /*tid*/, void* vp) {
    WarmCtx& c = *(WarmCtx*) vp;
    WarmJob& j = c.w->job[c.slot];
    j.busy.fetch_add(1, std::memory_order_seq_cst);   // before the id is read: the launcher's busy check sees us
    const uint64_t id = j.pred_id.load(std::memory_order_seq_cst);
    if (id != 0 && id == j.id.load(std::memory_order_acquire)) warm_predict(*c.w, j, j.layer, j.pred_id, id);
    j.busy.fetch_sub(1, std::memory_order_seq_cst);
}

// the pool workers' idle job (Pool::publish(warm_job, &job.rctx[pool])): whatever of A/B is left, then this pool's reads
void warm_job(int /*tid*/, void* vp) {
    WarmCtx& c = *(WarmCtx*) vp;
    Warm& w = *c.w;
    WarmJob& j = w.job[c.slot];
    Group* g = w.g;
    g->warm_busy.fetch_add(1, std::memory_order_seq_cst);   // before the id is read: the launcher's busy check sees us
    j.busy.fetch_add(1, std::memory_order_seq_cst);
    const uint64_t id = g->warm_id.load(std::memory_order_seq_cst);
    auto stopped = [&] { return g->warm_id.load(std::memory_order_relaxed) != id; };
    if (id == 0 || id != j.id.load(std::memory_order_acquire)) goto out;
    if (!warm_predict(w, j, j.layer, g->warm_id, id)) goto out;
    for (unsigned spins = 0; j.sel_ready.load(std::memory_order_acquire) == 0;) {
        if (stopped()) goto out;
        _mm_pause();
        if ((++spins & 63u) == 0) rt_tick_now();   // formhp-doorspin-1027: a held worker keeps to the duty bound here too
    }
    {
        WarmJob::PoolRd& rd = j.rd[c.pool];
        int i;
        while ((i = rd.claim.fetch_add(1, std::memory_order_acq_rel)) < rd.nchunks) {
            const WarmRd& r = rd.list[(size_t) i];
            if (!warm_read(w, r.p, r.len, id)) goto out;
            rt_tick_now();   // formhp-doorspin-1027: once per 64 KiB read chunk
            rd.done[r.b].fetch_add(1, std::memory_order_acq_rel);
            if (rd.finished.fetch_add(1, std::memory_order_acq_rel) + 1 == rd.nchunks)
                rd.t_end.store(warm_now(), std::memory_order_release);
        }
    }
out:
    j.busy.fetch_sub(1, std::memory_order_seq_cst);
    g->warm_busy.fetch_sub(1, std::memory_order_seq_cst);
}

// Halt the predictor of the most recent job (the run never does: only the next request, a config change or a free).
inline void warm_halt_pred(Warm& w) {
    for (int s = 0; s < kWarmSlots; ++s) w.job[s].pred_id.store(0, std::memory_order_seq_cst);
}

// v100-1224: does the CPU hold any expert of the layer? The table is edited in place by the swap cascade; a word read an instant too early costs one launch, or leaves one out.
inline bool warm_any_on_cpu(const Warm& w, int layer) {
    const int32_t* r = w.row_of.load(std::memory_order_acquire) + (size_t) layer * w.E;
    int e = 0;
    for (; e + 8 <= w.E; e += 8)
        if (_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_loadu_si256((const __m256i*) (r + e)))) != 0xff) return true;   // a row number is not negative
    for (; e < w.E; ++e) if (r[e] >= 0) return true;
    return false;
}

// The launch (the poller thread at the ENTRY of a request of layer `layer` - 1, or the self-test): the job of `layer` on `x`
// in the next slot. Its predictor goes to the predictor threads at once (if any); its readers are published by
// warm_launch_read once the request's run is done. -1 = skipped (counted when the slot is still busy).
int warm_launch(Warm& w, int layer, const uint16_t* x, int n_rows) {
    Group* g = w.g;
    if (layer < 0 || layer >= w.L || n_rows <= 0 || x == nullptr) return -1;
    if (!warm_any_on_cpu(w, layer)) {   // v100-1224: nothing to read ahead, and the launch alone wakes the predictor's and every reading pool's threads
        w.st[WS_NONE_ON_CPU] += 1;
        return -1;
    }
    int s = -1;
    for (int q = 1; q <= kWarmSlots; ++q) {   // the first free slot after the current one (never the current: just halted)
        const int c = w.cur < 0 ? q - 1 : (w.cur + q) % kWarmSlots;
        if (c == w.cur) continue;
        w.job[c].pred_id.store(0, std::memory_order_seq_cst);
        if (w.job[c].busy.load(std::memory_order_seq_cst) == 0) { s = c; break; }
    }
    if (s < 0) {
        w.st[WS_SKIP_BUSY] += 1;
        return -1;
    }
    WarmJob& j = w.job[s];
    uint32_t mask = 0;
    {
        std::lock_guard<std::mutex> lk(g->cap_mu);   // no allocation on the request path (formhp-cpucost)
        for (int p = 0; p < w.npools; ++p) {
            j.cap[p] = g->capacity[p];
            if (g->capacity[p] > 0) mask |= 1u << p;
        }
    }
    if (mask == 0) return -1;
    j.id.store(0, std::memory_order_seq_cst);   // a late reader of this slot's old job leaves (id mismatch) while we write
    j.layer = layer;
    j.acct_layer = layer;
    j.n_tok = std::min(n_rows, kWarmMaxTok);
    j.x = x;
    j.lg_chunks = (w.E + kWarmRowsPerClaim - 1) / kWarmRowsPerClaim;
    j.xq_claim.store(0, std::memory_order_relaxed);
    j.xq_done.store(0, std::memory_order_relaxed);
    j.lg_claim.store(0, std::memory_order_relaxed);
    j.lg_done.store(0, std::memory_order_relaxed);
    j.sel_ready.store(0, std::memory_order_relaxed);
    j.nsel = 0;
    j.nread = 0;
    j.t_sel = j.t_read = 0;
    j.pool_mask = mask;
    for (int p = 0; p < w.npools; ++p) {
        j.rd[p].claim.store(0, std::memory_order_relaxed);
        j.rd[p].finished.store(0, std::memory_order_relaxed);
        j.rd[p].t_end.store(0, std::memory_order_relaxed);
        j.rd[p].nchunks = 0;
        for (int b = 0; b < kWarmMaxSel; ++b) j.rd[p].done[b].store(0, std::memory_order_relaxed);
    }
    j.t_launch = warm_now();
    w.st[WS_JOBS] += 1;
    if (++w.seq == 0) ++w.seq;
    j.id.store(w.seq, std::memory_order_seq_cst);
    w.cur = s;
    if (w.pred != nullptr) {
        j.pred_id.store(w.seq, std::memory_order_seq_cst);   // publishes the job to the predictor (fields written above)
        w.pred->publish(warm_pred_job, &j.pctx);
        w.st[WS_PRED_JOBS] += 1;
    }
    return s;
}

// After the request's run (the poller): finish phase A (the request's rows must be consumed before its DONE lets the GPU write
// the next request into the slot -- bounded: a predictor thread that claimed a row and lost its cpu is not waited for beyond
// ~20 us, its prediction may then read the next request's rows: a worse prediction, never a wrong result), then publish the
// readers of job `s` to every reading pool.
void warm_launch_read(Warm& w, int s) {
    if (s < 0) return;
    WarmJob& j = w.job[s];
    const uint64_t id = j.id.load(std::memory_order_seq_cst);
    if (id == 0) return;
    int i;
    while ((i = j.xq_claim.fetch_add(1, std::memory_order_acq_rel)) < j.n_tok) {
        warm_quant_row(j.x + (size_t) i * w.H, w.H, j.xq.data() + (size_t) i * w.H, j.xd.data() + (size_t) i * w.NB);
        j.xq_done.fetch_add(1, std::memory_order_acq_rel);
    }
    for (const uint64_t t0 = warm_now(); j.xq_done.load(std::memory_order_acquire) < j.n_tok && warm_now() < t0 + 20000;) _mm_pause();
    if (j.sel_ready.load(std::memory_order_acquire)) w.st[WS_SEL_RUN_END] += 1;
    j.t_read = warm_now();
    w.g->warm_id.store(id, std::memory_order_seq_cst);
    for (int p = 0; p < w.npools; ++p)
        if (j.pool_mask & (1u << p)) w.g->pools[p]->publish(warm_job, &j.rctx[p]);
}

struct WarmSnap {
    bool valid = false;
    int nsel = 0;
    int nread = 0;   // formhp-e1-cpuwarm-1103: [0, nread) read, [nread, nsel) shadow recent picks
    int row[kWarmMaxSel];
    bool full[kWarmMaxSel], started[kWarmMaxSel], recent[kWarmMaxSel];
};

// formhp-e1-cpuwarm-1103: close one adapt period at the door's request entry (Basalt reads one expert; here the read length follows
// the gap the GPU actually leaves): sel_eff = round(p75 gap / read time per expert), within [1, max_sel]; the recent picks are read
// only while their requested share per pick is >= the router picks' (the round-time control showed that reads at the router's yield
// pay; a less productive read source dilutes that). Cost: one nth_element over `period` floats per period (WS_ADAPT_NS).
// WHY p75, not the median: sel_eff binds only in jobs whose gap is LONGER than sel_eff x texp -- a shorter gap is cut by the next
// request whatever sel_eff is (reads go in score order and stop at the halt), so a larger sel_eff costs those jobs nothing. The
// cap exists only to spare DRAM in the long gaps (lower-ranked picks, less likely requested). With p50 half of the jobs would stop
// reading with gap left, with p75 a quarter. Jobs whose selection was not ready never enter the quantile (they read nothing at any
// sel_eff; counting them as gap 0 drove sel_eff to 1 for every job -- review E1 (3), 230az sel_by_run_end 0.09).
// Known bias: texp comes from jobs whose reads completed (no contention spike in them), so it is on the fast side -> sel_eff high.
constexpr double kWarmGapQuantile = 0.75;
void warm_adapt(Warm& w) {
    const uint64_t t_a = warm_now();
    Warm::Adapt& A = w.ad;
    w.st[WS_ADAPT] += 1;
    if (!A.gap.empty()) {
        const size_t q = std::min(A.gap.size() - 1, (size_t) ((double) A.gap.size() * kWarmGapQuantile));
        std::nth_element(A.gap.begin(), A.gap.begin() + q, A.gap.end());
        w.st[WS_GAP_US] = A.gap[q];
    }
    if (A.rd_items >= 8) A.t_exp_us = A.rd_ns / A.rd_items / 1e3;
    w.st[WS_TEXP_US] = A.t_exp_us;
    if (A.gap_on && A.t_exp_us > 0) {
        const long n = std::lround(w.st[WS_GAP_US] / A.t_exp_us);
        w.sel_eff.store((int) std::max<long>(1, std::min<long>(w.max_sel, n)), std::memory_order_relaxed);
    } else if (!A.gap_on) {
        w.sel_eff.store(w.max_sel, std::memory_order_relaxed);
    }
    w.st[WS_SEL_EFF] = w.sel_eff.load(std::memory_order_relaxed);
    const double rc = w.st[WS_RECENT_SEL] + w.st[WS_RECENT_SHADOW], rq = w.st[WS_RECENT_REQ] + w.st[WS_RECENT_SHADOW_REQ];
    const double ts = w.st[WS_ROUTER_SEL], tq = w.st[WS_ROUTER_REQ];
    const double dc = rc - A.base[0], dq = rq - A.base[1], dts = ts - A.base[2], dtq = tq - A.base[3];
    bool rebase = true;
    if (!A.gate_on) {
        w.recent_on.store(1, std::memory_order_relaxed);
    } else if (dc >= A.min_n && dts >= A.min_n) {
        const double pr = dq / dc, pt = dtq / dts;
        w.st[WS_PREC_RECENT] = pr;
        w.st[WS_PREC_ROUTER] = pt;
        const bool on = pr >= pt;
        w.recent_on.store(on ? 1 : 0, std::memory_order_relaxed);
        w.st[on ? WS_RECENT_DECIDE_ON : WS_RECENT_DECIDE_OFF] += 1;
    } else {
        rebase = false;   // too few picks this period: the decision stands, the counts carry over into the next period
    }
    w.st[WS_RECENT_ON] = w.recent_on.load(std::memory_order_relaxed);
    if (rebase) { A.base[0] = rc; A.base[1] = rq; A.base[2] = ts; A.base[3] = tq; }
    A.gap.clear();
    A.rd_ns = A.rd_items = 0;
    w.st[WS_ADAPT_NS] += (double) (warm_now() - t_a);
}

// At the entry of a request for `layer` (readers and predictor already halted): what the job that targeted this layer achieved.
void warm_snapshot(Warm& w, int layer, WarmSnap& s) {
    s.valid = false;
    if (w.cur < 0) return;
    WarmJob& j = w.job[w.cur];
    // formhp-hostleak-1027: only the poller's marker -- this job's participants may still be inside (halted, not left)
    if (j.acct_layer != layer || w.st[WS_JOBS] == 0) {
        if (j.acct_layer >= 0 && j.acct_layer != layer) w.st[WS_ORPHAN] += 1;   // the targeted layer had no request (no CPU entries)
        j.acct_layer = -1;
        return;
    }
    j.acct_layer = -1;   // accounted once
    // formhp-e1-cpuwarm-1103: the gap this job had for its reads = reads' start (run end of the launching request, or the
    // selection if later) -> now (this request's entry halted them). A job whose selection was not ready read nothing and would
    // read nothing at any sel_eff: counted in WS_GAP_ZERO only, never in the quantile (review E1 (3)).
    const bool ready = j.sel_ready.load(std::memory_order_acquire) != 0;
    if (j.t_read > 0) {
        w.st[WS_GAP_N] += 1;
        if (!ready) {
            w.st[WS_GAP_ZERO] += 1;
        } else {
            const uint64_t now = warm_now(), start = std::max(j.t_read, j.t_sel);
            const float gap_us = now > start ? (float) ((double) (now - start) / 1e3) : 0.f;
            if ((int) w.ad.gap.size() < w.ad.period) w.ad.gap.push_back(gap_us);   // reserved: never reallocates
        }
    }
    if (!ready) return;   // halted before the router finished: nothing predicted
    s.valid = true;
    s.nsel = j.nsel;
    s.nread = std::min(j.nread, j.nsel);
    w.st[WS_ROUTER_NS] += (double) (j.t_sel - j.t_launch);
    uint64_t t_end = 0;
    bool all = true;
    for (int b = 0; b < s.nsel; ++b) {
        s.row[b] = j.sel_row[b];
        s.recent[b] = j.sel_recent[b] != 0;
        if (b >= s.nread) {   // shadow pick: selected, never read
            s.full[b] = s.started[b] = false;
            w.st[WS_RECENT_SHADOW] += 1;
            continue;
        }
        if (s.recent[b]) w.st[WS_RECENT_SEL] += 1;
        else w.st[WS_ROUTER_SEL] += 1;
        bool full = true, started = false;
        for (int p = 0; p < w.npools; ++p) {
            if (!(j.pool_mask & (1u << p))) continue;
            const WarmJob::PoolRd& rd = j.rd[p];
            if (rd.nchunks == 0) continue;   // the pool reads nothing of this job (no rows: capacity split)
            const int d = rd.done[b].load(std::memory_order_acquire);
            full = full && d >= rd.need[b];
            started = started || d > 0 || rd.claim.load(std::memory_order_acquire) > rd.first[b];
        }
        s.full[b] = full;
        s.started[b] = started;
    }
    for (int p = 0; p < w.npools; ++p) {
        if (!(j.pool_mask & (1u << p)) || j.rd[p].nchunks == 0) continue;
        const uint64_t te = j.rd[p].t_end.load(std::memory_order_acquire);
        if (te == 0) all = false;
        t_end = std::max(t_end, te);
    }
    if (all && s.nread > 0 && j.t_read > 0 && t_end > 0) {
        const uint64_t start = std::max(j.t_read, j.t_sel);
        const double rd = t_end > start ? (double) (t_end - start) : 0.0;
        w.st[WS_READ_NS] += rd;   // from the reads' start
        w.st[WS_READ_JOBS] += 1;
        w.ad.rd_ns += rd;         // formhp-e1-cpuwarm-1103: the read time per expert of this period
        w.ad.rd_items += s.nread;
    }
    w.st[WS_SEL] += s.nread;
    if ((int) w.ad.gap.size() >= w.ad.period) warm_adapt(w);
}

// After the request's run: hits / misses of its distinct CPU experts (`rows`, n of them) against the snapshot, the window
// count, and the fit sums of the request time (dt_ns, non-empty requests) on (cold items, warm items).
void warm_account(Warm& w, int layer, const int32_t* rows, int n, uint64_t dt_ns, const WarmSnap& s) {
    if (layer <= w.last_layer) w.st[WS_WINDOWS] += 1;
    w.last_layer = layer;
    int hits = 0;
    // formhp-cputuer-1027: temporal reuse against this layer's previous non-empty request, then this request becomes it
    std::atomic<int32_t>* rec = w.recent ? &w.recent[(size_t) layer * Warm::kRecent] : nullptr;
    const int rec_n = rec ? std::min(Warm::kRecent, std::max(0, (int) w.recent_n[(size_t) layer].load(std::memory_order_relaxed))) : 0;
    auto in_recent = [&](int32_t r) {
        for (int q = 0; q < rec_n; ++q) if (rec[q].load(std::memory_order_relaxed) == r) return true;
        return false;
    };
    for (int i = 0; i < n; ++i) if (in_recent(rows[i])) w.st[WS_RECUR] += 1;
    if (s.valid) {
        w.st[WS_WARM_REQS] += 1;
        w.st[WS_ITEMS] += n;
        bool used[kWarmMaxSel] = {};
        for (int i = 0; i < n; ++i) {
            int b = 0;
            while (b < s.nsel && s.row[b] != rows[i]) ++b;
            if (b < s.nsel && b >= s.nread) {   // formhp-e1-cpuwarm-1103: a shadow recent pick -- requested, but not read: a miss
                w.st[WS_RECENT_SHADOW_REQ] += 1;
                w.st[WS_MISS] += 1;
                if (in_recent(rows[i])) w.st[WS_RECUR_MISS] += 1;
                continue;
            }
            if (b == s.nsel) {
                w.st[WS_MISS] += 1;
                if (in_recent(rows[i])) w.st[WS_RECUR_MISS] += 1;
                continue;
            }
            used[b] = true;
            w.st[s.recent[b] ? WS_RECENT_REQ : WS_ROUTER_REQ] += 1;   // formhp-e1-cpuwarm-1103: requested share per pick
            if (s.full[b]) {
                w.st[WS_HIT_FULL] += 1;
                ++hits;
                if (s.recent[b]) w.st[WS_RECENT_HIT] += 1;
            }
            else if (s.started[b]) w.st[WS_HIT_PART] += 1;
            else w.st[WS_CUT] += 1;
        }
        for (int b = 0; b < s.nread; ++b) if (s.full[b] && !used[b]) w.st[WS_WASTED] += 1;
    }
    if (rec != nullptr && n > 0) {
        const int m = std::min(n, Warm::kRecent);
        w.recent_n[(size_t) layer].store(0, std::memory_order_relaxed);
        for (int q = 0; q < m; ++q) rec[q].store(rows[q], std::memory_order_relaxed);
        w.recent_n[(size_t) layer].store(m, std::memory_order_release);
    }
    if (n > 0) {
        const double x1 = (double) (n - hits), x2 = (double) hits, y = (double) dt_ns;
        w.st[WS_RN] += 1; w.st[WS_RX1] += x1; w.st[WS_RX2] += x2; w.st[WS_RY] += y;
        w.st[WS_RX1X1] += x1 * x1; w.st[WS_RX2X2] += x2 * x2; w.st[WS_RX1X2] += x1 * x2;
        w.st[WS_RX1Y] += x1 * y; w.st[WS_RX2Y] += x2 * y;
    }
}

// Stop everything of the warm-up and wait until no participant is inside (config change, self-test, free).
void warm_quiesce(Warm& w) {
    warm_halt(w.g);
    warm_halt_pred(w);
    for (unsigned it = 0;; ++it) {
        bool busy = w.g->warm_busy.load(std::memory_order_seq_cst) != 0;
        for (int s = 0; s < kWarmSlots; ++s) busy = busy || w.job[s].busy.load(std::memory_order_seq_cst) != 0;
        if (!busy) break;
        _mm_pause();
        if ((it & 255) == 0) sched_yield();
    }
}

void warm_pred_stop(Warm& w) {
    if (w.pred == nullptr) return;
    warm_halt_pred(w);
    w.pred->join();
    delete w.pred;
    w.pred = nullptr;
    w.pred_threads = 0;
    w.st[WS_PRED_THREADS] = 0;
}

void warm_free(TierAdapter* a) {
    if (a->warm == nullptr) return;
    warm_pred_stop(*a->warm);
    warm_quiesce(*a->warm);
    delete a->warm;
    a->warm = nullptr;
}

}  // namespace

extern "C" {

int formhp_expertref_size() { return (int) sizeof(ExpertRef); }
// ordinal -> code table of TierErr (the test pins it against the Python names): OK, LAYER, ID_RANGE, NO_EXPERT, GEOMETRY, KERNEL, NOT_SENT
int formhp_tier_err_code(int ordinal) {
    static const int codes[] = {TIER_OK, TIER_ERR_LAYER, TIER_ERR_ID_RANGE, TIER_ERR_NO_EXPERT, TIER_ERR_GEOMETRY, TIER_ERR_KERNEL, TIER_ERR_NOT_SENT};
    return ordinal >= 0 && ordinal < 7 ? codes[ordinal] : -1;
}

void* formhp_tier_adapter_create(void* group, int n_layers, int n_experts) {
    if (group == nullptr || n_layers <= 0 || n_experts <= 0) return nullptr;
    TierAdapter* a = new TierAdapter();
    a->g = (Group*) group;
    a->n_layers = n_layers;
    a->n_experts = n_experts;
    a->refs.assign((size_t) n_layers * n_experts, ExpertRef{nullptr, nullptr, 0.f, 0.f, 0.f, 0, 0, 0});
    return a;
}
void formhp_tier_adapter_destroy(void* h) {
    TierAdapter* a = (TierAdapter*) h;
    {
        std::lock_guard<std::mutex> lk(a->m);
        warm_free(a);   // formhp-cpuwarm-1026: no warm-up participant may read the adapter's table after this
    }
    delete a;
}

// 0 ok, -1 bad index / geometry the kernel cannot take. `ref == nullptr` unregisters.
int formhp_tier_adapter_register(void* h, int layer, int expert, const ExpertRef* ref) {
    TierAdapter* a = (TierAdapter*) h;
    if (layer < 0 || layer >= a->n_layers || expert < 0 || expert >= a->n_experts) return -1;
    std::lock_guard<std::mutex> lk(a->m);
    ExpertRef& slot = a->refs[(size_t) layer * a->n_experts + expert];
    const bool had = slot.gu != nullptr;
    if (ref == nullptr || ref->gu == nullptr) {
        slot = ExpertRef{nullptr, nullptr, 0.f, 0.f, 0.f, 0, 0, 0};
        if (had) a->registered.fetch_sub(1);
        return 0;
    }
    if (!fmt_fits(ref->fmt, ref->n_embd, ref->n_ff) || ref->down == nullptr) return -1;
    slot = *ref;
    if (!had) a->registered.fetch_add(1);
    return 0;
}
// formhp-cpucold2: the door's heartbeat word (host address of the mailbox BEAT word); null = no ticking. Set before the
// poller starts; the adapter runs on the poller thread only, so the word keeps one writer thread.
void formhp_tier_adapter_set_beat(void* h, uint64_t* beat) { ((TierAdapter*) h)->beat = beat; }
int formhp_tier_adapter_registered(void* h) { return ((TierAdapter*) h)->registered.load(); }
void formhp_tier_adapter_stats(void* h, uint64_t* out) {
    TierAdapter* a = (TierAdapter*) h;
    std::lock_guard<std::mutex> lk(a->m);
    for (int i = 0; i < ST_N; ++i) out[i] = a->st[i];
}
int formhp_tier_adapter_nstats() { return ST_N; }
// formhp-cpucost-1026: out = [kCostN][kCostBins] counts, then [kCostN] ns sums (cap words). Returns kCostN * 1000 + kCostBins.
int formhp_tier_adapter_cost_hist(void* h, uint64_t* out, int cap) {
    TierAdapter* a = (TierAdapter*) h;
    std::lock_guard<std::mutex> lk(a->m);
    int k = 0;
    for (int n = 0; n < kCostN; ++n)
        for (int b = 0; b < kCostBins; ++b) if (k < cap) out[k++] = a->cost_hist[n][b];
    for (int n = 0; n < kCostN; ++n) if (k < cap) out[k++] = a->cost_sum_ns[n];
    return kCostN * 1000 + kCostBins;
}

// One door-shaped request on `g` over the expert table `refs` (n_refs entries, gu == nullptr = absent):
//     out[r] = sum_j  w[r][j] * expert(ids[r][j])(x[r])        (ids[r][j] < 0 = not mine; j ascending per row)
// Shared by the poller's adapter (registered table, under the adapter mutex) and the eager engine's direct call
// (formhp_tier_run_refs: a per-call table the Python side keeps current, formhp-cpucold-1026). The miss union is taken
// here (Basalt): each expert is read ONCE per request for all rows that routed to it. `st` (ST_N words) may be null.
// bf16 row -> f32 (exact: the bf16 bits are the high half of the f32), 8 lanes at a time.
inline void widen_bf16(const uint16_t* x, uint32_t n, float* dst) {
    uint32_t h = 0;
    for (; h + 8 <= n; h += 8) {
        const __m256i v = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) (x + h))), 16);
        _mm256_storeu_ps(dst + h, _mm256_castsi256_ps(v));
    }
    for (; h < n; ++h) { const uint32_t bits = (uint32_t) x[h] << 16; std::memcpy(dst + h, &bits, 4); }
}

// The 5090 sends the rows it has an expert here for (formhp_xchg_kernels.cu, formhp_putgrid_body); another one says so in its first 16 bytes (formhp_no_h: eight BF16 no activation has). A row that is computed with
// and carries that is an answer nobody would know to be wrong.
static bool row_not_sent(const uint16_t* x) {
    static const uint32_t no_h[4] = {0x80010001u, 0x80010001u, 0x80010001u, 0x80010001u};
    return std::memcmp(x, no_h, sizeof no_h) == 0;
}

static int tier_run(Group* g, const ExpertRef* layer_refs, int n_refs, const FormhpTierCall* c, uint64_t* st, TierScratch& S,
                    uint64_t* beat = nullptr, bool prompt = false) {
    const uint64_t t0 = mono_ns();
    const uint32_t H = c->geom.hidden, K = c->geom.topk, R = c->n_rows;
    uint64_t dummy[ST_N] = {};
    if (st == nullptr) st = dummy;
    st[ST_CALLS]++;
    st[ST_ROWS] += R;
    auto fail = [&](int err) { st[ST_ERRORS]++; st[ST_LAST_ERR] = (uint64_t) err; return err; };
    if (layer_refs == nullptr) {
        std::memset(c->out, 0, (size_t) R * H * sizeof(float));   // the entry point writes ALL n_rows rows
        return fail(TIER_ERR_LAYER);
    }
    if (S.item_of_expert.size() < (size_t) n_refs) S.item_of_expert.resize((size_t) n_refs, -1);
    S.expert_of_item.clear(); S.item_nt.clear(); S.item_last_row.clear();
    S.use_item.assign((size_t) R * K, -1);
    S.use_tok.assign((size_t) R * K, 0);
    // pass 1: which experts, which rows (the miss union, Basalt: each expert is read ONCE per request for all its rows)
    int err = TIER_OK;
    for (uint32_t r = 0; r < R && err == TIER_OK; ++r) {
        for (uint32_t j = 0; j < K; ++j) {
            const int32_t id = c->ids[(size_t) r * K + j];
            if (id < 0) continue;
            if (id >= n_refs) { err = TIER_ERR_ID_RANGE; break; }
            const ExpertRef& e = layer_refs[id];
            if (e.gu == nullptr) { err = TIER_ERR_NO_EXPERT; break; }
            if ((uint32_t) e.n_embd != H) { err = TIER_ERR_GEOMETRY; break; }
            int32_t it = S.item_of_expert[id];
            if (it < 0) {
                it = S.item_of_expert[id] = (int32_t) S.expert_of_item.size();
                S.expert_of_item.push_back(id);
                S.item_nt.push_back(0);
                S.item_last_row.push_back(-1);
            }
            if (S.item_last_row[it] != (int32_t) r) { S.item_last_row[it] = (int32_t) r; S.item_nt[it]++; }
            S.use_item[(size_t) r * K + j] = it;
            S.use_tok[(size_t) r * K + j] = S.item_nt[it] - 1;
        }
    }
    const size_t n_items = S.expert_of_item.size();
    for (size_t i = 0; i < n_items; ++i) S.item_of_expert[S.expert_of_item[i]] = -1;   // the table is all -1 again
    if (err != TIER_OK) {
        std::memset(c->out, 0, (size_t) R * H * sizeof(float));
        return fail(err);
    }
    if (n_items == 0) {
        std::memset(c->out, 0, (size_t) R * H * sizeof(float));
        return TIER_OK;
    }
    // CSR of the rows per item, and the rows that need an activation at all
    S.item_off.resize(n_items + 1);
    S.item_off[0] = 0;
    for (size_t i = 0; i < n_items; ++i) S.item_off[i + 1] = S.item_off[i] + S.item_nt[i];
    const int32_t total = S.item_off[n_items];
    S.item_rows.resize((size_t) total);
    S.tok_of_row.assign(R, -1);
    for (uint32_t r = 0; r < R; ++r)
        for (uint32_t j = 0; j < K; ++j) {
            const int32_t it = S.use_item[(size_t) r * K + j];
            if (it < 0) continue;
            S.item_rows[(size_t) S.item_off[it] + S.use_tok[(size_t) r * K + j]] = (int32_t) r;
            S.tok_of_row[r] = 0;
        }
    if (H >= 8)
        for (uint32_t r = 0; r < R; ++r)
            if (S.tok_of_row[r] >= 0 && row_not_sent(c->x + (size_t) r * H)) {
                std::memset(c->out, 0, (size_t) R * H * sizeof(float));
                return fail(TIER_ERR_NOT_SENT);
            }
    S.items.resize(n_items);
    S.os.resize((size_t) total * H);
    S.actp.resize((size_t) total);
    S.act_tab.resize(n_items);
    uint64_t bytes = 0;
    for (size_t i = 0; i < n_items; ++i) {
        const ExpertRef& e = layer_refs[S.expert_of_item[i]];
        Item& it = S.items[i];
        std::memset(&it, 0, sizeof(Item));
        it.gu = e.gu; it.down = e.down; it.x = nullptr; it.out = S.os.data() + (size_t) S.item_off[i] * H;
        it.sg = e.sg; it.su = e.su; it.sd = e.sd;
        it.n_embd = e.n_embd; it.n_ff = e.n_ff; it.nt = S.item_nt[i]; it.pad = prompt && fmt_ext(e.fmt) ? e.fmt | kFmtPrompt : e.fmt;
        if (!fmt_fits(e.fmt, it.n_embd, it.n_ff)) {
            std::memset(c->out, 0, (size_t) R * H * sizeof(float));
            return fail(TIER_ERR_GEOMETRY);
        }
        bytes += (uint64_t) ((size_t) e.n_ff * (gate_row_bytes(e.fmt, e.n_embd) + up_row_bytes(e.fmt, e.n_embd)) +
                             (size_t) e.n_embd * down_row_bytes(e.fmt, e.n_ff));
    }
    int rc;
    {
        std::lock_guard<std::mutex> run_lk(g->run_mu);   // the kernel knob is read once, for the records AND the run
        // pass 2: ONE prepared activation per touched row (bf16 -> f32 -> the kernel's record), shared by every item
        // that row routed to; the old body gathered and quantised x once per (item, row)
        const size_t ab = (act_bytes(g->kn.kernel, (int) H) + 31) & ~(size_t) 31;
        uint32_t ntok = 0;
        for (uint32_t r = 0; r < R; ++r) if (S.tok_of_row[r] >= 0) S.tok_of_row[r] = (int32_t) ntok++;
        if (S.prep.size() < (size_t) ntok * ab + 32) S.prep.resize((size_t) ntok * ab + 32);
        uint8_t* pbase = (uint8_t*) (((uintptr_t) S.prep.data() + 31) & ~(uintptr_t) 31);
        S.xf.resize(H);
        for (uint32_t r = 0; r < R; ++r) {
            if (S.tok_of_row[r] < 0) continue;
            uint8_t* rec = pbase + (size_t) S.tok_of_row[r] * ab;
            if (kernel_w16(g->kn.kernel)) {   // formhp-cpuw4a16-1029: the record is the widened row itself (exact)
                widen_bf16(c->x + (size_t) r * H, H, (float*) rec);
                continue;
            }
            widen_bf16(c->x + (size_t) r * H, H, S.xf.data());
            quant_act(g->kn.kernel, S.xf.data(), (int) H, rec);
        }
        for (size_t i = 0; i < n_items; ++i) {
            for (int32_t t = 0; t < S.item_nt[i]; ++t) {
                const int32_t row = S.item_rows[(size_t) S.item_off[i] + t];
                S.actp[(size_t) S.item_off[i] + t] = pbase + (size_t) S.tok_of_row[row] * ab;
            }
            S.act_tab[i] = S.actp.data() + S.item_off[i];
        }
        rc = group_run_locked(g, S.items.data(), (int) n_items, beat, S.act_tab.data());
    }
    if (rc != 0) {
        std::memset(c->out, 0, (size_t) R * H * sizeof(float));
        return fail(TIER_ERR_KERNEL);
    }
    // combine: out[r] = sum_j w[r][j] * expert_j(x[r]), j ascending; a row without a CPU expert is written 0
    for (uint32_t r = 0; r < R; ++r) {
        float* __restrict orow = c->out + (size_t) r * H;
        bool first = true;
        for (uint32_t j = 0; j < K; ++j) {
            const int32_t it = S.use_item[(size_t) r * K + j];
            if (it < 0) continue;
            const float w = c->w[(size_t) r * K + j];
            const float* __restrict src = S.os.data() + ((size_t) S.item_off[it] + S.use_tok[(size_t) r * K + j]) * H;
            if (first) {
                for (uint32_t h = 0; h < H; ++h) orow[h] = 0.f + w * src[h];   // == the old memset + "+=" (signed zero too)
                first = false;
            } else {
                for (uint32_t h = 0; h < H; ++h) orow[h] += w * src[h];
            }
        }
        if (first) std::memset(orow, 0, (size_t) H * sizeof(float));
    }
    const uint64_t dt = mono_ns() - t0;
    st[ST_UNIQUE_EXPERTS] += n_items;
    st[ST_BYTES] += bytes;
    st[ST_COMPUTE_NS] += dt;
    if (dt > st[ST_MAX_COMPUTE_NS]) st[ST_MAX_COMPUTE_NS] = dt;
    return TIER_OK;
}

// The FormhpCpuTierFn of the door poller. user = TierAdapter*.
// formhp-cascadegrow-1027 (f): one layer-0 request of the warm-up's round-time control (poller thread). Returns whether the
// warm-up runs for the requests until the next layer-0 request.
static double ctl_median(std::vector<double>& v) {
    if (v.empty()) return 0.0;
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
}
static void ctl_round(Warm& w, uint64_t now) {
    Warm::Ctl& c = w.ctl;
    w.st[WS_CTL] = c.enabled;
    if (!c.enabled) {
        c.on = true;
        w.st[WS_CTL_ON] = 1;
        return;
    }
    if (c.t_round != 0 && now > c.t_round) {
        c.cur.push_back((double) (now - c.t_round) / 1e3);
        w.st[c.on ? WS_CTL_ROUNDS_ON : WS_CTL_ROUNDS_OFF] += 1;
    }
    c.t_round = now;
    if (c.left > 0) {
        --c.left;
        return;
    }
    // a block ended (or the first call, phase -1): book it, move on
    if (c.phase >= 0 && c.phase < 4) c.med[c.phase] = ctl_median(c.cur);
    c.cur.clear();
    int next;
    if (c.phase == 4) next = --c.hold_left > 0 ? 4 : 0;   // hold, then probe again
    else next = c.phase + 1;
    if (next == 4 && c.phase == 3) {   // both pairs measured: ON wins only by more than the margin of the round time
        const double off = 0.5 * (c.med[1] + c.med[3]), on = 0.5 * (c.med[0] + c.med[2]);
        const double gain = off - on;
        w.st[WS_CTL_GAIN_US] = gain;
        c.on = gain > off * (double) c.margin_permille / 1000.0;
        w.st[c.on ? WS_CTL_DECIDE_ON : WS_CTL_DECIDE_OFF] += 1;
        c.hold_left = c.hold;
    } else if (next < 4) {
        c.on = (next % 2) == 0;   // probe blocks 0, 2 ON; 1, 3 OFF
    }
    c.phase = next;
    c.left = c.blk - 1;
    w.st[WS_CTL_ON] = c.on ? 1 : 0;
}

int formhp_door_tier_fn(void* user, const FormhpTierCall* c) {
    TierAdapter* a = (TierAdapter*) user;
    std::lock_guard<std::mutex> lk(a->m);
    if (c->layer >= (uint32_t) a->n_layers) {
        a->st[ST_CALLS]++;
        a->st[ST_ROWS] += c->n_rows;
        std::memset(c->out, 0, (size_t) c->n_rows * c->geom.hidden * sizeof(float));
        a->st[ST_ERRORS]++;
        a->st[ST_LAST_ERR] = TIER_ERR_LAYER;
        return TIER_ERR_LAYER;
    }
    // formhp-cpuwarm-1026: stop the warm-up at once (its reads compete with this request's) and take what it achieved.
    // formhp-cputuer-1027: and launch the NEXT layer's job right here, not after the run: its predictor (layer l+1's int8
    // router on this request's rows) runs on the predictor threads WHILE this request computes, so its selection is ready
    // when the run ends and the reads start at once (formb69: router_us 78-86 of a ~150 us gap, read_done
    // 0.07-0.23 -- the reads began after the router and were cut by the next request).
    Warm* const W = a->warm;
    WarmSnap snap;
    int slot = -1;
    if (W != nullptr) {
        warm_halt(a->g);
        warm_halt_pred(*W);
        warm_snapshot(*W, (int) c->layer, snap);
        if (c->layer == 0) ctl_round(*W, mono_ns());   // formhp-cascadegrow-1027 (f): the round-time control
        if (W->ctl.on && c->layer + 1 < (uint32_t) W->L) slot = warm_launch(*W, (int) c->layer + 1, c->x, (int) c->n_rows);
    }
    const uint64_t u0 = a->st[ST_UNIQUE_EXPERTS], t0 = a->st[ST_COMPUTE_NS];
    const int rc = tier_run(a->g, a->refs.data() + (size_t) c->layer * a->n_experts, a->n_experts, c, a->st, a->scr, a->beat);
    if (rc == TIER_OK) {
        const uint64_t n = a->st[ST_UNIQUE_EXPERTS] - u0;
        const uint64_t dt = a->st[ST_COMPUTE_NS] - t0;   // 0 for an empty request (it returns before the clock is read)
        const int k = n < (uint64_t) kCostN ? (int) n : kCostN - 1;
        if (n > 0) {
            a->cost_hist[k][cost_bin(dt)]++;
            a->cost_sum_ns[k] += dt;
        }
        if (W != nullptr) {
            warm_account(*W, (int) c->layer, a->scr.expert_of_item.data(), (int) n, dt, snap);
            // the next layer's reads, while the GPU runs its dense part (Basalt verify.cpp:3957-3969)
            warm_launch_read(*W, slot);
        }
    } else if (W != nullptr) {
        warm_halt_pred(*W);
    }
    return rc;
}

// formhp-cpucold-1026: the same request served directly on `group` from a caller-owned expert table (no adapter, no
// mutex: the group's run mutex serialises it against any other run on the same group). This is what the eager
// engine (formhp_construct.Avx2CpuEngine) calls -- ONE ctypes call per layer instead of a Python loop over experts,
// and the GIL is released for the grouping, the kernel and the combine. `st`: ST_N counters (may be null).
int formhp_tier_run_refs(void* group, const ExpertRef* refs, int n_refs, const FormhpTierCall* c, uint64_t* st) {
    if (group == nullptr || n_refs < 0) return TIER_ERR_LAYER;
    thread_local TierScratch scr;   // the eager engine's thread(s): one scratch each
    return tier_run((Group*) group, refs, n_refs, c, st, scr);
}
// gguf-cpu16-1229: .. for a window of a prompt
int formhp_tier_run_prompt(void* group, const ExpertRef* refs, int n_refs, const FormhpTierCall* c, uint64_t* st) {
    if (group == nullptr || n_refs < 0) return TIER_ERR_LAYER;
    thread_local TierScratch scr;
    return tier_run((Group*) group, refs, n_refs, c, st, scr, nullptr, true);
}

// ---- formhp-cpuwarm-1026: the warm-up's C ABI -------------------------------------------------------------------------
// Configure (or, rq == null, switch off) the adapter's warm-up. The tables are the caller's and must outlive the adapter (or a
// later call that replaces them): rq [L][E][H] int8 router rows, rs [L][E][H/32] fp32 scales, row_of [L][E] global expert ->
// CPU arena row (< 0 = a GPU holds it). max_sel = experts read per job (1 = Basalt). 0 ok; -1 bad geometry; -2 no pool.
// formhp-e1-cpuwarm-1103: `bits` = the router table's width -- 8: rq is [L][E][H] int8; 4: rq is [L][E][H/2] bytes in Basalt's
// CpuWarm layout (verify.cpp:74-79: per 32 values 16 bytes, value i low nibble of byte i, value i + 16 high nibble, code + 8),
// rs the per-32 scale (amax / 7). formhp_warm_config = bits 8 (the 1026 ABI).
int formhp_warm_config_bits(void* h, const void* rq, const float* rs, const int32_t* row_of, int L, int E, int H, int K, int max_sel,
                            int bits) {
    TierAdapter* a = (TierAdapter*) h;
    std::lock_guard<std::mutex> lk(a->m);
    warm_free(a);
    if (rq == nullptr) return 0;
    if (rs == nullptr || row_of == nullptr || L != a->n_layers || E <= 0 || H <= 0 || H % 32 != 0 || K <= 0 || K > kWarmMaxK ||
        max_sel <= 0 || (bits != 4 && bits != 8))
        return -1;
    const int np = (int) a->g->pools.size();
    if (np <= 0 || np > kWarmMaxPools) return -2;
    Warm* w = new Warm();
    w->a = a; w->g = a->g;
    w->bits = bits;
    if (bits == 4) w->rq4 = (const uint8_t*) rq;
    else w->rq = (const int8_t*) rq;
    w->rs = rs; w->row_of.store(row_of);
    w->L = L; w->E = E; w->H = H; w->NB = H / 32; w->K = K; w->max_sel = std::min(max_sel, kWarmMaxSel);
    w->sel_eff.store(w->max_sel);   // formhp-e1-cpuwarm-1103: the cap until the first measured period
    w->ad.gap.reserve((size_t) w->ad.period);
    w->npools = np;
    for (int s = 0; s < kWarmSlots; ++s) {
        WarmJob& j = w->job[s];
        j.pctx = WarmCtx{w, s, -1};
        for (int p = 0; p < np; ++p) j.rctx[p] = WarmCtx{w, s, p};
        j.xq.assign((size_t) kWarmMaxTok * H, 0);
        j.xd.assign((size_t) kWarmMaxTok * w->NB, 0.f);
        j.logits.assign((size_t) kWarmMaxTok * E, 0.f);
        j.score.assign((size_t) E, 0.f);
        for (int p = 0; p < np; ++p) j.rd[p].list.reserve(1024);   // no allocation on the request path for typical experts
    }
    w->recent.reset(new std::atomic<int32_t>[(size_t) L * Warm::kRecent]);
    w->recent_n.reset(new std::atomic<int32_t>[(size_t) L]);
    for (size_t i = 0; i < (size_t) L * Warm::kRecent; ++i) w->recent[i].store(-1);
    for (int l = 0; l < L; ++l) w->recent_n[(size_t) l].store(0);
    w->st[WS_MAX_SEL] = w->max_sel;
    w->st[WS_ENABLED] = 1;
    w->st[WS_ROUTER_BITS] = bits;
    w->st[WS_SEL_EFF] = w->max_sel;
    w->st[WS_RECENT_ON] = 1;
    w->st[WS_GAP_SEL_ON] = w->ad.gap_on;
    w->st[WS_RGATE_ON] = w->ad.gate_on;
    a->warm = w;
    return 0;
}
int formhp_warm_config(void* h, const int8_t* rq, const float* rs, const int32_t* row_of, int L, int E, int H, int K, int max_sel) {
    return formhp_warm_config_bits(h, rq, rs, row_of, L, E, H, K, max_sel, 8);
}
// formhp-e1-cpuwarm-1103: the adapt step (poller). gap_on: sel_eff from the measured gap (0 = sel_eff = max_sel, the 1026-1103
// behaviour); gate_on: recent picks read only while they are requested at least as often per pick as the router's (0 = always
// read); period = gap samples per decision (>= 16); min_n = picks of each kind a recent decision needs. -1 off.
int formhp_warm_set_adapt(void* h, int gap_on, int gate_on, int period, int min_n) {
    TierAdapter* a = (TierAdapter*) h;
    std::lock_guard<std::mutex> lk(a->m);
    if (a->warm == nullptr) return -1;
    Warm& w = *a->warm;
    Warm::Adapt& A = w.ad;
    A.gap_on = gap_on ? 1 : 0;
    A.gate_on = gate_on ? 1 : 0;
    A.period = std::max(16, period);
    A.min_n = std::max(1, min_n);
    A.gap.clear();
    A.gap.reserve((size_t) A.period);
    A.rd_ns = A.rd_items = 0;
    A.base[0] = w.st[WS_RECENT_SEL] + w.st[WS_RECENT_SHADOW];
    A.base[1] = w.st[WS_RECENT_REQ] + w.st[WS_RECENT_SHADOW_REQ];
    A.base[2] = w.st[WS_ROUTER_SEL];
    A.base[3] = w.st[WS_ROUTER_REQ];
    w.sel_eff.store(w.max_sel);
    w.recent_on.store(1);
    w.st[WS_SEL_EFF] = w.max_sel;
    w.st[WS_RECENT_ON] = 1;
    w.st[WS_GAP_SEL_ON] = A.gap_on;
    w.st[WS_RGATE_ON] = A.gate_on;
    return 0;
}
// Test hook (formhp-e1-cpuwarm-1103): one job's booking exactly as warm_snapshot does it at the request entry -- ready = 0: a job
// whose selection was not ready (gap_zero only); else its gap (us) and, if rd_items > 0, its completed read time / items; closes
// the period when it is full. Returns sel_eff, -1 off.
int formhp_warm_test_adapt_sample(void* h, double gap_us, double rd_ns, int rd_items, int ready) {
    TierAdapter* a = (TierAdapter*) h;
    std::lock_guard<std::mutex> lk(a->m);
    if (a->warm == nullptr) return -1;
    Warm& w = *a->warm;
    w.st[WS_GAP_N] += 1;
    if (!ready) {
        w.st[WS_GAP_ZERO] += 1;
        return w.sel_eff.load();
    }
    if ((int) w.ad.gap.size() < w.ad.period) w.ad.gap.push_back((float) gap_us);
    if (rd_items > 0) { w.ad.rd_ns += rd_ns; w.ad.rd_items += rd_items; }
    if ((int) w.ad.gap.size() >= w.ad.period) warm_adapt(w);
    return w.sel_eff.load();
}
// Test hook (formhp-e1-cpuwarm-1103): force sel_eff / recent_on (< 0 = keep); returns sel_eff * 10 + recent_on, -1 off.
int formhp_warm_test_force(void* h, int sel_eff, int recent_on) {
    TierAdapter* a = (TierAdapter*) h;
    std::lock_guard<std::mutex> lk(a->m);
    if (a->warm == nullptr) return -1;
    Warm& w = *a->warm;
    if (sel_eff >= 0) w.sel_eff.store(std::max(1, std::min(w.max_sel, sel_eff)));
    if (recent_on >= 0) w.recent_on.store(recent_on ? 1 : 0);
    w.st[WS_SEL_EFF] = w.sel_eff.load();
    w.st[WS_RECENT_ON] = w.recent_on.load();
    return w.sel_eff.load() * 10 + w.recent_on.load();
}
// formhp-cputuer-1027: the predictor threads (n cpus, one pinned thread each; n = 0 = none: the pool workers predict after the
// run, the 1026 order). 0 ok, -1 warm-up off.
int formhp_warm_set_predictor(void* h, const int* cpus, int n) {
    TierAdapter* a = (TierAdapter*) h;
    std::lock_guard<std::mutex> lk(a->m);
    if (a->warm == nullptr) return -1;
    Warm& w = *a->warm;
    warm_pred_stop(w);
    warm_quiesce(w);
    if (n > 0 && cpus != nullptr) {
        w.pred = new Pool();
        w.pred->spin_ns.store(w.pred_spin_ns);   // formhp-doorspin-1027: before start (the threads read it at their first idle)
        w.pred->start(std::vector<int>(cpus, cpus + n));
        w.pred_threads = n;
    }
    w.st[WS_PRED_THREADS] = w.pred_threads;
    return 0;
}
// formhp-doorspin-1027: the predictor threads' idle spin in us (see Warm::pred_spin_ns; default 0 = wake by notify). spin_us < 0
// only reads. Returns the value in force BEFORE the call, -1 warm-up off. Applies to running predictor threads at their next idle.
int formhp_warm_pred_spin(void* h, int spin_us) {
    TierAdapter* a = (TierAdapter*) h;
    std::lock_guard<std::mutex> lk(a->m);
    if (a->warm == nullptr) return -1;
    Warm& w = *a->warm;
    const int prev = (int) (w.pred_spin_ns / 1000ull);
    if (spin_us >= 0) {
        w.pred_spin_ns = (uint64_t) spin_us * 1000ull;
        if (w.pred != nullptr) w.pred->spin_ns.store(w.pred_spin_ns);
    }
    return prev;
}
// Re-point the residency table (the swap cascade's host mirror, edited in place). 0 ok, -1 warm-up off.
int formhp_warm_set_rows(void* h, const int32_t* row_of) {
    TierAdapter* a = (TierAdapter*) h;
    std::lock_guard<std::mutex> lk(a->m);
    if (a->warm == nullptr || row_of == nullptr) return -1;
    a->warm->row_of.store(row_of, std::memory_order_release);
    return 0;
}
int formhp_warm_nstats() { return WS_N; }
// formhp-cascadegrow-1027 (f): the round-time control. enabled 0 = always on; blk = rounds per probe block, hold = blocks the
// decision holds, margin_permille = how much of the round time ON must save. -1 off (no warm-up configured).
// Test hook (formhp-cascadegrow-1027): a participant that cannot leave slot `slot` (delta +1 enters, -1 leaves). -1 off / bad slot.
// formhp-hostleak-1027 test hooks. pause: park the next selecting participant at program point `point` (1 = before the
// selection, 2 = between scoring and the row read; 0 = release). paused: the point a participant is parked at now (0 = none).
int formhp_warm_test_pause(void* h, int point) {
    TierAdapter* a = (TierAdapter*) h;
    Warm* w = a->warm;
    if (w == nullptr) return -1;
    w->test_pause.store(point, std::memory_order_seq_cst);
    return 0;
}
int formhp_warm_test_paused(void* h) {
    TierAdapter* a = (TierAdapter*) h;
    Warm* w = a->warm;
    return w == nullptr ? -1 : w->test_paused.load(std::memory_order_seq_cst);
}
// The state of job `slot`: out = [busy, sel_ready, nsel, list capacity max over pools (entries), list size max, rows...].
// Returns the number of values written, -1 off / bad slot.
int formhp_warm_test_job(void* h, int slot, int64_t* out, int cap) {
    TierAdapter* a = (TierAdapter*) h;
    Warm* w = a->warm;
    if (w == nullptr || slot < 0 || slot >= kWarmSlots || cap < 5) return -1;
    WarmJob& j = w->job[slot];
    int64_t cmax = 0, smax = 0;
    for (int p = 0; p < w->npools; ++p) {
        cmax = std::max<int64_t>(cmax, (int64_t) j.rd[p].list.capacity());
        smax = std::max<int64_t>(smax, (int64_t) j.rd[p].list.size());
    }
    int n = 0;
    out[n++] = j.busy.load(std::memory_order_seq_cst);
    out[n++] = j.sel_ready.load(std::memory_order_acquire);
    out[n++] = j.nread;   // formhp-e1-cpuwarm-1103: the read picks (the shadow ones follow in sel_row, never in a list)
    out[n++] = cmax;
    out[n++] = smax;
    for (int b = 0; b < j.nread && b < kWarmMaxSel && n < cap; ++b) out[n++] = j.sel_row[b];
    return n;
}
// formhp-hostleak-1027 test hook: the read chunks the list builder makes of `ref` (all rows; 0 = refused). -1 bad args.
int formhp_warm_build_check(void* h, const ExpertRef* ref) {
    (void) h;
    if (ref == nullptr) return -1;
    std::vector<WarmRd> out;
    warm_ref_chunks(*ref, 0, 0, ref->n_ff, 0, ref->n_embd, out);
    return (int) out.size();
}
int formhp_warm_test_hold_slot(void* h, int slot, int delta) {
    TierAdapter* a = (TierAdapter*) h;
    std::lock_guard<std::mutex> lk(a->m);
    if (a->warm == nullptr || slot < 0 || slot >= kWarmSlots) return -1;
    a->warm->job[slot].busy.fetch_add(delta, std::memory_order_seq_cst);
    return a->warm->cur;
}
// Test hook: one layer-0 round of the control at time `now_ns` (as the poller would); returns 1 = the warm-up runs, -1 off.
int formhp_warm_ctl_step(void* h, uint64_t now_ns) {
    TierAdapter* a = (TierAdapter*) h;
    std::lock_guard<std::mutex> lk(a->m);
    if (a->warm == nullptr) return -1;
    ctl_round(*a->warm, now_ns);
    return a->warm->ctl.on ? 1 : 0;
}
int formhp_warm_set_ctl(void* h, int enabled, int blk, int hold, int margin_permille) {
    TierAdapter* a = (TierAdapter*) h;
    std::lock_guard<std::mutex> lk(a->m);
    if (a->warm == nullptr) return -1;
    Warm::Ctl& c = a->warm->ctl;
    c.enabled = enabled ? 1 : 0;
    c.blk = blk > 1 ? blk : 2;
    c.hold = hold > 0 ? hold : 1;
    c.margin_permille = margin_permille >= 0 ? margin_permille : 0;
    c.phase = -1; c.left = 0; c.hold_left = 0; c.on = true; c.t_round = 0; c.cur.clear();
    a->warm->st[WS_CTL] = c.enabled;
    a->warm->st[WS_CTL_ON] = 1;
    return 0;
}
// Read mode: 1 = split (formhp-cputuer-1027: each pool reads exactly the rows it computes in the stealing run, each byte read
// once), 0 = per_ccd (every pool reads everything). -1 off.
int formhp_warm_set_split(void* h, int split) {
    TierAdapter* a = (TierAdapter*) h;
    std::lock_guard<std::mutex> lk(a->m);
    if (a->warm == nullptr) return -1;
    warm_quiesce(*a->warm);   // no participant reads the mode mid-job
    a->warm->split = split ? 1 : 0;
    a->warm->st[WS_SPLIT] = a->warm->split;
    return 0;
}
// Stop the running job and wait until no participant is inside (self-test / measurement). -1 off.
int formhp_warm_halt(void* h) {
    TierAdapter* a = (TierAdapter*) h;
    std::lock_guard<std::mutex> lk(a->m);
    if (a->warm == nullptr) return -1;
    warm_quiesce(*a->warm);
    return 0;
}
// Zero the statistics (after the boot self-test's own requests); the gauges stay.
int formhp_warm_reset_stats(void* h) {
    TierAdapter* a = (TierAdapter*) h;
    std::lock_guard<std::mutex> lk(a->m);
    if (a->warm == nullptr) return -1;
    Warm& w = *a->warm;
    for (int i = 0; i < WS_N; ++i)
        if (i != WS_MAX_SEL && i != WS_ENABLED && i != WS_PRED_THREADS && i != WS_SPLIT && i != WS_CTL && i != WS_CTL_ON &&
            i != WS_CTL_GAIN_US && i != WS_ROUTER_BITS && i != WS_SEL_EFF && i != WS_GAP_US && i != WS_TEXP_US &&
            i != WS_RECENT_ON && i != WS_GAP_SEL_ON && i != WS_RGATE_ON && i != WS_PREC_RECENT && i != WS_PREC_ROUTER) w.st[i] = 0;
    // formhp-e1-cpuwarm-1103: the adapt period restarts on the zeroed counters (the decisions in force stay)
    w.ad.gap.clear();
    w.ad.rd_ns = w.ad.rd_items = 0;
    for (double& b : w.ad.base) b = 0;
    w.bytes.store(0);
    for (int s = 0; s < kWarmSlots; ++s) w.job[s].acct_layer = -1;   // formhp-hostleak-1027: never the participants' layer
    w.last_layer = 1 << 30;
    return 0;
}
// Lifetime statistics (WS_* order, doubles; bytes read is the workers' counter). Returns WS_N, 0 when the warm-up is off.
int formhp_warm_stats(void* h, double* out, int cap) {
    TierAdapter* a = (TierAdapter*) h;
    std::lock_guard<std::mutex> lk(a->m);
    if (a->warm == nullptr) return 0;
    a->warm->st[WS_BYTES] = (double) a->warm->bytes.load(std::memory_order_relaxed);
    for (int i = 0; i < WS_N && i < cap; ++i) out[i] = a->warm->st[i];
    return WS_N;
}
// The predictor alone, single-threaded on the calling thread (boot self-test): out[t][E] logits of layer `layer` on n_tok bf16
// rows. 0 ok, -1 off / bad arguments.
int formhp_warm_logits(void* h, int layer, const uint16_t* x, int n_tok, float* out) {
    TierAdapter* a = (TierAdapter*) h;
    std::lock_guard<std::mutex> lk(a->m);
    const Warm* w = a->warm;
    if (w == nullptr || layer < 0 || layer >= w->L || n_tok <= 0 || n_tok > kWarmMaxTok) return -1;
    std::vector<int8_t> xq((size_t) n_tok * w->H);
    std::vector<float> xd((size_t) n_tok * w->NB);
    for (int t = 0; t < n_tok; ++t) warm_quant_row(x + (size_t) t * w->H, w->H, xq.data() + (size_t) t * w->H, xd.data() + (size_t) t * w->NB);
    warm_logits_rows(*w, layer, 0, w->E, xq.data(), xd.data(), n_tok, out, nullptr, 0);
    return 0;
}
// Boot self-test of the live path: launch a job for `layer` on x exactly as the door does (predictor at once, readers right
// after -- the request's run is empty here), wait (<= timeout_ns) until it has selected and every reading pool finished, then
// halt it and time how long the last participant needs to leave.
// out: [0] selected (0/1), [1] nsel, [2] router_us, [3] read_us (launch -> last pool done; 0 = not finished), [4] bytes,
// [5] stop_us, [6] left inside after the stop wait (must be 0), [7..7+nsel) the selected CPU rows. Returns the words written,
// -1 warm-up off / launch refused.
int formhp_warm_selftest(void* h, int layer, const uint16_t* x, int n_tok, uint64_t timeout_ns, double* out, int cap) {
    TierAdapter* a = (TierAdapter*) h;
    std::lock_guard<std::mutex> lk(a->m);
    Warm* w = a->warm;
    if (w == nullptr) return -1;
    const double b0 = (double) w->bytes.load();
    warm_halt(a->g);   // a job of an earlier request may still be leaving: the launch would be skipped as busy
    warm_halt_pred(*w);
    for (const uint64_t tb = warm_now(); warm_now() < tb + timeout_ns;) {
        bool busy = a->g->warm_busy.load(std::memory_order_seq_cst) != 0;
        for (int s = 0; s < kWarmSlots; ++s) busy = busy || w->job[s].busy.load(std::memory_order_seq_cst) != 0;
        if (!busy) break;
        _mm_pause();
    }
    const int s = warm_launch(*w, layer, x, n_tok);
    if (s < 0) return -1;
    WarmJob& j = w->job[s];
    const bool pred = w->pred != nullptr;
    warm_launch_read(*w, s);
    const uint64_t t0 = warm_now(), until = t0 + timeout_ns;
    bool done = false;
    while (!done && warm_now() < until) {
        done = j.sel_ready.load(std::memory_order_acquire) != 0;
        for (int p = 0; done && p < w->npools; ++p)   // t_end is stored after the last chunk's count: completion = t_end set
            if ((j.pool_mask & (1u << p)) && j.rd[p].nchunks > 0 && j.rd[p].t_end.load(std::memory_order_acquire) == 0) done = false;
        _mm_pause();
    }
    const bool sel = j.sel_ready.load(std::memory_order_acquire) != 0;
    uint64_t t_end = 0;
    for (int p = 0; p < w->npools; ++p)
        if ((j.pool_mask & (1u << p)) && j.rd[p].nchunks > 0) t_end = std::max(t_end, j.rd[p].t_end.load(std::memory_order_acquire));
    const uint64_t th = warm_now();
    warm_halt(a->g);
    warm_halt_pred(*w);
    int left = 0;
    for (;;) {
        left = a->g->warm_busy.load(std::memory_order_seq_cst);
        for (int q = 0; q < kWarmSlots; ++q) left += w->job[q].busy.load(std::memory_order_seq_cst);
        if (left == 0 || warm_now() >= th + timeout_ns) break;
        _mm_pause();
    }
    const uint64_t tl = warm_now();
    j.acct_layer = -1;   // formhp-hostleak-1027: a participant that outlived the wait above keeps its layer
    w->st[WS_JOBS] -= 1;   // the test job is not a decode job
    if (pred) w->st[WS_PRED_JOBS] -= 1;
    if (sel && j.t_read > 0 && j.t_sel <= j.t_read) w->st[WS_SEL_RUN_END] -= 1;
    double v[7 + kWarmMaxSel];
    int n = 0;
    v[n++] = sel ? 1 : 0;
    v[n++] = sel ? j.nread : 0;   // formhp-e1-cpuwarm-1103: the read picks (shadow picks are not read)
    v[n++] = sel ? (double) (j.t_sel - j.t_launch) / 1e3 : 0;
    v[n++] = (done && (t_end > 0 || (sel && j.nread == 0))) ? (double) ((t_end > 0 ? t_end : j.t_sel) - j.t_launch) / 1e3 : 0;
    v[n++] = (double) w->bytes.load() - b0;
    v[n++] = (double) (tl - th) / 1e3;
    v[n++] = (double) left;
    for (int b = 0; sel && b < j.nread; ++b) v[n++] = j.sel_row[b];
    for (int i = 0; i < n && i < cap; ++i) out[i] = v[i];
    return std::min(n, cap);
}

// formhp-zca16-1029 (Q1 MUSS 1): the SwiGLU exp of THIS build (door flags: -O3 -mavx2 -mfma, no -ffp-contract=off) -- the tests compare
// it with the zero-copy assist's host build and with an exact IEEE emulation of formhp_det_expf
float formhp_door_det_expf(float x) { return formhp_det_expf(x); }

}  // extern "C"
