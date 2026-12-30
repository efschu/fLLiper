// SPDX-License-Identifier: Apache-2.0
// gguf-cpu16-1229: rows of IQ1_S and IQ2_XXS against activations of 15 bits, a factor for 256 values, for a prompt's experts on the processor. With 8 bits (ggml's q8_K, and formhp_gguf_rows32.cpp) a row that comes in 1e-3 beside another
// goes out 9e-3 beside it, and an expert is 1e-2 from the exact result; here 4e-5, less than the fp16 of the cards in a prompt.
//
// It costs hardly more than 8 bits do. A weight becomes 16 bits with the scale of its 32 values in it (a power of two times the exact integer), so a token takes one vpmaddwd and one vpaddd for 16 values, where 8 bits take four steps for 32,
// and there is one conversion to float a block of 256:
//   IQ1_S    256 x scale (1..15) x (-1, 0, 1), at most 3840; the 1/8 every value has beside it goes over the sum of the activations of its 32 values
//   IQ2_XXS  2 x scale (1..31) x (8, 25, 43) with its sign, at most 2666
// With activations up to 16383 a lane of a block's sum is at most 2 x 16 x 3840 x 16383, below 2^31.
//
// Twice as many bytes a token, though: more than one of them do not fit into the first cache with 5120 values, so rows are taken by groups, and their blocks in stretches as long as what the tokens have of them does fit.
//
// Built twice: once more with -mbmi2 -DFGGUF_BMI2, IQ1_S's indices by pdep, for processors that have a fast one (as Basalt's rows).
//
// Fremdprojekte: the block formats and the grids are llama.cpp's (MIT, ggml_vendor/); a block unpacked once for up to eight tokens is Basalt's idea (MIT, third_party/basalt). Nobody has 16-bit activations for i-quants on a processor
// (llama.cpp, ik_llama.cpp, Basalt, KTransformers: all q8_K).

#include "formhp_gguf_rows16.h"

#include <immintrin.h>

#include <algorithm>
#include <cstring>
#include <limits>

#include "ggml.h"
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

namespace formhp_gguf16 {
namespace {

constexpr int kMost = 16383;   // the largest magnitude of an activation

// 256 values of a token. q: of every 32, the first and the third eight, then the second and the fourth (the order vpunpcklbw / vpunpckhbw give the weights)
struct alignas(32) Act {
    int16_t q[256];
    float s[8];     // the activations' own sums of 32, times 32 x factor
    float f, pad[7];
};
static_assert(sizeof(Act) == 576, "eighteen vectors a block");

inline float half(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }
inline float sum8(__m256 x) {
    __m128 r = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    return _mm_cvtss_f32(_mm_add_ss(r, _mm_movehdup_ps(r)));
}
// eight vectors -> the sum of the lanes of each
inline __m256i sum_of(const __m256i* m) {
    const __m256i a = _mm256_hadd_epi32(_mm256_hadd_epi32(m[0], m[1]), _mm256_hadd_epi32(m[2], m[3])), b = _mm256_hadd_epi32(_mm256_hadd_epi32(m[4], m[5]), _mm256_hadd_epi32(m[6], m[7]));
    return _mm256_add_epi32(_mm256_permute2x128_si256(a, b, 0x20), _mm256_permute2x128_si256(a, b, 0x31));
}

// four rows of a grid of 8 bytes each (movhps: pinsrq from memory is two steps on Zen 3)
inline __m128i two(const uint64_t* grid, size_t a, size_t b) { return _mm_castps_si128(_mm_loadh_pi(_mm_castsi128_ps(_mm_loadl_epi64((const __m128i*) (grid + a))), (const __m64*) (grid + b))); }
inline __m256i four(const uint64_t* grid, size_t a, size_t b, size_t c, size_t d) { return _mm256_inserti128_si256(_mm256_castsi128_si256(two(grid, a, b)), two(grid, c, d), 1); }

// IQ1_S: the grid's rows of piece k; an index is a byte of qs and three bits of qh[k]
inline __m256i piece1(const block_iq1_s* x, int k) {
    const uint8_t* q = x->qs + 4 * k;
    const unsigned h = x->qh[k];
#ifdef FGGUF_BMI2
    uint32_t v;
    std::memcpy(&v, q, 4);
    const uint64_t at = _pdep_u64(v, 0x00ff00ff00ff00ffull) | _pdep_u64(h, 0x0700070007000700ull);
    return four(iq1s_grid, at & 0xffff, (at >> 16) & 0xffff, (at >> 32) & 0xffff, at >> 48);
#else
    return four(iq1s_grid, q[0] | ((h << 8) & 0x700), q[1] | ((h << 5) & 0x700), q[2] | ((h << 2) & 0x700), q[3] | ((h >> 1) & 0x700));
#endif
}

// IQ2_XXS: the second words of the eight pieces -> 512 x scale (1..31), each twice in 16 bits, and 32 bytes of signs (seven and their parity as the eighth)
inline __m256i scales_signs2(const uint8_t* b, uint32_t* signs) {
    const __m256i w = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(_mm256_loadu_ps((const float*) (b + 2)), _mm256_loadu_ps((const float*) (b + 34)), 0xDD)), 0xD8);
    const __m256i odd = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0));
    __m256i s = _mm256_or_si256(_mm256_or_si256(_mm256_and_si256(w, _mm256_set1_epi32(0x7f)), _mm256_and_si256(_mm256_slli_epi32(w, 1), _mm256_set1_epi32(0x7f00))),
                                _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi32(w, 2), _mm256_set1_epi32(0x7f0000)), _mm256_and_si256(_mm256_slli_epi32(w, 3), _mm256_set1_epi32(0x7f000000))));
    s = _mm256_or_si256(s, _mm256_shuffle_epi8(odd, _mm256_and_si256(_mm256_xor_si256(s, _mm256_srli_epi16(s, 4)), _mm256_set1_epi8(15))));
    _mm256_store_si256((__m256i*) signs, s);
    const __m256i v = _mm256_slli_epi32(_mm256_or_si256(_mm256_slli_epi32(_mm256_srli_epi32(w, 28), 1), _mm256_set1_epi32(1)), 9);
    return _mm256_or_si256(v, _mm256_slli_epi32(v, 16));
}
// ... four of those bytes -> 32 times 1 or -1
inline __m256i spread(uint32_t s) {
    const __m256i to = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3), bit = _mm256_set1_epi64x((long long) 0x8040201008040201ull);
    return _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int) s), to), bit), bit), _mm256_set1_epi8(1));
}

// what was stored is broadcast from there: the compiler would rather shuffle it out of the register it still has, all on one unit
#define FROM_MEMORY(v) __asm__("" : "+m"(v));

// a sum is added to as it is written: the compiler would rather add the products of many pieces in pairs, and keeps them in memory until then
#define IN_TURN(v) __asm__("" : "+x"(v));

// s[t] += the pairs of piece k: the weights lo and hi against every token
#define FORMHP_PIECE(lo, hi)                                                                                                                                                                       \
    _Pragma("GCC unroll 8") for (int t = 0; t < NT; ++t) {                                                                                                                                         \
        const __m256i* q = (const __m256i*) (y[t][i].q + 32 * k);                                                                                                                                  \
        __m256i p = _mm256_madd_epi16(lo, _mm256_load_si256(q));                                                                                                                                   \
        s[t] = k == 0 ? p : _mm256_add_epi32(s[t], p);                                                                                                                                             \
        IN_TURN(s[t])                                                                                                                                                                              \
        s[t] = _mm256_add_epi32(s[t], _mm256_madd_epi16(hi, _mm256_load_si256(q + 1)));                                                                                                            \
        IN_TURN(s[t])                                                                                                                                                                              \
    }

constexpr int kGroup = 16;     // rows of a group
// blocks of a stretch: what NT tokens have of them is some 14 KiB
constexpr int stretch(int nt, int nb) { return nt < 2 ? nb : std::max(2, 24 / nt); }

struct Iq1 {
    static constexpr int kBytes = sizeof(block_iq1_s);
    template <int NT>
    static inline __attribute__((always_inline)) void blocks(const uint8_t* w, const uint8_t* ahead, int i0, int i1, const Act* const* y, __m256* acc) {
        const __m128i one = _mm_set1_epi16(1), dup = _mm_setr_epi8(0, 0, 0, 0, 2, 2, 2, 2, 4, 4, 4, 4, 6, 6, 6, 6), dup2 = _mm_setr_epi8(8, 8, 8, 8, 10, 10, 10, 10, 12, 12, 12, 12, 14, 14, 14, 14);
        const __m256i zero = _mm256_setzero_si256();
        for (int i = i0; i < i1; ++i) {
            const block_iq1_s* x = (const block_iq1_s*) w + i;
            _mm_prefetch((const char*) ahead + i * kBytes, _MM_HINT_T0);
            alignas(32) int32_t scale[8];                        // each four times in 8 bits
            const __m128i qh = _mm_loadu_si128((const __m128i*) x->qh), ls = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(qh, 11), _mm_set1_epi16(14)), one);
            _mm256_store_si256((__m256i*) scale, _mm256_set_m128i(_mm_shuffle_epi8(ls, dup2), _mm_shuffle_epi8(ls, dup)));
            FROM_MEMORY(scale)
            __m256i s[NT];
#pragma GCC unroll 8
            for (int k = 0; k < 8; ++k) {
                const __m256i v = _mm256_sign_epi8(_mm256_set1_epi32(scale[k]), piece1(x, k)), lo = _mm256_unpacklo_epi8(zero, v), hi = _mm256_unpackhi_epi8(zero, v);
                FORMHP_PIECE(lo, hi)
            }
            const __m256 d = _mm256_set1_ps(half(x->d)), shift = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_sign_epi16(ls, _mm_or_si128(qh, one))));   // the piece's scale with the sign of its 1/8
#pragma GCC unroll 8
            for (int t = 0; t < NT; ++t)
                acc[t] = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_cvtepi32_ps(s[t]), _mm256_set1_ps(y[t][i].f), _mm256_mul_ps(shift, _mm256_load_ps(y[t][i].s))), d, acc[t]);
        }
    }
    static constexpr float kUnit = 1.0f / 256;
};

struct Iq2 {
    static constexpr int kBytes = sizeof(block_iq2_xxs);
    template <int NT>
    static inline __attribute__((always_inline)) void blocks(const uint8_t* w, const uint8_t* ahead, int i0, int i1, const Act* const* y, __m256* acc) {
        const __m256i zero = _mm256_setzero_si256();
        for (int i = i0; i < i1; ++i) {
            const uint8_t* x = w + (size_t) i * kBytes;
            _mm_prefetch((const char*) ahead + i * kBytes, _MM_HINT_T0);
            alignas(32) uint32_t signs[8];
            alignas(32) int32_t scale[8];
            _mm256_store_si256((__m256i*) scale, scales_signs2(x, signs));
            FROM_MEMORY(signs)
            FROM_MEMORY(scale)
            __m256i s[NT];
#pragma GCC unroll 8
            for (int k = 0; k < 8; ++k) {
                const uint8_t* q = x + 2 + 8 * k;
                const __m256i v = _mm256_sign_epi8(four(iq2xxs_grid, q[0], q[1], q[2], q[3]), spread(signs[k])), by = _mm256_set1_epi32(scale[k]);
                const __m256i lo = _mm256_mulhi_epi16(_mm256_unpacklo_epi8(zero, v), by), hi = _mm256_mulhi_epi16(_mm256_unpackhi_epi8(zero, v), by);
                FORMHP_PIECE(lo, hi)
            }
            uint16_t h;
            std::memcpy(&h, x, 2);
            const __m256 d = _mm256_set1_ps(half(h));
#pragma GCC unroll 8
            for (int t = 0; t < NT; ++t) acc[t] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(s[t]), _mm256_set1_ps(y[t][i].f)), d, acc[t]);
        }
    }
    static constexpr float kUnit = 0.125f / 2;
};

template <class F, int NT>
void rows(const uint8_t* w, size_t row_bytes, int nb, const Act* const* act, float* const* out, int r0, int r1) {
    const int step = stretch(NT, nb);
    for (int g0 = r0; g0 < r1; g0 += kGroup) {
        const int g1 = std::min(r1, g0 + kGroup);
        __m256 acc[kGroup][NT];
        for (int r = 0; r < g1 - g0; ++r)
            for (int t = 0; t < NT; ++t) acc[r][t] = _mm256_setzero_ps();
        for (int i0 = 0; i0 < nb; i0 += step) {
            const int i1 = std::min(nb, i0 + step);
            for (int r = g0; r < g1; ++r) {
                const uint8_t* row = w + (size_t) r * row_bytes;
                __m256 a[NT];
#pragma GCC unroll 8
                for (int t = 0; t < NT; ++t) a[t] = acc[r - g0][t];
                F::template blocks<NT>(row, row + (step < nb ? kGroup : 2) * row_bytes, i0, i1, act, a);
#pragma GCC unroll 8
                for (int t = 0; t < NT; ++t) acc[r - g0][t] = a[t];
            }
        }
        for (int r = g0; r < g1; ++r)
            for (int t = 0; t < NT; ++t) out[t][r] = F::kUnit * sum8(acc[r - g0][t]);
    }
}

typedef void (*rows_fn)(const uint8_t*, size_t, int, const Act* const*, float* const*, int, int);
constexpr rows_fn kRows1[9] = {nullptr, rows<Iq1, 1>, rows<Iq1, 2>, rows<Iq1, 3>, rows<Iq1, 4>, rows<Iq1, 5>, rows<Iq1, 6>, rows<Iq1, 7>, rows<Iq1, 8>};
constexpr rows_fn kRows2[9] = {nullptr, rows<Iq2, 1>, rows<Iq2, 2>, rows<Iq2, 3>, rows<Iq2, 4>, rows<Iq2, 5>, rows<Iq2, 6>, rows<Iq2, 7>, rows<Iq2, 8>};

}  // namespace

#ifndef FGGUF_BMI2
bool has(int type) { return type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ2_XXS; }

size_t act_bytes(int n) { return (size_t) (n / 256) * sizeof(Act); }

void quantize(const float* x, void* dst, int n) {
    Act* y = (Act*) dst;
    const __m256i mag = _mm256_set1_epi32(0x7fffffff), one = _mm256_set1_epi16(1);
    for (int i = 0; i < n / 256; ++i, ++y, x += 256) {
        __m256i m = _mm256_setzero_si256();
        for (int j = 0; j < 256; j += 8) m = _mm256_max_epi32(m, _mm256_and_si256(mag, _mm256_loadu_si256((const __m256i*) (x + j))));       // (as integers: a NaN is the largest of all)
        __m128i h = _mm_max_epi32(_mm256_castsi256_si128(m), _mm256_extracti128_si256(m, 1));
        h = _mm_max_epi32(h, _mm_shuffle_epi32(h, 0x4E));
        const float most = _mm_cvtss_f32(_mm_castsi128_ps(_mm_max_epi32(h, _mm_shuffle_epi32(h, 0xB1))));
        const bool ok = most <= std::numeric_limits<float>::max();                                    // (false for a NaN too)
        const float inv = ok && most > 1e-30f ? kMost / most : 0.f;                                   // (what is smaller has no inverse in fp32, and adds nothing)
        const __m256 by = _mm256_set1_ps(inv);
        __m256i sums[8];
        for (int k = 0; k < 8; ++k) {
            __m256i v[4];
            for (int j = 0; j < 4; ++j) v[j] = _mm256_cvtps_epi32(_mm256_mul_ps(by, _mm256_loadu_ps(x + 32 * k + 8 * j)));
            const __m256i a = _mm256_packs_epi32(_mm256_permute2x128_si256(v[0], v[2], 0x20), _mm256_permute2x128_si256(v[0], v[2], 0x31));
            const __m256i b = _mm256_packs_epi32(_mm256_permute2x128_si256(v[1], v[3], 0x20), _mm256_permute2x128_si256(v[1], v[3], 0x31));
            _mm256_store_si256((__m256i*) (y->q + 32 * k), a);
            _mm256_store_si256((__m256i*) (y->q + 32 * k + 16), b);
            sums[k] = _mm256_add_epi32(_mm256_madd_epi16(a, one), _mm256_madd_epi16(b, one));
        }
        y->f = !ok ? std::numeric_limits<float>::quiet_NaN() : inv > 0.f ? most / kMost : 0.f;        // (a token that broke: no number in any row)
        _mm256_store_ps(y->s, _mm256_mul_ps(_mm256_cvtepi32_ps(sum_of(sums)), _mm256_set1_ps(256 * IQ1S_DELTA * y->f)));
    }
}
#endif

#ifdef FGGUF_BMI2
void rows_bmi2(
#else
void rows_base(
#endif
    int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    const rows_fn* const by = type == GGML_TYPE_IQ1_S ? kRows1 : kRows2;
    for (int t = 0; t < nt; t += 8) by[std::min(nt - t, 8)](w, row_bytes, n / 256, (const Act* const*) act + t, out + t, r0, r1);
}

}  // namespace formhp_gguf16
