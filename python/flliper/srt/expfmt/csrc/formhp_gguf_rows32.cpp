// SPDX-License-Identifier: Apache-2.0
// gguf-cpu-1229: rows of IQ1_S and IQ2_XXS against activations rounded as the cards round them (formhp_gguf_routed.cuh): one factor in fp16 for every 32 values, where ggml's processor code has one for 256 (q8_K).
// Then an expert is the same expert wherever it lies: per token 2.1 % between a card and the processor become less than 0.3 %, and the distance to the exact product is the cards' 1.1 % instead of 2.0 % (DeepSeek-V4.1's own activations).
//
// It stays in integers all through a block of 256: the factor of a piece of 32 values, as a share of the largest one, is a 16-bit multiplicand of the vpmaddwd that widens the products anyway. One conversion to float a block, as before.
//   IQ1_S    a value is scale (1..15) x (-1, 0 or 1, and 1/8 more or less). The grid's rows are kept with 1 added to every value: 0, 1 or 2 is the unsigned factor of a vpmaddubsw, whose other one, the codes, is read where it lies, and
//            nothing has to take a sign first. What was added comes off in the same integers, from the sum of the piece's codes: x (-8 +- 1) / 8. 2184 x scale x share go into the multiplicand together, rounded once: 508 x 32760 x 2 x 8
//            is below 2^31, and so is 32760 x 9 x 32 x 127. Shares of the largest factor of the whole token, which is multiplied once a row.
//   IQ2_XXS  grid (8, 25, 43) x code: at most 2 * 43 * 127 = 10922 a pair; 396 x scale (1..31) x share go into the multiplicand together, rounded once: 10922 * 31 * 396 * 2 * 8 is below 2^31. Shares of the block's largest factor.
//
// Built twice: once more with -mbmi2 -DFGGUF_BMI2, IQ1_S's indices by pdep, for processors that have a fast one (as Basalt's rows).
//
// Fremdprojekte: the block formats, the grids and the arithmetic of a block are llama.cpp's (MIT, ggml_vendor/); a block unpacked once for up to eight tokens and the bytes asked for ahead are Basalt's idea (MIT, third_party/basalt).
// Nobody rounds the processor's activations for i-quants by 32 values (llama.cpp, ik_llama.cpp, Basalt, KTransformers: all q8_K).

#include "formhp_gguf_rows32.h"

#include <immintrin.h>

#include <cstring>
#include <limits>

#include "ggml.h"
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

namespace formhp_gguf32 {
namespace {

constexpr int kShare = 32767, kScale1 = 2184, kScale2 = 396;
constexpr int kAhead = 2048;   // bytes, as Basalt's: two rows

// 256 values of a token
struct alignas(32) Act {
    int8_t q[256];
    int32_t f[8];   // the pieces' shares, each twice in 16 bits
    union {
        int16_t sum[16];   // IQ1_S: of every piece, eight times the sum of its codes, and the sum
        float s[8];        // IQ2_XXS: the block's largest factor / 396 / 8 in every lane
    };
};
static_assert(sizeof(Act) == 320, "ten vectors a block");
// ... and behind a token's blocks one vector whose first value is the factor all of its rows are multiplied with

inline float half(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }
inline float sum8(__m256 x) {
    __m128 r = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    return _mm_cvtss_f32(_mm_add_ss(r, _mm_movehdup_ps(r)));
}
inline float most8(__m256 x) {
    __m128 r = _mm_max_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    r = _mm_max_ps(r, _mm_movehl_ps(r, r));
    return _mm_cvtss_f32(_mm_max_ss(r, _mm_movehdup_ps(r)));
}
// eight vectors -> the largest lane of each
inline __m256i most_of(const __m256i* m) {
    __m256i a[4], b[2];
    for (int i = 0; i < 4; ++i) a[i] = _mm256_max_epi32(_mm256_unpacklo_epi32(m[2 * i], m[2 * i + 1]), _mm256_unpackhi_epi32(m[2 * i], m[2 * i + 1]));
    for (int i = 0; i < 2; ++i) b[i] = _mm256_max_epi32(_mm256_unpacklo_epi64(a[2 * i], a[2 * i + 1]), _mm256_unpackhi_epi64(a[2 * i], a[2 * i + 1]));
    return _mm256_max_epi32(_mm256_permute2x128_si256(b[0], b[1], 0x20), _mm256_permute2x128_si256(b[0], b[1], 0x31));
}
// ... -> the sum of the lanes of each
inline __m256i sum_of(const __m256i* m) {
    const __m256i a = _mm256_hadd_epi32(_mm256_hadd_epi32(m[0], m[1]), _mm256_hadd_epi32(m[2], m[3])), b = _mm256_hadd_epi32(_mm256_hadd_epi32(m[4], m[5]), _mm256_hadd_epi32(m[6], m[7]));
    return _mm256_add_epi32(_mm256_permute2x128_si256(a, b, 0x20), _mm256_permute2x128_si256(a, b, 0x31));
}
inline __m256i twice(__m256i v) { return _mm256_or_si256(v, _mm256_slli_epi32(v, 16)); }
inline __m256i at32(const void* p) { return _mm256_loadu_si256((const __m256i*) p); }

// four rows of a grid of 8 bytes each (movhps: pinsrq from memory is two steps on Zen 3)
inline __m128i two(const uint64_t* grid, size_t a, size_t b) { return _mm_castps_si128(_mm_loadh_pi(_mm_castsi128_ps(_mm_loadl_epi64((const __m128i*) (grid + a))), (const __m64*) (grid + b))); }
inline __m256i four(const uint64_t* grid, size_t a, size_t b, size_t c, size_t d) { return _mm256_inserti128_si256(_mm256_castsi128_si256(two(grid, a, b)), two(grid, c, d), 1); }

// IQ1_S: the grid with 1 added to every value
struct alignas(64) Up {
    uint64_t v[2048];
    Up() {
        for (int i = 0; i < 2048; ++i) v[i] = ((iq1s_grid[i] & 0x7f7f7f7f7f7f7f7full) + 0x0101010101010101ull) ^ (iq1s_grid[i] & 0x8080808080808080ull);
    }
};
const Up kUp;
static_assert(IQ1S_DELTA == 0.125f, "a value has an eighth beside it");

// .. and its rows of piece k; an index is a byte of qs and three bits of qh[k]
inline __m256i piece1(const uint64_t* grid, const block_iq1_s* x, int k) {
    const uint8_t* q = x->qs + 4 * k;
    const unsigned h = x->qh[k];
#ifdef FGGUF_BMI2
    uint32_t v;
    std::memcpy(&v, q, 4);
    const uint64_t at = _pdep_u64(v, 0x00ff00ff00ff00ffull) | _pdep_u64(h, 0x0700070007000700ull);
    return four(grid, at & 0xffff, (at >> 16) & 0xffff, (at >> 32) & 0xffff, at >> 48);
#else
    return four(grid, q[0] | ((h << 8) & 0x700), q[1] | ((h << 5) & 0x700), q[2] | ((h << 2) & 0x700), q[3] | ((h >> 1) & 0x700));
#endif
}

// eight times 32 bits, one of them in every lane
struct Eight {
    __m256i low, high;
    Eight() = default;
    explicit Eight(__m256i v) : low(_mm256_permute2x128_si256(v, v, 0x00)), high(_mm256_permute2x128_si256(v, v, 0x11)) {}
    inline __attribute__((always_inline)) __m256i operator[](int k) const {
        const __m256i v = k < 4 ? low : high;
        return (k & 3) == 0 ? _mm256_shuffle_epi32(v, 0x00) : (k & 3) == 1 ? _mm256_shuffle_epi32(v, 0x55) : (k & 3) == 2 ? _mm256_shuffle_epi32(v, 0xaa) : _mm256_shuffle_epi32(v, 0xff);
    }
};

// IQ2_XXS: the second words of the eight pieces -> 396 x scale (1..31), each twice in 16 bits, and 32 bytes of signs (seven and their parity as the eighth)
inline __m256i scales_signs2(const uint8_t* b, uint32_t* signs) {
    const __m256i w = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(_mm256_loadu_ps((const float*) (b + 2)), _mm256_loadu_ps((const float*) (b + 34)), 0xDD)), 0xD8);
    const __m256i odd = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0));
    __m256i s = _mm256_or_si256(_mm256_or_si256(_mm256_and_si256(w, _mm256_set1_epi32(0x7f)), _mm256_and_si256(_mm256_slli_epi32(w, 1), _mm256_set1_epi32(0x7f00))),
                                _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi32(w, 2), _mm256_set1_epi32(0x7f0000)), _mm256_and_si256(_mm256_slli_epi32(w, 3), _mm256_set1_epi32(0x7f000000))));
    s = _mm256_or_si256(s, _mm256_shuffle_epi8(odd, _mm256_and_si256(_mm256_xor_si256(s, _mm256_srli_epi16(s, 4)), _mm256_set1_epi8(15))));
    _mm256_store_si256((__m256i*) signs, s);
    return _mm256_mullo_epi16(twice(_mm256_or_si256(_mm256_slli_epi32(_mm256_srli_epi32(w, 28), 1), _mm256_set1_epi32(1))), _mm256_set1_epi16(kScale2));
}
// ... four of those bytes -> 32 times 1 or -1
inline __m256i spread(uint32_t s) {
    const __m256i to = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3), bit = _mm256_set1_epi64x((long long) 0x8040201008040201ull);
    return _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int) s), to), bit), bit), _mm256_set1_epi8(1));
}

// what was stored is broadcast from there: the compiler would rather shuffle it out of the register it still has, all on one unit (a third slower with three tokens)
#define FROM_MEMORY(v) __asm__("" : "+m"(v));
// a sum is added to as it is written: the compiler would rather add the products of many pieces in pairs, and keeps them in memory until then
#define IN_TURN(v) __asm__("" : "+x"(v));

template <int NT>
void rows1(const uint8_t* w, size_t row_bytes, int nb, const Act* const* act, float* const* out, int r0, int r1) {
    const __m256i high = _mm256_setr_epi8(1, -1, 1, -1, 3, -1, 3, -1, 5, -1, 5, -1, 7, -1, 7, -1, 9, -1, 9, -1, 11, -1, 11, -1, 13, -1, 13, -1, 15, -1, 15, -1);
    for (int r = r0; r < r1; ++r) {
        const block_iq1_s* x = (const block_iq1_s*) (w + (size_t) r * row_bytes);
        const Act* y[NT];
        __m256 acc[NT];
#pragma GCC unroll 8
        for (int t = 0; t < NT; ++t) y[t] = act[t], acc[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i, ++x) {
            _mm_prefetch((const char*) x + kAhead, _MM_HINT_T0);
            // the upper byte of every qh, twice in 16 bits: three bits of scale, and the sign of the 1/8
            const __m256i h = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) x->qh)), high);
            const __m256i scale = _mm256_mullo_epi16(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(h, 3), _mm256_set1_epi16(14)), _mm256_set1_epi16(1)), _mm256_set1_epi16(kScale1));
            const __m256i less = _mm256_or_si256(_mm256_slli_epi16(h, 8), _mm256_set1_epi32(0x0001ffff));                                // -1, and a number with that sign
            Eight f[NT];
            __m256i s[NT];
#pragma GCC unroll 8
            for (int t = 0; t < NT; ++t) {
                const __m256i m = _mm256_mulhrs_epi16(scale, _mm256_load_si256((const __m256i*) y[t][i].f));
                s[t] = _mm256_srai_epi32(_mm256_madd_epi16(_mm256_sign_epi16(m, less), _mm256_load_si256((const __m256i*) y[t][i].sum)), 3);
                f[t] = Eight(m);
            }
#pragma GCC unroll 8
            for (int k = 0; k < 8; ++k) {
                const __m256i g = piece1(kUp.v, x, k);
#pragma GCC unroll 8
                for (int t = 0; t < NT; ++t) {
                    s[t] = _mm256_add_epi32(s[t], _mm256_madd_epi16(_mm256_maddubs_epi16(g, _mm256_load_si256((const __m256i*) (y[t][i].q + 32 * k))), f[t][k]));
                    IN_TURN(s[t])
                }
            }
            const __m256 d = _mm256_set1_ps(half(x->d));
#pragma GCC unroll 8
            for (int t = 0; t < NT; ++t) acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s[t]), d, acc[t]);
        }
#pragma GCC unroll 8
        for (int t = 0; t < NT; ++t) out[t][r] = *(const float*) (act[t] + nb) * sum8(acc[t]);
    }
}

template <int NT>
void rows2(const uint8_t* w, size_t row_bytes, int nb, const Act* const* act, float* const* out, int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
        const uint8_t* x = w + (size_t) r * row_bytes;
        const Act* y[NT];
        __m256 acc[NT];
#pragma GCC unroll 8
        for (int t = 0; t < NT; ++t) y[t] = act[t], acc[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i, x += sizeof(block_iq2_xxs)) {
            _mm_prefetch((const char*) x + kAhead, _MM_HINT_T0);
            _mm_prefetch((const char*) x + kAhead + 64, _MM_HINT_T0);
            alignas(32) uint32_t signs[8];
            alignas(32) int32_t f[NT][8];
            const __m256i scale = scales_signs2(x, signs);
#pragma GCC unroll 8
            for (int t = 0; t < NT; ++t) _mm256_store_si256((__m256i*) f[t], _mm256_mulhrs_epi16(scale, _mm256_load_si256((const __m256i*) y[t][i].f)));
            FROM_MEMORY(signs)
            FROM_MEMORY(f)
            __m256i s[NT];
#pragma GCC unroll 8
            for (int k = 0; k < 8; ++k) {
                const uint8_t* q = x + 2 + 8 * k;
                const __m256i g = four(iq2xxs_grid, q[0], q[1], q[2], q[3]), sgn = spread(signs[k]);
#pragma GCC unroll 8
                for (int t = 0; t < NT; ++t) {
                    const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(g, _mm256_sign_epi8(_mm256_load_si256((const __m256i*) (y[t][i].q + 32 * k)), sgn)), _mm256_set1_epi32(f[t][k]));
                    s[t] = k == 0 ? p : _mm256_add_epi32(s[t], p);
                    IN_TURN(s[t])
                }
            }
            uint16_t h;
            std::memcpy(&h, x, 2);
            const __m256 d = _mm256_set1_ps(half(h));
#pragma GCC unroll 8
            for (int t = 0; t < NT; ++t) acc[t] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(s[t]), _mm256_load_ps(y[t][i].s)), d, acc[t]);
        }
#pragma GCC unroll 8
        for (int t = 0; t < NT; ++t) out[t][r] = sum8(acc[t]);
    }
}

typedef void (*rows_fn)(const uint8_t*, size_t, int, const Act* const*, float* const*, int, int);
constexpr rows_fn kRows1[9] = {nullptr, rows1<1>, rows1<2>, rows1<3>, rows1<4>, rows1<5>, rows1<6>, rows1<7>, rows1<8>};
constexpr rows_fn kRows2[9] = {nullptr, rows2<1>, rows2<2>, rows2<3>, rows2<4>, rows2<5>, rows2<6>, rows2<7>, rows2<8>};

}  // namespace

#ifndef FGGUF_BMI2
bool has(int type) { return type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ2_XXS; }

size_t act_bytes(int n) { return ((size_t) (n / 256) + 1) * sizeof(Act); }

void quantize(int type, const float* x, void* dst, int n) {
    const int nb = n / 256;
    Act* const y = (Act*) dst;
    const __m256i mag = _mm256_set1_epi32(0x7fffffff), order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7), one8 = _mm256_set1_epi8(1), one16 = _mm256_set1_epi16(1);
    __m256i broke = _mm256_setzero_si256();
    __m256 most = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {                                                                     // the factors: the piece's largest magnitude is code 127, in fp16 as the cards keep it
        __m256i m[8];
        for (int k = 0; k < 8; ++k) {
            const float* v = x + 256 * i + 32 * k;
            m[k] = _mm256_max_epi32(_mm256_max_epi32(_mm256_and_si256(mag, at32(v)), _mm256_and_si256(mag, at32(v + 8))), _mm256_max_epi32(_mm256_and_si256(mag, at32(v + 16)), _mm256_and_si256(mag, at32(v + 24))));
        }
        const __m256i a = most_of(m);                                                                  // (as integers: a NaN is the largest of all)
        broke = _mm256_or_si256(broke, _mm256_cmpgt_epi32(a, _mm256_set1_epi32(0x7f7fffff)));
        const __m256 d = _mm256_cvtph_ps(_mm256_cvtps_ph(_mm256_min_ps(_mm256_mul_ps(_mm256_castsi256_ps(a), _mm256_set1_ps(1.f / 127.f)), _mm256_set1_ps(65504.f)), 0));
        _mm256_store_ps(y[i].s, d);
        most = _mm256_max_ps(most, d);
    }
    const bool ok = _mm256_testz_si256(broke, broke) != 0;
    float top = most8(most);
    float* const whole = (float*) (y + nb);
    *whole = !ok ? std::numeric_limits<float>::quiet_NaN() : type == GGML_TYPE_IQ1_S ? top / kScale1 * (32768.f / kShare) : 1.f;
    for (int i = 0; i < nb; ++i) {
        const __m256 d = _mm256_load_ps(y[i].s), some = _mm256_cmp_ps(d, _mm256_setzero_ps(), _CMP_GT_OQ);
        alignas(32) float inv[8];
        _mm256_store_ps(inv, _mm256_and_ps(some, _mm256_div_ps(_mm256_set1_ps(1.f), d)));
        __m256i sums[8];
        for (int k = 0; k < 8; ++k) {
            const float* v = x + 256 * i + 32 * k;
            const __m256 by = _mm256_set1_ps(inv[k]);
            const __m256i a = _mm256_packs_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(by, _mm256_loadu_ps(v))), _mm256_cvtps_epi32(_mm256_mul_ps(by, _mm256_loadu_ps(v + 8))));
            const __m256i b = _mm256_packs_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(by, _mm256_loadu_ps(v + 16))), _mm256_cvtps_epi32(_mm256_mul_ps(by, _mm256_loadu_ps(v + 24))));
            const __m256i q = _mm256_max_epi8(_mm256_permutevar8x32_epi32(_mm256_packs_epi16(a, b), order), _mm256_set1_epi8(-127));   // (-128 has no opposite)
            _mm256_store_si256((__m256i*) (y[i].q + 32 * k), q);
            sums[k] = _mm256_madd_epi16(_mm256_maddubs_epi16(one8, q), one16);
        }
        if (type == GGML_TYPE_IQ1_S) {
            const __m256 share = _mm256_mul_ps(d, _mm256_set1_ps(top > 0.f ? kShare / top : 0.f));
            _mm256_store_si256((__m256i*) y[i].f, twice(_mm256_cvtps_epi32(share)));
            const __m256i all = sum_of(sums);
            _mm256_store_si256((__m256i*) y[i].sum, _mm256_or_si256(_mm256_slli_epi32(all, 16), _mm256_and_si256(_mm256_slli_epi32(all, 3), _mm256_set1_epi32(0xffff))));
        } else {
            top = most8(d);
            _mm256_store_si256((__m256i*) y[i].f, twice(_mm256_cvtps_epi32(_mm256_mul_ps(d, _mm256_set1_ps(top > 0.f ? kShare / top : 0.f)))));
            _mm256_store_ps(y[i].s, _mm256_set1_ps(*whole * top / kScale2 * 0.125f));                 // (a token that broke: no number in any row)
        }
    }
}

#endif

#ifdef FGGUF_BMI2
void rows_bmi2(
#else
void rows_base(
#endif
    int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    for (int t = 0; t < nt; t += 8) (type == GGML_TYPE_IQ1_S ? kRows1 : kRows2)[nt - t < 8 ? nt - t : 8](w, row_bytes, n / 256, (const Act* const*) act + t, out + t, r0, r1);
}

}  // namespace formhp_gguf32
