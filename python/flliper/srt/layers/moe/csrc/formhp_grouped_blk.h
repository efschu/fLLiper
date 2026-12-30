// SPDX-License-Identifier: Apache-2.0
// formhp-expfmt-more-1030: ONE parametric CPU kernel for every group-quantised expert format (flliper/srt/expfmt "grouped"):
// int-sym / int-zp (2..8 bit), fp4-e2m1, fp8-e4m3; groups that divide 64 or are multiples of 64 (channel included); block rows;
// fp16 / bf16 / fp32 / e8m0 / e4m3 scales. W*A16: activations fp32 (bf16 widened exactly), weights DEQUANTISED ON THE FLY from the
// checkpoint's own codes and scales (no copy in another number format, nothing requantised).
//
//
// Row form "grouped-blk" (python: flliper/srt/expfmt/kernel_impl/grouped_cpu.py ``cpu_rows``): a row of C values = C/64 blocks of
// ``blk_bytes`` bytes, the tier's existing [rows, C/64, B] geometry (the ggml rows are the case B = 36):
//   [0, 8*bits)                 the block's 64 codes, value j at bits [j*bits, (j+1)*bits) (LSB first; the record's bit stream)
//   [8*bits, + n_s * sb)        the scales of the block's groups as shipped (n_s = 64 / group for group < 64, else 1: a group of
//                               >= 64 values repeats its scale in each of its blocks; block-FP8 / per-tensor: the row's scale)
//   [.., + n_s)                 int-zp: the groups' zero points (uint8)
//   act_order only: one int16 of the MATRIX's g_idx -- entry c of g_idx sits in block (c % nb) of row (c / nb) (nb = blocks
//                               per row; a matrix of >= 64 rows has room for all of it); the n_s scale / zero slots of block b
//                               then hold the ROW's scales / zeros in GROUP order (slots b*n_s .. b*n_s+n_s-1), the group of
//                               value c is g_idx[c] -- the checkpoint's column order and group assignment, nothing re-sorted
//   pad to a multiple of 4
// Value of value j (the record's w32 bit for bit): w = fp32(fp32(val(code) - zp) * fp32(scale)); zp = the group's zero (int-zp),
// zp_const (int-sym), 0 (fp kinds). Dot: y = factor * sum_j w_j * x_j, fp32 FMA in ONE fixed order per (row, token) independent of
// thread / token grouping (8 lanes over a block's 8 chunks, lanes summed pairwise at the end), factor = the per-projection second
// level (sg / su / sd of the tier's items; 1 for formats without one).
//
// Vector path AVX2 + FMA + F16C (a variable shift decodes 4 / 2-bit codes, cvtepu8 8-bit codes, a two-table permute E2M1, a
// gather E4M3; 3 / 5 / 6 / 7-bit codes are decoded scalar into the same 8 lanes); ``-DFHG_SCALAR`` builds the same order in scalar
// code (identical bits). AVX-512 is not built: the development host (Ryzen 5950X) has none, an untestable path is not shipped.
//
// Fremdprojekte: llama.cpp ggml-cpu (MIT) -- block decode + FMA row structure; formhp_nvfp4_avx2.cpp (this tree) -- the row
// drivers' contract (rows x tokens, ff = silu(sg g) (su u) with formhp_det_expf); OCP MX v1.0 (E8M0, E2M1).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "../formhp_csrc/formhp_det_exp.h"

#if !defined(FHG_SCALAR)
#include <immintrin.h>
#endif

extern "C" {
struct FhgDesc {
    int32_t kind;         // 0 int-sym, 1 int-zp, 2 fp4-e2m1, 3 fp8-e4m3
    int32_t bits;         // 2..8
    int32_t group;        // values per scale along the row; 0 = channel (one scale per row)
    int32_t scale_dtype;  // 0 f16, 1 bf16, 2 f32, 3 e8m0, 4 e4m3
    int32_t zp_const;     // int-sym zero point (2^(bits-1))
    int32_t blk_bytes;    // bytes of one 64-value block (derived; checked against fhg::geom)
    int32_t act_order;    // GPTQ desc_act: the group of value c is g_idx[c] (the row carries its scales in group order and,
                          // spread one int16 per block over the matrix's rows, the matrix's g_idx -- see the row form above)
};
}

// nemochonk-1219 (e1): the expert KIND -- what the first GEMM stacks and what lies between the two GEMMs (python:
// flliper/srt/expfmt/registry.py ``ExpertKind``). act 0 = gated SwiGLU: gate rows then up rows, ff = silu(sg g) (su u) (every format
// before). act 1 = ONE first matrix + clamped ReLU^2 (Mistral Large 5 ``w1`` / ``w2``): the rows of the first GEMM are the up rows
// alone, ff = bf16(relu(bf16(clamp * tanh(su u / clamp)))^2) -- the clamped value rounded to bf16 BEFORE the square and the square
// rounded again, the model's own definition in its bf16 dtype (models/mistral_large_5.clamped_relu2(round_before_square=True); the
// card's Marlin chain computes the same function, kernels/ops/activation/clamped_relu2.py).
extern "C" {
struct FhgKind {
    int32_t act;          // 0 gated SwiGLU (two first matrices), 1 clamped ReLU^2 (one first matrix)
    float clamp;          // act 1: the tanh clamp scale (> 0)
};
}

namespace fhg {

constexpr int BLK = 64;
constexpr int ACT_SWIGLU = 0;
constexpr int ACT_CLAMPED_RELU2 = 1;

// float -> bf16 -> float, round to nearest even: op for op torch's cast (c10/util/BFloat16-inl.h round_to_nearest_even: NaN ->
// the canonical quiet NaN, else bits + 0x7fff + the kept LSB, the low half dropped; an overflow carries into inf)
inline float bf16_rne(float v) {
    if (v != v) return NAN;
    uint32_t u;
    std::memcpy(&u, &v, 4);
    u = (u + (((u >> 16) & 1u) + 0x7fffu)) & 0xffff0000u;
    std::memcpy(&v, &u, 4);
    return v;
}

// THE activation of the one-matrix kind on an fp32 pre-activation (python: expfmt/loaders/grouped_common.clamped_relu2_f32 is the
// same chain op for op). The tanh is evaluated in double and rounded to fp32: the correctly rounded fp32 tanh in all but ~2^-29 of
// the inputs, whatever libm / vector unit computes it -- the scalar build, the AVX2 build and a float64 oracle give the same bits
// (a float tanhf of 1 ulp would differ between implementations exactly at the bf16 rounding edges). A NaN stays a NaN.
inline float clamped_relu2(float y, float clamp) {
    const float t = (float) std::tanh((double) (y / clamp));
    float r = bf16_rne(clamp * t);
    r = r < 0.f ? 0.f : r;
    return bf16_rne(r * r);
}

struct Geom {
    int code_bytes, n_s, sb, zp, blk_bytes, gidx_off;
};

inline int scale_bytes(int sdt) { return sdt == 2 ? 4 : (sdt <= 1 ? 2 : 1); }

inline Geom geom(const FhgDesc& d) {
    Geom g;
    g.code_bytes = 8 * d.bits;
    g.n_s = (d.group > 0 && d.group < BLK) ? BLK / d.group : 1;
    g.sb = scale_bytes(d.scale_dtype);
    g.zp = d.kind == 1 ? g.n_s : 0;
    g.gidx_off = g.code_bytes + g.n_s * g.sb + g.zp;
    g.blk_bytes = (g.gidx_off + (d.act_order ? 2 : 0) + 3) & ~3;
    return g;
}

struct Tables {
    float e4m3[256];
    float e2m1[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
    Tables() {
        for (int u = 0; u < 256; ++u) {
            const int s = u >> 7, e = (u >> 3) & 15, m = u & 7;
            float v;
            if (e == 15 && m == 7) v = NAN;
            else if (e == 0) v = std::ldexp((float) m, -9);
            else v = std::ldexp(1.f + m / 8.f, e - 7);
            e4m3[u] = s ? -v : v;
        }
    }
};
inline const Tables& tables() {
    static const Tables t;
    return t;
}

inline float f16_to_f32(uint16_t h) {
#if defined(FHG_SCALAR)
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float v;
    if (e == 0) v = std::ldexp((float) m, -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = std::ldexp((float) (m | 1024), (int) e - 25);
    return s ? -v : v;
#else
    return _cvtsh_ss(h);
#endif
}

inline float scale_at(int sdt, const uint8_t* p) {
    switch (sdt) {
        case 0: { uint16_t h; std::memcpy(&h, p, 2); return f16_to_f32(h); }
        case 1: { uint16_t h; std::memcpy(&h, p, 2); uint32_t u = (uint32_t) h << 16; float f; std::memcpy(&f, &u, 4); return f; }
        case 2: { float f; std::memcpy(&f, p, 4); return f; }
        case 3: return *p == 255 ? NAN : std::ldexp(1.f, (int) *p - 127);
        default: return tables().e4m3[*p];
    }
}

// 8 codes starting at value c (c % 8 == 0) of a code stream -> uint32 lanes (scalar; any bits)
inline void codes8_scalar(const uint8_t* codes, int bits, int c, uint32_t* out) {
    if (bits == 8) { for (int i = 0; i < 8; ++i) out[i] = codes[c + i]; return; }
    uint64_t w = 0;
    std::memcpy(&w, codes + (size_t) c * bits / 8, (size_t) bits);   // 8 values x bits = bits bytes
    const uint64_t m = (1ull << bits) - 1;
    for (int i = 0; i < 8; ++i) out[i] = (uint32_t) ((w >> (i * bits)) & m);
}

inline void weights8_scalar(const FhgDesc& d, const uint8_t* codes, int c, float sc, float zf, float* w) {
    uint32_t q[8];
    codes8_scalar(codes, d.bits, c, q);
    const Tables& T = tables();
    for (int i = 0; i < 8; ++i) {
        const float v = d.kind <= 1 ? (float) q[i] - zf : (d.kind == 2 ? T.e2m1[q[i] & 15] : T.e4m3[q[i] & 255]);
        w[i] = v * sc;
    }
}

#if !defined(FHG_SCALAR)
inline __m256 weights8_avx2(const FhgDesc& d, const uint8_t* codes, int c, __m256 vs, __m256 vz) {
    __m256i q;
    if (d.bits == 4) {
        uint32_t u; std::memcpy(&u, codes + (c >> 1), 4);
        q = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int) u), _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28)),
                             _mm256_set1_epi32(15));
    } else if (d.bits == 8) {
        q = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) (codes + c)));
    } else if (d.bits == 2) {
        uint16_t u; std::memcpy(&u, codes + (c >> 2), 2);
        q = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int) u), _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14)),
                             _mm256_set1_epi32(3));
    } else {
        alignas(32) uint32_t t[8];
        codes8_scalar(codes, d.bits, c, t);
        q = _mm256_load_si256((const __m256i*) t);
    }
    __m256 v;
    if (d.kind <= 1) {
        v = _mm256_sub_ps(_mm256_cvtepi32_ps(q), vz);
    } else if (d.kind == 2) {
        const Tables& T = tables();
        const __m256 lo = _mm256_permutevar8x32_ps(_mm256_loadu_ps(T.e2m1), q);
        const __m256 hi = _mm256_permutevar8x32_ps(_mm256_loadu_ps(T.e2m1 + 8), q);
        v = _mm256_blendv_ps(lo, hi, _mm256_castsi256_ps(_mm256_slli_epi32(q, 28)));   // code bit 3 -> sign bit selects hi
    } else {
        v = _mm256_i32gather_ps(tables().e4m3, q, 4);
    }
    return _mm256_mul_ps(v, vs);
}
#endif

// scales / zero points of one block (n_s of each)
inline void block_sz(const FhgDesc& d, const Geom& G, const uint8_t* blk, float* sc, float* zf) {
    const uint8_t* sp = blk + G.code_bytes;
    for (int k = 0; k < G.n_s; ++k) {
        sc[k] = scale_at(d.scale_dtype, sp + (size_t) k * G.sb);
        zf[k] = d.kind == 1 ? (float) sp[(size_t) G.n_s * G.sb + k] : (d.kind == 0 ? (float) d.zp_const : 0.f);
    }
}

// the 8 fp32 weights of chunk j (values 8j .. 8j+7) of a block
inline void block_chunk(const FhgDesc& d, const Geom& G, const uint8_t* blk, int j, const float* sc, const float* zf, float* w) {
    const int k = G.n_s == 1 ? 0 : (j * 8) / d.group;
#if defined(FHG_SCALAR)
    weights8_scalar(d, blk, 8 * j, sc[k], zf[k], w);
#else
    _mm256_storeu_ps(w, weights8_avx2(d, blk, 8 * j, _mm256_set1_ps(sc[k]), _mm256_set1_ps(zf[k])));
#endif
}

constexpr int NT_MAX = 4;

// act_order: the matrix's g_idx (n entries) out of the rows at ``base`` (row stride ``rb``)
inline void gather_gidx(const Geom& G, const uint8_t* base, size_t rb, int n, int32_t* gidx) {
    const int nb = n / BLK;
    for (int c = 0; c < n; ++c) {
        int16_t v;
        std::memcpy(&v, base + (size_t) (c / nb) * rb + (size_t) (c % nb) * G.blk_bytes + G.gidx_off, 2);
        gidx[c] = v;
    }
}

// act_order: the row's scales / zero points in group order (slot k = block k / n_s, k % n_s)
inline void row_scales_ao(const FhgDesc& d, const Geom& G, const uint8_t* row, int n, float* sv, float* zv) {
    const int ng = d.group > 0 ? n / d.group : 1;
    for (int k = 0; k < ng; ++k) {
        const uint8_t* blk = row + (size_t) (k / G.n_s) * G.blk_bytes;
        const uint8_t* sp = blk + G.code_bytes;
        const int i = k % G.n_s;
        sv[k] = scale_at(d.scale_dtype, sp + (size_t) i * G.sb);
        zv[k] = d.kind == 1 ? (float) sp[(size_t) G.n_s * G.sb + i] : (d.kind == 0 ? (float) d.zp_const : 0.f);
    }
}

// per-thread scratch of the act_order path (g_idx of the matrices in flight, the row's group scales)
struct AoScratch {
    int32_t* g0 = nullptr; int32_t* g1 = nullptr; float* sv = nullptr; float* zv = nullptr; int cap = 0;
    void ensure(int n) {
        if (n <= cap) return;
        delete[] g0; delete[] g1; delete[] sv; delete[] zv;
        g0 = new int32_t[n]; g1 = new int32_t[n]; sv = new float[n]; zv = new float[n]; cap = n;
    }
    ~AoScratch() { delete[] g0; delete[] g1; delete[] sv; delete[] zv; }
};
inline AoScratch& ao_scratch() {
    static thread_local AoScratch s;
    return s;
}

// y[t] = dot(row, X[t]) (no factor) for a row of nb blocks
template <int NT>
inline void row_dot_ao(const FhgDesc& d, const Geom& G, const uint8_t* row, int nb, const int32_t* gidx, const float* const* X,
                       float* y) {
    // act_order: every value takes its own group's scale / zero (g_idx[c]); the weights are the record's w32 bit for bit and the
    // accumulation is the same lane order as row_dot (8 lanes over a block's 8 chunks, lanes summed pairwise at the end)
    AoScratch& S = ao_scratch();
    float* sv = S.sv;
    float* zv = S.zv;
    row_scales_ao(d, G, row, nb * BLK, sv, zv);
#if defined(FHG_SCALAR)
    float acc[NT][8];
    for (int t = 0; t < NT; ++t) for (int i = 0; i < 8; ++i) acc[t][i] = 0.f;
    const Tables& T = tables();
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + (size_t) b * G.blk_bytes;
        for (int j = 0; j < 8; ++j) {
            const size_t c = (size_t) b * BLK + 8 * j;
            uint32_t q[8];
            codes8_scalar(blk, d.bits, 8 * j, q);
            float w[8];
            for (int i = 0; i < 8; ++i) {
                const int g = gidx[c + i];
                const float v = d.kind <= 1 ? (float) q[i] - zv[g] : (d.kind == 2 ? T.e2m1[q[i] & 15] : T.e4m3[q[i] & 255]);
                w[i] = v * sv[g];
            }
            for (int t = 0; t < NT; ++t)
                for (int i = 0; i < 8; ++i) acc[t][i] = std::fmaf(w[i], X[t][c + i], acc[t][i]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        float s4[4], s2[2];
        for (int i = 0; i < 4; ++i) s4[i] = acc[t][i] + acc[t][i + 4];
        for (int i = 0; i < 2; ++i) s2[i] = s4[i] + s4[i + 2];
        y[t] = s2[0] + s2[1];
    }
#else
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + (size_t) b * G.blk_bytes;
        for (int j = 0; j < 8; ++j) {
            const size_t c = (size_t) b * BLK + 8 * j;
            const __m256i gi = _mm256_loadu_si256((const __m256i*) (gidx + c));
            const __m256 vs = _mm256_i32gather_ps(sv, gi, 4), vz = _mm256_i32gather_ps(zv, gi, 4);
            const __m256 w = weights8_avx2(d, blk, 8 * j, vs, vz);
            for (int t = 0; t < NT; ++t) acc[t] = _mm256_fmadd_ps(w, _mm256_loadu_ps(X[t] + c), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(acc[t]), _mm256_extractf128_ps(acc[t], 1));
        const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        y[t] = _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)));
    }
#endif
}

template <int NT>
inline void row_dot(const FhgDesc& d, const Geom& G, const uint8_t* row, int nb, const float* const* X, float* y,
                    const int32_t* gidx = nullptr) {
    if (gidx != nullptr) { row_dot_ao<NT>(d, G, row, nb, gidx, X, y); return; }
#if defined(FHG_SCALAR)
    float acc[NT][8];
    for (int t = 0; t < NT; ++t) for (int i = 0; i < 8; ++i) acc[t][i] = 0.f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + (size_t) b * G.blk_bytes;
        float sc[BLK], zf[BLK];
        block_sz(d, G, blk, sc, zf);
        for (int j = 0; j < 8; ++j) {
            float w[8];
            block_chunk(d, G, blk, j, sc, zf, w);
            const size_t c = (size_t) b * BLK + 8 * j;
            for (int t = 0; t < NT; ++t)
                for (int i = 0; i < 8; ++i) acc[t][i] = std::fmaf(w[i], X[t][c + i], acc[t][i]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        float s4[4], s2[2];
        for (int i = 0; i < 4; ++i) s4[i] = acc[t][i] + acc[t][i + 4];
        for (int i = 0; i < 2; ++i) s2[i] = s4[i] + s4[i + 2];
        y[t] = s2[0] + s2[1];
    }
#else
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + (size_t) b * G.blk_bytes;
        float sc[BLK], zf[BLK];
        block_sz(d, G, blk, sc, zf);
        if (G.n_s == 1) {
            const __m256 vs = _mm256_set1_ps(sc[0]), vz = _mm256_set1_ps(zf[0]);
            for (int j = 0; j < 8; ++j) {
                const __m256 w = weights8_avx2(d, blk, 8 * j, vs, vz);
                const size_t c = (size_t) b * BLK + 8 * j;
                for (int t = 0; t < NT; ++t) acc[t] = _mm256_fmadd_ps(w, _mm256_loadu_ps(X[t] + c), acc[t]);
            }
        } else {
            for (int j = 0; j < 8; ++j) {
                const int k = (j * 8) / d.group;
                const __m256 w = weights8_avx2(d, blk, 8 * j, _mm256_set1_ps(sc[k]), _mm256_set1_ps(zf[k]));
                const size_t c = (size_t) b * BLK + 8 * j;
                for (int t = 0; t < NT; ++t) acc[t] = _mm256_fmadd_ps(w, _mm256_loadu_ps(X[t] + c), acc[t]);
            }
        }
    }
    for (int t = 0; t < NT; ++t) {
        const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(acc[t]), _mm256_extractf128_ps(acc[t], 1));
        const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        y[t] = _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)));
    }
#endif
}

#if !defined(FHG_SCALAR)
// ---- formhp-grpcpu-1031: the fast row driver of the 4-bit integer formats (AWQ / GPTQ int4, int-sym and int-zp; group 32, >= 64 or
// channel). The same weights and the same per-(row, token) FMA order as ``row_dot`` above (8 lanes over a block's 8 chunks in chunk
// order, ONE accumulator per row and token, lanes summed pairwise at the end) -- only the schedule changes, so every bit of the
// result is the reference's (test_formhp_grpcpu_1031: bit-equal to the scalar build and to the generic path):
//  * R weight rows x NT tokens per pass (R*NT + R + 1 <= 16 ymm registers): R independent FMA chains instead of ONE per token --
//    row_dot's single chain per row ran at one FMA latency per 8 values (1 value / cycle, 5x behind the NVFP4 kernel's R = 4);
//    every x chunk is loaded once per R rows;
//  * the block decode is byte-wide (the nibbles of 32 code bytes unpacked to 64 in-order bytes, the zero point subtracted per
//    32-group in int8 -- q - zp is in [-15, 15], exact -- ONE vpsubb for 32 values instead of eight cvt + sub), then per chunk
//    cvtepi8 -> cvtdq2ps -> one multiply by the group scale: float(q - zp) * scale is the reference's float(float(q) - zp) * scale
//    (both subtractions are exact small integers), so the weight is the record's w32 bit for bit;
//  * software prefetch FHG_PF bytes ahead of each row's stream (the NVFP4 kernel's pf = 1024).
// nemochonk-1219 (e28): MXFP4 (fp4-e2m1 codes, e8m0 scales -- the Mistral Large 5 experts) takes the same driver. Device evidence:
// the CPU door priced a cold Mistral expert at 385 us (Lauf A ``FORMHP-ZC ... cost_us door=180.21+385.02/e``, Qwen's NVFP4 door 64.6),
// and the 5950X profile (karte/experten/tuer_profil.py, 20.12.) measured one expert in the generic ``row_dot`` at 3460 us on one
// thread against 499 us for an int4 expert of the same bytes on this driver. The decode is ggml's (``ggml_vec_dot_mxfp4_q8_0``,
// vendored expfmt/csrc/ggml_vendor/src/ggml-cpu/arch/x86/quants.c, MIT: the 16 e2m1 values DOUBLED as int8 {0, 1, 2, 3, 4, 6, 8, 12,
// -0 .. -12} looked up with one vpshufb per 32 codes), the arithmetic stays this kernel's W4A16 (fp32 activations, not ggml's q8_0):
// float(2 v) * 2^(e - 128) is the reference's v * 2^(e - 127) -- both are ONE IEEE product of the same real value (2v is an exact
// small integer, the e8m0 scale an exact power of two, halved exactly also as a subnormal), so the weight is the record's bit for bit.
// Code 8 (-0.0 in the reference table) becomes +0: its product is a signed zero, and an accumulator that starts at +0 never turns -0
// by adding a zero (round to nearest), so the sums are the reference's (test_formhp_grpcpu_1031 shows it against the scalar build).
// Other formats (fp4 with other scales, fp8, 2 / 3 / 5..8 bit, group < 32, act_order) keep the generic ``row_dot``.
constexpr int FHG_PF = 1024;

inline bool fast4_ok(const FhgDesc& d) {
    if (d.bits != 4 || d.act_order || !(d.group == 0 || d.group >= 32)) return false;
    if (d.kind <= 1) return d.scale_dtype <= 2;
    return d.kind == 2 && d.scale_dtype == 3;   // nemochonk-1219 (e28): MXFP4
}

// The block's format parameters as template constants (ZP: int-zp, else int-sym with the constant zero point; NS: scales per block,
// 1 or 2; SDT: 0 f16 / 1 bf16 / 2 f32 / 3 e8m0; FP4: e2m1 codes through the doubled lookup, e8m0 scale halved): no per-block branch
// in the decode. Row bytes are the descriptor's (``Geom``).
template <int ZP, int NS, int SDT, int FP4 = 0>
struct M4 {
    static constexpr int kZp = ZP, kNs = NS, kSdt = SDT, kFp4 = FP4;
    static constexpr int kSb = SDT == 2 ? 4 : (SDT == 3 ? 1 : 2);
};

// nemochonk-1219 (e28): the e8m0 scale HALVED (the lookup holds 2 x e2m1): 2^(e - 128) as float bits, exact (e = 1 / 0: the subnormals
// 2^-127 / 2^-128); 255 = NaN as ``scale_at``
inline float e8m0_half(uint8_t e) {
    const uint32_t u = e == 255 ? 0x7fc00000u : (e >= 2 ? (uint32_t) (e - 1) << 23 : (e == 1 ? 0x00400000u : 0x00200000u));
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

template <class F>
inline void fast4_dispatch(const FhgDesc& d, const Geom& G, F&& fn) {
    const int zp = d.kind == 1, ns = G.n_s == 2;
    if (d.kind == 2) {   // nemochonk-1219 (e28): MXFP4 -- no zero point, e8m0 scales
        if (ns) fn(M4<0, 2, 3, 1>());
        else fn(M4<0, 1, 3, 1>());
        return;
    }
    auto sdt = [&](auto z, auto n) {
        constexpr int Z = decltype(z)::value, N = decltype(n)::value;
        switch (d.scale_dtype) {
            case 1: fn(M4<Z, N, 1>()); break;
            case 0: fn(M4<Z, N, 0>()); break;
            default: fn(M4<Z, N, 2>()); break;
        }
    };
    auto nsel = [&](auto z) {
        if (ns) sdt(z, std::integral_constant<int, 2>());
        else sdt(z, std::integral_constant<int, 1>());
    };
    if (zp) nsel(std::integral_constant<int, 1>());
    else nsel(std::integral_constant<int, 0>());
}

struct alignas(32) Blk4 {
    // q - zp of the block's 64 values, byte-interleaved by the unpack: c[0..16) = values 0..15, c[16..32) = 32..47,
    // c[32..48) = 16..31, c[48..64) = 48..63 (chunk C sits at CHUNK4_OFF[C]; no cross-lane shuffle to put them in order)
    int8_t c[64];
    float s[2];     // the scales of the block's two 32-value halves (a block of one group: both the group's)
};
// byte offset of chunk C (values 8C .. 8C + 7) inside Blk4::c
constexpr int CHUNK4_OFF[8] = {0, 8, 32, 40, 16, 24, 48, 56};

template <class M>
__attribute__((always_inline)) inline void decode4(const FhgDesc& d, const uint8_t* blk, Blk4& b, __m256i zconst, __m256i zpat) {
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    const __m256i q = _mm256_loadu_si256((const __m256i*) blk);
    const uint8_t* sp = blk + 32;
    __m256i lo, hi;
    if (M::kFp4) {
        // nemochonk-1219 (e28): ggml's MXFP4 decode -- the e2m1 code (sign in bit 3) indexes the doubled values in both 128-bit lanes
        const __m256i lut = _mm256_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
                                             0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
        lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(q, m4));                         // values 0, 2, 4, ... (x 2)
        hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(q, 4), m4));   // values 1, 3, 5, ... (x 2)
    } else {
        // zero points of the two halves: lane 0 (code bytes 0..15 = values 0..31) takes the first group's, lane 1 the second's
        // (int-zp: the block's n_s zp bytes after the scales; int-sym: the constant; a block of one group: both the group's)
        __m256i zv = zconst;
        if (M::kZp) {
            const uint8_t* zp = sp + M::kNs * M::kSb;
            const uint32_t z0 = zp[0], z1 = M::kNs == 2 ? zp[1] : z0;
            zv = _mm256_shuffle_epi8(_mm256_set1_epi16((short) (z0 | (z1 << 8))), zpat);
        }
        lo = _mm256_sub_epi8(_mm256_and_si256(q, m4), zv);                         // values 0, 2, 4, ... minus zp
        hi = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(q, 4), m4), zv);   // values 1, 3, 5, ... minus zp
    }
    _mm256_store_si256((__m256i*) b.c, _mm256_unpacklo_epi8(lo, hi));          // [v0..15 | v32..47]
    _mm256_store_si256((__m256i*) (b.c + 32), _mm256_unpackhi_epi8(lo, hi));   // [v16..31 | v48..63]
    if (M::kSdt == 3) {   // nemochonk-1219 (e28): e8m0, halved for the doubled lookup
        b.s[0] = e8m0_half(sp[0]);
        b.s[1] = M::kNs == 2 ? e8m0_half(sp[1]) : b.s[0];
    } else if (M::kSdt == 1) {   // bf16 x2 in one word: the float bits are the bf16 bits << 16
        uint32_t w = 0;
        std::memcpy(&w, sp, M::kNs == 2 ? 4 : 2);
        const uint32_t u0 = w << 16, u1 = M::kNs == 2 ? (w & 0xffff0000u) : u0;
        std::memcpy(b.s, &u0, 4);
        std::memcpy(b.s + 1, &u1, 4);
    } else {
        b.s[0] = scale_at(M::kSdt, sp);
        b.s[1] = M::kNs == 2 ? scale_at(M::kSdt, sp + M::kSb) : b.s[0];
    }
}

template <int C>
__attribute__((always_inline)) inline __m256 chunk4(const Blk4& b) {
    const __m128i c8 = _mm_loadl_epi64((const __m128i*) (b.c + CHUNK4_OFF[C]));
    return _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c8)), _mm256_broadcast_ss(b.s + (C >> 2)));
}

template <int R, int NT, int C>
__attribute__((always_inline)) inline void step4(const Blk4* b, const float* const* X, size_t off, __m256 (*acc)[NT]) {
    __m256 wf[R];
    for (int k = 0; k < R; ++k) wf[k] = chunk4<C>(b[k]);
    for (int t = 0; t < NT; ++t) {
        const __m256 xv = _mm256_loadu_ps(X[t] + off + 8 * C);
        for (int k = 0; k < R; ++k) acc[k][t] = _mm256_fmadd_ps(wf[k], xv, acc[k][t]);
    }
}

inline float hsum8_f(__m256 a) {   // ((a0+a4)+(a2+a6)) + ((a1+a5)+(a3+a7)), row_dot's reduction
    const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    return _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)));
}

// R rows (pointers ``w``) x NT tokens -> res[k * NT + t] (no factor)
template <class M, int R, int NT>
inline void rows_dot4(const FhgDesc& d, const Geom& G, const uint8_t* const* w, int nb, const float* const* X, float* res) {
    __m256 acc[R][NT];
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) acc[k][t] = _mm256_setzero_ps();
    const __m256i zconst = _mm256_set1_epi8((char) d.zp_const);
    const __m256i zpat = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1);
    for (int ib = 0; ib < nb; ++ib) {
        Blk4 b[R];
        for (int k = 0; k < R; ++k) {
            const uint8_t* p = w[k] + (size_t) ib * G.blk_bytes;
            _mm_prefetch((const char*) p + FHG_PF, _MM_HINT_T0);
            decode4<M>(d, p, b[k], zconst, zpat);
        }
        const size_t off = (size_t) ib * BLK;
        step4<R, NT, 0>(b, X, off, acc); step4<R, NT, 1>(b, X, off, acc);
        step4<R, NT, 2>(b, X, off, acc); step4<R, NT, 3>(b, X, off, acc);
        step4<R, NT, 4>(b, X, off, acc); step4<R, NT, 5>(b, X, off, acc);
        step4<R, NT, 6>(b, X, off, acc); step4<R, NT, 7>(b, X, off, acc);
    }
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) res[k * NT + t] = hsum8_f(acc[k][t]);
}

// gate / up: P row pairs (gate r, up r, gate r+1, up r+1, ...) per pass -- P = 2 for NT <= 2 (R = 4), P = 1 for NT 3..4 (R = 2)
template <class M, int NT>
inline void gu_rows4(const FhgDesc& d, const Geom& G, const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su,
                     const float* const* X, float* const* ff, int r0, int r1) {
    const int nb = n / BLK;
    constexpr int P = NT <= 2 ? 2 : 1;
    float res[2 * P * NT];
    auto emit = [&](int r, int p) {
        for (int t = 0; t < NT; ++t) {
            const float g = res[(2 * p) * NT + t] * sg, u = res[(2 * p + 1) * NT + t] * su;
            ff[t][r] = (g / (1.f + formhp_det_expf(-g))) * u;
        }
    };
    int r = r0;
    for (; r + P <= r1; r += P) {
        const uint8_t* w[2 * P];
        for (int p = 0; p < P; ++p) {
            w[2 * p] = blob + (size_t) (r + p) * gu_row;
            w[2 * p + 1] = blob + up_off + (size_t) (r + p) * gu_row;
        }
        rows_dot4<M, 2 * P, NT>(d, G, w, nb, X, res);
        for (int p = 0; p < P; ++p) emit(r + p, p);
    }
    for (; r < r1; ++r) {
        const uint8_t* w[2] = {blob + (size_t) r * gu_row, blob + up_off + (size_t) r * gu_row};
        rows_dot4<M, 2, NT>(d, G, w, nb, X, res);
        emit(r, 0);
    }
}

// down: R rows per pass -- 4 for NT <= 2, 3 for NT = 3, 2 for NT = 4; the tail row by row
template <class M, int NT>
inline void down_rows4(const FhgDesc& d, const Geom& G, const uint8_t* w0, size_t row_bytes, int n, float sd,
                       const float* const* X, float* const* out, int r0, int r1) {
    const int nb = n / BLK;
    constexpr int R = NT <= 2 ? 4 : (NT == 3 ? 3 : 2);
    float res[R * NT];
    int r = r0;
    for (; r + R <= r1; r += R) {
        const uint8_t* w[R];
        for (int k = 0; k < R; ++k) w[k] = w0 + (size_t) (r + k) * row_bytes;
        rows_dot4<M, R, NT>(d, G, w, nb, X, res);
        for (int k = 0; k < R; ++k)
            for (int t = 0; t < NT; ++t) out[t][r + k] = res[k * NT + t] * sd;
    }
    for (; r < r1; ++r) {
        const uint8_t* w[1] = {w0 + (size_t) r * row_bytes};
        rows_dot4<M, 1, NT>(d, G, w, nb, X, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[t] * sd;
    }
}
#endif  // !FHG_SCALAR

template <class F>
inline void token_groups(int nt, F&& fn) {
    for (int t0 = 0; t0 < nt; t0 += NT_MAX) fn(t0, std::min(NT_MAX, nt - t0));
}

template <class F>
inline void dispatch_nt(int k, F&& fn) {
    switch (k) {
        case 1: fn(std::integral_constant<int, 1>()); break;
        case 2: fn(std::integral_constant<int, 2>()); break;
        case 3: fn(std::integral_constant<int, 3>()); break;
        default: fn(std::integral_constant<int, 4>()); break;
    }
}

// The tier engine's gate/up row primitive on grouped-blk rows (the w16_gu_rows contract): rows [r0, r1) of gate (blob) and up
// (blob + up_off), row stride ``gu_row`` bytes, n values per row; act[t] = fp32 activation rows; ff[t][r] = silu(sg g) (su u).
inline void gu_rows(const FhgDesc& d, const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su,
                    const void* const* act, int nt, float* const* ff, int r0, int r1) {
    const Geom G = geom(d);
#if !defined(FHG_SCALAR)
    if (fast4_ok(d)) {   // formhp-grpcpu-1031: the 4-bit integer formats' row-blocked driver (same bits)
        token_groups(nt, [&](int t0, int k) {
            const float* X[NT_MAX];
            for (int t = 0; t < k; ++t) X[t] = (const float*) act[t0 + t];
            fast4_dispatch(d, G, [&](auto M) {
                switch (k) {
                    case 1: gu_rows4<decltype(M), 1>(d, G, blob, gu_row, up_off, n, sg, su, X, ff + t0, r0, r1); break;
                    case 2: gu_rows4<decltype(M), 2>(d, G, blob, gu_row, up_off, n, sg, su, X, ff + t0, r0, r1); break;
                    case 3: gu_rows4<decltype(M), 3>(d, G, blob, gu_row, up_off, n, sg, su, X, ff + t0, r0, r1); break;
                    default: gu_rows4<decltype(M), 4>(d, G, blob, gu_row, up_off, n, sg, su, X, ff + t0, r0, r1); break;
                }
            });
        });
        return;
    }
#endif
    const int nb = n / BLK;
    const int32_t* gg = nullptr;
    const int32_t* gu = nullptr;
    if (d.act_order) {   // the gate's and the up's own g_idx, read once per call out of their rows
        AoScratch& S = ao_scratch();
        S.ensure(n);
        gather_gidx(G, blob, gu_row, n, S.g0);
        gather_gidx(G, blob + up_off, gu_row, n, S.g1);
        gg = S.g0;
        gu = S.g1;
    }
    token_groups(nt, [&](int t0, int k) {
        const float* X[NT_MAX];
        for (int t = 0; t < k; ++t) X[t] = (const float*) act[t0 + t];
        dispatch_nt(k, [&](auto NTc) {
            constexpr int NT = decltype(NTc)::value;
            float yg[NT], yu[NT];
            for (int r = r0; r < r1; ++r) {
                row_dot<NT>(d, G, blob + (size_t) r * gu_row, nb, X, yg, gg);
                row_dot<NT>(d, G, blob + up_off + (size_t) r * gu_row, nb, X, yu, gu);
                for (int t = 0; t < NT; ++t) {
                    const float g = yg[t] * sg, u = yu[t] * su;
                    ff[t0 + t][r] = (g / (1.f + formhp_det_expf(-g))) * u;
                }
            }
        });
    });
}

// The down row primitive: out[t][r] = sd * (down_r . act_t) for rows [r0, r1), row stride ``row_bytes``, n values per row.
inline void down_rows(const FhgDesc& d, const uint8_t* w, size_t row_bytes, int n, float sd, const void* const* act, int nt,
                      float* const* out, int r0, int r1) {
    const Geom G = geom(d);
#if !defined(FHG_SCALAR)
    if (fast4_ok(d)) {   // formhp-grpcpu-1031
        token_groups(nt, [&](int t0, int k) {
            const float* X[NT_MAX];
            for (int t = 0; t < k; ++t) X[t] = (const float*) act[t0 + t];
            fast4_dispatch(d, G, [&](auto M) {
                switch (k) {
                    case 1: down_rows4<decltype(M), 1>(d, G, w, row_bytes, n, sd, X, out + t0, r0, r1); break;
                    case 2: down_rows4<decltype(M), 2>(d, G, w, row_bytes, n, sd, X, out + t0, r0, r1); break;
                    case 3: down_rows4<decltype(M), 3>(d, G, w, row_bytes, n, sd, X, out + t0, r0, r1); break;
                    default: down_rows4<decltype(M), 4>(d, G, w, row_bytes, n, sd, X, out + t0, r0, r1); break;
                }
            });
        });
        return;
    }
#endif
    const int nb = n / BLK;
    const int32_t* gd = nullptr;
    if (d.act_order) {
        AoScratch& S = ao_scratch();
        S.ensure(n);
        gather_gidx(G, w, row_bytes, n, S.g0);
        gd = S.g0;
    }
    token_groups(nt, [&](int t0, int k) {
        const float* X[NT_MAX];
        for (int t = 0; t < k; ++t) X[t] = (const float*) act[t0 + t];
        dispatch_nt(k, [&](auto NTc) {
            constexpr int NT = decltype(NTc)::value;
            float y[NT];
            for (int r = r0; r < r1; ++r) {
                row_dot<NT>(d, G, w + (size_t) r * row_bytes, nb, X, y, gd);
                for (int t = 0; t < NT; ++t) out[t0 + t][r] = y[t] * sd;
            }
        });
    });
}

// nemochonk-1219 (e1): the first GEMM of the ONE-MATRIX kind (FhgKind act 1) -- ff[t][r] = clamped_relu2(su * (up_r . act_t)) for
// rows [r0, r1) of the up rows at ``w`` (row stride ``row_bytes``, n values per row). The dot is ``down_rows`` (the same weights, the
// same per-(row, token) FMA order, the 4-bit integer formats' row-blocked driver included), the activation elementwise behind it.
inline void u_rows(const FhgDesc& d, const FhgKind& kind, const uint8_t* w, size_t row_bytes, int n, float su, const void* const* act,
                   int nt, float* const* ff, int r0, int r1) {
    down_rows(d, w, row_bytes, n, su, act, nt, ff, r0, r1);
    for (int t = 0; t < nt; ++t) {
        float* f = ff[t];
        for (int r = r0; r < r1; ++r) f[r] = clamped_relu2(f[r], kind.clamp);
    }
}

// THE value of every weight of rows [r0, r1) (factor not applied): out[(r - r0) * n + j] -- the bit-exact check.
inline void dequant_rows(const FhgDesc& d, const uint8_t* w, size_t row_bytes, int n, int r0, int r1, float* out) {
    const Geom G = geom(d);
    if (d.act_order) {
        AoScratch& S = ao_scratch();
        S.ensure(n);
        gather_gidx(G, w, row_bytes, n, S.g0);
        const Tables& T = tables();
        for (int r = r0; r < r1; ++r) {
            const uint8_t* row = w + (size_t) r * row_bytes;
            row_scales_ao(d, G, row, n, S.sv, S.zv);
            for (int c = 0; c < n; c += 8) {
                uint32_t q[8];
                codes8_scalar(row + (size_t) (c / BLK) * G.blk_bytes, d.bits, c % BLK, q);
                for (int i = 0; i < 8; ++i) {
                    const int g = S.g0[c + i];
                    const float v = d.kind <= 1 ? (float) q[i] - S.zv[g] : (d.kind == 2 ? T.e2m1[q[i] & 15] : T.e4m3[q[i] & 255]);
                    out[(size_t) (r - r0) * n + c + i] = v * S.sv[g];
                }
            }
        }
        return;
    }
    for (int r = r0; r < r1; ++r)
        for (int b = 0; b < n / BLK; ++b) {
            const uint8_t* blk = w + (size_t) r * row_bytes + (size_t) b * G.blk_bytes;
            float sc[BLK], zf[BLK];
            block_sz(d, G, blk, sc, zf);
            for (int j = 0; j < 8; ++j) block_chunk(d, G, blk, j, sc, zf, out + (size_t) (r - r0) * n + (size_t) b * BLK + 8 * j);
        }
}

// The process-wide descriptor of the boot's grouped format (the external row functions of formhp_grouped_cpu.cpp read it).
inline FhgDesc& boot_desc() {
    static FhgDesc d{1, 4, 32, 1, 8, 40, 0};
    return d;
}

// nemochonk-1219 (e1): the process-wide expert kind of the boot (gated SwiGLU until fhg_set_boot_kind says otherwise).
inline FhgKind& boot_kind() {
    static FhgKind k{ACT_SWIGLU, 0.f};
    return k;
}

}  // namespace fhg
