// SPDX-License-Identifier: Apache-2.0
// formhp-cpuw4a16-1029: the arithmetic the CPU tier runs is the one in force (FormhpZcArgs.a16 / FormhpZcSlotArgs.a16).
// formhp-expfmt-1030: ``a16`` carries TWO independent fields in its int32 (struct layout unchanged, ABI tests unchanged):
//   bits 0..7  = the activation MODE (ZC_MODE): 0 = Q8_0 (A/B, NVFP4 blocks only), 1 = W4A16 (fp32 activations), 2 = W4A4
//                (formhp-exprec-1029: activations rounded to NVFP4 values, then the fp32-activation dot of mode 1);
//   bits 8..15 = the WEIGHT BLOCK FORMAT of the CPU rows (ZC_WFMT, the expert format's ggml block, formhp_expert_format.zc_wfmt):
//                0 = ggml NVFP4 (zc_row_dot_a16, AVX2 rows_dot_w16<DecNvfp4>), 1 = ggml-i4 (INT4 g128, zc_row_dot_a16_i4,
//                AVX2 rows_dot_w16<DecI4>). A new expert format = a new ZC_WFMT value + its row dot in zc_row_dot_w16.
// NVFP4 boots write wfmt 0, i.e. the same a16 values as before (bit-identical arguments).
// formhp-zc-1027: the CPU tier's NVFP4 x Q8_0 expert arithmetic, written ONCE for the device (zero-copy assist kernels,
// formhp_zc_kernels.cu) and the host (formhp_zc_sim.cpp, the CPU tests). It is the arithmetic of the AVX2 door
// (layers/moe/csrc/formhp_nvfp4_avx2.cpp: quantize_q8_0 245-253, ScaleLut 67-79, rows_dot 130-159 / rows_dot_fast, gu_rows
// 162-176, down_rows 178-208, the tier_run combine 2370-2387), lane for lane:
//   * activations: bf16 -> fp32 exactly, Q8_0 per 32 values: d = amax/127 (fp32), id = 1/d, q = round half away from zero of x*id,
//     the scale stored as fp16 (round to nearest even) and used as that fp16 value;
//   * a weight row is ggml NVFP4 (36 B per 64 values: 4 UE4M3 scales at HALF value -- bias e+119, subnormal m/1024, codes 0/0x7F
//     give 0 -- then 32 code bytes; byte j of a 16-value sub-block holds value j low and j+8 high; codes are doubled E2M1);
//   * the AVX2 dot keeps 16 fp32 accumulators per (row, token): lane L of acc1 holds sub-block 0 (L<4) / 2 (L>=4), lane L of acc2
//     sub-block 1 / 3, each lane the int32 sum of 4 products, acc = fma(fp32(d_act * s_w), float(isum), acc) over the blocks in
//     order; the row result is hsum8(acc1 + acc2) = ((v0+v4)+(v2+v6)) + ((v1+v5)+(v3+v7));
//   * gate/up: g = res*sg, u = res*su, h = (g / (1 + exp(-g))) * u (fp32), h re-quantised to Q8_0, down: res*sd;
//   * the weighted combine of a row: o = w0*y0 (the AVX2 "0.f + w*src"), then o = fma(w, y, o) for the following slots in
//     ascending k (gcc contracts "orow += w*src" at -O3 -mfma).
// Bit-identical to the AVX2 path on the host build AND on the device: formhp-zca16-1029 (Q1 MUSS 1) -- exp() is formhp_det_expf
// (formhp_det_exp.h) on all three sides; before, the device's (float) exp((double) x) differed from glibc expf at 6.3e-4 of the inputs.
// Fremdprojekte: the arithmetic is Basalt's (jesdga95/basalt, MIT; native_expert.cpp / ggml quantize_row_q8_0_ref), already in
// the AVX2 door; the zero-copy read of host-resident expert blobs is Basalt's s2_expert_grouped.cu:634 / remote_experts.cpp:202-215.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "formhp_det_exp.h"  // formhp-zca16-1029 (Q1 MUSS 1): the ONE expf of the door, this header's host build and the device

#ifdef FORMHP_ZC_HOST
#include <cmath>
#include <cstring>
#define ZC_HD static inline
static inline float zc_fma(float a, float b, float c) { return std::fmaf(a, b, c); }
static inline float zc_mul(float a, float b) { return a * b; }
static inline float zc_add(float a, float b) { return a + b; }
static inline float zc_div(float a, float b) { return a / b; }
static inline float zc_exp(float x) { return formhp_det_expf(x); }  // formhp-zca16-1029: not glibc expf
static inline float zc_bits_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline uint32_t zc_float_bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static inline float zc_round(float v) { return std::round(v); }  // half away from zero (std::lround's rule)
static inline float zc_fabs(float v) { return std::fabs(v); }
#else
#define ZC_HD __device__ __forceinline__
ZC_HD float zc_fma(float a, float b, float c) { return __fmaf_rn(a, b, c); }
ZC_HD float zc_mul(float a, float b) { return __fmul_rn(a, b); }
ZC_HD float zc_add(float a, float b) { return __fadd_rn(a, b); }
ZC_HD float zc_div(float a, float b) { return __fdiv_rn(a, b); }
ZC_HD float zc_exp(float x) { return formhp_det_expf(x); }  // formhp-zca16-1029: not (float) exp((double) x)
ZC_HD float zc_bits_float(uint32_t u) { return __uint_as_float(u); }
ZC_HD uint32_t zc_float_bits(float f) { return __float_as_uint(f); }
ZC_HD float zc_round(float v) { return roundf(v); }
ZC_HD float zc_fabs(float v) { return fabsf(v); }
#endif

#define ZC_QK4 64     // values per ggml NVFP4 block
#define ZC_BLK4 36    // bytes per ggml NVFP4 block
#define ZC_QK8 32     // values per Q8_0 block

// the two fields of FormhpZcArgs.a16 / FormhpZcSlotArgs.a16 (mirrored by formhp_zc.ZC_MODE_* / ZC_WFMT_* / zc_word)
#define ZC_MODE(a16) ((a16) & 0xFF)
#define ZC_WFMT(a16) (((a16) >> 8) & 0xFF)
#define ZC_WFMT_NVFP4 0        // ggml NVFP4 block: fp8 scales per 16, fp32 projection factors (the line's format)
#define ZC_WFMT_I4 1           // ggml-i4 block (INT4 sym g128): fp32 block scale, codes nibble - 8

// fp32 -> fp16 bits, round to nearest even (the F16C _cvtss_sh(x, 0) rule), finite inputs (Q8 scales are >= 0 and finite)
ZC_HD uint16_t zc_f32_to_f16(float f)
{
    const uint32_t x = zc_float_bits(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t e = (int32_t) ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (((x >> 23) & 0xFF) == 0xFF) return (uint16_t) (sign | 0x7C00u | (m ? 0x200u : 0u));
    if (e >= 31) return (uint16_t) (sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t) sign;
        m |= 0x800000u;
        const int shift = 14 - e;
        uint32_t hm = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (hm & 1u))) ++hm;
        return (uint16_t) (sign | hm);
    }
    uint32_t h = sign | ((uint32_t) e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;  // a carry into the exponent is the correct rounding
    return (uint16_t) h;
}

ZC_HD float zc_f16_to_f32(uint16_t h)
{
    const uint32_t sign = ((uint32_t) h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    if (e == 0) {
        if (m == 0) return zc_bits_float(sign);
        while (!(m & 0x400u)) { m <<= 1; --e; }
        m &= 0x3FFu;
        ++e;
        return zc_bits_float(sign | ((e + 112u) << 23) | (m << 13));
    }
    if (e == 31) return zc_bits_float(sign | 0x7F800000u | (m << 13));
    return zc_bits_float(sign | ((e + 112u) << 23) | (m << 13));
}

// UE4M3 sub-block scale at HALF value (ScaleLut): cancels the doubled E2M1 codes
ZC_HD float zc_ue4m3_half(uint8_t s)
{
    const uint32_t x = (uint32_t) s & 0x7Fu;
    if (x == 0u || x == 0x7Fu) return 0.0f;
    const uint32_t e = x >> 3, m = x & 7u;
    if (e == 0u) return zc_mul((float) m, 1.0f / 1024.0f);
    return zc_bits_float(((e + 119u) << 23) | (m << 20));
}

ZC_HD int zc_code(uint8_t nib)
{
    // kvalues_fp4 = {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12}
    const int mag = (nib & 7) < 5 ? (nib & 7) : ((nib & 7) == 5 ? 6 : ((nib & 7) == 6 ? 8 : 12));
    return (nib & 8) ? -mag : mag;
}

// value v (0..63) of a ggml block's codes
ZC_HD int zc_wval(const uint8_t* qs, int v)
{
    const int sb = v >> 4, i = v & 15;
    const uint8_t byte = qs[8 * sb + (i & 7)];
    return zc_code(i < 8 ? (uint8_t) (byte & 0x0F) : (uint8_t) (byte >> 4));
}

// Q8_0 of one 32-value block: q[32] int8, returns the fp16-rounded scale as float (what the dot multiplies with)
ZC_HD float zc_quant_block(const float* x, int8_t* q)
{
    float amax = 0.f;
    for (int j = 0; j < ZC_QK8; ++j) { const float a = zc_fabs(x[j]); amax = a > amax ? a : amax; }
    const float d = zc_div(amax, 127.f);
    const float id = d != 0.f ? zc_div(1.f, d) : 0.f;
    for (int j = 0; j < ZC_QK8; ++j) q[j] = (int8_t) (int) zc_round(zc_mul(x[j], id));
    return zc_f16_to_f32(zc_f32_to_f16(d));
}

// One NVFP4 row (nb blocks of 64) against one Q8 token (2*nb blocks: q[64*nb], dq[2*nb]): the AVX2 lane order exactly
ZC_HD float zc_row_dot(const uint8_t* row, int nb, const int8_t* q, const float* dq)
{
    float acc1[8], acc2[8];
    for (int L = 0; L < 8; ++L) acc1[L] = acc2[L] = 0.f;
    for (int ib = 0; ib < nb; ++ib) {
        const uint8_t* blk = row + (size_t) ib * ZC_BLK4;
        const uint8_t* qs = blk + 4;
        const float s0 = zc_ue4m3_half(blk[0]), s1 = zc_ue4m3_half(blk[1]), s2 = zc_ue4m3_half(blk[2]), s3 = zc_ue4m3_half(blk[3]);
        const float d0 = dq[2 * ib], d1 = dq[2 * ib + 1];
        const int8_t* y = q + (size_t) ib * ZC_QK4;
        for (int L = 0; L < 8; ++L) {
            const int ga = L < 4 ? 4 * L : 32 + 4 * (L - 4);   // acc1: sub-block 0 / 2
            const int gb = L < 4 ? 16 + 4 * L : 48 + 4 * (L - 4);   // acc2: sub-block 1 / 3
            int ia = 0, ibs = 0;
            for (int u = 0; u < 4; ++u) {
                ia += zc_wval(qs, ga + u) * (int) y[ga + u];
                ibs += zc_wval(qs, gb + u) * (int) y[gb + u];
            }
            const float da = L < 4 ? d0 : d1;
            const float sa = L < 4 ? s0 : s2, sb = L < 4 ? s1 : s3;
            acc1[L] = zc_fma(zc_mul(da, sa), (float) ia, acc1[L]);
            acc2[L] = zc_fma(zc_mul(da, sb), (float) ibs, acc2[L]);
        }
    }
    float v[8];
    for (int L = 0; L < 8; ++L) v[L] = zc_add(acc1[L], acc2[L]);
    return zc_add(zc_add(zc_add(v[0], v[4]), zc_add(v[2], v[6])), zc_add(zc_add(v[1], v[5]), zc_add(v[3], v[7])));
}

// formhp-cpuw4a16-1029 (experts W4A16 everywhere, no int8 activation): the CPU tier's W4A16 kernel
// (formhp_nvfp4_avx2.cpp rows_dot_w16), lane for lane. The activation is fp32: the door's bf16 x widened (exact) or the fp32
// SwiGLU h (never rounded, no Q8). A weight is code x scale_half -- EXACT in fp32 (<= 6 significant bits), so the order of
// that product is free; the FMA chain is not:
//   value v = 64 ib + 8 c + L, acc[L] = fma(code(v) * scale_half(v / 16), a[v], acc[L]) for ib, then c ascending;
//   result = hsum8(acc) = ((a0+a4)+(a2+a6)) + ((a1+a5)+(a3+a7)).
ZC_HD float zc_act(const float* a, size_t i) { return a[i]; }
ZC_HD float zc_act(const uint16_t* a, size_t i) { return zc_bits_float((uint32_t) a[i] << 16); }

template <typename A>
ZC_HD float zc_row_dot_a16(const uint8_t* row, int nb, const A* act)
{
    float acc[8];
    for (int L = 0; L < 8; ++L) acc[L] = 0.f;
    for (int ib = 0; ib < nb; ++ib) {
        const uint8_t* blk = row + (size_t) ib * ZC_BLK4;
        const uint8_t* qs = blk + 4;
        const float s[4] = {zc_ue4m3_half(blk[0]), zc_ue4m3_half(blk[1]), zc_ue4m3_half(blk[2]), zc_ue4m3_half(blk[3])};
        const size_t base = (size_t) ib * ZC_QK4;
#ifndef FORMHP_ZC_HOST
#pragma unroll
#endif
        for (int c = 0; c < 8; ++c) {
            const float sc = s[c >> 1];
#ifndef FORMHP_ZC_HOST
#pragma unroll
#endif
            for (int L = 0; L < 8; ++L) {
                const int v = 8 * c + L;
                acc[L] = zc_fma(zc_mul((float) zc_wval(qs, v), sc), zc_act(act, base + v), acc[L]);   // the product is exact
            }
        }
    }
    return zc_add(zc_add(zc_add(acc[0], acc[4]), zc_add(acc[2], acc[6])), zc_add(zc_add(acc[1], acc[5]), zc_add(acc[3], acc[7])));
}

// formhp-minachist-1029: the same W4A16 chain on ggml-i4 blocks (int4_expert_layouts.py): bytes 0..3 = the block's fp32 scale
// (an fp16 value widened, exact), code = nibble - 8 in the NVFP4 ggml nibble order. (nibble - 8) x scale is exact in fp32
// (<= 4 x 11 significant bits), so again only the FMA chain carries rounding, in the CPU kernel's order (rows_dot_w16<DecI4>):
//   value v = 64 ib + 8 c + L, acc[L] = fma((nib(v) - 8) * scale(ib), a[v], acc[L]) for ib, then c ascending; hsum8 as above.
ZC_HD float zc_blk_f32(const uint8_t* blk)
{
    return zc_bits_float((uint32_t) blk[0] | ((uint32_t) blk[1] << 8) | ((uint32_t) blk[2] << 16) | ((uint32_t) blk[3] << 24));
}

ZC_HD int zc_wval_i4(const uint8_t* qs, int v)
{
    const int sb = v >> 4, i = v & 15;
    const uint8_t byte = qs[8 * sb + (i & 7)];
    return (int) (i < 8 ? (byte & 0x0F) : (byte >> 4)) - 8;
}

template <typename A>
ZC_HD float zc_row_dot_a16_i4(const uint8_t* row, int nb, const A* act)
{
    float acc[8];
    for (int L = 0; L < 8; ++L) acc[L] = 0.f;
    for (int ib = 0; ib < nb; ++ib) {
        const uint8_t* blk = row + (size_t) ib * ZC_BLK4;
        const uint8_t* qs = blk + 4;
        const float sc = zc_blk_f32(blk);
        const size_t base = (size_t) ib * ZC_QK4;
#ifndef FORMHP_ZC_HOST
#pragma unroll
#endif
        for (int c = 0; c < 8; ++c) {
#ifndef FORMHP_ZC_HOST
#pragma unroll
#endif
            for (int L = 0; L < 8; ++L) {
                const int v = 8 * c + L;
                acc[L] = zc_fma(zc_mul((float) zc_wval_i4(qs, v), sc), zc_act(act, base + v), acc[L]);   // the product is exact
            }
        }
    }
    return zc_add(zc_add(zc_add(acc[0], acc[4]), zc_add(acc[2], acc[6])), zc_add(zc_add(acc[1], acc[5]), zc_add(acc[3], acc[7])));
}

// one fp32-activation row dot on the weight block format ``wfmt`` (ZC_WFMT_*) -- modes 1 and 2 both end here
template <typename A>
ZC_HD float zc_row_dot_w16(int wfmt, const uint8_t* row, int nb, const A* act)
{
    return wfmt == ZC_WFMT_I4 ? zc_row_dot_a16_i4(row, nb, act) : zc_row_dot_a16(row, nb, act);
}

ZC_HD float zc_swiglu(float g, float u) { return zc_mul(zc_div(g, zc_add(1.f, zc_exp(-g))), u); }
