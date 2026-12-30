// SPDX-License-Identifier: Apache-2.0
// formhp-exprec-1029: the expert arithmetic of the per-card / per-phase precision switch,
// written ONCE for the device (formhp_exprec_kernels.cu, the
// zero-copy assist formhp_zc_kernels.cu) and the host (formhp_exprec_sim.cpp, formhp_zc_sim.cpp: the CPU tests).
//
// Weights stay where they are: the Marlin NVFP4 layout every GPU tier holds (nvfp4_expert_layouts.MarlinExpertBlock: int32
// [K/16, 2N] codes, fp8 [K/16, N] scales through the Marlin byte trick, bf16 global scale x 2^119). Nothing is converted or copied.
//
// WHY THE MARLIN LAYOUT FEEDS THE INT8 TENSOR CORES DIRECTLY. gptq_marlin_repack places, for k-tile kt (16 k) and 64-column group
// grp, lane L's 16 bytes at int32 index kt*2N + grp*128 + 4L + j (j = 0..3); word j holds the 8 nibbles of columns
// nA = 64 grp + 16 j + L/4 and nB = nA + 8 at k = 16 kt + {2t, 2t+1, 2t+8, 2t+9} (t = L % 4), nibble order
// [(k0,nA) (k8,nA) (k0,nB) (k8,nB) (k1,nA) (k9,nA) (k1,nB) (k9,nB)] (nvfp4_marlin_inplace._weight_perm_cpu: perm1 + interleave).
// K is a reduction axis, so any permutation of it is free as long as both operands use it. With the VIRTUAL k order
// v = 4t + i <-> real k = 2t + (i & 1) + 8 (i >> 1) inside each 16-block, lane L holds virtual k 4t..4t+3 of rows nA and nB --
// exactly the A fragment of mma.m16n8k16.s8 for the 16-row tile 64 grp + 16 j (a0 = row L/4 = nA, a1 = row L/4 + 8 = nB).
// The activations are written in that virtual order by the quantisers below; they are the B operand (8 tokens per tile).
//
// ARITHMETIC (the int-dot scheme -- E2M1 x 2 as int8 by PRMT table, exact int32 per 16-block, the magic accumulator -- is the one of
// flliper.jit_kernel csrc/gemm/nvfp4_w4a8_sm86.cuh (this tree) and of Basalt's vec_dot_nvfp4_q8_1 / get_int_from_table_16
// (jesdga95/basalt, MIT, src/kernels/cuda/iq_kernels.cu:48, :495); the pdflip kernel itself is NOT used):
//   * weight E2M1 x 2 -> int8 {0, +-1, +-2, +-3, +-4, +-6, +-8, +-12} (lossless, PRMT table);
//   * one mma.m16n8k16.s32.s8.s8.s32 per 16-k block -> the exact int32 block sum S; the accumulator input is the magic
//     0x4B400000 (1.5 x 2^23) so the result bits ARE the float 1.5 x 2^23 + S (|S| < 2^22);
//   * t = fma(f, s, -1.5 x 2^23 x s) == s x S EXACTLY (s <= 8 significant bits, S <= 15 bits), acc += t in fp32;
//   * w4a8: activation Q8 per 32 values with an fp16 scale -- Basalt's q8_1 / ggml's quantize_row_q8_0 (d = amax / 127,
//     q = round_half_away(x x (1 / d)), d stored as fp16), the arithmetic of Basalt's vec_dot_nvfp4_q8_1 (iq_kernels.cu:495,
//     decision 29.10.) and of the ZC / CPU-tier Q8_0 path (formhp_zc_math.cuh zc_quant_block): the int32 sum
//     of a 16-block x (UE4M3 block scale x the activation's fp16 scale) in fp32 (one rounding), fp32 accumulation;
//     s = weight block scale x activation scale;
//   * w4a4: activation NVFP4 (Basalt quantize_kernel, the one PFFP4 runs: token scale g = amax x (1 / (6 x 448)), UE4M3
//     block scale per 16 = RN-even satfinite of bm x (1/g) x (1/6), E2M1 code = RN-even satfinite of x x (1 / (sd x g)));
//     its doubled code is an int8 in [-12, 12]; s = weight block scale x activation block scale (both E4M3: exact product);
//   * the Marlin scale byte b is the E4M3 value through half(value x 128): bits(fp32) = ((b << 7) & 0x7FFF) << 13 is that
//     half's value x 2^-112, i.e. the E4M3 value x 2^-105 (no rounding, FTZ must stay off). 2^105, the bf16 global scale
//     x 2^-119, 1/2 (w4a8) or 1/4 (w4a4, both operands doubled), the token scale are ONE factor at the very end;
//   * w4a16 (the SAME chain with 16-bit activations -- separates the chain / fusion effect from the int8 effect in the bench, the
//     Marlin call stays the w4a16 default): weight codes as bf16 (E2M1 values are exact in bf16) x bf16 activations on
//     mma.m16n8k16.f32.bf16.bf16.f32 per 16-block (the bf16 A fragment of Marlin's own lane layout: real k order), acc +=
//     C x weight block scale (one fma); x as given, h rounded to bf16 between the GEMMs (as Marlin's cache does).
//
// Fremdprojekte: arithmetic + quantiser of the pdflip kernel (this tree, Backlog #38); quantiser of Basalt (jesdga95/basalt, MIT,
// via formhp_pffp4_kernels.cu); Marlin layout facts (vLLM / IST-DASLab Marlin, Apache-2.0, via nvfp4_marlin_inplace.py); the
// fragment layouts of mma.m16n8k16.s8 from the PTX ISA.
#pragma once
#include <stddef.h>
#include <stdint.h>

#if defined(FORMHP_EXPREC_HOST) || defined(FORMHP_ZC_HOST)
#include <cmath>
#include <cstring>
#define XP_HD static inline
static inline float xp_mul(float a, float b) { return a * b; }
static inline float xp_div(float a, float b) { return a / b; }
static inline float xp_fma(float a, float b, float c) { return std::fmaf(a, b, c); }
static inline float xp_bits_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline uint32_t xp_float_bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static inline float xp_fabs(float v) { return std::fabs(v); }
static inline float xp_fmax(float a, float b) { return std::fmax(a, b); }
static inline float xp_roundf(float v) { return std::round(v); }       // half away from zero
static inline float xp_rint(float v) { return std::nearbyint(v); }     // half to even (default rounding mode)
static inline float xp_exp(float x) { return (float) std::exp((double) x); }
// __byte_perm (prmt.b32, default mode): result byte i = byte s_i of {x, y} (s_i = selector nibble i, low 3 bits; we never set bit 3)
static inline uint32_t xp_prmt(uint32_t x, uint32_t y, uint32_t s)
{
    const uint64_t xy = (uint64_t) x | ((uint64_t) y << 32);
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) r |= (uint32_t) ((xy >> (8 * ((s >> (4 * i)) & 7u))) & 0xFFu) << (8 * i);
    return r;
}
// __vneg4: per-byte two's complement negation, no carry between bytes
static inline uint32_t xp_vneg4(uint32_t x)
{
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) r |= (uint32_t) ((0x100u - ((x >> (8 * i)) & 0xFFu)) & 0xFFu) << (8 * i);
    return r;
}
#else
#define XP_HD __device__ __forceinline__
XP_HD float xp_mul(float a, float b) { return __fmul_rn(a, b); }
XP_HD float xp_div(float a, float b) { return __fdiv_rn(a, b); }
XP_HD float xp_fma(float a, float b, float c) { return __fmaf_rn(a, b, c); }
XP_HD float xp_bits_float(uint32_t u) { return __uint_as_float(u); }
XP_HD uint32_t xp_float_bits(float f) { return __float_as_uint(f); }
XP_HD float xp_fabs(float v) { return fabsf(v); }
XP_HD float xp_fmax(float a, float b) { return fmaxf(a, b); }
XP_HD float xp_roundf(float v) { return roundf(v); }
XP_HD float xp_rint(float v) { return rintf(v); }
XP_HD float xp_exp(float x) { return (float) exp((double) x); }
XP_HD uint32_t xp_prmt(uint32_t x, uint32_t y, uint32_t s) { return __byte_perm(x, y, s); }
XP_HD uint32_t xp_vneg4(uint32_t x) { return __vneg4(x); }
#endif

#define XP_W4A4 0
#define XP_W4A8 1
#define XP_W4A16 2

// fp32 magic accumulator 1.5 x 2^23 (the pdflip kernel's kMagic)
#define XP_MAGIC_BITS 0x4B400000u
#define XP_MAGIC 12582912.0f
// 2^105 (Marlin scale bits) x 2^-119 (bf16 global scale): the constant part of the final factor, = 2^-14
#define XP_SCALE_FOLD 6.103515625e-05f

// ------------------------------------------------------------------------------------------------------------- Marlin reads
// virtual k (0..15) of a 16-block -> real k
XP_HD int xp_vreal(int v) { return 2 * (v >> 2) + (v & 1) + 8 * ((v >> 1) & 1); }

// One Marlin int32 word (8 nibbles) -> the two int8 x4 A-fragment registers (doubled E2M1): pa = rows nA, pb = rows nB, bytes in
// virtual k order [k0, k1, k8, k9]. Magnitude table {0,1,2,3 | 4,6,8,12} by PRMT, the sign bit of a nibble negates its byte.
XP_HD void xp_marlin_word_to_s8(uint32_t q, uint32_t* pa, uint32_t* pb)
{
    const uint32_t T0 = 0x03020100u, T1 = 0x0C080604u;
    uint32_t v[2];
    for (int h = 0; h < 2; ++h) {
        const uint32_t n = (h ? (q >> 4) : q) & 0x0F0F0F0Fu;          // bytes = nibbles (0,2,4,6) or (1,3,5,7)
        const uint32_t l = n & 0x07070707u;
        const uint32_t sel = (l & 0x7u) | ((l >> 4) & 0x70u) | ((l >> 8) & 0x700u) | ((l >> 12) & 0x7000u);
        const uint32_t mag = xp_prmt(T0, T1, sel);
        const uint32_t m = ((n & 0x08080808u) >> 3) * 0xFFu;           // 0xFF in every negative byte
        v[h] = (mag & ~m) | (xp_vneg4(mag) & m);
    }
    // v[0] = values of nibbles 0,2,4,6 = (k0,nA) (k0,nB) (k1,nA) (k1,nB); v[1] = nibbles 1,3,5,7 = (k8,nA) (k8,nB) (k9,nA) (k9,nB)
    *pa = xp_prmt(v[0], v[1], 0x6420u);   // (k0,nA) (k1,nA) (k8,nA) (k9,nA)
    *pb = xp_prmt(v[0], v[1], 0x7531u);   // (k0,nB) (k1,nB) (k8,nB) (k9,nB)
}

// The Marlin weight scale byte as an fp32 equal to its E4M3 value x 2^-105 (exact; FTZ off)
XP_HD float xp_marlin_scale(uint8_t b) { return xp_bits_float(((((uint32_t) b) << 7) & 0x7FFFu) << 13); }

// Inside the 8 scale bytes a lane reads at offset 8g of its group's 64-byte scale row: the byte of row 16 j + g + 8 h
// (Marlin scale permutation: q = (n % 8) * 8 + n / 8, then the group-of-4 swap [0, 2, 1, 3]).
XP_HD int xp_scale_byte(int j, int h)
{
    const int r = 2 * j + h;
    const int lo = r & 3;
    return (r & 4) + (lo == 1 ? 2 : (lo == 2 ? 1 : lo));
}

// bf16 bits -> fp32
XP_HD float xp_bf16(uint16_t b) { return xp_bits_float((uint32_t) b << 16); }

// fp32 -> fp16 bits, round to nearest even (the F16C rule; zc_f32_to_f16 of formhp_zc_math.cuh), and back
XP_HD uint16_t xp_f32_to_f16(float f)
{
    const uint32_t x = xp_float_bits(f);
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
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) h;
}

XP_HD float xp_f16_to_f32(uint16_t h)
{
    const uint32_t sign = ((uint32_t) h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    if (e == 0) {
        if (m == 0) return xp_bits_float(sign);
        while (!(m & 0x400u)) { m <<= 1; --e; }
        m &= 0x3FFu;
        ++e;
        return xp_bits_float(sign | ((e + 112u) << 23) | (m << 13));
    }
    if (e == 31) return xp_bits_float(sign | 0x7F800000u | (m << 13));
    return xp_bits_float(sign | ((e + 112u) << 23) | (m << 13));
}

// fp32 -> bf16 bits, round to nearest even (finite inputs)
XP_HD uint16_t xp_f32_to_bf16(float f)
{
    uint32_t u = xp_float_bits(f);
    if ((u & 0x7F800000u) == 0x7F800000u) return (uint16_t) ((u >> 16) | ((u & 0xFFFFu) ? 0x40u : 0u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

// One Marlin int32 word -> the four bf16x2 A-fragment registers of mma.m16n8k16.bf16 (E2M1 code values, exact in bf16; real k):
// a0 = (k0,nA)(k1,nA) = nibbles 0,4; a1 = (k0,nB)(k1,nB) = 2,6; a2 = (k8,nA)(k9,nA) = 1,5; a3 = (k8,nB)(k9,nB) = 3,7.
XP_HD uint16_t xp_e2m1_bf16(uint32_t nib)
{
    // |code| 0..7 -> 0, .5, 1, 1.5, 2, 3, 4, 6 as bf16 bits; bit 3 = sign
    const uint32_t mag = nib & 7u;
    const uint32_t hi = mag == 0 ? 0x00u : (mag < 4 ? 0x3Fu : 0x40u);
    const uint32_t lo_tab = 0xC0804000u;   // byte (mag & 3) for mag >= 4: 0x00 0x40 0x80 0xC0
    const uint32_t lo_tab0 = 0xC0800000u;  // mag 0..3: 0x00 0x00 0x80 0xC0
    const uint32_t lo = ((mag < 4 ? lo_tab0 : lo_tab) >> (8 * (mag & 3))) & 0xFFu;
    return (uint16_t) (((hi | ((nib & 8u) << 4)) << 8) | lo);
}

XP_HD void xp_marlin_word_to_bf16(uint32_t q, uint32_t* a)
{
    const int pair[4][2] = {{0, 4}, {2, 6}, {1, 5}, {3, 7}};
    for (int r = 0; r < 4; ++r)
        a[r] = (uint32_t) xp_e2m1_bf16((q >> (4 * pair[r][0])) & 15u) | ((uint32_t) xp_e2m1_bf16((q >> (4 * pair[r][1])) & 15u) << 16);
}

// ------------------------------------------------------------------------------------------------------------- rounding
// fp32 -> E4M3 value, round to nearest even, satfinite (448), for x >= 0 (NaN never reaches it: amax-derived)
XP_HD float xp_e4m3_rn_sat(float x)
{
    if (!(x > 0.0f)) return 0.0f;
    if (x >= 448.0f) return 448.0f;
    const uint32_t u = xp_float_bits(x);
    const int e = (int) ((u >> 23) & 0xFF) - 127;
    if (e < -6) {                                   // subnormal E4M3: steps of 2^-9
        const float r = xp_rint(xp_mul(x, 512.0f)); // exact scaling, one RN-even rounding
        return xp_mul(r, 1.0f / 512.0f);
    }
    // keep 3 mantissa bits, RN-even on the bit pattern (a carry into the exponent is the correct rounding)
    uint32_t v = u + 0x7FFFFu + ((u >> 20) & 1u);
    v &= ~0xFFFFFu;
    const float r = xp_bits_float(v);
    return r > 448.0f ? 448.0f : r;
}

// fp32 -> DOUBLED E2M1 code value (int, -12..12), RN with ties to the even code, satfinite (|v| > 6 -> 6)
XP_HD int xp_e2m1x2_rn(float v)
{
    const float a = xp_fabs(v);
    int m;
    if (a <= 0.25f) m = 0;          // tie 0.25 -> 0 (code 0 even)
    else if (a < 0.75f) m = 1;      // tie 0.75 -> 1.0 (code 2)
    else if (a <= 1.25f) m = 2;     // tie 1.25 -> 1.0
    else if (a < 1.75f) m = 3;      // tie 1.75 -> 2.0 (code 4)
    else if (a <= 2.5f) m = 4;      // tie 2.5 -> 2.0
    else if (a < 3.5f) m = 6;       // tie 3.5 -> 4.0 (code 6)
    else if (a <= 5.0f) m = 8;      // tie 5 -> 4.0
    else m = 12;
    return v < 0.0f ? -m : m;
}

// ------------------------------------------------------------------------------------------------------------- quantisers
// The per-row steps as scalar functions (the device kernels run them warp-parallel with the same operations per value; amax is
// order-free). C % 16 == 0.

// w4a4 (Basalt / PFFP4 quantize_kernel): g = amax x (1 / 2688); per block: sd = e4m3(bm x (1/g) x (1/6)), inv = 1 / (sd x g),
// code = e2m1(x x inv). Outputs: the token scale g, the block scale sd (fp32 value) and the doubled code of every value.
XP_HD float xp_a4_token_scale(float amax) { return xp_mul(amax, 1.0f / (6.0f * 448.0f)); }
XP_HD float xp_a4_inv_g(float amax, float g) { return amax > 0.0f ? xp_div(1.0f, g) : 0.0f; }
XP_HD float xp_a4_block_scale(float bm, float inv_g) { return xp_e4m3_rn_sat(xp_mul(xp_mul(bm, inv_g), 1.0f / 6.0f)); }
XP_HD float xp_a4_block_inv(float sd, float g) { return sd > 0.0f ? xp_div(1.0f, xp_mul(sd, g)) : 0.0f; }

// w4a8 (Basalt q8_1 / ggml quantize_row_q8_0 / zc_quant_block): per 32 values d = amax / 127, id = 1 / d (0 for d = 0),
// q = round_half_away(x x id), d used as its fp16 rounding
XP_HD float xp_a8_d(float amax32) { return xp_div(amax32, 127.0f); }
XP_HD float xp_a8_id(float d) { return d != 0.0f ? xp_div(1.0f, d) : 0.0f; }
XP_HD int xp_a8_code(float x, float id) { return (int) xp_roundf(xp_mul(x, id)); }
XP_HD float xp_a8_dq(float d) { return xp_f16_to_f32(xp_f32_to_f16(d)); }

// Scalar reference of one row (host sim, the ZC fake-quant): x fp32 [C] -> q (virtual k order per 16) int8 [C], sa [C/16]
// (w4a4: the E4M3 block scale; w4a8: the fp16-rounded Q8 scale of the 32-block the 16-block lies in), *g (w4a4: the token scale;
// w4a8: 1). C % 32 == 0.
XP_HD void xp_quant_row(int mode, const float* x, int C, int8_t* q, float* sa, float* g)
{
    if (mode == XP_W4A8) {
        *g = 1.0f;
        for (int bb = 0; bb < C / 32; ++bb) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = xp_fmax(amax, xp_fabs(x[32 * bb + i]));
            const float d = xp_a8_d(amax);
            const float id = xp_a8_id(d);
            const float dq = xp_a8_dq(d);
            for (int hb = 0; hb < 2; ++hb) {
                const int b = 2 * bb + hb;
                sa[b] = dq;
                for (int v = 0; v < 16; ++v) q[16 * b + v] = (int8_t) xp_a8_code(x[16 * b + xp_vreal(v)], id);
            }
        }
        return;
    }
    float amax = 0.0f;
    for (int i = 0; i < C; ++i) amax = xp_fmax(amax, xp_fabs(x[i]));
    const float gg = xp_a4_token_scale(amax);
    const float inv_g = xp_a4_inv_g(amax, gg);
    *g = gg;
    for (int b = 0; b < C / 16; ++b) {
        float bm = 0.0f;
        for (int i = 0; i < 16; ++i) bm = xp_fmax(bm, xp_fabs(x[16 * b + i]));
        const float sd = xp_a4_block_scale(bm, inv_g);
        const float inv = xp_a4_block_inv(sd, gg);
        sa[b] = sd;
        for (int v = 0; v < 16; ++v) q[16 * b + v] = (int8_t) xp_e2m1x2_rn(xp_mul(x[16 * b + xp_vreal(v)], inv));
    }
}

// The value the quantised activation stands for (the ZC fake-quant feeds it to the fp32-activation dot): w4a4 = (code x 2 x sd) x
// (g / 2) in two exact-then-one-rounded steps: (q x sd) is exact (<= 4 + 4 bits), x (g x 0.5) rounds once; w4a8 = q x d (exact,
// 8 + 11 bits).
XP_HD float xp_dequant_value(int mode, int q, float sa, float g)
{
    if (mode == XP_W4A8) return xp_mul((float) q, sa);
    return xp_mul(xp_mul((float) q, sa), xp_mul(g, 0.5f));
}

// The w4a4 rounding of one row as VALUES in real k order (the ZC fake-quant: the zero-copy assist feeds them to its fp32-activation
// dot): the chain's quantiser, then code x sd x g / 2. In place allowed (x == out).
XP_HD void xp_fq4_row(const float* x, int C, float* out)
{
    float amax = 0.0f;
    for (int i = 0; i < C; ++i) amax = xp_fmax(amax, xp_fabs(x[i]));
    const float gg = xp_a4_token_scale(amax);
    const float inv_g = xp_a4_inv_g(amax, gg);
    for (int b = 0; b < C / 16; ++b) {
        float bm = 0.0f;
        for (int i = 0; i < 16; ++i) bm = xp_fmax(bm, xp_fabs(x[16 * b + i]));
        const float sd = xp_a4_block_scale(bm, inv_g);
        const float inv = xp_a4_block_inv(sd, gg);
        for (int i = 0; i < 16; ++i) out[16 * b + i] = xp_dequant_value(XP_W4A4, xp_e2m1x2_rn(xp_mul(x[16 * b + i], inv)), sd, gg);
    }
}

// SwiGLU of the gate/up results (fp32): h = g / (1 + exp(-g)) x u, exp in double rounded once (host and device alike)
XP_HD float xp_swiglu(float g, float u) { return xp_mul(xp_div(g, 1.0f + xp_exp(-g)), u); }
