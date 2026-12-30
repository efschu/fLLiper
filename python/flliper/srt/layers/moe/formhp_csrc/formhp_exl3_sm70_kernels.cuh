// SPDX-License-Identifier: MIT
//
// formhp_exl3_sm70_kernels.cuh -- the kernels of ExLlamaV3 a Tesla V100 (sm_70) can run, for rows times packed matrices, experts unpacked together, and hyper-connections.
//
// FROM ExLlamaV3 1.7.5 (https://github.com/turboderp-org/exllamav3), Copyright (c) 2025 Turboderp, MIT License (its text at the end of this file). Every function below is its text as it stands, cut from:
//   quant/codebook.cuh            decode_mul1_product_2 (codebook mul1)
//   quant/exl3_dq.cuh             fshift, dq_wrap_idx, dq8_aligned_1bit / _2bits / _4bits, dq8_8bits, bfe16_const, DqLaneMeta, dq_dispatch_pre (which calls the four itself here, not through dq_dispatch)
//   quant/reconstruct.cu          reconstruct_had_tile (loading, stages 3 and 4; stages 1 and 2 are ours, named there), reconstruct_had_kernel, reconstruct_had_batch_kernel
//   quant/exl3_moe.cu             exl3_moe_rows_kernel
//   hc_lanes.cuh, hc_mix.cu       hc_warp_sum_lane0, hc_xor*, hc_mix_partials_tiled_kernel, hc_mix_partials_kernel, hc_mix_finalize_kernel (without the folded norm), hc_apply_kernel (with a mixing matrix)
// Its own build stops at sm_75 (arch.cuh): the extension as a whole wants ldmatrix and the wider mma. None of these kernels does. NOT TAKEN: its matrix products (hgemm_f16acc.cu, exl3_gemm: sm_80 instructions);
// on the V100 cuBLAS multiplies (expfmt/kernel_impl/exl3_sm70.py).
#pragma once
#ifndef FORMHP_HOST_SIM
#include <cuda_fp16.h>
#endif

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace formhp_exl3_sm70 {

using half = __half;
using half2 = __half2;
struct half4 { half2 x, y; };

union half2_uint32
{
    uint32_t as_uint32;
    half2 as_half2;
    __device__ half2_uint32(uint32_t val) : as_uint32(val) {}
};

struct FragB
{
    half2 elems[2];
    __device__ half2& operator[](int i) { return elems[i]; }
};

#ifdef FORMHP_HOST_SIM                                          // (ptx_portable.cuh: exl3_shf_r_wrap, exl3_bfe_u32_16)
#define FSHF_IMM(dst, lo, hi, imm) (dst) = (uint32_t) ((((uint64_t) (hi) << 32) | (uint64_t) (lo)) >> ((imm) & 31))
#define BFE16_IMM(dst, src, imm) (dst) = ((src) >> (imm)) & 0xffffu
#else
#define FSHF_IMM(dst, lo, hi, imm) asm("shf.r.wrap.b32 %0, %1, %2, " #imm ";" : "=r"(dst) : "r"(lo), "r"(hi))
#define BFE16_IMM(dst, src, imm) asm("bfe.u32 %0, %1, " #imm ", 16;" : "=r"(dst) : "r"(src))
#endif
#ifdef FORMHP_HOST_SIM
#define BFE16_AT(dst, src, pos) BFE16_IMM(dst, src, pos)
#else
#define BFE16_AT(dst, src, pos) asm("bfe.u32 %0, %1, %2, 16;" : "=r"(dst) : "r"(src), "n"(pos))
#endif

// ---- the codebook and the bit windows
// Decode two mul1 (cb 2) codebook entries from precomputed products x0 = idx0 * 0x83DCD12D,
// x1 = idx1 * 0x83DCD12D
__device__ inline half2 decode_mul1_product_2(uint32_t x0, uint32_t x1)
{
    const uint32_t acc = 0x6400u;  // 0x6400 -> 1024.0 ..  0x67FF -> 2047.0
    uint32_t sum0 = __dp4a(x0, 0x01010101u, acc);
    uint32_t sum1 = __dp4a(x1, 0x01010101u, acc);
    half2_uint32 h01(__byte_perm(sum0, sum1, 0x5410u));
    half2_uint32 k_inv_h2(0x1eee1eeeu);
    half2_uint32 k_bias_h2(0xc931c931u);
    return __hfma2(h01.as_half2, k_inv_h2.as_half2, k_bias_h2.as_half2);
}

template <int cb>
__device__ inline half2 decode_3inst_2(uint32_t x0, uint32_t x1)
{
    static_assert(cb == 2, "the codebook mul1");
    x0 *= 0x83DCD12Du;
    x1 *= 0x83DCD12Du;
    return decode_mul1_product_2(x0, x1);
}

__device__ __forceinline__ uint32_t fshift(const uint32_t b, const uint32_t a, int shift)
{
     uint64_t merged = ((uint64_t)a << 32) | (uint64_t) b;
     return (uint32_t)(merged >> shift);

    // Conditional funnel shift is somehow no longer faster
    // if (shift < 32) return __funnelshift_r(b, a, shift);
    // return a >> (shift - 32);
}

template <int words>
__device__ __forceinline__ int dq_wrap_idx(int i)
{
    return i >= words ? i - words : i;
}

template <int cb>
__device__ __forceinline__ void dq8_aligned_4bits(const uint32_t* ptr, int t_offset, FragB& frag0, FragB& frag1)
{
    uint32_t i0, i1, a, b, s, w0, w1, w2, w3, w4, w5, w6, w7;
    i1 = t_offset >> 3;
    i0 = (i1 + 31) & 31;
    a = ptr[i0];
    b = ptr[i1];
    FSHF_IMM(s, b, a, 20);
    w7 = b & 0xffff;
    BFE16_IMM(w6, b, 4);
    BFE16_IMM(w5, b, 8);
    BFE16_IMM(w4, b, 12);
    BFE16_IMM(w3, b, 16);
    w2 = s & 0xffff;
    BFE16_IMM(w1, s, 4);
    BFE16_IMM(w0, s, 8);
    frag0[0] = decode_3inst_2<cb>(w0, w1);
    frag0[1] = decode_3inst_2<cb>(w2, w3);
    frag1[0] = decode_3inst_2<cb>(w4, w5);
    frag1[1] = decode_3inst_2<cb>(w6, w7);
}

template <int cb>
__device__ __forceinline__ void dq8_aligned_2bits(const uint32_t* ptr, int t_offset, FragB& frag0, FragB& frag1)
{
    uint32_t i0, i1, a, b, w0, w1, w2, w3, w4, w5, w6, w7;
    i1 = t_offset >> 4;
    i0 = (i1 + 15) & 15;
    a = ptr[i0];
    b = ptr[i1];
    b = __funnelshift_r(b, a, ((~t_offset) & 8) << 1);
    w7 = b & 0xffff;
    BFE16_IMM(w6, b, 2);
    BFE16_IMM(w5, b, 4);
    BFE16_IMM(w4, b, 6);
    BFE16_IMM(w3, b, 8);
    BFE16_IMM(w2, b, 10);
    BFE16_IMM(w1, b, 12);
    BFE16_IMM(w0, b, 14);
    frag0[0] = decode_3inst_2<cb>(w0, w1);
    frag0[1] = decode_3inst_2<cb>(w2, w3);
    frag1[0] = decode_3inst_2<cb>(w4, w5);
    frag1[1] = decode_3inst_2<cb>(w6, w7);
}

template <int cb>
__device__ __forceinline__ void dq8_aligned_1bit(const uint32_t* ptr, int t_offset, FragB& frag0, FragB& frag1)
{
    uint32_t i0, i1, a, b, w0, w1, w2, w3, w4, w5, w6, w7;
    i1 = t_offset >> 5;
    i0 = (i1 + 7) & 7;
    a = ptr[i0];
    b = ptr[i1];
    b = __funnelshift_r(b, a, (~t_offset) & 24);
    w7 = b & 0xffff;
    BFE16_IMM(w6, b, 1);
    BFE16_IMM(w5, b, 2);
    BFE16_IMM(w4, b, 3);
    BFE16_IMM(w3, b, 4);
    BFE16_IMM(w2, b, 5);
    BFE16_IMM(w1, b, 6);
    BFE16_IMM(w0, b, 7);
    frag0[0] = decode_3inst_2<cb>(w0, w1);
    frag0[1] = decode_3inst_2<cb>(w2, w3);
    frag1[0] = decode_3inst_2<cb>(w4, w5);
    frag1[1] = decode_3inst_2<cb>(w6, w7);
}

// Half-integer bitrate KA + 0.5 (mul1 codebook): positions alternate KA and KA + 1 bits (odd positions carry the
// extra bit), so 8 consecutive positions starting at an even index take 8 * KA + 4 bits and a lane's window
// ends are fixed. Two groups of four windows, each spanning 18 + 3 * KA <= 27 bits = at most two 32-bit words:
// one funnel shift per group, the other three windows derived by shifting the 32-bit result
template <int POS>
__device__ __forceinline__ uint32_t bfe16_const(uint32_t src)
{
    if constexpr (POS == 0) return src & 0xffffu;
    else if constexpr (POS == 16) return src >> 16;
    else if constexpr (POS == 8) return __byte_perm(src, 0u, 0x7721u);
    else
    {
        uint32_t dst;
        BFE16_AT(dst, src, POS);
        return dst;
    }
}

// 8 bpw (64 uint32/tile): 8 consecutive 16-bit windows span 72 bits across 3 consecutive words, byte-aligned.
template <int cb>
__device__ __forceinline__ void dq8_8bits(const uint32_t* ptr, int t_offset, FragB& frag0, FragB& frag1)
{
    const int lane = t_offset >> 3;
    const uint32_t u0 = ptr[(2 * lane + 63) & 63];
    const uint32_t u1 = ptr[(2 * lane) & 63];
    const uint32_t u2 = ptr[(2 * lane + 1) & 63];
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    w7 = u2 & 0xffffu;
    BFE16_IMM(w6, u2, 8);
    BFE16_IMM(w5, u2, 16);
    FSHF_IMM(w4, u2, u1, 24);
    w4 &= 0xffffu;
    w3 = u1 & 0xffffu;
    BFE16_IMM(w2, u1, 8);
    BFE16_IMM(w1, u1, 16);
    FSHF_IMM(w0, u1, u0, 24);
    w0 &= 0xffffu;
    frag0[0] = decode_3inst_2<cb>(w0, w1);
    frag0[1] = decode_3inst_2<cb>(w2, w3);
    frag1[0] = decode_3inst_2<cb>(w4, w5);
    frag1[1] = decode_3inst_2<cb>(w6, w7);
}

// Compact packed lane-constant extraction metadata (1 reg) for hot loops calling
// dq_dispatch repeatedly with idx = lane_id << 3 (exl3_gemm_inner, reconstruct_had_tile,
// exl3_moe_coop_kernel). Hoists expensive non-pow2 wrap/index/shift math (K = 3, 5, 6, 7
// and half-integer rates) while keeping K = 1, 2, 4, 8 zero-overhead (trivial bitwise ops).
template <int bits, bool half_k = false>
struct DqLaneMeta
{
    uint32_t p0;

    __device__ __forceinline__ DqLaneMeta(int lane_id)
    {
        const int t_offset = lane_id << 3;
        p0 = (uint32_t) lane_id;
        if constexpr (half_k)
        {
            constexpr int bits2 = 2 * bits + 1;
            constexpr int words = 4 * bits2;
            constexpr int gspan = 18 + 3 * bits;
            const int e7 = ((t_offset >> 1) + 4) * bits2 + 128 * bits2;
            const int e3 = e7 - 2 * bits2;
            uint32_t lo7 = (uint32_t) dq_wrap_idx<words>((e7 - gspan) >> 5);
            uint32_t hi7 = (uint32_t) dq_wrap_idx<words>((e7 - 1) >> 5);
            uint32_t s7  = (uint32_t) ((-e7) & 31);
            uint32_t lo3 = (uint32_t) dq_wrap_idx<words>((e3 - gspan) >> 5);
            uint32_t hi3 = (uint32_t) dq_wrap_idx<words>((e3 - 1) >> 5);
            uint32_t s3  = (uint32_t) ((-e3) & 31);
            p0 = lo7 | (hi7 << 5) | (s7 << 10) | (lo3 << 15) | (hi3 << 20) | (s3 << 25);
        }
        else if constexpr (bits == 3)
        {
            const int b1 = (t_offset + 257) * 3;
            const int b0 = b1 - 16;
            const int b2 = b1 + 21;
            uint32_t i0 = (uint32_t) dq_wrap_idx<24>(b0 >> 5);
            uint32_t i1 = (uint32_t) dq_wrap_idx<24>((b2 - 1) >> 5);
            uint32_t s0 = (uint32_t) ((-b2) & 31);
            p0 = i0 | (i1 << 5) | (s0 << 10);
        }
        else if constexpr (bits == 5)
        {
            const uint32_t idx2 = (uint32_t) (((40 * lane_id + 1319) >> 5) - 40);
            const uint32_t idx1 = idx2 - 1u;
            const uint32_t idx0 = idx1 ? idx1 - 1u : 39u;
            const uint32_t sh   = (uint32_t) ((24 - (lane_id << 3)) & 31);
            p0 = idx0 | (idx1 << 6) | (idx2 << 12) | (sh << 18);
        }
        else if constexpr (bits == 6)
        {
            const uint32_t idx2 = (uint32_t) (((48 * lane_id + 1583) >> 5) - 48);
            const uint32_t idx1 = idx2 - 1u;
            const uint32_t idx0 = idx1 ? idx1 - 1u : 47u;
            const uint32_t sh   = (lane_id & 1) ? 0u : 16u;
            p0 = idx0 | (idx1 << 6) | (idx2 << 12) | (sh << 18);
        }
        else if constexpr (bits == 7)
        {
            const int i0 = (56 * lane_id + 1783) >> 5;
            uint32_t idx0 = (uint32_t) (i0 >= 56 ? i0 - 56 : i0);
            uint32_t idx1 = idx0 == 55u ? 0u : idx0 + 1u;
            uint32_t idx2 = idx1 == 55u ? 0u : idx1 + 1u;
            uint32_t sh   = (uint32_t) (((lane_id + 1) & 3) << 3);
            p0 = idx0 | (idx1 << 6) | (idx2 << 12) | (sh << 18);
        }
    }
};

template <int bits, int cb, bool half_k = false>
__device__ __forceinline__ void dq_dispatch_pre
(
    const uint32_t* ptr,
    const DqLaneMeta<bits, half_k>& m,
    FragB& frag0,
    FragB& frag1
)
{
    if constexpr (!half_k && (bits == 1 || bits == 2 || bits == 4 || bits == 8))
    {
        const int idx = (int) m.p0 << 3;
        if constexpr (bits == 1) dq8_aligned_1bit<cb>(ptr, idx, frag0, frag1);
        else if constexpr (bits == 2) dq8_aligned_2bits<cb>(ptr, idx, frag0, frag1);
        else if constexpr (bits == 4) dq8_aligned_4bits<cb>(ptr, idx, frag0, frag1);
        else dq8_8bits<cb>(ptr, idx, frag0, frag1);
        return;
    }

    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    if constexpr (half_k)
    {
        const uint32_t lo7 = m.p0 & 31u;
        const uint32_t hi7 = (m.p0 >> 5) & 31u;
        const uint32_t s7  = (m.p0 >> 10) & 31u;
        const uint32_t lo3 = (m.p0 >> 15) & 31u;
        const uint32_t hi3 = (m.p0 >> 20) & 31u;
        const uint32_t s3  = (m.p0 >> 25) & 31u;
        uint32_t t7 = __funnelshift_r(ptr[hi7], ptr[lo7], s7);
        w7 = t7 & 0xffffu;
        w6 = bfe16_const<bits + 1>(t7);
        w5 = bfe16_const<2 * bits + 1>(t7);
        w4 = bfe16_const<3 * bits + 2>(t7);
        uint32_t t3 = __funnelshift_r(ptr[hi3], ptr[lo3], s3);
        w3 = t3 & 0xffffu;
        w2 = bfe16_const<bits + 1>(t3);
        w1 = bfe16_const<2 * bits + 1>(t3);
        w0 = bfe16_const<3 * bits + 2>(t3);
    }
    else if constexpr (bits == 3)
    {
        const uint32_t a = ptr[m.p0 & 31u];
        const uint32_t b = ptr[(m.p0 >> 5) & 31u];
        const int s0 = (int) ((m.p0 >> 10) & 31u);
        uint32_t t7 = __funnelshift_r(b, a, s0);
        w7 = t7 & 0xffffu;
        w6 = (t7 >> 3) & 0xffffu;
        w5 = (t7 >> 6) & 0xffffu;
        w4 = (t7 >> 9) & 0xffffu;
        uint32_t t3 = fshift(b, a, s0 + 12);
        w3 = t3 & 0xffffu;
        w2 = (t3 >> 3) & 0xffffu;
        w1 = (t3 >> 6) & 0xffffu;
        w0 = (t3 >> 9) & 0xffffu;
    }
    else if constexpr (bits == 5)
    {
        const uint32_t u0 = ptr[m.p0 & 63u];
        const uint32_t u1 = ptr[(m.p0 >> 6) & 63u];
        const uint32_t u2 = ptr[(m.p0 >> 12) & 63u];
        const int sh = (int) ((m.p0 >> 18) & 31u);
        const uint32_t lo  = __funnelshift_r(u2, u1, sh);
        const uint32_t mid = __funnelshift_r(u1, u0, sh);
        uint32_t m0;
        FSHF_IMM(m0, lo, mid, 20);
        w7 = lo & 0xffffu;
        BFE16_IMM(w6, lo, 5);
        BFE16_IMM(w5, lo, 10);
        BFE16_IMM(w4, lo, 15);
        w3 = m0 & 0xffffu;
        BFE16_IMM(w2, m0, 5);
        BFE16_IMM(w1, m0, 10);
        BFE16_IMM(w0, m0, 15);
    }
    else if constexpr (bits == 6)
    {
        const uint32_t u0 = ptr[m.p0 & 63u];
        const uint32_t u1 = ptr[(m.p0 >> 6) & 63u];
        const uint32_t u2 = ptr[(m.p0 >> 12) & 63u];
        const int sh = (int) ((m.p0 >> 18) & 31u);
        const uint32_t lo  = __funnelshift_r(u2, u1, sh);
        const uint32_t mid = __funnelshift_r(u1, u0, sh);
        uint32_t m0;
        FSHF_IMM(m0, lo, mid, 18);
        w7 = lo & 0xffffu;
        BFE16_IMM(w6, lo, 6);
        BFE16_IMM(w5, lo, 12);
        w4 = m0 & 0xffffu;
        BFE16_IMM(w3, m0, 6);
        BFE16_IMM(w2, m0, 12);
        BFE16_IMM(w1, mid, 4);
        BFE16_IMM(w0, mid, 10);
    }
    else  // bits == 7
    {
        const uint32_t u0 = ptr[m.p0 & 63u];
        const uint32_t u1 = ptr[(m.p0 >> 6) & 63u];
        const uint32_t u2 = ptr[(m.p0 >> 12) & 63u];
        const int sh = (int) ((m.p0 >> 18) & 31u);
        const uint32_t lo  = __funnelshift_r(u2, u1, sh);
        const uint32_t mid = __funnelshift_r(u1, u0, sh);
        const uint32_t hi  = u0 >> sh;
        uint32_t m0;
        FSHF_IMM(m0, lo, mid, 21);
        w7 = lo & 0xffffu;
        BFE16_IMM(w6, lo, 7); BFE16_IMM(w5, lo, 14);
        w4 = m0 & 0xffffu;
        BFE16_IMM(w3, m0, 7); BFE16_IMM(w2, m0, 14);
        BFE16_IMM(w1, mid, 10);
        FSHF_IMM(w0, mid, hi, 17);
        w0 &= 0xffffu;
    }

    frag0[0] = decode_3inst_2<cb>(w0, w1);
    frag0[1] = decode_3inst_2<cb>(w2, w3);
    frag1[0] = decode_3inst_2<cb>(w4, w5);
    frag1[1] = decode_3inst_2<cb>(w6, w7);
}

// ---- unpacking with both transforms and the signs folded in
#define RH_THREADS 256

template <int K, int cb, bool HALF = false>
__device__ __forceinline__
void reconstruct_had_tile
(
    half* __restrict__ g_unpacked,
    const uint16_t* __restrict__ g_packed,
    const half* __restrict__ suh,
    const half* __restrict__ svh,
    int packed_blocks_n,
    int packed_n_offset
)
{
    constexpr int packed_size = 16 * K + (HALF ? 8 : 0);

    int t = threadIdx.x;
    int lane_id = t & 31;
    int warp_id = t >> 5;
    int kb = blockIdx.y;
    int nb = blockIdx.x;
    int n = nb * 8;
    int row_len = gridDim.x * 128;

    union SharedBuf
    {
        uint32_t packed[8][8][packed_size / 2];
        uint4 tile_u4[128 * 16];
    };
    __shared__ SharedBuf smem;

    constexpr unsigned j_int4 = packed_size / 8;
    for (unsigned u = (unsigned) t; u < 64u * j_int4; u += RH_THREADS)
    {
        unsigned j = u / (8u * j_int4);
        unsigned r = u % (8u * j_int4);
        const uint16_t* gp = g_packed +
            ((size_t) ((kb * 8 + (int) j) * packed_blocks_n + packed_n_offset + n)) * packed_size;
        ((int4*) smem.packed[j])[r] = ((const int4*) gp)[r];
    }
    __syncthreads();

    const DqLaneMeta<K, HALF> dq_meta(lane_id);
    const int wn = warp_id;

    // OURS (stages 1 and 2, which sm_80 has in four mma.m16n8k16): the 16 x 16 transform of a packed tile from both sides, where the decoded values lie. Lane 4 c + u has of the columns c and c + 8 the rows
    // 2 u, 2 u + 1, 2 u + 8, 2 u + 9: the rows' and the columns' bit 3 stand in the registers, the others go over the lanes, sums and differences in fp16 (a code is at most 3.5, 11 of the 14 bits' sums: 7 100).
    const half2 pm = __floats2half2_rn(1.0f, -1.0f);
    half2 sgn[5];
    #pragma unroll
    for (int o = 0; o < 5; ++o) sgn[o] = __float2half2_rn((lane_id >> o) & 1 ? -1.0f : 1.0f);

    half2 reg[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        FragB frag[2];
        dq_dispatch_pre<K, cb, HALF>(smem.packed[j][wn], dq_meta, frag[0], frag[1]);

        const half2 s0 = __hadd2(frag[0][0], frag[0][1]), d0 = __hsub2(frag[0][0], frag[0][1]);
        const half2 s1 = __hadd2(frag[1][0], frag[1][1]), d1 = __hsub2(frag[1][0], frag[1][1]);
        half2 v[4] = {__hadd2(s0, s1), __hadd2(d0, d1), __hsub2(s0, s1), __hsub2(d0, d1)};         // [k]: row + 8 (k & 1), column + 8 (k >> 1)
        #pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            // the lanes of the columns c and c ^ 1 change halves: a pair is now two neighbouring columns of one row, and the lanes' bit 2 the row's bit 0
            const half2 p = __shfl_xor_sync(0xffffffffu, v[k], 4);
            half2 x = (lane_id & 4) ? __highs2half2(p, v[k]) : __lows2half2(v[k], p);
            x = __hfma2(__highs2half2(x, x), pm, __lows2half2(x, x));
            #pragma unroll
            for (int o = 0; o < 5; ++o) x = __hfma2(x, sgn[o], __shfl_xor_sync(0xffffffffu, x, 1 << o));
            reg[j][k] = x;
        }
    }
    __syncthreads();

    // Stage 3: in-register Sylvester H_8 / 64 across j = 0..7, store swizzled to smem.tile_u4
    const int group = ((lane_id >> 2) & 1) | ((lane_id & 3) << 1);
    const int tid = lane_id >> 3;
    const half2 scale2 = __float2half2_rn(0.015625f);
    half2* stile_h2 = reinterpret_cast<half2*>(smem.tile_u4);

    #pragma unroll
    for (int k = 0; k < 4; ++k)
    {
        half2 t0 = __hadd2(reg[0][k], reg[1][k]), t1 = __hsub2(reg[0][k], reg[1][k]);
        half2 t2 = __hadd2(reg[2][k], reg[3][k]), t3 = __hsub2(reg[2][k], reg[3][k]);
        half2 t4 = __hadd2(reg[4][k], reg[5][k]), t5 = __hsub2(reg[4][k], reg[5][k]);
        half2 t6 = __hadd2(reg[6][k], reg[7][k]), t7 = __hsub2(reg[6][k], reg[7][k]);

        half2 u0 = __hadd2(t0, t2), u2 = __hsub2(t0, t2);
        half2 u1 = __hadd2(t1, t3), u3 = __hsub2(t1, t3);
        half2 u4 = __hadd2(t4, t6), u6 = __hsub2(t4, t6);
        half2 u5 = __hadd2(t5, t7), u7 = __hsub2(t5, t7);

        const int q_swz = (wn * 2 + (k >> 1)) ^ group;
        const int col_h2 = q_swz * 4 + tid;
        const int r_base = ((k & 1) << 3) + group;

        stile_h2[(0 * 16 + r_base) * 64 + col_h2] = __hmul2(__hadd2(u0, u4), scale2);
        stile_h2[(4 * 16 + r_base) * 64 + col_h2] = __hmul2(__hsub2(u0, u4), scale2);
        stile_h2[(1 * 16 + r_base) * 64 + col_h2] = __hmul2(__hadd2(u1, u5), scale2);
        stile_h2[(5 * 16 + r_base) * 64 + col_h2] = __hmul2(__hsub2(u1, u5), scale2);
        stile_h2[(2 * 16 + r_base) * 64 + col_h2] = __hmul2(__hadd2(u2, u6), scale2);
        stile_h2[(6 * 16 + r_base) * 64 + col_h2] = __hmul2(__hsub2(u2, u6), scale2);
        stile_h2[(3 * 16 + r_base) * 64 + col_h2] = __hmul2(__hadd2(u3, u7), scale2);
        stile_h2[(7 * 16 + r_base) * 64 + col_h2] = __hmul2(__hsub2(u3, u7), scale2);
    }
    __syncthreads();

    // Stage 4: Sylvester H_8 / 2 across wn = q >> 1 (3 HFMA2 warp shuffles) + suh/svh + 16B coalesced store
    const int row_half = lane_id >> 4;
    const int q = lane_id & 15;
    const half2 sgn2 = (lane_id & 2) ? __float2half2_rn(-1.0f) : __float2half2_rn(1.0f);
    const half2 sgn4 = (lane_id & 4) ? __float2half2_rn(-1.0f) : __float2half2_rn(1.0f);
    const half2 sgn8 = (lane_id & 8) ? __float2half2_rn(-1.0f) : __float2half2_rn(1.0f);
    const half2 half2_val = __float2half2_rn(0.5f);
    const uint4 sv_u4 = ((const uint4*) (svh + nb * 128))[q];
    const half2 sv0 = *reinterpret_cast<const half2*>(&sv_u4.x);
    const half2 sv1 = *reinterpret_cast<const half2*>(&sv_u4.y);
    const half2 sv2 = *reinterpret_cast<const half2*>(&sv_u4.z);
    const half2 sv3 = *reinterpret_cast<const half2*>(&sv_u4.w);

    #pragma unroll
    for (int rr = 0; rr < 8; ++rr)
    {
        const int R = warp_id * 16 + rr * 2 + row_half;
        const uint4 raw = smem.tile_u4[R * 16 + (q ^ (R & 7))];
        half2 h0 = *reinterpret_cast<const half2*>(&raw.x);
        half2 h1 = *reinterpret_cast<const half2*>(&raw.y);
        half2 h2 = *reinterpret_cast<const half2*>(&raw.z);
        half2 h3 = *reinterpret_cast<const half2*>(&raw.w);

        h0 = __hfma2(h0, sgn2, __shfl_xor_sync(0xffffffffu, h0, 2));
        h1 = __hfma2(h1, sgn2, __shfl_xor_sync(0xffffffffu, h1, 2));
        h2 = __hfma2(h2, sgn2, __shfl_xor_sync(0xffffffffu, h2, 2));
        h3 = __hfma2(h3, sgn2, __shfl_xor_sync(0xffffffffu, h3, 2));

        h0 = __hfma2(h0, sgn4, __shfl_xor_sync(0xffffffffu, h0, 4));
        h1 = __hfma2(h1, sgn4, __shfl_xor_sync(0xffffffffu, h1, 4));
        h2 = __hfma2(h2, sgn4, __shfl_xor_sync(0xffffffffu, h2, 4));
        h3 = __hfma2(h3, sgn4, __shfl_xor_sync(0xffffffffu, h3, 4));

        h0 = __hfma2(h0, sgn8, __shfl_xor_sync(0xffffffffu, h0, 8));
        h1 = __hfma2(h1, sgn8, __shfl_xor_sync(0xffffffffu, h1, 8));
        h2 = __hfma2(h2, sgn8, __shfl_xor_sync(0xffffffffu, h2, 8));
        h3 = __hfma2(h3, sgn8, __shfl_xor_sync(0xffffffffu, h3, 8));

        const half2 su2 = __hmul2(__half2half2(suh[kb * 128 + R]), half2_val);
        const half2 o0 = __hmul2(__hmul2(h0, su2), sv0);
        const half2 o1 = __hmul2(__hmul2(h1, su2), sv1);
        const half2 o2 = __hmul2(__hmul2(h2, su2), sv2);
        const half2 o3 = __hmul2(__hmul2(h3, su2), sv3);
        uint4 out;
        out.x = *reinterpret_cast<const uint32_t*>(&o0);
        out.y = *reinterpret_cast<const uint32_t*>(&o1);
        out.z = *reinterpret_cast<const uint32_t*>(&o2);
        out.w = *reinterpret_cast<const uint32_t*>(&o3);
        ((uint4*) (g_unpacked + (size_t) (kb * 128 + R) * row_len + nb * 128))[q] = out;
    }
}

template <int K, int cb, bool HALF = false>
__global__ __launch_bounds__(RH_THREADS)
void reconstruct_had_kernel
(
    half* __restrict__ g_unpacked,
    const uint16_t* __restrict__ g_packed,
    const half* __restrict__ suh,
    const half* __restrict__ svh,
    int packed_blocks_n,
    int packed_n_offset
)
{
    reconstruct_had_tile<K, cb, HALF>(g_unpacked, g_packed, suh, svh, packed_blocks_n, packed_n_offset);
}

// Batched variant: blockIdx.z selects the matrix from per-matrix pointer tables, the outputs
// are consecutive [k, n] slabs out_stride halfs apart. Whole matrices only (no n slicing).
template <int K, int cb, bool HALF = false>
__global__ __launch_bounds__(RH_THREADS)
void reconstruct_had_batch_kernel
(
    half* __restrict__ g_unpacked,
    const uint16_t* const* __restrict__ packed_ptrs,
    const half* const* __restrict__ suh_ptrs,
    const half* const* __restrict__ svh_ptrs,
    int packed_blocks_n,
    size_t out_stride
)
{
    int b = blockIdx.z;
    reconstruct_had_tile<K, cb, HALF>
    (
        g_unpacked + (size_t) b * out_stride,
        packed_ptrs[b],
        suh_ptrs[b],
        svh_ptrs[b],
        packed_blocks_n,
        0
    );
}

// ---- the rows of the experts of a group, back to back
#define MOE_ROWS_THREADS 128

template <bool VEC>
__global__ __launch_bounds__(MOE_ROWS_THREADS)
void exl3_moe_rows_kernel
(
    const half* __restrict__ x,
    const int64_t* __restrict__ token_sorted,
    const int64_t* __restrict__ seg_start,
    const int64_t* __restrict__ seg_count,
    half* __restrict__ out,
    const int segs,
    const int dim
)
{
    __shared__ int64_t src_row;
    if (threadIdx.x == 0)
    {
        int64_t r = blockIdx.x;
        int b = 0;
        for (; b < segs - 1 && r >= seg_count[b]; ++b) r -= seg_count[b];
        src_row = token_sorted[seg_start[b] + r];
    }
    __syncthreads();
    const half* s = x + src_row * dim;
    half* o = out + (int64_t) blockIdx.x * dim;
    if constexpr (VEC)
    {
        const uint4* s4 = (const uint4*) s;
        uint4* o4 = (uint4*) o;
        for (int v = threadIdx.x; v < dim / 8; v += MOE_ROWS_THREADS) o4[v] = s4[v];
    }
    else
        for (int d = threadIdx.x; d < dim; d += MOE_ROWS_THREADS) o[d] = s[d];
}

// ---- hyper-connections
#define NUM_THREADS 256
#define NUM_THREADS_A 64
#define HC_TILED_BM 8

__device__ __forceinline__ float sigmoidf_(float x)
{
    return 1.0f / (1.0f + __expf(-x));
}

// The __shfl_down tree (offsets 16, 8, 4, 2, 1); lane 0 ends with the sum
__device__ __forceinline__ float hc_warp_sum_lane0(float v)
{
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, offset);
    return v;
}

template <int O>
__device__ __forceinline__ float hc_xor(float v, unsigned mask = 0xffffffffu)
{
    return __shfl_xor_sync(mask, v, O);
}


// Butterfly trees over lane offsets O, 2O, ... below END (the unrolled loops of the sinkhorn: row sums over
// offsets 1 .. H / 2, column sums over H .. H * H / 2)
template <int O, int END>
__device__ __forceinline__ float hc_xor_sum(float v, unsigned mask)
{
    if constexpr (O < END)
    {
        v += hc_xor<O>(v, mask);
        return hc_xor_sum<O * 2, END>(v, mask);
    }
    else return v;
}

template <int O, int END>
__device__ __forceinline__ float hc_xor_max(float v, unsigned mask)
{
    if constexpr (O < END)
    {
        v = fmaxf(v, hc_xor<O>(v, mask));
        return hc_xor_max<O * 2, END>(v, mask);
    }
    else return v;
}
template <int H, int M_, typename FN_T>
__global__ __launch_bounds__(NUM_THREADS_A)
void hc_mix_partials_kernel
(
    const float* __restrict__ streams,   // (R, H * D)
    const FN_T* __restrict__ fn,         // (M, H * D) float, or half (opt-in, halves traffic)
    float* __restrict__ partials,        // (R, chunksA, M + 1)
    const int row_len,
    const int chunk_cols                 // multiple of 4 * NUM_THREADS_A
)
{
    constexpr int M = M_;
    const int r = blockIdx.y;
    const int c0 = blockIdx.x * chunk_cols;
    const int c1 = min(c0 + chunk_cols, row_len);

    const float4* s4 = (const float4*) (streams + (size_t) r * row_len);
    const int row_len4 = row_len / 4;

    float acc[M + 1];
    #pragma unroll
    for (int k = 0; k <= M; ++k) acc[k] = 0.0f;

    for (int c = c0 / 4 + threadIdx.x; c < c1 / 4; c += NUM_THREADS_A)
    {
        float4 s = s4[c];
        acc[M] = fmaf(s.x, s.x, acc[M]);
        acc[M] = fmaf(s.y, s.y, acc[M]);
        acc[M] = fmaf(s.z, s.z, acc[M]);
        acc[M] = fmaf(s.w, s.w, acc[M]);
        #pragma unroll
        for (int j = 0; j < M; ++j)
        {
            float4 w;
            if constexpr (std::is_same_v<FN_T, half>)
            {
                // Single vectorized 8-byte load (two half2 loads would double the LDGs)
                int2 pk = ((const int2*) fn)[(size_t) j * row_len4 + c];
                float2 lo = __half22float2(*(const half2*) &pk.x);
                float2 hi = __half22float2(*(const half2*) &pk.y);
                w = make_float4(lo.x, lo.y, hi.x, hi.y);
            }
            else
                w = ((const float4*) fn)[(size_t) j * row_len4 + c];
            float d = fmaf(s.x, w.x, fmaf(s.y, w.y, fmaf(s.z, w.z, s.w * w.w)));
            acc[j] += d;
        }
    }

    // Block reduce M + 1 lanes' accumulators
    __shared__ float red[NUM_THREADS_A / 32][M + 1];
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    #pragma unroll
    for (int k = 0; k <= M; ++k)
    {
        float v = hc_warp_sum_lane0(acc[k]);
        if (lane == 0) red[warp][k] = v;
    }
    __syncthreads();

    if (warp == 0)
    {
        float* out = partials + ((size_t) r * gridDim.x + blockIdx.x) * (M + 1);
        for (int k = lane; k <= M; k += 32)
        {
            float v = 0.0f;
            #pragma unroll
            for (int w = 0; w < NUM_THREADS_A / 32; ++w)
                v += red[w][k];
            out[k] = v;
        }
    }
}

template <int H, int M_, typename FN_T>
__global__ __launch_bounds__(M_ == 4 ? 128 : 256)
void hc_mix_partials_tiled_kernel
(
    const float* __restrict__ streams,   // (R, H * D)
    const FN_T* __restrict__ fn,         // (M, H * D) float or half
    float* __restrict__ partials,        // (R, chunksA, M + 1)
    const int R,
    const int row_len,
    const int chunk_cols
)
{
    constexpr int M = M_;
    constexpr int NW = (M == 4) ? 4 : 8;
    constexpr int JW = M / NW;
    constexpr int NT = NW * 32;
    constexpr int BM = HC_TILED_BM;

    __shared__ float4 sm_s[BM][32];

    const int r0 = blockIdx.y * BM;
    const int c0 = blockIdx.x * chunk_cols;
    const int c1 = min(c0 + chunk_cols, row_len);
    const int c0_4 = c0 / 4, c1_4 = c1 / 4;
    const int row_len4 = row_len / 4;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int j0 = warp * JW;

    float acc[BM][JW];
    #pragma unroll
    for (int rb = 0; rb < BM; ++rb)
        #pragma unroll
        for (int jj = 0; jj < JW; ++jj)
            acc[rb][jj] = 0.0f;
    float ss[BM];
    #pragma unroll
    for (int rb = 0; rb < BM; ++rb) ss[rb] = 0.0f;

    for (int base = c0_4; base < c1_4; base += 32)
    {
        #pragma unroll
        for (int u = 0; u < (BM * 32) / NT; ++u)
        {
            const int idx = tid + u * NT;
            const int rb = idx >> 5;
            const int cl = idx & 31;
            const int gr = r0 + rb;
            const int c = base + cl;
            float4 sv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (gr < R && c < c1_4)
                sv = ((const float4*) (streams + (size_t) gr * row_len))[c];
            sm_s[rb][cl] = sv;
        }
        __syncthreads();

        const int c = base + lane;
        if (c < c1_4)
        {
            float4 wv[JW];
            #pragma unroll
            for (int jj = 0; jj < JW; ++jj)
            {
                const int j = j0 + jj;
                if constexpr (std::is_same_v<FN_T, half>)
                {
                    int2 pk = ((const int2*) fn)[(size_t) j * row_len4 + c];
                    float2 lo = __half22float2(*(const half2*) &pk.x);
                    float2 hi = __half22float2(*(const half2*) &pk.y);
                    wv[jj] = make_float4(lo.x, lo.y, hi.x, hi.y);
                }
                else
                    wv[jj] = ((const float4*) fn)[(size_t) j * row_len4 + c];
            }
            #pragma unroll
            for (int rb = 0; rb < BM; ++rb)
            {
                const float4 s = sm_s[rb][lane];
                if (warp == 0)
                {
                    ss[rb] = __fmaf_rn(s.x, s.x, ss[rb]);
                    ss[rb] = __fmaf_rn(s.y, s.y, ss[rb]);
                    ss[rb] = __fmaf_rn(s.z, s.z, ss[rb]);
                    ss[rb] = __fmaf_rn(s.w, s.w, ss[rb]);
                }
                #pragma unroll
                for (int jj = 0; jj < JW; ++jj)
                {
                    float d = __fmaf_rn(s.x, wv[jj].x, __fmaf_rn(s.y, wv[jj].y, __fmaf_rn(s.z, wv[jj].z, __fmul_rn(s.w, wv[jj].w))));
                    acc[rb][jj] = __fadd_rn(acc[rb][jj], d);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int rb = 0; rb < BM; ++rb)
    {
        const int gr = r0 + rb;
        if (gr >= R) break;
        float* out = partials + ((size_t) gr * gridDim.x + blockIdx.x) * (M + 1);
        #pragma unroll
        for (int jj = 0; jj < JW; ++jj)
        {
            float v = acc[rb][jj];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
            if (lane == 0) out[j0 + jj] = v;
        }
        if (warp == 0)
        {
            float v = ss[rb];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
            if (lane == 0) out[M] = v;
        }
    }
}

template <int H, int M_, bool HEAD, bool HALF_OUT>
__global__ __launch_bounds__(NUM_THREADS)
void hc_mix_finalize_kernel
(
    const float* __restrict__ streams,   // (R, H * D)
    const float* __restrict__ partials,  // (R, chunksA, M + 1)
    const float* __restrict__ base,      // (M)
    const float* __restrict__ scale,     // (3)
    float* __restrict__ post,            // (R, H)
    float* __restrict__ comb,            // (R, H, H)
    void* __restrict__ collapsed,        // (R, D) float or half
    const int D,
    const int chunksA,
    const int chunk_cols_c,              // multiple of 4
    const float rms_eps,
    const float hc_eps,
    const int sinkhorn_iters,
    const float* __restrict__ pre_in,    // (R, H) carried pre weights (carry 1), may be null
    float* __restrict__ pre_out,         // (R, H) this site's own pre weights, written when non-null
    const int carry,                     // collapse with 0: own pre, 1: pre_in, 2: stream 0 (first carried site)
    const float post_eps,
    const bool transpose_comb            // true: comb stored as M (hc_apply applies M^T @ x); false: stored as M^T (applies M @ x)
)
{
    constexpr int M = M_;
    constexpr bool COMB = M_ == 2 * H + H * H;
    const int r = blockIdx.y;
    const int row_len = H * D;

    // Re-reduce this row's partials (tiny, L2-resident). Every block does this to avoid
    // cross-block dependencies. Warp-split over the chunk axis: the serial loop sits
    // at the head of the kernel's critical path, so with many partials chunks (small
    // NUM_THREADS_A blocks) a single-thread-per-quantity loop is too long
    __shared__ float mix_s[M + 1];
    __shared__ float pre_s[H];
    __shared__ float red_s[NUM_THREADS / 32][M + 1];
    {
        const int lane = threadIdx.x % 32;
        const int warp = threadIdx.x / 32;
        if (lane <= M)
        {
            const float* p = partials + (size_t) r * chunksA * (M + 1) + lane;
            float v = 0.0f;
            for (int i = warp; i < chunksA; i += NUM_THREADS / 32)
                v += p[(size_t) i * (M + 1)];
            red_s[warp][lane] = v;
        }
    }
    __syncthreads();
    if (threadIdx.x <= M)
    {
        float v = 0.0f;
        #pragma unroll
        for (int w = 0; w < NUM_THREADS / 32; ++w)
            v += red_s[w][threadIdx.x];
        mix_s[threadIdx.x] = v;
    }
    __syncthreads();
    float rmr = rsqrtf(mix_s[M] / (float) row_len + rms_eps);
    if (threadIdx.x < H)
        pre_s[threadIdx.x] = sigmoidf_(fmaf(mix_s[threadIdx.x] * rmr, scale[0], base[threadIdx.x])) + hc_eps;
    __syncthreads();
    // Carried pre weights (mHC with carry_pre): a site collapses with the previous site's pre weights and
    // hands its own on through pre_out
    if (pre_out && blockIdx.x == 0 && threadIdx.x < H)
        pre_out[(size_t) r * H + threadIdx.x] = pre_s[threadIdx.x];

    // Sinkhorn + post/comb writes: chunk-0 block only, one lane per comb element. Runs in
    // a dedicated warp, concurrent with the other warps' phase C: the ~20-iteration
    // normalization is a serial shfl/div latency chain that only needs the M + 1 reduced
    // scalars, so at small R it sets the kernel's critical path; don't stack phase C
    // work in front of it.
    //
    // Lane l = i * H + j; row sums reduce over j (xor 1..H/2), col sums over i (xor H..).
    const bool sink_warp = !HEAD && blockIdx.x == 0 && threadIdx.x < 32;
    if (sink_warp)
    {
        if (threadIdx.x < H)
            post[(size_t) r * H + threadIdx.x] =
                2.0f * sigmoidf_(fmaf(mix_s[H + threadIdx.x] * rmr, scale[1], base[H + threadIdx.x])) + post_eps;

        if (COMB && threadIdx.x < H * H)
        {
            const unsigned mask = (H * H == 32) ? 0xffffffffu : ((1u << (H * H)) - 1u);
            float v = fmaf(mix_s[2 * H + threadIdx.x] * rmr, scale[2], base[2 * H + threadIdx.x]);

            if (hc_eps == 0.0f)
            {
                // Log-space Sinkhorn (exact match to SenseNova Loop MHCRouter, avoids underflow)
                for (int it = 0; it < sinkhorn_iters; ++it)
                {
                    float mr = hc_xor_max<1, H>(v, mask);
                    float sr = hc_xor_sum<1, H>(__expf(v - mr), mask);
                    v -= mr + __logf(sr);
                    float mc = hc_xor_max<H, H * H>(v, mask);
                    float sc = hc_xor_sum<H, H * H>(__expf(v - mc), mask);
                    v -= mc + __logf(sc);
                }
                v = __expf(v);
            }
            else
            {
                // softmax over rows
                float m = hc_xor_max<1, H>(v, mask);
                v = __expf(v - m);
                float s = hc_xor_sum<1, H>(v, mask);
                v = __fdividef(v, s) + hc_eps;

                // column normalize, then (iters - 1) x (row, column)
                float cs = hc_xor_sum<H, H * H>(v, mask);
                v = __fdividef(v, cs + hc_eps);
                for (int it = 0; it < sinkhorn_iters - 1; ++it)
                {
                    float rs = hc_xor_sum<1, H>(v, mask);
                    v = __fdividef(v, rs + hc_eps);
                    cs = hc_xor_sum<H, H * H>(v, mask);
                    v = __fdividef(v, cs + hc_eps);
                }
            }
            const int out_idx = transpose_comb ? threadIdx.x : ((threadIdx.x % H) * H + (threadIdx.x / H));
            comb[(size_t) r * H * H + out_idx] = v;
        }
        return;
    }

    // Phase C: collapsed chunk, weighted sum over the H stream rows. In the sinkhorn
    // block the first warp is excluded, so the remaining threads re-cover its lanes
    float pre_r[H];
    #pragma unroll
    for (int h = 0; h < H; ++h)
        pre_r[h] = carry == 0 ? pre_s[h] : carry == 1 ? pre_in[(size_t) r * H + h] : (h == 0 ? 1.0f : 0.0f);

    const bool shrunk = !HEAD && blockIdx.x == 0;
    const int tid = shrunk ? threadIdx.x - 32 : threadIdx.x;
    const int nth = shrunk ? NUM_THREADS - 32 : NUM_THREADS;
    const int c0 = blockIdx.x * chunk_cols_c;
    const int c1 = min(c0 + chunk_cols_c, D);
    const float4* s4 = (const float4*) (streams + (size_t) r * row_len);
    const int D4 = D / 4;
    for (int c = c0 / 4 + tid; c < c1 / 4; c += nth)
    {
        float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int h = 0; h < H; ++h)
        {
            float4 s = s4[(size_t) h * D4 + c];
            o.x = fmaf(pre_r[h], s.x, o.x);
            o.y = fmaf(pre_r[h], s.y, o.y);
            o.z = fmaf(pre_r[h], s.z, o.z);
            o.w = fmaf(pre_r[h], s.w, o.w);
        }
        if (HALF_OUT)
        {
            half2* out2 = (half2*) ((half*) collapsed + (size_t) r * D);
            out2[c * 2] = __floats2half2_rn(o.x, o.y);
            out2[c * 2 + 1] = __floats2half2_rn(o.z, o.w);
        }
        else
            ((float4*) ((float*) collapsed + (size_t) r * D))[c] = o;
    }
}

template <int H, typename Y_T, bool HAS_COMB, bool XW>
__global__ __launch_bounds__(NUM_THREADS)
void hc_apply_kernel
(
    float* __restrict__ x,               // (R, H, D), updated in place
    const Y_T* __restrict__ y,           // (R, D) float or half
    const float* __restrict__ post,      // (R, H)
    const float* __restrict__ comb,      // (R, H, H), or null
    const half* __restrict__ wn,         // (H, D) next site's norm weight, or null
    float* __restrict__ xw,              // (R, H, D) weighted copy out, or null
    const int D,
    const int chunk_cols                 // multiple of 4
)
{
    const int r = blockIdx.y;
    const int c0 = blockIdx.x * chunk_cols;
    const int c1 = min(c0 + chunk_cols, D);
    const int D4 = D / 4;

    float post_r[H];
    float comb_r[H][H];
    #pragma unroll
    for (int h = 0; h < H; ++h)
    {
        post_r[h] = __ldg(post + (size_t) r * H + h);
        if (HAS_COMB)
        {
            #pragma unroll
            for (int g = 0; g < H; ++g)
                comb_r[h][g] = __ldg(comb + ((size_t) r * H + h) * H + g);
        }
    }

    float4* x4 = (float4*) (x + (size_t) r * H * D);
    float4* xw4 = XW ? (float4*) (xw + (size_t) r * H * D) : nullptr;
    for (int c = c0 / 4 + threadIdx.x; c < c1 / 4; c += NUM_THREADS)
    {
        float4 xv[H];
        #pragma unroll
        for (int h = 0; h < H; ++h)
            xv[h] = x4[(size_t) h * D4 + c];

        float4 yv;
        if constexpr (std::is_same_v<Y_T, half>)
        {
            half2 y01 = ((const half2*) (y + (size_t) r * D))[c * 2];
            half2 y23 = ((const half2*) (y + (size_t) r * D))[c * 2 + 1];
            float2 lo = __half22float2(y01);
            float2 hi = __half22float2(y23);
            yv = make_float4(lo.x, lo.y, hi.x, hi.y);
        }
        else
            yv = ((const float4*) (y + (size_t) r * D))[c];

        #pragma unroll
        for (int h = 0; h < H; ++h)
        {
            float4 o;
            o.x = post_r[h] * yv.x;
            o.y = post_r[h] * yv.y;
            o.z = post_r[h] * yv.z;
            o.w = post_r[h] * yv.w;
            if (HAS_COMB)
            {
                #pragma unroll
                for (int g = 0; g < H; ++g)
                {
                    o.x = fmaf(comb_r[g][h], xv[g].x, o.x);
                    o.y = fmaf(comb_r[g][h], xv[g].y, o.y);
                    o.z = fmaf(comb_r[g][h], xv[g].z, o.z);
                    o.w = fmaf(comb_r[g][h], xv[g].w, o.w);
                }
            }
            else
            {
                o.x += xv[h].x;
                o.y += xv[h].y;
                o.z += xv[h].z;
                o.w += xv[h].w;
            }
            x4[(size_t) h * D4 + c] = o;
            if constexpr (XW)
            {
                const half2* w2 = (const half2*) (wn + (size_t) h * D + c * 4);
                float2 w01 = __half22float2(w2[0]), w23 = __half22float2(w2[1]);
                xw4[(size_t) h * D4 + c] = make_float4(__fmul_rn(o.x, w01.x), __fmul_rn(o.y, w01.y),
                                                       __fmul_rn(o.z, w23.x), __fmul_rn(o.w, w23.y));
            }
        }
    }
}

#undef FSHF_IMM
#undef BFE16_IMM
#undef BFE16_AT
}  // namespace formhp_exl3_sm70

// MIT License
//
// Copyright (c) 2025 Turboderp
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
