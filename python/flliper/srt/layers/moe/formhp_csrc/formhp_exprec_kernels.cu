// SPDX-License-Identifier: Apache-2.0
// formhp-exprec-1029: one GPU tier's routed experts in w4a4 or w4a8 straight from its Marlin arena (the call marlin_masked_moe
// makes for w4a16), on the int8 tensor cores of the 3080 (sm_86) and the 5090 (sm_120). Arithmetic and layout facts:
// formhp_exprec_math.cuh. One call = one tier call of one layer:
//
//   quant_x   x [T, H] -> int8 [T, H] (virtual k order) + block scales [T, H/16] + token scale [T]           (one warp per row)
//   route     slots [T, k] -> per-expert row lists (sorted by arena slot), the tiles of 8 x nt rows               (one block)
//   gemm<GU>  per (64 output features of gate AND of up, tile): K split over 4 warps, fixed-order reduction, SwiGLU -> h fp32
//   quant_h   h [T k, I] -> int8 + scales (live lookups only)
//   gemm<DN>  per (64 output features, tile) -> y bf16 [T k, H] (one row per lookup)
//   combine   out[t] = sum over live lanes j ascending of w[t, j] x y[t k + j] (fma chain), x out_scale, + add
//
// Rows of one tile come from the row list in any order (the route places them with atomics): every output element depends on its
// own row only and the k-order of its sums is fixed, so the bits do not depend on that order. No host synchronisation, every
// grid is sized by a static bound (tiles beyond the device count exit): the whole chain is capturable in a CUDA graph.
//
// Build: sm_86 + sm_120 (Makefile EXPREC_SO), -O3, no fast-math, FTZ off (the scale bits ride as fp32 values x 2^-105).
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#include "formhp_exprec_math.cuh"

#define XP_THREADS 128




#include "formhp_exprec_args.h"

// ============================================================================================================= quantisers
// one warp per row. SRC: 0 bf16, 1 fp32. LIVE: rows are lookups, a dead lookup is skipped. w4a4: lane owns 16-blocks b = lane + 32 i;
// w4a8: lane owns 32-blocks bb = lane + 32 i (Q8 per 32, fp16 scale); w4a16: the row as bf16 (real k order) into the q buffer.
template <int SRC, bool LIVE>
__global__ void __launch_bounds__(XP_THREADS) xp_quant_kernel(const void* src, int64_t ld, int rows, int C, int mode,
                                                               const int32_t* slots, int E, int8_t* q, float* sa, float* g)
{
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (XP_THREADS / 32) + (threadIdx.x >> 5);
    if (r >= rows) return;
    if (LIVE) {
        const int s = slots[r];
        if (s < 0 || s >= E) return;
    }
    const int nb = C / 16;
    auto val = [&](int i) -> float {
        if (SRC == 0) return xp_bf16(((const uint16_t*) src)[(int64_t) r * ld + i]);
        return ((const float*) src)[(int64_t) r * ld + i];
    };
    if (mode == XP_W4A16) {
        uint16_t* qb = (uint16_t*) q + (int64_t) r * C;
        for (int i = lane; i < C; i += 32) qb[i] = SRC == 0 ? ((const uint16_t*) src)[(int64_t) r * ld + i] : xp_f32_to_bf16(val(i));
        if (lane == 0) g[r] = 1.0f;
        return;
    }
    int8_t* qr = q + (int64_t) r * C;
    if (mode == XP_W4A8) {
        if (lane == 0) g[r] = 1.0f;
        for (int bb = lane; bb < C / 32; bb += 32) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = xp_fmax(amax, xp_fabs(val(32 * bb + i)));
            const float d = xp_a8_d(amax);
            const float id = xp_a8_id(d);
            const float dq = xp_a8_dq(d);
            for (int hb = 0; hb < 2; ++hb) {
                const int blk = 2 * bb + hb;
                uint32_t wd[4] = {0, 0, 0, 0};
                for (int v = 0; v < 16; ++v)
                    wd[v >> 2] |= ((uint32_t) (uint8_t) (int8_t) xp_a8_code(val(16 * blk + xp_vreal(v)), id)) << (8 * (v & 3));
                *(uint4*) (qr + 16 * blk) = make_uint4(wd[0], wd[1], wd[2], wd[3]);
                sa[(int64_t) r * nb + blk] = dq;
            }
        }
        return;
    }
    float amax = 0.0f;
    for (int b = lane; b < nb; b += 32)
        for (int i = 0; i < 16; ++i) amax = xp_fmax(amax, xp_fabs(val(16 * b + i)));
    for (int o = 16; o > 0; o >>= 1) amax = xp_fmax(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float gg = xp_a4_token_scale(amax);
    const float inv_g = xp_a4_inv_g(amax, gg);
    if (lane == 0) g[r] = gg;
    for (int b = lane; b < nb; b += 32) {
        float bm = 0.0f;
        for (int i = 0; i < 16; ++i) bm = xp_fmax(bm, xp_fabs(val(16 * b + i)));
        const float sd = xp_a4_block_scale(bm, inv_g);
        const float inv = xp_a4_block_inv(sd, gg);
        uint32_t wd[4] = {0, 0, 0, 0};
        for (int v = 0; v < 16; ++v)
            wd[v >> 2] |= ((uint32_t) (uint8_t) (int8_t) xp_e2m1x2_rn(xp_mul(val(16 * b + xp_vreal(v)), inv))) << (8 * (v & 3));
        *(uint4*) (qr + 16 * b) = make_uint4(wd[0], wd[1], wd[2], wd[3]);
        sa[(int64_t) r * nb + b] = sd;
    }
}

// ============================================================================================================= route
// Exclusive block scan of one int per thread (1024 threads). Returns the prefix; *total = the block's sum.
__device__ int xp_block_scan(int v, int* total, int* wsum)
{
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) wsum[wid] = x;
    __syncthreads();
    if (wid == 0) {
        int s = wsum[lane];
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, s, o);
            if (lane >= o) s += y;
        }
        wsum[lane] = s;   // inclusive
    }
    __syncthreads();
    const int before = wid > 0 ? wsum[wid - 1] : 0;
    *total = wsum[31];
    __syncthreads();
    return before + x - v;
}

__global__ void __launch_bounds__(1024) xp_route_kernel(const int32_t* slots, int R, int E, int bm, int ub, int32_t* off,
                                                        int32_t* rows, int32_t* te, int32_t* tr, int32_t* tn, int32_t* meta)
{
    __shared__ int cnt[XP_EMAX];
    __shared__ int fill[XP_EMAX];
    __shared__ int wsum[32];
    for (int e = threadIdx.x; e < E; e += blockDim.x) cnt[e] = 0;
    __syncthreads();
    for (int p = threadIdx.x; p < R; p += blockDim.x) {
        const int s = slots[p];
        if (s >= 0 && s < E) atomicAdd(&cnt[s], 1);
    }
    __syncthreads();
    const int e0 = 2 * threadIdx.x, e1 = e0 + 1;
    const int c0 = e0 < E ? cnt[e0] : 0, c1 = e1 < E ? cnt[e1] : 0;
    int total = 0;
    const int base = xp_block_scan(c0 + c1, &total, wsum);
    const int t0 = (c0 + bm - 1) / bm, t1 = (c1 + bm - 1) / bm;
    int ntiles = 0;
    const int tbase = xp_block_scan(t0 + t1, &ntiles, wsum);
    if (e0 < E) { off[e0] = base; fill[e0] = base; }
    if (e1 < E) { off[e1] = base + c0; fill[e1] = base + c0; }
    if (threadIdx.x == 0) { off[E] = total; meta[0] = ntiles < ub ? ntiles : ub; meta[1] = total; meta[2] = ntiles; }
    for (int i = 0; i < t0; ++i) {
        const int t = tbase + i;
        if (t < ub) { te[t] = e0; tr[t] = base + i * bm; tn[t] = min(bm, c0 - i * bm); }
    }
    for (int i = 0; i < t1; ++i) {
        const int t = tbase + t0 + i;
        if (t < ub) { te[t] = e1; tr[t] = base + c0 + i * bm; tn[t] = min(bm, c1 - i * bm); }
    }
    __syncthreads();
    for (int p = threadIdx.x; p < R; p += blockDim.x) {
        const int s = slots[p];
        if (s >= 0 && s < E) rows[atomicAdd(&fill[s], 1)] = p;
    }
}

// ============================================================================================================= GEMM
__device__ __forceinline__ void xp_mma_s8(uint32_t* d, uint32_t a0, uint32_t a1, uint32_t b0)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(XP_MAGIC_BITS), "r"(XP_MAGIC_BITS), "r"(XP_MAGIC_BITS), "r"(XP_MAGIC_BITS));
}

__device__ __forceinline__ void xp_mma_bf16(float* d, const uint32_t* a, uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
}

struct XpGemm {
    const int32_t* w;           // Marlin codes of the matrix, [E, K/16, 2N]
    const uint8_t* s;           // [E, K/16, N]
    const uint16_t* gs;         // [E] bf16
    const int8_t* aq;           // activations [src rows, K] (virtual k order)
    const float* asa;           // [src rows, K/16]
    const float* ag;            // [src rows]
    const int32_t* rows;        // the route's row list
    const int32_t* te; const int32_t* tr; const int32_t* tn; const int32_t* meta;
    float* h;                   // GU: [R, I] fp32
    __nv_bfloat16* y;           // DN: [R, H] bf16
    int N, K, k, mode, I, H;
};

// GU: blockIdx.x = gate group (the up group is + I/64 inside w13's 2I columns); DN: blockIdx.x = output group. blockIdx.y = tile.
template <bool GU, int NT, bool A16>
__global__ void __launch_bounds__(XP_THREADS) xp_gemm_kernel(XpGemm a)
{
    constexpr int NG = GU ? 2 : 1;
    constexpr int NACC = NG * 4 * NT * 4;
    __shared__ float red[2][NACC][32];
    __shared__ int prow[8 * NT];
    __shared__ int psrc[8 * NT];
    const int tile = blockIdx.y;
    if (tile >= a.meta[0]) return;
    const int e = a.te[tile], r0 = a.tr[tile], nr = a.tn[tile];
    if (threadIdx.x < 8 * NT) {
        const int i = threadIdx.x;
        const int p = i < nr ? a.rows[r0 + i] : -1;
        prow[i] = p;
        psrc[i] = p < 0 ? -1 : (GU ? p / a.k : p);
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int gq = lane >> 2, t = lane & 3;
    const int KT = a.K / 16;
    const int kt0 = warp * (KT / 4), kt1 = (warp + 1) * (KT / 4);
    const int grp0 = blockIdx.x;
    const int grp1 = GU ? blockIdx.x + a.I / 64 : 0;
    const int32_t* wb = a.w + (int64_t) e * KT * (2 * a.N) + 4 * lane;
    const uint8_t* sb = a.s + (int64_t) e * KT * a.N + 8 * gq;
    // B operand rows: token column gq of tile u; the C columns of this lane are tokens 2t, 2t + 1
    const int8_t* brow[NT];
    const float* sarow[NT][2];
    for (int u = 0; u < NT; ++u) {
        const int sr = psrc[8 * u + gq];
        brow[u] = sr < 0 ? nullptr : (A16 ? (const int8_t*) ((const uint16_t*) a.aq + (int64_t) sr * a.K + 2 * t)
                                          : a.aq + (int64_t) sr * a.K + 4 * t);
        for (int c = 0; c < 2; ++c) {
            const int sc = psrc[8 * u + 2 * t + c];
            sarow[u][c] = sc < 0 ? nullptr : a.asa + (int64_t) sc * KT;
        }
    }
    float acc[NG][4][NT][4];
#pragma unroll
    for (int g = 0; g < NG; ++g)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int u = 0; u < NT; ++u)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[g][j][u][i] = 0.0f;

    uint4 wq[NG];
    uint2 sq[NG];
    auto load = [&](int kt) {
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            const int grp = g == 0 ? grp0 : grp1;
            wq[g] = __ldg((const uint4*) (wb + (int64_t) kt * (2 * a.N) + grp * 128));
            sq[g] = __ldg((const uint2*) (sb + (int64_t) kt * a.N + grp * 64));
        }
    };
    if (kt0 < kt1) load(kt0);
    for (int kt = kt0; kt < kt1; ++kt) {
        uint4 cw[NG];
        uint2 cs[NG];
#pragma unroll
        for (int g = 0; g < NG; ++g) { cw[g] = wq[g]; cs[g] = sq[g]; }
        if (kt + 1 < kt1) load(kt + 1);   // the next k-tile's weights are in flight while this one computes
        uint32_t bq[NT], bq1[NT];
        float sac[NT][2];
#pragma unroll
        for (int u = 0; u < NT; ++u) {
            if (A16) {   // bf16 activations, real k: (2t, 2t+1) and (2t+8, 2t+9) of the 16-block
                const uint16_t* br = (const uint16_t*) brow[u];
                bq[u] = br ? *(const uint32_t*) (br + 16 * kt) : 0u;
                bq1[u] = br ? *(const uint32_t*) (br + 16 * kt + 8) : 0u;
            } else {
                bq[u] = brow[u] ? *(const uint32_t*) (brow[u] + 16 * kt) : 0u;
                bq1[u] = 0u;
            }
            for (int c = 0; c < 2; ++c) sac[u][c] = (!A16 && sarow[u][c]) ? sarow[u][c][kt] : 1.0f;
        }
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            const uint32_t wv[4] = {cw[g].x, cw[g].y, cw[g].z, cw[g].w};
            uint8_t sbytes[8];
            *(uint2*) sbytes = cs[g];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float sw0 = xp_marlin_scale(sbytes[xp_scale_byte(j, 0)]);
                const float sw1 = xp_marlin_scale(sbytes[xp_scale_byte(j, 1)]);
                if (A16) {
                    uint32_t af[4];
                    xp_marlin_word_to_bf16(wv[j], af);
#pragma unroll
                    for (int u = 0; u < NT; ++u) {
                        float d[4];
                        xp_mma_bf16(d, af, bq[u], bq1[u]);
#pragma unroll
                        for (int i = 0; i < 4; ++i) acc[g][j][u][i] = xp_fma(d[i], i < 2 ? sw0 : sw1, acc[g][j][u][i]);
                    }
                } else {
                    uint32_t a0, a1;
                    xp_marlin_word_to_s8(wv[j], &a0, &a1);
#pragma unroll
                    for (int u = 0; u < NT; ++u) {
                        uint32_t d[4];
                        xp_mma_s8(d, a0, a1, bq[u]);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float sc = xp_mul(i < 2 ? sw0 : sw1, sac[u][i & 1]);
                            const float tt = xp_fma(xp_bits_float(d[i]), sc, xp_mul(-XP_MAGIC, sc));
                            acc[g][j][u][i] += tt;
                        }
                    }
                }
            }
        }
    }
    // fixed-order reduction over the 4 warps: ((w0 + w2) + (w1 + w3))
    float* flat = &acc[0][0][0][0];
    if (warp >= 2)
        for (int q = 0; q < NACC; ++q) red[warp - 2][q][lane] = flat[q];
    __syncthreads();
    if (warp < 2)
        for (int q = 0; q < NACC; ++q) flat[q] += red[warp][q][lane];
    __syncthreads();
    if (warp == 1)
        for (int q = 0; q < NACC; ++q) red[0][q][lane] = flat[q];
    __syncthreads();
    if (warp != 0) return;
    for (int q = 0; q < NACC; ++q) flat[q] += red[0][q][lane];
    const float gsw = xp_mul(xp_bf16(a.gs[e]), XP_SCALE_FOLD);
    const float cst = a.mode == XP_W4A4 ? 0.25f : (a.mode == XP_W4A8 ? 0.5f : 1.0f);
#pragma unroll
    for (int u = 0; u < NT; ++u)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int col = 8 * u + 2 * t + (i & 1);
            const int p = prow[col];
            if (p < 0) continue;
            const float f = xp_mul(xp_mul(gsw, a.ag[psrc[col]]), cst);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int n = 16 * j + gq + 8 * (i >> 1);
                if (GU) {
                    const float gt = xp_mul(acc[0][j][u][i], f);
                    const float up = xp_mul(acc[NG - 1][j][u][i], f);
                    a.h[(int64_t) p * a.I + 64 * grp0 + n] = xp_swiglu(gt, up);
                } else {
                    a.y[(int64_t) p * a.H + 64 * grp0 + n] = __float2bfloat16_rn(xp_mul(acc[0][j][u][i], f));
                }
            }
        }
}

template <bool GU>
static void xp_launch_gemm(int nt, bool a16, dim3 grid, cudaStream_t st, const XpGemm& g)
{
    if (a16) {
        if (nt == 1) xp_gemm_kernel<GU, 1, true><<<grid, XP_THREADS, 0, st>>>(g);
        else if (nt == 2) xp_gemm_kernel<GU, 2, true><<<grid, XP_THREADS, 0, st>>>(g);
        else xp_gemm_kernel<GU, 4, true><<<grid, XP_THREADS, 0, st>>>(g);
    } else {
        if (nt == 1) xp_gemm_kernel<GU, 1, false><<<grid, XP_THREADS, 0, st>>>(g);
        else if (nt == 2) xp_gemm_kernel<GU, 2, false><<<grid, XP_THREADS, 0, st>>>(g);
        else xp_gemm_kernel<GU, 4, false><<<grid, XP_THREADS, 0, st>>>(g);
    }
}

// ============================================================================================================= combine
__global__ void __launch_bounds__(256) xp_combine_kernel(FormhpExprecArgs a, const __nv_bfloat16* y)
{
    const int r = blockIdx.x;
    const int32_t* sl = a.slots + (int64_t) r * a.k;
    const float* wr = a.w + (int64_t) r * a.k;
    for (int c = threadIdx.x; c < a.H; c += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < a.k; ++j) {
            const int s = sl[j];
            if (s < 0 || s >= a.E) continue;
            acc = xp_fma(wr[j], __bfloat162float(y[((int64_t) r * a.k + j) * a.H + c]), acc);
        }
        float v = a.out_scale != 1.0f ? xp_mul(acc, a.out_scale) : acc;
        if (a.add) {
            const float ad = a.add_f32 ? ((const float*) a.add)[(int64_t) r * a.ld_add + c]
                                       : __bfloat162float(((const __nv_bfloat16*) a.add)[(int64_t) r * a.ld_add + c]);
            v = v + ad;
        }
        if (a.out_f32) ((float*) a.out)[(int64_t) r * a.ld_out + c] = v;
        else ((__nv_bfloat16*) a.out)[(int64_t) r * a.ld_out + c] = __float2bfloat16_rn(v);
    }
}

// ============================================================================================================= API
extern "C" {
int formhp_exprec_abi(uint64_t* o, int n)
{
    const uint64_t v[8] = {sizeof(FormhpExprecArgs), offsetof(FormhpExprecArgs, ws), offsetof(FormhpExprecArgs, T),
                           offsetof(FormhpExprecArgs, mode), offsetof(FormhpExprecArgs, stage), (uint64_t) XP_EMAX,
                           (uint64_t) XP_NT_MAX, (uint64_t) XP_ABI_VERSION};
    if (n < 8) return -1;
    for (int i = 0; i < 8; ++i) o[i] = v[i];
    return 8;
}

int formhp_exprec_device_supported(int device)
{
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess) return -1;
    if (cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) return -1;
    return (major == 8 && minor == 6) || major == 12 ? 1 : 0;
}

size_t formhp_exprec_ws_bytes(int64_t T, int k, int E, int H, int I, int nt, int mode)
{
    int64_t o[XP_O_END + 1];
    xp_offsets(T, k, E, H, I, nt, mode, o);
    return (size_t) o[XP_O_END];
}

int formhp_exprec_ws_offsets(int64_t T, int k, int E, int H, int I, int nt, int mode, uint64_t* out, int n)
{
    int64_t o[XP_O_END + 1];
    xp_offsets(T, k, E, H, I, nt, mode, o);
    if (n < XP_O_END + 1) return -1;
    for (int i = 0; i <= XP_O_END; ++i) out[i] = (uint64_t) o[i];
    return XP_O_END + 1;
}

int64_t formhp_exprec_tiles_ub(int64_t R, int E, int nt) { return xp_tiles_ub(R, E, nt); }

// Returns 0, a negative refusal (-1 geometry, -2 nt, -3 E, -4 workspace, -5 null pointer, -6 grid) or a positive cudaError_t.
int formhp_exprec_run(const FormhpExprecArgs* ap, void* stream)
{
    const FormhpExprecArgs a = *ap;
    cudaStream_t st = (cudaStream_t) stream;
    if (a.T < 0 || a.k <= 0 || a.H % 64 || a.I % 64 || (a.H / 16) % 4 || (a.I / 16) % 4 || (a.mode != XP_W4A4 && a.mode != XP_W4A8 && a.mode != XP_W4A16))
        return -1;
    if (a.nt != 1 && a.nt != 2 && a.nt != 4) return -2;
    if (a.E <= 0 || a.E > XP_EMAX) return -3;
    if (a.stage < 0 || a.stage > 2) return -1;
    int64_t o[XP_O_END + 1];
    xp_offsets(a.T, a.k, a.E, a.H, a.I, a.nt, a.mode, o);
    if (a.ws_bytes < o[XP_O_END]) return -4;
    if (!a.x || !a.slots || !a.w || !a.w13 || !a.s13 || !a.gs13 || !a.w2 || !a.s2 || !a.gs2 || !a.out || !a.ws) return -5;
    if (a.T == 0) return 0;
    const int64_t R = (int64_t) a.T * a.k;
    const int64_t ub = xp_tiles_ub(R, a.E, a.nt);
    if (ub > 65535 || R > (int64_t) 1 << 30) return -6;
    uint8_t* ws = a.ws;
    int8_t* xq = (int8_t*) (ws + o[XP_O_XQ]);
    float* xsa = (float*) (ws + o[XP_O_XSA]);
    float* xg = (float*) (ws + o[XP_O_XG]);
    float* hbuf = (float*) (ws + o[XP_O_HY]);
    __nv_bfloat16* ybuf = (__nv_bfloat16*) (ws + o[XP_O_HY]);
    int8_t* hq = (int8_t*) (ws + o[XP_O_HQ]);
    float* hsa = (float*) (ws + o[XP_O_HSA]);
    float* hg = (float*) (ws + o[XP_O_HG]);
    int32_t* off = (int32_t*) (ws + o[XP_O_OFF]);
    int32_t* rows = (int32_t*) (ws + o[XP_O_ROWS]);
    int32_t* te = (int32_t*) (ws + o[XP_O_TE]);
    int32_t* tr = (int32_t*) (ws + o[XP_O_TR]);
    int32_t* tn = (int32_t*) (ws + o[XP_O_TN]);
    int32_t* meta = (int32_t*) (ws + o[XP_O_META]);
    const int wpb = XP_THREADS / 32;
    if (a.stage == 2) {
        xp_combine_kernel<<<a.T, 256, 0, st>>>(a, ybuf);
        const cudaError_t e2 = cudaGetLastError();
        return e2 == cudaSuccess ? 0 : (int) e2;
    }
    if (a.x_f32)
        xp_quant_kernel<1, false><<<(a.T + wpb - 1) / wpb, XP_THREADS, 0, st>>>(a.x, a.ld_x, a.T, a.H, a.mode, nullptr, a.E, xq, xsa, xg);
    else
        xp_quant_kernel<0, false><<<(a.T + wpb - 1) / wpb, XP_THREADS, 0, st>>>(a.x, a.ld_x, a.T, a.H, a.mode, nullptr, a.E, xq, xsa, xg);
    xp_route_kernel<<<1, 1024, 0, st>>>(a.slots, (int) R, a.E, 8 * a.nt, (int) ub, off, rows, te, tr, tn, meta);
    XpGemm gu{a.w13, a.s13, a.gs13, xq, xsa, xg, rows, te, tr, tn, meta, hbuf, nullptr, 2 * a.I, a.H, a.k, a.mode, a.I, a.H};
    const dim3 ggu(a.I / 64, (unsigned) ub), gdn(a.H / 64, (unsigned) ub);
    xp_launch_gemm<true>(a.nt, a.mode == XP_W4A16, ggu, st, gu);
    xp_quant_kernel<1, true><<<(unsigned) ((R + wpb - 1) / wpb), XP_THREADS, 0, st>>>(hbuf, a.I, (int) R, a.I, a.mode, a.slots,
                                                                                        a.E, hq, hsa, hg);
    XpGemm dn{a.w2, a.s2, a.gs2, hq, hsa, hg, rows, te, tr, tn, meta, nullptr, ybuf, a.H, a.I, a.k, a.mode, a.I, a.H};
    xp_launch_gemm<false>(a.nt, a.mode == XP_W4A16, gdn, st, dn);
    if (a.stage == 0) xp_combine_kernel<<<a.T, 256, 0, st>>>(a, ybuf);
    const cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : (int) err;
}
}
