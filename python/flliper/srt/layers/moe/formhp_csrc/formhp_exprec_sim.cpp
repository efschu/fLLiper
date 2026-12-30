// SPDX-License-Identifier: Apache-2.0
// formhp-exprec-1029: the host build of formhp_exprec_kernels.cu (CPU tests; the reference of the boot self-test's bit check).
// It runs the SAME helpers of formhp_exprec_math.cuh lane for lane: every warp of a GEMM block is emulated as its 32 lanes, each
// lane's A fragments come from xp_marlin_word_to_s8 on its own 16 Marlin bytes, its scales from xp_scale_byte, and the
// mma.m16n8k16.s32.s8.s8.s32 is evaluated from the PTX ISA fragment definitions (A: row = lane/4 (+8 for a1), col = 4 (lane%4) + i;
// B: row = 4 (lane%4) + i, col = lane/4; C: row = lane/4 (+8 for c2/c3), col = 2 (lane%4) + (i & 1)) with the magic accumulator.
// The fp32 operations and their order are the kernel's, so the result is bit-identical to the device apart from the exp() of the
// SwiGLU (double exp on both sides, rounded once).
#define FORMHP_EXPREC_HOST 1
#include <cstdint>
#include <cstring>
#include <vector>

#include "formhp_exprec_args.h"
#include "formhp_exprec_math.cuh"

static inline uint16_t f32_to_bf16_rn(float f) { return xp_f32_to_bf16(f); }

namespace {

struct Mat {
    const int32_t* w; const uint8_t* s; const uint16_t* gs;
    int N, K;
};

// One quantised activation row block: q (virtual order), sa, g
struct Act {
    const int8_t* q; const float* sa; const float* g; int K;
    const uint16_t* qb;   // w4a16: the bf16 rows (real k order)
};

static uint16_t half_of(uint32_t r, int hi) { return (uint16_t) (hi ? (r >> 16) : (r & 0xFFFFu)); }

// One output element of mma.m16n8k16.f32.bf16.bf16.f32 from the lanes' fragments (A: a0 row g k 2t..2t+1, a1 row g+8, a2 row g
// k 2t+8.., a3 row g+8 k 2t+8..; B: b0 k 2t..2t+1 col g, b1 k 2t+8..). The products are exact; the hardware's fp32 summation order
// is not specified, the host sums exactly in double and rounds once (the self-test compares the device to it with a tolerance).
static float mma_bf16_elem(const uint32_t (*a)[4], const uint32_t* b0, const uint32_t* b1, int row, int col)
{
    double S = 0.0;
    for (int k = 0; k < 16; ++k) {
        const int t = (k & 7) >> 1, hi = k & 1, upper = k >= 8;
        const uint32_t ar = a[(row & 7) * 4 + t][(row < 8 ? 0 : 1) + 2 * upper];
        const uint32_t br = upper ? b1[col * 4 + t] : b0[col * 4 + t];
        S += (double) xp_bf16(half_of(ar, hi)) * (double) xp_bf16(half_of(br, hi));
    }
    return (float) S;
}

// S of one mma output element: sum over virtual k of A[row][v] * B[v][col] where A/B are assembled from the lanes' fragments
static int mma_elem(const uint32_t* a0, const uint32_t* a1, const uint32_t* b0, int row, int col)
{
    int S = 0;
    for (int v = 0; v < 16; ++v) {
        const int la = (row & 7) * 4 + v / 4;            // lane holding A[row][v]
        const uint32_t ar = row < 8 ? a0[la] : a1[la];
        const int8_t av = (int8_t) ((ar >> (8 * (v & 3))) & 0xFF);
        const int lb = col * 4 + v / 4;                   // lane holding B[v][col]
        const int8_t bv = (int8_t) ((b0[lb] >> (8 * (v & 3))) & 0xFF);
        S += (int) av * (int) bv;
    }
    return S;
}

// One GEMM block: expert e, group(s), the tile's source rows (src[8 nt], -1 = empty). out_acc[NG][4][NT][4] per lane after the
// fixed-order reduction (only "warp 0" survives), indexed [lane][...].
static void gemm_block(const Mat& m, int e, int grp0, int grp1, int NG, int NT, const int* src, const Act& act, int mode,
                       std::vector<float>& outacc /* [32][NG*4*NT*4] */)
{
    const int KT = m.K / 16;
    const int NACC = NG * 4 * NT * 4;
    std::vector<float> acc((size_t) 4 * 32 * NACC, 0.0f);   // [warp][lane][q]
    auto A = [&](int w, int L, int g, int j, int u, int i) -> float& { return acc[((size_t) w * 32 + L) * NACC + ((g * 4 + j) * NT + u) * 4 + i]; };
    for (int w = 0; w < 4; ++w) {
        const int kt0 = w * (KT / 4), kt1 = (w + 1) * (KT / 4);
        for (int kt = kt0; kt < kt1; ++kt) {
            // B fragments and activation scales of every lane, per token tile
            std::vector<uint32_t> b0((size_t) NT * 32), b1((size_t) NT * 32, 0u);
            std::vector<float> sac((size_t) NT * 32 * 2);
            for (int u = 0; u < NT; ++u)
                for (int L = 0; L < 32; ++L) {
                    const int gq = L >> 2, t = L & 3;
                    const int sr = src[8 * u + gq];
                    uint32_t v = 0, v1 = 0;
                    if (sr >= 0) {
                        if (mode == XP_W4A16) {
                            std::memcpy(&v, act.qb + (int64_t) sr * act.K + 16 * kt + 2 * t, 4);
                            std::memcpy(&v1, act.qb + (int64_t) sr * act.K + 16 * kt + 2 * t + 8, 4);
                        } else {
                            std::memcpy(&v, act.q + (int64_t) sr * act.K + 16 * kt + 4 * t, 4);
                        }
                    }
                    b0[(size_t) u * 32 + L] = v;
                    b1[(size_t) u * 32 + L] = v1;
                    for (int c = 0; c < 2; ++c) {
                        const int sc = src[8 * u + 2 * t + c];
                        sac[((size_t) u * 32 + L) * 2 + c] = (mode != XP_W4A16 && sc >= 0) ? act.sa[(int64_t) sc * KT + kt] : 1.0f;
                    }
                }
            for (int g = 0; g < NG; ++g) {
                const int grp = g == 0 ? grp0 : grp1;
                const int32_t* wb = m.w + (int64_t) e * KT * (2 * m.N) + (int64_t) kt * (2 * m.N) + grp * 128;
                const uint8_t* sb = m.s + (int64_t) e * KT * m.N + (int64_t) kt * m.N + grp * 64;
                for (int j = 0; j < 4; ++j) {
                    uint32_t a0[32], a1[32], af[32][4];
                    float sw0[32], sw1[32];
                    for (int L = 0; L < 32; ++L) {
                        xp_marlin_word_to_s8((uint32_t) wb[4 * L + j], &a0[L], &a1[L]);
                        xp_marlin_word_to_bf16((uint32_t) wb[4 * L + j], af[L]);
                        const uint8_t* sbytes = sb + 8 * (L >> 2);
                        sw0[L] = xp_marlin_scale(sbytes[xp_scale_byte(j, 0)]);
                        sw1[L] = xp_marlin_scale(sbytes[xp_scale_byte(j, 1)]);
                    }
                    for (int u = 0; u < NT; ++u) {
                        const uint32_t* bu = &b0[(size_t) u * 32];
                        const uint32_t* bu1 = &b1[(size_t) u * 32];
                        for (int L = 0; L < 32; ++L) {
                            const int gq = L >> 2, t = L & 3;
                            for (int i = 0; i < 4; ++i) {
                                if (mode == XP_W4A16) {
                                    const float d = mma_bf16_elem(af, bu, bu1, gq + 8 * (i >> 1), 2 * t + (i & 1));
                                    A(w, L, g, j, u, i) = xp_fma(d, i < 2 ? sw0[L] : sw1[L], A(w, L, g, j, u, i));
                                    continue;
                                }
                                const int S = mma_elem(a0, a1, bu, gq + 8 * (i >> 1), 2 * t + (i & 1));
                                const float f = xp_bits_float(XP_MAGIC_BITS + (uint32_t) S);
                                const float s = xp_mul(i < 2 ? sw0[L] : sw1[L], sac[((size_t) u * 32 + L) * 2 + (i & 1)]);
                                const float tt = xp_fma(f, s, xp_mul(-XP_MAGIC, s));
                                A(w, L, g, j, u, i) += tt;
                            }
                        }
                    }
                }
            }
        }
    }
    outacc.assign((size_t) 32 * NACC, 0.0f);
    for (int L = 0; L < 32; ++L)
        for (int q = 0; q < NACC; ++q) {
            const float w02 = acc[((size_t) 0 * 32 + L) * NACC + q] + acc[((size_t) 2 * 32 + L) * NACC + q];
            const float w13 = acc[((size_t) 1 * 32 + L) * NACC + q] + acc[((size_t) 3 * 32 + L) * NACC + q];
            outacc[(size_t) L * NACC + q] = w02 + w13;
        }
}

}  // namespace

extern "C" {

void formhp_exprec_sim_word_to_s8(uint32_t q, uint32_t* pa, uint32_t* pb) { xp_marlin_word_to_s8(q, pa, pb); }
float formhp_exprec_sim_marlin_scale(uint8_t b) { return xp_marlin_scale(b); }
int formhp_exprec_sim_scale_byte(int j, int h) { return xp_scale_byte(j, h); }
int formhp_exprec_sim_vreal(int v) { return xp_vreal(v); }
float formhp_exprec_sim_e4m3(float x) { return xp_e4m3_rn_sat(x); }
int formhp_exprec_sim_e2m1x2(float v) { return xp_e2m1x2_rn(v); }
void formhp_exprec_sim_quant_row(int mode, const float* x, int C, int8_t* q, float* sa, float* g) { xp_quant_row(mode, x, C, q, sa, g); }
float formhp_exprec_sim_dequant_value(int mode, int q, float sa, float g) { return xp_dequant_value(mode, q, sa, g); }
size_t formhp_exprec_sim_ws_bytes(int64_t T, int k, int E, int H, int I, int nt, int mode)
{
    int64_t o[XP_O_END + 1];
    xp_offsets(T, k, E, H, I, nt, mode, o);
    return (size_t) o[XP_O_END];
}

// The whole call on host memory (same contract as formhp_exprec_run; the workspace is the host build's own). Returns 0 or a refusal.
int formhp_exprec_sim_run(const FormhpExprecArgs* ap)
{
    const FormhpExprecArgs a = *ap;
    if (a.T < 0 || a.k <= 0 || a.H % 64 || a.I % 64 || (a.H / 16) % 4 || (a.I / 16) % 4 ||
        (a.mode != XP_W4A4 && a.mode != XP_W4A8 && a.mode != XP_W4A16))
        return -1;
    if (a.nt != 1 && a.nt != 2 && a.nt != 4) return -2;
    if (a.E <= 0 || a.E > XP_EMAX) return -3;
    const int T = a.T, k = a.k, H = a.H, I = a.I, E = a.E, NT = a.nt;
    const int64_t R = (int64_t) T * k;
    // quantise x
    std::vector<int8_t> xq((size_t) T * H), hq((size_t) R * I);
    std::vector<float> xsa((size_t) T * (H / 16), 1.0f), xg(T, 1.0f), hsa((size_t) R * (I / 16), 1.0f), hg(R, 1.0f);
    std::vector<uint16_t> xb((size_t) T * H), hb((size_t) R * I);
    std::vector<float> row(H > I ? H : I);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < H; ++c)
            row[c] = a.x_f32 ? ((const float*) a.x)[(int64_t) t * a.ld_x + c] : xp_bf16(((const uint16_t*) a.x)[(int64_t) t * a.ld_x + c]);
        if (a.mode == XP_W4A16) {
            for (int c = 0; c < H; ++c)
                xb[(size_t) t * H + c] = a.x_f32 ? xp_f32_to_bf16(row[c]) : ((const uint16_t*) a.x)[(int64_t) t * a.ld_x + c];
        } else {
            xp_quant_row(a.mode, row.data(), H, &xq[(size_t) t * H], &xsa[(size_t) t * (H / 16)], &xg[t]);
        }
    }
    // route: per expert, rows in ascending lookup order (the device's order differs; the bits do not depend on it)
    std::vector<std::vector<int>> rows_of(E);
    for (int64_t p = 0; p < R; ++p) {
        const int s = a.slots[p];
        if (s >= 0 && s < E) rows_of[s].push_back((int) p);
    }
    const int bm = 8 * NT;
    std::vector<float> hbuf((size_t) R * I, 0.0f);
    std::vector<uint16_t> ybuf((size_t) R * H, 0);
    Mat m13{a.w13, a.s13, a.gs13, 2 * I, H}, m2{a.w2, a.s2, a.gs2, H, I};
    const float cst = a.mode == XP_W4A4 ? 0.25f : (a.mode == XP_W4A8 ? 0.5f : 1.0f);
    std::vector<float> oacc;
    for (int e = 0; e < E; ++e) {
        const std::vector<int>& rl = rows_of[e];
        for (size_t r0 = 0; r0 < rl.size(); r0 += bm) {
            int prow[8 * XP_NT_MAX], psrc[8 * XP_NT_MAX];
            for (int i = 0; i < 8 * NT; ++i) {
                const int p = (r0 + i < rl.size()) ? rl[r0 + i] : -1;
                prow[i] = p;
                psrc[i] = p < 0 ? -1 : p / k;
            }
            Act ax{xq.data(), xsa.data(), xg.data(), H, xb.data()};
            const float gsw = xp_mul(xp_bf16(a.gs13[e]), XP_SCALE_FOLD);
            for (int grp = 0; grp < I / 64; ++grp) {
                gemm_block(m13, e, grp, grp + I / 64, 2, NT, psrc, ax, a.mode, oacc);
                const int NACC = 2 * 4 * NT * 4;
                for (int L = 0; L < 32; ++L) {
                    const int gq = L >> 2, t = L & 3;
                    for (int u = 0; u < NT; ++u)
                        for (int i = 0; i < 4; ++i) {
                            const int col = 8 * u + 2 * t + (i & 1);
                            const int p = prow[col];
                            if (p < 0) continue;
                            const float f = xp_mul(xp_mul(gsw, xg[psrc[col]]), cst);
                            for (int j = 0; j < 4; ++j) {
                                const int n = 16 * j + gq + 8 * (i >> 1);
                                const float gt = xp_mul(oacc[(size_t) L * NACC + ((0 * 4 + j) * NT + u) * 4 + i], f);
                                const float up = xp_mul(oacc[(size_t) L * NACC + ((1 * 4 + j) * NT + u) * 4 + i], f);
                                hbuf[(size_t) p * I + 64 * grp + n] = xp_swiglu(gt, up);
                            }
                        }
                }
            }
        }
    }
    for (int64_t p = 0; p < R; ++p) {
        const int s = a.slots[p];
        if (s < 0 || s >= E) continue;
        if (a.mode == XP_W4A16) {
            for (int c = 0; c < I; ++c) hb[(size_t) p * I + c] = xp_f32_to_bf16(hbuf[(size_t) p * I + c]);
        } else {
            xp_quant_row(a.mode, &hbuf[(size_t) p * I], I, &hq[(size_t) p * I], &hsa[(size_t) p * (I / 16)], &hg[p]);
        }
    }
    for (int e = 0; e < E; ++e) {
        const std::vector<int>& rl = rows_of[e];
        for (size_t r0 = 0; r0 < rl.size(); r0 += bm) {
            int prow[8 * XP_NT_MAX], psrc[8 * XP_NT_MAX];
            for (int i = 0; i < 8 * NT; ++i) {
                const int p = (r0 + i < rl.size()) ? rl[r0 + i] : -1;
                prow[i] = p;
                psrc[i] = p;
            }
            Act ah{hq.data(), hsa.data(), hg.data(), I, hb.data()};
            const float gsw = xp_mul(xp_bf16(a.gs2[e]), XP_SCALE_FOLD);
            for (int grp = 0; grp < H / 64; ++grp) {
                gemm_block(m2, e, grp, 0, 1, NT, psrc, ah, a.mode, oacc);
                const int NACC = 4 * NT * 4;
                for (int L = 0; L < 32; ++L) {
                    const int gq = L >> 2, t = L & 3;
                    for (int u = 0; u < NT; ++u)
                        for (int i = 0; i < 4; ++i) {
                            const int col = 8 * u + 2 * t + (i & 1);
                            const int p = prow[col];
                            if (p < 0) continue;
                            const float f = xp_mul(xp_mul(gsw, hg[p]), cst);
                            for (int j = 0; j < 4; ++j) {
                                const int n = 16 * j + gq + 8 * (i >> 1);
                                ybuf[(size_t) p * H + 64 * grp + n] = f32_to_bf16_rn(xp_mul(oacc[(size_t) L * NACC + (j * NT + u) * 4 + i], f));
                            }
                        }
                }
            }
        }
    }
    for (int r = 0; r < T; ++r)
        for (int c = 0; c < H; ++c) {
            float acc = 0.0f;
            for (int j = 0; j < k; ++j) {
                const int s = a.slots[(int64_t) r * k + j];
                if (s < 0 || s >= E) continue;
                acc = xp_fma(a.w[(int64_t) r * k + j], xp_bf16(ybuf[((size_t) r * k + j) * H + c]), acc);
            }
            float v = a.out_scale != 1.0f ? xp_mul(acc, a.out_scale) : acc;
            if (a.add) v = v + (a.add_f32 ? ((const float*) a.add)[(int64_t) r * a.ld_add + c]
                                          : xp_bf16(((const uint16_t*) a.add)[(int64_t) r * a.ld_add + c]));
            if (a.out_f32) ((float*) a.out)[(int64_t) r * a.ld_out + c] = v;
            else ((uint16_t*) a.out)[(int64_t) r * a.ld_out + c] = f32_to_bf16_rn(v);
        }
    return 0;
}

}  // extern "C"
