// SPDX-License-Identifier: Apache-2.0
// formhp-exprec-1029: the call arguments and the workspace map of formhp_exprec_kernels.cu, shared with the host build
// (formhp_exprec_sim.cpp) so both read the same struct and the same offsets.
#pragma once
#include <stddef.h>
#include <stdint.h>

#define XP_EMAX 2048       // arena slots per layer the route's shared tables hold
#define XP_NT_MAX 4        // token tiles (8 rows each) per GEMM block
#define XP_ABI_VERSION 1

extern "C" {
// Mirrored by formhp_exprec.ExprecArgs (ctypes); formhp_exprec_abi() lets Python refuse a drifted mirror by name.
struct FormhpExprecArgs {
    const void* x;              // [T, H] bf16 (x_f32 = 0) or fp32, row stride ld_x elements
    const int32_t* slots;       // [T, k] arena slot or -1 (any value outside [0, E) is a dead lane)
    const float* w;             // [T, k] router weights
    const int32_t* w13;         // Marlin [E, H/16, 2 * 2I] ([gate, up])
    const uint8_t* s13;         // Marlin fp8 [E, H/16, 2I]
    const uint16_t* gs13;       // bf16 [E] (processed: x 2^119)
    const int32_t* w2;          // Marlin [E, I/16, 2H]
    const uint8_t* s2;          // Marlin fp8 [E, I/16, H]
    const uint16_t* gs2;        // bf16 [E]
    const void* add;            // [T, H] fp32 (add_f32) / bf16, or null
    void* out;                  // [T, H] fp32 (out_f32) / bf16
    uint8_t* ws;                // workspace, formhp_exprec_ws_bytes
    int64_t ws_bytes;
    int64_t ld_x, ld_add, ld_out;
    int32_t T, k, E, H, I;
    int32_t mode;               // XP_W4A4 / XP_W4A8 / XP_W4A16 (the chain with bf16 activations)
    int32_t nt;                 // token tiles per GEMM block: 1, 2 or 4 (8 x nt rows)
    int32_t x_f32, add_f32, out_f32;
    float out_scale;            // routed scaling factor (1 = none)
    int32_t stage;              // 0 = the whole call; 1 = everything up to the down GEMM (y in the workspace); 2 = the combine only
};

// The workspace map. Every segment 256-byte aligned. The h buffer (fp32 [R, I]) and y (bf16 [R, H]) share one region: quant_h
// reads h before gemm<DN> writes y.
enum { XP_O_XQ = 0, XP_O_XSA, XP_O_XG, XP_O_HY, XP_O_HQ, XP_O_HSA, XP_O_HG, XP_O_OFF, XP_O_ROWS, XP_O_TE, XP_O_TR, XP_O_TN, XP_O_META,
       XP_O_END };
}

static inline int64_t xp_al(int64_t v) { return (v + 255) & ~(int64_t) 255; }

static inline int64_t xp_tiles_ub(int64_t R, int E, int nt)
{
    const int64_t bm = 8 * (int64_t) nt;
    return (R + bm - 1) / bm + (R < E ? R : E);
}

static void xp_offsets(int64_t T, int k, int E, int H, int I, int nt, int mode, int64_t* o)
{
    const int64_t R = T * k;
    const int64_t ub = xp_tiles_ub(R, E, nt);
    const int64_t hy = (R * I * 4 > R * H * 2) ? R * I * 4 : R * H * 2;
    // the q buffers hold int8 (w4a4 / w4a8) or bf16 (the w4a16 chain, mode 2): 1 or 2 bytes per value
    const int64_t qb = mode == 2 ? 2 : 1;
    const int64_t sz[XP_O_END] = {T * H * qb, T * (H / 16) * 4, T * 4, hy, R * I * qb, R * (I / 16) * 4, R * 4, (int64_t) (E + 1) * 4, R * 4,
                                  ub * 4, ub * 4, ub * 4, 16};
    int64_t p = 0;
    for (int i = 0; i < XP_O_END; ++i) { o[i] = p; p += xp_al(sz[i] > 0 ? sz[i] : 1); }
    o[XP_O_END] = p;
}

