// SPDX-License-Identifier: Apache-2.0
// formhp-zc-1027: ZERO-COPY ASSIST -- a GPU computes CPU-tier experts straight from their host-resident ggml NVFP4 rows (the pinned CPU
// arena, read over PCIe through its mapped device pointer), with the CPU tier's own arithmetic (formhp_zc_math.cuh: Q8_0 activations,
// the AVX2 lane order; bit-identical on the host build, everything but exp() bit-identical here). Basalt pattern: experts GROUPED,
// one blob pointer per group, "a VRAM slot or a mapped host blob read over PCIe" (jesdga95/basalt, MIT, s2_expert_grouped.cu:634;
// zero-copy staging remote_experts.cpp:202-215). Each weight byte crosses the link ONCE per call: a block stages its rows in shared
// memory and every token of the expert reads them there.
//
// One call = one request of one layer (the door request layout: bf16 x [rows, n_embd]; the entries are (expert item, token row,
// weight), contiguous per item; the combine order per row is the CPU tier's: ascending k). Result: out fp32 [rows, n_embd] = the
// weighted partial of exactly the assisted entries (the caller adds it like the door partial).
//
// formhp-cpuw4a16-1029: ``a16`` (both argument structs) selects the arithmetic the CPU tier runs: 1 = W4A16 (fp32 activations straight
// from the bf16 x / the fp32 h, zc_row_dot_a16, no quantise kernels, the int8 workspaces untouched), 0 = the Q8_0 arithmetic (A/B).
//
// formhp-expfmt-1030: ``a16`` = mode (bits 0..7, ZC_MODE) | weight block format << 8 (ZC_WFMT, formhp_zc_math.cuh): every test
// of the arithmetic below reads ZC_MODE(a.a16), every fp32-activation dot dispatches on ZC_WFMT(a.a16) (zc_row_dot_w16).
// formhp-exprec-1029: ``a16`` is a MODE word now -- 0 = Q8_0 (= the card's w4a8), 1 = W4A16, 2 = W4A4: x and h are rounded to NVFP4
// by the expert chain's own quantiser (formhp_exprec_math.cuh xp_fq4_row: Basalt/PFFP4 quantize_kernel) and the rounded VALUES run
// through the fp32-activation dot of mode 1 (ws_xf holds x's). The card picks the mode from its decode switch
// (formhp_exprec.zc_mode_for, clarification 29.10.: ZC follows the card's own expert switch).
//
// Build: sm_86 + sm_120 (the 3080s and the 5090), --fmad=false (no contraction beyond the explicit fma of the CPU arithmetic).
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#include "formhp_zc_math.cuh"
#include "formhp_exprec_math.cuh"

#define ZC_GU_ROWS 8      // gate/up rows (each a gate and an up row) per block
#define ZC_DN_ROWS 32     // down rows per block
#define ZC_TOK 16         // tokens of one expert per pass
#define ZC_THREADS 128

extern "C" {
// The arguments of one assist call (device pointers). Mirrored by formhp_zc.ZcArgs (ctypes); formhp_zc_abi() lets Python refuse a
// drifted mirror by name.
struct FormhpZcArgs {
    const uint16_t* x;          // bf16 [n_rows, n_embd]
    int32_t n_rows, n_embd, n_ff, n_items, n_ent, a16;   // a16: mode | wfmt << 8 (formhp-expfmt-1030, formhp_zc_math.cuh ZC_MODE/ZC_WFMT)
    const uint64_t* gu_ptr;     // [n_items] device-visible pointers of the gate/up blobs (mapped host memory or VRAM)
    const uint64_t* down_ptr;   // [n_items]
    const float* sg;            // [n_items]
    const float* su;
    const float* sd;
    const int32_t* item_start;  // [n_items]
    const int32_t* item_count;  // [n_items]
    const int32_t* ent_tok;     // [n_ent] row of x
    const float* ent_w;         // [n_ent]
    const int32_t* row_ptr;     // [n_rows + 1] CSR of the entries per row, ascending k
    const int32_t* row_ent;     // [n_ent]
    int8_t* ws_q;               // [n_rows, n_embd]
    float* ws_dq;               // [n_rows, n_embd / 32]
    float* ws_h;                // [n_ent, n_ff]
    int8_t* ws_hq;              // [n_ent, n_ff]
    float* ws_hd;               // [n_ent, n_ff / 32]
    float* ws_y;                // [n_ent, n_embd]
    float* out;                 // [n_rows, n_embd]
    float* ws_xf;               // [n_rows, n_embd] mode 2: x rounded to NVFP4, as values (formhp-exprec-1029)
};

int formhp_zc_abi(uint64_t* o, int n)
{
    const uint64_t v[6] = {sizeof(FormhpZcArgs), offsetof(FormhpZcArgs, gu_ptr), offsetof(FormhpZcArgs, row_ent),
                           offsetof(FormhpZcArgs, ws_q), offsetof(FormhpZcArgs, out), (uint64_t) ZC_TOK};
    if (n < 6) return -1;
    for (int i = 0; i < 6; ++i) o[i] = v[i];
    return 6;
}
}

// one warp per Q8_0 block (lane j = value j): the max of |x| is order-free, every lane derives the same d / id
template <bool BF16>
__global__ void __launch_bounds__(256) zc_quant_kernel(const void* src, int n_vals_row, int n_blocks_total, int8_t* q, float* dq)
{
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= n_blocks_total) return;
    const size_t idx = (size_t) warp * ZC_QK8 + lane;
    float x;
    if (BF16) x = __uint_as_float((uint32_t) ((const uint16_t*) src)[idx] << 16);
    else x = ((const float*) src)[idx];
    float amax = fabsf(x);
    for (int o = 16; o > 0; o >>= 1) { const float t = __shfl_xor_sync(0xffffffffu, amax, o); amax = t > amax ? t : amax; }
    const float d = zc_div(amax, 127.f);
    const float id = d != 0.f ? zc_div(1.f, d) : 0.f;
    q[idx] = (int8_t) (int) zc_round(zc_mul(x, id));
    if (lane == 0) dq[warp] = zc_f16_to_f32(zc_f32_to_f16(d));
    (void) n_vals_row;
}

// formhp-exprec-1029 mode 2: one warp per row, the row rounded to NVFP4 (xp_fq4_row's operations warp-parallel: lane owns 16-blocks
// b = lane + 32 i, the token amax over the warp) and written back as values. ``live`` (slot path): rows whose slot is not a ZC lookup
// of this call are skipped; in place allowed.
template <bool BF16>
__global__ void __launch_bounds__(256) zc_fq4_kernel(const void* src, float* dst, int n_rows, int C, const int32_t* slots,
                                                     const int32_t* meta, int lim)
{
    const int lane = threadIdx.x & 31;
    const int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (r >= n_rows) return;
    if (slots) {
        if (meta[2] == 0 || slots[r] < 0 || slots[r] >= lim) return;
    }
    auto val = [&](int i) -> float {
        if (BF16) return __uint_as_float((uint32_t) ((const uint16_t*) src)[(size_t) r * C + i] << 16);
        return ((const float*) src)[(size_t) r * C + i];
    };
    const int nb = C / 16;
    float amax = 0.0f;
    for (int b = lane; b < nb; b += 32)
        for (int i = 0; i < 16; ++i) amax = xp_fmax(amax, xp_fabs(val(16 * b + i)));
    for (int o = 16; o > 0; o >>= 1) amax = xp_fmax(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float gg = xp_a4_token_scale(amax);
    const float inv_g = xp_a4_inv_g(amax, gg);
    for (int b = lane; b < nb; b += 32) {
        float v[16];
        float bm = 0.0f;
        for (int i = 0; i < 16; ++i) { v[i] = val(16 * b + i); bm = xp_fmax(bm, xp_fabs(v[i])); }
        const float sd = xp_a4_block_scale(bm, inv_g);
        const float inv = xp_a4_block_inv(sd, gg);
        for (int i = 0; i < 16; ++i)
            dst[(size_t) r * C + 16 * b + i] = xp_dequant_value(XP_W4A4, xp_e2m1x2_rn(xp_mul(v[i], inv)), sd, gg);
    }
}

__device__ __forceinline__ void zc_stage(uint8_t* dst, const uint8_t* src, size_t nbytes)
{
    // 16-byte loads when both ends allow it (arena rows start on a page; a row is a multiple of 36 B, 1440 / 360 B rows are 16-aligned)
    if ((((uintptr_t) src | (uintptr_t) dst | nbytes) & 15u) == 0u) {
        const uint4* s = (const uint4*) src;
        uint4* d = (uint4*) dst;
        for (size_t i = threadIdx.x; i < nbytes / 16; i += blockDim.x) d[i] = s[i];
    } else {
        for (size_t i = threadIdx.x; i < nbytes; i += blockDim.x) dst[i] = src[i];
    }
}

__global__ void __launch_bounds__(ZC_THREADS) zc_gu_kernel(FormhpZcArgs a)
{
    extern __shared__ __align__(16) uint8_t smem[];
    const int it = blockIdx.x;
    const int r0 = blockIdx.y * ZC_GU_ROWS;
    const int nb = a.n_embd / ZC_QK4;
    const size_t gu_row = (size_t) nb * ZC_BLK4;
    const int nr = min(ZC_GU_ROWS, a.n_ff - r0);
    const int cnt = a.item_count[it], e0 = a.item_start[it];
    if (nr <= 0 || cnt <= 0) return;
    uint8_t* wg = smem;                                   // gate rows [nr][gu_row]
    uint8_t* wu = smem + (size_t) ZC_GU_ROWS * gu_row;    // up rows
    float* res = (float*) (smem + 2 * (size_t) ZC_GU_ROWS * gu_row);   // [ZC_GU_ROWS][2][ZC_TOK]
    const uint8_t* gu = (const uint8_t*) (uintptr_t) a.gu_ptr[it];
    zc_stage(wg, gu + (size_t) r0 * gu_row, (size_t) nr * gu_row);
    zc_stage(wu, gu + ((size_t) a.n_ff + r0) * gu_row, (size_t) nr * gu_row);
    __syncthreads();
    const int nq = a.n_embd / ZC_QK8;
    for (int t0 = 0; t0 < cnt; t0 += ZC_TOK) {
        const int nt = min(ZC_TOK, cnt - t0);
        for (int task = threadIdx.x; task < nr * 2 * nt; task += blockDim.x) {
            const int t = task % nt, which = (task / nt) & 1, r = task / (2 * nt);
            const int tok = a.ent_tok[e0 + t0 + t];
            const uint8_t* row = (which ? wu : wg) + (size_t) r * gu_row;
            res[(r * 2 + which) * ZC_TOK + t] = ZC_MODE(a.a16) == 2 ? zc_row_dot_w16(ZC_WFMT(a.a16), row, nb, a.ws_xf + (size_t) tok * a.n_embd)
                                              : ZC_MODE(a.a16) ? zc_row_dot_w16(ZC_WFMT(a.a16), row, nb, a.x + (size_t) tok * a.n_embd)
                                                      : zc_row_dot(row, nb, a.ws_q + (size_t) tok * a.n_embd, a.ws_dq + (size_t) tok * nq);
        }
        __syncthreads();
        for (int task = threadIdx.x; task < nr * nt; task += blockDim.x) {
            const int t = task % nt, r = task / nt;
            const float g = zc_mul(res[(r * 2) * ZC_TOK + t], a.sg[it]);
            const float u = zc_mul(res[(r * 2 + 1) * ZC_TOK + t], a.su[it]);
            a.ws_h[(size_t) (e0 + t0 + t) * a.n_ff + r0 + r] = zc_swiglu(g, u);
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(ZC_THREADS) zc_down_kernel(FormhpZcArgs a)
{
    extern __shared__ __align__(16) uint8_t smem[];
    const int it = blockIdx.x;
    const int r0 = blockIdx.y * ZC_DN_ROWS;
    const int nb = a.n_ff / ZC_QK4;
    const size_t dn_row = (size_t) nb * ZC_BLK4;
    const int nr = min(ZC_DN_ROWS, a.n_embd - r0);
    const int cnt = a.item_count[it], e0 = a.item_start[it];
    if (nr <= 0 || cnt <= 0) return;
    const uint8_t* dn = (const uint8_t*) (uintptr_t) a.down_ptr[it];
    zc_stage(smem, dn + (size_t) r0 * dn_row, (size_t) nr * dn_row);
    __syncthreads();
    const int nq = a.n_ff / ZC_QK8;
    for (int task = threadIdx.x; task < nr * cnt; task += blockDim.x) {
        const int t = task % cnt, r = task / cnt;
        const int e = e0 + t;
        const uint8_t* row = smem + (size_t) r * dn_row;
        a.ws_y[(size_t) e * a.n_embd + r0 + r] =
            zc_mul(ZC_MODE(a.a16) ? zc_row_dot_w16(ZC_WFMT(a.a16), row, nb, a.ws_h + (size_t) e * a.n_ff)
                         : zc_row_dot(row, nb, a.ws_hq + (size_t) e * a.n_ff, a.ws_hd + (size_t) e * nq), a.sd[it]);
    }
}

__global__ void __launch_bounds__(256) zc_combine_kernel(FormhpZcArgs a)
{
    const int r = blockIdx.x;
    const int j0 = a.row_ptr[r], j1 = a.row_ptr[r + 1];
    float* o = a.out + (size_t) r * a.n_embd;
    for (int c = threadIdx.x; c < a.n_embd; c += blockDim.x) {
        float acc = 0.f;
        for (int j = j0; j < j1; ++j) {
            const int e = a.row_ent[j];
            const float y = a.ws_y[(size_t) e * a.n_embd + c];
            acc = (j == j0) ? zc_mul(a.ent_w[e], y) : zc_fma(a.ent_w[e], y, acc);
        }
        o[c] = acc;   // a row without an assisted entry: 0 (the door's rule)
    }
}

// =====================================================================================================================
// formhp-zc-1027 stage B: the SLOT mode for the captured verify window. The host does not know the lookups of a replay, so the
// call takes the window's split slots straight from the device: zc_slots int32 [n_rows, k] (the CPU row of a lookup this GPU
// owns, else -1), weights f32 [n_rows, k], and the layer's row tables (device pointer of every CPU row's gu / down blob, its three
// scales). A one-block setup kernel turns the slots into items (distinct rows, numbered in ascending row order) and per-item entry
// lists; the expert kernels run a grid of z_max items (the owner table never gives a layer more ZC rows than z_max -- the host
// guarantees it, so no slot is ever dropped); the combine ADDS the weighted sum of a row's ZC slots (ascending k) into the
// window's fp32 total. Entries are indexed by slot (row * k + j): the h / y workspaces are [n_rows * k, ...].
// =====================================================================================================================
#define ZC_RMAX 2048      // CPU rows per layer the setup's row map holds
#define ZC_ZMAX_CAP 64    // items per call at most (z_max <= this)

extern "C" {
struct FormhpZcSlotArgs {
    const uint16_t* x;            // bf16 [n_rows, n_embd]
    const int32_t* slots;         // [n_rows * k] CPU row or -1
    const float* w;               // [n_rows * k]
    int32_t n_rows, k, n_embd, n_ff, n_tab, z_max;
    int32_t a16, pad1;            // a16: mode (0 Q8_0, 1 W4A16, 2 W4A4) | wfmt << 8 (0 ggml NVFP4, 1 ggml-i4) -- formhp-expfmt-1030
    const uint64_t* tab_gu;       // [n_tab] device pointers of the layer's CPU rows
    const uint64_t* tab_dn;
    const float* tab_sg;
    const float* tab_su;
    const float* tab_sd;
    int32_t* meta;                // [4 + 4 * ZC_ZMAX_CAP]: n_items, overflow, -, -, item_row[], item_start[], item_count[], fill[]
    int32_t* ent_slot;            // [n_rows * k]
    int8_t* ws_q;                 // [n_rows, n_embd]
    float* ws_dq;                 // [n_rows, n_embd / 32]
    float* ws_h;                  // [n_rows * k, n_ff]
    int8_t* ws_hq;                // [n_rows * k, n_ff]
    float* ws_hd;                 // [n_rows * k, n_ff / 32]
    float* ws_y;                  // [n_rows * k, n_embd]
    float* total;                 // [n_rows, n_embd] fp32: the combine ADDS into it
    float* ws_xf;                 // [n_rows, n_embd] mode 2: x rounded to NVFP4, as values (formhp-exprec-1029)
};

int formhp_zc_slot_abi(uint64_t* o, int n)
{
    const uint64_t v[6] = {sizeof(FormhpZcSlotArgs), offsetof(FormhpZcSlotArgs, tab_gu), offsetof(FormhpZcSlotArgs, meta),
                           offsetof(FormhpZcSlotArgs, total), (uint64_t) ZC_RMAX, (uint64_t) ZC_ZMAX_CAP};
    if (n < 6) return -1;
    for (int i = 0; i < 6; ++i) o[i] = v[i];
    return 6;
}
}

__global__ void __launch_bounds__(1024) zc_setup_kernel(FormhpZcSlotArgs a)
{
    // formhp-zc-1027 (formb94: span bs1 18.2 -> 20.0 ms with nothing owned): the split kernel counted this window's ZC slots into
    // meta[2]; none -> no items, every later kernel of the call returns at once
    if (a.meta[2] == 0) {
        if (threadIdx.x == 0) { a.meta[0] = 0; a.meta[1] = 0; }
        return;
    }
    __shared__ int flag[ZC_RMAX];
    __shared__ int cnt[ZC_ZMAX_CAP];
    const int n = a.n_rows * a.k;
    const int R = min(a.n_tab, ZC_RMAX);
    int* item_row = a.meta + 4;
    int* item_start = item_row + ZC_ZMAX_CAP;
    int* item_count = item_start + ZC_ZMAX_CAP;
    for (int i = threadIdx.x; i < ZC_RMAX; i += blockDim.x) flag[i] = 0;
    for (int i = threadIdx.x; i < ZC_ZMAX_CAP; i += blockDim.x) cnt[i] = 0;
    __syncthreads();
    for (int s = threadIdx.x; s < n; s += blockDim.x) {
        const int r = a.slots[s];
        if (r >= 0 && r < R) flag[r] = 1;
    }
    __syncthreads();
    // inclusive scan of flag[0..ZC_RMAX) in place (Hillis-Steele, two elements per thread): item id of row r = flag[r] - 1
    for (int off = 1; off < ZC_RMAX; off <<= 1) {
        int v0 = 0, v1 = 0;
        const int i0 = threadIdx.x, i1 = threadIdx.x + 1024;
        if (i0 < ZC_RMAX && i0 >= off) v0 = flag[i0 - off];
        if (i1 < ZC_RMAX && i1 >= off) v1 = flag[i1 - off];
        __syncthreads();
        if (i0 < ZC_RMAX) flag[i0] += v0;
        if (i1 < ZC_RMAX) flag[i1] += v1;
        __syncthreads();
    }
    const int n_items = R > 0 ? flag[R - 1] : 0;
    const int zmax = min(a.z_max, ZC_ZMAX_CAP);
    // item rows: a row r is flagged when its scan value steps up
    for (int r = threadIdx.x; r < R; r += blockDim.x) {
        const int prev = r > 0 ? flag[r - 1] : 0;
        if (flag[r] != prev && prev < zmax) item_row[prev] = r;
    }
    for (int s = threadIdx.x; s < n; s += blockDim.x) {
        const int r = a.slots[s];
        if (r >= 0 && r < R) {
            const int it = flag[r] - 1;
            if (it < zmax) atomicAdd(&cnt[it], 1);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int it = 0; it < zmax; ++it) { item_start[it] = acc; item_count[it] = it < n_items ? cnt[it] : 0; acc += item_count[it]; }
        a.meta[0] = min(n_items, zmax);
        a.meta[1] = n_items > zmax ? n_items - zmax : 0;   // > 0 = a defect of the owner table (named by the host's check)
    }
    __syncthreads();
    for (int i = threadIdx.x; i < ZC_ZMAX_CAP; i += blockDim.x) cnt[i] = 0;
    __syncthreads();
    for (int s = threadIdx.x; s < n; s += blockDim.x) {
        const int r = a.slots[s];
        if (r >= 0 && r < R) {
            const int it = flag[r] - 1;
            if (it < zmax) a.ent_slot[item_start[it] + atomicAdd(&cnt[it], 1)] = s;
        }
    }
}

__global__ void __launch_bounds__(256) zc_slot_quant_kernel(FormhpZcSlotArgs a)
{
    if (a.meta[2] == 0 || ZC_MODE(a.a16)) return;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= a.n_rows * (a.n_embd / ZC_QK8)) return;
    const size_t idx = (size_t) warp * ZC_QK8 + lane;
    const float x = __uint_as_float((uint32_t) a.x[idx] << 16);
    float amax = fabsf(x);
    for (int o = 16; o > 0; o >>= 1) { const float t = __shfl_xor_sync(0xffffffffu, amax, o); amax = t > amax ? t : amax; }
    const float d = zc_div(amax, 127.f);
    const float id = d != 0.f ? zc_div(1.f, d) : 0.f;
    a.ws_q[idx] = (int8_t) (int) zc_round(zc_mul(x, id));
    if (lane == 0) a.ws_dq[warp] = zc_f16_to_f32(zc_f32_to_f16(d));
}

// formhp-zc-1027: the window's split in ONE kernel (was 7 torch ops): door_out = the lookups the door keeps, zc_out = the ones the owner
// table gives this GPU, meta[2] = how many (the flag every later kernel of the call checks first)
__global__ void __launch_bounds__(1024) zc_split_kernel(const int32_t* cpu_slots, const int8_t* owner, int32_t* door_out, int32_t* zc_out,
                                                      int n, int n_tab, int32_t* meta)
{
    int mine_count = 0;
    for (int s = threadIdx.x; s < n; s += blockDim.x) {
        const int v = cpu_slots[s];
        const int8_t o = (v >= 0 && v < n_tab) ? owner[v] : (int8_t) 0;
        const bool mine = o == 1;
        // formhp-zc3-1027: a row a 3080 owns (2 / 3) leaves the door request too -- that peer adds it to its partial
        door_out[s] = o != 0 ? -1 : v;
        zc_out[s] = mine ? v : -1;
        mine_count += mine ? 1 : 0;
    }
    const int total = __syncthreads_count(mine_count > 0);   // any slot of this thread
    __shared__ int cnt;
    if (threadIdx.x == 0) cnt = 0;
    __syncthreads();
    if (mine_count) atomicAdd(&cnt, mine_count);
    __syncthreads();
    if (threadIdx.x == 0) meta[2] = total > 0 ? cnt : 0;
}

// formhp-zcstage-1103 (package Z, Basalt "staged share" verify.cpp:742-786 + dec_moe.cuh dm_stage_split, MIT): the split above plus a
// per-WINDOW share of the door's misses. Of the m distinct CPU rows the door would compute in THIS window (owner 0), the 5090 reads k
// zero-copy over PCIe while the door reads the other m - k from DRAM at the same time. k balances both from the per-layer cost row
// ``par`` (integer ns, pushed stream-ordered at a plan -- a parameter buffer at a fixed address, never a graph change):
//   door(k) = m - k > 0 ? cpu_fix + (m - k) * cpu_e : 0
//   gpu(k)  = gpu_base + (j > 0 ? max(j * gpu_e, other_up + j * up_e) : 0),  j = s + k (s = the owner table's rows present)
// (other_up = the 3080s' planned zero-copy bytes of the layer on the shared switch uplink), k = argmin max(door, gpu), ties to the smaller
// k, none unless the gain is >= min_gain. Which rows: the candidates (owner 0, valid on the card: zc_ok) by most lookups in the window, then
// the lower row (deterministic: the rank is a pure function of (count, row), never of an atomic's order); at most z_max - s rows (the slot
// workspace). meta[2] = ZC slots (as zc_split_kernel), meta[3] = k. stats (int64, this layer's only writer: thread 0) += windows, m, k, s
// of the windows that run the staging pass (par[7] > 0); par[7] <= 0 takes the one-pass owner split (review Z-2).
#define ZC_STAGE_NPAR 8
#define ZC_STAGE_NSTAT 4
#define ZC_STAGE_CAND 256   // a window with more distinct door rows than this stages none (a prefill-size window: never captured)
__global__ void __launch_bounds__(1024) zc_split_stage_kernel(const int32_t* cpu_slots, const int8_t* owner, const int8_t* zc_ok,
                                                            const int32_t* par, int32_t* door_out, int32_t* zc_out, int n, int n_tab,
                                                            int z_max, int32_t* meta, long long* stats)
{
    __shared__ int cnt[ZC_RMAX];
    __shared__ int c_row[ZC_STAGE_CAND];
    __shared__ int s_m, s_s, s_c, s_k, s_mine;
    if (par[7] <= 0) {
        // review Z-2 (pz-review-1104): staging off (switch, placement hold, swap DOWN staging, not armed) -> the owner-table split in ONE
        // pass like zc_split_kernel: no counter clear, no row scan, no extra barriers, no counters (they measure staging windows only)
        if (threadIdx.x == 0) s_mine = 0;
        __syncthreads();
        int mc = 0;
        for (int s = threadIdx.x; s < n; s += blockDim.x) {
            const int v = cpu_slots[s];
            const int8_t o = (v >= 0 && v < n_tab) ? owner[v] : (int8_t) 0;
            door_out[s] = o != 0 ? -1 : v;
            zc_out[s] = o == 1 ? v : -1;
            mc += o == 1 ? 1 : 0;
        }
        if (mc) atomicAdd(&s_mine, mc);
        __syncthreads();
        if (threadIdx.x == 0) { meta[2] = s_mine; meta[3] = 0; }
        return;
    }
    const int R = min(n_tab, ZC_RMAX);
    for (int i = threadIdx.x; i < ZC_RMAX; i += blockDim.x) cnt[i] = 0;
    if (threadIdx.x == 0) { s_m = 0; s_s = 0; s_c = 0; s_k = 0; s_mine = 0; }
    __syncthreads();
    for (int s = threadIdx.x; s < n; s += blockDim.x) {
        const int v = cpu_slots[s];
        if (v >= 0 && v < R) atomicAdd(&cnt[v], 1);
    }
    __syncthreads();
    int my_m = 0, my_s = 0;
    for (int r = threadIdx.x; r < R; r += blockDim.x) {
        if (cnt[r] <= 0) continue;
        const int8_t o = owner[r];
        if (o == 1) ++my_s;
        if (o == 0) {
            ++my_m;
            if (zc_ok[r] != 0) {
                const int at = atomicAdd(&s_c, 1);
                if (at < ZC_STAGE_CAND) c_row[at] = r;
            }
        }
    }
    if (my_m) atomicAdd(&s_m, my_m);
    if (my_s) atomicAdd(&s_s, my_s);
    __syncthreads();
    const int c = s_c;
    if (threadIdx.x == 0 && c > 0 && c <= ZC_STAGE_CAND) {
        const int m = s_m, st = s_s;
        const int room = max(0, min(z_max, ZC_ZMAX_CAP) - st);
        const int kmax = min(c, room);
        const long long cpu_fix = par[0], cpu_e = par[1], gpu_base = par[2], gpu_e = par[3], other_up = par[4], up_e = par[5];
        long long best = 0, t0 = 0;
        int kb = 0;
        for (int k = 0; k <= kmax; ++k) {
            const long long dk = (long long) (m - k);
            const long long door = dk > 0 ? cpu_fix + dk * cpu_e : 0;
            const long long j = (long long) (st + k);
            const long long gpu = gpu_base + (j > 0 ? max(j * gpu_e, other_up + j * up_e) : 0);
            const long long t = max(door, gpu);
            if (k == 0) { best = t; t0 = t; }
            else if (t < best) { best = t; kb = k; }
        }
        if (t0 - best < (long long) par[6]) kb = 0;
        s_k = kb;
    }
    __syncthreads();
    const int kb = s_k;
    // the rank of each candidate: more lookups first, then the lower row; the first kb leave the door (cnt < 0 = staged)
    int rk = 0, my_row = -1;
    if (kb > 0 && (int) threadIdx.x < min(c, ZC_STAGE_CAND)) {
        my_row = c_row[threadIdx.x];
        const int cr = cnt[my_row];
        for (int j = 0; j < c; ++j) {
            const int rj = c_row[j];
            const int cj = cnt[rj];
            rk += (cj > cr || (cj == cr && rj < my_row)) ? 1 : 0;
        }
    }
    __syncthreads();
    if (my_row >= 0 && rk < kb) cnt[my_row] = -cnt[my_row];
    __syncthreads();
    int mine_count = 0;
    for (int s = threadIdx.x; s < n; s += blockDim.x) {
        const int v = cpu_slots[s];
        const bool valid = v >= 0 && v < n_tab;
        const int8_t o = valid ? owner[v] : (int8_t) 0;
        const bool staged = valid && v < R && o == 0 && cnt[v] < 0;
        const bool mine = o == 1 || staged;
        door_out[s] = (o != 0 || staged) ? -1 : v;
        zc_out[s] = mine ? v : -1;
        mine_count += mine ? 1 : 0;
    }
    if (mine_count) atomicAdd(&s_mine, mine_count);
    __syncthreads();
    if (threadIdx.x == 0) {
        meta[2] = s_mine;
        meta[3] = kb;
        if (stats != nullptr) {
            stats[0] += 1;
            stats[1] += s_m;
            stats[2] += kb;
            stats[3] += s_s;
        }
    }
}

// formhp-zc3-1027: a 3080's split of one window. The host announced the round (ring[round % ZC_RING] = ((round + 1) << 1) | table, written
// before the round's first request) and the owner table it switched to; both live in the shared board (page-locked host memory, mapped):
// read with VOLATILE (system-scope) loads, never an L2 line of an earlier round. Not announced (an eager host round) -> nothing is mine.
// The owned rows' scales are copied from the board into this card's tables (the compute kernels read device memory).
#define ZC_RING 64
template <typename T>
__device__ __forceinline__ T zc_vload(const T* p)
{
    return *reinterpret_cast<const volatile T*>(p);
}

__global__ void __launch_bounds__(1024) zc_peer_split_kernel(const int32_t* cpu_slots, int n, int n_tab, int layer, int n_layers, int me,
                                                           const long long* ring, const long long* round_dev, const int8_t* owner_tabs,
                                                           const float* scale_tabs, float* tab_sg, float* tab_su, float* tab_sd,
                                                           int32_t* zc_out, int32_t* meta)
{
    __shared__ int sel_s;
    __shared__ int cnt;
    if (threadIdx.x == 0) {
        const long long rnd = *round_dev;
        const long long e = rnd >= 0 ? zc_vload(ring + (rnd % ZC_RING)) : 0;
        sel_s = (rnd >= 0 && (e >> 1) == rnd + 1) ? (int) (e & 1) : -1;   // a zeroed slot never announces (round -1 of a dry run)
        cnt = 0;
    }
    __syncthreads();
    const int sel = sel_s;
    const size_t lr = (size_t) n_layers * (size_t) n_tab;
    int mine_count = 0;
    for (int s = threadIdx.x; s < n; s += blockDim.x) {
        const int v = cpu_slots[s];
        bool mine = false;
        if (sel >= 0 && v >= 0 && v < n_tab)
            mine = zc_vload(owner_tabs + (size_t) sel * lr + (size_t) layer * n_tab + v) == (int8_t) me;
        zc_out[s] = mine ? v : -1;
        if (mine) {
            const size_t at = (size_t) layer * n_tab + v;
            tab_sg[v] = zc_vload(scale_tabs + at);
            tab_su[v] = zc_vload(scale_tabs + lr + at);
            tab_sd[v] = zc_vload(scale_tabs + 2 * lr + at);
            ++mine_count;
        }
    }
    if (mine_count) atomicAdd(&cnt, mine_count);
    __syncthreads();
    if (threadIdx.x == 0) meta[2] = cnt;
}

__global__ void __launch_bounds__(ZC_THREADS) zc_slot_gu_kernel(FormhpZcSlotArgs a)
{
    extern __shared__ __align__(16) uint8_t smem[];
    const int* item_row = a.meta + 4;
    const int* item_start = item_row + ZC_ZMAX_CAP;
    const int* item_count = item_start + ZC_ZMAX_CAP;
    const int it = blockIdx.x;
    if (it >= a.meta[0]) return;
    const int row = item_row[it], cnt = item_count[it], e0 = item_start[it];
    const int r0 = blockIdx.y * ZC_GU_ROWS;
    const int nb = a.n_embd / ZC_QK4;
    const size_t gu_row = (size_t) nb * ZC_BLK4;
    const int nr = min(ZC_GU_ROWS, a.n_ff - r0);
    if (nr <= 0 || cnt <= 0) return;
    uint8_t* wg = smem;
    uint8_t* wu = smem + (size_t) ZC_GU_ROWS * gu_row;
    float* res = (float*) (smem + 2 * (size_t) ZC_GU_ROWS * gu_row);
    const uint8_t* gu = (const uint8_t*) (uintptr_t) a.tab_gu[row];
    zc_stage(wg, gu + (size_t) r0 * gu_row, (size_t) nr * gu_row);
    zc_stage(wu, gu + ((size_t) a.n_ff + r0) * gu_row, (size_t) nr * gu_row);
    __syncthreads();
    const int nq = a.n_embd / ZC_QK8;
    const float sg = a.tab_sg[row], su = a.tab_su[row];
    for (int t0 = 0; t0 < cnt; t0 += ZC_TOK) {
        const int nt = min(ZC_TOK, cnt - t0);
        for (int task = threadIdx.x; task < nr * 2 * nt; task += blockDim.x) {
            const int t = task % nt, which = (task / nt) & 1, r = task / (2 * nt);
            const int tok = a.ent_slot[e0 + t0 + t] / a.k;
            const uint8_t* wrow = (which ? wu : wg) + (size_t) r * gu_row;
            res[(r * 2 + which) * ZC_TOK + t] = ZC_MODE(a.a16) == 2 ? zc_row_dot_w16(ZC_WFMT(a.a16), wrow, nb, a.ws_xf + (size_t) tok * a.n_embd)
                                               : ZC_MODE(a.a16) ? zc_row_dot_w16(ZC_WFMT(a.a16), wrow, nb, a.x + (size_t) tok * a.n_embd)
                                                       : zc_row_dot(wrow, nb, a.ws_q + (size_t) tok * a.n_embd, a.ws_dq + (size_t) tok * nq);
        }
        __syncthreads();
        for (int task = threadIdx.x; task < nr * nt; task += blockDim.x) {
            const int t = task % nt, r = task / nt;
            const int slot = a.ent_slot[e0 + t0 + t];
            const float g = zc_mul(res[(r * 2) * ZC_TOK + t], sg);
            const float u = zc_mul(res[(r * 2 + 1) * ZC_TOK + t], su);
            a.ws_h[(size_t) slot * a.n_ff + r0 + r] = zc_swiglu(g, u);
        }
        __syncthreads();
    }
}

// h of every ZC slot -> Q8_0 (one warp per 32-value block; a slot that is not a ZC lookup exits)
__global__ void __launch_bounds__(256) zc_slot_hquant_kernel(FormhpZcSlotArgs a)
{
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int qb = a.n_ff / ZC_QK8;
    if (a.meta[2] == 0 || ZC_MODE(a.a16) || warp >= a.n_rows * a.k * qb) return;
    const int slot = warp / qb;
    if (a.slots[slot] < 0 || a.slots[slot] >= min(a.n_tab, ZC_RMAX)) return;
    const size_t idx = (size_t) warp * ZC_QK8 + lane;
    const float x = a.ws_h[idx];
    float amax = fabsf(x);
    for (int o = 16; o > 0; o >>= 1) { const float t = __shfl_xor_sync(0xffffffffu, amax, o); amax = t > amax ? t : amax; }
    const float d = zc_div(amax, 127.f);
    const float id = d != 0.f ? zc_div(1.f, d) : 0.f;
    a.ws_hq[idx] = (int8_t) (int) zc_round(zc_mul(x, id));
    if (lane == 0) a.ws_hd[warp] = zc_f16_to_f32(zc_f32_to_f16(d));
}

__global__ void __launch_bounds__(ZC_THREADS) zc_slot_down_kernel(FormhpZcSlotArgs a)
{
    extern __shared__ __align__(16) uint8_t smem[];
    const int* item_row = a.meta + 4;
    const int* item_start = item_row + ZC_ZMAX_CAP;
    const int* item_count = item_start + ZC_ZMAX_CAP;
    const int it = blockIdx.x;
    if (it >= a.meta[0]) return;
    const int row = item_row[it], cnt = item_count[it], e0 = item_start[it];
    const int r0 = blockIdx.y * ZC_DN_ROWS;
    const int nb = a.n_ff / ZC_QK4;
    const size_t dn_row = (size_t) nb * ZC_BLK4;
    const int nr = min(ZC_DN_ROWS, a.n_embd - r0);
    if (nr <= 0 || cnt <= 0) return;
    const uint8_t* dn = (const uint8_t*) (uintptr_t) a.tab_dn[row];
    zc_stage(smem, dn + (size_t) r0 * dn_row, (size_t) nr * dn_row);
    __syncthreads();
    const int nq = a.n_ff / ZC_QK8;
    const float sd = a.tab_sd[row];
    for (int task = threadIdx.x; task < nr * cnt; task += blockDim.x) {
        const int t = task % cnt, r = task / cnt;
        const int slot = a.ent_slot[e0 + t];
        const uint8_t* row = smem + (size_t) r * dn_row;
        a.ws_y[(size_t) slot * a.n_embd + r0 + r] =
            zc_mul(ZC_MODE(a.a16) ? zc_row_dot_w16(ZC_WFMT(a.a16), row, nb, a.ws_h + (size_t) slot * a.n_ff)
                         : zc_row_dot(row, nb, a.ws_hq + (size_t) slot * a.n_ff, a.ws_hd + (size_t) slot * nq), sd);
    }
}

// total[r] += sum over the row's ZC slots in ascending k (first w*y, then fma) -- rows without a ZC slot are untouched
__global__ void __launch_bounds__(256) zc_slot_combine_add_kernel(FormhpZcSlotArgs a)
{
    const int r = blockIdx.x;
    if (a.meta[2] == 0) return;
    const int R = min(a.n_tab, ZC_RMAX);
    bool any = false;
    for (int j = 0; j < a.k; ++j) { const int v = a.slots[r * a.k + j]; any |= (v >= 0 && v < R); }
    if (!any) return;
    float* o = a.total + (size_t) r * a.n_embd;
    for (int c = threadIdx.x; c < a.n_embd; c += blockDim.x) {
        float acc = 0.f;
        bool first = true;
        for (int j = 0; j < a.k; ++j) {
            const int s = r * a.k + j;
            const int v = a.slots[s];
            if (v < 0 || v >= R) continue;
            const float y = a.ws_y[(size_t) s * a.n_embd + c];
            acc = first ? zc_mul(a.w[s], y) : zc_fma(a.w[s], y, acc);
            first = false;
        }
        o[c] = zc_add(o[c], acc);
    }
}

// formhp-d2d-1029 (FORMHP-ZC-FOLD): the peer's share added straight into its bf16 partial -- one launch for what the peer round did in three
// (formb194 PEERGRAPH split_tail 15-18 us a layer at bs1 / bs6, every layer, owned or not): `acc.zero_()` (fp32 scratch), the combine
// above into it, then torch `part.add_(acc)` (bf16 += fp32: computed in fp32, rounded to bf16 nearest-even by cvt.rn.bf16.f32 like torch on the card). Per element
// the SAME arithmetic: v = +0.0f (the zeroed scratch), for a row with ZC lanes v = zc_add(+0.0f, acc) with acc exactly as the combine
// builds it; out = bf16_rn(zc_add(float(part), v)) -- a row / window without ZC lanes adds +0.0f like the old add_ did (-0.0 -> +0.0).
// torch's CUDA bf16 store (c10::BFloat16(float) on sm_80+ = __float2bfloat16 = cvt.rn.bf16.f32: nearest-even, NaN -> the canonical NaN)
__device__ __forceinline__ uint16_t zc_f32_to_bf16_rn_torch(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }

__global__ void __launch_bounds__(256) zc_slot_combine_add_bf16_kernel(FormhpZcSlotArgs a, uint16_t* part)
{
    const int r = blockIdx.x;
    const int R = min(a.n_tab, ZC_RMAX);
    bool any = false;
    if (a.meta[2] != 0)
        for (int j = 0; j < a.k; ++j) { const int v = a.slots[r * a.k + j]; any |= (v >= 0 && v < R); }
    uint16_t* o = part + (size_t) r * a.n_embd;
    for (int c = threadIdx.x; c < a.n_embd; c += blockDim.x) {
        float v = 0.f;
        if (any) {
            float acc = 0.f;
            bool first = true;
            for (int j = 0; j < a.k; ++j) {
                const int s = r * a.k + j;
                const int sv = a.slots[s];
                if (sv < 0 || sv >= R) continue;
                const float y = a.ws_y[(size_t) s * a.n_embd + c];
                acc = first ? zc_mul(a.w[s], y) : zc_fma(a.w[s], y, acc);
                first = false;
            }
            v = zc_add(0.f, acc);
        }
        o[c] = zc_f32_to_bf16_rn_torch(zc_add(__uint_as_float(((uint32_t) o[c]) << 16), v));
    }
}

// formhp-zca16-1029 (Q1 MUSS 1): the device's formhp_det_expf over x[n] -- for the GPU parity script only (the host build exports the
// same function: formhp_zc_sim_det_expf; acceptance at metal: every bit equal on the 5090 and a 3080)
__global__ void zc_det_exp_probe_kernel(const float* x, float* y, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = zc_exp(x[i]);
}

extern "C" {

int formhp_zc_det_exp_probe(const float* x, float* y, int32_t n, void* stream)
{
    if (x == nullptr || y == nullptr || n < 0) return -1;
    if (n == 0) return 0;
    zc_det_exp_probe_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(x, y, n);
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

// formhp-d2d-1029 (FORMHP-ZC-FOLD): the combine into a bf16 partial [n_rows, n_embd] (16-bit words), in place
int formhp_zc_slot_add_bf16(const FormhpZcSlotArgs* ap, void* part, void* stream)
{
    if (ap == nullptr || part == nullptr) return -1;
    const FormhpZcSlotArgs a = *ap;
    if (a.n_rows <= 0) return 0;
    zc_slot_combine_add_bf16_kernel<<<a.n_rows, 256, 0, (cudaStream_t) stream>>>(a, (uint16_t*) part);
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

// stage B: the expert part (setup .. down) -- queue it as soon as the slots are known; ``formhp_zc_slot_add`` later adds into total
int formhp_zc_slot_compute(const FormhpZcSlotArgs* ap, void* stream)
{
    if (ap == nullptr) return -1;
    const FormhpZcSlotArgs a = *ap;
    if (a.n_embd % ZC_QK4 || a.n_ff % ZC_QK4 || a.n_rows <= 0 || a.k <= 0 || a.z_max <= 0 || a.z_max > ZC_ZMAX_CAP ||
        a.n_tab > ZC_RMAX)
        return -2;
    cudaStream_t s = (cudaStream_t) stream;
    zc_setup_kernel<<<1, 1024, 0, s>>>(a);
    const int nqb = a.n_rows * (a.n_embd / ZC_QK8);
    if (!ZC_MODE(a.a16)) zc_slot_quant_kernel<<<(nqb * 32 + 255) / 256, 256, 0, s>>>(a);
    if (ZC_MODE(a.a16) == 2) zc_fq4_kernel<true><<<(a.n_rows * 32 + 255) / 256, 256, 0, s>>>(a.x, a.ws_xf, a.n_rows, a.n_embd, nullptr, nullptr, 0);
    const size_t gu_row = (size_t) (a.n_embd / ZC_QK4) * ZC_BLK4;
    const size_t smem_gu = 2 * (size_t) ZC_GU_ROWS * gu_row + (size_t) ZC_GU_ROWS * 2 * ZC_TOK * sizeof(float);
    zc_slot_gu_kernel<<<dim3(a.z_max, (a.n_ff + ZC_GU_ROWS - 1) / ZC_GU_ROWS), ZC_THREADS, smem_gu, s>>>(a);
    const int nhb = a.n_rows * a.k * (a.n_ff / ZC_QK8);
    if (!ZC_MODE(a.a16)) zc_slot_hquant_kernel<<<(nhb * 32 + 255) / 256, 256, 0, s>>>(a);
    if (ZC_MODE(a.a16) == 2)
        zc_fq4_kernel<false><<<(a.n_rows * a.k * 32 + 255) / 256, 256, 0, s>>>(a.ws_h, a.ws_h, a.n_rows * a.k, a.n_ff, a.slots, a.meta,
                                                                               min(a.n_tab, ZC_RMAX));
    const size_t smem_dn = (size_t) ZC_DN_ROWS * (size_t) (a.n_ff / ZC_QK4) * ZC_BLK4;
    zc_slot_down_kernel<<<dim3(a.z_max, (a.n_embd + ZC_DN_ROWS - 1) / ZC_DN_ROWS), ZC_THREADS, smem_dn, s>>>(a);
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

// the split of one window: cpu_slots [n] -> door_out / zc_out [n], meta[2] = the ZC slot count (0 = the call costs only early exits)
int formhp_zc_slot_split(const int32_t* cpu_slots, const int8_t* owner_row, int32_t* door_out, int32_t* zc_out, int32_t n, int32_t n_tab,
                         int32_t* meta, void* stream)
{
    if (cpu_slots == nullptr || owner_row == nullptr || door_out == nullptr || zc_out == nullptr || meta == nullptr || n < 0) return -1;
    zc_split_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(cpu_slots, owner_row, door_out, zc_out, n, n_tab, meta);
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

// formhp-zcstage-1103 (package Z): the split with the per-window staged share (zc_split_stage_kernel); zc_ok_row = the layer's [n_tab]
// validity row, par_row = its ZC_STAGE_NPAR int32 cost words (ns; par[7] = 0 stages none), stats_row = its ZC_STAGE_NSTAT int64 counters
int formhp_zc_slot_split_stage(const int32_t* cpu_slots, const int8_t* owner_row, const int8_t* zc_ok_row, const int32_t* par_row,
                               int32_t* door_out, int32_t* zc_out, int32_t n, int32_t n_tab, int32_t z_max, int32_t* meta,
                               long long* stats_row, void* stream)
{
    if (cpu_slots == nullptr || owner_row == nullptr || zc_ok_row == nullptr || par_row == nullptr || door_out == nullptr ||
        zc_out == nullptr || meta == nullptr || n < 0 || n_tab > ZC_RMAX)
        return -1;
    zc_split_stage_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(cpu_slots, owner_row, zc_ok_row, par_row, door_out, zc_out, n, n_tab,
                                                               z_max, meta, stats_row);
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

// the stage ABI the Python mirror checks by name (formhp_zc.STAGE_ABI)
int formhp_zc_stage_abi(int32_t* o, int n)
{
    if (n < 3) return -1;
    o[0] = ZC_STAGE_NPAR;
    o[1] = ZC_STAGE_NSTAT;
    o[2] = ZC_STAGE_CAND;
    return 3;
}

// formhp-zc3-1027: a 3080's split (see zc_peer_split_kernel); tab_* = this card's per-row tables of the layer
int formhp_zc_peer_split(const int32_t* cpu_slots, int32_t n, int32_t n_tab, int32_t layer, int32_t n_layers, int32_t me, const long long* ring,
                         const long long* round_dev, const int8_t* owner_tabs, const float* scale_tabs, float* tab_sg, float* tab_su,
                         float* tab_sd, int32_t* zc_out, int32_t* meta, void* stream)
{
    if (cpu_slots == nullptr || ring == nullptr || round_dev == nullptr || owner_tabs == nullptr || scale_tabs == nullptr || tab_sg == nullptr
        || tab_su == nullptr || tab_sd == nullptr || zc_out == nullptr || meta == nullptr || n < 0 || layer < 0 || layer >= n_layers)
        return -1;
    zc_peer_split_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(cpu_slots, n, n_tab, layer, n_layers, me, ring, round_dev, owner_tabs,
                                                              scale_tabs, tab_sg, tab_su, tab_sd, zc_out, meta);
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

int formhp_zc_slot_add(const FormhpZcSlotArgs* ap, void* stream)
{
    if (ap == nullptr) return -1;
    const FormhpZcSlotArgs a = *ap;
    if (a.n_rows <= 0) return 0;
    zc_slot_combine_add_kernel<<<a.n_rows, 256, 0, (cudaStream_t) stream>>>(a);
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

}  // extern "C"

extern "C" {

// Host-side arguments struct (device pointers inside), queued on ``stream``. 0 = queued; a negative code = refused before any launch.
int formhp_zc_run(const FormhpZcArgs* ap, void* stream)
{
    if (ap == nullptr) return -1;
    const FormhpZcArgs a = *ap;
    if (a.n_embd % ZC_QK4 || a.n_ff % ZC_QK4 || a.n_rows < 0 || a.n_items < 0) return -2;
    cudaStream_t s = (cudaStream_t) stream;
    if (a.n_rows == 0) return 0;
    const int nqb = a.n_rows * (a.n_embd / ZC_QK8);
    if (!ZC_MODE(a.a16)) zc_quant_kernel<true><<<(nqb * 32 + 255) / 256, 256, 0, s>>>(a.x, a.n_embd, nqb, a.ws_q, a.ws_dq);
    if (ZC_MODE(a.a16) == 2) zc_fq4_kernel<true><<<(a.n_rows * 32 + 255) / 256, 256, 0, s>>>(a.x, a.ws_xf, a.n_rows, a.n_embd, nullptr, nullptr, 0);
    if (a.n_items > 0 && a.n_ent > 0) {
        const size_t gu_row = (size_t) (a.n_embd / ZC_QK4) * ZC_BLK4;
        const size_t smem_gu = 2 * (size_t) ZC_GU_ROWS * gu_row + (size_t) ZC_GU_ROWS * 2 * ZC_TOK * sizeof(float);
        if (smem_gu > 48 * 1024) cudaFuncSetAttribute(zc_gu_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem_gu);
        zc_gu_kernel<<<dim3(a.n_items, (a.n_ff + ZC_GU_ROWS - 1) / ZC_GU_ROWS), ZC_THREADS, smem_gu, s>>>(a);
        const int nhb = a.n_ent * (a.n_ff / ZC_QK8);
        if (!ZC_MODE(a.a16)) zc_quant_kernel<false><<<(nhb * 32 + 255) / 256, 256, 0, s>>>(a.ws_h, a.n_ff, nhb, a.ws_hq, a.ws_hd);
        if (ZC_MODE(a.a16) == 2)
            zc_fq4_kernel<false><<<(a.n_ent * 32 + 255) / 256, 256, 0, s>>>(a.ws_h, a.ws_h, a.n_ent, a.n_ff, nullptr, nullptr, 0);
        const size_t smem_dn = (size_t) ZC_DN_ROWS * (size_t) (a.n_ff / ZC_QK4) * ZC_BLK4;
        if (smem_dn > 48 * 1024) cudaFuncSetAttribute(zc_down_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem_dn);
        zc_down_kernel<<<dim3(a.n_items, (a.n_embd + ZC_DN_ROWS - 1) / ZC_DN_ROWS), ZC_THREADS, smem_dn, s>>>(a);
    }
    zc_combine_kernel<<<a.n_rows, 256, 0, s>>>(a);
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

// The mapped device pointer of page-locked host memory (cudaHostRegister / cudaHostAlloc); 0 when the driver refuses.
uint64_t formhp_zc_device_pointer(void* host)
{
    void* d = nullptr;
    if (cudaHostGetDevicePointer(&d, host, 0) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return (uint64_t) (uintptr_t) d;
}

}  // extern "C"
