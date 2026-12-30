// SPDX-License-Identifier: Apache-2.0
// formhp-cpuw4a16-1029: ``a16`` = 1 runs the W4A16 arithmetic (zc_row_dot_a16, fp32 activations), 0 the Q8_0 one.
// formhp-exprec-1029: ``a16`` = 2 runs W4A4: x and h rounded to NVFP4 by the expert chain's quantiser (xp_fq4_row), then the
// fp32-activation dot of mode 1 -- the device's zc_fq4_kernel does the same operations per value.
// formhp-expfmt-1030: ``a16`` = mode | wfmt << 8 (formhp_zc_math.cuh ZC_MODE / ZC_WFMT): the fp32-activation dots dispatch on the
// weight block format (0 ggml NVFP4, 1 ggml-i4 = INT4 g128, formhp-minachist-1029).
// formhp-zc-1027: the zero-copy assist pipeline of formhp_zc_kernels.cu on the host (single thread, the SAME arithmetic header
// formhp_zc_math.cuh), for the CPU tests: bit-identical to the AVX2 door (layers/moe/csrc/formhp_nvfp4_avx2.cpp). Not part of a
// production build.
#define FORMHP_ZC_HOST 1
#include "formhp_zc_math.cuh"
#include "formhp_exprec_math.cuh"

#include <vector>

extern "C" {

// One request of the assist, the layout of formhp_zc_run (formhp_zc_kernels.cu):
//   x       bf16 [n_rows, n_embd] (the door request's input rows)
//   items   n_items experts: gu / down host pointers (u64), sg / su / sd, entry range [start, start + count)
//   entries tok (row of x), w (weight); the entries of an item are contiguous
//   row_ptr / row_ent  per output row the entry ids in ascending k (the combine order); out fp32 [n_rows, n_embd]
int formhp_zc_sim_run(const uint16_t* x, int32_t n_rows, int32_t n_embd, int32_t n_ff, int32_t n_items, const uint64_t* gu_ptr,
                      const uint64_t* down_ptr, const float* sg, const float* su, const float* sd, const int32_t* item_start,
                      const int32_t* item_count, const int32_t* ent_tok, const float* ent_w, const int32_t* row_ptr,
                      const int32_t* row_ent, float* out, int32_t a16)
{
    if (n_embd % ZC_QK4 || n_ff % ZC_QK4) return -1;
    const int wfmt = ZC_WFMT(a16);
    a16 = ZC_MODE(a16);
    if (wfmt != ZC_WFMT_NVFP4 && a16 == 0) return -2;   // Q8_0 decodes NVFP4 blocks only
    const int nb_e = n_embd / ZC_QK4, nb_f = n_ff / ZC_QK4;
    // activations: bf16 -> fp32 -> Q8_0 per row
    std::vector<int8_t> q((size_t) n_rows * n_embd);
    std::vector<float> dq((size_t) n_rows * (n_embd / ZC_QK8));
    std::vector<float> xf(n_embd);
    for (int r = 0; r < n_rows; ++r) {
        for (int c = 0; c < n_embd; ++c) xf[c] = zc_bits_float((uint32_t) x[(size_t) r * n_embd + c] << 16);
        for (int b = 0; b < n_embd / ZC_QK8; ++b)
            dq[(size_t) r * (n_embd / ZC_QK8) + b] = zc_quant_block(&xf[b * ZC_QK8], &q[(size_t) r * n_embd + b * ZC_QK8]);
    }
    int n_ent = 0;
    for (int i = 0; i < n_items; ++i) n_ent = item_start[i] + item_count[i] > n_ent ? item_start[i] + item_count[i] : n_ent;
    std::vector<float> y((size_t) n_ent * n_embd), h(n_ff);
    std::vector<int8_t> hq(n_ff);
    std::vector<float> hd(n_ff / ZC_QK8);
    const size_t gu_row = (size_t) nb_e * ZC_BLK4, dn_row = (size_t) nb_f * ZC_BLK4;
    for (int i = 0; i < n_items; ++i) {
        const uint8_t* gu = (const uint8_t*) (uintptr_t) gu_ptr[i];
        const uint8_t* dn = (const uint8_t*) (uintptr_t) down_ptr[i];
        for (int e = item_start[i]; e < item_start[i] + item_count[i]; ++e) {
            const int t = ent_tok[e];
            if (a16 == 2) {   // formhp-exprec-1029: W4A4 = NVFP4-rounded values through the fp32-activation dot
                std::vector<float> xt(n_embd);
                for (int c = 0; c < n_embd; ++c) xt[c] = zc_bits_float((uint32_t) x[(size_t) t * n_embd + c] << 16);
                xp_fq4_row(xt.data(), n_embd, xt.data());
                for (int r = 0; r < n_ff; ++r) {
                    const float g = zc_mul(zc_row_dot_w16(wfmt, gu + (size_t) r * gu_row, nb_e, xt.data()), sg[i]);
                    const float u = zc_mul(zc_row_dot_w16(wfmt, gu + (size_t) (n_ff + r) * gu_row, nb_e, xt.data()), su[i]);
                    h[r] = zc_swiglu(g, u);
                }
                xp_fq4_row(h.data(), n_ff, h.data());
                for (int r = 0; r < n_embd; ++r)
                    y[(size_t) e * n_embd + r] = zc_mul(zc_row_dot_w16(wfmt, dn + (size_t) r * dn_row, nb_f, h.data()), sd[i]);
                continue;
            }
            if (a16) {   // formhp-cpuw4a16-1029: W4A16, fp32 activations (bf16 x widened, the fp32 h as is)
                const uint16_t* xt = x + (size_t) t * n_embd;
                for (int r = 0; r < n_ff; ++r) {
                    const float g = zc_mul(zc_row_dot_w16(wfmt, gu + (size_t) r * gu_row, nb_e, xt), sg[i]);
                    const float u = zc_mul(zc_row_dot_w16(wfmt, gu + (size_t) (n_ff + r) * gu_row, nb_e, xt), su[i]);
                    h[r] = zc_swiglu(g, u);
                }
                for (int r = 0; r < n_embd; ++r)
                    y[(size_t) e * n_embd + r] = zc_mul(zc_row_dot_w16(wfmt, dn + (size_t) r * dn_row, nb_f, h.data()), sd[i]);
                continue;
            }
            const int8_t* qt = &q[(size_t) t * n_embd];
            const float* dt = &dq[(size_t) t * (n_embd / ZC_QK8)];
            for (int r = 0; r < n_ff; ++r) {
                const float g = zc_mul(zc_row_dot(gu + (size_t) r * gu_row, nb_e, qt, dt), sg[i]);
                const float u = zc_mul(zc_row_dot(gu + (size_t) (n_ff + r) * gu_row, nb_e, qt, dt), su[i]);
                h[r] = zc_swiglu(g, u);
            }
            for (int b = 0; b < n_ff / ZC_QK8; ++b) hd[b] = zc_quant_block(&h[b * ZC_QK8], &hq[b * ZC_QK8]);
            for (int r = 0; r < n_embd; ++r)
                y[(size_t) e * n_embd + r] = zc_mul(zc_row_dot(dn + (size_t) r * dn_row, nb_f, hq.data(), hd.data()), sd[i]);
        }
    }
    for (int r = 0; r < n_rows; ++r) {
        float* o = out + (size_t) r * n_embd;
        if (row_ptr[r] == row_ptr[r + 1]) {
            std::memset(o, 0, sizeof(float) * (size_t) n_embd);
            continue;
        }
        for (int j = row_ptr[r]; j < row_ptr[r + 1]; ++j) {
            const int e = row_ent[j];
            const float w = ent_w[e];
            const float* ye = &y[(size_t) e * n_embd];
            if (j == row_ptr[r])
                for (int c = 0; c < n_embd; ++c) o[c] = zc_mul(w, ye[c]);
            else
                for (int c = 0; c < n_embd; ++c) o[c] = zc_fma(w, ye[c], o[c]);
        }
    }
    return 0;
}

// the arithmetic units on their own (tests compare them with the AVX2 library one by one)
float formhp_zc_sim_quant_block(const float* x, int8_t* q) { return zc_quant_block(x, q); }
float formhp_zc_sim_row_dot(const uint8_t* row, int32_t nb, const int8_t* q, const float* dq) { return zc_row_dot(row, nb, q, dq); }
float formhp_zc_sim_row_dot_a16(const uint8_t* row, int32_t nb, const float* a) { return zc_row_dot_a16(row, nb, a); }
float formhp_zc_sim_row_dot_a16_i4(const uint8_t* row, int32_t nb, const float* a) { return zc_row_dot_a16_i4(row, nb, a); }
int32_t formhp_zc_sim_wfmt_i4() { return ZC_WFMT_I4; }
// formhp-zca16-1029 (Q1 MUSS 1): the shared exp of this build (the door exports its own copy: formhp_door_det_expf)
float formhp_zc_sim_det_expf(float x) { return zc_exp(x); }
void formhp_zc_sim_fq4_row(const float* x, int32_t C, float* out) { xp_fq4_row(x, C, out); }

}  // extern "C"
