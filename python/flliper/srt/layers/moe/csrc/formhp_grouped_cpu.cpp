// SPDX-License-Identifier: Apache-2.0
// formhp-expfmt-more-1030: the standalone build of the grouped CPU kernel (formhp_grouped_blk.h) -- the same row primitives the
// tier engine runs as KERNEL_GROUPED (formhp_nvfp4_avx2.cpp includes the header), exported for the unit tests and for single-expert
// use. Threads only here (std::thread over rows); the tier engine brings its own pool.
#include <thread>
#include <vector>

#include "formhp_grouped_blk.h"

namespace {

template <class F>
void parallel_rows(int rows, int nthreads, F&& fn) {
    nthreads = std::max(1, std::min(nthreads, rows / 8 > 0 ? rows / 8 : 1));
    if (nthreads == 1) { fn(0, rows); return; }
    std::vector<std::thread> th;
    const int per = (rows + nthreads - 1) / nthreads;
    for (int i = 0; i < nthreads; ++i) {
        const int a = i * per, b = std::min(rows, a + per);
        if (a < b) th.emplace_back([&fn, a, b] { fn(a, b); });
    }
    for (auto& t : th) t.join();
}

std::vector<const void*> row_ptrs(const float* x, int64_t stride, int nt) {
    std::vector<const void*> p(nt);
    for (int t = 0; t < nt; ++t) p[t] = x + (size_t) t * stride;
    return p;
}

}  // namespace

extern "C" {

int fhg_desc_size() { return (int) sizeof(FhgDesc); }
int fhg_blk_bytes(const FhgDesc* d) { return fhg::geom(*d).blk_bytes; }
int fhg_vector_isa() {
#if defined(FHG_SCALAR)
    return 0;
#else
    return 2;   // AVX2
#endif
}

void fhg_dequant_rows(const FhgDesc* d, const uint8_t* w, int64_t row_bytes, int n, int r0, int r1, float* out) {
    fhg::dequant_rows(*d, w, (size_t) row_bytes, n, r0, r1, out);
}

// y[t * y_stride + r] = factor * (row_r . x_t), rows [r0, r1)
void fhg_matvec(const FhgDesc* d, const uint8_t* w, int64_t row_bytes, int n, float factor, const float* x, int64_t x_stride, int nt,
                float* y, int64_t y_stride, int r0, int r1, int nthreads) {
    auto X = row_ptrs(x, x_stride, nt);
    std::vector<float*> Y(nt);
    for (int t = 0; t < nt; ++t) Y[t] = y + (size_t) t * y_stride;
    parallel_rows(r1 - r0, nthreads, [&](int a, int b) {
        fhg::down_rows(*d, w, (size_t) row_bytes, n, factor, X.data(), nt, Y.data(), r0 + a, r0 + b);
    });
}

// One expert in the tier's form: gu [2*n_ff rows], down [n_embd rows]; out[t][:] = sd * down(silu(sg gate x) (su up x)).
void fhg_expert(const FhgDesc* d, const uint8_t* gu, const uint8_t* down, int n_embd, int n_ff, float sg, float su, float sd,
                const float* x, int nt, float* out, int nthreads) {
    const fhg::Geom G = fhg::geom(*d);
    const size_t gu_row = (size_t) (n_embd / fhg::BLK) * G.blk_bytes, dn_row = (size_t) (n_ff / fhg::BLK) * G.blk_bytes;
    std::vector<float> ff((size_t) nt * n_ff);
    auto X = row_ptrs(x, n_embd, nt);
    std::vector<float*> F(nt), O(nt);
    for (int t = 0; t < nt; ++t) { F[t] = ff.data() + (size_t) t * n_ff; O[t] = out + (size_t) t * n_embd; }
    parallel_rows(n_ff, nthreads, [&](int a, int b) {
        fhg::gu_rows(*d, gu, gu_row, (size_t) n_ff * gu_row, n_embd, sg, su, X.data(), nt, F.data(), a, b);
    });
    std::vector<const void*> A(nt);
    for (int t = 0; t < nt; ++t) A[t] = F[t];
    parallel_rows(n_embd, nthreads, [&](int a, int b) {
        fhg::down_rows(*d, down, dn_row, n_ff, sd, A.data(), nt, O.data(), a, b);
    });
}

// nemochonk-1219 (e1): one expert of ANY kind in the tier's form -- act 0: ``fhg_expert`` (gu = gate rows then up rows); act 1: gu
// holds the n_ff up rows alone, out[t][:] = sd * down(clamped_relu2(su up x)).
int fhg_kind_size() { return (int) sizeof(FhgKind); }

int fhg_expert_kind(const FhgDesc* d, const FhgKind* kind, const uint8_t* gu, const uint8_t* down, int n_embd, int n_ff, float sg,
                    float su, float sd, const float* x, int nt, float* out, int nthreads) {
    if (kind->act == fhg::ACT_SWIGLU) { fhg_expert(d, gu, down, n_embd, n_ff, sg, su, sd, x, nt, out, nthreads); return 0; }
    if (kind->act != fhg::ACT_CLAMPED_RELU2 || !(kind->clamp > 0.f)) return -1;
    const fhg::Geom G = fhg::geom(*d);
    const size_t gu_row = (size_t) (n_embd / fhg::BLK) * G.blk_bytes, dn_row = (size_t) (n_ff / fhg::BLK) * G.blk_bytes;
    std::vector<float> ff((size_t) nt * n_ff);
    auto X = row_ptrs(x, n_embd, nt);
    std::vector<float*> F(nt), O(nt);
    for (int t = 0; t < nt; ++t) { F[t] = ff.data() + (size_t) t * n_ff; O[t] = out + (size_t) t * n_embd; }
    parallel_rows(n_ff, nthreads, [&](int a, int b) {
        fhg::u_rows(*d, *kind, gu, gu_row, n_embd, su, X.data(), nt, F.data(), a, b);
    });
    std::vector<const void*> A(nt);
    for (int t = 0; t < nt; ++t) A[t] = F[t];
    parallel_rows(n_embd, nthreads, [&](int a, int b) {
        fhg::down_rows(*d, down, dn_row, n_ff, sd, A.data(), nt, O.data(), a, b);
    });
    return 0;
}

// the activation alone, elementwise over n values (the oracle check of the kernel's own function)
void fhg_clamped_relu2(const float* y, float* out, long long n, float clamp) {
    for (long long i = 0; i < n; ++i) out[i] = fhg::clamped_relu2(y[i], clamp);
}

// ---- formhp-expfmt-more-1030: the tier engine's EXTERNAL row kernel contract (formhp_nvfp4_avx2.cpp formhp_set_ext_kernel, the
// mechanism the GGUF entry introduced): rows carry the format word bit 24 + type FHG_TYPE in each of the three type bytes; row
// sizes come from fhg_ext_row_bytes; the descriptor is this library's process-wide boot descriptor (fhg_set_boot_desc).
// ``arith`` is ignored: the group formats compute W*A16 only.
#define FHG_TYPE 0xF0
// nemochonk-1219 (e1): the type byte of an ABSENT gate matrix (the one-matrix kind): its rows are 0 bytes, the up rows start at gu
#define FHG_NONE 0xF1

int fhg_set_boot_desc(const FhgDesc* d) {
    const fhg::Geom G = fhg::geom(*d);
    if (d->blk_bytes != G.blk_bytes) return -1;
    fhg::boot_desc() = *d;
    return G.blk_bytes;
}

// nemochonk-1219 (e1): the boot's expert kind for the external row functions; returns the kind's act, -1 = refused
int fhg_set_boot_kind(const FhgKind* k) {
    if (k->act != fhg::ACT_SWIGLU && !(k->act == fhg::ACT_CLAMPED_RELU2 && k->clamp > 0.f)) return -1;
    fhg::boot_kind() = *k;
    return k->act;
}

long long fhg_ext_row_bytes(int type, long long n) {
    if (type == FHG_NONE) return (n <= 0 || n % fhg::BLK) ? -1 : 0;
    if (type != FHG_TYPE || n <= 0 || n % fhg::BLK) return -1;
    return (n / fhg::BLK) * (long long) fhg::geom(fhg::boot_desc()).blk_bytes;
}

int fhg_ext_gu_rows(int tg, const uint8_t* gate, size_t rb_g, int tu, const uint8_t* up, size_t rb_u, int n, const float* const* act,
                    int nt, float* const* ff, int r0, int r1, int /*arith*/) {
    const FhgDesc& d = fhg::boot_desc();
    const fhg::Geom G = fhg::geom(d);
    const size_t want = (size_t) (n / fhg::BLK) * G.blk_bytes;
    const FhgKind& kind = fhg::boot_kind();
    if (tg == FHG_NONE) {   // the one-matrix kind: rows without a gate are computed only by a boot of that kind (never as SwiGLU)
        if (kind.act != fhg::ACT_CLAMPED_RELU2 || tu != FHG_TYPE || n % fhg::BLK || rb_g != 0 || rb_u != want || nt <= 0) return -1;
        fhg::u_rows(d, kind, up, rb_u, n, 1.f, (const void* const*) act, nt, ff, r0, r1);
        return 0;
    }
    if (kind.act != fhg::ACT_SWIGLU) return -1;   // gate + up rows under a one-matrix boot: another model's rows
    if (tg != FHG_TYPE || tu != FHG_TYPE || n % fhg::BLK || rb_g != want || rb_u != want || nt <= 0) return -1;
    // gate rows at ``gate``, up rows at ``up``: gu_rows' (blob, up_off) form with up_off = up - gate
    fhg::gu_rows(d, gate, rb_g, (size_t) (up - gate), n, 1.f, 1.f, (const void* const*) act, nt, ff, r0, r1);
    return 0;
}

int fhg_ext_rows_dot(int type, const uint8_t* w, size_t rb, int n, const float* const* act, int nt, float* const* out, int r0, int r1,
                     float scale, int /*arith*/) {
    const FhgDesc& d = fhg::boot_desc();
    if (type != FHG_TYPE || n % fhg::BLK || rb != (size_t) (n / fhg::BLK) * fhg::geom(d).blk_bytes || nt <= 0) return -1;
    fhg::down_rows(d, w, rb, n, scale, (const void* const*) act, nt, out, r0, r1);
    return 0;
}

}  // extern "C"
