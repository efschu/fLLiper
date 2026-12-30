// SPDX-License-Identifier: Apache-2.0
// formhp-exl3-1121: the FAST CPU-tier row kernel of the expert format ``exl3`` -- ExLlamaV3's own CPU MoE kernels
// (third_party/exllamav3/cpu/moe_mul1.cpp, MIT, v1.6.7, an unmodified copy) behind the tier engine's external-row contract
// (layers/moe/csrc/formhp_nvfp4_avx2.cpp KERNEL_EXT: gu_rows / rows_dot / row_bytes). The contract, the row layout and the type
// byte are those of the scalar kernel beside this file (formhp_exl3_cpu.cpp): the two are exchangeable function for function.
//
// Why (FINDING boot X3A15, 21.11.): after a long prefill the decode ran 80-950 cold lookups a round on the CPU tier
// (the room's lent experts) -- 2 to 18 s a round on the scalar kernel (5.9-19.7 ms a lookup), 3.4-3.9 tok/s for 55 s and 150 s.
// ExLlamaV3's kernel does the same lookup in 0.4-0.6 ms on one thread of this host (Ryzen 5950X, its AVX2 tier): the mul1 codebook
// is affine in a byte sum, so the decode and the activation product fuse into integer dot products over int8 activations.
//
// What is computed is what ExLlamaV3 computes for an expert on the CPU:
//     prepare   x * suh -> H128 -> one int8 scale per token row (a row with many zeros is split in two: "wide")
//     tiles     integer GEMV straight from the packed trellis (the checkpoint's layout, nothing repacked: swz = 0)
//     output    fold the wide rows -> H128 * svh per 128-block
//     gate/up   silu(gate) * up        down   * scale
// Limits (the kernels'): codebook mul1 only, integer K in [1, 8]. Another checkpoint keeps the scalar kernel.
//
// Row ranges: an output range [r0, r1) computes the whole 128-blocks it touches (8 tiles each; the kernels have no per-tile edge).
// The input preparation is per token row over the whole input, the tile sums are integers: a range split changes no bit.
// Token rows go through in groups of MAX_M (4); a row's numbers do not depend on its group (its own scale, its own accumulators).

#include "third_party/exllamav3/cpu/moe_mul1.cpp"

#if (defined(__x86_64__) || defined(__i386__))

namespace {

struct FGeo { int hidden = 0; int inter = 0; };
FGeo f_geo;

inline int ft_k(int t) { return (t & 7) + 1; }
inline int ft_cb(int t) { return (t >> 3) & 3; }
inline int ft_down(int t) { return (t >> 5) & 1; }
inline bool ft_ok(int t) { return ft_cb(t) == 2 && (t >> 6) == 0; }          // mul1 only
inline bool f_geo_ok() { return f_geo.hidden > 0 && f_geo.inter > 0; }
inline size_t f_trellis_bytes(int k_in, int n_out, int K) {
    return static_cast<size_t>(k_in / 16) * static_cast<size_t>(n_out / 16) * 16u * static_cast<size_t>(K) * 2u;
}

// one matrix's work area of this thread: the token rows as one block, the prepared input, the GEMV rows
struct FWork {
    std::vector<float> rows, tin, tout;
    std::vector<int32_t> splat, dup, pair;
    PreparedIn p{};
    void fit(int k, int n) {
        auto grow = [](auto& v, size_t want) { if (v.size() < want) v.resize(want); };
        const size_t sk = static_cast<size_t>(MAX_SLOTS) * k;
        grow(rows, static_cast<size_t>(MAX_M) * k);
        grow(tin, sk); grow(splat, sk); grow(dup, sk); grow(pair, sk / 2);
        grow(tout, static_cast<size_t>(MAX_SLOTS) * n);
        p.tin = tin.data(); p.splat32 = splat.data(); p.splat_dup = dup.data(); p.splat_pair = pair.data();
    }
};
thread_local FWork f_work[2];

inline MoeCpuMatrix f_matrix(const uint16_t* trellis, const uint16_t* suh, const uint16_t* svh, int k, int n, int bits) {
    MoeCpuMatrix m{};
    m.trellis = trellis;
    m.suh = reinterpret_cast<const at::Half*>(suh);
    m.svh = reinterpret_cast<const at::Half*>(svh);
    m.bias = nullptr;
    m.k = k; m.n = n; m.bits = bits; m.hb = 0; m.swz = 0;
    return m;
}

// ``mat`` on the token rows act[t0 .. t0 + m) (m <= MAX_M) for the output blocks [b0, b1): -> the token rows' outputs, row r at
// ret + r * mat.n, valid in the columns of those blocks (ExLlamaV3's decode path: prepare, tiles, fold, output transform)
inline float* f_gemv(FWork& w, const MoeCpuMatrix& mat, const float* const* act, int t0, int m, int b0, int b1) {
    static const int idx[MAX_M] = {0, 1, 2, 3};
    w.fit(mat.k, mat.n);
    for (int r = 0; r < m; ++r)
        std::memcpy(w.rows.data() + static_cast<size_t>(r) * mat.k, act[t0 + r], static_cast<size_t>(mat.k) * sizeof(float));
    prepare_rows(mat, nullptr, w.rows.data(), mat.k, idx, m, w.p);
    float* tout = w.tout.data();
    run_rows(mat, w.p, tout, b0 * 8, b1 * 8);
    fold_rows(tout, w.p, m, mat.n, b0 * 128, b1 * 128);
    for (int r = 0; r < m; ++r)
        for (int b = b0; b < b1; ++b)
            transform_out_block(mat, tout + static_cast<size_t>(r) * mat.n, b * 128);
    return tout;
}

}  // namespace

extern "C" {

int fexl3f_abi() { return 1; }

// the kernels' ISA tier of this host: 0 scalar, 1 AVX2, 2 AVX-512BW, 3 +VNNI, 4 +VBMI (0 = no gain over the scalar kernel)
int fexl3f_isa() { return static_cast<int>(g_isa); }

int fexl3f_configure(int hidden, int inter) {
    if (hidden <= 0 || inter <= 0 || hidden % 128 || inter % 128 || hidden > 65536 || inter > 65536) return -1;
    f_geo.hidden = hidden;
    f_geo.inter = inter;
    return 0;
}

// the scalar kernel's rule (formhp_exl3_cpu.cpp): the padded run divided by its rows
long long fexl3f_row_bytes(int type, long long n) {
    if (!f_geo_ok() || !ft_ok(type)) return -1;
    const int K = ft_k(type), H = f_geo.hidden, I = f_geo.inter;
    size_t run, rows;
    if (!ft_down(type)) {
        if (n != H) return -1;
        run = 2 * f_trellis_bytes(H, I, K) + 4u * static_cast<size_t>(H) + 4u * static_cast<size_t>(I);
        rows = 2u * static_cast<size_t>(I);
    } else {
        if (n != I) return -1;
        run = f_trellis_bytes(I, H, K) + 2u * static_cast<size_t>(I) + 2u * static_cast<size_t>(H);
        rows = static_cast<size_t>(H);
    }
    return static_cast<long long>((run + rows - 1) / rows);
}

// ff[t][r] = silu(gate_r(act[t])) * up_r(act[t]) for r0 <= r < r1 (rows of inter); `gate` is the base of the gu run
int fexl3f_gu_rows(int tg, const uint8_t* gate, size_t rb_g, int tu, const uint8_t* up, size_t rb_u, int n, const float* const* act,
                   int nt, float* const* ff, int r0, int r1, int arith) {
    (void) rb_g; (void) rb_u; (void) up; (void) arith;
    if (!f_geo_ok() || !ft_ok(tg) || !ft_ok(tu) || ft_down(tg) || ft_down(tu) || n != f_geo.hidden || nt <= 0) return -1;
    const int H = f_geo.hidden, I = f_geo.inter, K = ft_k(tg);
    if (r0 < 0 || r1 > I || r0 >= r1) return r0 == r1 ? 0 : -1;
    if (K != ft_k(tu)) return -1;                                           // one w13 field: gate and up share the layer's rate
    const size_t tb = f_trellis_bytes(H, I, K);
    const uint16_t* su = reinterpret_cast<const uint16_t*>(gate + 2 * tb);
    const uint16_t* sv = su + 2 * static_cast<size_t>(H);
    const MoeCpuMatrix mg = f_matrix(reinterpret_cast<const uint16_t*>(gate), su, sv, H, I, K);
    const MoeCpuMatrix mu = f_matrix(reinterpret_cast<const uint16_t*>(gate + tb), su + H, sv + I, H, I, K);
    const int b0 = r0 / 128, b1 = (r1 - 1) / 128 + 1;
    const float exp_max = 80.0f;                                            // ExLlamaV3's bound (apply_activation, silu)
    for (int t0 = 0; t0 < nt; t0 += MAX_M) {
        const int m = std::min(MAX_M, nt - t0);
        const float* g = f_gemv(f_work[0], mg, act, t0, m, b0, b1);
        const float* u = f_gemv(f_work[1], mu, act, t0, m, b0, b1);
        for (int r = 0; r < m; ++r) {
            const float* gr = g + static_cast<size_t>(r) * I;
            const float* ur = u + static_cast<size_t>(r) * I;
            float* dst = ff[t0 + r];
            for (int c = r0; c < r1; ++c) {
                const float gv = gr[c];
                dst[c] = gv / (1.0f + std::exp(std::min(-gv, exp_max))) * ur[c];
            }
        }
    }
    return 0;
}

// out[t][r] = scale * down_r(act[t]) for r0 <= r < r1 (rows of hidden); n = inter, `w` the base of the down run
int fexl3f_rows_dot(int type, const uint8_t* w, size_t row_bytes, int n, const float* const* act, int nt, float* const* out,
                    int r0, int r1, float scale, int arith) {
    (void) row_bytes; (void) arith;
    if (!f_geo_ok() || !ft_ok(type) || !ft_down(type) || n != f_geo.inter || nt <= 0) return -1;
    const int H = f_geo.hidden, I = f_geo.inter, K = ft_k(type);
    if (r0 < 0 || r1 > H || r0 >= r1) return r0 == r1 ? 0 : -1;
    const size_t tb = f_trellis_bytes(I, H, K);
    const uint16_t* su = reinterpret_cast<const uint16_t*>(w + tb);
    const uint16_t* sv = su + static_cast<size_t>(I);
    const MoeCpuMatrix md = f_matrix(reinterpret_cast<const uint16_t*>(w), su, sv, I, H, K);
    const int b0 = r0 / 128, b1 = (r1 - 1) / 128 + 1;
    for (int t0 = 0; t0 < nt; t0 += MAX_M) {
        const int m = std::min(MAX_M, nt - t0);
        const float* d = f_gemv(f_work[0], md, act, t0, m, b0, b1);
        for (int r = 0; r < m; ++r) {
            const float* dr = d + static_cast<size_t>(r) * H;
            float* dst = out[t0 + r];
            for (int c = r0; c < r1; ++c) dst[c] = dr[c] * scale;
        }
    }
    return 0;
}

// ONE expert, single thread, contiguous token rows: x [nt, hidden] fp32 -> out [nt, hidden] fp32 (reference driver, self-test)
int fexl3f_expert_forward(int tg, const uint8_t* gu, int td, const uint8_t* down, const float* x, int nt, float* out) {
    if (!f_geo_ok() || nt <= 0) return -1;
    const int H = f_geo.hidden, I = f_geo.inter;
    std::vector<float> h(static_cast<size_t>(nt) * I);
    std::vector<const float*> X(nt), Hp(nt);
    std::vector<float*> F(nt), O(nt);
    for (int t = 0; t < nt; ++t) {
        X[t] = x + static_cast<size_t>(t) * H;
        F[t] = h.data() + static_cast<size_t>(t) * I;
        Hp[t] = F[t];
        O[t] = out + static_cast<size_t>(t) * H;
    }
    if (fexl3f_gu_rows(tg, gu, 0, tg, gu, 0, H, X.data(), nt, F.data(), 0, I, 0)) return -1;
    return fexl3f_rows_dot(td, down, 0, I, Hp.data(), nt, O.data(), 0, H, 1.0f, 0);
}

}  // extern "C"

#endif
