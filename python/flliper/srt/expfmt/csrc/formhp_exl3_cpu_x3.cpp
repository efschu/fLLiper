// SPDX-License-Identifier: Apache-2.0
// formhp-422b-1222: the CPU-tier row kernel of the expert format ``exl3`` with 16-BIT activations -- tqLLM's X3 kernels
// (third_party/tqllm/cpu_x3.cpp, Apache-2.0, PR #282 ecde18263e; one prefetch added, see its NOTICE) behind the tier engine's external-row contract
// (layers/moe/csrc/formhp_nvfp4_avx2.cpp KERNEL_EXT: gu_rows / rows_dot / row_bytes), for BOTH expert kinds:
//
//     gated         ff = silu(gate x) * (up x)                     rows [gate; up]   (2 matrices in the first GEMM)
//       with c > 0  ff = silu(min(gate x, c)) * clip(up x, -c, c)  (DeepSeek V4 / V4.1 swiglu_limit)
//     one matrix    ff = (c tanh(relu(up x) / c))^2                rows [up]         (NemoChonk; the gate type byte is GATE_ABSENT)
//
// Why a third kernel beside formhp_exl3_cpu.cpp (scalar) and formhp_exl3_cpu_fast.cpp (ExLlamaV3, int8 activations): the rule is
// 16-bit activations (21.12. / 22.12.). This kernel quantizes the Hadamard-transformed
// input to int16 with one scale per 16 values and sums exactly in int32; it reads the trellis in the CHECKPOINT's tile order
// ([in/16][out/16]), so the one byte form of every tier stays (nothing repacked).
//
// Type byte: bits 0..2 = floor(K) - 1, bits 3..4 = codebook (mul1 = 2 only), bit 5 = the down projection, bit 6 = half a bit more (K + 0.5);
// 0x80 = GATE_ABSENT.
// Run of the first GEMM: [gate trellis][up trellis][suh gate][suh up][svh gate][svh up] (one matrix: [trellis][suh][svh]); of the second:
// [trellis][suh][svh] -- expfmt/kernel_impl/exl3_rows.row_layout.
//
// Ranges: an output range [r0, r1) computes the whole 128-row bands it touches. A band's numbers do not depend on the range or on the
// token group beside it, so a split changes no bit.

#include "third_party/tqllm/cpu_x3.cpp"

#include <limits>

namespace {

using tqllm::cpu::X3BodyView;

constexpr int kAbsent = 0x80;
constexpr int kMaxM = 4;                 // token rows per kernel pass

struct Geo { int hidden = 0, inter = 0, act = 0; float clamp = 0.f; };   // act 0 = gated silu (clamp 0 = none), 1 = one matrix, clamped relu^2
Geo g_x;

inline int t_kh(int t) { return 2 * ((t & 7) + 1) + ((t >> 6) & 1); }      // the rate in half bits
inline bool t_down(int t) { return ((t >> 5) & 1) != 0; }
inline bool t_ok(int t) { return ((t >> 3) & 3) == 2 && (t >> 7) == 0 && t_kh(t) >= 3 && t_kh(t) <= 12 && (t_kh(t) % 2 == 0 || t_kh(t) <= 7); }
inline size_t tr_bytes(int n_in, int n_out, int KH) { return size_t(n_in / 16) * size_t(n_out / 16) * 16u * size_t(KH); }

inline X3BodyView view(const uint8_t* trellis, const uint8_t* suh, const uint8_t* svh, int n_in, int n_out, int KH) {
    X3BodyView v;
    v.trellis = reinterpret_cast<const uint16_t*>(trellis);
    v.suh = reinterpret_cast<const uint16_t*>(suh);
    v.svh = reinterpret_cast<const uint16_t*>(svh);
    v.rows = n_out; v.cols = n_in; v.kh = KH;
    return v;
}

struct Work {
    std::vector<float> xh, acc, ff[2];
    static float* at(std::vector<float>& v, size_t n) { if (v.size() < n) v.resize(n); return v.data(); }
};
thread_local Work t_w;

// out[t] + 128 * b for b in [b0, b1) = band b of (W x_t); `out[t]` addresses row 0 of the matrix' output
void bands(const X3BodyView& w, const float* const* x, int m, int b0, int b1, float* const* out) {
    const int blocks = w.cols / 128, n = (b1 - b0) * 128;
    float* xh = Work::at(t_w.xh, size_t(m) * w.cols);
    float sum[kMaxM];
    const float* xp[kMaxM];
    for (int t = 0; t < m; ++t) {
        float s = 0.f, *d = xh + size_t(t) * w.cols;
        for (int b = 0; b < blocks; ++b) s += tqllm::cpu::x3_pack_block128(x[t] + b * 128, w.suh + b * 128, d + b * 128);
        sum[t] = s;
        xp[t] = d;
    }
    float* acc = Work::at(t_w.acc, size_t(m) * n);
    float* ap[kMaxM];
    for (int t = 0; t < m; ++t) ap[t] = acc + size_t(t) * n;
    tqllm::cpu::x3_matmul_kslice(w, xp, m, 0, w.cols / 16, ap, false, b0 * 8, b1 * 8);
    for (int t = 0; t < m; ++t) {
        const float* one = ap[t];
        for (int b = b0; b < b1; ++b) tqllm::cpu::x3_finalize_band(w, b, &one, 1, sum[t], out[t] + size_t(b) * 128, b - b0);
    }
}

#ifdef TQ_X3_X86
// tanh by the rational approximation of Eigen (ptanh_float, MPL-2.0 coefficients): <= 3 ulp on [0, 7.9], 1 beyond
__attribute__((target("avx2,fma"))) inline __m256 tanh8(__m256 x) {
    x = _mm256_min_ps(x, _mm256_set1_ps(7.90531110763549805f));
    const __m256 z = _mm256_mul_ps(x, x);
    __m256 p = _mm256_set1_ps(-2.76076847742355e-16f);
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(2.00018790482477e-13f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(-8.60467152213735e-11f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(5.12229709037114e-08f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(1.48572235717979e-05f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(6.37261928875436e-04f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(4.89352455891786e-03f));
    p = _mm256_mul_ps(p, x);
    __m256 q = _mm256_set1_ps(1.19825839466702e-06f);
    q = _mm256_fmadd_ps(q, z, _mm256_set1_ps(1.18534705686654e-04f));
    q = _mm256_fmadd_ps(q, z, _mm256_set1_ps(2.26843463243900e-03f));
    q = _mm256_fmadd_ps(q, z, _mm256_set1_ps(4.89352518554385e-03f));
    return _mm256_div_ps(p, q);
}
__attribute__((target("avx2,fma"))) void relu2_avx2(const float* u, float* d, int n, float c) {
    const __m256 vc = _mm256_set1_ps(c), inv = _mm256_set1_ps(1.f / c), zero = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 8) {
        const __m256 x = _mm256_loadu_ps(u + i);
        const __m256 pos = _mm256_cmp_ps(x, zero, _CMP_NLE_UQ);          // NaN stays NaN
        if (_mm256_testz_ps(pos, pos)) { _mm256_storeu_ps(d + i, zero); continue; }
        // min_ps hands its SECOND operand on when one is NaN: the NaN lanes are put back from x
        __m256 r = _mm256_mul_ps(vc, tanh8(_mm256_mul_ps(x, inv)));
        r = _mm256_blendv_ps(r, x, _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
        _mm256_storeu_ps(d + i, _mm256_and_ps(_mm256_mul_ps(r, r), pos));
    }
}
#endif

// d = silu(min(g, c)) * clip(u, -c, c); c = 0: no limit. The comparisons are written so that a NaN stays one.
void act_swiglu(const float* g, const float* u, float* d, int n, float c) {
    const float lim = c > 0.f ? c : std::numeric_limits<float>::infinity();
    for (int i = 0; i < n; ++i) {
        const float a = g[i] > lim ? lim : g[i];
        const float b = u[i] > lim ? lim : (u[i] < -lim ? -lim : u[i]);
        d[i] = a / (1.f + std::exp(std::min(-a, 80.f))) * b;
    }
}

void act_relu2(const float* u, float* d, int n, float c) {
#ifdef TQ_X3_X86
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return relu2_avx2(u, d, n, c);
#endif
    for (int i = 0; i < n; ++i) {
        const float r = u[i] > 0.f ? c * std::tanh(u[i] / c) : (u[i] == u[i] ? 0.f : u[i]);
        d[i] = r * r;
    }
}

}  // namespace

extern "C" {

int fexl3x_abi() { return 1; }

// 1 = the int16 AVX2 kernel serves K 2..3 (KH 4..6), 0 = this host runs the portable form only (no gain over the scalar kernel)
int fexl3x_isa() {
#ifdef TQ_X3_X86
    return (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c")) ? 1 : 0;
#else
    return 0;
#endif
}

int fexl3x_configure(int hidden, int inter, int act, float clamp) {
    if (hidden <= 0 || inter <= 0 || hidden % 128 || inter % 128 || hidden > 65536 || inter > 65536) return -1;
    if (!(clamp >= 0.f && clamp <= 3.0e38f) || (act != 0 && !(act == 1 && clamp > 0.f))) return -2;
    g_x = Geo{hidden, inter, act, clamp};
    return 0;
}

// bytes of ONE row (the padded run divided by its rows); 0 = the absent gate of a one-matrix kind; -1 = not this kernel's
long long fexl3x_row_bytes(int type, long long n) {
    const int H = g_x.hidden, I = g_x.inter;
    if (H <= 0) return -1;
    if (type == kAbsent) return g_x.act == 1 ? 0 : -1;
    if (!t_ok(type)) return -1;
    size_t run, rows;
    if (!t_down(type)) {
        if (n != H) return -1;
        const size_t s = g_x.act == 1 ? 1u : 2u;
        run = s * (tr_bytes(H, I, t_kh(type)) + 2u * size_t(H + I));
        rows = s * size_t(I);
    } else {
        if (n != I) return -1;
        run = tr_bytes(I, H, t_kh(type)) + 2u * size_t(H + I);
        rows = size_t(H);
    }
    return static_cast<long long>((run + rows - 1) / rows);
}

// ff[t][r] for r0 <= r < r1 (rows of inter). `gate` = base of the first GEMM's run; a one-matrix expert's run starts there too (its gate
// rows are 0 bytes long)
int fexl3x_gu_rows(int tg, const uint8_t* gate, size_t, int tu, const uint8_t*, size_t, int n, const float* const* act, int nt,
                   float* const* ff, int r0, int r1, int) {
    const int H = g_x.hidden, I = g_x.inter;
    const bool one = g_x.act == 1;
    if (H <= 0 || n != H || nt <= 0 || !t_ok(tu) || t_down(tu) || (one ? tg != kAbsent : tg != tu)) return -1;
    if (r0 < 0 || r1 > I || r0 >= r1) return r0 == r1 ? 0 : -1;
    const int K = t_kh(tu), b0 = r0 / 128, b1 = (r1 - 1) / 128 + 1;
    const size_t tb = tr_bytes(H, I, K);
    const size_t s = one ? 1 : 2;
    const uint8_t *su = gate + s * tb, *sv = su + s * 2u * size_t(H);
    const X3BodyView wu = view(gate + (s - 1) * tb, su + (s - 1) * 2u * size_t(H), sv + (s - 1) * 2u * size_t(I), H, I, K);
    const int off = b0 * 128, len = (b1 - b0) * 128;
    for (int t0 = 0; t0 < nt; t0 += kMaxM) {
        const int m = std::min(kMaxM, nt - t0);
        float* u = Work::at(t_w.ff[0], size_t(m) * len);
        float *up[kMaxM], *gp[kMaxM];
        for (int t = 0; t < m; ++t) up[t] = u + size_t(t) * len - off;
        bands(wu, act + t0, m, b0, b1, up);
        if (one) {
            for (int t = 0; t < m; ++t) {
                act_relu2(up[t] + off, up[t] + off, len, g_x.clamp);
                std::memcpy(ff[t0 + t] + r0, up[t] + r0, size_t(r1 - r0) * sizeof(float));
            }
            continue;
        }
        const X3BodyView wg = view(gate, su, sv, H, I, K);
        float* g = Work::at(t_w.ff[1], size_t(m) * len);
        for (int t = 0; t < m; ++t) gp[t] = g + size_t(t) * len - off;
        bands(wg, act + t0, m, b0, b1, gp);
        for (int t = 0; t < m; ++t)
            act_swiglu(gp[t] + r0, up[t] + r0, ff[t0 + t] + r0, r1 - r0, g_x.clamp);
    }
    return 0;
}

// out[t][r] = scale * down_r(act[t]) for r0 <= r < r1 (rows of hidden)
int fexl3x_rows_dot(int type, const uint8_t* w, size_t, int n, const float* const* act, int nt, float* const* out, int r0, int r1,
                    float scale, int) {
    const int H = g_x.hidden, I = g_x.inter;
    if (H <= 0 || n != I || nt <= 0 || !t_ok(type) || !t_down(type)) return -1;
    if (r0 < 0 || r1 > H || r0 >= r1) return r0 == r1 ? 0 : -1;
    const int K = t_kh(type), b0 = r0 / 128, b1 = (r1 - 1) / 128 + 1, off = b0 * 128, len = (b1 - b0) * 128;
    const size_t tb = tr_bytes(I, H, K);
    const X3BodyView wd = view(w, w + tb, w + tb + 2u * size_t(I), I, H, K);
    for (int t0 = 0; t0 < nt; t0 += kMaxM) {
        const int m = std::min(kMaxM, nt - t0);
        float* y = Work::at(t_w.ff[0], size_t(m) * len);
        float* yp[kMaxM];
        for (int t = 0; t < m; ++t) yp[t] = y + size_t(t) * len - off;
        bands(wd, act + t0, m, b0, b1, yp);
        for (int t = 0; t < m; ++t)
            for (int r = r0; r < r1; ++r) out[t0 + t][r] = yp[t][r] * scale;
    }
    return 0;
}

// cpu-input-1228: the same two GEMMs cut along their INPUT instead of their output -- tqLLM's own way (x3_matmul_kslice over a range of input
// tiles, x3_finalize_band over the partial sums). A piece turns exactly its stretch of the input, once, and reads one unbroken stretch of the
// trellis; a band of the output has to turn the whole input for itself and reads 10 lines out of every 11 to 43 KiB. The price: every thread
// has sums of its own over all rows of the output, a second step adds them band by band and turns the sum back.
//
// Stage 0 = the first GEMM (matrix 0 = gate, 1 = up; a one-matrix kind has matrix 0 alone), stage 1 = the second one.
// `acc[t]` = the thread's sums of token t (all rows of the output), `sums[t]` = what else a band needs of the input: the sum over its turned
// values. A block of 128 inputs that two pieces share is turned by both (0.1 us) and counts into `sums` with the piece that has its first tile.
int fexl3x_slice(int stage, int mat, int type, const uint8_t* run, const float* const* act, int nt, int k0, int k1, float* const* acc,
                 float* sums, int add) {
    const int H = g_x.hidden, I = g_x.inter, m0 = g_x.act == 1 ? 1 : 2;
    if (H <= 0 || nt <= 0 || (stage != 0 && stage != 1) || !t_ok(type) || t_down(type) != (stage == 1)) return -1;
    const int n_in = stage ? I : H, n_out = stage ? H : I, mats = stage ? 1 : m0, K = t_kh(type);
    if (mat < 0 || mat >= mats || k0 < 0 || k0 >= k1 || k1 > n_in / 16) return -1;
    const size_t tb = tr_bytes(n_in, n_out, K);
    const uint8_t *su = run + size_t(mats) * tb, *sv = su + size_t(mats) * 2u * size_t(n_in);
    const X3BodyView w = view(run + size_t(mat) * tb, su + size_t(mat) * 2u * size_t(n_in), sv + size_t(mat) * 2u * size_t(n_out), n_in, n_out, K);
    const int b0 = k0 / 8, b1 = (k1 + 7) / 8, wide = (b1 - b0) * 128;
    float* xh = Work::at(t_w.xh, size_t(kMaxM) * wide);
    const float* xp[kMaxM];
    for (int t0 = 0; t0 < nt; t0 += kMaxM) {
        const int m = std::min(kMaxM, nt - t0);
        for (int t = 0; t < m; ++t) {
            float s = add ? sums[t0 + t] : 0.f;
            for (int b = b0; b < b1; ++b) {
                const float one = tqllm::cpu::x3_pack_block128(act[t0 + t] + b * 128, w.suh + b * 128, xh + size_t(t) * wide + (b - b0) * 128);
                if (b * 8 >= k0) s += one;
            }
            sums[t0 + t] = s;
            xp[t] = xh + size_t(t) * wide + (k0 - b0 * 8) * 16;
        }
        tqllm::cpu::x3_matmul_kslice(w, xp, m, k0, k1, acc + t0, add != 0, 0, n_out / 16);
    }
    return 0;
}

// Bands [b0, b1) of 128 rows of a stage's output from everybody's sums. parts[(mat * nt + t) * stride + p], p < n_parts[mat] = part p of
// token t's sums under matrix mat; sums[mat * nt + t] = the parts' `sums` added up. Stage 0: out[t] = the activation's rows; stage 1: the
// expert's result times `scale`.
int fexl3x_close(int stage, int type, const uint8_t* run, int nt, const float* const* parts, const int* n_parts, int stride, const float* sums,
                 int b0, int b1, float* const* out, float scale) {
    const int H = g_x.hidden, I = g_x.inter, m0 = g_x.act == 1 ? 1 : 2;
    if (H <= 0 || nt <= 0 || (stage != 0 && stage != 1) || !t_ok(type) || t_down(type) != (stage == 1)) return -1;
    const int n_in = stage ? I : H, n_out = stage ? H : I, mats = stage ? 1 : m0, K = t_kh(type);
    if (b0 < 0 || b0 > b1 || b1 > n_out / 128) return -1;
    const size_t tb = tr_bytes(n_in, n_out, K);
    const uint8_t *su = run + size_t(mats) * tb, *sv = su + size_t(mats) * 2u * size_t(n_in);
    alignas(32) float y[2][128];
    for (int b = b0; b < b1; ++b)
        for (int t = 0; t < nt; ++t) {
            for (int m = 0; m < mats; ++m) {
                const X3BodyView w = view(run + size_t(m) * tb, su + size_t(m) * 2u * size_t(n_in), sv + size_t(m) * 2u * size_t(n_out), n_in, n_out, K);
                tqllm::cpu::x3_finalize_band(w, b, parts + size_t(m * nt + t) * stride, n_parts[m], sums[m * nt + t], y[m], b);
            }
            float* d = out[t] + size_t(b) * 128;
            if (stage) for (int r = 0; r < 128; ++r) d[r] = y[0][r] * scale;
            else if (mats == 1) act_relu2(y[0], d, 128, g_x.clamp);
            else act_swiglu(y[0], y[1], d, 128, g_x.clamp);
        }
    return 0;
}

// ONE expert, one thread, contiguous token rows (reference driver, self-test, bench)
int fexl3x_expert_forward(int tg, int tu, const uint8_t* gu, int td, const uint8_t* down, const float* x, int nt, float* out) {
    const int H = g_x.hidden, I = g_x.inter;
    if (H <= 0 || nt <= 0) return -1;
    std::vector<float> h(size_t(nt) * I);
    std::vector<const float*> X(nt), Hp(nt);
    std::vector<float*> F(nt), O(nt);
    for (int t = 0; t < nt; ++t) {
        X[t] = x + size_t(t) * H;
        F[t] = h.data() + size_t(t) * I;
        Hp[t] = F[t];
        O[t] = out + size_t(t) * H;
    }
    const int rc = fexl3x_gu_rows(tg, gu, 0, tu, gu, 0, H, X.data(), nt, F.data(), 0, I, 0);
    return rc ? rc : fexl3x_rows_dot(td, down, 0, I, Hp.data(), nt, O.data(), 0, H, 1.f, 0);
}

}  // extern "C"
