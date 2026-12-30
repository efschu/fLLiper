// SPDX-License-Identifier: Apache-2.0
// formhp-exl3-1121: the CPU-tier row kernel of the expert format ``exl3`` on the tier engine's external-row contract
// (layers/moe/csrc/formhp_nvfp4_avx2.cpp KERNEL_EXT: gu_rows / rows_dot / row_bytes, registered by formhp_set_ext_kernel).
//
// An expert's CPU rows are the checkpoint's own bytes as two runs (expfmt/kernel_impl/exl3_rows.py), nothing converted:
//     gu    [ gate trellis | up trellis | suh gate | suh up | svh gate | svh up | zero pad to a whole number of rows ]
//     down  [ down trellis | suh | svh | zero pad ]
// trellis int16 [in/16, out/16, 16 K] (tile (i, o) at (i * out/16 + o) * 16 K), suh / svh fp16. The engine sizes a run as
// rows x row_bytes(type, n), so row_bytes is the padded run divided by its rows (gu: 2 x inter rows, down: hidden rows).
//
// The number of ONE projection, as ExLlamaV3 reconstructs it (expfmt/exl3_codec.py is the reference, bit for bit in the decode):
//     y = H128( H128(x * suh) . T ) * svh        T[in, out] = the codebook values of the tiles, H128 = blockwise Hadamard / sqrt(128)
// Output rows are computed per 128-block (the output rotation mixes a block): a row range [r0, r1) computes every block it touches,
// each block with the same operations in the same order whatever the range -- the engine's row split does not change a bit.
// Activations are the engine's fp32 rows, sums fp32 (no int8 activation here; ExLlamaV3's int8 CPU kernel is the later, faster step).
//
// Type byte of the format word: bits 0..2 = K - 1, bits 3..4 = codebook (0 3inst, 1 mcg, 2 mul1), bit 5 = down projection.
// The geometry (hidden, inter) is the model's, set once per process (fexl3_configure): the contract hands a kernel the input width only.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

constexpr int HAD = 128;
constexpr int TILE = 16;
constexpr int CB_3INST = 0, CB_MCG = 1, CB_MUL1 = 2;

struct Geo { int hidden = 0; int inter = 0; };
Geo g_geo;

float g_cb[3][65536];
uint8_t g_row[256], g_col[256];
std::once_flag g_once;

inline double half_to_double(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    double v;
    if (e == 0) v = std::ldexp((double) m, -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = std::ldexp(1.0 + (double) m / 1024.0, e - 15);
    return (h & 0x8000) ? -v : v;
}

// round to nearest even to IEEE half (finite input; the process's default rounding mode)
inline uint16_t double_to_half(double v) {
    const uint16_t sign = std::signbit(v) ? 0x8000 : 0;
    const double a = std::fabs(v);
    if (a == 0.0) return sign;
    int e;
    (void) std::frexp(a, &e);
    int E = e - 1;                                        // a = 1.f * 2^E
    if (E < -14) return sign | (uint16_t) std::nearbyint(std::ldexp(a, 24));
    double r = std::nearbyint(std::ldexp(a, 10 - E));     // [1024, 2048]
    if (r >= 2048.0) { r = 1024.0; E += 1; }
    if (E > 15) return sign | 0x7C00;
    return sign | (uint16_t) ((E + 15) << 10) | (uint16_t) ((int) r - 1024);
}

void init_tables() {
    const double k_inv = half_to_double(0x1EEE), k_bias = half_to_double(0xC931);
    for (uint32_t s = 0; s < 65536; ++s) {
        uint32_t x = s * 0x83DCD12Du;
        const uint32_t bsum = (x & 0xff) + ((x >> 8) & 0xff) + ((x >> 16) & 0xff) + (x >> 24);
        g_cb[CB_MUL1][s] = (float) half_to_double(double_to_half((1024.0 + (double) bsum) * k_inv + k_bias));     // one rounding (hfma)
        for (int cb = 0; cb < 2; ++cb) {
            x = cb == CB_MCG ? s * 0xCBAC1FEDu : s * 89226354u + 64248484u;
            x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
            g_cb[cb][s] = (float) half_to_double(double_to_half(half_to_double((uint16_t) (x & 0xffff)) + half_to_double((uint16_t) (x >> 16))));
        }
    }
    for (int e = 0; e < 256; ++e) {                       // reconstruct.cu: 32 lanes x 8 elements -> (row, col) of the 16 x 16 tile
        const int lane = e / 8, j = e % 8;
        g_row[e] = (uint8_t) (2 * (lane % 4) + (j & 1) + 8 * ((j >> 1) & 1));
        g_col[e] = (uint8_t) (2 * (lane / 8) + ((lane >> 2) & 1) + 8 * (j >> 2));
    }
}

inline int type_k(int t) { return (t & 7) + 1; }
inline int type_cb(int t) { return (t >> 3) & 3; }
inline int type_down(int t) { return (t >> 5) & 1; }
inline bool type_ok(int t) { return type_cb(t) <= CB_MUL1 && (t >> 6) == 0; }

inline size_t trellis_bytes(int k_in, int n_out, int K) { return (size_t) (k_in / TILE) * (size_t) (n_out / TILE) * 16u * (size_t) K * 2u; }

// one tile -> tm[row][col] (row = input index in the tile, col = output index)
inline void decode_tile(const uint16_t* w, int K, const float* cb, float tm[TILE][TILE]) {
    uint8_t by[2 + 256];
    const int nby = 32 * K;
    for (int i = 0; i < 8 * K; ++i) {                     // the stream: uint32 words, most significant byte first
        const uint32_t word = (uint32_t) w[2 * i] | ((uint32_t) w[2 * i + 1] << 16);
        by[2 + 4 * i + 0] = (uint8_t) (word >> 24);
        by[2 + 4 * i + 1] = (uint8_t) (word >> 16);
        by[2 + 4 * i + 2] = (uint8_t) (word >> 8);
        by[2 + 4 * i + 3] = (uint8_t) word;
    }
    by[0] = by[2 + nby - 2];                              // the stream is cyclic: the first windows reach back over its end
    by[1] = by[2 + nby - 1];
    for (int e = 0; e < 256; ++e) {
        const int b1 = (e + 1) * K, j = (b1 - 1) / 8, sh = 8 * (j + 1) - b1;
        const uint32_t v = ((uint32_t) by[j] << 16) | ((uint32_t) by[j + 1] << 8) | (uint32_t) by[j + 2];
        tm[g_row[e]][g_col[e]] = cb[(v >> sh) & 0xffff];
    }
}

inline void fwht128(float* a) {                           // the reference's butterflies in its order, then / sqrt(128)
    for (int h = 1; h < HAD; h *= 2)
        for (int i = 0; i < HAD; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const float x = a[j], y = a[j + h];
                a[j] = x + y;
                a[j + h] = x - y;
            }
    const float s = 0.08838834764831845f;                 // float32(128 ** -0.5)
    for (int i = 0; i < HAD; ++i) a[i] *= s;
}

struct Scratch {
    std::vector<float> xr[2], inner[2], sc;
};
thread_local Scratch tl;

// xr[t] = H128(act[t] * suh) for nt tokens of width k
inline void rotate_in(const float* const* act, int nt, int k, const uint16_t* suh, std::vector<float>& xr, std::vector<float>& sc) {
    xr.resize((size_t) nt * k);
    sc.resize((size_t) k);
    for (int i = 0; i < k; ++i) sc[i] = (float) half_to_double(suh[i]);
    for (int t = 0; t < nt; ++t) {
        float* d = xr.data() + (size_t) t * k;
        for (int i = 0; i < k; ++i) d[i] = act[t][i] * sc[i];
        for (int b = 0; b < k / HAD; ++b) fwht128(d + b * HAD);
    }
}

// inner[t][c] = sum over the input index of xr[t][i] * T[i, 128 ob + c] -- tiles ascending in the input, rows ascending in a tile
inline void block_inner(const uint16_t* trellis, int k_in, int n_out, int K, const float* cb, const float* xr, int nt, int ob,
                        float* inner) {
    const int ki = k_in / TILE, no = n_out / TILE;
    std::memset(inner, 0, sizeof(float) * (size_t) nt * HAD);
    float tm[TILE][TILE];
    for (int it = 0; it < ki; ++it)
        for (int o8 = 0; o8 < HAD / TILE; ++o8) {
            decode_tile(trellis + ((size_t) it * no + (size_t) (ob * (HAD / TILE) + o8)) * 16u * (size_t) K, K, cb, tm);
            for (int t = 0; t < nt; ++t) {
                const float* x = xr + (size_t) t * k_in + (size_t) it * TILE;
                float* acc = inner + (size_t) t * HAD + o8 * TILE;
                for (int r = 0; r < TILE; ++r) {
                    const float xv = x[r];
                    for (int c = 0; c < TILE; ++c) acc[c] += xv * tm[r][c];
                }
            }
        }
}

inline bool geo_ok() { return g_geo.hidden > 0 && g_geo.inter > 0; }

}  // namespace

extern "C" {

int fexl3_abi() { return 1; }

int fexl3_configure(int hidden, int inter) {
    if (hidden <= 0 || inter <= 0 || hidden % HAD || inter % HAD || hidden > 65536 || inter > 65536) return -1;
    std::call_once(g_once, init_tables);
    g_geo.hidden = hidden;
    g_geo.inter = inter;
    return 0;
}

// bytes of one row of a run: gate / up (n = hidden): the gu run over its 2 x inter rows; down (n = inter): the down run over its
// hidden rows -- each run padded to a whole number of rows
long long fexl3_row_bytes(int type, long long n) {
    if (!geo_ok() || !type_ok(type)) return -1;
    const int K = type_k(type), H = g_geo.hidden, I = g_geo.inter;
    size_t run, rows;
    if (!type_down(type)) {
        if (n != H) return -1;
        run = 2 * trellis_bytes(H, I, K) + 4u * (size_t) H + 4u * (size_t) I;
        rows = 2u * (size_t) I;
    } else {
        if (n != I) return -1;
        run = trellis_bytes(I, H, K) + 2u * (size_t) I + 2u * (size_t) H;
        rows = (size_t) H;
    }
    return (long long) ((run + rows - 1) / rows);
}

// ff[t][r] = silu(gate_r(act[t])) * up_r(act[t]) for r0 <= r < r1 (rows of inter); `gate` is the base of the gu run
int fexl3_gu_rows(int tg, const uint8_t* gate, size_t rb_g, int tu, const uint8_t* up, size_t rb_u, int n, const float* const* act,
                  int nt, float* const* ff, int r0, int r1, int arith) {
    (void) rb_g; (void) rb_u; (void) up; (void) arith;
    if (!geo_ok() || !type_ok(tg) || !type_ok(tu) || type_down(tg) || type_down(tu) || n != g_geo.hidden || nt <= 0) return -1;
    const int H = g_geo.hidden, I = g_geo.inter;
    if (r0 < 0 || r1 > I || r0 >= r1) return r0 == r1 ? 0 : -1;
    const int K[2] = {type_k(tg), type_k(tu)};
    if (K[0] != K[1] || type_cb(tg) != type_cb(tu)) return -1;         // one w13 field: gate and up share the layer's rate
    const size_t tb = trellis_bytes(H, I, K[0]);
    const uint16_t* trel[2] = {(const uint16_t*) gate, (const uint16_t*) (gate + tb)};
    const uint16_t* su = (const uint16_t*) (gate + 2 * tb);
    const uint16_t* sv = su + 2 * (size_t) H;
    Scratch& s = tl;
    for (int p = 0; p < 2; ++p) {
        rotate_in(act, nt, H, su + (size_t) p * H, s.xr[p], s.sc);
        s.inner[p].resize((size_t) nt * HAD);
    }
    const float* cb = g_cb[type_cb(tg)];
    for (int ob = r0 / HAD; ob <= (r1 - 1) / HAD; ++ob) {
        for (int p = 0; p < 2; ++p) {
            block_inner(trel[p], H, I, K[p], cb, s.xr[p].data(), nt, ob, s.inner[p].data());
            for (int t = 0; t < nt; ++t) fwht128(s.inner[p].data() + (size_t) t * HAD);
        }
        const int c0 = r0 > ob * HAD ? r0 - ob * HAD : 0, c1 = r1 < (ob + 1) * HAD ? r1 - ob * HAD : HAD;
        for (int c = c0; c < c1; ++c) {
            const int r = ob * HAD + c;
            const float svg = (float) half_to_double(sv[r]), svu = (float) half_to_double(sv[(size_t) I + r]);
            for (int t = 0; t < nt; ++t) {
                const float g = s.inner[0][(size_t) t * HAD + c] * svg, u = s.inner[1][(size_t) t * HAD + c] * svu;
                ff[t][r] = g / (1.0f + std::exp(-g)) * u;
            }
        }
    }
    return 0;
}

// out[t][r] = scale * down_r(act[t]) for r0 <= r < r1 (rows of hidden); n = inter, `w` the base of the down run
int fexl3_rows_dot(int type, const uint8_t* w, size_t row_bytes, int n, const float* const* act, int nt, float* const* out,
                   int r0, int r1, float scale, int arith) {
    (void) row_bytes; (void) arith;
    if (!geo_ok() || !type_ok(type) || !type_down(type) || n != g_geo.inter || nt <= 0) return -1;
    const int H = g_geo.hidden, I = g_geo.inter, K = type_k(type);
    if (r0 < 0 || r1 > H || r0 >= r1) return r0 == r1 ? 0 : -1;
    const size_t tb = trellis_bytes(I, H, K);
    const uint16_t* su = (const uint16_t*) (w + tb);
    const uint16_t* sv = su + (size_t) I;
    Scratch& s = tl;
    rotate_in(act, nt, I, su, s.xr[0], s.sc);
    s.inner[0].resize((size_t) nt * HAD);
    const float* cb = g_cb[type_cb(type)];
    for (int ob = r0 / HAD; ob <= (r1 - 1) / HAD; ++ob) {
        block_inner((const uint16_t*) w, I, H, K, cb, s.xr[0].data(), nt, ob, s.inner[0].data());
        for (int t = 0; t < nt; ++t) fwht128(s.inner[0].data() + (size_t) t * HAD);
        const int c0 = r0 > ob * HAD ? r0 - ob * HAD : 0, c1 = r1 < (ob + 1) * HAD ? r1 - ob * HAD : HAD;
        for (int c = c0; c < c1; ++c) {
            const int r = ob * HAD + c;
            const float svr = (float) half_to_double(sv[r]);
            for (int t = 0; t < nt; ++t) out[t][r] = s.inner[0][(size_t) t * HAD + c] * svr * scale;
        }
    }
    return 0;
}

// ONE expert, single thread, contiguous token rows: x [nt, hidden] fp32 -> out [nt, hidden] fp32 (reference driver, self-test)
int fexl3_expert_forward(int tg, const uint8_t* gu, int td, const uint8_t* down, const float* x, int nt, float* out) {
    if (!geo_ok() || nt <= 0) return -1;
    const int H = g_geo.hidden, I = g_geo.inter;
    std::vector<float> h((size_t) nt * I);
    std::vector<const float*> X(nt), Hp(nt);
    std::vector<float*> F(nt), O(nt);
    for (int t = 0; t < nt; ++t) {
        X[t] = x + (size_t) t * H;
        F[t] = h.data() + (size_t) t * I;
        Hp[t] = F[t];
        O[t] = out + (size_t) t * H;
    }
    if (fexl3_gu_rows(tg, gu, 0, tg, gu, 0, H, X.data(), nt, F.data(), 0, I, 0)) return -1;
    return fexl3_rows_dot(td, down, 0, I, Hp.data(), nt, O.data(), 0, H, 1.0f, 0);
}

// T[in, out] of one trellis as fp32 (the decode alone, for the test against the reference codec)
int fexl3_decode_inner(int type, const uint16_t* trellis, int k_in, int n_out, float* out) {
    if (!type_ok(type) || k_in <= 0 || n_out <= 0 || k_in % TILE || n_out % TILE) return -1;
    std::call_once(g_once, init_tables);
    const int K = type_k(type), ki = k_in / TILE, no = n_out / TILE;
    float tm[TILE][TILE];
    for (int it = 0; it < ki; ++it)
        for (int ot = 0; ot < no; ++ot) {
            decode_tile(trellis + ((size_t) it * no + ot) * 16u * (size_t) K, K, g_cb[type_cb(type)], tm);
            for (int r = 0; r < TILE; ++r)
                for (int c = 0; c < TILE; ++c) out[((size_t) it * TILE + r) * (size_t) n_out + (size_t) ot * TILE + c] = tm[r][c];
        }
    return 0;
}

}  // extern "C"
