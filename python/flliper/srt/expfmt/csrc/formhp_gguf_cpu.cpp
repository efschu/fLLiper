// SPDX-License-Identifier: Apache-2.0
// formhp-expfmt-gguf-1030: the CPU tier's GGUF expert kernel on the checkpoint's own ggml blocks.
//
// ARITH_FINE (4): a prompt's experts (formhp_nvfp4_avx2.cpp's formhp_tier_run_prompt): activations of 15 bits, IQ1_S and IQ2_XXS (formhp_gguf_rows16.cpp); any other type as ARITH_CARD.
// ARITH_CARD (3, default): the activations rounded as the cards round them, one factor for 32 values, so an expert is the same on a card and here: IQ1_S and IQ2_XXS (formhp_gguf_rows32.cpp); any other type as ARITH_LLAMA.
// ARITH_LLAMA (0): ggml-cpu's own number handling -- the fp32 activation is quantised ONCE per token to the weight type's
//   vec_dot_type (q8_0 / q8_1 / q8_K, ggml-cpu type_traits_cpu) with ggml's quantize_row_q8_*, and every row is ggml's
//   ggml_vec_dot_<type>_q8_* (the AVX2 kernels of ggml-cpu/arch/x86/quants.c, vendored verbatim). The SwiGLU is ggml's
//   ggml_vec_swiglu_f32 (ggml-cpu/vec.cpp). That is the arithmetic llama.cpp's CPU backend applies to the same blocks in
//   mul_mat_id (no repack / llamafile path: a mul_mat_id of a stacked expert tensor goes through vec_dot there too).
//   The i-quants (iq1_s iq1_m iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_xs) take Basalt's rows (third_party/basalt): the same sums, a weight block decoded once for all tokens of a call, the bytes asked for ahead.
// ARITH_GGML (2, what the tests hold the rows against): ggml's vec_dot and quantiser for every type, one token at a time.
// ARITH_A16 (1, measurement switch): ggml's reference to_float of the row (dequantize_row_*, exact for every legacy / IQ type) and a
//   fp32 FMA dot in ONE fixed order (value v = 8c + L, acc[L] ascending chunks, hsum8 = ((a0+a4)+(a2+a6))+((a1+a5)+(a3+a7)) -- the
//   order of the line's W4A16 kernel), SwiGLU with the line's deterministic expf (formhp_det_exp.h).
//
// Every type with a ggml-cpu vec_dot is accepted (q4_0 q4_1 q5_0 q5_1 q8_0 mxfp4 q2_K..q6_K iq1_s iq1_m iq2_xxs iq2_xs iq2_s
// iq3_xxs iq3_s iq4_nl iq4_xs); gate, up and down may each have their own type. Unknown type -> -1, never a guess.
//
// The model's ``swiglu_limit`` (fgguf_configure; 0 = none): silu(min(gate, limit)) * clip(up, -limit, limit), as the EXL3 kernel's.
//
// Fremdprojekte: llama.cpp / ggml (MIT, ggml_vendor/, verbatim copies) -- block structs, grids, to_float, quantize_row_q8_*,
// vec_dot, swiglu; the glue (formhp_ggml_glue.c) fills ggml's fp16 / e8m0 / ue4m3 tables as ggml_cpu_init() does. Basalt 0.10.0 (MIT,
// third_party/basalt, verbatim copies) -- the i-quants' rows for several tokens and quantize_row_q8_K in AVX2.

#include <immintrin.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"
#include "quants.h"
#include "vec.h"

#include "formhp_det_exp.h"
#include "formhp_gguf_rows16.h"
#include "formhp_gguf_rows32.h"

extern "C" void formhp_ggml_init_tables(void);

namespace basalt::kernels::cpu {   // formhp_gguf_iq1_avx2.cpp (built twice), formhp_gguf_iq2_avx2.cpp
void iq1_256_rows_base(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int);
void iq1_256_rows_bmi2(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int);
void iq_exact_256_rows_base(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int);
void quantize_q8_K_avx2(const float*, void*, int64_t);
}  // namespace basalt::kernels::cpu

namespace {

constexpr int FGGUF_ABI = 7;
constexpr int ARITH_LLAMA = 0;
constexpr int ARITH_A16 = 1;
constexpr int ARITH_GGML = 2;
constexpr int ARITH_CARD = 3;
constexpr int ARITH_FINE = 4;
inline bool arith_ok(int a) { return a >= ARITH_LLAMA && a <= ARITH_FINE; }
inline bool like_a_card(int a) { return a == ARITH_CARD || a == ARITH_FINE; }

float g_limit = 0.f;   // the model's swiglu_limit (fgguf_configure), 0 = none

typedef void (*to_float_fn)(const void*, float*, int64_t);
typedef void (*quant_fn)(const float*, void*, int64_t);

struct TypeInfo {
    int qk;               // values per block
    int bytes;            // bytes per block
    to_float_fn to_float; // ggml reference dequantize_row_*
    ggml_vec_dot_t dot;   // ggml-cpu vec_dot against the vec_dot_type
    int vdt;              // vec_dot_type (8 = q8_0, 9 = q8_1, 15 = q8_K)
};

#define TI(QK, BLK, NAME, VDT) {QK, (int) sizeof(BLK), (to_float_fn) &dequantize_row_##NAME, &ggml_vec_dot_##NAME##_q8_##VDT, VDT == 0 ? 8 : (VDT == 1 ? 9 : 15)}
#define TI_K(BLK, NAME) {QK_K, (int) sizeof(BLK), (to_float_fn) &dequantize_row_##NAME, &ggml_vec_dot_##NAME##_q8_K, 15}

TypeInfo type_info(int t) {   // ggml-cpu.c type_traits_cpu (x86: nrows 1 for every type)
    switch (t) {
        case 2:  return TI(QK4_0, block_q4_0, q4_0, 0);
        case 3:  return TI(QK4_1, block_q4_1, q4_1, 1);
        case 6:  return TI(QK5_0, block_q5_0, q5_0, 0);
        case 7:  return TI(QK5_1, block_q5_1, q5_1, 1);
        case 8:  return TI(QK8_0, block_q8_0, q8_0, 0);
        case 10: return TI_K(block_q2_K, q2_K);
        case 11: return TI_K(block_q3_K, q3_K);
        case 12: return TI_K(block_q4_K, q4_K);
        case 13: return TI_K(block_q5_K, q5_K);
        case 14: return TI_K(block_q6_K, q6_K);
        case 16: return TI_K(block_iq2_xxs, iq2_xxs);
        case 17: return TI_K(block_iq2_xs, iq2_xs);
        case 18: return TI_K(block_iq3_xxs, iq3_xxs);
        case 19: return TI_K(block_iq1_s, iq1_s);
        case 20: return TI(QK4_NL, block_iq4_nl, iq4_nl, 0);
        case 21: return TI_K(block_iq3_s, iq3_s);
        case 22: return TI_K(block_iq2_s, iq2_s);
        case 23: return TI_K(block_iq4_xs, iq4_xs);
        case 29: return TI_K(block_iq1_m, iq1_m);
        case 39: return TI(QK_MXFP4, block_mxfp4, mxfp4, 0);
        default: return {0, 0, nullptr, nullptr, 0};
    }
}

// out[t][r] = w_r . act[t] for all tokens of a call at once, or nullptr: this type has ggml's vec_dot alone
typedef void (*rows_fn)(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0, int r1);

int g_pdep = -1;   // fgguf_pdep: 0 / 1 = a test's choice, -1 = the processor's

bool pdep_is_fast() {   // (before Zen 3 it was microcode)
    static const bool there = __builtin_cpu_supports("bmi2"), fast = there && !__builtin_cpu_is("amdfam15h") && !__builtin_cpu_is("amdfam17h");
    return g_pdep < 0 ? fast : there && g_pdep == 1;
}

rows_fn rows_of(int type, int arith) {
    if (arith != ARITH_LLAMA && !like_a_card(arith)) return nullptr;
    if (arith == ARITH_FINE && formhp_gguf16::has(type)) return pdep_is_fast() ? &formhp_gguf16::rows_bmi2 : &formhp_gguf16::rows_base;
    if (like_a_card(arith) && formhp_gguf32::has(type)) return pdep_is_fast() ? &formhp_gguf32::rows_bmi2 : &formhp_gguf32::rows_base;
    switch (type) {
        case 19: case 29: return pdep_is_fast() ? &basalt::kernels::cpu::iq1_256_rows_bmi2 : &basalt::kernels::cpu::iq1_256_rows_base;
        case 16: case 17: case 18: case 21: case 22: case 23: return &basalt::kernels::cpu::iq_exact_256_rows_base;
        default: return nullptr;
    }
}

struct QInfo {
    int qk;
    int bytes;
    quant_fn fn;
};

QInfo q_info(int vdt, bool ggml_only = false) {
    switch (vdt) {
        case 8:  return {QK8_0, (int) sizeof(block_q8_0), &quantize_row_q8_0};
        case 9:  return {QK8_1, (int) sizeof(block_q8_1), &quantize_row_q8_1};
        case 15: return {QK_K, (int) sizeof(block_q8_K), ggml_only ? &quantize_row_q8_K : &basalt::kernels::cpu::quantize_q8_K_avx2};   // (ggml's own is a scalar loop: 38 us a token of 5120 values)
        default: return {0, 0, nullptr};
    }
}

// how a call rounds the activations of this weight type: ggml's vec_dot_type; the type itself + 100: the cards' way in an answer's rounds, in a form of its own; kFine: to 15 bits, one form for both types
constexpr int kFine = 200;
inline int rounding_of(int type, int arith) {
    return arith == ARITH_FINE && formhp_gguf16::has(type) ? kFine : like_a_card(arith) && formhp_gguf32::has(type) ? 100 + type : type_info(type).vdt;
}

inline float hsum8(__m256 x) {   // == formhp_nvfp4_avx2.cpp hsum8
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

inline float dot_a16(const float* w, const float* x, int n) {   // the fixed order of the header
    __m256 acc = _mm256_setzero_ps();
    for (int c = 0; c < n; c += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(w + c), _mm256_loadu_ps(x + c), acc);
    return hsum8(acc);
}

bool row_ok(const TypeInfo& ti, int n, size_t row_bytes) {
    return ti.dot != nullptr && n > 0 && n % ti.qk == 0 && n % 8 == 0 && (size_t) (n / ti.qk) * ti.bytes == row_bytes;
}

// Per-thread scratch: [0] decoded fp32 row (a16), [1] quantised activations (llama), [2] second quantised set (gate / up of
// different vec_dot_types), [3] gate / up results of one row
std::vector<uint8_t>& scratch(int slot, size_t bytes) {
    thread_local std::vector<uint8_t> buf[4];
    if (buf[slot].size() < bytes + 64) buf[slot].resize(bytes + 64);
    return buf[slot];
}

// What this thread has rounded, for a caller who cuts one matrix into many calls and says when its input is another one (fgguf_keep). 0 = nobody says so: every call rounds for itself
thread_local uint64_t tl_input = 0;
struct Rounded {
    uint64_t input = 0;
    int how = 0, nt = 0, n = 0;
    const float* first = nullptr;
    const uint8_t* rows = nullptr;
    size_t stride = 0;
};
thread_local Rounded tl_rounded[4];

const uint8_t* round_acts(int how, const float* const* act, int nt, int n, int slot, size_t* row_stride, bool ggml_only);

// The activations of nt tokens rounded as `how` says (rounding_of; ONE quantisation per token, as ggml-cpu does per src1 row)
const uint8_t* quantize_acts(int how, const float* const* act, int nt, int n, int slot, size_t* row_stride, bool ggml_only) {
    if (tl_input == 0 || ggml_only) return round_acts(how, act, nt, n, slot, row_stride, ggml_only);
    Rounded& r = tl_rounded[slot];
    if (r.input != tl_input || r.how != how || r.nt != nt || r.n != n || r.first != act[0]) {
        r = Rounded{tl_input, how, nt, n, act[0], nullptr, 0};
        r.rows = round_acts(how, act, nt, n, slot, &r.stride, false);
    }
    *row_stride = r.stride;
    return r.rows;
}

const uint8_t* round_acts(int how, const float* const* act, int nt, int n, int slot, size_t* row_stride, bool ggml_only) {
    if (how >= 100) {
        const size_t rs = how == kFine ? formhp_gguf16::act_bytes(n) : formhp_gguf32::act_bytes(n);
        uint8_t* b = (uint8_t*) (((uintptr_t) scratch(slot, rs * nt + 32).data() + 31) & ~(uintptr_t) 31);
        for (int t = 0; t < nt; ++t) {
            if (how == kFine) formhp_gguf16::quantize(act[t], b + rs * t, n);
            else formhp_gguf32::quantize(how - 100, act[t], b + rs * t, n);
        }
        *row_stride = rs;
        return b;
    }
    const QInfo q = q_info(how, ggml_only);
    const size_t rs = (size_t) (n / q.qk) * q.bytes;
    std::vector<uint8_t>& b = scratch(slot, rs * nt);
    for (int t = 0; t < nt; ++t) q.fn(act[t], b.data() + rs * t, n);
    *row_stride = rs;
    return b.data();
}

inline std::vector<const void*> token_rows(const uint8_t* qa, size_t qrs, int nt) {
    std::vector<const void*> a((size_t) nt);
    for (int t = 0; t < nt; ++t) a[(size_t) t] = qa + qrs * (size_t) t;
    return a;
}

// silu(min(g, limit)) * clip(u, -limit, limit): n (a multiple of 8) values of each. A NaN stays one (min / max hand their second operand on).
void limit_rows(float* g, float* u, int n) {
    const __m256 hi = _mm256_set1_ps(g_limit), lo = _mm256_set1_ps(-g_limit);
    for (int i = 0; i < n; i += 8) {
        _mm256_storeu_ps(g + i, _mm256_min_ps(hi, _mm256_loadu_ps(g + i)));
        _mm256_storeu_ps(u + i, _mm256_max_ps(lo, _mm256_min_ps(hi, _mm256_loadu_ps(u + i))));
    }
}

// out[t][r] (pre-scale) for rows r0..r1 -- one weight type, one token at a time
void rows_kernel(const TypeInfo& ti, int arith, const uint8_t* w, size_t row_bytes, int n, const float* const* act, int nt,
                 const uint8_t* qa, size_t qrs, int r, float* res) {
    const uint8_t* row = w + (size_t) r * row_bytes;
    if (arith != ARITH_A16) {
        for (int t = 0; t < nt; ++t) ti.dot(n, res + t, 0, row, 0, qa + qrs * t, 0, 1);
        return;
    }
    float* f = (float*) scratch(0, sizeof(float) * (size_t) n).data();
    ti.to_float(row, f, n);
    for (int t = 0; t < nt; ++t) res[t] = dot_a16(f, act[t], n);
}

}  // namespace

extern "C" {

int fgguf_abi_version() { return FGGUF_ABI; }

void fgguf_init() { formhp_ggml_init_tables(); }

// The model's own word about its experts: the bound of gate and up before the SwiGLU (config ``swiglu_limit``), 0 = none. -1 = no such bound.
int fgguf_configure(float limit) {
    if (!(limit >= 0.f && limit <= 3.0e38f)) return -1;
    g_limit = limit;
    return 0;
}
float fgguf_limit() { return g_limit; }

void fgguf_pdep(int on) { g_pdep = on; }

// The calling thread's next calls: 1 = they have a new input and go on with it, rows of the same matrix piece by piece, until this is called again: it is rounded once; 0 = every call has an input of its own (how a thread begins).
void fgguf_keep(int on) {
    static thread_local uint64_t inputs = 0;
    tl_input = on ? ++inputs : 0;
}

// 0 = ggml's vec_dot alone, 1 = several tokens at once, 2 = with pdep, 3 = and the activations rounded as the cards do, 4 = activations of 15 bits
int fgguf_rows_kind(int type, int arith) {
    const rows_fn f = rows_of(type, arith);
    return f == nullptr ? 0 : f == &formhp_gguf16::rows_base || f == &formhp_gguf16::rows_bmi2 ? 4 : f == &formhp_gguf32::rows_base || f == &formhp_gguf32::rows_bmi2 ? 3 : f == &basalt::kernels::cpu::iq1_256_rows_bmi2 ? 2 : 1;
}

int fgguf_supported(int type) { return type_info(type).dot != nullptr ? 1 : 0; }

int fgguf_vec_dot_type(int type) { return type_info(type).vdt; }

int fgguf_block_values(int type) { return type_info(type).qk; }

int fgguf_block_bytes(int type) { return type_info(type).bytes; }

long long fgguf_row_bytes(int type, long long n) {
    const TypeInfo ti = type_info(type);
    if (ti.dot == nullptr || n <= 0 || n % ti.qk) return -1;
    return (n / ti.qk) * (long long) ti.bytes;
}

// ggml's reference to_float of n values (several contiguous rows are one call)
int fgguf_to_float(int type, const void* src, float* dst, long long n) {
    const TypeInfo ti = type_info(type);
    if (ti.to_float == nullptr || n <= 0 || n % ti.qk) return -1;
    ti.to_float(src, dst, (int64_t) n);
    return 0;
}

// ggml's quantize_row_q8_* of n fp32 values to the vec_dot_type of weight type `type` (the activation llama.cpp feeds vec_dot); ARITH_GGML = by its own scalar code
int fgguf_quantize_act(int type, const float* x, void* out, long long n, int arith) {
    const TypeInfo ti = type_info(type);
    const QInfo q = q_info(ti.vdt, arith == ARITH_GGML);
    if (q.fn == nullptr || n <= 0 || n % q.qk) return -1;
    q.fn(x, out, (int64_t) n);
    return 0;
}

// out[t][r] = scale * (row r . act[t]) for rows r0 <= r < r1 of a [R, row_bytes] block matrix with n columns
int fgguf_rows_dot(int type, const uint8_t* w, size_t row_bytes, int n, const float* const* act, int nt, float* const* out,
                   int r0, int r1, float scale, int arith) {
    const TypeInfo ti = type_info(type);
    if (!row_ok(ti, n, row_bytes) || nt <= 0 || !arith_ok(arith)) return -1;
    size_t qrs = 0;
    const uint8_t* qa = arith != ARITH_A16 ? quantize_acts(rounding_of(type, arith), act, nt, n, 1, &qrs, arith == ARITH_GGML) : nullptr;
    if (const rows_fn f = rows_of(type, arith)) {
        f(type, w, row_bytes, n, token_rows(qa, qrs, nt).data(), nt, out, r0, r1);
        if (scale != 1.0f)
            for (int t = 0; t < nt; ++t)
                for (int r = r0; r < r1; ++r) out[t][r] *= scale;
        return 0;
    }
    std::vector<uint8_t>& rb = scratch(3, sizeof(float) * (size_t) nt);
    float* res = (float*) rb.data();
    for (int r = r0; r < r1; ++r) {
        rows_kernel(ti, arith, w, row_bytes, n, act, nt, qa, qrs, r, res);
        for (int t = 0; t < nt; ++t) out[t][r] = res[t] * scale;
    }
    return 0;
}

// gate/up of one expert + SwiGLU: ff[t][r] = silu(g) * u (llama: ggml_vec_swiglu_f32; a16: the line's det expf), rows r0..r1
int fgguf_gu_rows(int tg, const uint8_t* gate, size_t rb_g, int tu, const uint8_t* up, size_t rb_u, int n,
                  const float* const* act, int nt, float* const* ff, int r0, int r1, int arith) {
    const TypeInfo gi = type_info(tg), ui = type_info(tu);
    if (!row_ok(gi, n, rb_g) || !row_ok(ui, n, rb_u) || nt <= 0 || !arith_ok(arith)) return -1;
    size_t qg = 0, qu = 0;
    const uint8_t* qag = nullptr;
    const uint8_t* qau = nullptr;
    if (arith != ARITH_A16) {
        const int hg = rounding_of(tg, arith), hu = rounding_of(tu, arith);
        qag = quantize_acts(hg, act, nt, n, 1, &qg, arith == ARITH_GGML);
        if (hu == hg) {
            qau = qag;
            qu = qg;
        } else {
            qau = quantize_acts(hu, act, nt, n, 2, &qu, arith == ARITH_GGML);
        }
    }
    const int rows = r1 - r0;
    if (rows <= 0) return 0;
    // ggml_vec_swiglu_f32 runs 8 lanes of ggml_v_silu and a scalar ggml_silu_f32 tail, which differ in the last bit: the slice is
    // padded to a multiple of 8 so EVERY element takes the vector path -- the path llama.cpp takes for a whole n_ff = 8k row --
    // and the result does not depend on how the tier pool cuts the rows (tests)
    const int rows8 = (rows + 7) & ~7;
    std::vector<uint8_t>& rb = scratch(3, sizeof(float) * (size_t) nt * 3 * rows8);
    float* g = (float*) rb.data();                 // [nt][rows8]
    float* u = g + (size_t) nt * rows8;
    float* y = u + (size_t) nt * rows8;
    for (int t = 0; t < 2 * nt; ++t) std::memset(g + (size_t) t * rows8 + rows, 0, sizeof(float) * (size_t) (rows8 - rows));
    // one half of the expert (w: its row r0) -> dst [nt][rows8]
    auto half = [&](int type, const TypeInfo& ti, const uint8_t* w, size_t rb, const uint8_t* qa, size_t qs, float* dst) {
        if (const rows_fn f = rows_of(type, arith)) {
            std::vector<float*> to((size_t) nt);
            for (int t = 0; t < nt; ++t) to[(size_t) t] = dst + (size_t) t * rows8;
            f(type, w, rb, n, token_rows(qa, qs, nt).data(), nt, to.data(), 0, rows);
            return;
        }
        std::vector<float> one((size_t) nt);
        for (int r = 0; r < rows; ++r) {
            rows_kernel(ti, arith, w, rb, n, act, nt, qa, qs, r, one.data());
            for (int t = 0; t < nt; ++t) dst[(size_t) t * rows8 + r] = one[(size_t) t];
        }
    };
    half(tg, gi, gate + (size_t) r0 * rb_g, rb_g, qag, qg, g);
    half(tu, ui, up + (size_t) r0 * rb_u, rb_u, qau, qu, u);
    for (int t = 0; t < nt; ++t) {
        float* gt = g + (size_t) t * rows8;
        float* ut = u + (size_t) t * rows8;
        if (g_limit > 0.f) limit_rows(gt, ut, rows8);
        if (arith != ARITH_A16) {
            float* yt = y + (size_t) t * rows8;
            ggml_vec_swiglu_f32(rows8, yt, gt, ut);   // ggml: silu(x) * g, x = gate, g = up
            std::memcpy(ff[t] + r0, yt, sizeof(float) * (size_t) rows);
        } else {
            for (int i = 0; i < rows; ++i) ff[t][r0 + i] = (gt[i] / (1.f + formhp_det_expf(-gt[i]))) * ut[i];
        }
    }
    return 0;
}

// ONE expert, single thread, contiguous token rows: x [nt, n_embd] fp32 -> out [nt, n_embd] fp32 (reference driver, tests)
int fgguf_expert_forward(int tg, const uint8_t* gate, int tu, const uint8_t* up, int td, const uint8_t* down, int n_embd, int n_ff,
                         const float* x, int nt, float* out, int arith) {
    const long long rbg = fgguf_row_bytes(tg, n_embd), rbu = fgguf_row_bytes(tu, n_embd), rbd = fgguf_row_bytes(td, n_ff);
    if (rbg < 0 || rbu < 0 || rbd < 0 || nt <= 0) return -1;
    std::vector<float> h((size_t) nt * n_ff);
    std::vector<const float*> X(nt), H(nt);
    std::vector<float*> F(nt), O(nt);
    for (int t = 0; t < nt; ++t) {
        X[t] = x + (size_t) t * n_embd;
        F[t] = h.data() + (size_t) t * n_ff;
        H[t] = F[t];
        O[t] = out + (size_t) t * n_embd;
    }
    if (fgguf_gu_rows(tg, gate, (size_t) rbg, tu, up, (size_t) rbu, n_embd, X.data(), nt, F.data(), 0, n_ff, arith)) return -1;
    return fgguf_rows_dot(td, down, (size_t) rbd, n_ff, H.data(), nt, O.data(), 0, n_embd, 1.0f, arith);
}

}  // extern "C"
