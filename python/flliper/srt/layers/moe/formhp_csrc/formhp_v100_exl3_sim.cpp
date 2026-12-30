// SPDX-License-Identifier: Apache-2.0
//
// formhp_v100_exl3_sim.cpp - the EXL3 V100 kernels on the host (formhp-exl3-1121): the UNMODIFIED device source (formhp_v100_exl3_kernels.cuh) compiled
// with g++ over the host simulation of the CUDA primitives (formhp_host_sim.h: blocks of N std::threads, a block barrier) plus what these kernels use:
// fp16 <-> fp32 (F16C: IEEE, nearest even), the two codebook decodes with ONE fp16 rounding (computed exactly in double), the warp shuffle and the Volta
// mma.sync m8n8k4 as warp-level exchanges (the lane -> row / column maps of formhp_v100_grouped_sim.cpp, the ones the kernels use). CPU tests drive the
// REAL pre / gemv / mid / post logic against the numpy codec. It proves the algorithm, the bit windows and the data layout -- not PTX scheduling, the
// device's own fp16 instructions or HBM speed (that is the card's check).
#define FORMHP_HOST_SIM 1
#include <fenv.h>
#include <immintrin.h>
#include <math.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

#include "formhp_host_sim.h"

// ---- fp16 ------------------------------------------------------------------------------------------------------------------------------
inline float x_h2f(uint16_t bits) { return _cvtsh_ss(bits); }
inline uint16_t x_f2h(float f) { return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); }
inline float x_exp(float f) { return expf(f); }
inline float x_tanh(float f) { return tanhf(f); }
inline uint32_t x_ldg(const uint32_t* p) { return *p; }
// 32 bytes in two 16-byte loads: the card refuses an address that is not a multiple of 16
inline void x_ld8(const uint16_t* p, uint32_t (&a)[8])
{
    if (reinterpret_cast<uintptr_t>(p) % 16 != 0) {
        fprintf(stderr, "x_ld8: address %p is not 16-byte aligned\n", static_cast<const void*>(p));
        abort();
    }
    std::memcpy(a, p, 32);
}

// a double (an EXACT intermediate) -> fp16, nearest even, ONE rounding
static inline uint16_t sim_d2h(double d)
{
    if (d != d) return 0x7e00;
    const uint16_t sign = signbit(d) ? 0x8000 : 0;
    double a = fabs(d);
    if (a == 0.0) return sign;
    int e = ilogb(a);
    if (e > 15) return sign | 0x7c00;
    if (e < -14) {                                           // subnormal: units of 2^-24
        const double q = nearbyint(ldexp(a, 24));
        return sign | (uint16_t) q;                          // q == 1024 is the smallest normal: the bit pattern is right as it is
    }
    double q = nearbyint(ldexp(a, 10 - e));                  // 1024 .. 2048
    if (q >= 2048.0) {
        q = 1024.0;
        ++e;
        if (e > 15) return sign | 0x7c00;
    }
    return sign | (uint16_t) ((e + 15) << 10) | (uint16_t) ((int) q - 1024);
}
inline uint32_t x_code2_mcg(uint32_t s0, uint32_t s1)
{
    uint32_t r = 0;
    const uint32_t s[2] = {s0, s1};
    for (int i = 0; i < 2; ++i) {
        uint32_t x = s[i] * 0xCBAC1FEDu;
        x = (x & 0x8fff8fffu) ^ 0x3b603b60u;
        r |= (uint32_t) sim_d2h((double) x_h2f((uint16_t) (x & 0xffffu)) + (double) x_h2f((uint16_t) (x >> 16))) << (16 * i);
    }
    return r;
}
inline uint32_t x_code2_mul1(uint32_t s0, uint32_t s1)
{
    uint32_t r = 0;
    const uint32_t s[2] = {s0, s1};
    for (int i = 0; i < 2; ++i) {
        uint32_t x = s[i] * 0x83DCD12Du;
        x = (x & 0x00ff00ffu) + ((x >> 8) & 0x00ff00ffu);
        const uint16_t bits = (uint16_t) (((x + (x >> 16)) & 0x7ffu) + 0x6400u);
        r |= (uint32_t) sim_d2h((double) x_h2f(bits) * (double) x_h2f(0x1eee) + (double) x_h2f(0xc931)) << (16 * i);
    }
    return r;
}

// ---- the warp exchanges: mma.sync.m8n8k4 (f32 accumulate) and shfl.xor -------------------------------------------------------------------------
inline thread_local SimBarrier* t_warp_barrier = nullptr;
struct MmaSlot {
    uint32_t a0, a1, b0, b1;
};
inline MmaSlot g_mma[1024];
inline float g_shfl[1024];
inline float sim_half_of(uint32_t word, int which) { return x_h2f((uint16_t) (which ? (word >> 16) : (word & 0xffffu))); }
inline void sim_mma(float* C, uint32_t A0, uint32_t A1, uint32_t B0, uint32_t B1)
{
    const unsigned tid = threadIdx.x, lane = tid & 31, base = tid - lane, quad = (lane >> 2) & 3;
    g_mma[tid] = MmaSlot{A0, A1, B0, B1};
    t_warp_barrier->wait();
    float add[8];
    for (int i = 0; i < 8; ++i) {
        const int r = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);                       // output row of C[i] in this lane
        const int c = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);               // output column
        const MmaSlot& pa = g_mma[base + quad * 4 + (r & 3) + ((r >> 2) ? 16 : 0)];       // the lane that supplies A row r of this quad pair
        const MmaSlot& pb = g_mma[base + quad * 4 + (c & 3) + ((c >> 2) ? 16 : 0)];       // the lane that supplies B column c
        float s = 0.0f;
        s += sim_half_of(pa.a0, 0) * sim_half_of(pb.b0, 0);
        s += sim_half_of(pa.a0, 1) * sim_half_of(pb.b0, 1);
        s += sim_half_of(pa.a1, 0) * sim_half_of(pb.b1, 0);
        s += sim_half_of(pa.a1, 1) * sim_half_of(pb.b1, 1);
        add[i] = s;
    }
    t_warp_barrier->wait();
    for (int i = 0; i < 8; ++i) C[i] += add[i];
}
#define FORMHP_SM70_MMA_8N8K4(C, A0, A1, B0, B1) sim_mma(C, A0, A1, B0, B1)
inline float x_shfl_xor(float v, int mask)
{
    const unsigned tid = threadIdx.x, lane = tid & 31, base = tid - lane;
    g_shfl[tid] = v;
    t_warp_barrier->wait();
    const float r = g_shfl[base + (lane ^ (unsigned) mask)];
    t_warp_barrier->wait();
    return r;
}

#include "formhp_v100_exl3_fat.cuh"

using namespace formhp_v100x;

// ---- one block of n threads, with a barrier per warp (mma, shfl) and one for the block (__syncthreads) -----------------------------------------
template <typename F>
static void run_block(unsigned n, F&& body)
{
    SimBarrier bar;
    bar.reset(n);
    const unsigned nw = (n + 31) / 32;
    std::unique_ptr<SimBarrier[]> wb(new SimBarrier[nw]);
    for (unsigned w = 0; w < nw; ++w) wb[w].reset(n - 32 * w < 32 ? n - 32 * w : 32);
    std::vector<std::thread> ts;
    ts.reserve(n);
    for (unsigned i = 0; i < n; ++i)
        ts.emplace_back([&, i] {
            threadIdx.x = i;
            blockDim.x = n;
            t_sim_barrier = &bar;
            t_warp_barrier = &wb[i / 32];
            body();
        });
    for (auto& t : ts) t.join();
}

template <typename K>
static void run_grid(unsigned gx, unsigned gy, unsigned threads, K&& kernel)
{
    for (unsigned by = 0; by < gy; ++by)
        for (unsigned bx = 0; bx < gx; ++bx) {
            blockIdx = dim3{bx, by, 0};
            run_block(threads, kernel);
        }
}

static inline bool bad_width(int w) { return w <= 0 || w % 128 != 0; }
static inline unsigned chunks(int w) { return (unsigned) ((w / 128 + kGlueWarps - 1) / kGlueWarps); }

extern "C" {

int formhp_v100x_sim_abi(void) { return 6; }

// every state's value of a codebook: out[s] = the fp16 bits (two per call, as the kernel decodes them)
int formhp_v100x_sim_codes(int codebook, uint16_t* out)
{
    if (codebook != kCbMul1 && codebook != kCbMcg) return -1;
    for (uint32_t s = 0; s < 65536; s += 2) {
        const uint32_t r = codebook == kCbMul1 ? x_code2<kCbMul1>(s, s + 1) : x_code2<kCbMcg>(s, s + 1);
        out[s] = (uint16_t) (r & 0xffffu);
        out[s + 1] = (uint16_t) (r >> 16);
    }
    return 0;
}

int formhp_v100x_sim_pre(const uint16_t* h_bf16, const int32_t* ids, const int32_t* g2l, int n_experts, const uint16_t* su13, uint16_t* xg, uint16_t* xu,
                         int hidden, int tokens, int topk, int shards)
{
    const int S = tokens * topk;
    if (bad_width(hidden) || tokens < 1 || topk < 1 || n_experts < 1 || (shards != 1 && shards != 2)) return -1;
    run_grid(chunks(hidden), (unsigned) (shards * S), kGlueWarps * 32, [&] { x_pre_kernel(h_bf16, ids, g2l, n_experts, su13, xg, xu, hidden, topk, S, shards); });
    return 0;
}

int formhp_v100x_sim_gemv(const uint32_t* trellis, long long slot_words, long long off2_words, const int32_t* ids, const int32_t* g2l, int n_experts,
                          const uint16_t* x, float* y, const uint16_t* x2, float* y2, int k, int n, int bits, int codebook, int slots)
{
    const bool fused = x2 != nullptr;
    if (fused != (y2 != nullptr) || bad_width(k) || bad_width(n) || (k / 16) % kWarps != 0 || slots < 1 || n_experts < 1 || slot_words < 1) return -1;
    if (codebook != kCbMul1 && (codebook != kCbMcg || bits % 2 != 0)) return -1;
    const int kt = k / 16 / kWarps;
    const unsigned gx = (unsigned) (n / 32), gy = (unsigned) ((fused ? 2 : 1) * slots);
#define FORMHP_X_RUN(KK, CC) \
    run_grid(gx, gy, kWarps * 32, [&] { x_gemv_kernel<KK, CC>(trellis, slot_words, off2_words, ids, g2l, n_experts, x, y, k, n, kt, slots, x2, y2); })
#define FORMHP_X_BITS(CC)              \
    switch (bits) {                    \
        case 3: FORMHP_X_RUN(3, CC); break; \
        case 4: FORMHP_X_RUN(4, CC); break; \
        case 5: FORMHP_X_RUN(5, CC); break; \
        case 6: FORMHP_X_RUN(6, CC); break; \
        case 7: FORMHP_X_RUN(7, CC); break; \
        case 8: FORMHP_X_RUN(8, CC); break; \
        case 10: FORMHP_X_RUN(10, CC); break; \
        default: return -1;            \
    }
    if (codebook == kCbMul1) { FORMHP_X_BITS(kCbMul1) } else { FORMHP_X_BITS(kCbMcg) }
#undef FORMHP_X_BITS
#undef FORMHP_X_RUN
    return 0;
}

int formhp_v100x_sim_gemv_runs(const uint32_t* trellis, long long slot_words, long long off2_words, const int32_t* runs, const int32_t* run_loc,
                               const uint16_t* x, float* y, const uint16_t* x2, float* y2, int k, int n, int bits, int codebook, int n_runs)
{
    const bool fused = x2 != nullptr;
    if (fused != (y2 != nullptr) || bad_width(k) || bad_width(n) || (k / 16) % kWarps != 0 || n_runs < 1 || slot_words < 1 || kWarps != 4) return -1;
    if (codebook != kCbMul1 && (codebook != kCbMcg || bits % 2 != 0)) return -1;
    const int kt = k / 16 / kWarps;
    const unsigned gx = (unsigned) (n / 32), gy = (unsigned) ((fused ? 2 : 1) * n_runs);
#define FORMHP_X_RUN(KK, CC) \
    run_grid(gx, gy, kWarps * 32, [&] { x_gemv_runs_kernel<KK, CC>(trellis, slot_words, off2_words, runs, run_loc, x, y, k, n, kt, n_runs, x2, y2); })
#define FORMHP_X_BITS(CC)              \
    switch (bits) {                    \
        case 3: FORMHP_X_RUN(3, CC); break; \
        case 4: FORMHP_X_RUN(4, CC); break; \
        case 5: FORMHP_X_RUN(5, CC); break; \
        case 6: FORMHP_X_RUN(6, CC); break; \
        case 7: FORMHP_X_RUN(7, CC); break; \
        case 8: FORMHP_X_RUN(8, CC); break; \
        case 10: FORMHP_X_RUN(10, CC); break; \
        default: return -1;            \
    }
    if (codebook == kCbMul1) { FORMHP_X_BITS(kCbMul1) } else { FORMHP_X_BITS(kCbMcg) }
#undef FORMHP_X_BITS
#undef FORMHP_X_RUN
    return 0;
}

int formhp_v100x_sim_gemv_fat(const uint32_t* trellis, long long slot_words, long long off2_words, const int32_t* runs, const int32_t* run_loc, const uint16_t* x, float* y, const uint16_t* x2,
                              float* y2, int k, int n, int bits, int codebook, int n_runs, int run_rows)
{
    const bool fused = x2 != nullptr;
    if (fused != (y2 != nullptr) || bad_width(k) || bad_width(n) || (k / 16) % kWarps != 0 || n_runs < 1 || slot_words < 1 || kWarps != 4) return -1;
    if ((codebook != kCbMul1 && codebook != kCbMcg) || (run_rows != 32 && run_rows != 64) || (reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(x2)) % 16 != 0) return -1;
    if (bits % 2 != 0 && codebook != kCbMul1) return -1;
    const int kt = k / 16 / kWarps;
    const unsigned gx = (unsigned) (n / 32), gy = (unsigned) ((fused ? 2 : 1) * n_runs);
#define FORMHP_X_RUN(KK, CC, GG) \
    run_grid(gx, gy, kFatThreads, [&] { x_gemv_fat_kernel<KK, CC, GG>(trellis, slot_words, off2_words, runs, run_loc, x, y, k, n, kt, n_runs, x2, y2); })
#define FORMHP_X_BITS(CC, GG)                   \
    switch (bits) {                             \
        case 3: FORMHP_X_RUN(3, CC, GG); break; \
        case 4: FORMHP_X_RUN(4, CC, GG); break; \
        case 5: FORMHP_X_RUN(5, CC, GG); break; \
        case 6: FORMHP_X_RUN(6, CC, GG); break; \
        case 7: FORMHP_X_RUN(7, CC, GG); break; \
        case 8: FORMHP_X_RUN(8, CC, GG); break; \
        case 10: FORMHP_X_RUN(10, CC, GG); break; \
        default: return -1;                     \
    }
    if (run_rows == 64) {
        if (codebook == kCbMul1) { FORMHP_X_BITS(kCbMul1, 8) } else { FORMHP_X_BITS(kCbMcg, 8) }
    } else {
        if (codebook == kCbMul1) { FORMHP_X_BITS(kCbMul1, 4) } else { FORMHP_X_BITS(kCbMcg, 4) }
    }
#undef FORMHP_X_BITS
#undef FORMHP_X_RUN
    return 0;
}

int formhp_v100x_sim_mid(const float* yg, const float* yu, const int32_t* ids, const int32_t* g2l, int n_experts, const uint16_t* sv13, const uint16_t* su2,
                         uint16_t* hm, int inter, int slots, float clamp)
{
    if (bad_width(inter) || slots < 1 || n_experts < 1 || !(clamp >= 0.f)) return -1;
    run_grid(chunks(inter), (unsigned) slots, kGlueWarps * 32, [&] { x_mid_kernel(yg, yu, ids, g2l, n_experts, sv13, su2, hm, inter, clamp); });
    return 0;
}

int formhp_v100x_sim_mid1(const float* yu, const int32_t* ids, const int32_t* g2l, int n_experts, const uint16_t* sv13, const uint16_t* su2, uint16_t* hm,
                          int inter, int slots, float clamp)
{
    if (bad_width(inter) || slots < 1 || n_experts < 1 || !(clamp > 0.f)) return -1;
    run_grid(chunks(inter), (unsigned) slots, kGlueWarps * 32, [&] { x_mid1_kernel(yu, ids, g2l, n_experts, sv13, su2, hm, inter, clamp); });
    return 0;
}

int formhp_v100x_sim_post(const float* yd, const int32_t* ids, const int32_t* g2l, int n_experts, const float* topk_w, const uint16_t* sv2, float* out,
                          int hidden, int tokens, int topk)
{
    if (bad_width(hidden) || tokens < 1 || topk < 1 || n_experts < 1) return -1;
    run_grid(chunks(hidden), (unsigned) tokens, kGlueWarps * 32, [&] { x_post_kernel(yd, ids, g2l, n_experts, topk_w, sv2, out, hidden, topk); });
    return 0;
}

int formhp_v100x_sim_zc_split(const void* cpu_slots, int n, int n_tab, int layer, int n_layers, int me, const void* ring, const void* round_dev,
                              const void* owner_tabs, int z, void* ids, void* item_row, void* meta)
{
    if (n < 1 || n > kZcLanes || z < 1 || layer < 0 || layer >= n_layers) return -1;
    run_grid(1, 1, 32, [&] {
        x_zc_split_kernel((const int32_t*) cpu_slots, n, n_tab, layer, n_layers, me, (const long long*) ring, (const long long*) round_dev,
                          (const signed char*) owner_tabs, z, (int32_t*) ids, (int32_t*) item_row, (int32_t*) meta);
    });
    return 0;
}

int formhp_v100x_sim_zc_stage(const void* src, long long pitch, const long long* off, const long long* nb, const long long* dst, const void* item_row, int z)
{
  XZcCopy c;
  c.src = static_cast<const char*>(src);
  c.pitch = pitch;
  int pieces = 0;
  for (int f = 0; f < 6; ++f) {
    c.off[f] = off[f];
    c.nb[f] = nb[f];
    c.dst[f] = reinterpret_cast<char*>(dst[f]);
    if (nb[f] <= 0 || nb[f] % 16 || (reinterpret_cast<unsigned long long>(c.src) + off[f]) % 16 || dst[f] % 16) return -1;
    pieces += static_cast<int>((nb[f] + kZcPiece - 1) / kZcPiece);
  }
  if (z < 1 || pitch % 16) return -1;
    run_grid((unsigned) pieces, (unsigned) z, 32, [&] { x_zc_stage_kernel(c, (const int32_t*) item_row); });
    return 0;
}

unsigned long long formhp_v100x_sim_devptr(void* host) { return (unsigned long long) host; }

}  // extern "C"
