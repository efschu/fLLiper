// nemochonk-1224: the grouped Marlin kernel (jit_kernel/csrc/gemm/marlin_moe, the A16 one) with its own choice of a tile, run on the CPU against guard pages: cuda_block_sim.hpp (one block at a time a
// fiber a thread) and grid_together.hpp (blocks that wait for each other). test_marlin_moe_smem_1224.py copies the kernel's files, gives the bodies of their assembler helpers and the two launches to
// this file and leaves every other line as it is. What it is for: shared memory. A card gives a block 101 376 bytes (sm_86, sm_120), the kernel lays out what its tile needs, and a check in
// between says whether that fits.
#include <cassert>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>

#include "grid_together.hpp"

struct alignas(16) int4 { int x, y, z, w; };
struct alignas(8) int2 { int x, y; };
using half = __half; using half2 = __half2; using fp16_t = __half; using fp16x2_t = __half2;
using nv_bfloat16 = __nv_bfloat16; using nv_bfloat162 = __nv_bfloat162; using bf16_t = __nv_bfloat16; using bf16x2_t = __nv_bfloat162;
template <class T, class U> constexpr auto div_ceil(T a, U b) { return (a + b - 1) / b; }

inline __half __float2half(float f) { return __float2half_rn(f); }
inline __half2 __half2half2(__half h) { return {h, h}; }
inline __half2 __float2half2_rn(float f) { return __half2half2(__float2half_rn(f)); }
inline __nv_bfloat16 __float2bfloat16(float f) { return __float2bfloat16_rn(f); }
inline __nv_bfloat162 __bfloat162bfloat162(__nv_bfloat16 v) { return {v, v}; }
inline __nv_bfloat162 __float2bfloat162_rn(float f) { return __bfloat162bfloat162(__float2bfloat16_rn(f)); }
inline __nv_bfloat162 __halves2bfloat162(__nv_bfloat16 a, __nv_bfloat16 b) { return {a, b}; }
#define SIM_PAIR(T2, up, down)                                                                                      \
    inline T2 __hadd2(T2 a, T2 b) { return {down(up(a.x) + up(b.x)), down(up(a.y) + up(b.y))}; }                    \
    inline T2 __hfma2(T2 a, T2 b, T2 c) { return {down(std::fma(up(a.x), up(b.x), up(c.x))), down(std::fma(up(a.y), up(b.y), up(c.y)))}; } \
    inline T2 __hneg2(T2 a) { return {down(-up(a.x)), down(-up(a.y))}; }
SIM_PAIR(__half2, __half2float, __float2half_rn)
SIM_PAIR(__nv_bfloat162, __bfloat162float, __float2bfloat16_rn)
inline __nv_bfloat162 __hsub2(__nv_bfloat162 a, __nv_bfloat162 b) { return __hadd2(a, __hneg2(b)); }
inline __nv_bfloat162 __hmul2(__nv_bfloat162 a, __nv_bfloat162 b) {
    return {__float2bfloat16_rn(__bfloat162float(a.x) * __bfloat162float(b.x)), __float2bfloat16_rn(__bfloat162float(a.y) * __bfloat162float(b.y))};
}
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fdiv_rn(float a, float b) { return a / b; }

inline int __reduce_add_sync(unsigned, int v) {
    const int* all = sim::exchange(v);
    int s = 0;
    for (int i = 0; i < 32; ++i) s += all[i];
    sim::done();
    return s;
}
inline int atomicAdd(int* p, int v) { return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST); }
template <class T2> T2 atomicAdd(T2* p, T2 v) {                               // a pair of 16-bit floats at once
    auto* w = (uint32_t*) p;
    uint32_t was = __atomic_load_n(w, __ATOMIC_SEQ_CST), now;
    T2 a, b;
    do { std::memcpy((void*) &a, &was, 4); b = __hadd2(a, v); std::memcpy(&now, (void*) &b, 4); } while (!__atomic_compare_exchange_n(w, &was, now, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST));
    return a;
}

namespace sim {
// ldmatrix.m8n8.x1 / x2 / x4: matrix m comes from the rows lanes 8 m .. 8 m + 7 name
template <int N> void ldmatrix(uint32_t* a, const void* p) {
    if (lane() < 8 * N) in_smem(p, 16, 16);
    const void* const* at = exchange(p);
    uint32_t r[4] = {};
    const int i = lane() / 4, j = 2 * (lane() % 4);
    for (int m = 0; m < N; ++m) r[m] = (uint32_t) ((const uint16_t*) at[8 * m + i])[j] | (uint32_t) ((const uint16_t*) at[8 * m + i])[j + 1] << 16;
    done();
    for (int m = 0; m < N; ++m) a[m] = r[m];
}
inline void wait_for(const int* word, bool (*right)(int, int), int want) { while (!right(__atomic_load_n(word, __ATOMIC_SEQ_CST), want)) poll(); looking_since = 0.0; }

inline int card_smem = 101376, card_regs = 96, card_sms = 1, resident = 1;
inline int* laid_out = nullptr;                                               // bytes the kernel's own layout asks for, by the kernel
inline void layout(const void* end) { if (cur == 0) __atomic_store_n(laid_out, (int) ((const unsigned char*) end - smem), __ATOMIC_SEQ_CST); }

template <class K> struct Start {
    K kernel; int blocks, threads, bytes;
    template <class... A> void operator()(A... a) const {
        std::printf("START blocks=%d threads=%d bytes=%d\n", blocks, threads, bytes);
        std::fflush(stdout);
        launch_together("Marlin", {blocks, 1, 1}, threads, (size_t) bytes, resident, 7u, [=, this] { kernel(a...); });
    }
};
template <class K> Start(K, int, int, int) -> Start<K>;
}  // namespace sim

// the runtime calls of the host side
namespace host {
template <class... A> [[noreturn]] void Panic(const A&... a) { std::ostringstream s; (s << ... << a); throw std::runtime_error(s.str()); }
template <class... A> void RuntimeCheck(bool ok, const A&... a) { if (!ok) Panic("refused: ", a...); }
inline void RuntimeDeviceCheck(int rc) { RuntimeCheck(rc == 0, "a runtime call"); }
}  // namespace host
using cudaStream_t = void*;
struct cudaFuncAttributes { int numRegs; };
enum { cudaDevAttrMaxSharedMemoryPerBlockOptin, cudaFuncAttributeMaxDynamicSharedMemorySize };
inline int cudaDeviceGetAttribute(int* v, int, int) { *v = sim::card_smem; return 0; }
template <class K> int cudaFuncGetAttributes(cudaFuncAttributes* a, K) { a->numRegs = sim::card_regs; return 0; }
template <class K> int cudaFuncSetAttribute(K, int, int) { return 0; }

#include "gemm/marlin_moe/moe_wna16_marlin.cuh"

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    sim::init();
    sim::dir = argv[1];
    size_t n = 0;
    const int* m = (const int*) sim::load("meta.bin", &n);
    const int rows = m[0], topk = m[1], N = m[2], K = m[3], block = m[4], groups = m[5], atomic = m[6], weigh = m[7], fmt = m[8], filtered = m[13];
    sim::card_smem = m[9]; sim::card_sms = m[10]; sim::resident = m[11]; sim::card_regs = m[12];
    void *A = sim::load("a.bin"), *B = sim::load("b.bin"), *S = sim::load("s.bin"), *ids = sim::load("ids.bin"), *exp = sim::load("experts.bin"), *cnt = sim::load("n.bin"), *w = sim::load("w.bin");
    size_t gb = 0;
    void* g = sim::load("g.bin", &gb);
    const size_t c_bytes = (size_t) rows * topk * N * 2, t_bytes = (size_t) sim::card_sms * 4 * block * 256 * 4 * (block == 8 ? 2 : 1);
    void *C = sim::shared(c_bytes), *T = sim::shared(t_bytes);
    int* locks = (int*) sim::shared((size_t) sim::card_sms * 16);
    sim::laid_out = (int*) sim::shared(16);
    std::memset(C, 0xff, c_bytes);                                            // NaN: a row nobody writes shows
    const host::ScalarType type = fmt == 8 ? host::kFE4M3fn : host::kFE2M1f;
    const int first = groups > 1 ? K / groups : -1, bits = (int) type.size_bits(), m_blocks = div_ceil(block, 16);
    {
        using namespace device::marlin_moe;
        const auto cfg = determine_exec_config<nv_bfloat16>(type, rows, N, K, m_blocks, block == 8, bits, first, false, true, false, false, sim::card_smem);
        const int check = cfg.tb_cfg.thread_k < 0 ? 0 : get_kernel_cache_size(cfg.tb_cfg, block == 8, m_blocks, rows, N, K, bits, first, false, true, false, false);
        std::printf("TILE tile_k=%d tile_n=%d per_sm=%d check=%d\n", cfg.tb_cfg.thread_k, cfg.tb_cfg.thread_n, cfg.blocks_per_sm, check);
    }
    int rc = 0;
    try {
        device::marlin_moe::marlin_mm<nv_bfloat16>(A, B, C, T, nullptr, S, g, nullptr, nullptr, nullptr, nullptr, ids, exp, cnt, w, block, topk, weigh != 0, filtered != 0, rows, N, K, locks, type,
                                                   false, false, true, false, groups, first, 0, nullptr, -1, -1, sim::card_sms, atomic != 0, true, false, 0, 0.0f);
    } catch (const std::exception& e) {
        std::printf("REFUSED %s\n", e.what());
        rc = 5;
    }
    std::printf("LAYOUT %d\n", *sim::laid_out);
    for (int i = 0; i < 4 * sim::card_sms; ++i) if (locks[i] != 0) { std::printf("LOCK %d left at %d\n", i, locks[i]); rc = rc ? rc : 6; }
    if (rc == 0) sim::save("c.bin", C, c_bytes);
    return rc;
}
