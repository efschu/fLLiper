// window_experts_sim <directory> <blocks> <resident> <seed> -- csrc/moe/experts_window_w4a16.cuh on the CPU: calls one after the other on the same counters. resident 0: a block after the other.
#include "grid_together.hpp"

inline int __popcll(unsigned long long v) { return __builtin_popcountll(v); }
inline float __uint_as_float(uint32_t v) { float f; std::memcpy(&f, &v, 4); return f; }
inline float4 make_float4(float a, float b, float c, float d) { return {a, b, c, d}; }
inline unsigned long long atomicOr(unsigned long long* p, unsigned long long v) { const unsigned long long o = *p; *p |= v; return o; }
inline float atomicAdd(float* p, float v) {
    sim::stroll(9973);
    float o = __atomic_load_n((uint32_t*) p, __ATOMIC_RELAXED) ? *p : 0.0f, w;
    do w = o + v; while (!__atomic_compare_exchange((uint32_t*) p, (uint32_t*) &o, (uint32_t*) &w, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST));
    return o;
}
inline void __threadfence() {}

#define FLLIPER_KERNEL_CPU_SIM 1
namespace wex {
using ::cp16;
using ::cp_commit;
using ::cp_wait;
inline void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) { sim::mma<false>(c, a, b0, b1); }
inline uint32_t bits(__half2 h) { uint32_t r; std::memcpy(&r, &h, 4); return r; }
inline uint32_t mul_f16x2(uint32_t a, uint32_t b) { __half2 x, y; std::memcpy(&x, &a, 4); std::memcpy(&y, &b, 4); return bits(__hmul2(x, y)); }
inline uint32_t f16x2(float lo, float hi) { return bits(__floats2half2_rn(lo, hi)); }
inline long long look(const long long* p) { sim::poll(); return __atomic_load_n(p, __ATOMIC_SEQ_CST); }
inline long long count(long long* p) { sim::stroll(3); return __atomic_fetch_add(p, 1LL, __ATOMIC_SEQ_CST); }
inline void lift(long long* p, long long v) {
    sim::stroll(5);
    long long o = __atomic_load_n(p, __ATOMIC_SEQ_CST);
    while (o < v && !__atomic_compare_exchange_n(p, &o, v, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {}
}
inline int shfl_up(int v, int o) { const int* b = sim::exchange(v); const int r = sim::lane() >= o ? b[sim::lane() - o] : v; sim::done(); return r; }
}  // namespace wex
#include "experts_window_w4a16.cuh"

int main(int argc, char** argv) {
    if (argc != 5) return 2;
    sim::init();
    sim::dir = argv[1];
    const int blocks = std::atoi(argv[2]), resident = std::atoi(argv[3]);
    const unsigned seed = (unsigned) std::atoi(argv[4]);
    const auto* m = (const int64_t*) sim::load("meta");                       // calls topk experts, then the rows of each call
    const auto* clamp = (const double*) sim::load("scale");
    wex::Args a = {};
    a.topk = (int) m[1]; a.experts = (int) m[2]; a.clamp = (float) *clamp;
    a.w1 = (const uint32_t*) sim::load("w1"); a.w2 = (const uint32_t*) sim::load("w2"); a.s1 = (const uint8_t*) sim::load("s1"); a.s2 = (const uint8_t*) sim::load("s2");
    a.g1 = (const uint16_t*) sim::load("g1"); a.g2 = (const uint16_t*) sim::load("g2");
    size_t words = 0;
    const void* left = sim::load("words", &words);
    a.words = (long long*) sim::shared(words); std::memcpy(a.words, left, words);
    for (int c = 0; c < (int) m[0]; ++c) {
        char n[64];
        const auto named = [&](const char* what) { std::snprintf(n, sizeof n, "%s%d", what, c); return n; };
        a.rows = (int) m[3 + c];
        a.x = (const uint16_t*) sim::load(named("x")); a.ids = (const int32_t*) sim::load(named("ids")); a.weight = (const float*) sim::load(named("weight"));
        const size_t out = (size_t) a.rows * wex::K * 4, h = (size_t) a.rows * a.topk * wex::I * 2;
        a.out = (float*) sim::shared(out); std::memset(a.out, 0xff, out);   // NaN: what nobody sets to zero shows
        a.h = (uint16_t*) sim::shared(h); std::memset(a.h, 0xff, h);
        const auto run = [&] { wex::window_kernel(a); };
        if (resident) sim::launch_together("window", {blocks, 1, 1}, wex::THREADS, sizeof(wex::Room), resident, seed + (unsigned) c, run);
        else sim::launch("window", {blocks, 1, 1}, wex::THREADS, sizeof(wex::Room), run);
        sim::save(named("out"), a.out, out);
    }
    sim::save("words", a.words, words);
    std::printf("room %zu stages %d items %d %d\n", sizeof(wex::Room), wex::STAGES, wex::C1, wex::C2);
    return 0;
}
