// draft_window_sim <directory> <parts> <resident> <seed> -- csrc/attention/draft_window.cuh on the CPU: eight draft rows a session over their window, twice on the same counters. resident 0: a block after
// the other, else so many blocks at once, each a process (grid_together.hpp), so any of them can be the last. Counts the cells' bytes it loads.
#include "grid_together.hpp"

inline float __uint_as_float(uint32_t v) { float f; std::memcpy(&f, &v, 4); return f; }
inline uint32_t __float_as_uint(float v) { uint32_t f; std::memcpy(&f, &v, 4); return f; }
inline float4 make_float4(float a, float b, float c, float d) { return {a, b, c, d}; }
inline float2 __half22float2(__half2 h) { return {__half2float(h.x), __half2float(h.y)}; }
inline uint32_t __shfl_sync(unsigned, uint32_t v, int from) { const uint32_t r = sim::exchange(v)[from & 31]; sim::done(); return r; }
inline bool __all_sync(unsigned, bool v) { const bool* b = sim::exchange(v); bool r = true; for (int i = 0; i < 32; ++i) r = r && b[i]; sim::done(); return r; }
inline void __threadfence() {}
using std::frexp;
inline float frexpf(float v, int* e) { return std::frexp(v, e); }
inline float ldexpf(float v, int e) { return std::ldexp(v, e); }
static long loads = 0;
static const unsigned char *lo_k = nullptr, *hi_k = nullptr, *lo_v = nullptr, *hi_v = nullptr;
template <class T> inline T __ldg(const T* p) {
    const auto* q = (const unsigned char*) p;
    if ((uintptr_t) p % sizeof(T)) sim::die("a load off its alignment");
    if ((q >= lo_k && q < hi_k) || (q >= lo_v && q < hi_v)) loads += sizeof(T);
    return *p;
}

#define FLLIPER_KERNEL_CPU_SIM 1
namespace draftwin {
using ::ex2;
template <bool TRANS> void x4(uint32_t* r, const void* p) {
    sim::in_smem(p, 16, 16);
    const void* const* at = sim::exchange(p);
    const int i = sim::lane() / 4, j = 2 * (sim::lane() % 4);
    for (int m = 0; m < 4; ++m) {
        const auto el = [&](int row, int col) { return (uint32_t) ((const uint16_t*) at[8 * m + row])[col]; };
        r[m] = TRANS ? (el(j, i) | el(j + 1, i) << 16) : (el(i, j) | el(i, j + 1) << 16);
    }
    sim::done();
}
inline void mma16816(float* c, const uint32_t* a, const uint32_t* b) { sim::mma<false>(*reinterpret_cast<float(*)[4]>(c), *reinterpret_cast<const uint32_t(*)[4]>(a), b[0], b[1]); }
inline void ldsm_x4(uint32_t* r, const void* p) { x4<false>(r, p); }
inline void ldsm_x4_t(uint32_t* r, const void* p) { x4<true>(r, p); }
inline uint2 far2(const uint32_t* p) { return {p[0], p[1]}; }
inline float4 far4(const float* p) { return {p[0], p[1], p[2], p[3]}; }
inline int arrive(int32_t* p) { sim::stroll(2); const int o = __atomic_fetch_add(p, 1, __ATOMIC_SEQ_CST); sim::stroll(2); return o; }
}  // namespace draftwin
#include "draft_window.cuh"

int main(int argc, char** argv) {
    if (argc != 5) return 2;
    sim::init();
    sim::dir = argv[1];
    const int parts = std::atoi(argv[2]), resident = std::atoi(argv[3]);
    const unsigned seed = (unsigned) std::atoi(argv[4]);
    namespace dw = draftwin;
    const auto* m = (const int64_t*) sim::load("meta");                       // sessions width window_left causal stride slots line8 len8 k_row v_row
    const auto* scale = (const double*) sim::load("scale");
    dw::Args a = {};
    size_t kb = 0, vb = 0;
    a.q = (const uint16_t*) sim::load("q"); a.k_own = (const uint16_t*) sim::load("k_own"); a.v_own = (const uint16_t*) sim::load("v_own");
    a.k = (const unsigned char*) sim::load("k", &kb); a.v = (const unsigned char*) sim::load("v", &vb);
    lo_k = a.k; hi_k = a.k + kb; lo_v = a.v; hi_v = a.v + vb;
    a.r2t = (const int32_t*) sim::load("r2t"); a.line = sim::load("line"); a.len = sim::load("len");
    const int sessions = (int) m[0];
    a.width = (int) m[1]; a.window_left = (int) m[2]; a.causal = (int) m[3]; a.stride = m[4]; a.slots = (int) m[5]; a.line8 = (int) m[6]; a.len8 = (int) m[7]; a.k_row = (int) m[8]; a.v_row = (int) m[9];
    a.scale_log2 = (float) (*scale * 1.4426950408889634);
    const size_t groups = (size_t) sessions * (dw::KVH / dw::HB), slabs = groups * parts * dw::QB, out = (size_t) sessions * dw::RT * dw::KVH * dw::G * dw::HD * 2;
    a.part = (uint32_t*) sim::shared(slabs * dw::HD * 2); a.lse = (float*) sim::shared(slabs * 4); a.count = (int32_t*) sim::shared(groups * 4); a.out = (uint16_t*) sim::shared(out);
    std::memset(a.count, 0, groups * 4);
    for (int turn = 0; turn < 2; ++turn) {                                    // the second launch finds the counters as the first left them
        std::memset(a.part, 0x7f, slabs * dw::HD * 2); std::memset(a.lse, 0xff, slabs * 4); std::memset(a.out, 0xff, out);     // NaN: what nobody writes shows
        const auto run = [&] { dw::draft_window_kernel(a); };
        const dim3 grid{parts, dw::KVH / dw::HB, sessions};
        const size_t room = dw::room_bytes(a.width, parts);
        if (resident) sim::launch_together("draft_window", grid, dw::THREADS, room, resident, seed + (unsigned) turn, run);
        else sim::launch("draft_window", grid, dw::THREADS, room, run);
        sim::save(turn ? "out1" : "out0", a.out, out);
    }
    sim::save("count", a.count, groups * 4);
    std::printf("%ld %zu %d\n", loads / 2, dw::room_bytes(a.width, parts), dw::THREADS);
    return 0;
}
