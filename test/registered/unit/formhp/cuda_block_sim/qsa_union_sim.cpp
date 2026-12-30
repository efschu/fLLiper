// qsa_union_sim <directory> <parts> -- csrc/attention/qsa_union.cuh on the CPU (cuda_block_sim.hpp): eight rows over the union of their cells, then their parts together. It counts what is loaded.
#include "cuda_block_sim.hpp"

inline uint32_t atomicOr(uint32_t* p, uint32_t v) { const uint32_t o = *p; *p |= v; return o; }
inline float __uint_as_float(uint32_t v) { float f; std::memcpy(&f, &v, 4); return f; }
inline uint32_t __float_as_uint(float v) { uint32_t f; std::memcpy(&f, &v, 4); return f; }
inline float4 make_float4(float a, float b, float c, float d) { return {a, b, c, d}; }
inline float __low2float(__half2 h) { return __half2float(h.x); }
inline float __high2float(__half2 h) { return __half2float(h.y); }
inline uint32_t __shfl_sync(unsigned, uint32_t v, int from) { const uint32_t r = sim::exchange(v)[from & 31]; sim::done(); return r; }
inline void __syncwarp() { sim::meet(sim::warp()); }
inline bool __all_sync(unsigned, bool v) { const bool* b = sim::exchange(v); bool r = true; for (int i = 0; i < 32; ++i) r = r && b[i]; sim::done(); return r; }
inline int atomicAdd(int* p, int v) { const int o = *p; *p += v; return o; }
inline uint32_t atomicCAS(uint32_t* p, uint32_t c, uint32_t v) { const uint32_t o = *p; if (o == c) *p = v; return o; }
inline int __popc(uint32_t v) { return __builtin_popcount(v); }
inline float __shfl_sync(unsigned, float v, int from) { const float r = sim::exchange(v)[from & 31]; sim::done(); return r; }
using std::frexp;
inline float frexpf(float v, int* e) { return std::frexp(v, e); }
inline float ldexpf(float v, int e) { return std::ldexp(v, e); }

#define FLLIPER_KERNEL_CPU_SIM 1
namespace smem_of { template <bool TRANS> void x4(uint32_t* r, const void* p) {
    sim::in_smem(p, 16, 16);
    const void* const* at = sim::exchange(p);
    const int i = sim::lane() / 4, j = 2 * (sim::lane() % 4);
    for (int m = 0; m < 4; ++m) {
        const auto el = [&](int row, int col) { return (uint32_t) ((const uint16_t*) at[8 * m + row])[col]; };
        r[m] = TRANS ? (el(j, i) | el(j + 1, i) << 16) : (el(i, j) | el(i, j + 1) << 16);
    }
    sim::done();
} }
static long lines_loaded = 0;
namespace qsaunion {
inline void cp16(void* d, const void* s) { ++lines_loaded; ::cp16(d, s); }
using ::cp_commit;
using ::cp_wait;
using ::ex2;
inline void cp8(void* d, const void* s) { sim::cp(d, s, 8); }
inline void mma16816(float* c, const uint32_t* a, const uint32_t* b) { sim::mma<false>(*reinterpret_cast<float(*)[4]>(c), *reinterpret_cast<const uint32_t(*)[4]>(a), b[0], b[1]); }
inline void ldsm_x4(uint32_t* r, const void* p) { smem_of::x4<false>(r, p); }
inline void ldsm_x4_t(uint32_t* r, const void* p) { smem_of::x4<true>(r, p); }
inline void ldsm_x2(uint32_t* r, const void* p) { ::ld_x2(r[0], r[1], p); }
}  // namespace qsaunion
#include "qsa_union.cuh"

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    sim::init();
    sim::dir = argv[1];
    const int parts = std::atoi(argv[2]);
    namespace qu = qsaunion;
    const auto* m = (const int64_t*) sim::load("meta");                       // n_q cap limit row_bytes stride len8 req8
    const auto* scale = (const double*) sim::load("scale");
    qu::Attend a = {};
    a.q = (const uint16_t*) sim::load("q"); a.k = (const unsigned char*) sim::load("k"); a.v = (const unsigned char*) sim::load("v");
    a.picks = (const int32_t*) sim::load("picks"); a.len = sim::load("len"); a.req = sim::load("req"); a.r2t = (const int32_t*) sim::load("r2t"); a.page_table = (const int32_t*) sim::load("page_table");
    a.n_q = (int) m[0]; a.cap = (int) m[1]; a.limit = (int) m[2]; a.row_bytes = (int) m[3]; a.stride = m[4]; a.len8 = (int) m[5]; a.req8 = (int) m[6];
    a.bits = m[7] ? (int) m[7] : qu::BITS; a.scale_log2 = (float) (*scale * 1.4426950408889634);
    a.door = (long long*) sim::guarded(64); std::memset(a.door, 0, 64);
    const int tiles = (a.n_q + qu::RT - 1) / qu::RT, heads = qu::KVH * qu::G;
    const size_t pairs = (size_t) a.n_q * heads, slabs = pairs * parts;
    a.part = (float*) sim::guarded(slabs * qu::HD * 4); a.lse = (float*) sim::guarded(slabs * 4);
    std::memset(a.part, 0xff, slabs * qu::HD * 4); std::memset(a.lse, 0xff, slabs * 4);         // NaN: what nobody writes shows
    sim::launch("attend", {parts, qu::KVH, tiles}, qu::THREADS, qu::room_bytes(a.bits), [&] { qu::union_attend_kernel(a); });
    sim::save("lse", a.lse, slabs * 4);
    sim::save("door", a.door, 64);
    qu::Merge b = {a.part, a.lse, (uint16_t*) sim::guarded(pairs * qu::HD * 2), (int) pairs, parts};
    std::memset(b.out, 0xff, pairs * qu::HD * 2);
    sim::launch("merge", {(int) ((pairs + qu::MERGE_WARPS - 1) / qu::MERGE_WARPS), 1, 1}, qu::MERGE_WARPS * 32, 0, [&] { qu::union_merge_kernel(b); });
    sim::save("out", b.out, pairs * qu::HD * 2);
    std::printf("%ld lines of 16 bytes, room %zu threads %d places %d least_parts %ld\n", lines_loaded, qu::room_bytes(a.bits), qu::THREADS, 1 << a.bits, (long) qu::least_parts(a.cap));
    return 0;
}
