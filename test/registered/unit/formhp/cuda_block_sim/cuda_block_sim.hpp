// pd-v100 1223: a CUDA kernel's own source, run block by block on the CPU -- every thread a fiber, every global and shared array against a guard page, the tensor-core instructions by their definition in the CUDA
// documentation (fragments of mma.sync.m16n8k16, ldmatrix.m8n8). For the kernels of csrc/attention that say so (FLLIPER_KERNEL_CPU_SIM leaves their asm helpers and their launcher out). What it finds: a read or
// write outside an array (SIGSEGV with the block and thread), a lane that misses a collective operation (deadlock), data read before its cp.async was waited for (poison), wrong fragments (wrong values).
// What it cannot find: timing, bank conflicts, register pressure. No new kernel on the card before this, after a probe script of mine read behind its own array there (Xid 43).
// Looked at first: HIP-CPU (MIT, AMD) has fibers, barriers and shuffles, no mma / ldmatrix / cp.async.
#pragma once
#include <signal.h>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string_view>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static
#define __restrict__
#define __align__(n) alignas(n)
#define CUDA_SIM_SMEM(name) unsigned char* const name = sim::smem

struct dim3 { int x, y, z; };
struct alignas(8) float2 { float x, y; };
struct alignas(16) float4 { float x, y, z, w; };
struct alignas(8) uint2 { unsigned x, y; };
struct alignas(16) uint4 { unsigned x, y, z, w; };
inline float2 make_float2(float a, float b) { return {a, b}; }
inline uint2 make_uint2(unsigned a, unsigned b) { return {a, b}; }
inline uint4 make_uint4(unsigned a, unsigned b, unsigned c, unsigned d) { return {a, b, c, d}; }
template <class T> T min(T a, T b) { return a < b ? a : b; }
template <class T> T max(T a, T b) { return a > b ? a : b; }

struct __half { uint16_t b; };
struct alignas(4) __half2 { __half x, y; };
struct __nv_bfloat16 { uint16_t b; };
struct alignas(4) __nv_bfloat162 { __nv_bfloat16 x, y; };
inline float __half2float(__half h) { _Float16 f; std::memcpy(&f, &h, 2); return (float) f; }
inline __half __float2half_rn(float v) { const _Float16 f = (_Float16) v; __half h; std::memcpy(&h, &f, 2); return h; }
inline __half __ushort_as_half(uint16_t b) { return {b}; }
inline __half2 __halves2half2(__half a, __half b) { return {a, b}; }
inline __half2 __floats2half2_rn(float a, float b) { return {__float2half_rn(a), __float2half_rn(b)}; }
inline __half2 __hsub2(__half2 a, __half2 b) { return {__float2half_rn(__half2float(a.x) - __half2float(b.x)), __float2half_rn(__half2float(a.y) - __half2float(b.y))}; }
inline __half2 __hmul2(__half2 a, __half2 b) { return {__float2half_rn(__half2float(a.x) * __half2float(b.x)), __float2half_rn(__half2float(a.y) * __half2float(b.y))}; }
inline float __bfloat162float(__nv_bfloat16 v) { const uint32_t u = (uint32_t) v.b << 16; float f; std::memcpy(&f, &u, 4); return f; }
inline float2 __bfloat1622float2(__nv_bfloat162 v) { return {__bfloat162float(v.x), __bfloat162float(v.y)}; }
inline __nv_bfloat16 __float2bfloat16_rn(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    if (f != f) return {(uint16_t) 0x7fc0};
    return {(uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16)};
}
inline unsigned __byte_perm(unsigned x, unsigned y, unsigned s) {
    const uint64_t v = ((uint64_t) y << 32) | x;
    unsigned r = 0;
    for (int i = 0; i < 4; ++i) r |= (unsigned) ((v >> (8 * ((s >> (4 * i)) & 7))) & 0xff) << (8 * i);
    return r;
}
inline unsigned long long atomicAdd(unsigned long long* p, unsigned long long v) { const unsigned long long o = *p; *p += v; return o; }

namespace sim {

inline dim3 block, grid;
inline unsigned char* smem = nullptr;
inline size_t smem_bytes = 0;
inline const char* what = "";

struct Group { int size = 0, arrived = 0; long gen = 0; };
struct Pending { void* dst; unsigned char data[16]; int bytes; long group; };
struct Fiber { ucontext_t ctx; std::vector<unsigned char> stack; bool done = false; long group = 0; std::vector<Pending> copies; const Group* on = nullptr; long gen = 0; };
inline std::vector<Fiber> fibers;
inline Group everybody, warps[32];
inline ucontext_t home;
inline int cur = 0, alive = 0;
inline std::function<void()> body;

[[noreturn]] inline void die(const char* msg) {
    std::fprintf(stderr, "SIM %s: %s in block (%d, %d, %d) thread %d\n", what, msg, block.x, block.y, block.z, cur);
    std::fflush(stderr);
    _exit(3);
}
inline void on_segv(int, siginfo_t* i, void*) {
    char b[200];
    const int n = std::snprintf(b, sizeof b, "SIM %s: ACCESS OUTSIDE AN ARRAY at %p in block (%d, %d, %d) thread %d\n", what, i->si_addr, block.x, block.y, block.z, cur);
    (void) !write(2, b, (size_t) n);
    _exit(4);
}
// an array whose end touches a page nobody may read (its begin too when it fills whole pages)
inline void* guarded(size_t bytes, size_t align = 16) {
    const size_t pg = 4096, use = (bytes + pg - 1) / pg * pg;
    auto* p = (unsigned char*) mmap(nullptr, use + 2 * pg, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED || mprotect(p + pg, use, PROT_READ | PROT_WRITE)) die("no memory");
    size_t off = use - bytes;
    off -= off % align;
    return p + pg + off;
}
// Who runs next: a lane of the same warp as long as one can, then the next warp (every other block the previous one) -- the warps drift as far apart as the barriers let them, so what is missing between two
// of them shows. Nobody can = a lane misses a barrier or a collective operation.
inline int next() {
    const int n = (int) fibers.size(), w = n / 32, at = cur >> 5, step = (block.x + block.y + block.z) & 1 ? w - 1 : 1;
    for (int i = 0; i < w; ++i) {
        const int ww = (at + i * step) % w;
        for (int l = 1; l <= 32; ++l) {
            const Fiber& f = fibers[(size_t) (32 * ww + (cur + l) % 32)];
            if (!f.done && (f.on == nullptr || f.on->gen != f.gen)) return 32 * ww + (cur + l) % 32;
        }
    }
    die("DEADLOCK: a lane misses a barrier or a collective operation of its warp");
}
inline void meet(Group& g) {
    if (++g.arrived == g.size) { g.arrived = 0; ++g.gen; return; }
    const int from = cur;
    Fiber& f = fibers[(size_t) from];
    f.on = &g; f.gen = g.gen;
    cur = next();
    if (cur != from) swapcontext(&f.ctx, &fibers[(size_t) cur].ctx);
    f.on = nullptr;
}
inline void entry() {
    body();
    fibers[(size_t) cur].done = true;
    if (--alive == 0) setcontext(&home);
    cur = next();
    setcontext(&fibers[(size_t) cur].ctx);
}
inline int lane() { return cur & 31; }
inline Group& warp() { return warps[cur >> 5]; }

inline void run_block(int threads, size_t bytes, const std::function<void()>& fn) {
    if (!smem || bytes != smem_bytes) { smem = (unsigned char*) guarded(bytes, 16); smem_bytes = bytes; }
    std::memset(smem, 0xff, bytes);                                           // poison: NaN in every format
    body = fn;
    fibers.resize((size_t) threads);
    everybody = {threads, 0, 0};
    for (auto& w : warps) w = {32, 0, 0};
    alive = threads;
    for (int i = 0; i < threads; ++i) {
        Fiber& f = fibers[(size_t) i];
        if (f.stack.empty()) f.stack.resize(64 << 10);
        f.done = false; f.group = 0; f.copies.clear(); f.on = nullptr;
        getcontext(&f.ctx);
        f.ctx.uc_stack.ss_sp = f.stack.data(); f.ctx.uc_stack.ss_size = f.stack.size(); f.ctx.uc_link = nullptr;
        makecontext(&f.ctx, entry, 0);
    }
    cur = 0;
    swapcontext(&home, &fibers[0].ctx);
}
template <class F> void launch(const char* name, dim3 g, int threads, size_t bytes, F fn) {
    what = name; grid = g;
    for (int z = 0; z < g.z; ++z) for (int y = 0; y < g.y; ++y) for (int x = 0; x < g.x; ++x) { block = {x, y, z}; run_block(threads, bytes ? bytes : 16, fn); }
}
inline void init() {
    struct sigaction s = {};
    static unsigned char alt[64 << 10];
    stack_t a = {}; a.ss_sp = alt; a.ss_size = sizeof alt; sigaltstack(&a, nullptr);
    s.sa_sigaction = on_segv; s.sa_flags = SA_SIGINFO | SA_ONSTACK; sigaction(SIGSEGV, &s, nullptr); sigaction(SIGBUS, &s, nullptr);
}

// every lane's value to every lane of the warp
template <class T> const T* exchange(const T& v) {
    static T box[32][32];
    const int w = cur >> 5;
    box[w][lane()] = v;
    meet(warps[w]);
    return box[w];
}
inline void done() { meet(warp()); }
inline void in_smem(const void* p, int bytes, int align) {
    const auto* q = (const unsigned char*) p;
    if (q < smem || q + bytes > smem + smem_bytes) die("a shared-memory instruction outside the block's shared memory");
    if ((uintptr_t) p % (uintptr_t) align) die("a shared-memory instruction off its alignment");
}
inline void cp(void* d, const void* s, int bytes) {
    in_smem(d, bytes, bytes);
    if ((uintptr_t) s % (uintptr_t) bytes) die("cp.async from an address off its alignment");
    Pending p{d, {}, bytes, fibers[(size_t) cur].group};
    std::memcpy(p.data, s, (size_t) bytes);                                   // the source's bounds: the guard page
    std::memset(d, 0xff, (size_t) bytes);                                     // it may land at any moment from here to its wait: who still needs what lay there reads poison
    fibers[(size_t) cur].copies.push_back(p);
}
inline void commit() { ++fibers[(size_t) cur].group; }
inline void wait(int open) {
    Fiber& f = fibers[(size_t) cur];
    std::vector<Pending> rest;
    for (auto& p : f.copies) { if (p.group < f.group - open) std::memcpy(p.dst, p.data, (size_t) p.bytes); else rest.push_back(p); }
    f.copies.swap(rest);
}
template <bool TRANS> void ld_x2(uint32_t& a, uint32_t& b, const void* p) {
    if (lane() < 16) in_smem(p, 16, 16);
    const void* const* at = exchange(p);
    uint32_t r[2];
    const int i = lane() / 4, j = 2 * (lane() % 4);
    for (int m = 0; m < 2; ++m) {
        const auto el = [&](int row, int col) { return (uint32_t) ((const uint16_t*) at[8 * m + row])[col]; };
        r[m] = TRANS ? (el(j, i) | el(j + 1, i) << 16) : (el(i, j) | el(i, j + 1) << 16);
    }
    done();
    a = r[0]; b = r[1];
}
struct Frag { uint32_t a[4], b[2]; };
template <bool BF16> void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    const auto val = [](uint32_t v, int hi) { const uint16_t u = (uint16_t) (hi ? v >> 16 : v & 0xffff); return BF16 ? __bfloat162float({u}) : __half2float({u}); };
    const Frag* f = exchange(Frag{{a[0], a[1], a[2], a[3]}, {b0, b1}});
    const int row = lane() / 4, col = 2 * (lane() % 4);
    float s[4] = {c[0], c[1], c[2], c[3]};
    for (int e = 0; e < 4; ++e) {
        const int r = row + (e >> 1) * 8, n = col + (e & 1);
        for (int k = 0; k < 16; ++k) {
            const int kl = (k % 8) / 2, hi = k & 1, up = k >= 8;              // the lane of a quad that holds K value k, and in which half
            s[e] += val(f[(r % 8) * 4 + kl].a[(r >= 8) + 2 * up], hi) * val(f[n * 4 + kl].b[up], hi);
        }
    }
    done();
    for (int e = 0; e < 4; ++e) c[e] = s[e];
}

}  // namespace sim

inline void __syncthreads() { sim::meet(sim::everybody); }
inline float __shfl_xor_sync(unsigned, float v, int o) { const float r = sim::exchange(v)[sim::lane() ^ o]; sim::done(); return r; }
struct SimThread { int x, y, z; };
#define threadIdx (SimThread{sim::cur, 0, 0})
#define blockIdx (sim::block)
#define gridDim (sim::grid)

// the helpers a kernel leaves to its includer
inline void cp16(void* d, const void* s) { sim::cp(d, s, 16); }
template <int B> void cp_ca(void* d, const void* s) { sim::cp(d, s, B); }
inline void cp_commit() { sim::commit(); }
template <int N> void cp_wait() { sim::wait(N); }
inline void ld_x2(uint32_t& a, uint32_t& b, const void* p) { sim::ld_x2<false>(a, b, p); }
inline void ld_x2_t(uint32_t& a, uint32_t& b, const void* p) { sim::ld_x2<true>(a, b, p); }
inline float ex2(float x) { return std::exp2(x); }

// arrays from and to files the test wrote
namespace sim {
inline std::string_view dir;
inline void* load(const char* name, size_t* bytes = nullptr) {
    char p[1000];
    std::snprintf(p, sizeof p, "%s/%s", dir.data(), name);
    FILE* f = std::fopen(p, "rb");
    if (!f) { if (bytes) *bytes = 0; return nullptr; }
    std::fseek(f, 0, SEEK_END); const size_t n = (size_t) std::ftell(f); std::fseek(f, 0, SEEK_SET);
    void* a = guarded(n);
    if (std::fread(a, 1, n, f) != n) die("short file");
    std::fclose(f);
    if (bytes) *bytes = n;
    return a;
}
inline void save(const char* name, const void* a, size_t bytes) {
    char p[1000];
    std::snprintf(p, sizeof p, "%s/%s", dir.data(), name);
    FILE* f = std::fopen(p, "wb");
    if (!f || std::fwrite(a, 1, bytes, f) != bytes) die("cannot write");
    std::fclose(f);
}
}  // namespace sim
