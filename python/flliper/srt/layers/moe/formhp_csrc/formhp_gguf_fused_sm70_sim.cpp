// SPDX-License-Identifier: Apache-2.0
//
// formhp_gguf_fused_sm70_sim.cpp -- formhp_gguf_fused_sm70.cuh on the host, as it stands: the turns, the barriers and the warp's exchange are formhp_gguf_routed_sim.cpp's, the tensor cores' instruction is here (which lane brings
// which row and has which sums: PTX ISA, "Matrix Fragments for mma.m8n8k4"). It proves which value goes where, and nothing about the card's speed or its registers.
#include "formhp_gguf_routed_sim.cpp"

struct uint2 {
    uint32_t x, y;
};
struct uint4 {
    uint32_t x, y, z, w;
};
inline uint2 make_uint2(uint32_t x, uint32_t y) { return uint2{x, y}; }
inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return uint4{x, y, z, w}; }
inline float atomicAdd(float* p, float v) {
    const float was = *p;
    *p += v;
    return was;
}

namespace formhp_gguf_fused {
inline float half_of(uint32_t v) { return formhp_gguf::half_of((uint16_t) v); }
inline uint32_t halves(float lo, float hi) { return (uint32_t) formhp_gguf::to_half(lo) | (uint32_t) formhp_gguf::to_half(hi) << 16; }

inline uint32_t permuted(uint32_t lo, uint32_t hi, uint32_t by) {                                          // (PTX prmt: a set fourth bit takes the byte's sign)
    const uint64_t v = (uint64_t) hi << 32 | lo;
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t sel = by >> 4 * i & 15u, byte = (uint32_t) (v >> 8 * (sel & 7u)) & 0xffu;
        r |= (sel & 8u ? (byte & 0x80u ? 0xffu : 0u) : byte) << 8 * i;
    }
    return r;
}

struct Fragment {
    uint32_t a[2], b[2];
};
static Fragment g_fragment[8][32];
inline void mma884(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    const unsigned w = threadIdx.x >> 5, lane = threadIdx.x & 31u, quarter = lane >> 2 & 3u;
    g_fragment[w][lane] = Fragment{{a0, a1}, {b0, b1}};
    g_warp[w].wait();
    float add[8];
    for (unsigned i = 0; i < 8; ++i) {
        const unsigned row = (lane & 1u) | (i & 2u) | (lane >> 4) << 2, col = (i & 1u) | (lane & 2u) | (i & 4u);
        const Fragment &x = g_fragment[w][quarter * 4 + (row & 3u) + (row >> 2) * 16], &y = g_fragment[w][quarter * 4 + (col & 3u) + (col >> 2) * 16];
        add[i] = 0.0f;
        for (int k = 0; k < 4; ++k) add[i] += half_of(x.a[k >> 1] >> 16 * (k & 1) & 0xffffu) * half_of(y.b[k >> 1] >> 16 * (k & 1) & 0xffffu);
    }
    g_warp[w].wait();
    for (int i = 0; i < 8; ++i) c[i] += add[i];
}
}  // namespace formhp_gguf_fused

#include "formhp_gguf_fused_sm70.cuh"

namespace fu = formhp_gguf_fused;

static const fu::Args* g_fused;
static void (*g_of)(const fu::Args&);
template <int TY, bool DOWN>
static void of_fused(const fu::Args& a) { fu::fused<TY, DOWN>(a); }
// grid_of as it takes one kernel's arguments, or anybody's (where formhp_gguf_unpack.cuh is)
static void launch(void (*grid)(unsigned, unsigned, void (*)(formhp_gguf::Args), const formhp_gguf::Args&), unsigned x, unsigned y) {
    grid(x, y, [](formhp_gguf::Args) { g_of(*g_fused); }, formhp_gguf::Args{});
}
static void launch(void (*grid)(unsigned, unsigned, unsigned, void (*)(const void*), const void*), unsigned x, unsigned y) {
    grid(x, y, 1, [](const void*) { g_of(*g_fused); }, nullptr);
}

extern "C" int formhp_gguf_fused_abi(void) { return (int) sizeof(fu::Args); }
extern "C" int formhp_gguf_fused_rows(void) { return fu::kRows; }
extern "C" int formhp_gguf_fused_run(const fu::Args* p, void*) {
    if (!p || fu::refused(*p)) return -1;
    g_begin[0] = nullptr;
    g_end[0] = reinterpret_cast<const uint8_t*>(UINTPTR_MAX);    // (every read is let through)
    g_fused = p;
    g_of = p->second ? p->type == 16 ? of_fused<16, false> : of_fused<19, false> : p->type == 16 ? of_fused<16, true> : of_fused<19, true>;
    launch(&grid_of, fu::across(*p), (unsigned) p->tiles);
    return 0;
}
