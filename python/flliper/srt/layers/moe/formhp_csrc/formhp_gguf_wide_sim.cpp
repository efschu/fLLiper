// SPDX-License-Identifier: Apache-2.0
// formhp_gguf_wide.cuh on the host, by the simulation of the launches it stands on (formhp_gguf_routed_sim.cpp, which this includes): the same widths, the same count of reads outside the fields.
#include "formhp_gguf_routed_sim.cpp"

static int g_crooked = 0;                                        // aligned loads from an address that is none
namespace formhp_gguf {
inline void eight_words(const void* p, int (&v)[8]) {
    g_crooked += ((uintptr_t) p & 31u) != 0u;
    std::memcpy(v, p, 32);
}
}  // namespace formhp_gguf
#include "formhp_gguf_wide.cuh"

extern "C" int formhp_gguf_wide_abi(void) { return (int) sizeof(Args); }
extern "C" long long formhp_gguf_wide_work(int T, int K, int H, int I) { return (long long) work_of(T, K, H, I).end; }

// the .cu's launches at 1024 x 256; the number of reads outside the fields and of crooked loads, or -1
extern "C" int formhp_gguf_wide_run(const Args* p, int way, void*) {
    const Args a = *p;
    if (a.T < 1 || a.T * a.K > kLanes || a.H != 1024 || a.I != 256 || (a.t1 != 16 && a.t1 != 19) || (a.t2 != 16 && a.t2 != 19) || way < 1 || way > 2) return -1;
    const unsigned n = (unsigned) (a.T * a.K), groups = a.groups > 0 && (unsigned) a.groups < n ? (unsigned) a.groups : n;
    g_begin[0] = a.gu;
    g_end[0] = a.gu + (a.slots - 1) * a.gu_step + 2 * a.I * (a.H / 256 * (a.t1 == 16 ? 66 : 50));
    g_begin[1] = a.down;
    g_end[1] = a.down + (a.slots - 1) * a.down_step + a.H * (a.I / 256 * (a.t2 == 16 ? 66 : 50));
    g_outside = g_crooked = 0;
    const auto blocks = [](int values, int each) { return (unsigned) ((values + each - 1) / each); };
    grid_of(1 + blocks(a.T * a.H, kThreads), 1, 1, of_round<wide::prep>, &a);
    if (way == 1) grid_of(blocks(2 * a.I, wide::kGuRows), groups, 1, a.t1 == 16 ? of_round<wide::gate_up<16, 32, 4, 2>> : of_round<wide::gate_up<19, 32, 4, 2>>, &a);
    else grid_of(blocks(2 * a.I, wide::kGuRows), groups, 1, a.t1 == 16 ? of_round<wide::gate_up<16, 32, 2, 3>> : of_round<wide::gate_up<19, 32, 2, 3>>, &a);
    grid_of(blocks((int) n * a.I, kThreads), 1, 1, of_round<wide::act>, &a);
    grid_of(blocks(a.H, wide::kDownRows), groups, 1, a.t2 == 16 ? of_round<wide::down<16, 8>> : of_round<wide::down<19, 8>>, &a);
    grid_of(blocks(a.T * a.H, kThreads), 1, 1, of_round<total>, &a);
    return g_outside + g_crooked;
}
