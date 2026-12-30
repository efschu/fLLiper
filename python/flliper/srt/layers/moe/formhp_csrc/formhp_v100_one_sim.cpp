// SPDX-License-Identifier: Apache-2.0
// formhp_v100_one_sim.cpp - the V100's one-start expert pass on the host (qwen-v100-1223): the UNMODIFIED formhp_v100_one_kernels.cuh over the simulation of formhp_v100_grouped_sim.cpp (blocks of
// std::threads, rounding FP16, the mma as a warp exchange). formhp_v100o_sim runs the two halves one after the other, for the blocks asked for; formhp_v100o_sim_all runs every block of the small shape at
// once, from the ids to the output, with the counter they wait at.
#include "formhp_host_sim.h"
inline thread_local dim3 t_block;
#define blockIdx t_block  // a block's threads carry their own index here: several blocks at once
#include "formhp_v100_grouped_sim.cpp"

#include <atomic>
#include <chrono>

inline int __popcll(unsigned long long v) { return __builtin_popcountll(v); }
inline unsigned long long atomicOr(unsigned long long* p, unsigned long long v) { return __atomic_fetch_or(p, v, __ATOMIC_ACQ_REL); }
template <typename T>
inline T __ldcg(const T* p)
{
    return *p;
}

#include "formhp_v100_one_kernels.cuh"

namespace {
template <int H, int IQ, bool kInterleaved>
int run_one(const int32_t* ids, const float* topk_w, const int32_t* g2l, const uint16_t* h, const uint32_t* w13, const uint8_t* c13, const float* g13, const uint32_t* w2, const uint8_t* c2,
            const float* g2, half* inter, float* out, int tokens, const int* first_blocks, int n_first, const int* second_blocks, int n_second, int* packs_out)
{
    using namespace formhp_v100o;
    static Plan plan;
    static Work<H> work;
    gridDim = dim3{(unsigned) Shape<H, IQ>::kBlocks, 1, 1};
    for (int i = 0; i < n_first; ++i) {
        run_block(kThreads, [&] {
            blockIdx = dim3{(unsigned) first_blocks[i], 0, 0};
            const int packs = make_plan(plan, ids, g2l, tokens);
            if (threadIdx.x == 0) *packs_out = packs;
            first_half<H, IQ, kInterleaved>(plan, work, packs, h, w13, c13, g13, inter);
        });
    }
    for (int i = 0; i < n_second; ++i) {
        run_block(kThreads, [&] {
            blockIdx = dim3{(unsigned) second_blocks[i], 0, 0};
            const int packs = make_plan(plan, ids, g2l, tokens);
            second_half<H, IQ>(plan, work, packs, tokens, inter, w2, c2, g2, topk_w, out);
        });
    }
    return 0;
}
}  // namespace

extern "C" int formhp_v100o_sim(int geom, int interleaved, const void* ids, const void* topk_w, const void* g2l, const void* h, const void* w13, const void* c13, const void* g13, const void* w2,
                                const void* c2, const void* g2, void* inter, void* out, int tokens, const int* first_blocks, int n_first, const int* second_blocks, int n_second, int* packs)
{
#define ARGS                                                                                                                                                                            \
    (const int32_t*) ids, (const float*) topk_w, (const int32_t*) g2l, (const uint16_t*) h, (const uint32_t*) w13, (const uint8_t*) c13, (const float*) g13, (const uint32_t*) w2,       \
        (const uint8_t*) c2, (const float*) g2, (half*) inter, (float*) out, tokens, first_blocks, n_first, second_blocks, n_second, packs
    if (geom == 0) return interleaved ? run_one<128, 32, true>(ARGS) : run_one<128, 32, false>(ARGS);
    if (geom == 1) return interleaved ? run_one<2560, 160, true>(ARGS) : run_one<2560, 160, false>(ARGS);
#undef ARGS
    return -1;
}

// All blocks of the small shape at once, each with a memory of its own; block b starts late_ms[b] milliseconds after the others.
extern "C" int formhp_v100o_sim_all(int interleaved, const void* ids, const void* topk_w, const void* g2l, const void* h, const void* w13, const void* c13, const void* g13, const void* w2, const void* c2,
                                    const void* g2, void* inter, void* words, void* out, int tokens, const int* late_ms)
{
    using namespace formhp_v100o;
    constexpr int H = 128, IQ = 32, B = Shape<H, IQ>::kBlocks;
    gridDim = dim3{(unsigned) B, 1, 1};
    std::vector<std::thread> blocks;
    for (int b = 0; b < B; ++b)
        blocks.emplace_back([=] {
            std::unique_ptr<Plan> plan(new Plan);
            std::unique_ptr<Work<H>> work(new Work<H>);
            std::this_thread::sleep_for(std::chrono::milliseconds(late_ms[b]));
            run_block(kThreads, [&] {
                blockIdx = dim3{(unsigned) b, 0, 0};
#define ARGS                                                                                                                                                                            \
    *plan, *work, (const int32_t*) ids, (const float*) topk_w, (const int32_t*) g2l, (const uint16_t*) h, (const uint32_t*) w13, (const uint8_t*) c13, (const float*) g13,            \
        (const uint32_t*) w2, (const uint8_t*) c2, (const float*) g2, (half*) inter, (int*) words, (float*) out, tokens
                if (interleaved) one_block<H, IQ, true>(ARGS);
                else one_block<H, IQ, false>(ARGS);
#undef ARGS
            });
        });
    for (auto& t : blocks) t.join();
    return 0;
}

// the plan alone, as one block makes it: place [tokens * 10], lookup [packs * 8], expert / count [packs]
extern "C" int formhp_v100o_sim_plan(const void* ids, const void* g2l, int tokens, short* place, short* lookup, short* expert, short* count)
{
    using namespace formhp_v100o;
    static Plan plan;
    int packs = 0;
    std::memset(&plan, 0x55, sizeof(plan));
    run_block(kThreads, [&] {
        blockIdx = dim3{0, 0, 0};
        const int n = make_plan(plan, (const int32_t*) ids, (const int32_t*) g2l, tokens);
        if (threadIdx.x == 0) packs = n;
    });
    std::memcpy(place, plan.place, sizeof(short) * tokens * kRoutes);
    std::memcpy(lookup, plan.lookup, sizeof(short) * packs * kPack);
    std::memcpy(expert, plan.expert, sizeof(short) * packs);
    std::memcpy(count, plan.count, sizeof(short) * packs);
    return packs;
}
