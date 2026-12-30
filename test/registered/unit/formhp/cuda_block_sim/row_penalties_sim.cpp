// row_penalties_sim <directory> -- csrc/sampling/row_penalties.cuh on the CPU (cuda_block_sim.hpp): the penalties of a window's rows, then the count behind its accept. Every array lies in front of a guard page.
#include "cuda_block_sim.hpp"

#define FLLIPER_KERNEL_CPU_SIM 1
inline int atomicAdd(int* p, int v) { const int o = *p; *p += v; return o; }
#include "row_penalties.cuh"

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    sim::init();
    sim::dir = argv[1];
    using namespace device::rowpen;
    const auto* m = (const int64_t*) sim::load("meta");   // requests, rows, vocabulary, stride, bf16, stop tokens a seat, 64-bit window; drafts so far (-1: no drafter), its columns, its stride
    const int n = (int) m[0], rows = (int) m[1], v = (int) m[2];
    size_t lb = 0, cb = 0, eb = 0;
    void* logits = sim::load("logits", &lb);
    auto* counts = (int32_t*) sim::load("counts", &cb);
    auto* lens = (int32_t*) sim::load("lens", &eb);
    const auto* seats = (const int64_t*) sim::load("seats");
    const Tables t{counts, lens, (const float*) sim::load("frequency"), (const float*) sim::load("presence"), (const float*) sim::load("repetition"), (const int32_t*) sim::load("least"),
                   (const int64_t*) sim::load("stops"), (const float*) sim::load("bias"), (const int32_t*) sim::load("biased"), (int32_t) m[5], v};
    const ApplyArgs a{logits, m[3], sim::load("window"), seats, t, rows, m[6] != 0};
    const int per = m[4] ? 8 : 4;
    const dim3 grid{(v + kThreads * per - 1) / (kThreads * per), n, 1};
    if (m[4]) sim::launch("apply bf16", grid, kThreads, 0, [&] { row_penalties_kernel<__nv_bfloat16>(a); });
    else sim::launch("apply fp32", grid, kThreads, 0, [&] { row_penalties_kernel<float>(a); });
    sim::save("logits_out", logits, lb);
    if (m[7] >= 0) {   // a drafter's rows: m[7] drafts so far, m[8] columns (`ids`: the token of each, 32 or 64 bit), on the counts as they came in
        size_t db = 0;
        void* own = sim::load("draft_logits", &db);
        const DraftArgs d{own, m[9], m[8] == v ? nullptr : sim::load("ids"), m[7] ? (const int64_t*) sim::load("drafts") : nullptr, seats, t, (int32_t) m[8], (int32_t) m[7], m[6] != 0};
        const dim3 g{((int) m[8] + kThreads * kDraftSpan - 1) / (kThreads * kDraftSpan), n, 1};
        if (m[4]) sim::launch("draft bf16", g, kThreads, 0, [&] { draft_penalties_kernel<__nv_bfloat16>(d); });
        else sim::launch("draft fp32", g, kThreads, 0, [&] { draft_penalties_kernel<float>(d); });
        sim::save("draft_out", own, db);
    }
    const CommitArgs c{sim::load("tokens"), (const int32_t*) sim::load("taken"), seats, counts, lens, n, rows, v, m[6] != 0};
    sim::launch("commit", {(n * rows + kThreads - 1) / kThreads, 1, 1}, kThreads, 0, [&] { row_penalties_commit_kernel(c); });
    sim::save("counts_out", counts, cb);
    sim::save("lens_out", lens, eb);
    return 0;
}
