// v100-1223: a grid whose blocks WAIT FOR EACH OTHER, on cuda_block_sim.hpp (pd-v100). There a block runs to its end before the next one begins; here every block is a process of its own, several at once,
// and what the card's memory is to them lies in pages they share (sim::shared). ``resident``: how many the card has room for; the next one starts when one is through. The dice hold a block up now and
// then at an atomic (sim::stroll) or at a look at a counter (sim::poll), so they come in every order.
// It finds: a block that waits for one that is not on the card, a counter that is counted twice or not at all, an item two blocks take, a result read before it is there. It cannot find a missing fence:
// a CPU shows its stores in order.
#pragma once
#include "cuda_block_sim.hpp"

#include <sys/wait.h>
#include <time.h>

#include <random>

namespace sim {

inline std::mt19937 dice;
inline bool together = false;
inline const double patience = std::getenv("SIM_PATIENCE") ? std::atof(std::getenv("SIM_PATIENCE")) : 30.0;  // seconds a block looks at one counter

inline void* shared(size_t bytes) {                                          // sim::guarded, for a grid's processes
    const size_t pg = 4096, use = (bytes + pg - 1) / pg * pg;
    auto* p = (unsigned char*) mmap(nullptr, use + 2 * pg, PROT_NONE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED || mprotect(p + pg, use, PROT_READ | PROT_WRITE)) die("no memory");
    return p + pg + (use - bytes) / 16 * 16;
}
inline double clock_s() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double) t.tv_sec + 1e-9 * (double) t.tv_nsec;
}
inline double looking_since = 0.0;
inline void let_others() {                                                    // the block's other warps go on while this thread stands in a loop, as they do on a card
    const int n = (int) fibers.size(), from = cur;
    for (int i = 1; i < n; ++i) {
        const Fiber& f = fibers[(size_t) ((from + i) % n)];
        if (f.done || (f.on != nullptr && f.on->gen == f.gen)) continue;
        cur = (from + i) % n;
        swapcontext(&fibers[(size_t) from].ctx, &fibers[(size_t) cur].ctx);
        return;
    }
}
inline void poll() {                                                          // a look at a word another block writes
    let_others();
    if (!together) {                                                          // a block after the other: what it waits for has to be there
        static long looks = 0;
        if (++looks > 1000000) die("DEADLOCK: a block waits for one that has not run");
        return;
    }
    if (looking_since == 0.0) looking_since = clock_s();
    if (clock_s() - looking_since > patience) die("DEADLOCK: every block on the card waits for another one");
    usleep(dice() % 8 ? 20 : 400);
}
inline void stroll(unsigned odds) {                                           // an atomic: one time in ``odds`` the others go first
    looking_since = 0.0;
    if (together && dice() % odds == 0) usleep(dice() % 2000);
}
inline std::function<void()> beside;                                          // what another stream does while the grid runs: a process of its own, once
inline std::function<void()> before;                                          // in every block's process, ahead of the block (a test poisons its static shared memory)
template <class F> void launch_together(const char* name, dim3 g, int threads, size_t bytes, int resident, unsigned seed, F fn) {
    what = name; grid = g; together = true;
    std::fflush(nullptr);
    const int n = g.x * g.y * g.z;
    int on_card = 0, worst = 0;
    const auto one_is_through = [&] {
        int status = 0;
        if (::waitpid(-1, &status, 0) < 0) die("no block to wait for");
        --on_card;
        const int code = WIFEXITED(status) ? WEXITSTATUS(status) : 5;
        if (code > worst) worst = code;
    };
    if (beside) {
        const pid_t other = fork();
        if (other < 0) die("no process for the other stream");
        if (other == 0) { dice.seed(seed * 1009u + 999983u); beside(); _exit(0); }
        ++on_card; ++resident;
    }
    for (int i = 0; i < n; ++i) {
        if (on_card == resident) one_is_through();
        const pid_t child = fork();
        if (child < 0) die("no process for a block");
        if (child == 0) {
            dice.seed(seed * 1009u + (unsigned) i);
            block = {i % g.x, i / g.x % g.y, i / g.x / g.y};
            if (before) before();
            run_block(threads, bytes ? bytes : 16, fn);
            _exit(0);
        }
        ++on_card;
    }
    while (on_card > 0) one_is_through();
    together = false;
    if (worst) _exit(worst);                                                  // the block has said why
}

}  // namespace sim
