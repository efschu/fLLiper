// bf16_picked_sim <directory> <ct> <rt> <kw> <xs> -- csrc/gemm/bf16_rows_picked.cuh on the CPU (cuda_block_sim.hpp): the listed rows of a weight, and the others for the rows that ask. Counts the weight's bytes.
#include "cuda_block_sim.hpp"

template <class T> inline T __ldg(const T* p) { return *p; }
#define FLLIPER_KERNEL_CPU_SIM 1
static long weight_loads = 0;
static const uint8_t *w_lo = nullptr, *w_hi = nullptr;
namespace bf16picked {
inline void ld256(uint32_t* v, const uint8_t* p) {
    if ((uintptr_t) p % 32) sim::die("a 256-bit load off its alignment");
    if (p >= w_lo && p < w_hi) ++weight_loads;
    std::memcpy(v, p, 32);
}
inline void mma_bf16_k16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) { const uint32_t a[4] = {a0, a1, a2, a3}; sim::mma<true>(c, a, b0, b1); }
inline uint16_t bf16_rn(float v) {
    uint32_t u; std::memcpy(&u, &v, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fff;
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
}  // namespace bf16picked
#include "bf16_rows_picked.cuh"

int main(int argc, char** argv) {
    if (argc != 6) return 2;
    sim::init();
    sim::dir = argv[1];
    const auto* m = (const int64_t*) sim::load("meta");                       // rows, K, listed rows, all rows, stride of the weight, stride of y
    const int rows = (int) m[0], k = (int) m[1], listed = (int) m[2], all = (int) m[3];
    size_t wb = 0;
    const auto* w = (const uint8_t*) sim::load("w", &wb);
    w_lo = w; w_hi = w + wb;
    const auto* x = (const uint8_t*) sim::load("x");
    const auto* order = (const int32_t*) sim::load("order");
    const auto* whole = (const uint8_t*) sim::load("whole");
    auto* y = (uint16_t*) sim::guarded((size_t) rows * m[5] * 2);
    std::memset(y, 0xff, (size_t) rows * m[5] * 2);                           // NaN: what nobody writes shows
    const int v[4] = {std::atoi(argv[2]), std::atoi(argv[3]), std::atoi(argv[4]), std::atoi(argv[5])};
    bool ran = false;
    const auto go = [&](auto ct, auto rt, auto kw, auto xs) {
        constexpr int CT = ct, RT = rt, KW = kw, XS = xs;
        if (v[0] != CT || v[1] != RT || v[2] != KW || v[3] != XS) return;
        ran = true;
        sim::launch("picked", {listed / (16 * RT), (rows + 8 * CT - 1) / (8 * CT), 1}, 32 * RT * KW, 0, [&] {
            bf16picked::picked_kernel<CT, RT, KW, XS>(w, x, y, order, whole, rows, k / 128, listed / (16 * RT), all / (16 * RT), (int64_t) k * 2, m[5], m[4] * 2);
        });
    };
#define V(a, b, c, d) go(std::integral_constant<int, a>{}, std::integral_constant<int, b>{}, std::integral_constant<int, c>{}, std::integral_constant<int, d>{});
    V(1, 1, 20, 16) V(1, 1, 10, 16) V(1, 2, 10, 16) V(1, 4, 5, 16) V(2, 1, 20, 16) V(2, 1, 10, 16) V(2, 2, 5, 16) V(4, 1, 20, 8) V(4, 2, 5, 8) V(4, 2, 10, 8) V(8, 4, 2, 8) V(8, 2, 4, 8) V(8, 2, 5, 8)
    if (!ran) return 3;
    sim::save("y", y, (size_t) rows * m[5] * 2);
    std::printf("%ld\n", weight_loads * 32);
    return 0;
}
