// nemochonk-1223: a CUDA thread block on the host, for kernels that no card can run in a test. Every thread of the block is a fiber (ucontext) of ONE host thread; whatever waits -- barriers of
// the block or a warp, mbarriers, the warp's collective instructions -- yields until its condition holds, so a run is deterministic and a deadlock is found (nobody can go on: abort with the
// reason). The kernel's own text is compiled against this; only its asm primitives are replaced by the functions below, each written from the PTX ISA's definition of the instruction:
//   ldmatrix.m8n8.x4.b16, mma.m16n8k32 (.f32.e4m3.e2m1.f32.ue8m0, scale_vec::1X), mbarrier.{init, arrive, arrive.expect_tx, try_wait.parity}, cp.async.bulk (1D, and 2D through a tensor map
//   with the 128-byte swizzle), bar.sync with a thread count, the E4M3 / FP16 / BF16 conversions.
// What it cannot show: memory-ordering bugs between the asynchronous copies and their readers (a copy is complete when it is issued) and anything about speed.
#pragma once
#include <ucontext.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <vector>

#define __device__
#define __host__
#define __forceinline__ inline
#define __restrict__
#define __align__(n)
#define __shared__
#define __grid_constant__
#define __launch_bounds__(...)
#define __global__

struct Dim3 {
  unsigned x = 1, y = 1, z = 1;
};
struct uint2 {
  uint32_t x, y;
};
struct alignas(16) uint4 {
  uint32_t x, y, z, w;
};
inline uint4 make_uint4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { return {a, b, c, d}; }
struct alignas(64) CUtensorMap {
  unsigned long long w[16];
};
template <typename T>
T __ldg(const T* p) {
  if (reinterpret_cast<uintptr_t>(p) % alignof(T)) { std::fprintf(stderr, "misaligned load\n"); std::abort(); }
  return *p;
}
using std::max;
using std::min;

namespace host_block {
struct Fiber {
  ucontext_t ctx;
  std::vector<char> stack;
  bool done = false;
};
struct Barrier {                                          // a barrier of ``n`` threads that is used again and again
  int here = 0;
  uint64_t turn = 0;
};
struct Mbar {
  int n = 0, left = 0;
  int64_t tx = 0;
  uint64_t phase = 0;
};
struct Warp {
  Barrier b;
  uint32_t in[32][16];
  int at[32];
  int uses = 0;
};
struct Block {
  std::vector<Fiber> fibers;
  ucontext_t main;
  int now = 0;
  uint64_t steps = 0, progress = 0;
  std::vector<unsigned char> smem;
  Barrier all, consumers;
  std::map<unsigned, Mbar> mbars;
  std::vector<Warp> warps;
  long products = 0, loads = 0;
};
inline Block* B = nullptr;
inline Dim3 grid, block;
inline const char* waiting = "";

[[noreturn]] inline void die(const char* why) {
  std::fprintf(stderr, "block %u thread %d: %s (waiting: %s)\n", block.x, B ? B->now : -1, why, waiting);
  std::abort();
}
inline void yield() { swapcontext(&B->fibers[(size_t) B->now].ctx, &B->main); }
template <typename F>
void until(F&& ready, const char* what) {
  while (!ready()) {
    waiting = what;
    yield();
  }
  ++B->progress;
}
inline void pass(Barrier& b, int n, const char* what) {
  const uint64_t t = b.turn;
  if (++b.here == n) {
    b.here = 0;
    ++b.turn;
  }
  until([&] { return b.turn != t; }, what);
}
inline unsigned char* shared_at(unsigned a, size_t bytes) {
  if (a + bytes > B->smem.size()) die("shared memory out of bounds");
  return B->smem.data() + a;
}
inline Warp& my_warp() { return B->warps[(size_t) B->now / 32]; }

/// Runs ``body`` as every thread of every block of the grid, one block after the other.
inline void launch(unsigned blocks, int threads, size_t smem, const std::function<void()>& body) {
  grid.x = blocks;
  for (unsigned b = 0; b < blocks; ++b) {
    block.x = b;
    auto own = std::make_unique<Block>();
    B = own.get();
    B->smem.assign(smem + 64, 0xCD);
    B->warps.resize((size_t) (threads + 31) / 32);
    B->fibers.resize((size_t) threads);
    static const std::function<void()>* run;
    run = &body;
    for (auto& f : B->fibers) {
      f.stack.resize(256 << 10);
      getcontext(&f.ctx);
      f.ctx.uc_stack.ss_sp = f.stack.data();
      f.ctx.uc_stack.ss_size = f.stack.size();
      f.ctx.uc_link = &B->main;
      makecontext(&f.ctx, static_cast<void (*)()>([] {
                    (*run)();
                    B->fibers[(size_t) B->now].done = true;
                    ++B->progress;
                  }), 0);
    }
    size_t left = B->fibers.size();
    while (left) {
      const uint64_t before = B->progress;
      left = 0;
      for (size_t i = 0; i < B->fibers.size(); ++i) {
        if (B->fibers[i].done) continue;
        B->now = (int) i;
        swapcontext(&B->main, &B->fibers[i].ctx);
        left += !B->fibers[i].done;
      }
      if (left && B->progress == before) die("deadlock: no thread of the block can go on");
    }
    B = nullptr;
  }
}
struct ThreadIdx {
  struct X {
    operator unsigned() const { return (unsigned) B->now; }
  } x;
};
struct BlockIdx {
  struct X {
    operator unsigned() const { return block.x; }
  } x;
};
struct GridDim {
  struct X {
    operator unsigned() const { return grid.x; }
  } x;
};

// ---- numbers
inline float bits_f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline uint32_t f_bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline double e4m3(uint32_t c) {                          // no infinities; 0x7F / 0xFF: NaN
  const double s = c & 0x80u ? -1.0 : 1.0;
  const int e = (c >> 3) & 15, m = c & 7;
  if (e == 15 && m == 7) return std::numeric_limits<double>::quiet_NaN();
  return s * (e ? std::ldexp(1.0 + m / 8.0, e - 7) : std::ldexp(m / 8.0, -6));
}
inline double e2m1_mid(uint32_t c) {                      // the element in the middle four bits of its byte
  if (c & 0xC3u) die("an E2M1 operand with bits outside the middle of its byte");
  const int s = (c >> 5) & 1, e = (c >> 3) & 3, m = (c >> 2) & 1;
  const double v = e ? std::ldexp(1.0 + m / 2.0, e - 1) : m / 2.0;
  return s ? -v : v;
}
inline double ue8m0(uint32_t b) { return b == 255 ? std::numeric_limits<double>::quiet_NaN() : std::ldexp(1.0, (int) b - 127); }
inline uint32_t to_e4m3(float x) {                        // round to nearest even, saturating at 448
  if (std::isnan(x)) return 0x7Fu;
  const uint32_t s = std::signbit(x) ? 0x80u : 0u;
  double a = std::fabs((double) x);
  if (a >= 464.0 || std::isinf(x)) return s | 0x7Eu;
  int e = a > 0 ? std::ilogb(a) : -100;
  e = e < -6 ? -6 : e;
  const double q = std::ldexp(1.0, e - 3), n = std::nearbyint(a / q);  // the rounding mode is to nearest even
  const double r = n * q;
  if (r == 0) return s;
  int er = std::ilogb(r);
  if (er < -6) return s | (uint32_t) (r / std::ldexp(1.0, -9));
  const uint32_t m = (uint32_t) std::lround((r / std::ldexp(1.0, er) - 1.0) * 8.0), c = ((uint32_t) (er + 7) << 3) | m;
  return s | (c > 0x7Eu ? 0x7Eu : c);
}
inline uint32_t to_bf16(float x) {
  if (std::isnan(x)) return 0x7FFFu;
  uint32_t u = f_bits(x), r = u & 0xFFFFu;
  u >>= 16;
  if (r > 0x8000u || (r == 0x8000u && (u & 1u))) ++u;
  return u;
}
}  // namespace host_block

inline host_block::ThreadIdx threadIdx;
inline host_block::BlockIdx blockIdx;
inline host_block::GridDim gridDim;

inline float __uint_as_float(uint32_t u) { return host_block::bits_f(u); }
inline float __fdiv_rn(float a, float b) { return a / b; }
inline uint32_t __byte_perm(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r = 0;
  for (int i = 0; i < 4; ++i) {
    const uint32_t k = (s >> (4 * i)) & 7u;
    r |= (((k < 4 ? a : b) >> (8 * (k & 3u))) & 255u) << (8 * i);
  }
  return r;
}
inline void __syncthreads() { host_block::pass(host_block::B->all, (int) host_block::B->fibers.size(), "__syncthreads"); }
inline void __syncwarp() { host_block::pass(host_block::my_warp().b, 32, "__syncwarp"); }

// ---- the primitives the kernels write in asm
inline unsigned saddr(const void* p) {
  const auto* c = static_cast<const unsigned char*>(p);
  auto& s = host_block::B->smem;
  if (c < s.data() || c >= s.data() + s.size()) host_block::die("an address outside the shared memory");
  return (unsigned) (c - s.data());
}
inline host_block::Mbar& mbar_of(const uint64_t* b) { return host_block::B->mbars[saddr(b)]; }
inline void mbar_step(host_block::Mbar& m) {
  if (m.left == 0 && m.tx == 0) {
    m.left = m.n;
    ++m.phase;
    ++host_block::B->progress;
  }
}
inline void mbar_init(uint64_t* b, uint32_t n) { mbar_of(b) = {(int) n, (int) n, 0, 0}; }
inline void mbar_wait(uint64_t* b, uint32_t parity) {
  auto& m = mbar_of(b);
  host_block::until([&] { return (m.phase & 1u) != parity; }, "an mbarrier");
}
inline void mbar_arrive(uint64_t* b) {
  auto& m = mbar_of(b);
  if (--m.left < 0) host_block::die("more arrivals than an mbarrier expects");
  mbar_step(m);
}
inline void mbar_expect(uint64_t* b, uint32_t bytes) {
  auto& m = mbar_of(b);
  m.tx += bytes;
  mbar_arrive(b);
}
inline void mbar_bytes(uint64_t* b, int64_t bytes) {
  auto& m = mbar_of(b);
  m.tx -= bytes;
  if (m.tx < 0) host_block::die("more bytes than were announced");
  mbar_step(m);
}
/// A tensor map here: {base, rows, bytes a row, box rows}.
template <typename Map>
void tma_2d(void* dst, const Map* map, int c0, int c1, uint64_t* b) {
  const auto* base = reinterpret_cast<const unsigned char*>(map->w[0]);
  const int64_t rows = (int64_t) map->w[1], bytes = (int64_t) map->w[2], box = (int64_t) map->w[3];
  unsigned char* d = host_block::shared_at(saddr(dst), (size_t) box * 128);
  if (saddr(dst) % 128) host_block::die("a tensor copy to an address off the 128-byte grid");
  for (int64_t r = 0; r < box; ++r)
    for (int64_t k = 0; k < 128; ++k) {
      const int64_t row = c1 + r, col = c0 + k;
      d[r * 128 + (k ^ ((r & 7) << 4))] = row < rows && col < bytes ? base[row * bytes + col] : 0;
    }
  mbar_bytes(b, box * 128);
}
inline void bulk_1d(void* dst, const void* src, int bytes, uint64_t* b) {
  if (bytes % 16 || saddr(dst) % 16 || reinterpret_cast<uintptr_t>(src) % 16) host_block::die("a bulk copy off the 16-byte grid");
  std::memcpy(host_block::shared_at(saddr(dst), (size_t) bytes), src, (size_t) bytes);
  mbar_bytes(b, bytes);
}
inline void ldm_x4(uint32_t (&r)[4], unsigned a) {
  auto& w = host_block::my_warp();
  const int lane = host_block::B->now % 32;
  if (a % 16) host_block::die("ldmatrix off the 16-byte grid");
  std::memcpy(w.in[lane], host_block::shared_at(a, 16), 16);
  __syncwarp();
  uint32_t out[4];
  for (int m = 0; m < 4; ++m) out[m] = w.in[8 * m + lane / 4][lane % 4];  // matrix m, its row lane / 4, the two 16-bit elements 2 (lane % 4), + 1
  __syncwarp();
  std::memcpy(r, out, sizeof out);
  if (lane == 0) ++host_block::B->loads;
}
/// D = (A scale_A) (B scale_B) + C, 16 x 8 x 32. Fragments (PTX ISA, "Matrix fragments for mma.m16n8k32"): lane i holds of A the rows i / 4 (a0, a2) and i / 4 + 8 (a1, a3), K 4 (i % 4) .. + 3
/// (a0, a1) and 16 more (a2, a3); of B the column i / 4, the same K (b0) and 16 more (b1); of C / D the rows i / 4 and i / 4 + 8, columns 2 (i % 4), + 1. scale_vec::1X with thread id 0: the
/// scale of row g / g + 8 is the chosen byte of lane 4 g's / 4 g + 1's register, the scale of column g of lane 4 g's (as ml5_w8a16_f16gemm.cuh found and holds it on the card).
inline void mma_84(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb, int run, int col) {
  auto& w = host_block::my_warp();
  const int lane = host_block::B->now % 32, g = lane / 4, t = lane % 4;
  const uint32_t give[8] = {a[0], a[1], a[2], a[3], b0, b1, sa, sb};
  std::memcpy(w.in[lane], give, sizeof give);
  __syncwarp();
  auto byte = [](uint32_t v, int i) { return (v >> (8 * i)) & 255u; };
  float out[4];
  for (int half = 0; half < 2; ++half)
    for (int side = 0; side < 2; ++side) {
      const int column = 2 * t + side;
      const double fa = host_block::ue8m0(byte(w.in[4 * g + half][6], run)), fb = host_block::ue8m0(byte(w.in[4 * column][7], col));
      double sum = 0;
      for (int k = 0; k < 32; ++k) {
        const int part = k / 16, from = (k % 16) / 4, at = k % 4;
        sum += host_block::e4m3(byte(w.in[4 * g + from][2 * part + half], at)) * host_block::e2m1_mid(byte(w.in[4 * column + from][4 + part], at));
      }
      out[2 * half + side] = (float) (sum * fa * fb);
    }
  __syncwarp();
  for (int i = 0; i < 4; ++i) c[i] += out[i];
  if (lane == 0) ++host_block::B->products;
}
inline uint32_t f32x2_e4m3x2(float lo, float hi) { return host_block::to_e4m3(lo) | host_block::to_e4m3(hi) << 8; }
inline uint32_t e4m3x2_f16x2(uint32_t w) {                // kept as the two E4M3 codes: f16_f32 below reads them (every E4M3 value is an FP16 value)
  return (w & 255u) | ((w >> 8) & 255u) << 16;
}
inline float f16_f32(uint32_t h) { return (float) host_block::e4m3(h & 255u); }
inline uint32_t f32x2_bf16x2(float lo, float hi) { return host_block::to_bf16(lo) | host_block::to_bf16(hi) << 16; }
