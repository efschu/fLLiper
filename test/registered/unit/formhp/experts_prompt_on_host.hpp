// qwen-uebertrag-1223: the primitives of jit_kernel/csrc/moe/experts_prompt_w4a16.cuh for a thread block on the host (../layers/cuda_block_on_host.hpp: every thread a fiber), written from the PTX
// ISA's definition of each instruction. An asynchronous copy lands when its group is waited for, not before: a stage read too early shows.
#pragma once
#include <immintrin.h>
#include <ucontext.h>

#include <cstdint>
#include <cstddef>

// A block's threads change places some ten million times a test; glibc's swapcontext makes a system call each time. The same four names for the harness, without one (x86-64, System V).
struct quick_context {
  struct {
    void* ss_sp;
    size_t ss_size;
  } uc_stack;
  quick_context* uc_link;
  void* sp;
  void (*fn)();
};
extern "C" void quick_swap_stacks(void** from, void* to);
asm(R"(
.text
.globl quick_swap_stacks
.type quick_swap_stacks,@function
quick_swap_stacks:
  pushq %rbp
  pushq %rbx
  pushq %r12
  pushq %r13
  pushq %r14
  pushq %r15
  movq %rsp,(%rdi)
  movq %rsi,%rsp
  popq %r15
  popq %r14
  popq %r13
  popq %r12
  popq %rbx
  popq %rbp
  ret
.size quick_swap_stacks,.-quick_swap_stacks
)");
inline quick_context* quick_entering = nullptr;
inline void quick_entry() {
  quick_context* me = quick_entering;
  me->fn();
  void* gone;
  quick_swap_stacks(&gone, me->uc_link->sp);
}
inline int quick_get(quick_context*) { return 0; }
inline void quick_make(quick_context* c, void (*fn)(), int) {
  c->fn = fn;
  void** top = reinterpret_cast<void**>(((reinterpret_cast<uintptr_t>(c->uc_stack.ss_sp) + c->uc_stack.ss_size) & ~uintptr_t{15}) - 16);
  *top = reinterpret_cast<void*>(&quick_entry);          // popped by the first ``ret``: the stack is then as a call leaves it
  c->sp = top - 6;
}
inline int quick_swap(quick_context* from, quick_context* to) {
  quick_entering = to;
  quick_swap_stacks(&from->sp, to->sp);
  return 0;
}
#define ucontext_t quick_context
#define getcontext quick_get
#define makecontext quick_make
#define swapcontext quick_swap
#include "../layers/cuda_block_on_host.hpp"
#undef ucontext_t
#undef getcontext
#undef makecontext
#undef swapcontext

struct int4 {
  int x, y, z, w;
};
struct Group {
  struct Copy {
    unsigned to;
    unsigned char bytes[16];
  };
  std::vector<Copy> copies;
};
struct Pending {
  std::vector<Group> groups;                             // the last one is open
};
inline std::map<int, Pending> g_pending;                // thread -> its groups
inline std::map<int, host_block::Barrier> g_half;       // half warp -> its barrier
inline uint32_t g_shfl[64][32];
inline long g_copies = 0, g_products16 = 0;
inline void fresh_block() {
  g_pending.clear();
  g_half.clear();
}
inline float expf(float x) { return std::exp(x); }
inline uint32_t __float_as_uint(float f) { return host_block::f_bits(f); }
inline int atomicAdd(int* p, int v) { const int o = *p; *p += v; return o; }
inline uint32_t atomicMax(uint32_t* p, uint32_t v) { const uint32_t o = *p; *p = o > v ? o : v; return o; }

inline double f16(uint32_t h) { return (double) _cvtsh_ss((unsigned short) h); }
inline uint32_t to_f16(double x) { return (uint32_t) (unsigned short) _cvtss_sh((float) x, 0); }  // to nearest, ties to even; past 65 520 infinity

inline void cp16(void* to, const void* from) {
  if (saddr(to) % 16 || reinterpret_cast<uintptr_t>(from) % 16) host_block::die("a copy off the 16-byte grid");
  auto& p = g_pending[host_block::B->now];
  if (p.groups.empty()) p.groups.emplace_back();
  Group::Copy c;
  c.to = saddr(to);
  host_block::shared_at(c.to, 16);
  std::memcpy(c.bytes, from, 16);
  p.groups.back().copies.push_back(c);
  ++g_copies;
}
inline void cp_commit() {
  auto& p = g_pending[host_block::B->now];
  if (p.groups.empty()) p.groups.emplace_back();
  p.groups.emplace_back();                               // a new open group behind the committed ones
}
template <int N>
void cp_wait() {
  auto& p = g_pending[host_block::B->now];
  while ((int) p.groups.size() - 1 > N) {
    for (const auto& c : p.groups.front().copies) std::memcpy(host_block::shared_at(c.to, 16), c.bytes, 16);
    p.groups.erase(p.groups.begin());
  }
}
/// Lanes (g, t): of a the rows g (a0, a2) and g + 8 (a1, a3), K 2 t, + 1 (a0, a1) and 2 t + 8, + 9 (a2, a3); of b the column g, K 2 t, + 1 (b0) and + 8 (b1); of c rows g (c0) and g + 8 (c1),
/// columns 2 t, + 1. The manual leaves the order and the rounding of the sum open: here every product is added and rounded to FP16 by itself, the worst case.
inline void mma_acc16(uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  auto& w = host_block::my_warp();
  const int lane = host_block::B->now % 32, g = lane / 4, t = lane % 4;
  const uint32_t give[6] = {a[0], a[1], a[2], a[3], b0, b1};
  std::memcpy(w.in[lane], give, sizeof give);
  __syncwarp();
  uint32_t out[2] = {0, 0};
  for (int half = 0; half < 2; ++half)
    for (int side = 0; side < 2; ++side) {
      double sum = f16(c[half] >> (16 * side));
      for (int k = 0; k < 16; ++k) {
        const int from = (k % 8) / 2, part = k / 8, at = k % 2;
        const uint32_t x = w.in[4 * g + from][2 * part + half] >> (16 * at), y = w.in[4 * (2 * t + side) + from][4 + part] >> (16 * at);
        sum = f16(to_f16(sum + f16(x & 0xFFFFu) * f16(y & 0xFFFFu)));
      }
      out[half] |= to_f16(sum) << (16 * side);
    }
  __syncwarp();
  c[0] = out[0], c[1] = out[1];
  if (lane == 0) ++g_products16;
}
inline uint32_t mul_f16x2(uint32_t a, uint32_t b) {
  return to_f16(f16(a & 0xFFFFu) * f16(b & 0xFFFFu)) | to_f16(f16(a >> 16) * f16(b >> 16)) << 16;
}
namespace pfx_host {
inline float f16_f32(uint32_t h) { return (float) f16(h & 0xFFFFu); }
}
inline uint32_t f32x2_f16x2(float lo, float hi) { return to_f16(lo) | to_f16(hi) << 16; }
inline uint32_t shfl_xor(uint32_t mask, uint32_t v, int o) {
  const int th = host_block::B->now, warp = th / 32, lane = th % 32, half = mask == 0xffffffffu ? 0 : lane / 16;
  const int n = mask == 0xffffffffu ? 32 : 16;
  if (n == 16 && mask != (half ? 0xffff0000u : 0xffffu)) host_block::die("a shuffle whose mask does not hold the lane");
  auto& b = g_half[2 * warp + (n == 32 ? 1000 : half)];
  g_shfl[warp][lane] = v;
  host_block::pass(b, n, "a shuffle");
  const uint32_t r = g_shfl[warp][lane ^ o];
  host_block::pass(b, n, "a shuffle");
  return r;
}
inline int shfl_up(int v, int o) {
  const int th = host_block::B->now, warp = th / 32, lane = th % 32;
  g_shfl[warp][lane] = (uint32_t) v;
  __syncwarp();
  const int r = lane >= o ? (int) g_shfl[warp][lane - o] : v;
  __syncwarp();
  return r;
}
