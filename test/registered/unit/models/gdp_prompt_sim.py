# SPDX-License-Identifier: Apache-2.0
"""v100-1225: the prompt kernels of the gated DeltaProduct (jit_kernel/csrc/mamba/gdp_prompt_basalt.cuh) on the host, from their own text.

A block's threads are fibers of ONE host thread, resumed in turn: a barrier or a shuffle lets the others run until it is complete. The five kernels compile as they stand; what a host does not
have is given a meaning here (the thread index, the barriers of a block and of a warp, the warp's shuffles, bf16) and the scan's inline assembly -- its mbarriers and bulk copies -- is replaced
by the same rules in C++ (PTX ISA, mbarrier: a phase is complete when every expected arrival and every expected byte is there; try_wait.parity is true for the phase before the current one).
It shows the arithmetic and the order of the steps, not the memory ordering of a card. No card, no CUDA."""
from __future__ import annotations

import ctypes
import os
import platform
import re
import shutil
import subprocess

import flliper

SOURCE = os.path.join(os.path.dirname(flliper.__file__), "jit_kernel", "csrc", "mamba", "gdp_prompt_basalt.cuh")

HEAD = r'''
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <vector>
using std::min;
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __restrict__ __restrict
#define __launch_bounds__(...)
#define __shared__ static
#define __align__(n) alignas(n)
struct Dim { unsigned x = 0, y = 0, z = 0; };
static Dim threadIdx, blockIdx, blockDim;
struct float4 { float x, y, z, w; };
inline float4 make_float4(float a, float b, float c, float d) { return float4{a, b, c, d}; }
struct __nv_bfloat16 { uint16_t v; };
inline float __bfloat162float(__nv_bfloat16 h) { const uint32_t u = (uint32_t) h.v << 16; float f; std::memcpy(&f, &u, 4); return f; }
inline __nv_bfloat16 __float2bfloat16(float f)
{
    uint32_t u; std::memcpy(&u, &f, 4);
    if (f != f) return __nv_bfloat16{0x7fc0};
    return __nv_bfloat16{(uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16)};
}

// ---- a block: its threads as fibers, resumed in turn (x86-64: the registers a call keeps, then the other stack; ucontext asks the kernel twice a switch, and a pass makes millions)
extern "C" void gdp_sim_switch(void** from, void* to);
asm(R"(
.text
.type gdp_sim_switch, @function
.globl gdp_sim_switch
gdp_sim_switch:
    pushq %rbp
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    movq %rsp, (%rdi)
    movq %rsi, %rsp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbx
    popq %rbp
    ret
.size gdp_sim_switch, .-gdp_sim_switch
)");
struct Fiber { void* at; std::vector<char> stack; bool done; };
static std::vector<Fiber> fibers;
static void* rounds;
static int now;
static std::function<void()> body;
static void others() { gdp_sim_switch(&fibers[now].at, rounds); }
static void entry() { body(); fibers[now].done = true; others(); }
struct Bar {
    unsigned n = 1, here = 0, gen = 0;
    void wait() { const unsigned g = gen; if (++here == n) { here = 0; ++gen; } else while (g == gen) others(); }
};
static Bar block_bar, warp_bar[16];
static float lanes[16][32];
inline void __syncthreads() { block_bar.wait(); }
inline void __syncwarp() { warp_bar[threadIdx.x >> 5].wait(); }
inline float __shfl_sync(unsigned, float v, int src)
{
    const unsigned w = threadIdx.x >> 5;
    lanes[w][threadIdx.x & 31] = v;
    __syncwarp();
    const float got = lanes[w][src & 31];
    __syncwarp();
    return got;
}
inline float __shfl_xor_sync(unsigned m, float v, int o) { return __shfl_sync(m, v, (int) (threadIdx.x & 31) ^ o); }
static void run_block(int n, std::function<void()> f)
{
    body = std::move(f);
    if ((int) fibers.size() < n) fibers.resize(n);
    block_bar = Bar(); block_bar.n = (unsigned) n;
    for (Bar& b : warp_bar) { b = Bar(); b.n = 32; }
    for (int i = 0; i < n; ++i) {
        Fiber& t = fibers[i];
        t.stack.resize(1 << 16); t.done = false;
        void** top = reinterpret_cast<void**>((reinterpret_cast<uintptr_t>(t.stack.data()) + t.stack.size()) & ~(uintptr_t) 15);
        top[-1] = nullptr; top[-2] = reinterpret_cast<void*>(entry);      // (entered as by a call: the stack pointer 8 off a multiple of 16)
        for (int j = 3; j <= 8; ++j) top[-j] = nullptr;
        t.at = top - 8;
    }
    blockDim.x = (unsigned) n;
    for (int left = n; left;)
        for (int i = 0; i < n; ++i)
            if (!fibers[i].done) {
                now = i; threadIdx.x = (unsigned) i;
                gdp_sim_switch(&rounds, fibers[i].at);
                left -= fibers[i].done;
            }
}

// ---- the scan's mbarriers and bulk copies
struct MBar { int n, left; long bytes; unsigned phase; };
static MBar mbars[64];
static MBar& mbar(uint64_t* b) { return mbars[((uintptr_t) b >> 3) & 63]; }
static void complete(MBar& m) { if (m.left == 0 && m.bytes == 0) { m.left = m.n; ++m.phase; } }
static uint32_t su32(const void* p) { return (uint32_t) (uintptr_t) p; }
static void mbar_init(uint64_t* b, int n) { mbar(b) = MBar{n, n, 0, 0}; }
static void mbar_expect(uint64_t* b, uint32_t bytes) { MBar& m = mbar(b); --m.left; m.bytes += bytes; complete(m); }
static void mbar_arrive(uint64_t* b) { MBar& m = mbar(b); --m.left; complete(m); }
static void mbar_wait(uint64_t* b, uint32_t parity) { while ((mbar(b).phase & 1u) == parity) others(); }
static void bulk_copy(void* dst, const void* src, uint32_t bytes, uint64_t* b)
{
    std::memcpy(dst, src, bytes);
    MBar& m = mbar(b); m.bytes -= bytes; complete(m);
}
alignas(16) static float block_mem[1 << 16];
'''

TAIL = r'''
namespace bm = basalt::models::mistral5;
extern "C" {
void sim_conv_prep(const uint16_t* proj, long ld, const float* w, const float* state, int cols, float* out, float* ab, long ld_ab, const float* a_log, const float* dt_bias, int heads, int n,
                   int rows, float lower)
{
    for (int y = 0; y < (rows + bm::kConvRows - 1) / bm::kConvRows; ++y)
        for (int x = 0; x < cols / bm::kGdpK + 1; ++x) {
            blockIdx.x = x; blockIdx.y = y;
            run_block(bm::kGdpK, [&] {
                bm::gdp_conv_prep_rows_bf16_kernel<4>(reinterpret_cast<const __nv_bfloat16*>(proj), ld, w, state, cols, out, nullptr, ab, ld_ab, a_log, dt_bias, heads, n, rows, lower);
            });
        }
}
void sim_prep(float* conv, float* ab, long ld_ab, const float* a_log, const float* dt_bias, int heads, int n, int rows, float lower)
{
    for (int r = 0; r < rows; ++r) {
        blockIdx.x = r; blockIdx.y = 0;
        run_block(bm::kPrepThreads, [&] { bm::gdp_prep_kernel(conv, ab, ld_ab, a_log, dt_bias, heads, n, lower); });
    }
}
void sim_gram(const float* conv, float* ab, long ld_ab, int heads, int rows)
{
    for (int r = 0; r < rows; ++r)
        for (int x = 0; x < (heads + 7) / 8; ++x) {
            blockIdx.x = x; blockIdx.y = r;
            run_block(256, [&] { bm::gdp_gram_kernel<3>(conv, ab, ld_ab, heads); });
        }
}
void sim_scan(const float* conv, const float* ab, long ld_ab, const float* s0, float* s1, float* out, int heads, int rows)
{
    for (int x = 0; x < heads * (bm::kGdpV / bm::kScanBlkRows); ++x) {
        blockIdx.x = x; blockIdx.y = 0;
        run_block((bm::kScanBlkWarps + 1) * 32, [&] { bm::gdp_scan_prompt_kernel<3>(conv, ab, ld_ab, s0, s1, rows, heads, out); });
    }
}
void sim_gate_norm(const float* x, const uint16_t* gate, long ld, const float* w, float eps, int heads, uint16_t* y, int rows)
{
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < (heads + 7) / 8; ++b) {
            blockIdx.x = b; blockIdx.y = r;
            run_block(256, [&] {
                bm::gdp_gate_norm_bf16_kernel(x, reinterpret_cast<const __nv_bfloat16*>(gate), ld, w, eps, heads, reinterpret_cast<__nv_bfloat16*>(y));
            });
        }
}
/// n decays as the kernels compute them, and as they were written before they knew a bound
void sim_decays(const float* x, float a_log, float dt_bias, float lower, float* now_, float* before, int n)
{
    using namespace bm;
    for (int i = 0; i < n; ++i) {
        now_[i] = gdp_decay(x[i], a_log, dt_bias, lower);
        before[i] = expf(-expf(a_log) * softplusf(x[i] + dt_bias));
    }
}
}
'''


def build(folder, change=()) -> ctypes.CDLL:
    """The kernels' library in ``folder``; ``change``: [(text, other text), ...] -- a fault planted into the source, each found exactly once."""
    text = open(SOURCE, encoding="utf-8").read()
    body = text[text.index("namespace basalt::kernels {"):text.index("// ======================================== OURS (flliper): the tvm-ffi launchers")]
    a, b = body.index("__device__ __forceinline__ uint32_t su32("), body.index("template <int N>\n__global__ void __launch_bounds__((kScanBlkWarps + 1) * 32) gdp_scan_prompt_kernel(")
    body = body[:a] + body[b:]                                                     # (its assembly: HEAD has the same functions)
    body, n = re.subn(r"extern __shared__ __align__\(16\) float stage\[\];", "float* const stage = block_mem;", body)
    assert n == 1 and "asm volatile(\"cp" not in body and "try_wait" not in body
    body = body.replace('asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");', "")
    for old, new in change:
        assert body.count(old) == 1, (body.count(old), old)
        body = body.replace(old, new)
    cxx = shutil.which("g++")
    if cxx is None or platform.machine() != "x86_64":
        import pytest

        pytest.skip("no g++ for x86-64")
    src, lib = os.path.join(str(folder), "gdp_sim.cpp"), os.path.join(str(folder), "gdp_sim.so")
    with open(src, "w", encoding="utf-8") as f:
        f.write(HEAD + body + TAIL)
    # (-ffp-contract=off: the operations as they are written; a card may join a product and a sum)
    subprocess.run([cxx, "-O2", "-std=c++17", "-shared", "-fPIC", "-ffp-contract=off", "-Wno-unknown-pragmas", "-o", lib, src], check=True)
    return ctypes.CDLL(lib)


class Module:
    """What ``gdp_prompt_basalt._jit_gdp_prompt_module()`` hands out, on the host: the launchers' names, order of arguments and shapes. ``calls``: (kernel, rows, the bound it was given)."""

    def __init__(self, lib):
        self.lib, self.calls = lib, []

    @staticmethod
    def _p(t):
        return ctypes.c_void_p(t.data_ptr())

    @staticmethod
    def _bound(lower):
        assert isinstance(lower, float) and lower < 0.0, lower                      # (what the launcher refuses)
        return ctypes.c_float(lower)

    def gdp_prompt_conv_prep(self, proj, w, state, out, ab, a_log, dt_bias, heads, n, lower):
        rows, cols = int(out.shape[0]), int(out.shape[1])
        assert proj.shape[0] == rows and proj.stride(1) == 1 and cols % 128 == 0 and tuple(state.shape) == (3, cols) and tuple(w.shape) == (cols, 4) and n == 3
        self.calls.append(("conv_prep", rows, lower))
        self.lib.sim_conv_prep(self._p(proj), ctypes.c_long(proj.stride(0)), self._p(w), self._p(state), cols, self._p(out), self._p(ab), ctypes.c_long(ab.shape[1]), self._p(a_log),
                               self._p(dt_bias), heads, n, rows, self._bound(lower))

    def gdp_prompt_prep(self, conv, ab, a_log, dt_bias, heads, n, lower):
        assert conv.is_contiguous() and ab.is_contiguous() and n == 3
        self.calls.append(("prep", int(conv.shape[0]), lower))
        self.lib.sim_prep(self._p(conv), self._p(ab), ctypes.c_long(ab.shape[1]), self._p(a_log), self._p(dt_bias), heads, n, int(conv.shape[0]), self._bound(lower))

    def gdp_prompt_gram(self, conv, ab, heads, n):
        assert conv.is_contiguous() and ab.is_contiguous() and n == 3
        self.calls.append(("gram", int(conv.shape[0]), None))
        self.lib.sim_gram(self._p(conv), self._p(ab), ctypes.c_long(ab.shape[1]), heads, int(conv.shape[0]))

    def gdp_prompt_scan(self, conv, ab, s0, s1, out, heads, n):
        assert all(t.is_contiguous() for t in (conv, ab, s0, s1, out)) and n == 3 and conv.data_ptr() % 16 == 0 and ab.data_ptr() % 16 == 0
        self.calls.append(("scan", int(conv.shape[0]), None))
        self.lib.sim_scan(self._p(conv), self._p(ab), ctypes.c_long(ab.shape[1]), self._p(s0), self._p(s1), self._p(out), heads, int(conv.shape[0]))

    def gdp_prompt_gate_norm(self, x, gate, w, eps, heads, y):
        assert x.is_contiguous() and gate.stride(1) == 1 and y.is_contiguous()
        self.calls.append(("gate_norm", int(x.shape[0]), None))
        self.lib.sim_gate_norm(self._p(x), self._p(gate), ctypes.c_long(gate.stride(0)), self._p(w), ctypes.c_float(eps), heads, self._p(y), int(x.shape[0]))
