# SPDX-License-Identifier: Apache-2.0
"""v100-1225: the radix top-k of the sparse attention's selection is exact however many scores share the first pass's bin of the k-th one (sgl-project/sglang#36807; the change is that project's PR 38144).

The first pass sorts by the upper 8 bits of the score in FP16: a bin is a quarter of a power of two wide. Of the bin the k-th score falls into, 4 096 entries have room; a prompt of more than 16 384 tokens
(four a block) can put more there, and what had no room was forgotten without a word. The kernel's own source runs here on the host, a block's threads as fibers. CPU only.

From 12 288 blocks on a row takes its candidates by a sample of its scores and one scan; the way of two scans is the shorter rows' and that of a row the sample did not serve."""
from __future__ import annotations

import ctypes
import logging
import os
import platform
import re
import shutil
import subprocess

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import flliper  # noqa: E402
from flliper.kernels.ops.elementwise import fast_topk as F  # noqa: E402
from flliper.srt.layers.attention.qsa import topk_room as R  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

ROOT = os.path.dirname(flliper.__file__)
SOURCE = os.path.join(ROOT, "jit_kernel", "csrc", "elementwise", "fast_topk.cuh")
K, THREADS = 512, 320                                                            # (the kernel starts 1 024 threads a row; the passes need at least 257)

HEAD = r'''
#include <cmath>
#include <csetjmp>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <functional>
#include <immintrin.h>
#include <sys/time.h>
#include <vector>
#define SGL_DEVICE inline
#define __grid_constant__
#define __restrict__ __restrict
#define __shared__ static
typedef unsigned short __half;
inline __half __float2half_rn(float x) { return _cvtss_sh(x, _MM_FROUND_TO_NEAREST_INT); }
inline uint16_t __half_as_ushort(__half h) { return h; }
inline uint32_t __float_as_uint(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
struct float4 { float x, y, z, w; };
inline int min(int a, int b) { return a < b ? a : b; }
inline int max(int a, int b) { return a > b ? a : b; }
inline uint32_t min(uint32_t a, uint32_t b) { return a < b ? a : b; }
inline uint32_t max(uint32_t a, uint32_t b) { return a > b ? a : b; }
inline int __clz(uint32_t v) { return v ? __builtin_clz(v) : 32; }

// The block's threads are fibers of one host thread, resumed in turn: a barrier lets the others run until all have come (x86-64: the registers a call keeps, then the other stack).
extern "C" void topk_sim_switch(void** from, void* to);
asm(R"(
.text
.type topk_sim_switch, @function
.globl topk_sim_switch
topk_sim_switch:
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
.size topk_sim_switch, .-topk_sim_switch
)");
struct Dim { unsigned x = 0; };
static Dim threadIdx, blockIdx;
struct Fiber { void* at; std::vector<char> stack; bool done; };
static std::vector<Fiber> fibers;
static void* rounds;
static int now;
static std::function<void()> body;
static void others() { topk_sim_switch(&fibers[now].at, rounds); }
static void entry() { body(); fibers[now].done = true; others(); }
struct Bar {
    unsigned n = 1, here = 0, gen = 0;
    void wait() { const unsigned g = gen; if (++here == n) { here = 0; ++gen; } else while (g == gen) others(); }
};
static Bar block_bar, warp_bar[32];
static uint32_t lanes[32][32];
inline void __syncthreads() { block_bar.wait(); }
template <typename F>
static uint32_t warp_reduce(uint32_t v, F f)
{
    const unsigned w = threadIdx.x >> 5;
    lanes[w][threadIdx.x & 31] = v;
    warp_bar[w].wait();
    uint32_t r = lanes[w][0];
    for (int i = 1; i < 32; ++i) r = f(r, lanes[w][i]);
    warp_bar[w].wait();
    return r;
}
inline uint32_t __reduce_min_sync(unsigned, uint32_t v) { return warp_reduce(v, [](uint32_t a, uint32_t b) { return min(a, b); }); }
inline uint32_t __reduce_max_sync(unsigned, uint32_t v) { return warp_reduce(v, [](uint32_t a, uint32_t b) { return max(a, b); }); }
template <typename T> inline T atomicAdd(T* p, T v) { const T old = *p; *p = old + v; return old; }
template <typename T> inline T atomicMin(T* p, T v) { const T old = *p; if (v < old) *p = v; return old; }
template <typename T> inline T atomicMax(T* p, T v) { const T old = *p; if (old < v) *p = v; return old; }
static void run_block(int n, std::function<void()> f)
{
    body = std::move(f);
    if ((int) fibers.size() < n) fibers.resize(n);
    block_bar = Bar(); block_bar.n = (unsigned) n;
    for (Bar& b : warp_bar) { b = Bar(); b.n = 32; }
    for (int i = 0; i < n; ++i) {
        Fiber& t = fibers[i];
        t.stack.resize(1 << 15); t.done = false;
        void** top = reinterpret_cast<void**>((reinterpret_cast<uintptr_t>(t.stack.data()) + t.stack.size()) & ~(uintptr_t) 15);
        top[-1] = nullptr; top[-2] = reinterpret_cast<void*>(entry);
        for (int j = 3; j <= 8; ++j) top[-j] = nullptr;
        t.at = top - 8;
    }
    for (int left = n; left;)
        for (int i = 0; i < n; ++i)
            if (!fibers[i].done) {
                now = i; threadIdx.x = (unsigned) i;
                topk_sim_switch(&rounds, fibers[i].at);
                left -= fibers[i].done;
            }
}
static long loads;                                      // scores read from the row, by the scans that read four at once
namespace device { template <bool> void PDLWaitPrimary() {} template <bool> void PDLTriggerSecondary() {} }
'''
TAIL = r'''
static sigjmp_buf home;
static void fell(int) { siglongjmp(home, 1); }
// -> 0; 1: the kernel read or wrote where nothing is, or did not end within 20 s of the processor's time
extern "C" int run(const float* score, long stride, const int* starts, const int* lengths, int* out, int rows, unsigned long long* seen, int sampled_from)
{
    const int all[] = {SIGSEGV, SIGBUS, SIGABRT, SIGFPE, SIGVTALRM};
    struct sigaction was[5], ours {};
    ours.sa_handler = fell; ours.sa_flags = SA_NODEFER;
    for (int i = 0; i < 5; ++i) sigaction(all[i], &ours, &was[i]);
    const itimerval soon {{0, 0}, {20, 0}}, never {};
    setitimer(ITIMER_VIRTUAL, &soon, nullptr);
    const int out_of_it = sigsetjmp(home, 1);
    if (!out_of_it)
        for (int b = 0; b < rows; ++b) {
            blockIdx.x = b;
            const fast_topk_detail::FastTopKParams p{score, starts, out, lengths, stride, seen, sampled_from};
            run_block(fast_topk_detail::kThreadsPerBlock, [&] { fast_topk_detail::fast_topk_kernel<512, false>(p); });
        }
    setitimer(ITIMER_VIRTUAL, &never, nullptr);
    for (int i = 0; i < 5; ++i) sigaction(all[i], &was[i], nullptr);
    return out_of_it;
}
extern "C" long scans(int length) { const long n = loads; loads = 0; return length ? (n + length / 8) / (length / 4) : n; }                  // (the ends beside a border are read one by one)
'''


def compiled(d, kernel="fast_topk_kernel<512, false>"):
    """The tree's kernel for the host, in folder ``d``: a library with ``run`` and ``scans``."""
    cxx = shutil.which("g++")
    if cxx is None or platform.machine() != "x86_64":
        pytest.skip("no g++ for x86-64")
    text = open(SOURCE, encoding="utf-8").read()
    body = text[text.index("namespace fast_topk_detail {"):text.index("}  // namespace fast_topk_detail")] + "}\n"
    for a, b in ((r"extern __shared__ int s_input_idx\[\]\[SMEM_INPUT_SIZE\];", "static int s_input_idx[2][SMEM_INPUT_SIZE];"), (r"kThreadsPerBlock = 1024;", f"kThreadsPerBlock = {THREADS};"),
                 (r"__global__ __launch_bounds__\([^)]*\) void", "void"), (r"const float4 v = ", "loads += 1; const float4 v = ")):
        body, n = re.subn(a, b, body)
        assert n == 1, a
    assert TAIL.count("fast_topk_kernel<512, false>") == 1
    (d / "k.cpp").write_text(HEAD + body + TAIL.replace("fast_topk_kernel<512, false>", kernel))
    subprocess.run([cxx, "-O2", "-std=c++17", "-shared", "-fPIC", "-pthread", "-mf16c", "-mlzcnt", "-o", str(d / "k.so"), str(d / "k.cpp")], check=True)
    lib = ctypes.CDLL(str(d / "k.so"))
    lib.scans.restype = ctypes.c_long
    return lib


@pytest.fixture(scope="module", params=["the kernel", "without the sample"])
def select(tmp_path_factory, request):
    """The kernel of the tree as a function: (scores ``[rows, n]``, lengths, first entries) -> places ``[rows, 512]``; once more with no row long enough for a sample, so that its way back is tried at
    every length, too."""
    lib = compiled(tmp_path_factory.mktemp("topk"))
    run, sampled_from = lib.run, F.SAMPLE_FROM if request.param == "the kernel" else 0

    def call(score, lengths=None, starts=None, seen=None, sampled=None):
        score = np.ascontiguousarray(score, np.float32)
        rows, n = score.shape
        starts = np.zeros(rows, np.int32) if starts is None else np.asarray(starts, np.int32)
        lengths = np.full(rows, n, np.int32) if lengths is None else np.asarray(lengths, np.int32)
        out = np.empty((rows, K), np.int32)
        p = lambda x: x.ctypes.data_as(ctypes.c_void_p)  # noqa: E731
        for r in range(rows):                                                    # a row at a time, with room around its places: what is written there belongs to nobody
            around = np.full(n + K + n, -7, np.int32)
            fell = run(p(score[r:]), ctypes.c_long(n), p(starts[r:]), p(lengths[r:]), p(around[n:]), ctypes.c_int(1), None if seen is None else p(seen), ctypes.c_int(sampled_from if sampled is None else sampled))
            assert not fell, f"row {r}: the kernel reads or writes where nothing is, or does not end"
            out[r] = around[n:n + K]
            assert (around[:n] == -7).all() and (around[n + K:] == -7).all(), f"row {r}: written beside its {K} places"
        return out

    call.scans, call.sample = lib.scans, request.param == "the kernel"
    return call


def exact(score, places, start=0, length=None):
    """512 different places of the row whose scores are the 512 largest (which of equal ones is open)."""
    row = np.asarray(score, np.float32)[start:start + (length or len(score))]
    assert len(set(places.tolist())) == K and places.min() >= 0 and places.max() < len(row)
    assert (np.sort(row[places])[::-1] == np.sort(row)[::-1][:K]).all()


def in_first_bin(row):
    """How many scores share the first pass's bin with the 512th one."""
    h = np.asarray(row, np.float32).astype(np.float16).view(np.uint16)
    b = np.where(h & 0x8000, ~h, h | 0x8000).astype(np.uint16) >> 8
    return int((b == b[np.argsort(-np.asarray(row, np.float64), kind="stable")[K - 1]]).sum())


def test_scores_close_to_one_another(select):
    rng = np.random.default_rng(0)
    score = (10.0 + 0.1 * rng.standard_normal((3, 30938))).astype(np.float32)
    assert min(in_first_bin(r) for r in score) > 4096
    a, b = select(score), select(score)
    for r in range(3):
        exact(score[r], a[r])
        assert (np.sort(score[r][a[r]]) == np.sort(score[r][b[r]])).all()


def test_the_largest_of_several_products(select):
    """What a selection scores by: the largest of several heads' products in FP32 -- around a common level, all of them negative, or with many equal ones."""
    rng = np.random.default_rng(1)
    q, k = rng.standard_normal((4, 128)).astype(np.float32), rng.standard_normal((40000, 128)).astype(np.float32)
    score = np.maximum.reduce([(k + 0.4 * v) @ v for v in q]) / np.sqrt(128.0)
    at = lambda row: row + max(np.arange(-8.0, 8.0, 0.5), key=lambda x: in_first_bin(row + x))  # noqa: E731 -- (the level at which most scores share the bin)
    score = np.stack([at(score), at(-np.abs(score) - 16.0), at(np.round(score * 32) / 32)]).astype(np.float32)
    assert min(in_first_bin(r) for r in score) > 4096
    out = select(score)
    for r in range(3):
        exact(score[r], out[r])


def test_wide_scores_go_as_before(select):
    score = np.random.default_rng(2).standard_normal((2, 9000)).astype(np.float32)
    assert max(in_first_bin(r) for r in score) <= 4096
    for r, places in enumerate(select(score)):
        exact(score[r], places)


@pytest.mark.parametrize("above", [0, 100, 511, 512, 513, 2000])
def test_the_cut_lies_on_a_border_of_a_later_pass(select, above):
    """``above`` scores a last bit higher than 9 000 equal ones, and some far away on either side: each of the later passes has to end the search or go on."""
    base = np.float32(3.3)
    row = np.full(9000 + above, base, np.float32)
    row[:above] = np.nextafter(base, np.float32(9.0))
    row = np.concatenate([row, np.full(300, -2.0, np.float32), np.full(7, 64.0, np.float32)])
    np.random.default_rng(3).shuffle(row)
    for step in (0, 9, 17, 25):                                                  # the higher ones differ in another byte
        other = row.copy()
        other[row > base] = np.where(row[row > base] > 60, 64.0, (np.array([base]).view(np.uint32) + (1 << step)).view(np.float32)[0] if step < 25 else 3.4)
        exact(other, select(other[None])[0])


def test_a_bin_of_the_first_pass_with_two_leading_bytes(select):
    """Just below 8.0 a score is 8.0 in FP16, and in its bin; the leading byte of its FP32 is another one. The first of the later passes has to tell them apart by all of the bin's scores."""
    row = np.full(9300, np.nextafter(np.float32(8.0), np.float32(0.0)), np.float32)
    row[:300] = np.float32(8.1)
    np.random.default_rng(6).shuffle(row)
    assert in_first_bin(row) == len(row)
    exact(row, select(row[None])[0])


def test_parts_of_a_row_and_short_rows(select):
    rng = np.random.default_rng(4)
    score = (5.0 + 0.01 * rng.standard_normal((3, 12000))).astype(np.float32)
    starts, lengths = [500, 11000, 0], [11000, 300, 512]
    score[0, :500] = score[0, 11500:] = 99.0                                      # (none of the row's)
    out = select(score, lengths, starts)
    exact(score[0], out[0], 500, 11000)
    assert out[1].tolist() == [*range(300)] + [-1] * (K - 300) and out[2].tolist() == [*range(512)]


# -- a long row takes its candidates by a sample and one scan ---------------------------------------------------------------------------------------------------------------------------------
def sampled(i, stride=64):
    """The place the kernel looks at in stride ``i``."""
    i = np.asarray(i, np.uint32)
    return (i * np.uint32(stride) + ((i * np.uint32(2654435769)) >> np.uint32(16)) % np.uint32(stride)).astype(np.int64)


def shapes(n, seed):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n).astype(np.float32)
    far = 10.0 + 0.1 * z
    far[7] = -3e30
    masked = np.where(rng.random(n) < 0.9, -np.inf, 10.0 + 0.01 * z).astype(np.float32)
    beat = 5.0 + 0.1 * z
    beat[::64] += 3.0                                                             # one score in 64 is a high one: more of them than a row has places for
    odd = 10.0 + 0.1 * z
    odd[rng.integers(0, n, 40)] = np.inf
    odd[rng.integers(0, n, 40)] = np.nan
    return {"wide": z, "close together": 10.0 + 0.1 * z, "closer": 10.0 + 1e-4 * z, "all negative": -np.abs(z) - 16.0, "about a border of the bins": 8.0 + 1e-3 * z, "one far away": far, "most of them masked": masked,
            "high ones at one beat": beat, "a slope": np.linspace(-4, 4, n), "a slope down": np.linspace(4, -4, n), "infinite ones and none": odd, "a heavy tail": np.exp(3.0 * z)}


@pytest.mark.parametrize("n,first", [(12288, 0), (12293, 1), (16391, 2), (30004, 3), (65539, 0)])
def test_every_kind_of_long_row(select, n, first):
    """``first``: the row begins beside a border of sixteen bytes, and does not end on one (the slopes have their best at the one end and at the other)."""
    head = (4 - first) % 4
    assert (n - head) % 4 == {12288: 0, 12293: 2, 16391: 1, 30004: 3, 65539: 3}[n]
    for name, row in shapes(n, n).items():
        room = np.full(first + n + 5 + 16, 1e9, np.float32)                       # (whatever numpy gives: the row begins ``first`` scores behind a border)
        room = room[(16 - room.ctypes.data % 16) % 16 // 4:][:first + n + 5]
        room[first:first + n] = row
        row = room
        select.scans(0)
        out = select(row[None], [n], [first])[0]
        scans = select.scans(n)
        part = row[first:first + n]
        if np.isnan(part).any():                                                  # no number counts as the largest (the order of the bits), then infinity
            order = np.where(np.isnan(part), np.float64(np.finfo(np.float64).max), np.where(np.isinf(part), 1e300, part.astype(np.float64)))
            assert len(set(out.tolist())) == K and (np.sort(order[out])[::-1] == np.sort(order)[::-1][:K]).all(), name
        else:
            exact(part, out)
        if select.sample:                                                          # (fewer real scores in the sample than it wants above its line: the line falls among the masked ones, which are all equal)
            assert scans == (1 if int(np.isfinite(part[sampled(np.arange(n // 64))]).sum()) >= 28 else 2), (name, scans)


@pytest.mark.parametrize("n", [4096, 4097, 5003, 9000])
def test_the_shortest_rows_a_sample_can_serve(select, n):
    """Whatever length the switch names: from 4 096 on (a shorter row fits the room as a whole and is never asked), as the card's probe has it to find out where the sample pays."""
    for name, row in shapes(n, 5 * n).items():
        row = np.nan_to_num(np.asarray(row, np.float32), nan=1.0)
        seen = np.zeros(R.WORDS, np.int64)
        exact(row, select(row[None], seen=seen, sampled=4096)[0])
        assert seen[5] == (n > 4096), name
    short = np.random.default_rng(1).standard_normal(4095).astype(np.float32)
    select.scans(0)
    exact(short, select(short[None], sampled=1)[0])
    assert select.scans(4095) == 2


def test_a_very_long_row_and_the_strides_behind_it(select):
    for n in (262144, 262145, 700003):
        row = (10.0 + 0.1 * np.random.default_rng(n).standard_normal(n)).astype(np.float32)
        select.scans(0)
        exact(row, select(row[None])[0])
        assert not select.sample or select.scans(n) == 1


def test_a_sample_that_says_the_wrong_thing_costs_time_and_nothing_else(select):
    rng = np.random.default_rng(11)
    n = 20000
    low = (10.0 + 0.1 * rng.standard_normal(n)).astype(np.float32)
    all_seen = low.copy()
    all_seen[sampled(np.arange(200))] = 50.0 + rng.random(200)                    # the sample sees 200 high ones, the row has not one more: its line has too few above it
    none_seen = low.copy()
    rest = np.setdiff1d(np.arange(n), sampled(np.arange(n // 64)))
    none_seen[rest[:9000]] = 50.0 + rng.random(9000).astype(np.float32)           # the sample sees none of 9 000: too many above it
    equal = low.copy()
    equal[rng.permutation(n)[:9000]] = 11.0                                       # equal ones where the line goes: no bin tells them apart
    exactly = np.full(n, 1.0, np.float32)
    exactly[sampled(np.arange(300))], exactly[rest[:212]] = 64.0, 64.0            # exactly 512 above the line
    for name, row, looked_again in (("few", all_seen, True), ("many", none_seen, True), ("equal", equal, True), ("exactly", exactly, True), ("a usual one", low, False)):
        seen = np.zeros(R.WORDS, np.int64)
        select.scans(0)
        exact(row, select(row[None], seen=seen)[0])
        assert seen[0] == 1, name
        if select.sample:
            assert seen[5:7].tolist() == [1, int(looked_again)], name
            assert (select.scans(n) > 1) == looked_again, name
        else:
            assert not seen[5:].any(), name


def test_the_line_is_found_inside_a_bin_inside_a_bin(select):
    """Scores of all sizes and, where the line goes, thousands that differ in their last digits: the sample is looked at four times, and what lay above the first bins still counts in the last ones."""
    rng = np.random.default_rng(13)
    n = 20000
    seen_at, rest = sampled(np.arange(n // 64)), np.setdiff1d(np.arange(n), sampled(np.arange(n // 64)))
    row = (10.0 + 1e-4 * rng.standard_normal(n)).astype(np.float32)
    row[seen_at[0]] = -1e30
    row[np.concatenate([seen_at[1:28], rest[:2500]])] = np.exp(rng.uniform(40, 60, 27 + 2500)).astype(np.float32)      # 27 of the 28 the sample wants above its line, 2 527 in the row
    select.scans(0)
    exact(row, select(row[None])[0])
    assert not select.sample or select.scans(n) == 1, "a line set lower, by what was forgotten, lets in more than there is room for"


def test_a_row_below_the_border_goes_as_before(select):
    row = (10.0 + 0.1 * np.random.default_rng(12).standard_normal(12287)).astype(np.float32)
    seen = np.zeros(R.WORDS, np.int64)
    exact(row, select(row[None], seen=seen)[0])
    assert seen[:2].tolist() == [1, 1] and not seen[5:].any()


# -- FORMHP-QSA-TOPK: how often the room is too small ------------------------------------------------------------------------------------------------------------------------------------------------
def test_the_kernel_counts_the_rows_whose_bin_holds_more_than_its_room(select):
    rng = np.random.default_rng(8)
    n = 9000
    near = (10.4 + 0.2 * rng.standard_normal((2, n))).astype(np.float32)          # (most in one bin, some below it, ..
    near[0, :100] = 13.0                                                          # .. in the first row a hundred above: they are chosen anyway)
    wide = rng.standard_normal((1, n)).astype(np.float32)                         # long, but no bin holds that many
    score, lengths = np.concatenate([near, wide, near[:1], near[:1]]), [n, 7000, n, 4096, 300]
    seen = np.zeros(R.WORDS, np.int64)
    plain, counted = select(score, lengths), select(score, lengths, seen=seen)
    for r in range(5):
        assert sorted(plain[r].tolist()) == sorted(counted[r].tolist())
    assert max(in_first_bin(wide[0]), 1) <= 4096
    bins = [in_first_bin(near[0]), in_first_bin(near[1][:7000])]
    assert min(bins) > 4096 and seen[:2].tolist() == [3, 2], "three rows are longer than the room, two of them did not fit"
    assert R.LENGTH - seen[3] == 7000 and seen[4] == max(bins) and not seen[5:].any()
    cost = 0
    for row, m in zip((near[0], near[1][:7000]), bins):                          # of the bin's ones among the 512 best, those beyond any 4 096 of the bin
        h = np.sort(row)[::-1]
        first = np.where(h.astype(np.float16).view(np.uint16) >> 8 == h[K - 1:K].astype(np.float16).view(np.uint16)[0] >> 8)[0][0]
        cost += ((m - 4096) * (K - int(first)) + m // 2) // m
    assert seen[2] == cost > 0


def test_a_row_that_ends_with_the_first_pass_is_a_long_one_too(select):
    row = np.concatenate([np.full(512, 64.0, np.float32), np.full(8000, 1.0, np.float32)])
    seen = np.zeros(R.WORDS, np.int64)
    exact(row, select(row[None], seen=seen)[0])
    assert seen.tolist() == [1, 0, 0, 0, 0, 0, 0, 0]


@pytest.fixture
def room(monkeypatch):
    monkeypatch.setattr(R, "_COUNTERS", {})
    monkeypatch.setattr(R, "_SIDE", {})
    monkeypatch.setattr(R, "_STATE", {"at": float("-inf"), "said": {}, "ratio": 4})
    return R


def test_the_line_names_both_phases_and_comes_only_with_something_new(room, caplog):
    assert room.counts("cpu", room.PREFILL) == {}, "no words, no argument: the call is the one of before"
    room.prepare("cpu")
    w = next(iter(room._COUNTERS.values()))
    with caplog.at_level(logging.INFO):
        assert room.tick(now=0.0) is None and not caplog.records
        a, b = room.counts("cpu", room.PREFILL, 4)["seen"], room.counts("cpu", room.DECODE, 4)["seen"]
        assert a.data_ptr() == w[0].data_ptr() and b.data_ptr() == w[1].data_ptr()
        a[:5] = torch.tensor([20000, 50, 1200, room.LENGTH - 4500, 9211])
        b[0] = 640
        assert room.tick(now=room.EVERY_S - 1) is None
        line = room.tick(now=room.EVERY_S + 1)
        assert "above 16384 tokens" in line and "| decode: 0 of 640 long rows" in line and caplog.records[-1].getMessage() == line
        assert ("prefill: 50 of 20000 long rows (0.25 %), the shortest 18000 tokens, up to 9211 blocks in a bin; without the look at all of them they had missed about 1200 of their best blocks "
                "(24.0 of 512 a row)") in line
        assert room.tick(now=3 * room.EVERY_S) is None, "nothing new"
        b[0] = 641
        assert "0 of 641" in room.tick(now=5 * room.EVERY_S)
        b[0], b[5], b[6] = 700, 60, 2
        assert room.tick(now=5 * room.EVERY_S + 1) is None
        line = room.tick(now=5 * room.EVERY_S + 1, last=True)                     # the server falls idle: said now, not with the next question
        assert "decode: 0 of 700 long rows; 60 of them by a sample, 2 of those looked at everything after all" in line
        assert room.tick(now=5 * room.EVERY_S + 2, last=True) is None, "nothing new"
    room.prepare("cpu")
    assert next(iter(room._COUNTERS.values())) is w, "a recorded round keeps the address"


def test_no_words_are_made_while_a_graph_is_recorded(room, monkeypatch):
    monkeypatch.setattr(room, "_capturing", lambda: True)
    room.prepare("cpu")
    assert not room._COUNTERS


def test_prompt_and_decode_count_apart_and_a_rank_without_words_calls_as_before(room, monkeypatch):
    """The indexer's own two ways to the kernel."""
    import types

    from flliper.srt.layers.attention.qsa import qsa_indexer as qi

    calls = []
    kernel = lambda logits, *a, **kw: (calls.append(kw), torch.zeros((logits.shape[0], 512), dtype=torch.int32))[1]  # noqa: E731
    monkeypatch.setattr(qi, "qsa_fast_topk", kernel)
    monkeypatch.setattr(qi, "qsa_mqa_prefill", lambda q, *a: torch.zeros(q.shape[0], 8))
    monkeypatch.setattr(qi, "qsa_mqa_decode", lambda q, *a, **kw: types.SimpleNamespace(is_cuda=True, device=torch.device("cpu"), shape=(q.shape[0], 8)))
    monkeypatch.setattr(qi, "expand_qsa_block_indices", lambda b, *a, **kw: torch.zeros((b.shape[0], 2051), dtype=torch.int32))
    monkeypatch.setattr("flliper.kernels.ops.elementwise.fast_topk.fast_topk", kernel)
    ix = types.SimpleNamespace(token_topk=2048, block_topk=512, compress_ratio=4)
    q, at = torch.zeros(3, 2, 4), torch.zeros(3, dtype=torch.int32)
    prefill = lambda: qi.QSAIndexer.select_prefill_tokens(ix, q, torch.zeros(8, 1, 4), at, at + 8, at, at)  # noqa: E731
    decode = lambda: qi.QSAIndexer.select_decode_tokens(ix, q, None, None, at + 8, 8, at, at)  # noqa: E731
    prefill(), decode()
    assert [set(c) for c in calls] == [{"topk"}, {"topk", "row_starts"}]
    room.prepare("cpu")
    calls.clear()
    prefill(), decode()
    w = next(iter(room._COUNTERS.values()))
    assert [c["seen"].data_ptr() for c in calls] == [w[0].data_ptr(), w[1].data_ptr()]


def test_the_wrapper_hands_over_an_empty_tensor_where_nobody_counts(monkeypatch):
    import types

    got = []
    monkeypatch.setattr(F, "_jit_fast_topk_module", lambda k: types.SimpleNamespace(fast_topk=lambda *a: got.append(a)))
    score, lengths = torch.zeros(2, 600), torch.full((2,), 600, dtype=torch.int32)
    F.fast_topk(score, lengths, 512)
    words = torch.zeros(8, dtype=torch.int64)
    F.fast_topk(score, lengths, 512, seen=words)
    assert got[0][4].numel() == 0 and got[0][4].dtype == torch.int64 and got[1][4] is words
    assert [g[5] for g in got] == [F.DEFAULT] * 2
    for said, taken in (("0", 0), ("20000", 20000), ("-5", 0), ("", F.DEFAULT), ("no number", F.DEFAULT)):       # read at every call
        monkeypatch.setenv(F.SAMPLE_ENV, said)
        F.fast_topk(score, lengths, 512)
        assert got[-1][5] == taken, said


def test_the_prompts_way_to_the_kernel_hands_the_words_on(monkeypatch):
    import types

    from flliper.srt.layers.attention.qsa.kernel import qsa_fast_topk

    got, words = [], torch.zeros(8, dtype=torch.int64)
    monkeypatch.setattr("flliper.kernels.ops.elementwise.fast_topk.fast_topk", lambda logits, lengths, **kw: got.append(kw))
    qsa_fast_topk(types.SimpleNamespace(is_cuda=True, device="cpu", shape=(2, 600)), torch.zeros(2), torch.full((2,), 600), 512, seen=words)
    assert got[0]["seen"] is words and got[0]["topk"] == 512


def test_the_pool_makes_the_words_and_the_kv_streams_thread_reads_them(room, monkeypatch):
    import inspect

    from flliper.srt import formhp_kvstream as ks
    from flliper.srt.mem_cache import qsa_kv_pool

    assert "_topk_room.prepare(device)" in inspect.getsource(qsa_kv_pool)
    loop = inspect.getsource(ks)
    at = loop.find("_room.tick(last=True)")
    assert at >= 0, "nobody looks a last time"
    assert loop.rindex("if _force:", 0, at) > loop.rindex("tot = self.counters_read()", 0, at) and loop.index("_gate._leave_poll_pass()", at) - at < 900, "inside the pass the gate lets through"
    ticks = []
    monkeypatch.setattr(room, "tick", lambda: ticks.append(1))
    cls = next(c for c in vars(ks).values() if isinstance(c, type) and "counters_read" in vars(c)) if any(isinstance(c, type) and "counters_read" in vars(c) for c in vars(ks).values()) else None
    if cls is None:                                                               # (a class made inside a function: its text)
        src = inspect.getsource(ks)
        assert src.index("def counters_read(self)") < src.index("_room.tick()") < src.index("def counters_line(self")
        return
    cls.counters_read(__import__("types").SimpleNamespace(layer_streams=[], _oob_first=None))
    assert ticks == [1]
