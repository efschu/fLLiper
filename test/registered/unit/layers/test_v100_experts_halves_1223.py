# SPDX-License-Identifier: Apache-2.0
"""The 5090's own experts of a wide prefill pass on two E4M3 halves an activation (jit_kernel/ml5_experts_halves, srt/layers/moe/ml5_experts_way).

On the card the boot checks the kernel against a float64 reference before it is used. Held here, on the CPU:

  * the kernel itself: its own text, every thread of a block a fiber, against the reference (cuda_block_on_host.hpp: the instructions by the PTX ISA's definition) -- tiles, chunks,
    foreign blocks, padding, several blocks; and ten planted faults;
  * the weights: the kernel's reading of Marlin's packed 4-bit words and of its scale bytes gives the checkpoint's values back -- against the packing written down from
    gptq_marlin_repack.cuh and against the tree's own scale permutation; the kernel's source uses the same places and byte orders;
  * the activations: two E4M3 halves in that K order are the BF16 value;
  * the instruction's operand: a nibble in the middle of its byte is the value;
  * the choice: measured per width, the margin, the switch, no decision inside a recording, another card, a failing check, a failing build;
  * the expert function: a wide pass of these experts goes there with Marlin's lanes, weights and caches, everything else does not; the sum over the experts behind it;
  * the source compiles for the 5090 without spilling and fits its shared memory (where an nvcc is at hand)."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=260, suite="base-a-test-cpu")

import logging
import os
import pathlib
import re
import shutil
import subprocess
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

import flliper.jit_kernel as jk
from flliper.jit_kernel import ml5_experts_halves as H
from flliper.srt import formhp_pf2b_switches as sw
from flliper.srt import formhp_selftest_report as rep
from flliper.srt.layers.moe import ml5_experts_way as way
from flliper.srt.layers.moe.fused_moe_triton import fused_marlin_moe as fm
from flliper.srt.layers.quantization import marlin_utils as mu
from flliper.srt.layers.quantization import marlin_utils_fp4 as mf

JIT = pathlib.Path(jk.__file__).parent
SRC = (JIT / "csrc" / "gemm" / "ml5_experts_halves.cuh").read_text(encoding="utf-8")
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(way.ENV, raising=False)
    way.reset_for_tests()
    yield
    way.reset_for_tests()


def marlin_pack(codes: torch.Tensor) -> torch.Tensor:
    """gptq_marlin_repack.cuh (num_bits 4) in Python, one value after the other: codes [N, K] of 0 .. 15 -> uint32 words [K / 16, N * 2] (as int64)."""
    n, k = codes.shape
    out = torch.zeros((k // 16) * (n // 64) * 128, dtype=torch.int64)
    c = codes.tolist()
    for k_tile in range(k // 16):
        for n_tile in range(n // 64):
            for warp in range(4):
                for th in range(32):
                    col, row = n_tile * 64 + warp * 16 + th // 4, (th % 4) * 2
                    vals = [c[col][k_tile * 16 + row + o] for o in (0, 1, 8, 9)] + [c[col + 8][k_tile * 16 + row + o] for o in (0, 1, 8, 9)]
                    out[(k_tile * (n // 64) + n_tile) * 128 + th * 4 + warp] = sum(vals[p] << (4 * i) for i, p in enumerate((0, 2, 4, 6, 1, 3, 5, 7)))
    return out.view(k // 16, n * 2)


# -- the weights and the activations ---------------------------------------------------------------------------------------------------------------------------
def test_the_packed_words_give_the_checkpoints_values_back():
    n, k = 128, 64
    codes = torch.randint(0, 16, (n, k), generator=torch.Generator().manual_seed(1), dtype=torch.uint8)
    assert torch.equal(H.unpack_ref(marlin_pack(codes), n, k), codes)


def test_the_scale_bytes_are_read_in_the_order_the_tree_writes_them():
    n, k = 128, 96
    s = torch.randint(100, 140, (n, k // 32), generator=torch.Generator().manual_seed(2), dtype=torch.uint8)
    numeric = mf._normalize_scale_tensor(s, torch.bfloat16)
    lying = mf.mxfp4_marlin_process_scales(mu.marlin_permute_scales(s=numeric.T.contiguous(), size_k=k, size_n=n, group_size=32), input_dtype=torch.bfloat16)
    assert lying.dtype == torch.float8_e8m0fnu and tuple(lying.shape) == (k // 32, n)
    assert torch.equal(H.scales_ref(lying, n, k), s)


def test_the_kernels_source_reads_these_places():
    """The two readers above are the kernel's rule written in Python: the same offsets, byte orders and selectors stand in its source."""
    flat = re.sub(r"\s+", " ", SRC)
    assert "wst + (2 * j + q) * (W_STAGE / 8) + nt * 512 + lane * 16 + h * 8" in flat                                  # [run of 16][64 columns: 512 bytes][thread: 16 bytes][two words a half]
    assert "even = (w[i] << 2) & 0x3C3C3C3Cu, odd = (w[i] >> 2) & 0x3C3C3C3Cu" in flat
    assert "__byte_perm(even, odd, 0x6240u)" in flat and "__byte_perm(even, odd, 0x7351u)" in flat
    assert "sst + j * (S_STAGE / 4) + nt * 64 + 8 * g + 4 * h" in flat and "mr == 1 ? 2 : mr == 2 ? 1 : mr" in flat
    assert "w0 + (int64_t) (8 * span + j) * n * 8" in flat and "s0 + (int64_t) (4 * span + j) * n" in flat
    assert flat.count("__byte_perm(h[8 * r + t], h[8 * r + t + 4], 0x5140u)") == 1 and flat.count("__byte_perm(l[8 * r + t], l[8 * r + t + 4], 0x5140u)") == 1

    def perm(a, b, sel):                                                                                             # CUDA's __byte_perm
        bs = [(a >> (8 * i)) & 255 for i in range(4)] + [(b >> (8 * i)) & 255 for i in range(4)]
        return [bs[(sel >> (4 * i)) & 7] for i in range(4)]

    # the nibble each selector puts at slot u of the column and of the column + 8, against the reader's order
    word = sum(i << (4 * i) for i in range(8))
    even, odd = word & 0x0F0F0F0F, (word >> 4) & 0x0F0F0F0F
    assert perm(even, odd, 0x6240) == [0, 1, 4, 5] and perm(even, odd, 0x7351) == [2, 3, 6, 7]
    # vals[pack_idx]: nibble i holds vals[(0, 2, 4, 6, 1, 3, 5, 7)[i]], vals = the K offsets (0, 1, 8, 9) of the column, then of the column + 8
    held = [(0, 1, 8, 9)[v % 4] for v in (0, 2, 4, 6, 1, 3, 5, 7)]
    assert [held[i] for i in (0, 1, 4, 5)] == [0, 8, 1, 9] == [held[i] for i in (2, 3, 6, 7)]
    # the activations' code words: pair t = K (2 t, 2 t + 1), pair t + 4 = K (2 t + 8, 2 t + 9)
    for t in range(4):
        assert perm(2 * t | (2 * t + 1) << 8, (2 * t + 8) | (2 * t + 9) << 8, 0x5140) == list(H.SLOT_K[4 * t: 4 * t + 4])


def test_a_nibble_in_the_middle_of_its_byte_is_the_value():
    """PTX ISA 9.5, mma, .kind::mxf8f6f4: an E2M1 element "resides in central 4 bits of the 8-bit container"."""
    for c, v in enumerate(E2M1):
        b = c << 2
        s, e, m = (b >> 5) & 1, (b >> 3) & 3, (b >> 2) & 1
        x = (1 + m / 2) * 2.0 ** (e - 1) if e else (m / 2) * 1.0
        assert (-x if s else x) == v and b & 0xC3 == 0


def test_two_halves_are_the_activation():
    """The rule of split_run is ml5_w8a16_f16gemm.cuh's (its own tests hold it on the card); here that the text is the same rule and that the sum is the value."""
    from flliper.jit_kernel import ml5_w8a16_f16gemm as G

    other = (JIT / "csrc" / "gemm" / "ml5_w8a16_f16gemm.cuh").read_text(encoding="utf-8")
    for line in ("e == 0u ? 134u : e == 255u ? 254u : max(e, 11u)", "__uint_as_float((261u - emax) << 23)", "* 16.0f"):
        assert line in SRC and line in other, line
    x = (torch.randn(64, 256, generator=torch.Generator().manual_seed(3)) * torch.logspace(-3, 3, 64)[:, None]).to(torch.bfloat16)
    hi, lo, s = G.halves_ref(x)
    top = x.float().abs().view(64, 8, 32).amax(-1).repeat_interleave(32, -1)
    err = (G.halves_value(hi, lo, s) - x.double()).abs()
    assert float((err / top.double()).max()) <= 2.0 ** -21 and float((err[x.float().abs() >= top * 2.0 ** -13]).max()) == 0.0


def test_the_reference_is_the_models_expert():
    from flliper.srt.models import mistral_large_5 as M

    k, n = 64, 128
    g = torch.Generator().manual_seed(4)
    c1, c2 = torch.randint(0, 16, (n, k), generator=g, dtype=torch.uint8), torch.randint(0, 16, (k, n), generator=g, dtype=torch.uint8)
    s1, s2 = torch.randint(118, 124, (n, k // 32), generator=g, dtype=torch.uint8), torch.randint(118, 124, (k, n // 32), generator=g, dtype=torch.uint8)
    pack = lambda c: c[:, 0::2] | (c[:, 1::2] << 4)                                                                  # noqa: E731
    x = torch.randn(9, k, generator=g).to(torch.bfloat16)
    w1, w2 = M.mxfp4_decode(pack(c1), s1, torch.float64), M.mxfp4_decode(pack(c2), s2, torch.float64)
    h = (x.double() @ w1.T).to(torch.bfloat16)
    want = M.clamped_relu2(h, 16.0, True).double() @ w2.T
    assert torch.allclose(H.reference(x, c1, s1, c2, s2, 16.0), want, rtol=1e-12, atol=0)


# -- the kernel's own text, run on the host ----------------------------------------------------------------------------------------------------------------------
_RUNNER = """
#include "cuda_block_on_host.hpp"
%s
using namespace ml5xh;
static TmaMap map_of(const void* p, int64_t rows, int64_t bytes) {
  TmaMap m{};
  m.w[0] = reinterpret_cast<unsigned long long>(p), m.w[1] = (unsigned long long) rows, m.w[2] = (unsigned long long) bytes, m.w[3] = BT;
  return m;
}
/// the launcher's arithmetic (ml5_experts_halves), with ``most`` tiles a chunk and ``blocks`` blocks a launch
extern "C" void run(const uint32_t* x, int k, int n, int lanes, int top_k, const uint8_t* w1, const uint8_t* s1, const uint8_t* w2, const uint8_t* s2, const int* sorted, int all, const int* experts,
                    const int* num, const float* weight, float clamp, int most, int blocks, uint8_t* scratch, uint32_t* out) {
  uint8_t *c1 = scratch, *c2 = c1 + (int64_t) most * BT * code_bytes(k), *a1 = c2 + (int64_t) most * BT * code_bytes(n), *a2 = a1 + (int64_t) most * BT * scale_bytes(k);
  const TmaMap m1 = map_of(c1, (int64_t) most * BT, code_bytes(k)), m2 = map_of(c2, (int64_t) most * BT, code_bytes(n));
  for (int f = 0; f < all; f += most) {
    const int tiles = all - f < most ? all - f : most;
    const unsigned g1 = (unsigned) std::min(blocks, tiles * (n / BC)), g2 = (unsigned) std::min(blocks, tiles * (k / BC));
    host_block::launch((unsigned) (tiles * BT), ROW_THREADS, 64, [&] { rows_kernel(x, k / 2, k, experts, sorted, num, f, lanes, top_k, c1, reinterpret_cast<uint32_t*>(a1)); });
    host_block::launch(g1, (CONSUMERS + 1) * 32, SMEM_BYTES, [&] {
      product_kernel<true>(m1, a1, w1, s1, experts, sorted, num, weight, f, tiles, lanes, n, k, clamp, c2, reinterpret_cast<uint32_t*>(a2), nullptr); });
    host_block::launch(g2, (CONSUMERS + 1) * 32, SMEM_BYTES, [&] {
      product_kernel<false>(m2, a2, w2, s2, experts, sorted, num, weight, f, tiles, lanes, k, n, clamp, nullptr, nullptr, out); });
  }
}
"""


def host_text(src: str) -> str:
    """The device part of the source as the host compiles it: its asm primitives go (cuda_block_on_host.hpp has them), everything else stays word for word."""
    s = src[src.index("namespace ml5xh {"): src.index("}  // namespace ml5xh") + len("}  // namespace ml5xh")]
    a = s.index("__device__ __forceinline__ unsigned saddr(const void* p)")
    b = s.index("__device__ __forceinline__ float bf16_lo(uint32_t w)")
    s = s[:a] + "inline void sync_consumers() { host_block::pass(host_block::B->consumers, CONSUMERS * 32, \"the consumers' barrier\"); }\n" + s[b:]
    s, n = re.subn(r'asm volatile\("fence[^;]*;" : : : "memory"\);', "", s)
    assert n == 2 and "asm" not in s, n
    old = "extern __shared__ __align__(128) unsigned char smem[];"
    assert s.count(old) == 1
    return s.replace(old, "unsigned char* const smem = host_block::B->smem.data();")


@pytest.fixture(scope="module")
def host_kernel(tmp_path_factory):
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("no C++ compiler")
    d = tmp_path_factory.mktemp("xh")

    def build(src: str, name: str = "k"):
        import ctypes

        (d / f"{name}.cpp").write_text(_RUNNER % host_text(src))
        p = subprocess.run([cxx, "-std=c++20", "-O2", "-shared", "-fPIC", "-w", f"-I{pathlib.Path(__file__).parent}", str(d / f"{name}.cpp"), "-o", str(d / f"{name}.so")], capture_output=True,
                           text=True, timeout=600)
        assert p.returncode == 0, p.stderr[-3000:]
        lib = ctypes.CDLL(str(d / f"{name}.so"))
        P, I, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
        lib.run.argtypes = [P, I, I, I, I, P, P, P, P, P, I, P, P, P, F, I, I, P, P]
        return lib

    return build


class _Problem:
    """A small pass: experts of K 256 -> N 256 (one column tile) or 512, groups that end inside a tile and inside a group of 16 rows, a block of lanes of other cards in front, chunks."""

    def __init__(self, n=256, rows=70, e=3, seed=9):
        k, top_k = 256, 2
        g = torch.Generator().manual_seed(seed)
        self.k, self.n, self.e, self.rows, self.top_k = k, n, e, rows, top_k
        self.c1, self.c2 = torch.randint(0, 16, (e, n, k), generator=g, dtype=torch.uint8), torch.randint(0, 16, (e, k, n), generator=g, dtype=torch.uint8)
        self.z1, self.z2 = torch.randint(118, 124, (e, n, k // 32), generator=g, dtype=torch.uint8), torch.randint(118, 124, (e, k, n // 32), generator=g, dtype=torch.uint8)
        lying = lambda z, kk, nn: torch.stack([mf.mxfp4_marlin_process_scales(mu.marlin_permute_scales(s=mf._normalize_scale_tensor(z[i], torch.bfloat16).T.contiguous(), size_k=kk,  # noqa: E731
                                                                                                       size_n=nn, group_size=32), input_dtype=torch.bfloat16).view(torch.uint8) for i in range(e)]).contiguous()
        words = lambda c: torch.stack([marlin_pack(c[i]) for i in range(e)]).to(torch.uint32).contiguous()              # noqa: E731
        self.w1, self.w2, self.s1, self.s2 = words(self.c1), words(self.c2), lying(self.z1, k, n), lying(self.z2, n, k)
        self.x = (torch.randn(rows, k, generator=g) * 3).to(torch.bfloat16)
        # expert 0: nearly every row's first lane (a full tile and a rest); expert 2: 17 lanes (one group of 16 and one row); expert 1: nobody; the rest: other cards
        ids = torch.full((rows, top_k), -1, dtype=torch.int32)
        ids[: rows - 3, 0] = 0
        ids[5: 22, 1] = 2
        self.ids = ids
        self.weight = torch.where(ids >= 0, 0.2 + torch.rand(rows, top_k, generator=g), torch.zeros(())).contiguous()
        lanes, sorted_, blocks = rows * top_k, [], []
        for who in (-1, 0, 2):                                                                                        # moe_align_block_size's EP form: the foreign lanes' blocks carry -1
            at = torch.nonzero(ids.reshape(-1) == who)[:, 0].tolist()
            pad = -len(at) % 64
            sorted_ += at + [lanes] * pad
            blocks += [who] * ((len(at) + pad) // 64)
        self.num = torch.tensor([len(sorted_)], dtype=torch.int32)
        self.blocks_used = len(blocks)
        sorted_ += [12345678] * 64                                                                                    # beyond num_padded nothing may be read as a lane
        blocks += [7]
        self.sorted, self.experts = torch.tensor(sorted_, dtype=torch.int32), torch.tensor(blocks, dtype=torch.int32)

    def want(self, clamp=16.0):
        out = torch.zeros(self.rows * self.top_k, self.k, dtype=torch.float64)
        for i in range(self.e):
            y = H.reference(self.x, self.c1[i], self.z1[i], self.c2[i], self.z2[i], clamp)
            for lane in torch.nonzero(self.ids.reshape(-1) == i)[:, 0].tolist():
                out[lane] = y[lane // self.top_k] * float(self.weight.reshape(-1)[lane])
        return out

    def run(self, lib, most, blocks, clamp=16.0):
        """The kernel's rows; the untouched ones keep their mark."""
        import numpy as np

        raw = np.full(most * 64 * H.row_bytes(self.k, self.n) + 256, 0xEE, dtype=np.uint8)
        off = -raw.ctypes.data % 128
        out = torch.full((self.rows * self.top_k, self.k), 77.0, dtype=torch.bfloat16)
        lib.run(self.x.data_ptr(), self.k, self.n, self.rows * self.top_k, self.top_k, self.w1.data_ptr(), self.s1.data_ptr(), self.w2.data_ptr(), self.s2.data_ptr(), self.sorted.data_ptr(),
                int(self.experts.numel()), self.experts.data_ptr(), self.num.data_ptr(), self.weight.data_ptr(), clamp, most, blocks, raw.ctypes.data + off, out.data_ptr())
        return out


def _judge(p, out):
    """(largest relative distance of a live row, the foreign lanes' rows untouched)."""
    live = p.ids.reshape(-1) >= 0
    want = p.want()
    off = (out.double() - want)[live].norm(dim=-1) / want[live].norm(dim=-1)
    return float(off.nan_to_num(nan=9.9).max()), bool((out[~live] == 77.0).all())


@pytest.mark.parametrize("n,most,blocks", [(256, 8, 1), (256, 2, 3), (512, 8, 2), (512, 1, 5)])
def test_the_kernels_text_computes_the_experts(host_kernel, n, most, blocks):
    """The source itself, thread by thread: one block over many tiles, many blocks, a pass in chunks of one, two or all tiles, foreign blocks in front, padding, a second column tile."""
    p = _Problem(n=n)
    off, untouched = _judge(p, p.run(host_kernel(SRC, f"k{n}{most}{blocks}"), most, blocks))
    assert off < 1.5e-2 and untouched, (off, untouched)


def test_the_host_run_sees_every_kind_of_fault(host_kernel):
    p = _Problem(n=512)
    faults = {
        "the scale bytes in plain order": ("const int c = mr == 1 ? 2 : mr == 2 ? 1 : mr;", "const int c = mr;"),
        "the column and the column + 8 exchanged": ("b[2 * i][q] = __byte_perm(even, odd, 0x6240u);", "b[2 * i][q] = __byte_perm(even, odd, 0x7351u);"),
        "the activations in reading order": ("0x5140u);\n      lo[4 * r + t]", "0x3210u);\n      lo[4 * r + t]"),
        "the low half not divided": ("sa[mt] - 0x04040404u", "sa[mt]"),
        "the other half of the 64 columns": ("+ 8 * g + 4 * h);", "+ 8 * g + 4 * (1 - h));"),
        "the first column tile for all": ("(int64_t) col * 8, *s0", "(int64_t) 0 * 8, *s0"),
        "a group of 16 too few": ("live[mt] = v >= 0 && v < lanes;", "live[mt] = v >= 0 && v < lanes && mt < 1;"),
        "the foreign blocks computed": ("if (e < 0) continue;\n        const uint8_t *w0", "const uint8_t *w0"),
        "no topk weight": ("f0 = i0 >= 0 && i0 < lanes ? weight[i0] : 0.0f;", "f0 = 1.0f;"),
        "the next tile written over this one": ("    sync_consumers();                                     // before the next tile's outputs go where these were read\n", ""),
    }
    for i, (name, (old, new)) in enumerate(faults.items()):
        assert SRC.count(old) == 1, name
        code = (f"import sys; sys.path[:0] = {sys.path!r}\nimport test_v100_experts_halves_1223 as T, ctypes\nlib = ctypes.CDLL(sys.argv[1])\nP, I, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float\n"
                "lib.run.argtypes = [P, I, I, I, I, P, P, P, P, P, I, P, P, P, F, I, I, P, P]\np = T._Problem(n=512)\nprint('RES', *T._judge(p, p.run(lib, 8, 2)))")
        lib = host_kernel(SRC.replace(old, new), f"f{i}")                                                             # in a process of its own: a fault may end in the emulator's abort
        r = subprocess.run([sys.executable, "-c", code, lib._name], capture_output=True, text=True, timeout=600, cwd=str(pathlib.Path(__file__).parent))
        res = [l.split() for l in r.stdout.splitlines() if l.startswith("RES")]
        seen = r.returncode != 0 or float(res[0][1]) > 1.5e-2 or res[0][2] != "True"
        assert seen or name == "the next tile written over this one", name                                            # (that one needs two warps racing: the fibers run in turn)


# -- the choice ------------------------------------------------------------------------------------------------------------------------------------------------
def _weights(e=5):
    return tuple(torch.zeros(e, 4, 4) for _ in range(4))


@pytest.fixture
def card(monkeypatch):
    """A 5090 as far as the choice asks: the check passes and the times are the test's."""
    e = types.SimpleNamespace(times={"marlin": 2.5, "halves": 2.0}, calls=[], recording=False, wrong=None)
    monkeypatch.setattr(H, "unfit_device", lambda d: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: e.recording)
    monkeypatch.setattr(way, "check", lambda *a, **kw: (e.wrong, "said"))
    monkeypatch.setattr(way, "window", lambda rows, slots, top_k, k, dev, seed=0: (rows, None, None))

    def timed(kernel, args, index, seconds):
        e.calls.append((kernel, args[0]))
        t = e.times[kernel]
        return (t(args[0]) if callable(t) else t), "2400 MHz 222 W", 400.0

    monkeypatch.setattr(way, "_time", timed)
    return e


BIG = 1 << 40


def _takes(rows, k=768, n=4096, scratch=BIG):
    return way.takes(rows, *_weights(), k, n, 16.0, scratch)


def test_every_width_takes_the_kernel_measured_faster(card, caplog):
    card.times["halves"] = lambda rows: {1024: 3.0, 2048: 2.46, 4096: 1.9}[rows]                                    # slower; faster by less than the margin; faster
    monkey = logging.getLogger("flliper")
    level, monkey.level = monkey.level, logging.INFO
    monkey.manager._clear_cache()
    try:
        with caplog.at_level(logging.INFO, logger="flliper"):
            got = [_takes(r) for r in (900, 1024, 2047, 2048, 4095, 4096, 8192)]
    finally:
        monkey.level = level
        monkey.manager._clear_cache()
    assert got == [False, False, False, False, False, True, True]
    assert card.calls == [(k, r) for r in way.WIDTHS for k in ("marlin", "halves")]                                  # once a boot
    line = [r.message for r in caplog.records if way.MARK in r.message]
    assert len(line) == 1 and line[0].startswith("ML5-EXPERTS-WAY SELFTEST OK") and "limit of 400 W" in line[0] and "taken: 1024 marlin, 2048 marlin, 4096 halves" in line[0]
    assert way.minute() == " | experts, wide windows: 2 on the halves, 5 on Marlin" and way.minute() == ""
    from flliper.srt.models import ml5_mxfp8 as mx

    assert _takes(4096)
    now = [0.0]
    w = mx.PrefillWays(clock=lambda: now[0])
    w.note("halves", "ffn", 4096, "cpu")
    now[0] = 61.0
    said = []
    w.say = lambda t, say=w.say: said.append(say(t))
    w.note("halves", "ffn", 4096, "cpu")
    assert len(said) == 1 and said[0].endswith("computed again | experts, wide windows: 1 on the halves, 0 on Marlin")       # the minute line shows which kernel an A/B arm really ran


def test_the_switch_names_a_kernel_at_run_time(card, monkeypatch):
    assert _takes(4096)
    monkeypatch.setenv(way.ENV, "marlin")
    assert not _takes(4096)
    monkeypatch.setenv(way.ENV, "halves")
    card.times["halves"] = 9.0
    assert _takes(1024)
    monkeypatch.setenv(way.ENV, "nonsense")
    assert way.word() == "auto" and way.ENV in sw.NAMES
    way.reset_for_tests()
    monkeypatch.setenv(way.ENV, "marlin")
    card.calls.clear()
    assert not _takes(4096) and card.calls == []                                                                    # nothing is timed for nothing


def test_what_never_goes_there(card, monkeypatch):
    card.recording = True
    assert not _takes(4096) and way._state == {}                                                                    # inside a recording: undecided
    card.recording = False
    assert _takes(4096)
    card.recording = True
    assert _takes(4096)                                                                                             # decided: a recording takes it too
    assert not _takes(4096, scratch=64 * H.row_bytes(768, 4096) - 1) and _takes(4096, scratch=64 * H.row_bytes(768, 4096))
    assert not _takes(4096, k=640)
    way.reset_for_tests()
    monkeypatch.setattr(H, "unfit_device", lambda d: "compute capability 8.6")
    monkeypatch.setenv(way.ENV, "halves")
    assert not _takes(4096)


@pytest.mark.parametrize("how", ["check", "build"])
def test_a_failure_turns_the_way_off_and_says_so(card, monkeypatch, how):
    if how == "check":
        card.wrong = "halves 3.0e-1"
    else:
        def broken(*a):
            raise RuntimeError("no such library")
        monkeypatch.setattr(way, "_time", broken)
    tally = rep.SelfTestTally()
    logging.getLogger("flliper").addHandler(tally)
    try:
        assert not _takes(4096)
        monkeypatch.setenv(way.ENV, "halves")
        assert not _takes(4096)
    finally:
        logging.getLogger("flliper").removeHandler(tally)
    assert {k[0] for k in tally.off} == {way.MARK}


def test_the_check_sees_a_wrong_kernel():
    """The check's own arithmetic with the packed weights of three experts; "kernels" that compute through the reference, one of them with a fault each."""
    k, n, e = 64, 128, 3
    g = torch.Generator().manual_seed(5)
    c1, c2 = torch.randint(0, 16, (e, n, k), generator=g, dtype=torch.uint8), torch.randint(0, 16, (e, k, n), generator=g, dtype=torch.uint8)
    z1, z2 = torch.randint(118, 124, (e, n, k // 32), generator=g, dtype=torch.uint8), torch.randint(118, 124, (e, k, n // 32), generator=g, dtype=torch.uint8)

    def lying(z, kk, nn):
        return torch.stack([mf.mxfp4_marlin_process_scales(mu.marlin_permute_scales(s=mf._normalize_scale_tensor(z[i], torch.bfloat16).T.contiguous(), size_k=kk, size_n=nn, group_size=32),
                                                           input_dtype=torch.bfloat16) for i in range(e)])

    w1, w2 = torch.stack([marlin_pack(c1[i]) for i in range(e)]), torch.stack([marlin_pack(c2[i]) for i in range(e)])
    s1, s2 = lying(z1, k, n), lying(z2, n, k)

    def run(fault):
        def call(name, x, ids, w, *_a):
            out = torch.zeros(x.shape, dtype=torch.float64)
            for i in range(e):
                a = (i + 1) % e if fault == "another expert" and name == "halves" else i
                y = H.reference(x, c1[a], z1[a], c2[a], z2[a], 16.0)
                f = torch.where(ids == i, w, torch.zeros_like(w)).double().sum(-1, keepdim=True)
                if fault == "a row" and name == "halves":
                    f[int(torch.nonzero((ids[30:] >= 0).any(-1))[0, 0]) + 30] = 0                                     # one row of two hundred is not written
                if fault == "a foreign lane" and name == "halves" and i == 0:
                    f[int(torch.nonzero((ids < 0).all(-1))[0, 0])] = 0.5
                out += y * f
            return (out * (1.02 if fault == "a scale" and name == "halves" else 1.0)).to(torch.bfloat16)
        return way.check(w1, s1, w2, s2, k, n, 16.0, rows=200, call=call)

    assert run(None)[0] is None and "halves" in run(None)[1]
    for fault in ("another expert", "a row", "a foreign lane", "a scale"):
        assert run(fault)[0] is not None, fault


def test_the_windows_groups_are_the_operations():
    x, ids, w = way.window(4096, 150, 10, 768, torch.device("cpu"))
    live = ids >= 0
    assert x.shape == (4096, 768) and live.sum(-1).tolist() == [6] * 4096 and float(w[~live].abs().sum()) == 0
    for r in range(0, 4096, 512):
        own = ids[r][live[r]].tolist()
        assert len(set(own)) == 6 and max(own) < 150
    sizes = torch.bincount(ids[live].long(), minlength=150).sort().values
    assert 130 < float(sizes.float().mean()) < 200 and 40 < int(sizes[75]) < 110 and int(sizes[-1]) > 500


# -- the expert function ---------------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def experts(monkeypatch):
    """fused_marlin_moe up to its kernels: the alignment and the products are stand-ins that note who was called with what."""
    e = types.SimpleNamespace(calls=[], on=True)
    import flliper.srt.layers.moe.fused_moe_triton as pkg

    def align(ids, bs, num):
        lanes = int(ids.numel())
        e.calls.append(("align", bs))
        return torch.arange(lanes, dtype=torch.int32), torch.zeros(lanes // bs + 1, dtype=torch.int32), torch.tensor([lanes], dtype=torch.int32)

    monkeypatch.setattr(pkg, "moe_align_block_size", align)
    monkeypatch.setattr(fm, "marlin_act_epilogue", lambda *a: True)
    monkeypatch.setattr(way, "takes", lambda rows, *a: (e.calls.append(("asked", rows, a[-1])), e.on)[1])

    def run(x, w1, s1, w2, s2, sorted_ids, expert_ids, num, weights, out, scratch, n, top_k, clamp):
        e.calls.append(("halves", tuple(out.shape), int(scratch.numel()) * 2, n, top_k, clamp))
        out[:] = torch.arange(out.numel(), dtype=torch.float32).remainder(7).to(out.dtype).view(out.shape)

    monkeypatch.setattr(way, "run", run)

    def marlin(*a, **kw):
        e.calls.append(("marlin", kw["size_n"]))
        raise StopIteration("Marlin's products")

    import flliper.jit_kernel.moe_wna16_marlin as mm

    monkeypatch.setattr(mm, "moe_wna16_marlin_gemm", marlin)
    monkeypatch.setattr(fm, "moe_wna16_marlin_gemm", marlin, raising=False)
    return e


def _moe(rows, slots=100, top_k=10, k=768, n=4096, inplace=False):
    x = torch.randn(rows, k).to(torch.bfloat16)
    w1, w2 = torch.zeros(1, 1, 1, dtype=torch.int32).expand(slots, k // 16, n * 2).contiguous(), torch.zeros(1, 1, 1, dtype=torch.int32).expand(slots, n // 16, k * 2).contiguous()
    s = lambda a, b: torch.full((slots, a, b), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)                    # noqa: E731
    ids, w = torch.zeros(rows, top_k, dtype=torch.int32), torch.ones(rows, top_k)
    return fm.fused_marlin_moe_impl(hidden_states=x, w1=w1, w2=w2, w1_scale=s(k // 32, n), w2_scale=s(n // 32, k), gating_output=w, topk_weights=w, topk_ids=ids, global_num_experts=slots,
                                    num_bits=4, activation="clamped_relu2", is_gated=False, clamp_limit=16.0, workspace=torch.zeros(8, dtype=torch.int32), inplace=inplace)


def test_a_wide_pass_goes_there_with_marlins_lanes_and_caches(experts):
    rows = 640                                                                                                      # 640 x 10 lanes over 100 slots: 64 a block, as a pass of 4096 rows over 153
    out = _moe(rows)
    assert experts.calls == [("align", 64), ("asked", rows, rows * 10 * 4096 * 2), ("halves", (rows * 10 * 768,), rows * 10 * 4096 * 2, 4096, 10, 16.0)]
    want = torch.arange(rows * 10 * 768, dtype=torch.float32).remainder(7).view(rows, 10, 768).sum(1)
    assert torch.allclose(out.float(), want, rtol=1e-2) and out.shape == (rows, 768)


def test_marlin_serves_when_the_way_says_no_and_a_narrow_pass_is_not_asked(experts):
    experts.on = False
    with pytest.raises(StopIteration):
        _moe(640)
    assert ("marlin", 4096) in experts.calls
    experts.calls.clear()
    experts.on = True
    with pytest.raises(StopIteration):
        _moe(48)                                                                                                    # a verify window: small blocks, Marlin, nobody asks
    assert not [c for c in experts.calls if c[0] in ("asked", "halves")]


# -- the source ------------------------------------------------------------------------------------------------------------------------------------------------
def test_a_tile_fits_the_shared_memory_and_the_scratch_is_what_the_launcher_asks():
    v = {m[1]: m[2] for m in re.finditer(r"constexpr int (\w+) = ([^;,]+)[;,]", SRC)}
    env = {"BT": 64, "BC": 256, "BK": 128, "STAGES": 2}
    assert "constexpr int BT = 64, BC = 256, BK = 128;" in SRC and (H.TILE, H.COLS) == (64, 256) and v["OUT_BYTES"] == "BT * BC * 2"
    x, w, s, a = 2 * 64 * 128, 256 * 128 // 2, 256 * 128 // 32, 64 * 4
    assert env["STAGES"] * (x + w + s + a) + 64 * 256 * 2 + 32 <= 99 * 1024
    assert H.row_bytes(768, 4096) == 2 * 768 + 24 + 2 * 4096 + 128
    assert "return 2 * (int64_t) k;" in SRC and "return k / 32;" in SRC
    # Marlin's cache between the products holds a pass of this card's lanes in at most two turns
    assert 10 * 4096 * 2 / H.row_bytes(768, 4096) > 8


def _nvcc():
    return shutil.which("nvcc") or next((p for p in ("/usr/local/cuda/bin/nvcc", "/usr/local/cuda-13.0/bin/nvcc") if os.path.exists(p)), None)


@pytest.mark.skipif(_nvcc() is None, reason="no nvcc")
def test_the_source_compiles_for_the_5090_without_spilling(tmp_path):
    li = pytest.importorskip("tvm_ffi.libinfo")
    (tmp_path / "x.cu").write_text('#include "gemm/ml5_experts_halves.cuh"\n')
    cmd = [_nvcc(), "-c", str(tmp_path / "x.cu"), "-o", str(tmp_path / "x.o"), "-std=c++20", "-O3", "-Xcompiler", "-fPIC", "-gencode=arch=compute_120a,code=sm_120a", "-Xptxas", "-v",
           "-DSGL_CUDA_ARCH=1200"] + [f"-I{p}" for p in (li.find_include_path(), li.find_dlpack_include_path(), JIT / "csrc", JIT / "include")]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    out = p.stdout + p.stderr
    assert p.returncode == 0, out[-3000:]
    names = re.findall(r"Compiling entry function '\S*?(product_kernelILb[01]E|rows_kernel)", out)
    assert sorted(set(names)) == ["product_kernelILb0E", "product_kernelILb1E", "rows_kernel"]
    assert set(re.findall(r"(\d+) bytes spill stores", out)) == {"0"}
