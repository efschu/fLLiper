# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223 (FORMHP-PFEXPERTS): the routed experts of a prompt pass W4A16 with FP16 sums (jit_kernel/experts_prompt_w4a16).

No card here. The kernels' own text runs on the host, every thread of a block a fiber, the instructions by the PTX ISA's definition (experts_prompt_on_host.hpp), on experts in the layout the tree's own
conversion writes (nvfp4_expert_layouts.native_to_marlin), against the FP64 form of W2 (silu(G x) * (U x))."""
from __future__ import annotations

import ctypes
import os
import pathlib
import re
import shutil
import subprocess

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import flliper.jit_kernel as jk  # noqa: E402
from flliper.srt.layers.quantization import nvfp4_expert_layouts as L  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=200, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

torch.set_num_threads(1)                                  # hundreds of small products: more threads only wait for each other on a busy box
SRC = (pathlib.Path(jk.__file__).parent / "csrc" / "moe" / "experts_prompt_w4a16.cuh").read_text(encoding="utf-8")
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float64)

_RUNNER = """
#include "experts_prompt_on_host.hpp"
#define PFX_ON_HOST
#define f16_f32 pfx_host::f16_f32
%s
using namespace pfx;
extern "C" int smem_bytes() { return SMEM; }
extern "C" long table_size(int rows, int topk, int experts) { return (long) table_bytes(rows, topk, experts); }
extern "C" void run(const int32_t* ids, const uint16_t* x, long ldx, int rows, int topk, int experts, int K, int I, const uint32_t* w13, const uint8_t* s13, const uint16_t* gs13, const uint32_t* w2,
                    const uint8_t* s2, const uint16_t* gs2, const float* weight, int blocks, void* table, uint16_t* h, uint16_t* y, void* out, long ldo, int wide, long* counts) {
  const Tables tb = tables(table, rows, topk, experts);
  g_copies = g_products16 = 0;
  auto go = [&](unsigned n, int threads, size_t smem, const std::function<void()>& f) { for (unsigned b = 0; b < n; ++b) {} fresh_block(); host_block::launch(n, threads, smem, f); };
  go(1 + (unsigned) (rows + 31) / 32, GROUP_THREADS, 4 * (2 * GROUP_THREADS + 3 * 32), [&] { group_kernel(ids, reinterpret_cast<const uint32_t*>(x), ldx / 2, tb, rows, topk, experts, K); });
  go((unsigned) blocks, THREADS, SMEM, [&] { product_kernel<true, false>(x, ldx, tb.xmax, w13, s13, gs13, tb, weight, h, tb.hmax, topk, K, 2 * I, Beside{}); });
  go((unsigned) blocks, THREADS, SMEM, [&] { product_kernel<false, false>(h, I, tb.hmax, w2, s2, gs2, tb, weight, y, nullptr, topk, I, K, Beside{}); });
  go((unsigned) rows, K / 16, 64, [&] { if (wide) sum_kernel<true>(ids, y, out, ldo, topk, K); else sum_kernel<false>(ids, y, out, ldo, topk, K); });
  counts[0] = g_copies, counts[1] = g_products16, counts[2] = *tb.ntiles;
}
/// The same over two arenas (FORMHP-COLD-BESIDE): the experts from ``first`` on are places of ``b``: {w13, s13, gs13, w2, s2, gs2}. ``experts``: of both.
extern "C" void run2(const int32_t* ids, const uint16_t* x, long ldx, int rows, int topk, int experts, int K, int I, const void* const* a, const void* const* b, int first, const float* weight, int blocks,
                     void* table, uint16_t* h, uint16_t* y, void* out, long ldo, int wide, long* counts) {
  const Tables tb = tables(table, rows, topk, experts);
  g_copies = g_products16 = 0;
  auto go = [&](unsigned n, int threads, size_t smem, const std::function<void()>& f) { fresh_block(); host_block::launch(n, threads, smem, f); };
  auto w = [](const void* p) { return static_cast<const uint32_t*>(p); };
  auto s = [](const void* p) { return static_cast<const uint8_t*>(p); };
  auto g = [](const void* p) { return static_cast<const uint16_t*>(p); };
  go(1 + (unsigned) (rows + 31) / 32, GROUP_THREADS, 4 * (2 * GROUP_THREADS + 3 * 32), [&] { group_kernel(ids, reinterpret_cast<const uint32_t*>(x), ldx / 2, tb, rows, topk, experts, K); });
  go((unsigned) blocks, THREADS, SMEM, [&] { product_kernel<true, true>(x, ldx, tb.xmax, w(a[0]), s(a[1]), g(a[2]), tb, weight, h, tb.hmax, topk, K, 2 * I, Beside{w(b[0]), s(b[1]), g(b[2]), first}); });
  go((unsigned) blocks, THREADS, SMEM, [&] { product_kernel<false, true>(h, I, tb.hmax, w(a[3]), s(a[4]), g(a[5]), tb, weight, y, nullptr, topk, I, K, Beside{w(b[3]), s(b[4]), g(b[5]), first}); });
  go((unsigned) rows, K / 16, 64, [&] { if (wide) sum_kernel<true>(ids, y, out, ldo, topk, K); else sum_kernel<false>(ids, y, out, ldo, topk, K); });
  counts[0] = g_copies, counts[1] = g_products16, counts[2] = *tb.ntiles;
}
"""


def host_text(src: str) -> str:
    """The kernels as the host compiles them: the asm primitives go (experts_prompt_on_host.hpp has them) with their #ifndef, everything else stays word for word."""
    s = src[src.index("namespace pfx {"): src.index("}  // namespace pfx") + len("}  // namespace pfx")]
    for old, new in (("extern __shared__ __align__(16) unsigned char smem[];", "unsigned char* const smem = host_block::B->smem.data();"),
                     ("extern __shared__ int32_t shared_ints[];", "int32_t* const shared_ints = reinterpret_cast<int32_t*>(host_block::B->smem.data());")):
        assert s.count(old) == 1
        s = s.replace(old, new)
    return s


@pytest.fixture(scope="module")
def build(tmp_path_factory):
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("no C++ compiler")
    d, made = tmp_path_factory.mktemp("pfx"), {}

    def make(src: str = SRC, name: str = "k"):
        if src in made:
            return made[src]
        (d / f"{name}.cpp").write_text(_RUNNER % host_text(src))
        p = subprocess.run([cxx, "-std=c++20", "-O2", "-mf16c", "-shared", "-fPIC", "-w", f"-I{pathlib.Path(__file__).parent}", str(d / f"{name}.cpp"), "-o", str(d / f"{name}.so")], capture_output=True, text=True,
                           timeout=600)
        assert p.returncode == 0, p.stderr[-3000:]
        lib = ctypes.CDLL(str(d / f"{name}.so"))
        P, I, G = ctypes.c_void_p, ctypes.c_int, ctypes.c_long
        lib.run.argtypes = [P, P, G, I, I, I, I, I, P, P, P, P, P, P, P, I, P, P, P, P, G, I, P]
        lib.run2.argtypes = [P, P, G, I, I, I, I, I, P, P, I, P, I, P, P, P, P, G, I, P]
        lib.table_size.restype = G
        made[src] = lib
        return lib

    return make


class Problem:
    """``experts`` experts of K -> 2 I -> K and ``rows`` rows with ``topk`` places each: the pairs of this tier where ``counts`` says how many an expert gets, the other places -1."""

    def __init__(self, counts, rows, K=256, I=128, topk=4, seed=7, top=1.0):
        g = torch.Generator().manual_seed(seed)
        e = len(counts)
        self.K, self.I, self.topk, self.rows, self.e = K, I, topk, rows, e
        self.c1, self.c2 = torch.randint(0, 16, (e, 2 * I, K), generator=g, dtype=torch.uint8), torch.randint(0, 16, (e, K, I), generator=g, dtype=torch.uint8)
        # block scales as a checkpoint has them: E4M3 values of the upper range, one of them the largest there is
        lut = torch.arange(0x40, 0x7F, dtype=torch.uint8).view(torch.float8_e4m3fn)
        self.b1, self.b2 = lut[torch.randint(0, 63, (e, 2 * I, K // 16), generator=g)], lut[torch.randint(0, 63, (e, K, I // 16), generator=g)]
        self.g1 = (0.5 + torch.rand(e, generator=g)) * 2e-5 * top
        self.g2 = (0.5 + torch.rand(e, generator=g)) * 2e-5
        self.g1, self.g2 = self.g1.to(torch.bfloat16).float(), self.g2.to(torch.bfloat16).float()
        pack = lambda c: (c[..., 0::2] | c[..., 1::2] << 4).contiguous()  # noqa: E731 -- value 2 j in the low nibble
        self.arena = L.native_to_marlin(L.native_block_from_checkpoint(pack(self.c1), pack(self.c2), self.b1, self.b2, self.g1, self.g2))
        self.x = (torch.randn(rows, K, generator=g) * torch.logspace(-2, 2, rows)[:, None]).to(torch.bfloat16)
        ids = torch.full((rows, topk), -1, dtype=torch.int32)
        for who, n in enumerate(counts):                                                         # an expert at most once a row
            free = [(r, int(torch.nonzero(ids[r] < 0)[0])) for r in torch.randperm(rows, generator=g).tolist() if bool((ids[r] < 0).any())][:n]
            assert len(free) == n, (who, n)
            for r, j in free:
                ids[r, j] = who
        perm = torch.argsort(torch.rand(rows, topk, generator=g), dim=1)
        self.ids = torch.gather(ids, 1, perm).contiguous()
        self.weight = torch.where(self.ids >= 0, 0.05 + torch.rand(rows, topk, generator=g), torch.full((), float("nan"))).contiguous()  # a foreign pair's weight is never read

    def dense(self, c, b, gs):
        return E2M1[c.long()] * b.double().repeat_interleave(16, -1) * gs.double()[:, None, None]

    def want(self, rounded=False):
        """FP64, or with BF16 between the steps as Marlin's caches hold them (``rounded``)."""
        w1, w2 = self.dense(self.c1, self.b1, self.g1), self.dense(self.c2, self.b2, self.g2)
        r = (lambda t: t.to(torch.bfloat16).double()) if rounded else (lambda t: t)
        out, mag = torch.zeros(self.rows, self.K, dtype=torch.float64), torch.zeros(self.rows, self.K, dtype=torch.float64)
        for e in range(self.e):
            i, j = torch.nonzero(self.ids == e, as_tuple=True)
            gu = r(self.x[i].double() @ w1[e].t())
            h = r(gu[:, : self.I] * torch.sigmoid(gu[:, : self.I]) * gu[:, self.I:])
            w = self.weight[i, j].double()[:, None]
            out.index_add_(0, i, r(h @ w2[e].t() * w))
            mag.index_add_(0, i, h.abs() @ w2[e].abs().t() * w)
        return out, mag

    def run(self, lib, blocks=3, wide=True, fill=0xEE):
        n = self.rows * self.topk
        table = np.full(lib.table_size(self.rows, self.topk, self.e) + 32, fill, dtype=np.uint8)
        off = -table.ctypes.data % 16
        grid = lambda *s: torch.full(s, 77.0, dtype=torch.bfloat16)  # noqa: E731
        h, y, out = grid(n, self.I), grid(n, self.K), torch.full((self.rows, self.K), 55.0, dtype=torch.float32 if wide else torch.bfloat16)
        a, counts = self.arena, (ctypes.c_long * 3)()
        lib.run(self.ids.data_ptr(), self.x.data_ptr(), self.K, self.rows, self.topk, self.e, self.K, self.I, a.w13.data_ptr(), a.s13.data_ptr(), a.gs13.data_ptr(), a.w2.data_ptr(), a.s2.data_ptr(),
                a.gs2.data_ptr(), self.weight.data_ptr(), blocks, table.ctypes.data + off, h.data_ptr(), y.data_ptr(), out.data_ptr(), self.K, int(wide), counts)
        dead = (self.ids.reshape(-1) < 0)
        assert bool((h[dead] == 77.0).all()) and bool((y[dead] == 77.0).all()), "a foreign pair's row was written"
        assert int(table[off + lib.table_size(self.rows, self.topk, self.e)]) == fill, "written past the tables"
        return out, list(counts)


def err(got, p, want=None):
    ref, mag = p.want()
    d = (got.double() - ref).abs()
    live = (p.ids >= 0).any(1)
    assert bool((got[~live] == 0).all()) and bool(torch.isfinite(got.double()).all())
    return float((d[live] / mag[live].clamp_min(1e-300)).max()), float(d[live].norm() / ref[live].norm())


def test_the_pairs_come_out_as_the_experts_say(build):
    """Experts with 128, 70, 48, 33, 17, 1 and no pair: whole tiles, tails of every number of groups of 16 rows; two parts of 256 columns, three blocks that share the items."""
    lib = build()
    assert lib.smem_bytes() <= 99 * 1024
    p = Problem([70, 0, 17, 1, 128, 48, 33], rows=140, K=512, I=256)
    got, counts = p.run(lib)
    today, here = err(p.want(rounded=True)[0].float(), p), err(got, p)
    print("worst, relative L2:", here, "with BF16 between the steps (Marlin):", today, "copies, products, tiles:", counts)
    assert counts[2] == 2 + 1 + 1 + 2 + 1 + 1
    assert here[1] < 1.1 * today[1] and here[0] < 1.5 * today[0]
    narrow, _ = p.run(lib, blocks=1, wide=False)
    assert torch.equal(narrow, got.to(torch.bfloat16))                                           # any number of blocks, the same sums


def test_at_the_models_size(build):
    """2560 -> 2 x 640 -> 2560, ten places a row, as the arena of a 3080 is asked in a sub-chunk."""
    lib = build()
    p = Problem([37, 9, 16], rows=40, K=2560, I=640, topk=10)
    got, counts = p.run(lib, blocks=7)
    today, here = err(p.want(rounded=True)[0].float(), p), err(got, p)
    print("worst, relative L2:", here, "Marlin's rounding:", today, counts)
    assert counts[2] == 3 and here[1] < 1.1 * today[1] and here[0] < 1.5 * today[0]
    # the tensor cores compute groups of 16 rows that hold a pair, not whole tiles: 3 + 1 + 1 groups of 16 rows, times the columns / 8 and K / 16 of both products
    assert counts[1] == 5 * (1280 // 8 * 2560 // 16 + 2560 // 8 * 640 // 16)


def test_no_pair_here_is_zero_and_a_bad_row_stays_alone(build):
    lib = build()
    p = Problem([0, 0], rows=33)
    got, counts = p.run(lib)
    assert counts[2] == 0 and bool((got == 0).all())
    p = Problem([40, 3], rows=48)
    clean, _ = p.run(lib)
    row = int(torch.nonzero((p.ids >= 0).any(1))[0])
    p.x[row, 5] = float("nan")
    got, _ = p.run(lib)
    others = torch.arange(48) != row
    assert not bool(torch.isfinite(got[row]).all()) and torch.equal(got[others], clean[others])


def test_a_rows_size_does_not_matter(build):
    """The FP16 sums see |x| < 2 whatever the row's size: a power of two on a row's gate-free part comes out as that power (silu is linear far out, so the rows are compared to the FP64 form)."""
    lib = build()
    p = Problem([48, 20], rows=64)
    p.x[:] = (p.x.float() / p.x.float().abs().amax(1, keepdim=True) * 2.0 ** torch.linspace(-20, 12, 64).round()[:, None]).to(torch.bfloat16)
    got, _ = p.run(lib)
    today, here = err(p.want(rounded=True)[0].float(), p), err(got, p)
    assert here[1] < 1.1 * today[1] and here[0] < 1.6 * today[0]


def loud():
    """Experts whose first weights are 2^11 times the usual: the activations are 10^9 where the rows are 1 - 100, far past FP16 unless each pair's own size is taken."""
    return Problem([70, 0, 17, 1, 128, 48, 33], rows=140, K=512, I=256, top=2.0 ** 11)


def test_a_pairs_activation_is_scaled_by_its_own_size(build):
    p = loud()
    got, _ = p.run(build())
    today, here = err(p.want(rounded=True)[0].float(), p), err(got, p)
    assert float(got.abs().max()) > 1e6 and here[1] < 1.1 * today[1] and here[0] < 1.6 * today[0]


MUTANTS = {
    "the last group of rows forgotten": ("groups = (h.rows + 15) >> 4;", "groups = h.rows >> 4;"),
    "a stage read before its copies are there": ("cp_wait<STAGES - 2>();", "cp_wait<STAGES - 1>();"),
    "scale bytes 1 and 2 not exchanged": ("(part[p][1] >> 1) * 4) >> (8 * (part[p][1] & 1));", "(part[p][1] >> 1) * 4) >> (16 * (part[p][1] & 1));"),
    "the K pairs of a weight word exchanged": ("b[2 * p][1] = mul_f16x2(e2m1_pair(q << 8), s0);", "b[2 * p][1] = mul_f16x2(e2m1_pair(q << 12), s0);"),
    "gate and up exchanged": ("if (GU) v[i] = v[i] / (1.0f + expf(-v[i])) * (acc[m][c + 2][2 * r + i] * f);",
                              "if (GU) v[i] = v[i] * (acc[m][c + 2][2 * r + i] * f / (1.0f + expf(-acc[m][c + 2][2 * r + i] * f)));"),
    "the activation's size taken from the row": ("a.top[r] = own ? xmax[GU ? a.lane[r] / topk : a.lane[r]] : 0u;", "a.top[r] = own ? tb.xmax[a.lane[r] / topk] : 0u;"),
    "a pair's weight of the place before": ("weight[a.lane[r]]", "weight[a.lane[r] ? a.lane[r] - 1 : 0]"),
    "the tiles of three groups on top of those of four": ("cls == 3 ? n4 + (pre[2] & 1023)", "cls == 3 ? n4 - (n4 > 0) + (pre[2] & 1023)"),
    "the next item's rows written over this one's": ("STAGES = 3, HEADS = 3", "STAGES = 3, HEADS = 1"),
    "a foreign pair summed": ("if (ids[r * topk + j] < 0) continue;", "if (ids[r * topk + j] < -1) continue;"),
}


@pytest.mark.parametrize("what", list(MUTANTS))
def test_a_planted_fault_is_caught(build, what):
    old, new = MUTANTS[what]
    assert SRC.count(old) == 1, what
    lib = build(SRC.replace(old, new), "m%d" % list(MUTANTS).index(what))
    p = loud()
    try:
        got, counts = p.run(lib, fill=0)                                                         # a tile nobody wrote has no rows
        here, today = err(got, p), err(p.want(rounded=True)[0].float(), p)
    except AssertionError as exc:
        print(what, "->", str(exc)[:60].replace("\n", " "))
        return
    print(what, here, today)
    assert not (here[1] < 1.1 * today[1] and here[0] < 1.5 * today[0]), what


# ------------------------------------------------------------------------------------------------------------------------------------------------- the driver
@pytest.fixture
def px(monkeypatch, build):
    """formhp_pfexperts over the kernels on the host: the launcher's arguments go to the compiled text."""
    from flliper.jit_kernel import experts_prompt_w4a16 as K
    from flliper.srt.layers.moe import formhp_pfexperts as PX

    lib = build()

    def run(x, arena, ids, weight, table, h, y, out):
        rows, topk, e, k, i = int(x.shape[0]), int(ids.shape[1]), int(arena.w13.shape[0]), int(x.shape[1]), int(arena.w2.shape[1]) * 16
        assert table.numel() >= lib.table_size(rows, topk, e) == K.table_bytes(rows, topk, e) and tuple(h.shape) == (rows * topk, i) and tuple(y.shape) == (rows * topk, k)
        tab = np.zeros(table.numel() + 16, dtype=np.uint8)
        counts = (ctypes.c_long * 3)()
        lib.run(ids.data_ptr(), x.data_ptr(), k, rows, topk, e, k, i, arena.w13.data_ptr(), arena.s13.data_ptr(), arena.gs13.data_ptr(), arena.w2.data_ptr(), arena.s2.data_ptr(), arena.gs2.data_ptr(),
                weight.data_ptr(), 4, tab.ctypes.data + (-tab.ctypes.data % 16), h.data_ptr(), y.data_ptr(), out.data_ptr(), k, int(out.dtype == torch.float32), counts)
        run.calls.append((rows, topk))

    run.calls = []
    monkeypatch.setattr(K, "run", run)
    monkeypatch.setattr(K, "unfit", lambda arena, device: K.unfit_block(arena))
    monkeypatch.delenv(PX.ENV, raising=False)
    monkeypatch.setattr(PX, "MIN_ROWS", 64)
    monkeypatch.setattr(PX, "WIDE_ROWS", 64)                                                     # the problems here are small: each is a wide pass's (the short pass: test_formhp_pfexperts_short_1224)
    PX.reset_for_tests()
    yield PX, run
    PX.reset_for_tests()


def marlin_of(p, spoil=None):
    """What Marlin gives, BF16 between the steps, for any rows over the problem's experts."""
    def f(x, ids, weight):
        q = Problem.__new__(Problem)
        q.__dict__.update(p.__dict__, x=x, ids=ids, weight=weight, rows=int(x.shape[0]), topk=int(ids.shape[1]))
        out = q.want(rounded=True)[0].to(torch.bfloat16)
        return out if spoil is None else spoil(out)
    return f


def timed(monkeypatch, us):
    from flliper.srt.layers import formhp_card_timer as T

    monkeypatch.setattr(T, "TorchCard", lambda device: None)
    seq = iter(us)
    monkeypatch.setattr(T, "launch_us", lambda fn, card, reps=0, warmup=0: next(seq))


def test_the_boot_passes_times_and_a_call_takes_the_faster_one(px, monkeypatch, caplog):
    PX, run = px
    caplog.set_level("INFO")
    p = Problem([4] * 12, rows=40)
    timed(monkeypatch, [900.0, 400.0, 1700.0, 1800.0])                                           # 512: new faster; 1024: Marlin
    assert PX.boot(p.arena, list(range(12)), topk=4, share=0.3, max_rows=1024, marlin=marlin_of(p), device="cpu") is True
    said = caplog.text
    fig = re.search(r"FORMHP-PFEXPERTS self-test PASSED \(rows=600 experts=9 pairs=(\d+) tol_use=([\d.]+) \(Marlin ([\d.]+)\)", said)
    assert fig and int(fig[1]) > 500 and 0.0 < float(fig[2]) < 20.0 and 0.0 < float(fig[3]) < 20.0, said[-1500:]
    assert re.search(r"FORMHP-PFEXPERTS a tier's experts over a sub-chunk, card time: rows=512 .*-> NEW; rows=1024 .*-> Marlin", said)
    assert PX.takes(512) and PX.takes(300) and not PX.takes(1024) and not PX.takes(4096) and not PX.takes(63)
    monkeypatch.setenv(PX.ENV, "1")
    assert PX.takes(4096)
    monkeypatch.setenv(PX.ENV, "0")
    assert not PX.takes(512)


def test_a_verdict_that_is_no(px, monkeypatch, caplog):
    PX, run = px
    p = Problem([4] * 12, rows=40)
    good = PX.K.run
    monkeypatch.setattr(PX.K, "run", lambda *a: (good(*a), a[-1].mul_(1.02)))                     # two per cent off: outside the contract, farther out than Marlin
    assert PX.boot(p.arena, list(range(12)), topk=4, share=0.3, max_rows=2048, marlin=marlin_of(p), device="cpu") is False
    assert "self-test FAILED -> Marlin" in caplog.text and not PX.takes(2048)
    PX.reset_for_tests()

    def broken(*a):
        raise RuntimeError("no compiler")

    monkeypatch.setattr(PX.K, "run", broken)
    assert PX.boot(p.arena, list(range(12)), topk=4, share=0.3, max_rows=2048, marlin=marlin_of(p), device="cpu") is False
    assert "could not be judged (RuntimeError: no compiler) -> Marlin" in caplog.text
    PX.reset_for_tests()
    monkeypatch.setenv(PX.ENV, "0")
    assert PX.boot(p.arena, list(range(12)), topk=4, share=0.3, max_rows=2048, marlin=marlin_of(p), device="cpu") is False and "=0 at the boot" in caplog.text


def test_a_call_and_its_forms(px, monkeypatch):
    PX, run = px
    p = Problem([70, 0, 17, 1, 128, 48, 33], rows=140)
    want = p.want(rounded=True)[0]
    ask = lambda **k: PX.maybe(p.x, p.arena, p.ids, p.weight, **{**dict(out_fp32=False, add=None, scaling=None, inplace=False), **k})  # noqa: E731
    assert ask() is None and not run.calls                                                       # no verdict yet
    PX.PromptState.ok = True
    got = ask()
    assert got.dtype == torch.bfloat16 and got is not p.x and err(got, p)[1] < 1.1 * err(want.float(), p)[1]
    extra = torch.randn(140, p.K)
    wide = ask(out_fp32=True, add=lambda: extra)
    assert wide.dtype == torch.float32 and torch.allclose(wide - extra, ask(out_fp32=True), atol=1e-3, rtol=1e-3)
    assert ask(scaling=0.5) is None and len(run.calls) == 3 and PX.PromptState.calls == 3
    keep = p.x.clone()
    same = ask(inplace=True)
    assert same is p.x and torch.equal(same, got)
    p.x = keep
    monkeypatch.setattr(p.arena, "gs13", None)
    assert ask() is None                                                                         # another expert format


def test_a_kernel_that_raises_in_operation_hands_over_to_marlin(px, monkeypatch, caplog):
    PX, run = px
    p = Problem([70, 0, 17, 1, 128, 48, 33], rows=140)
    PX.PromptState.ok, keep = True, p.x.clone()

    def raises(*a):
        raise RuntimeError("h: not on 16 bytes")

    monkeypatch.setattr(PX.K, "run", raises)
    ask = lambda: PX.maybe(p.x, p.arena, p.ids, p.weight, out_fp32=False, add=None, scaling=None, inplace=True)  # noqa: E731
    assert ask() is None and ask() is None and torch.equal(p.x, keep)
    assert caplog.text.count("FORMHP-PFEXPERTS raised (RuntimeError: h: not on 16 bytes) at 140 rows -> Marlin from here on") == 1 and not PX.takes(140)


def test_a_peers_held_scratch_serves_it(px):
    from flliper.srt.layers.moe.formhp_peer_scratch import PeerPrefillScratch

    PX, run = px
    p = Problem([70, 0, 17, 1, 128, 48, 33], rows=140)
    s = PeerPrefillScratch(140, 4, p.K, p.I, device="cpu")
    PX.PromptState.ok = True
    with s.active():
        a = PX.maybe(p.x, p.arena, p.ids, p.weight, out_fp32=False, add=None, scaling=None, inplace=False)
        b = PX.maybe(p.x, p.arena, p.ids, p.weight, out_fp32=False, add=None, scaling=None, inplace=False)
    assert s.stats == {"hits": 2, "misses": 0} and torch.equal(a, b) and len(PX._HELD) == 1      # both caches out of the held block, one table kept beside it


def test_the_tiers_real_expert_function_goes_there_for_a_prompts_rows_only(px, monkeypatch):
    """MarlinTierExperts -> marlin_masked_moe -> formhp_pfexperts.maybe, as the 5090's window, a 3080's piece, the cold ring and the relieved experts call it (each of them one of these forms)."""
    from flliper.srt import formhp_construct as fc
    from flliper.srt.layers.moe import formhp_marlin_grouped as mg

    PX, run = px
    assert mg.PROMPT_ROWS == 65
    p = Problem([70, 0, 17, 1, 128, 48, 33], rows=300)
    asked = []
    monkeypatch.setattr(mg, "_old_chain", lambda h, a, i, w, plan, *x: asked.append(plan.tokens) or marlin_of(p)(h, i, w))
    tier = fc.MarlinTierExperts(fc.MarlinArenas({0: p.arena}))
    old = tier(0, p.x, p.ids, p.weight)
    assert asked == [300] and not run.calls and old.dtype == torch.float32                      # no verdict: Marlin
    PX.PromptState.ok = True
    got = tier(0, p.x, p.ids, p.weight)
    assert run.calls == [(300, 4)] and asked == [300] and got.dtype == torch.float32 and err(got, p)[1] < 1.1 * err(old, p)[1]
    b16 = tier.call_bf16(0, p.x, p.ids, p.weight)
    assert b16.dtype == torch.bfloat16 and torch.equal(b16, got.to(torch.bfloat16)) and len(run.calls) == 2
    shared = torch.randn(300, p.K).to(torch.bfloat16)
    both = tier.call_add(0, p.x, p.ids, torch.where(p.ids >= 0, p.weight, torch.zeros(())), lambda: shared)
    assert torch.allclose(both, got + shared.float(), atol=1e-3, rtol=1e-3) and len(run.calls) == 3
    tier(0, p.x[:64], p.ids[:64], p.weight[:64])                                                # a decode window's
    monkeypatch.setenv(PX.ENV, "0")
    tier(0, p.x, p.ids, p.weight)
    assert asked == [300, 64, 300] and len(run.calls) == 3


def test_construction_looks_at_filled_places_only(px, monkeypatch, caplog):
    import types

    PX, run = px
    p = Problem([4] * 6, rows=40)
    p.arena.gs13[2] = 0.0                                                                        # a place without an expert
    seen = {}
    monkeypatch.setattr(PX, "boot", lambda arena, slots, **k: seen.update(slots=slots, **k) or True)
    ex = types.SimpleNamespace(arenas=types.SimpleNamespace(blocks={3: None, 0: p.arena}))
    assert PX.at_construction(ex, topk=10, share=0.22, max_rows=2048) is True
    assert seen["slots"] == [0, 1, 3, 4, 5] and seen["topk"] == 10 and seen["max_rows"] == 2048
    assert PX.at_construction(types.SimpleNamespace(), topk=10, share=0.22, max_rows=2048) is None
    monkeypatch.setattr(PX, "boot", lambda *a, **k: 1 / 0)
    assert PX.at_construction(ex, topk=10, share=0.22, max_rows=2048) is None and "could not be looked at (ZeroDivisionError" in caplog.text


def test_the_cold_ring_and_the_relieved_experts_go_there_too(px, monkeypatch):
    """What the 5090's cold stream and a 3080's relief executor call for a block of landed records (formhp_pf_relief._default_tier_fn is formhp_cold_stream's): the same way in."""
    from flliper.srt.layers.moe import formhp_cold_stream as cs
    from flliper.srt.layers.moe import formhp_pf_relief as pr

    PX, run = px
    p = Problem([70, 0, 17, 1, 128, 48, 33], rows=300)
    PX.PromptState.ok = True
    for fn in (cs._default_tier_fn, pr._default_tier_fn):
        run.calls.clear()
        out = fn(p.arena, p.x, p.ids, p.weight)
        assert run.calls == [(300, 4)] and out.dtype == torch.float32 and err(out, p)[1] < 1.1 * err(p.want(rounded=True)[0].float(), p)[1]


def test_construction_with_the_real_classes(px, monkeypatch, caplog):
    """The line of construct_rank on a real tier function, a real arena and a real held scratch: the self-test and the timing run Marlin's call (here its reference) and the new kernel, the scratch
    is not pinned to the boot's stream, a prompt's rows go the new way afterwards."""
    from flliper.srt import formhp_construct as fc
    from flliper.srt.layers.moe import formhp_marlin_grouped as mg
    from flliper.srt.layers.moe.formhp_peer_scratch import PeerPrefillScratch

    PX, run = px
    caplog.set_level("INFO")
    p = Problem([4] * 14, rows=60)
    p.arena.gs2[13] = float("nan")                                                               # an empty place
    monkeypatch.setattr(mg, "_old_chain", lambda h, a, i, w, plan, *x: marlin_of(p)(h, i, torch.where(i >= 0, w, torch.zeros(()))))
    timed(monkeypatch, [900.0, 400.0, 1700.0, 700.0, 3000.0, 1200.0])
    tier, s = fc.MarlinTierExperts(fc.MarlinArenas({0: p.arena})), PeerPrefillScratch(2048, 10, p.K, p.I, device="cpu")
    assert PX.at_construction(tier, topk=10, share=PX.PEER_SHARE, max_rows=2048, scratch=s) is True, PX.PromptState.why
    assert s._stream is None and s.stats["misses"] == 0 and s.stats["hits"] >= 2 and s._piece_ok is False
    assert [c.rows for c in PX.PromptState.cells] == [512, 1024, 2048] and all(c.new for c in PX.PromptState.cells)
    run.calls.clear()
    q = Problem([70, 0, 17, 1, 128, 48, 33], rows=300)
    with s.active():
        tier.arenas.blocks[0] = q.arena
        got = tier(0, q.x, q.ids, q.weight)
    assert run.calls == [(300, 4)] and err(got, q)[1] < 1.1 * err(q.want(rounded=True)[0].float(), q)[1]


def born_without(arena, tail):
    """The arena with its fields in memory of their own, the last ``tail`` places without any: how formhp_va_head leaves the 5090's at its birth. A read there ends the process, as on the card
    (run 10, 23.12.: Xid 13). The two global scales share their page with neighbours and stay readable, with whatever was there."""
    import mmap

    libc, page = ctypes.CDLL(None, use_errno=True), mmap.PAGESIZE
    libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    for name in ("w13", "s13", "w2", "s2"):
        t = getattr(arena, name)
        there = (int(t.shape[0]) - tail) * t[0].numel() * t.element_size()
        off, size = -there % page, t.numel() * t.element_size()
        m = mmap.mmap(-1, (off + size + 2 * page) // page * page)
        new = torch.frombuffer(m, dtype=torch.uint8, count=size, offset=off).view(t.dtype).view(t.shape)
        new.copy_(t)
        assert new.data_ptr() % 16 == 0 and libc.mprotect(new.data_ptr() + there, (size - there + page - 1) // page * page, 0) == 0, ctypes.get_errno()
        setattr(arena, name, new)
    return arena


@pytest.mark.parametrize("known", [True, False])
def test_places_born_without_memory_are_never_read(px, monkeypatch, known):
    """``known`` False is run 10: nobody told the self-test, and it read one."""
    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_va_head as va
    from flliper.srt.layers.moe import formhp_exprec as xp
    from flliper.srt.layers.moe import formhp_marlin_grouped as mg

    PX, _run = px
    p = Problem([4] * 20, rows=60)
    arena = born_without(p.arena, 10)                                                             # the self-test takes every second place of 20: five of them lie in the tail
    if known:
        monkeypatch.setitem(va._TAIL_BY_PTR, int(arena.w13.data_ptr()), 10)
    assert xp.mapped_slots(arena) == (10 if known else 20)
    monkeypatch.setattr(mg, "_old_chain", lambda h, a, i, w, plan, *x: marlin_of(p)(h, i, torch.where(i >= 0, w, torch.zeros(()))))
    timed(monkeypatch, [900.0, 400.0, 1700.0, 700.0, 3000.0, 1200.0])
    tier = fc.MarlinTierExperts(fc.MarlinArenas({0: arena}))
    child = os.fork()
    if child == 0:                                                                                # a fault ends the child alone
        try:
            import resource

            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))                                      # ... and it is meant: no dump of ten gigabytes on the test box's disk
            os._exit(0 if PX.at_construction(tier, topk=10, share=PX.HOST_SHARE, max_rows=2048) is True else 3)
        finally:
            os._exit(4)
    status = os.waitpid(child, 0)[1]
    assert (os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0) if known else (os.WIFSIGNALED(status) and os.WTERMSIG(status) in (7, 11)), status


def test_construct_rank_asks_on_both_sides():
    """construct_rank needs five cards; its two lines are read: the host's behind the cold stream (the arena whole), a peer's behind its held scratch and before the pieces are recorded."""
    from flliper.srt import formhp_construct as fc

    src = pathlib.Path(fc.__file__).read_text(encoding="utf-8")
    body = src[src.index("def construct_rank("):]
    host, peer = body.index("_pxh.at_construction(experts, topk=geo.top_k, share=_pxh.HOST_SHARE"), body.index("_pxp.at_construction(experts, topk=geo.top_k, share=_pxp.PEER_SHARE")
    assert body.index("attach_cold_stream(parts.host") < host < body.index("parts.peer = construct_peer(") < body.index("_pscr.book_peer_scratch(") < peer < body.index("_fzc.attach_peer_zc(parts.peer")


def _nvcc():
    for c in (shutil.which("nvcc"), os.path.join(os.environ.get("CUDA_HOME", ""), "bin", "nvcc"), "/usr/local/cuda/bin/nvcc"):
        if c and os.path.isfile(c):
            return c
    return None


@pytest.mark.skipif(not _nvcc(), reason="needs nvcc (compile only, no device)")
@pytest.mark.parametrize("arch", [(8, 6), (12, 0)])
def test_the_kernels_compile_for_both_cards_without_spilling(arch, tmp_path, monkeypatch):
    """What load_jit gives the compiler on a 3080 and on the 5090: no spills, and registers that leave room for the 256 threads of a block in an SM's 65 536."""
    import tvm_ffi.cpp as cpp
    import tvm_ffi.libinfo as li

    from flliper.jit_kernel import experts_prompt_w4a16 as K
    from flliper.jit_kernel import utils as ju

    got = {}

    class Stop(Exception):
        pass

    def fake(name, **kw):
        got.update(kw)
        raise Stop()

    monkeypatch.setenv("TVM_FFI_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(cpp, "load_inline", fake)
    fn = getattr(K._jit_experts_prompt_module, "__wrapped__", K._jit_experts_prompt_module)
    with ju.override_jit_cuda_arch(*arch), pytest.raises(Stop):
        fn()
    cu = tmp_path / "cuda.cu"
    cu.write_text("\n".join(got["cuda_sources"]) + "\n", encoding="utf-8")
    inc = [li.find_include_path(), li.find_dlpack_include_path()] + list(got.get("extra_include_paths", []))
    cmd = [_nvcc(), "-c", str(cu), "-o", str(tmp_path / "out"), "-Xcompiler", "-fPIC", f"-arch=sm_{arch[0]}{arch[1]}", "-Xptxas", "-v"] + list(got.get("extra_cuda_cflags", [])) + \
        ["-I" + str(pathlib.Path(i).resolve()) for i in inc]
    q = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
    said = q.stdout + q.stderr
    assert q.returncode == 0, said[-3000:]
    assert set(re.findall(r"(\d+) bytes spill", said)) <= {"0"} and "product_kernel" in said and "group_kernel" in said and "sum_kernel" in said
    assert max(int(n) for n in re.findall(r"Used (\d+) registers", said)) * 256 <= 65536


def test_the_switch_is_known_to_the_file_and_the_registry():
    from flliper.srt import formhp_pf2b_switches as sw
    from flliper.srt.environ import envs

    assert "FLLIPER_FORMHP_PFEXPERTS" in sw.NAMES and envs.FLLIPER_FORMHP_PFEXPERTS.get() == "auto"
