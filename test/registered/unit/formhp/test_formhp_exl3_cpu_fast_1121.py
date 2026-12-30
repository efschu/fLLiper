# SPDX-License-Identifier: Apache-2.0
"""formhp-exl3-1121 (cpu fast): ExLlamaV3's own CPU MoE kernels behind the CPU tier's external-row contract
(expfmt/csrc/formhp_exl3_cpu_fast.cpp over the unmodified copy in csrc/third_party/exllamav3; kernel_impl/exl3_cpu.py).

FINDING boot X3A15 (21.11.): after a long prefill the decode ran its cold lookups (the room's lent experts) on the
scalar kernel -- 2 to 18 s a round, 3.4-3.9 tok/s for 55 s and 150 s. Measured on the rig's host (Ryzen 5950X, AVX2): the scalar
kernel 6-20 ms a lookup, ExLlamaV3's kernel 0.3-0.5 ms on one thread.

Pinned (CPU; the library is built once per source hash by the session fixture -- about three minutes the first time):
  * one expert against the float64 oracle within the int8-activation bound (5e-2; measured 1.2e-2 .. 1.5e-2), at the model's geometry
    and at a layer of other rates; finite; close to the scalar kernel; at least 5 times faster than it;
  * a token row's numbers do not depend on its group, a row range does not depend on the split (ranges that cut a 128-block too);
  * the shim computes what ExLlamaV3's own forward computes (its Python extension, when built on this host);
  * limits by name: mul1 only (another codebook keeps the scalar kernel), switched off, NOT BUILT (a server process never builds);
  * under an EXL3 boot the tier registers the fast kernel, says so, and its pools are bit-equal to the single-thread driver;
    the prefill share of the stage stays off.
"""

from __future__ import annotations

import ctypes
import os
import sys
import time

import numpy as np
import pytest
import torch

from flliper.srt.expfmt.descriptor import FormatStageRefused
from flliper.srt.expfmt.kernel_impl import exl3_arena as XA
from flliper.srt.expfmt.kernel_impl import exl3_cpu as XC
from flliper.srt.expfmt.kernel_impl import exl3_rows as XR

from test_formhp_exl3_cpu_1121 import _oracle, exl3_boot  # noqa: F401  (the tiny EXL3 boot)

EXT_DIR = os.environ.get("FLLIPER_EXL3_EXT_DIR", "ExLlamaV3")


@pytest.fixture(scope="session")
def fast_built():
    try:
        return XC.build_fast_library()
    except FormatStageRefused as exc:
        pytest.skip(f"the fast kernel cannot be built on this host: {exc}")


@pytest.fixture(autouse=True)
def fast(fast_built, monkeypatch):
    monkeypatch.setenv(XC.ENV_FAST, "1")
    XC._reset_fast_for_tests()
    if XC.fast_lib() is None:
        pytest.skip(f"the fast kernel does not serve here: {XC.fast_why()}")
    yield XC.fast_lib()
    XC._reset_fast_for_tests()


@pytest.mark.parametrize("geo", [(256, 128, 4, 4), (384, 128, 3, 5), (2560, 640, 4, 4)])
def test_one_expert_against_the_float64_oracle_within_the_int8_bound_and_any_token_grouping(geo):
    h, i, k13, k2 = geo
    g = torch.Generator().manual_seed(h + k13)
    e = XC.synthetic_rows(h, i, k13, k2, g)
    x = (torch.randn(9, h, generator=g) * 0.6).to(torch.bfloat16).float()          # 9 rows: groups of 4 + 4 + 1 inside
    out = XC.expert_forward(e, x, fast=True)
    ref = _oracle(e, x)
    rel = float((out.double() - ref).norm() / ref.norm())
    assert torch.isfinite(out).all() and 1e-4 < rel < XC.FAST_BOUND, rel               # int8 activations: not the fp32 kernel's 1e-6
    slow = XC.expert_forward(e, x, fast=False)
    assert float((out - slow).norm() / slow.norm()) < XC.FAST_BOUND
    for t in range(9):
        assert torch.equal(XC.expert_forward(e, x[t:t + 1], fast=True).view(torch.int32), out[t:t + 1].view(torch.int32)), t
    assert XC.expert_forward(e, x).equal(out)                                          # the default before any registration: the fast kernel


def test_any_row_split_gives_the_same_bits(fast):
    h, i, k13, k2 = 384, 256, 4, 3
    g = torch.Generator().manual_seed(5)
    e = XC.synthetic_rows(h, i, k13, k2, g)
    XC.configure(h, i)
    nt = 5
    x = (torch.randn(nt, h, generator=g) * 0.6).to(torch.bfloat16).float().contiguous()
    gu, down = e.gu.contiguous(), e.down.contiguous()
    tg, td = XC.type_byte(k13, "mul1", False), XC.type_byte(k2, "mul1", True)
    X = (ctypes.c_void_p * nt)(*[x.data_ptr() + t * h * 4 for t in range(nt)])

    def gate_up(cuts):
        ff = torch.full((nt, i), 7.0)
        F = (ctypes.c_void_p * nt)(*[ff.data_ptr() + t * i * 4 for t in range(nt)])
        for a, b in zip(cuts[:-1], cuts[1:]):
            assert fast.fexl3f_gu_rows(tg, gu.data_ptr(), 0, tg, gu.data_ptr(), 0, h, X, nt, F, a, b, 0) == 0
        return ff

    whole = gate_up([0, i])
    for cuts in ([0, 128, i], [0, 100, 130, i], [0, 1, 255, i]):                        # block edges, and cuts inside a block
        assert torch.equal(gate_up(cuts).view(torch.int32), whole.view(torch.int32)), cuts
    part = gate_up([128, i])                                                            # a range writes ITS rows only
    assert bool((part[:, :128] == 7.0).all()) and torch.equal(part[:, 128:], whole[:, 128:])
    Fp = (ctypes.c_void_p * nt)(*[whole.data_ptr() + t * i * 4 for t in range(nt)])

    def down_rows(cuts, scale=1.0):
        oo = torch.zeros((nt, h))
        O = (ctypes.c_void_p * nt)(*[oo.data_ptr() + t * h * 4 for t in range(nt)])
        for a, b in zip(cuts[:-1], cuts[1:]):
            assert fast.fexl3f_rows_dot(td, down.data_ptr(), 0, i, Fp, nt, O, a, b, scale, 0) == 0
        return oo

    d = down_rows([0, h])
    assert torch.equal(down_rows([0, 128, 300, h]).view(torch.int32), d.view(torch.int32))
    assert torch.equal(d.view(torch.int32), XC.expert_forward(e, x, fast=True).view(torch.int32))
    assert torch.equal(down_rows([0, h], scale=0.5), d * 0.5)                           # the routing weight is a plain scale
    assert fast.fexl3f_gu_rows(tg, gu.data_ptr(), 0, tg, gu.data_ptr(), 0, h, X, nt, Fp, 5, 5, 0) == 0     # an empty range: nothing
    assert fast.fexl3f_gu_rows(tg, gu.data_ptr(), 0, tg, gu.data_ptr(), 0, h, X, nt, Fp, 0, i + 1, 0) == -1


def test_the_real_geometry_is_at_least_five_times_faster_than_the_scalar_kernel():
    h, i = 2560, 640
    g = torch.Generator().manual_seed(11)
    e = XC.synthetic_rows(h, i, 4, 4, g)
    x = (torch.randn(4, h, generator=g) * 0.6).to(torch.bfloat16).float()

    def best(fast_, n):
        XC.expert_forward(e, x, fast=fast_)
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            XC.expert_forward(e, x, fast=fast_)
            ts.append(time.perf_counter() - t0)
        return min(ts)

    tf, ts_ = best(True, 5), best(False, 2)
    print(f"\nEXL3-CPU 2560->640 K4, 4 tokens, one thread: fast {tf * 1e3:.2f} ms ({tf * 1e6 / 4:.0f} us a lookup), scalar {ts_ * 1e3:.1f} ms "
          f"({ts_ / tf:.0f}x)")
    assert tf * 5 < ts_, (tf, ts_)


def test_the_shim_computes_what_exllamav3s_own_forward_computes():
    """The vendored kernels through the row contract against ExLlamaV3's own driver (its Python extension): one expert a token,
    weight 1 -- the same preparation, the same tiles, the same output transform."""
    if EXT_DIR not in sys.path:
        sys.path.insert(0, EXT_DIR)
    try:
        import exllamav3_ext as m  # type: ignore
    except Exception:  # noqa: BLE001
        pytest.skip("the ExLlamaV3 extension is not built on this host")
    if not callable(getattr(m, "exl3_moe_cpu_forward", None)):
        pytest.skip("this ExLlamaV3 build has no CPU MoE kernel")
    h, i, k = 512, 256, 4
    g = torch.Generator().manual_seed(3)
    E = 3

    def proj(k_in, n_out):
        tr = torch.randint(-32768, 32768, (k_in // 16, n_out // 16, 16 * k), generator=g, dtype=torch.int32).to(torch.int16)
        su = ((torch.rand(k_in, generator=g) * 0.5 + 0.75) * torch.where(torch.rand(k_in, generator=g) < 0.5, -1.0, 1.0)).to(torch.float16)
        sv = ((torch.rand(n_out, generator=g) * 0.02 + 0.01) * torch.where(torch.rand(n_out, generator=g) < 0.5, -1.0, 1.0)).to(torch.float16)
        return XA.projection(tr, su, sv, "mul1")

    experts = [(proj(h, i), proj(h, i), proj(i, h)) for _ in range(E)]
    parts = [[XA.projection_parts(p)[:3] for p in ex] for ex in experts]
    args = [[parts[e][pi][si].contiguous().clone() for e in range(E)] for pi in range(3) for si in range(3)]
    handle = m.exl3_moe_cpu_make_layer(*args, [], [], [], 0, 0.0, 0)
    try:
        x = (torch.randn((6, h), generator=g) * 0.5).to(torch.float16)
        sel = torch.tensor([[0], [1], [2], [0], [1], [0]], dtype=torch.int64)
        w = torch.ones((6, 1), dtype=torch.float16)
        theirs = torch.zeros((6, h), dtype=torch.float32)
        m.exl3_moe_cpu_forward(handle, x, sel, w, theirs, 1)
    finally:
        m.exl3_moe_cpu_free_layer(handle)
    for e in range(E):
        rows = (sel[:, 0] == e).nonzero().reshape(-1)
        ours = XC.expert_forward(XR.rows_from_projections(*experts[e]), x[rows].float(), fast=True)
        rel = float((ours - theirs[rows]).norm() / theirs[rows].norm())
        assert rel < 1e-5, (e, rel)


def test_limits_by_name(fast_built, monkeypatch):
    g = torch.Generator().manual_seed(2)
    e = XC.synthetic_rows(256, 128, 4, 4, g, "mcg")
    x = torch.randn(2, 256, generator=g)
    assert XC.use_fast("mul1") and not XC.use_fast("mcg") and not XC.use_fast("3inst")
    with pytest.raises(FormatStageRefused, match="does not serve this expert"):
        XC.expert_forward(e, x, fast=True)
    assert torch.isfinite(XC.expert_forward(e, x)).all()                               # mcg: the scalar kernel by itself
    F = XC.fast_lib()
    assert F.fexl3f_row_bytes(XC.type_byte(4, "mcg", False), 256) == -1 and F.fexl3f_row_bytes(XC.type_byte(4, "mul1", False), 256) > 0
    assert XC.run_bytes(256, 128, 4, 4) == (2 * 128 * F.fexl3f_row_bytes(XC.type_byte(4, "mul1", False), 256),
                                            256 * F.fexl3f_row_bytes(XC.type_byte(4, "mul1", True), 128))    # the scalar kernel's rows
    # switched off
    monkeypatch.setenv(XC.ENV_FAST, "0")
    XC._reset_fast_for_tests()
    assert XC.fast_lib() is None and "switched off" in XC.fast_why() and not XC.use_fast()
    ok, why = XC.selftest()
    assert ok and "scalar kernel (fast: switched off" in why and "bound 1e-04" in why
    # NOT BUILT: a server process never compiles -- one named line with the command, the scalar kernel serves
    monkeypatch.setenv(XC.ENV_FAST, "1")
    XC._reset_fast_for_tests()
    monkeypatch.setattr(XC, "fast_library_path", lambda: os.path.join(os.path.dirname(fast_built), "formhp_exl3_cpu_fast_nichtda.so"))
    monkeypatch.setattr(XC, "build_fast_library", lambda *a, **k: pytest.fail("a lookup of the fast kernel must never build it"))
    assert XC.fast_lib() is None and "not built" in XC.fast_why() and "exl3_cpu build-fast" in XC.fast_why()
    ok, why = XC.selftest()
    assert ok and "scalar kernel (fast: not built" in why
    monkeypatch.undo()
    XC._reset_fast_for_tests()
    assert os.path.basename(XC.fast_library_path()).startswith("formhp_exl3_cpu_fast_") and XC.fast_library_path() == fast_built


def test_under_an_exl3_boot_the_tier_registers_the_fast_kernel_and_its_pools_equal_the_single_thread_driver(exl3_boot, monkeypatch):  # noqa: F811
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
    from flliper.srt.layers.moe import formhp_cpu_tier as ct
    from flliper.srt.layers.moe import formhp_prefill_cpu_split

    if not k.cpu_has_avx2():
        pytest.skip("host without AVX2: the tier engine does not run here")
    monkeypatch.setenv(XC.ENV_FAST, "1")                      # (the scalar file's autouse fixture set 0 for the imported boot fixture)
    XC._reset_fast_for_tests()
    k._reset_tier_kernel_for_tests()
    h, i, kk = exl3_boot
    assert k.tier_kernel() == k.KERNEL_EXT
    why = k.tier_kernel_why()
    assert "exl3 selftest=PASSED" in why and "fast kernel (ExLlamaV3 CPU kernels" in why and "bound 5e-02" in why, why
    assert XC.active_kernel() == "fast"
    assert k.tier_can_prefill() is False and formhp_prefill_cpu_split.split_enabled() is False     # the prefill share stays off
    g = torch.Generator().manual_seed(9)
    experts = [XC.synthetic_rows(h, i, kk, kk, g) for _ in range(3)]
    with ct.CpuTier(threads_per_ccd=2) as tier:
        ok, why = ct.arith_selftest(tier)
        assert ok and "ext exl3" in why, why
        placed = tier.place(experts)
        for nt in (1, 5, 9):
            x = (torch.randn(nt, h, generator=g) * 0.6).to(torch.bfloat16).float()
            got = tier.run([(p, x) for p in placed])
            for e, y in zip(experts, got):
                assert torch.equal(y.view(torch.int32), XC.expert_forward(e, x).view(torch.int32))       # pools == the driver, bit for bit
                ref = _oracle(e, x)
                assert float((y.double() - ref).norm() / ref.norm()) < XC.FAST_BOUND


def test_the_engine_cuts_an_exl3_expert_at_its_row_blocks(exl3_boot, monkeypatch):  # noqa: F811
    """FINDING 21.11.: the tier engine's stealing run cut an expert into 48-KiB chunks -- 19 gate/up rows and 152 down rows of an EXL3
    expert at the real geometry --, and both EXL3 kernels compute whole 128-row blocks per range: a gate/up block was computed ~7
    times, a down block twice. A registered external kernel names its row block (``formhp_set_ext_row_align``); the stealing cut and the byte-balanced
    split then cut external items at block edges. Another external kernel (GGUF) registers with block 1 as before."""
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k

    if not k.cpu_has_avx2():
        pytest.skip("host without AVX2: the tier engine does not run here")
    monkeypatch.setenv(XC.ENV_FAST, "1")
    XC._reset_fast_for_tests()
    k._reset_tier_kernel_for_tests()
    assert k.tier_kernel() == k.KERNEL_EXT
    L = k.lib()
    assert L.formhp_ext_row_align() == XC.ROW_BLOCK == 128
    h, i, kk = 2560, 640, 4
    XC.configure(h, i)                                         # the row bytes of a format word follow the configured geometry
    g = torch.Generator().manual_seed(13)
    e = XC.synthetic_rows(h, i, kk, kk, g)
    it = k.Item(gu=e.gu.data_ptr(), down=e.down.data_ptr(), x=None, out=None, sg=1.0, su=1.0, sd=1.0, n_embd=h, n_ff=i, nt=1, pad=int(e.fmt_word))
    buf = (ctypes.c_int * 512)()

    def cut(phase, chunk):
        n = L.formhp_steal_cut(ctypes.byref(it), phase, chunk, buf, 256)
        assert n > 0
        return [(buf[2 * j], buf[2 * j + 1]) for j in range(n)]

    for phase, rows in ((0, i), (1, h)):
        for chunk in (48 << 10, 4 << 10, 1 << 20):
            sl = cut(phase, chunk)
            assert sl[0][0] == 0 and sl[-1][1] == rows and all(a[1] == b[0] for a, b in zip(sl, sl[1:]))
            assert all(r0 % 128 == 0 and (r1 % 128 == 0 or r1 == rows) for r0, r1 in sl), (phase, chunk, sl[:4])
    assert len(cut(0, 48 << 10)) == 5 and len(cut(1, 48 << 10)) == 20        # 640 / 128 and 2560 / 128: one block a chunk
    # the byte-balanced split of three consumers cuts at block edges too
    shares = (ctypes.c_double * 3)(1.0, 1.0, 1.0)
    counts = (ctypes.c_int * 3)()
    out = (ctypes.c_int * 96)()
    for phase in (0, 1):
        n = L.formhp_plan_split(ctypes.byref(it), 1, phase, shares, 3, counts, out, 32)
        assert n >= 1 and all(out[3 * j + 1] % 128 == 0 and out[3 * j + 2] % 128 == 0 for j in range(n))
    # without a block (another external kernel registers): the old cut -- 48 KiB over 2 x 1290 B a gate/up row pair = 19 rows a chunk,
    # 34 chunks over 5 blocks (each block computed ~7 times), 152 rows a down chunk
    L.formhp_set_ext_row_align(1)
    assert cut(0, 48 << 10)[0] == (0, 19) and len(cut(0, 48 << 10)) == 34 and cut(1, 48 << 10)[0] == (0, 152)
    L.formhp_set_ext_row_align(XC.ROW_BLOCK)
