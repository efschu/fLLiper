# SPDX-License-Identifier: Apache-2.0
"""formhp-ggufops-1031: the GGUF tier call's small-op chain as four Triton launches (kernel_impl/gguf_fuse.py), bit-identical to the torch chain.

formb225 (GGUF IQ4_XS) GRAPHCLOCK ``host_marlin_ms`` 14.05 against NVFP4's 4.01, 3080 ``compute_layer_us`` 443 against 60: besides the llama.cpp GEMMs one
tier call launched ~50 tiny torch kernels per layer and tier (each a graph node of 2-4 us). Pinned (CPU only: the kernels under TRITON_INTERPRET=1,
the llama.cpp GEMMs as recorders -- the routing, the order of the calls and the arithmetic around them are real):

  * prep / sanitize / ksum equal the old torch chain in exact bits (int views), NaN garbage in the rows the MMQ kernels never write, every form of the
    sum's tail (lane mask, routed scale, shared-expert add as bf16 / fp32, fp32 / bf16 output), an odd hidden width;
  * the SwiGLU equals the old five-op chain within the interpreter's expf (numpy's, not CUDA's -- the card's self-test pins the exact bits) and
    writes +0.0 for a dead lane;
  * the whole tier call (w13 and split gate / up layers, masked and unmasked lanes, with and without MMQ families) fused == old chain, the ``add`` thunk
    runs after the down GEMM and before the sum, and the kernel count falls from >= 40 to <= 8 per call;
  * the switch (``FLLIPER_FORMHP_GGUF_FUSE=0``), a CPU tensor, a failed card self-test and a capture before the verdict keep the old chain.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

from flliper.jit_kernel import gguf_iq_mmq_policy as pol
from flliper.srt.expfmt.kernel_impl import gguf_arena as GA
from flliper.srt.expfmt.kernel_impl import gguf_fuse as F
from flliper.srt.layers.quantization import gguf as fa

IQ3_S, IQ4_NL, IQ4_XS, Q8_0 = 21, 20, 23, 8
H, I, E, T, K = 2560, 640, 150, 8, 10


def _bits(t):
    return F._bits(t)


def _eq(a, b):
    return F._same(a, b)


def _lanes(g, t=T, k=K, e=E, dead=3):
    ids = torch.randint(0, e, (t, k), generator=g, dtype=torch.int64)
    ids[:, ::dead] = -1
    return ids


def test_prep_and_sanitize_bit_identical():
    g = torch.Generator().manual_seed(1)
    ids = _lanes(g)
    for w in (torch.rand((T, K), generator=g), torch.rand((T, K), generator=g).to(torch.bfloat16)):
        w[0, 1] = -0.0
        w[1, 2] = float("nan")
        for with_live in (True, False):
            a, b = F.prep(ids, w, with_live), F._ref_prep(ids, w, with_live)
            for x, y in zip(a, b):
                assert (x is None) == (y is None) and (x is None or _eq(x, y))
        ids32 = ids.to(torch.int32)
        assert _eq(F.prep(ids32, w, True)[1], F._ref_prep(ids32, w, True)[1])
    ex = torch.randint(-1, 300, (157,), generator=g, dtype=torch.int32)
    for npp, bs, ne in ((64, 4, 150), (0, 4, 150), (628, 4, 150), (4096, 128, 91)):
        n = torch.tensor([npp], dtype=torch.int32)
        assert _eq(F.sanitize(ex, n, bs, ne), F._ref_sanitize(ex, n, bs, ne)), (npp, bs, ne)


@pytest.mark.parametrize("mask", [True, False])
@pytest.mark.parametrize("rsf", [None, 2.5])
@pytest.mark.parametrize("add", [None, "bf16", "f32"])
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
def test_ksum_bit_identical_to_the_torch_chain(mask, rsf, add, out_dtype):
    if add is not None and out_dtype != torch.float32:
        pytest.skip("an add needs the fp32 host total (masked_moe raises otherwise)")
    g = torch.Generator().manual_seed(2)
    t, k, hid = 5, 10, 130  # odd width: the tail block of the program
    ids = _lanes(g, t, k, 40)
    live_ids = torch.where(ids >= 0, ids, -1).to(torch.int32).contiguous() if mask else None
    y = torch.randn((t * k, hid), generator=g) * 3.0
    if mask:
        y[ids.reshape(-1) < 0] = float("nan")  # the unwritten rows of skipped lanes: anything
    w = torch.where(ids >= 0, torch.rand((t, k), generator=g), torch.zeros(())).contiguous()
    w[2, 4] = float(torch.finfo(torch.float32).tiny) / 4  # a denormal weight: no flush to zero
    a = {None: None, "bf16": torch.randn((t, hid), generator=g).to(torch.bfloat16), "f32": torch.randn((t, hid), generator=g)}[add]
    got = F.ksum(y, w, live_ids, t, k, rsf, a, out_dtype)
    if out_dtype == torch.bfloat16:
        # the interpreter truncates fp32 -> bf16 (the card's ``cvt.rn.bf16x2.f32`` rounds to nearest even, pinned in the compile test): compare the
        # fp32 sum bit for bit, and the cast against truncation
        f32 = F._ref_ksum(y, w, live_ids, t, k, rsf, a, torch.float32)
        ref = (f32.view(torch.int32) & -65536).view(torch.float32).to(torch.bfloat16)
    else:
        ref = F._ref_ksum(y, w, live_ids, t, k, rsf, a, out_dtype)
    assert got.dtype == out_dtype and _eq(got, ref)


def test_swiglu_matches_the_five_op_chain_and_zeroes_dead_lanes():
    g = torch.Generator().manual_seed(3)
    gu = torch.randn((T * K, 2 * I), generator=g) * 4.0
    edge = torch.tensor([0.0, -0.0, 88.0, -87.0, -100.0, 100.0, float("inf"), float("-inf"), float("nan"), 1e-30], dtype=torch.float32)
    gu[: edge.numel(), :I] = edge.view(-1, 1)
    ids = _lanes(g)
    live_ids = torch.where(ids >= 0, ids, -1).to(torch.int32).contiguous()
    for lv in (None, live_ids):
        got, ref = F.swiglu(gu, I, lv), F._ref_swiglu(gu, I, lv)
        assert got.shape == (T * K, I) and got.dtype == torch.float32
        # the interpreter's expf is numpy's: finite values within an ulp or two; non-finite classes and dead lanes exactly
        fin = torch.isfinite(ref)
        assert torch.equal(torch.isnan(got), torch.isnan(ref)) and torch.equal(torch.isinf(got), torch.isinf(ref))
        assert torch.allclose(got[fin], ref[fin], rtol=4e-7, atol=0.0)
    dead = (live_ids.reshape(-1) < 0)
    assert dead.any() and _eq(F.swiglu(gu, I, live_ids)[dead], torch.zeros((int(dead.sum()), I)))
    assert torch.equal(_bits(F.swiglu(gu, I, live_ids)[dead]), torch.zeros((int(dead.sum()), I), dtype=torch.int32))  # +0.0, not -0.0


# ---- the whole tier call -------------------------------------------------------------------------------------------------------------------


import contextlib

_ACTIVE = [None]


@contextlib.contextmanager
def _quiet():
    """Ops issued inside (a stand-in kernel, or the interpreter running a Triton kernel as python) are not launches of the code under test."""
    c = _ACTIVE[0]
    prev = None if c is None else c.paused
    if c is not None:
        c.paused = True
    try:
        yield
    finally:
        if c is not None:
            c.paused = prev


class _Count(torch.utils._python_dispatch.TorchDispatchMode):
    """Counts the aten ops that launch a kernel (no views, no pure allocations)."""

    ALLOC = {"aten::empty.memory_format", "aten::empty_strided", "aten::empty_like", "aten::new_empty", "aten::resize_", "aten::detach"}

    def __init__(self):
        super().__init__()
        self.n = 0
        self.ops = []
        self.paused = False

    def __enter__(self):
        _ACTIVE[0] = self
        return super().__enter__()

    def __exit__(self, *a):
        _ACTIVE[0] = None
        return super().__exit__(*a)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        sch = func._schema
        is_view = any(r.alias_info is not None and not r.alias_info.is_write for r in sch.returns)
        if not self.paused and not is_view and str(func) not in self.ALLOC:
            self.n += 1
            self.ops.append(str(func))
        return func(*args, **(kwargs or {}))


@pytest.fixture
def ready(monkeypatch):
    monkeypatch.setattr(fa, "_iq_mmq_ready", lambda t: int(t) in pol.IQ_MMQ_TYPES)
    for k in ("FLLIPER_FORMHP_GGUF_DECODE_MMQ", "FLLIPER_FORMHP_GGUF_LANE_SKIP", "FLLIPER_FORMHP_GGUF_FUSE"):
        monkeypatch.delenv(k, raising=False)


def _block(t13=IQ3_S, t2=IQ4_NL, S=6, split=False, t3=None):
    t3 = t13 if t3 is None else t3
    w2 = torch.zeros((S, H, GA._rb(t2, I)), dtype=torch.uint8)
    if split:
        return GA.GgufArenaBlock(w2=w2, t1=t13, t3=t3, t2=t2, w1=torch.zeros((S, I, GA._rb(t13, H)), dtype=torch.uint8),
                                 w3=torch.zeros((S, I, GA._rb(t3, H)), dtype=torch.uint8))
    return GA.GgufArenaBlock(w2=w2, t1=t13, t3=t13, t2=t2, w13=torch.zeros((S, 2 * I, GA._rb(t13, H)), dtype=torch.uint8))


def _recorders(monkeypatch, seed=0):
    """The llama.cpp kernels as deterministic stand-ins: every row gets a value from (rows, row index); skipped lanes' rows (a lane whose id in the routing the
    kernel aligned on is -1) stay NaN -- exactly what the MMQ kernels leave in them."""
    calls = []
    counters = {"align": 0}

    def fill(rows_n, rows, dead):
        g = torch.Generator().manual_seed(seed + rows)
        v = torch.randn((rows_n, rows), generator=g)
        if dead is not None:
            v[dead] = float("nan")
        return v

    def vec(x, w, ids, top_k, t, rows, tokens):
        calls.append("mmvq")
        with _quiet():
            return fill(tokens * top_k, rows, None)

    class _Iq:
        @staticmethod
        def moe_a8(x, w, st, ex, n, t, rows, top_k, tokens):
            calls.append("iq_mmq")
            with _quiet():
                return fill(tokens * top_k, rows, _Iq.dead)

        dead = None

    def aligned(self, block):
        counters["align"] += 1
        with _quiet():
            _Iq.dead = (self.ids_live.reshape(-1) < 0) if self.skipped else None
            res = (torch.zeros(4, dtype=torch.int32), torch.zeros(1, dtype=torch.int32), torch.zeros(1, dtype=torch.int32))
            ex, npp = torch.zeros(157, dtype=torch.int32), torch.zeros(1, dtype=torch.int32)
        if self.fused:
            F.sanitize(ex, npp, 4, E)  # the sanitiser launch of the real aligned()
        return res

    monkeypatch.setattr(fa, "ggml_moe_a8_vec", vec, raising=False)
    monkeypatch.setattr(fa, "_iq_mmq_mod", _Iq)
    monkeypatch.setattr(GA._Routing, "aligned", aligned)
    return calls, counters


def _call(monkeypatch, blk, fused, ids, w, x, **kw):
    monkeypatch.setattr(F, "fuse_active", lambda device: fused)
    with _Count() as c:
        out = GA.masked_moe(x, blk, ids, w, **kw)
    return out, c


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("dead", [0, 3, 1])  # 0: every lane live, 3: every third lane dead, 1: every lane dead
def test_tier_call_fused_equals_old_chain(ready, monkeypatch, split, dead):
    calls, _ = _recorders(monkeypatch)
    blk = _block(split=split)
    g = torch.Generator().manual_seed(5)
    ids = torch.randint(0, blk.num_experts, (T, K), generator=g)
    if dead:
        ids[:, ::dead] = -1
    w = torch.rand((T, K), generator=g)
    x = torch.randn((T, H), generator=g).to(torch.bfloat16)
    sh = torch.randn((T, H), generator=g).to(torch.bfloat16)
    for kw in (dict(out_fp32=True), dict(out_fp32=True, routed_scaling_factor=1.5), dict(out_fp32=True, add=sh),
               dict(out_fp32=True, add=lambda: sh, routed_scaling_factor=2.0), dict(out_fp32=False)):
        old, _ = _call(monkeypatch, blk, False, ids, w, x, **kw)
        new, _ = _call(monkeypatch, blk, True, ids, w, x, **kw)
        assert new.dtype == old.dtype and new.shape == old.shape
        tol = dict(rtol=2e-6, atol=1e-6) if new.dtype == torch.float32 else dict(rtol=1.6e-2, atol=1e-2)  # bf16: the interpreter truncates the cast
        assert torch.allclose(new.float(), old.float(), **tol), kw  # interpreter expf: <= 1 ulp inside SwiGLU


def test_add_thunk_runs_after_the_down_gemm_before_the_sum(ready, monkeypatch):
    calls, _ = _recorders(monkeypatch)
    order = []
    base = F.ksum
    monkeypatch.setattr(F, "ksum", lambda *a, **k: (order.append("ksum"), base(*a, **k))[1])
    blk = _block()
    ids = torch.zeros((T, K), dtype=torch.int64)
    ids[:, 1] = -1

    def thunk():
        order.append(f"thunk after {len(calls)} gemms")
        return None

    _call(monkeypatch, blk, True, ids, torch.ones((T, K)), torch.zeros((T, H), dtype=torch.bfloat16), out_fp32=True, add=thunk)
    assert order == ["thunk after 2 gemms", "ksum"], order  # gate+up, down; then the epilog (Marlin lean: GEMM2 -> after_gemms -> epilog)


def test_kernel_count_falls_from_55_to_8(ready, monkeypatch):
    calls, counters = _recorders(monkeypatch)
    blk = _block()
    g = torch.Generator().manual_seed(6)
    ids = torch.randint(0, blk.num_experts, (T, K), generator=g)
    ids[:, ::3] = -1
    w = torch.rand((T, K), generator=g)
    x = torch.randn((T, H), generator=g).to(torch.bfloat16)
    sh = torch.randn((T, H), generator=g).to(torch.bfloat16)
    launches = []

    def wrap(name):
        f = getattr(F, name)

        def run(*a, **k):
            launches.append(name)
            with _quiet():
                return f(*a, **k)

        monkeypatch.setattr(F, name, run)

    for name in ("prep", "sanitize", "swiglu", "ksum"):
        wrap(name)
    monkeypatch.setattr(F, "fuse_active", lambda device: False)
    with _Count() as c_old:
        old = GA.masked_moe(x, blk, ids, w, out_fp32=True, add=sh, routed_scaling_factor=1.5)
    # two aligned() calls (gate+up, down): the align kernel + the old sanitiser's 6 ops (arange, mul, >=, >=, |, masked_fill) each
    n_old = c_old.n + 2 * (1 + 6)
    assert launches == []
    monkeypatch.setattr(F, "fuse_active", lambda device: True)
    with _Count() as c_new:
        new = GA.masked_moe(x, blk, ids, w, out_fp32=True, add=sh, routed_scaling_factor=1.5)
    n_new = c_new.n + len(launches) + 2  # torch ops + the Triton launches + the two align kernels (the stand-in aligned() launches the real sanitiser)
    print("kernels per tier call (torch ops + launches, align counted): old", n_old, "new", n_new, "launches", launches, "other ops", c_new.ops)
    assert n_old >= 40, (n_old, c_old.ops)
    assert n_new <= 8, (n_new, launches, c_new.ops)  # x.float() (bf16 wire), prep, 2 x (align + sanitise), swiglu, ksum
    assert torch.allclose(new, old, rtol=2e-6, atol=1e-6)


def test_switch_cpu_failed_selftest_and_capture_keep_the_old_chain(monkeypatch):
    dev = torch.device("cuda", 0)
    F.reset_state()
    try:
        monkeypatch.setenv("FLLIPER_FORMHP_GGUF_FUSE", "0")
        assert not F.fuse_env_on() and not F.fuse_active(dev)
        monkeypatch.delenv("FLLIPER_FORMHP_GGUF_FUSE")
        assert F.fuse_env_on() and not F.fuse_active(torch.device("cpu"))
        F._STATE[0] = "swiglu(mask=False) differs at [[3, 4]]"  # a failed self-test of that card
        assert not F.fuse_active(dev)
        F._STATE[0] = "ok"
        assert F.fuse_active(dev)
        F.reset_state()
        monkeypatch.setattr(F, "_capturing", lambda: True)  # no verdict yet, inside a capture: the old chain
        assert not F.fuse_active(dev)
    finally:
        F.reset_state()


def test_empty_and_ragged_calls_take_the_old_chain(ready, monkeypatch):
    _recorders(monkeypatch)
    monkeypatch.setattr(F, "fuse_active", lambda d: (_ for _ in ()).throw(AssertionError("must not be asked")))
    out = GA.masked_moe(torch.zeros((0, H), dtype=torch.bfloat16), _block(t13=IQ4_XS), torch.zeros((0, K), dtype=torch.int64), torch.zeros((0, K)),
                        out_fp32=True)
    assert out.shape == (0, H)
