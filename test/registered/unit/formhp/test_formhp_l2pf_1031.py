# SPDX-License-Identifier: Apache-2.0
"""formhp-d1overlap-1031 (D1b, FORMHP-L2PF): the next layer's dense weights into L2 on a side stream (srt/formhp_l2pf.py, jit_kernel/csrc/l2_prefetch.cuh).

CPU tests, no card:

* switches: default ON, the Notaus, the budget (a third of L2 / FLLIPER_FORMHP_L2PF_MIB);
* WHICH bytes (``plan_ranges``, pure arithmetic): the layer's tensors in order, routed experts / small / foreign-card / non-contiguous / duplicate tensors skipped, the last
  range cut at the budget, 16-byte alignment, at most MAX_RANGES;
* the fork discipline with fake streams and a fake kernel: a fork after every window but the last (the ranges of the NEXT ordinal), ONE join after the last window, nothing
  forked in the last layer, a window first met inside a capture forks nothing (named once), the switch off creates no stream and launches nothing, an exception switches the stage
  off and an open fork is STILL joined, a failed self-test switches it off named;
* the window: ``FormhpGraphWindow.run`` = ``_run_window`` then ``after_window(layers, layer, h)``, the window's result untouched;
* the kernel compiles with nvcc for sm_120 (bulk ``cp.async.bulk.prefetch.L2.global`` in the PTX) and sm_86 (the per-line ``prefetch.global.L2`` fallback), without a card.
"""

from __future__ import annotations

import contextlib
import glob
import logging
import os
import shutil
import subprocess
import types

import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=300, suite="base-a-test-cpu")

_PY = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "python"))


@pytest.fixture
def P(monkeypatch):
    from flliper.srt import formhp_l2pf as p

    for k in ("FLLIPER_FORMHP_L2PF", "FLLIPER_FORMHP_L2PF_MIB", "FLLIPER_FORMHP_L2PF_CTAS", "FLLIPER_FORMHP_L2PF_MIN_KIB"):
        monkeypatch.delenv(k, raising=False)
    # nemochonk-1221 (k49): these tests pin the fork AFTER the window with the fixed budget -- the AT_TAIL=0 path (test_formhp_k49_l2pf_tail_1221 pins
    # the default: the fork before the tail wait with the measured amount)
    monkeypatch.setenv("FLLIPER_FORMHP_L2PF_AT_TAIL", "0")
    p.reset_for_tests()
    yield p
    p.reset_for_tests()


# ---- switches ------------------------------------------------------------------------------------------------------------------------------------


def test_default_on_notaus_and_budget(P, monkeypatch):
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_L2PF.get() is True and P.enabled()
    assert envs.FLLIPER_FORMHP_L2PF_CTAS.get() == 8 and envs.FLLIPER_FORMHP_L2PF_MIN_KIB.get() == 256
    monkeypatch.setattr(P, "_l2_bytes", lambda d: 96 << 20)
    assert P.budget_bytes(types.SimpleNamespace(type="cuda")) == 32 << 20          # a third of the 5090's 96 MiB
    monkeypatch.setenv("FLLIPER_FORMHP_L2PF_MIB", "48")
    assert P.budget_bytes(types.SimpleNamespace(type="cuda")) == 48 << 20
    monkeypatch.delenv("FLLIPER_FORMHP_L2PF_MIB")
    assert P.budget_bytes(None) == 32 << 20 and P.budget_bytes(types.SimpleNamespace(type="cpu")) == 32 << 20
    monkeypatch.setenv("FLLIPER_FORMHP_L2PF", "0")
    assert not P.enabled()


# ---- which bytes ---------------------------------------------------------------------------------------------------------------------------------


def _t(mib, dtype=torch.uint8):
    return torch.empty(int(mib * 2**20) // torch.tensor([], dtype=dtype).element_size(), dtype=dtype)


def test_plan_ranges_order_budget_prefix_and_skips():
    a, b, c = _t(20), _t(20), _t(20)
    small = _t(0.1)
    tens = [("linear_attn.in_proj_qkvz.weight", a), ("linear_attn.norm.weight", small), ("mlp.experts.w13_weight", _t(50)),
            ("linear_attn.out_proj.weight", b), ("mlp.shared_expert.up_proj.weight", c)]
    r = P_plan(tens, 32 << 20, 256 << 10)
    assert [n for _a, n in r] == [20 << 20, 12 << 20]                       # a whole, b cut at the budget; the small one and the experts skipped
    assert r[0][0] == a.data_ptr() or r[0][0] == (a.data_ptr() + 15) & ~15
    assert all(addr % 16 == 0 and n % 16 == 0 for addr, n in r)
    assert P_plan(tens, 100 << 20, 256 << 10)[-1][1] == 20 << 20             # all three big non-expert tensors, in order
    assert len(P_plan(tens, 100 << 20, 256 << 10)) == 3
    # duplicates, non-contiguous, foreign card, max ranges
    assert len(P_plan([("a", a), ("b", a)], 100 << 20, 1)) == 1
    nc = torch.empty(2048, 2048)[:, ::2]
    assert P_plan([("w", nc)], 100 << 20, 1) == []
    assert P_plan([("w", a)], 100 << 20, 1, device=torch.device("cuda", 0)) == []
    many = [(f"w{i}", _t(1)) for i in range(20)]
    assert len(P_plan(many, 100 << 20, 1)) == 8
    assert P_plan([("w", a)], 8, 1) == []                                     # less than one 16-byte unit of budget


def P_plan(tens, budget, min_b, **kw):
    from flliper.srt import formhp_l2pf as p

    return p.plan_ranges(tens, budget, min_b, **kw)


def test_install_maps_ordinals_to_decoder_layers():
    from flliper.srt import formhp_l2pf as p

    p.reset_for_tests()
    moe = types.SimpleNamespace(experts=object())
    dense = types.SimpleNamespace(experts=None)
    layers = [types.SimpleNamespace(layer_id=i, mlp=(moe if i != 2 else dense)) for i in range(5)]
    model = types.SimpleNamespace(layers=layers, start_layer=0)
    assert p.install(model, [0, 1, 3, 4]) == 4
    assert [p._S.layers[o].layer_id for o in range(4)] == [0, 1, 3, 4]
    assert p.install(types.SimpleNamespace(), [0]) == 0
    p.reset_for_tests()


# ---- the fork discipline -------------------------------------------------------------------------------------------------------------------------


class _Fake:
    def __init__(self, P, monkeypatch, n_layers=5, raise_at=None, selftest_error=None, capturing=False):
        self.log = []
        self.n = n_layers
        log = self.log

        class S:
            def __init__(self, name):
                self.name = name

            def wait_stream(self, other):
                log.append(("wait", self.name, other.name))

        self.main, self.side = S("main"), S("side")
        self.kernel_loaded = 0
        outer = self

        class K:
            @staticmethod
            def load():
                outer.kernel_loaded += 1

            @staticmethod
            def prefetch(ranges, n, ctas):
                if raise_at is not None and sum(1 for e in log if e[0] == "pf") == raise_at:
                    raise RuntimeError("prefetch failed")
                log.append(("pf", int(ranges[0, 0]), int(ranges[0, 1]), int(n), int(ctas)))

        @contextlib.contextmanager
        def ctx(stream):
            log.append(("ctx", stream.name))
            yield

        monkeypatch.setattr(P, "_kernel", lambda: K)
        monkeypatch.setattr(P, "_cur", lambda d: self.main)
        monkeypatch.setattr(P, "_make_stream", lambda d: self.side)
        monkeypatch.setattr(P, "_stream_ctx", ctx)
        monkeypatch.setattr(P, "_l2_bytes", lambda d: 96 << 20)
        monkeypatch.setattr(P, "_capturing", lambda: capturing)
        if selftest_error is not None:
            monkeypatch.setattr(P, "_selftest", lambda k, st, d: (_ for _ in ()).throw(RuntimeError(selftest_error)))
        else:
            monkeypatch.setattr(P, "_selftest", lambda k, st, d: log.append(("selftest",)))
        # each ordinal's decoder layer: one big weight of its own (CPU tensors stand in for the card's)
        self.w = [_t(2) for _ in range(n_layers)]
        monkeypatch.setattr(P, "_decoder_layer_tensors", lambda layer: [("self_attn.qkv.weight", layer.w)])
        P._S.layers = {o: types.SimpleNamespace(w=self.w[o]) for o in range(n_layers)}
        self.h = types.SimpleNamespace(is_cuda=True, device=torch.device("cpu"))

    def round(self, P):
        for layer in range(self.n):
            P.after_window(self.n, layer, self.h)


def test_fork_after_every_window_but_the_last_one_join_per_round(P, monkeypatch):
    f = _Fake(P, monkeypatch)
    f.round(P)
    forks = [e for e in f.log if e[0] == "pf"]
    assert len(forks) == 4 and f.kernel_loaded == 1 and ("selftest",) in f.log
    # the ranges of the NEXT ordinal, 2 MiB (below the 32 MiB budget: the whole tensor)
    assert [(e[1], e[2]) for e in forks] == [((f.w[o + 1].data_ptr() + 15) & ~15, 2 << 20) for o in range(4)]
    waits = [e for e in f.log if e[0] == "wait"]
    assert waits.count(("wait", "side", "main")) == 4 and waits.count(("wait", "main", "side")) == 1     # four forks, ONE join
    assert f.log[-1] == ("wait", "main", "side")                                                          # ... after the last window
    assert not P._S.open and P._S.forks == 4 and P._S.joins == 1
    # a second round: the same, still one self-test, one stream
    f.round(P)
    assert len([e for e in f.log if e[0] == "pf"]) == 8 and len([e for e in f.log if e == ("selftest",)]) == 1
    assert "state=on" in P.state_line()


def test_switch_off_creates_nothing(P, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_L2PF", "0")
    f = _Fake(P, monkeypatch)
    f.round(P)
    assert f.log == [] and f.kernel_loaded == 0 and P._S.stream is None
    f2 = _Fake(P, monkeypatch)
    f2.h = types.SimpleNamespace(is_cuda=False, device=torch.device("cpu"))
    monkeypatch.setenv("FLLIPER_FORMHP_L2PF", "1")
    f2.round(P)
    assert f2.log == [] and f2.kernel_loaded == 0        # a CPU window never prefetches


def test_first_met_inside_a_capture_forks_nothing_named_once(P, monkeypatch, caplog):
    f = _Fake(P, monkeypatch, capturing=True)
    with caplog.at_level(logging.WARNING):
        f.round(P)
        f.round(P)
    assert f.log == [] and f.kernel_loaded == 0
    assert len([r for r in caplog.records if "not armed in this capture" in r.getMessage()]) == 1
    # after an eager window prepared it, a capture forks
    monkeypatch.setattr(P, "_capturing", lambda: False)
    P.after_window(f.n, 0, f.h)
    f.log.clear()
    monkeypatch.setattr(P, "_capturing", lambda: True)
    f.round(P)
    assert len([e for e in f.log if e[0] == "pf"]) == 4 and f.log[-1] == ("wait", "main", "side")


def test_an_exception_switches_off_and_the_open_fork_is_still_joined(P, monkeypatch, caplog):
    f = _Fake(P, monkeypatch, raise_at=1)           # the second prefetch raises
    with caplog.at_level(logging.ERROR):
        f.round(P)
    assert any("FORMHP-L2PF OFF at layer 1" in r.getMessage() for r in caplog.records)
    assert P._S.broken and "prefetch failed" in P._S.why
    assert len([e for e in f.log if e[0] == "pf"]) == 1            # no more forks after the failure
    assert f.log[-1] == ("wait", "main", "side") and not P._S.open  # the fork that was open is joined by the last window
    assert "state=off" in P.state_line()


def test_failed_selftest_switches_off_named(P, monkeypatch, caplog):
    f = _Fake(P, monkeypatch, selftest_error="the scratch buffer changed under a prefetch")
    with caplog.at_level(logging.WARNING):
        f.round(P)
    assert P._S.broken and any("FORMHP-L2PF OFF: RuntimeError: the scratch buffer changed" in r.getMessage() for r in caplog.records)
    assert [e for e in f.log if e[0] in ("pf", "ctx")] == []


def test_stale_fork_of_an_aborted_round_is_dropped_at_layer_zero(P, monkeypatch):
    f = _Fake(P, monkeypatch)
    P.after_window(f.n, 0, f.h)
    P.after_window(f.n, 1, f.h)
    assert P._S.open
    f.log.clear()
    P.after_window(f.n, 0, f.h)                        # the next round starts: the open fork of the aborted one is not carried over
    assert [e for e in f.log if e[0] == "pf"] != [] and P._S.open
    for layer in range(1, f.n):
        P.after_window(f.n, layer, f.h)
    assert f.log[-1] == ("wait", "main", "side") and not P._S.open


# ---- the window ----------------------------------------------------------------------------------------------------------------------------------


def test_window_run_is_run_window_then_the_prefetch(monkeypatch):
    from flliper.srt import formhp_graph_window as gw

    calls = []
    w = object.__new__(gw.FormhpGraphWindow)
    w.layers = 48
    sentinel = object()
    monkeypatch.setattr(gw.FormhpGraphWindow, "_run_window", lambda self, layer, h, ids, weights, so, sf: (calls.append(("window", layer)), sentinel)[1])
    monkeypatch.setattr(gw._l2pf, "after_window", lambda n, layer, h: calls.append(("pf", n, layer)))
    out = w.run(3, "h", "ids", "w")
    assert out is sentinel and calls == [("window", 3), ("pf", 48, 3)]
    out = w.run(4, "h", "ids", "w", "so", "sf")
    assert out is sentinel and calls[-2:] == [("window", 4), ("pf", 48, 4)]


# ---- the kernel compiles for the cards -------------------------------------------------------------------------------------------------------------


def _nvcc():
    for c in [shutil.which("nvcc")] + sorted(glob.glob("/usr/local/cuda*/bin/nvcc"), reverse=True):
        if c and os.path.exists(c):
            return c
    return None


@pytest.mark.parametrize("arch,bulk", [(120, True), (86, False)])
def test_kernel_compiles_for_sm120_bulk_and_sm86_per_line(arch, bulk, tmp_path):
    nvcc = _nvcc()
    try:
        import tvm_ffi

        ffi_inc = os.path.join(os.path.dirname(tvm_ffi.__file__), "include")
    except Exception:  # noqa: BLE001
        ffi_inc = None
    if nvcc is None or ffi_inc is None or not os.path.isdir(ffi_inc):
        pytest.skip("nvcc or tvm_ffi headers not available")
    jk = os.path.join(_PY, "flliper", "jit_kernel")
    src = tmp_path / "inst.cu"
    src.write_text('#include "l2_prefetch.cuh"\nvoid use(tvm::ffi::TensorView a) { l2_prefetch(a, 1, 8); }\n')
    base = [nvcc, "-std=c++20", "-O3", "--expt-relaxed-constexpr", f"-gencode=arch=compute_{arch},code=sm_{arch}", f"-DSGL_CUDA_ARCH={arch}0",
            "-I", os.path.join(jk, "csrc"), "-I", ffi_inc, "-I", os.path.join(jk, "include")]
    p = subprocess.run(base + ["-c", str(src), "-o", str(tmp_path / "inst.o")], capture_output=True, text=True, timeout=1500)
    assert p.returncode == 0, p.stderr[-4000:]
    p = subprocess.run(base + ["-ptx", str(src), "-o", str(tmp_path / "inst.ptx")], capture_output=True, text=True, timeout=1500)
    assert p.returncode == 0, p.stderr[-4000:]
    ptx = (tmp_path / "inst.ptx").read_text()
    assert ("cp.async.bulk.prefetch.L2.global" in ptx) is bulk
    assert ("prefetch.global.L2" in ptx.replace("cp.async.bulk.prefetch.L2.global", "")) is (not bulk)
