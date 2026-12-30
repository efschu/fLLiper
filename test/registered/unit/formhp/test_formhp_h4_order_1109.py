# SPDX-License-Identifier: Apache-2.0
"""formhp-h4-order-1109: the RoundGil /proc census (0.3-0.8 ms) sat INSIDE FORMHP-PREFILLCLOCK's wall, which
``note_prefill_round`` feeds into the chunk fit / room balance / bundle hold (the fixed ms ``a``). Order only: FORMHP-PFPY begins before the prefill
clock, the GIL clock's census runs before PFPY's own wall stamp, the prefill clock's wall starts at the END of ``begin_window``. CPU only, never -n.
Fake clock: a step that advances it by 5 ms stands for the /proc census (or the other set-up work); the wall must not contain it."""

from __future__ import annotations

import inspect
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_pfpy as PF  # noqa: E402
from flliper.srt.layers.moe import formhp_cold_stream as CS  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Clock:
    def __init__(self, t=100.0):
        self.t = t

    def perf_counter(self):
        return self.t


def test_the_prefill_clock_wall_starts_after_the_set_up_of_begin_window(monkeypatch):
    clk = _Clock()
    monkeypatch.setattr(CS, "time", clk)
    fake_pdc = types.SimpleNamespace(note_round_begin=lambda: setattr(clk, "t", clk.t + 5.0))   # stands for the work begin_window does
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_pdconc", fake_pdc)
    pc = CS.PrefillClock(rank=0, emit=lambda s: None)
    pc.begin_window(1, 128)
    assert pc.t0 == 105.0   # was 100.0: the latch's 5 ms sat inside the wall


def test_the_pfpy_wall_starts_after_the_gil_clock_census(monkeypatch):
    clk = _Clock()
    monkeypatch.setattr(PF, "time", clk)
    gil = types.SimpleNamespace(begin=lambda: setattr(clk, "t", clk.t + 5.0), cancel=lambda: None)   # RoundGil.begin = the /proc census
    c = PF.PfPyClock(1, "peer", PF.PEER_SECTIONS, emit=lambda s: None, gil=gil)
    c.begin(5, 64)
    assert c.t0 == 105.0    # was 100.0: the census sat inside PFPY's wall


def test_the_forward_begins_pfpy_before_the_prefill_clock():
    from flliper.srt import formhp_worker_forward as W

    src = inspect.getsource(W)
    i_pf = src.index("pf.begin(round_no, T")                                       # nemochonk-1222: the call also says whether the threads are counted
    i_pclk = src.index("pclk.begin_window(round_no, T, h)")
    assert i_pf < i_pclk, "PFPY's RoundGil census must run before PREFILLCLOCK's wall stamp"
    # the two window starts keep their order after both begins (the first window is stamped after the set-up of both clocks)
    assert src.index("pclk.window_start()", i_pclk) < src.index("pf.window_start()", i_pclk)
    assert src.index("pf.window_start()", i_pclk) > src.index("pclk.begin_window(round_no, T, h)")
