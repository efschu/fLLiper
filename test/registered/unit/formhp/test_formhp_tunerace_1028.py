# SPDX-License-Identifier: Apache-2.0
"""formhp-tunerace-1028: the swap tuner's median readers must not export the live history buffers. CPU only.

Repro (formb163 boot_..._8a7f29e8d7_1028_202507.D.log TP0): since planasync the swap plan runs on its own thread
and reads ``round_medians`` / ``staging_overhead`` / ``round_wall`` / ``t_round`` while the scheduler thread appends in
``on_tick``. ``np.frombuffer`` on an ``array('d')`` holds a buffer export for as long as the numpy view lives, and
``np.median`` releases the GIL in its sort -- the append then raised ``BufferError: cannot resize an array that is
exporting buffers`` (formhp_swap_tune.py on_tick) and killed the scheduler.
"""

from array import array

import numpy as np
import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _tuner():
    from flliper.srt.layers.moe import formhp_swap_tune as st

    t = st.SwapTuner.__new__(st.SwapTuner)
    t._tick_dt, t._busy_dt, t._idle_dt, t._spans = array("d"), array("d"), array("d"), array("d")
    t._busy_prev, t.busy_rounds, t.idle_rounds, t._t_last_tick, t.rounds = False, 0, 0, None, 0
    t.lookups_fn = None
    t.commit_pairs = 4
    now = 0.0
    for i in range(64):
        now += 0.03 if i % 2 else 0.02
        t.on_tick(now, busy=bool(i % 2))
        t.on_clock({"span_ms": 25.0})
    return t, now


@pytest.mark.parametrize("reader", ["round_medians", "staging_overhead", "round_wall", "t_round"])
def test_scheduler_append_during_a_reader_median_does_not_raise(monkeypatch, reader):
    """The scheduler thread's on_tick lands while the plan thread sits inside np.median of a history (the GIL is released
    in the sort): it must append, not raise BufferError."""
    t, now = _tuner()
    real_median = np.median
    state = {"now": now, "ticks": 0}

    def median_with_a_scheduler_tick(a, *args, **kw):
        state["now"] += 0.02
        t.on_tick(state["now"], busy=state["ticks"] % 2 == 0)
        t.on_clock({"span_ms": 25.0})
        state["ticks"] += 1
        return real_median(a, *args, **kw)

    monkeypatch.setattr(np, "median", median_with_a_scheduler_tick)
    getattr(t, reader)()
    assert state["ticks"] >= 1


def test_readers_still_measure_after_the_snapshot():
    t, _ = _tuner()
    b, i = t.round_medians()
    assert abs(b - 0.02) < 1e-9 and abs(i - 0.03) < 1e-9, (b, i)
    assert abs(t.round_wall() - 0.025) < 0.0051
    assert t.t_round().source == "measured" and abs(t.t_round().value - 0.025) < 1e-9
