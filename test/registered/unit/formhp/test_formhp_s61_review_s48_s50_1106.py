# SPDX-License-Identifier: Apache-2.0
"""§61: the open findings on HEAD: M1 dead ``_count_veto`` guard, M2 the probe policy switching itself off, M4 the 4x-prev
ratchet, L1 the warm-window ``_ev0`` hole."""

from __future__ import annotations

import random
import types

import pytest

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=5, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

from flliper.srt.speculative import formhp_adaptive_k as ak  # noqa: E402
from flliper.srt.speculative import formhp_round_run_sched as rs  # noqa: E402


# -- M1 ------------------------------------------------------------------------------------------------------------------------------------
def _sched(**kw):
    s = types.SimpleNamespace(running_batch=types.SimpleNamespace(reqs=[object()] * 6), _formhp_solo=True, **kw)
    s.get_num_allocatable_reqs = lambda n, slot_held=0: max(0, 6 - int(n))
    return s


def test_m1_the_normal_solo_host_keeps_its_seat_gate_and_a_forwarded_schedule_steps_aside():
    st = rs.SchedRun(types.SimpleNamespace())
    # PP0 / pp_size 1: scheduled_extents is None -> the veto applies -> NO bypass (every seat taken: a known "not free")
    assert rs._count_veto_bypass(_sched(_pp_scheduled_extents=lambda: None)) is False
    assert rs._seat_free(_sched(_pp_scheduled_extents=lambda: None), st) is False and st.seat_unknown == 0
    # a forwarded schedule naming rids: the rank's own count is no verdict -> bypass, free, counted as unknown
    fwd = _sched(_pp_scheduled_extents=lambda: {"rid": (0, 1)})
    assert rs._count_veto_bypass(fwd) is True
    st.rounds += 1
    assert rs._seat_free(fwd, st) is True and st.seat_unknown == 1
    assert rs._count_veto_bypass(_sched()) is False        # no such method / unreadable: the veto applies (the gate as before)


def test_m1_the_old_attribute_guard_was_dead_the_mutant_goes_red(monkeypatch):
    """Mutant: the guard reads the (never set) attribute again -> a forwarded schedule is NOT bypassed."""
    monkeypatch.setattr(rs, "_count_veto_bypass", lambda sched: bool(getattr(sched, "_count_veto", None)))
    st = rs.SchedRun(types.SimpleNamespace())
    fwd = _sched(_pp_scheduled_extents=lambda: {"rid": (0, 1)})
    with pytest.raises(AssertionError):
        assert rs._seat_free(fwd, st) is True


# -- M2 ------------------------------------------------------------------------------------------------------------------------------------
def test_m2_one_narrow_sample_no_longer_ends_the_probes_for_ever():
    f = ak.SpanFit(10 / 512)
    f.observe(18, 20.0)                                    # ONE narrow sample long ago
    for _ in range(ak.MIN_SPANS + 5):
        f.observe(48, 40.0)
    assert f.n_min == 18
    for _ in range(f.recent.maxlen + 1):                   # it leaves the fit's memory with the weights that carried it
        f.observe(48, 40.0)
    assert f.n_min == 48 and f.n_max == 48 and not f.ready()    # not ready again -> the controller probes both ends anew


def test_m2_the_controller_probes_again_after_the_narrow_end_was_forgotten():
    c = ak.AdaptiveK(8, 10, 512)
    keys = list(range(6))
    rng = random.Random(5)
    modes = []
    for i in range(1200):
        ws = c.choose(keys)
        n = sum(ws)
        span = 66.0 + 0.0 * ak.distinct_fraction(n, 10 / 512)       # a population whose cost does not depend on the width: slope clamps to 0
        c.observe_span(6, n, span)
        c.observe_period(6, n, span)
        c.observe_result([min(len(ws) and w, 8) if rng.random() < 0.6 else 0 for w in ws])
        modes.append(sum(ws))
    late = modes[-400:]
    assert min(late) < 48, "no narrow probe in the last 400 windows: the frozen full-width fixed point of the 230dy fit 65.6+0.0U"


# -- M4 ------------------------------------------------------------------------------------------------------------------------------------
def test_m4_slow_inflation_does_not_pass_the_absolute_floor():
    c = ak.AdaptiveK(8, 10, 512)
    for _ in range(40):
        c.observe_period(6, 48, 60.0)                       # honest windows: floor 60 ms
    per = 60.0
    for _ in range(40):                                     # each step < 4 x the EWMA it itself pulls up
        per *= 1.25
        if c.period_plausible(6, per):
            c.observe_period(6, 48, per)
    assert per > 4.0 * 60.0
    assert max(c.period_hist[6]) < 4.0 * 60.0 and c.period[6] < 4.0 * 60.0
    assert c.period_plausible(6, 100.0) and not c.period_plausible(6, 300.0)
    assert ak.AdaptiveK(8, 10, 512).period_plausible(3, 5000.0)       # nothing measured yet: no filter (as before)


def test_m4_the_old_relative_only_filter_goes_red(monkeypatch):
    def old(self, bs, per):
        prev = self.period.get(bs)
        return prev is None or per < 4.0 * prev

    monkeypatch.setattr(ak.AdaptiveK, "period_plausible", old)
    with pytest.raises(AssertionError):
        test_m4_slow_inflation_does_not_pass_the_absolute_floor()


# -- L1 ------------------------------------------------------------------------------------------------------------------------------------
def test_l1_a_stale_clock_event_never_pairs_with_the_next_window():
    import inspect

    from flliper.srt.speculative import formhp_adaptive_k_rt as rt

    src = inspect.getsource(rt.AdaptiveKRuntime.before_verify) if hasattr(rt, "AdaptiveKRuntime") else ""
    if not src:
        cls = next(c for c in vars(rt).values() if isinstance(c, type) and hasattr(c, "before_verify"))
        src = inspect.getsource(cls.before_verify)
    head = src.split("self._harvest()", 1)[0]
    assert "self._ev0 = None" in head
