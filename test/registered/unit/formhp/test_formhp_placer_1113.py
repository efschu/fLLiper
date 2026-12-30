# SPDX-License-Identifier: Apache-2.0
"""formhp-placer-1113 (CPU only): Stufe 1 of the central placer -- the SHADOW (Fassung 2).

Pinned: the Soll per layer (stages in speed order, K = R - B - V, hysteresis as the sitting expert's bonus from the cascade's own gates), D and its reasons, in-flight / static experts,
the prefill mode (Auflage 2.6), the event flow without a clock (one computation per boundary, the epoch discard of Auflage 2.3, the ``veraltet`` brake), the driver adapter, the line
FORMHP-PLATZ (P / G / K per card, Soll vs Ist, |D|, reasons), and that it executes nothing and carries no 1-GB line.
"""
from __future__ import annotations

import inspect
import os
import sys
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt.layers.moe import formhp_placer as PL  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

HOST, P1, P2, CPU, V1 = 0, 1, 2, 3, 4
ST3 = (PL.Stage("5090", HOST, 0), PL.Stage("p0", P1, 1), PL.Stage("cpu", CPU, None))


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PLACER", raising=False)
    PL.reset_for_tests()
    yield
    PL.reset_for_tests()


def snap(heat, tier, rows, stages=ST3, mode="decode", lent=None, inflight=None, static=(), buffer_rows=1, p=None, g=None, events=(("pass_end", 1),), **kw):
    heat = np.asarray(heat, np.float64).reshape(len(np.atleast_2d(heat)), -1)
    tier = np.asarray(tier).reshape(heat.shape)
    L = heat.shape[0]
    return PL.Snapshot(epoch=1, mode=mode, heat=heat, tier_of=tier, stages=stages,
                       rows={t: np.full(L, v, np.int64) for t, v in rows.items()}, lent=np.asarray(lent if lent is not None else np.zeros(L), np.int64),
                       inflight=dict(inflight or {}), static_tiers=frozenset(static), buffer_rows=buffer_rows, p_mib=dict(p or {}), g=dict(g or {}), events=events, **kw)


def test_the_hottest_take_the_fastest_stages_and_the_cpu_gets_the_rest():
    # 8 experts all on the CPU, rows 5090 = 3 (K 2 with the buffer), 3080 = 4 (K 3): heat 80 70 60 50 40 30 20 10 ... order by heat
    h = [80, 70, 60, 50, 40, 30, 20, 10]
    r = PL.solve(snap(h, [CPU] * 8, {HOST: 3, P1: 4}))
    assert list(r.soll[0]) == [0, 0, 1, 1, 1, 2, 2, 2]
    assert r.soll_count == [2, 3, 3] and r.ist_count == [0, 0, 8]
    assert r.k_sum == [2, 3]


def test_a_sitting_expert_keeps_its_stage_against_a_challenger_inside_the_hysteresis():
    # expert 0 sits on the 5090 with heat 100, expert 1 on the 3080 with heat 110: 110 < 100 + bonus(100) (= max(25, 4, 3*sqrt(200)=42.4)) -> no swap
    h = [100, 110, 1, 1]
    r = PL.solve(snap(h, [HOST, P1, CPU, CPU], {HOST: 2, P1: 2}, buffer_rows=1))
    assert r.soll[0][0] == 0 and r.soll[0][1] == 1 and len(r.d_layer) == 0
    # a challenger far beyond the gates takes the place
    r = PL.solve(snap([100, 400, 1, 1], [HOST, P1, CPU, CPU], {HOST: 2, P1: 2}))
    assert r.soll[0][1] == 0 and r.soll[0][0] == 1
    assert sorted(zip(r.d_expert.tolist(), r.d_to.tolist())) == [(0, 1), (1, 0)]


def test_the_bonus_is_the_largest_of_the_three_gates():
    h = np.array([0.0, 1.0, 16.0, 100.0, 1e4])
    b = PL.bonus(h, 0.25, 4.0, 3.0)
    assert b[0] == pytest.approx(4.0)                           # min_gain
    assert b[2] == pytest.approx(max(4.0, 3 * np.sqrt(32.0)))   # significance
    assert b[4] == pytest.approx(max(0.25 * 1e4, 3 * np.sqrt(2e4)))  # relative


def test_zero_heat_keeps_every_expert_where_it_is_when_the_buffer_rows_are_free():
    # 5090: 2 experts, rows 3 (one free row = the buffer); 3080 the same; CPU 2
    r = PL.solve(snap(np.zeros(6), [HOST, HOST, P1, P1, CPU, CPU], {HOST: 3, P1: 3}))
    assert len(r.d_layer) == 0 and r.out_share == 0.0
    assert r.reasons["puffer-zwang"] == 0


def test_a_full_card_loses_one_expert_per_layer_so_that_the_buffer_exists_and_it_is_named():
    # both GPU cards full (rows == occupants): K = rows - 1 each -> one expert of each card is forced down (5090 -> 3080 -> cpu)
    r = PL.solve(snap(np.zeros(6), [HOST, HOST, P1, P1, CPU, CPU], {HOST: 2, P1: 2}))
    assert r.reasons["puffer-zwang"] == 2 and r.reasons["leihe-zwang"] == 0
    assert r.k_sum == [1, 1]
    assert len(r.d_layer) >= 1


def test_ascents_into_a_free_row_and_swaps_onto_a_full_card_are_told_apart():
    # 5090 rows 3 holds 1 (free 2, buffer 1 -> 1 really free row): 2 hot CPU experts want up: one 'aufstieg-frei', one 'tausch-voll' (K 2 = occupant + 1: the second must displace)
    h = [10, 500, 400, 1, 1]
    r = PL.solve(snap(h, [HOST, CPU, CPU, CPU, CPU], {HOST: 3, P1: 0}))
    ups = {k: r.reasons[k] for k in ("aufstieg-frei", "tausch-voll")}
    assert ups["aufstieg-frei"] == 1 and ups["tausch-voll"] == 1
    assert r.reasons["abstieg-cpu"] == 1                       # the cold sitting expert leaves for the CPU (no card row below)


def test_an_expert_in_flight_is_not_in_d_and_holds_a_row_of_its_destination():
    h = [500, 400, 300, 1]
    base = snap(h, [CPU] * 4, {HOST: 3, P1: 0})              # K(5090) = 2
    free = PL.solve(base)
    assert sorted(free.d_expert.tolist()) == [0, 1]
    fl = PL.solve(snap(h, [CPU] * 4, {HOST: 3, P1: 0}, inflight={(0, 0): HOST}))
    assert 0 not in fl.d_expert.tolist() and int(fl.soll[0][0]) == 0     # it sits at its destination in the Soll
    assert sorted(fl.d_expert.tolist()) == [1] and fl.k_sum[0] == 1      # one row of the destination is taken by it: only one more fits


def test_an_expert_of_a_static_tier_is_fixed_and_outside_every_count():
    r = PL.solve(snap([1, 1, 1, 1], [HOST, V1, CPU, CPU], {HOST: 3, P1: 0}, static=(V1,)))
    assert int(r.ist[0][1]) == -1 and int(r.soll[0][1]) == -1
    assert sum(r.ist_count) == 3


def test_a_lent_tier_code_reads_as_the_cpu_stage():
    r = PL.solve(snap([5, 5, 5], [HOST, 7, 7], {HOST: 3, P1: 0}))
    assert r.ist_count[2] == 2


def test_prefill_mode_keeps_only_the_room_victims_and_no_ascent_and_the_lent_rows_cut_k():
    h = [500, 400, 1, 1, 1, 1]
    dec = PL.solve(snap(h, [CPU, CPU, HOST, HOST, P1, P1], {HOST: 3, P1: 3}, mode="decode"))
    assert any(int(t) < int(f) for f, t in zip(dec.d_from, dec.d_to))   # decode wants ascents
    pf = PL.solve(snap(h, [CPU, CPU, HOST, HOST, P1, P1], {HOST: 2, P1: 3}, mode="prefill", lent=[1]))
    assert len(pf.d_layer) >= 1 and all(int(f) == 0 and int(t) > 0 for f, t in zip(pf.d_from, pf.d_to))
    assert pf.k_sum[0] == 0                                            # 2 rows - buffer 1 - lent 1
    assert pf.reasons["leihe-zwang"] == 1                              # 2 sitting experts + 1 lent row > 2 rows: the lend itself forces one down


def test_heat_ties_go_to_the_sitting_expert_then_to_the_lower_id():
    r = PL.solve(snap([0, 0, 0, 0], [CPU, CPU, HOST, CPU], {HOST: 2, P1: 0}))
    assert int(r.soll[0][2]) == 0                                       # the sitting expert keeps the one K row
    assert r.soll[0][0] == 2 and r.soll[0][1] == 2


def test_out_share_is_the_lookup_share_outside_the_soll_stage():
    r = PL.solve(snap([100, 400, 1, 1], [HOST, P1, CPU, CPU], {HOST: 2, P1: 2}))
    assert r.out_share == pytest.approx((100 + 400) / 502.0)


def test_solve_is_cheap_at_the_real_size():
    rng = np.random.default_rng(1)
    h = rng.gamma(0.5, 30.0, (48, 512))
    stages = (PL.Stage("5090", 0, 0), PL.Stage("p0", 1, 1), PL.Stage("p1", 2, 2), PL.Stage("p2", 4, 3), PL.Stage("p3", 5, 4), PL.Stage("cpu", 3, None))
    tier = rng.choice([0, 1, 2, 4, 5], (48, 512), p=[0.2, 0.2, 0.2, 0.25, 0.15])
    s = snap(h, tier, {0: 100, 1: 100, 2: 100, 4: 128, 5: 80}, stages=stages)
    r = PL.solve(s)
    assert r.compute_ms < 250.0
    assert sum(r.soll_count) == 48 * 512 and sum(r.ist_count) == 48 * 512


# ---- the line -----------------------------------------------------------------------------------------------------------
def test_the_line_names_p_g_k_soll_ist_d_and_the_reasons_and_an_unknown_p_is_a_question_mark():
    s = snap([100, 400, 1, 1], [HOST, P1, CPU, CPU], {HOST: 2, P1: 2}, p={0: 1234.4, 1: None}, g={0: (9, 7)}, events=(("pass_end", 2), ("grow", 1)))
    s.missing = ("P:p0",)
    line = PL.format_line(PL.solve(s), 17)
    for part in ("FORMHP-PLATZ", "ereignis=pass_endx2+grow", "modus=decode", "epoche=17", "0:5090[P=1234 G=9/7 R=2 K=1", "1:p0[P=? G=- R=2 K=1", "cpu[ist=2", "D=2 (auf=1 ab=1)",
                 "gruende={aufstieg-frei:", "tausch-voll:", "puffer-zwang:", "zeile-fehlt:", "ausser_soll_lookups=", "veraltet=0", "fehlt=P:p0"):
        assert part in line, (part, line)


def test_the_line_marks_a_waiting_seat_and_prints_the_terms():
    s = snap([1, 1], [HOST, CPU], {HOST: 2, P1: 0}, p={0: 10.0}, p_parts={0: "c0:nvml_frei-buecher-boden"}, seat_waiting=True)
    line = PL.format_line(PL.solve(s), 1)
    assert "sitz_warter=1" in line and "terms=[c0:nvml_frei-buecher-boden]" in line


# ---- the event flow -----------------------------------------------------------------------------------------------------
def _snap_with_epoch(ep, ev):
    s = snap([100, 400, 1, 1], [HOST, P1, CPU, CPU], {HOST: 2, P1: 2}, events=ev)
    s.epoch = ep
    return s


def _pl(sync=True):
    pl = PL.Placer()
    pl.sync = sync
    pl.keep_lines = 20
    return pl


def test_no_event_means_no_job_and_hard_events_mean_exactly_one_line():
    pl = _pl()
    calls = []
    mk = lambda d, ep, ev: calls.append(ev) or _snap_with_epoch(ep, ev)  # noqa: E731
    assert pl.step(None, mk) is False and not calls                                    # nothing pending: no job (no clock)
    pl.note_event("pass_end")
    pl.note_event("pass_end")
    pl.note_event("grow")
    assert pl.step(None, mk) is True
    assert calls == [(("grow", 1), ("pass_end", 2))]                                   # coalesced, sorted, counted
    assert len(pl.lines) == 1 and "ereignis=grow+pass_endx2" in pl.lines[0]
    assert pl.step(None, mk) is False and len(pl.lines) == 1


def test_the_heat_edge_is_only_collected_and_never_triggers_but_is_printed_with_the_next_hard_event():
    pl = _pl()
    mk = lambda d, ep, ev: _snap_with_epoch(ep, ev)  # noqa: E731
    e0 = pl.epoch
    pl.note_heat(5)
    pl.note_heat(5)                                   # the level 5 twice is ONE edge
    pl.note_heat(6)
    assert pl.counters["heat_edges"] == 2 and not pl.pending and pl.epoch == e0
    assert pl.step(None, mk) is False and not pl.lines                 # heat alone never computes (review BLOCKER C)
    pl.note_event("commit")
    assert pl.step(None, mk) is True
    assert "ereignis=commit+heatx2" in pl.lines[0]                       # information only, behind the hard event
    assert not pl.soft


def test_a_result_whose_epoch_moved_is_discarded_and_recomputed_and_the_third_is_printed_veraltet():
    pl = _pl()
    n = {"k": 0}

    def mk(d, ep, ev):
        n["k"] += 1
        if n["k"] <= PL.MAX_DISCARDS + 1:
            pl.note_event("commit")                  # an event arrives WHILE the job runs: the epoch moves
        return _snap_with_epoch(ep, ev)

    pl.note_event("pass_start")
    for k in range(PL.MAX_DISCARDS):
        assert pl.step(None, mk) is True
        assert pl.counters["stale"] == k + 1 and not pl.lines and pl.pending   # discarded, the moving event is still pending
    assert pl.step(None, mk) is True
    assert len(pl.lines) == 1 and "veraltet=1" in pl.lines[0] and pl.counters["stale_published"] == 1


def test_the_switch_off_makes_every_entry_a_no_op(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PLACER", "0")
    pl = _pl()
    pl.note_event("pass_end")
    assert not pl.pending and pl.epoch == 0
    assert pl.step(None, lambda *a: _snap_with_epoch(0, ())) is False
    assert PL.summary_text() == " platz=off"


def test_a_failing_job_never_raises_into_the_plan_and_is_counted():
    pl = _pl()
    pl.note_event("pass_end")

    def boom(*a):
        raise RuntimeError("x")

    assert pl.step(None, boom) is True and pl.counters["failed"] == 1 and not pl.lines
    assert PL.step(None) in (True, False)             # the module entry swallows everything


def test_a_snapshot_without_data_is_counted_and_in_the_summary_never_silent():
    pl = _pl()
    pl.note_event("pass_end")
    pl.step(None, lambda *a: None)
    assert pl.counters["no_snapshot"] == 1 and "no_snapshot:1" in pl.summary_text()


def test_the_ascent_time_is_measured_from_the_first_want_to_the_arrival():
    pl = _pl()
    mk = lambda d, ep, ev: _snap_with_epoch(ep, ev)  # noqa: E731
    pl.note_event("pass_end")
    pl.step(None, mk)                                  # published: expert 1 wants up (3080 -> 5090)
    assert (0, 1) in pl.since
    arrived = lambda d, ep, ev: _arrived_snap(ep, ev)  # noqa: E731
    pl.note_event("commit")
    pl.step(None, arrived)
    assert pl.counters["arrived"] >= 1 and len(pl.arrive_ms) >= 1 and (0, 1) not in pl.since


def _arrived_snap(ep, ev):
    s = snap([100, 400, 1, 1], [P1, HOST, CPU, CPU], {HOST: 2, P1: 2}, events=ev)
    s.epoch = ep
    return s


def test_only_decode_lines_count_for_the_effect_a_prefill_line_is_printed_and_counted_apart():
    from flliper.srt import feature_effect as fe

    pl = _pl()
    seen = []
    orig = pl._observe
    pl._observe = lambda r: seen.append(r.mode) or orig(r)
    pl.note_event("pass_start")
    pl.step(None, lambda d, ep, ev: _prefill_snap(ep, ev))
    assert pl.lines and "modus=prefill" in pl.lines[0] and pl.counters["lines_prefill"] == 1 and seen == []
    assert not pl.since                                   # no ascent tracking either
    pl.note_event("pass_end")
    pl.step(None, lambda d, ep, ev: _snap_with_epoch(ep, ev))
    assert seen == ["decode"] and PL.FE_NAME in fe._FEATURES


def _prefill_snap(ep, ev):
    s = snap([100, 400, 1, 1], [HOST, P1, CPU, CPU], {HOST: 2, P1: 2}, mode="prefill", events=ev)
    s.epoch = ep
    return s


def test_the_job_runs_on_the_placers_own_worker_and_the_scheduler_thread_only_hands_over():
    """BLOCKER A + B: nothing but the O(1) hand-over runs on the caller; the copy / NVML / solve / line run on the thread 'formhp-placer', never the cascade's plan worker."""
    pl = PL.Placer()
    pl.keep_lines = 5
    ran = {}
    gate = threading.Event()

    def mk(d, ep, ev):
        ran["thread"] = threading.current_thread().name
        gate.wait(5.0)                                   # the job is slow: the caller must not wait for it
        return _snap_with_epoch(ep, ev)

    pl.note_event("pass_end")
    assert pl.step(None, mk) is True                       # returns while the job still waits on the gate
    assert not gate.is_set() and pl.fut is not None and not pl.lines
    assert pl.step(None, mk) is False                      # a running job: nothing handed over twice
    gate.set()
    pl.fut.result(timeout=5.0)
    assert ran["thread"].startswith("formhp-placer") and not ran["thread"].startswith("formhp-swap-plan") and len(pl.lines) == 1
    assert pl.step(None, mk) is False and pl.fut is None   # the finished job is dropped at the next boundary
    assert len(pl.sched_ms) >= 3 and max(pl.sched_ms) < 50.0   # the caller's own cost is the hand-over only
    pl._pool.shutdown(wait=True)


def test_the_cascades_plan_worker_is_never_touched():
    d = types.SimpleNamespace(_plan_pool_get=lambda: (_ for _ in ()).throw(AssertionError("the plan worker must not be used")))
    pl = _pl(sync=False)
    pl.note_event("pass_end")
    pl.step(d, lambda dd, ep, ev: _snap_with_epoch(ep, ev))
    pl.fut.result(timeout=5.0)
    pl._pool.shutdown(wait=True)
    src = inspect.getsource(PL)
    assert "_plan_pool_get" not in src and "_EventPool" not in src and "_event_plan_pool" not in src


# ---- the driver adapter -------------------------------------------------------------------------------------------------
def _fake_driver(L=2, E=6):
    """a driver shaped like the REAL class: ``heat`` and ``tables`` on the EXECUTOR, none on the driver (BLOCKER D)."""
    tier = np.full((L, E), CPU, np.uint8)
    tier[:, 0] = HOST
    tier[:, 1] = P1
    heat = np.arange(L * E, dtype=np.float64).reshape(L, E)
    ex = types.SimpleNamespace(tables=types.SimpleNamespace(tier_of=tier), heat=heat, peer_link_gbs={1: 12.0})
    d = types.SimpleNamespace(executor=ex, settings=types.SimpleNamespace(hysteresis=0.25, min_gain=4.0, z=3.0, background=False),
                              job=types.SimpleNamespace(moves=[(0, 2, CPU, 0, HOST, 1)]), _idle=False)
    d._cap = lambda l, t: {HOST: 4, P1: 3}[int(t)]
    d._lent_tier_code = lambda: 7
    return d


def _no_nvml(monkeypatch):
    monkeypatch.setattr(PL, "_stages_of", lambda drv: ST3)
    monkeypatch.setattr(PL, "probe_cards", lambda stages, missing=None: ({0: 100.0, 1: None}, {0: "c0:x", 1: "c1:nvml-nicht-lesbar"}, {0: (3, 2)}))


def test_snapshot_from_driver_reads_heat_tiers_rows_inflight_and_names_what_it_cannot_read(monkeypatch):
    d = _fake_driver()
    _no_nvml(monkeypatch)
    s = PL.snapshot_from_driver(d, 5, (("pass_end", 1),))
    assert s is not None and s.epoch == 5 and s.heat.shape == (2, 6) and s.tier_of.dtype.kind in "ui"
    assert list(s.rows[HOST]) == [4, 4] and list(s.rows[P1]) == [3, 3]
    assert s.inflight == {(0, 2): HOST} and s.p_mib == {0: 100.0, 1: None} and s.g == {0: (3, 2)}
    d.executor.heat[:] = -1                                 # the copies are private
    assert s.heat.min() >= 0
    del d._cap                                              # no ``_cap``: the rows are named missing, never silently zero
    s2 = PL.snapshot_from_driver(d, 6, ())
    assert "rows:5090" in s2.missing and "rows:p0" in s2.missing


def test_the_adapter_uses_the_executors_heat_and_the_tables_L_on_a_driver_that_has_neither(monkeypatch):
    """BLOCKER D: ``CascadeSwapDriver`` has no ``heat`` / ``L`` (they live on ``CascadeExecutor``). create_autospec of the real class refuses both."""
    from unittest import mock

    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    d = mock.create_autospec(sc.CascadeSwapDriver, instance=True)
    with pytest.raises(AttributeError):
        d.heat
    with pytest.raises(AttributeError):
        d.L
    fd = _fake_driver(L=3)
    d.executor, d.settings, d.job, d._idle = fd.executor, fd.settings, fd.job, False
    d._cap.side_effect = lambda l, t: {HOST: 4, P1: 3}[int(t)]
    d._lent_tier_code.return_value = 7
    _no_nvml(monkeypatch)
    s = PL.snapshot_from_driver(d, 1, ())
    assert s is not None and s.heat.shape == (3, 6)              # L = the tier table's first axis


def test_a_real_cascade_driver_gives_a_snapshot_and_a_line(monkeypatch):
    """the production class end to end (no fake attributes): test_formhp_noinline_1107's real driver, its real executor heat and tables."""
    import test_formhp_noinline_1107 as NI

    d = NI._aux_driver()
    ex = d.executor
    assert not hasattr(d, "heat") and hasattr(ex, "heat")
    monkeypatch.setattr(PL, "probe_cards", lambda stages, missing=None: ({0: 100.0}, {0: "c0:x"}, {}))
    s = PL.snapshot_from_driver(d, 1, (("pass_end", 1),))
    assert s is not None and s.heat.shape[0] == np.asarray(ex.tables.tier_of).shape[0] and s.heat.shape[0] > 0
    r = PL.solve(s)
    assert "FORMHP-PLATZ" in PL.format_line(r, 1)


def test_step_on_a_real_driver_prints_a_line_end_to_end(monkeypatch):
    import test_formhp_noinline_1107 as NI

    d = NI._aux_driver()
    monkeypatch.setattr(PL, "probe_cards", lambda stages, missing=None: ({0: 100.0}, {0: "c0:x"}, {}))
    pl = _pl()
    pl.note_event("pass_end")
    assert pl.step(d) is True
    assert len(pl.lines) == 1 and pl.counters["no_snapshot"] == 0, (pl.counters, pl.lines)


def test_a_structure_mutated_by_the_scheduler_thread_is_read_again_and_another_error_is_not_swallowed(monkeypatch):
    calls = {"n": 0}

    def once(driver, epoch, events, t0):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("dictionary changed size during iteration")
        return "SNAP"

    monkeypatch.setattr(PL, "_snapshot_once", once)
    assert PL.snapshot_from_driver(None, 1, ()) == "SNAP" and calls["n"] == 2          # asked again, as the aux plan does
    calls["n"] = 0
    monkeypatch.setattr(PL, "_snapshot_once", lambda *a: (_ for _ in ()).throw(RuntimeError("something else")))
    with pytest.raises(RuntimeError, match="something else"):
        PL.snapshot_from_driver(None, 1, ())                                              # only the named race is retried
    monkeypatch.setattr(PL, "_snapshot_once", lambda *a: (_ for _ in ()).throw(RuntimeError("changed size")))
    with pytest.raises(RuntimeError, match="changed size"):
        PL.snapshot_from_driver(None, 1, ())                                              # three tries, then it is a real error


def test_probe_cards_names_an_unreadable_card_and_never_substitutes_a_mirror(monkeypatch):
    from flliper.srt import formhp_peer_vram as PV

    monkeypatch.setattr(PV, "nvml_free_mib", lambda card: None)
    p, parts, g = PL.probe_cards((PL.Stage("p0", P1, 1),))
    assert p == {1: None} and "nvml-nicht-lesbar" in parts[1]
    monkeypatch.setattr(PV, "nvml_free_mib", lambda card: 5000.0)
    p, parts, g = PL.probe_cards((PL.Stage("p0", P1, 1),))
    assert p[1] == pytest.approx(5000.0 - 400.0)                      # no Haushalt armed: the near-OOM floor


def test_p_of_the_5090_is_free_less_books_floor_kvtop_and_the_decided_pass(monkeypatch):
    from flliper.srt import formhp_chunk_fit as CF
    from flliper.srt import formhp_kv_elastic as KE

    monkeypatch.setattr(CF, "measure_event_avail", lambda torch=None, with_startable=True: {"avail_mib": 3000.0, "reserve_mib": 0.0, "line_mib": 912.0})
    monkeypatch.setattr(CF, "pend_price_floor_mib", lambda raw=False: 300.0)
    ex = types.SimpleNamespace(kv_top_unmapped_bytes=lambda: 100 << 20, level_mib=lambda: 127.0, ceiling_room_mib=lambda: 1270.0,
                               arena=types.SimpleNamespace(k_cap=80, slots_boot=74))
    monkeypatch.setattr(KE, "installed", lambda: ex)
    p, parts, g = PL.probe_cards((PL.Stage("5090", HOST, 0),))
    assert p[0] == pytest.approx(1688.0) and "kvtop(100)" in parts[0] and "pend(300)" in parts[0]
    assert g[0] == (6 + min(int((2088 - 100) // 127), int(1270 // 127)), 6)   # granted = mapped + what P pays in levels, bounded by the VA room (10 levels)


# ---- wiring pins --------------------------------------------------------------------------------------------------------
def test_the_module_executes_nothing_and_carries_no_one_gb_line():
    src = inspect.getsource(PL)
    for banned in ("_launch(", "set_transient", "grow_ceiling(", "shrink_ceiling(", "_launch_moves", "tables.tier_of[", "1024"):
        assert banned not in src.replace('"1024"', ""), banned
    assert "FLLIPER_FORMHP_PLACER" in src


def test_the_events_and_the_boundary_are_wired_once_each():
    from flliper.srt import formhp_kv_elastic as KE
    from flliper.srt import formhp_vram_haus as VH
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    sc = inspect.getsource(SC)
    assert sc.count("_placer.step(self)") == 3                                          # idle advance (_plan), tick(grant=True), grant()
    plan = inspect.getsource(SC.CascadeSwapDriver._plan)
    body = inspect.getsource(SC.CascadeSwapDriver._plan_body)
    assert "_placer.step(self)" in plan and "_placer.step(self)" not in body           # AFTER the real plans' submits, in ``_plan``'s finally
    assert plan.index("finally") < plan.index('getattr(self, "_idle", False)') < plan.index("_placer.step(self)")   # ... and ONLY on the idle advance (BLOCKER E)
    tk = inspect.getsource(SC.CascadeSwapDriver.tick)
    assert tk.index("self._tick_ev.set()") < tk.index("_placer.step(self)")
    gr = inspect.getsource(SC.CascadeSwapDriver.grant)
    assert gr.index("self._tick_ev.set()") < gr.index("_placer.step(self)")
    assert "_placer.note_heat(int(inv_sig))" in sc and "_placer.PLACER." not in sc      # the module wrapper (try inside), never the object
    for name in ("commit", "static"):
        assert f'_placer.note_event("{name}")' in sc
    assert '_placer.note_soft("refused")' in sc and '_placer.note_event("refused")' not in sc   # a refused job is only collected (C rest)
    assert "_placer.summary_text()" in sc
    vh = inspect.getsource(VH)
    for name in ("pass_start", "pass_end", "room_landed", "request_end", "seat"):
        assert f'_placer_event("{name}")' in vh, name
    ke = inspect.getsource(KE)
    for name in ("grow", "shrink", "mapup_commit"):
        assert f'_placer_event("{name}")' in ke, name
    g = inspect.getsource(KE.HostKvElastic._grow)
    assert g.index("raise ElasticRefused(busy_map)") < g.index('_placer_event("grow")')   # a refused grow is no event


def test_the_hauptverteiler_events_reach_the_placer_by_name():
    from flliper.srt import formhp_vram_haus as VH

    VH._placer_event("pass_end")
    assert PL.PLACER.pending["pass_end"] == 1 and PL.PLACER.epoch == 1


def test_the_switch_is_a_registered_envbool_default_on():
    from flliper.srt.environ import envs

    assert bool(envs.FLLIPER_FORMHP_PLACER.get()) is True


def test_the_feature_effect_is_registered_as_an_instrument_and_observed():
    from flliper.srt import feature_effect as fe

    pl = _pl()
    pl.note_event("pass_end")
    pl.step(None, lambda d, ep, ev: _snap_with_epoch(ep, ev))
    assert PL.FE_NAME in fe._FEATURES
    v = PL._verdict(fe._FEATURES[PL.FE_NAME], 60.0)
    assert v[0] == "INFO"


def test_the_summary_tail_counts_events_lines_and_cost_including_the_scheduler_threads_own():
    pl = _pl()
    pl.note_event("pass_end")
    pl.step(None, lambda d, ep, ev: _snap_with_epoch(ep, ev))
    t = pl.summary_text()
    assert " platz=events:1,heat_edges:0,computed:1,lines:1,prefill_lines:0,stale:0" in t and "sched_ms_p50/p99:" in t and "rechen_ms_p50/p99:" in t and "aufstieg_ms_p50/p90:" in t


def test_an_exact_key_tie_goes_to_the_sitting_expert_and_among_challengers_to_the_lower_id():
    # the challenger's heat equals the sitting expert's heat + its bonus (0 + min_gain 4): keys tie, the sitter keeps the row
    r = PL.solve(snap([4.0, 0.0], [CPU, HOST], {HOST: 2, P1: 0}))
    assert int(r.soll[0][1]) == 0 and int(r.soll[0][0]) == 2 and len(r.d_layer) == 0
    # three equal challengers for one row: the lowest id
    r = PL.solve(snap([5.0, 5.0, 5.0], [CPU, CPU, CPU], {HOST: 2, P1: 0}))
    assert int(r.soll[0][0]) == 0 and int(r.soll[0][1]) == 2 and int(r.soll[0][2]) == 2


def test_no_event_measurement_of_the_5090_is_an_unknown_p_not_a_zero(monkeypatch):
    from flliper.srt import formhp_chunk_fit as CF

    monkeypatch.setattr(CF, "measure_event_avail", lambda torch=None, with_startable=True: None)
    p, parts, g = PL.probe_cards((PL.Stage("5090", HOST, 0),))
    assert p == {0: None} and "keine-messung" in parts[0] and g == {}


# ---- review 2 (ZP2B3 e38de77b14): BLOCKER E, C rest, the device, the startable line ------------------------------------------------
def test_a_refused_job_is_only_collected_and_printed_with_the_next_hard_event_never_a_trigger():
    pl = _pl()
    mk = lambda d, ep, ev: _snap_with_epoch(ep, ev)  # noqa: E731
    e0 = pl.epoch
    for _ in range(50):
        pl.note_soft("refused")                       # "can repeat at every boundary"
    assert pl.epoch == e0 and not pl.pending and pl.step(None, mk) is False and not pl.lines
    pl.note_event("commit")
    assert pl.step(None, mk) is True
    assert "ereignis=commit+refusedx50" in pl.lines[0] and not pl.soft and pl.counters["soft_refused"] == 50
    assert PL.note_soft("refused") is None            # the module wrapper never raises


def test_the_hand_over_happens_at_grant_and_after_the_tick_grant_never_in_the_pre_replay_stretch(monkeypatch):
    """BLOCKER E (casc: a thread woken at the head of the replay's pre-stretch takes the GIL, v_tick 2.0-2.4 ms per round): the deferred tick only marks, grant() hands over."""
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    seen = []
    monkeypatch.setattr(SC._placer, "step", lambda d: seen.append("step") or False)
    d = types.SimpleNamespace(_grant_due=True, _tick_ev=threading.Event())
    SC.CascadeSwapDriver.grant(d)
    assert seen == ["step"] and d._tick_ev.is_set() and d._grant_due is False
    SC.CascadeSwapDriver.grant(d)                      # no grant held: nothing handed over twice
    assert seen == ["step"]
    # _plan: a round boundary (not idle) hands over NOTHING; the idle advance does
    seen.clear()
    d2 = types.SimpleNamespace(_plan_body=lambda: None, _plans_done=0, _idle=False)
    SC.CascadeSwapDriver._plan(d2)
    assert seen == [] and d2._plans_done == 1
    d2._idle = True
    SC.CascadeSwapDriver._plan(d2)
    assert seen == ["step"]


def test_a_deferred_round_tick_marks_only_and_the_hand_over_sits_in_the_grant_branch_of_tick():
    """the real tick() needs a full driver; the two branches are pinned in the source: ``grant=True`` hands over after the grant, ``grant=False`` (tick_deferred) only holds ``_grant_due``."""
    import inspect

    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    src = inspect.getsource(SC.CascadeSwapDriver.tick)
    i = src.index("        if grant:\n")
    j = src.index("        else:\n            self._grant_due = True")
    k = src.index("tn = getattr(self.executor", j)
    grant_branch, deferred_branch = src[i:j], src[j:k]
    assert "_placer.step(self)" in grant_branch and "self._tick_ev.set()" in grant_branch
    assert "_placer.step" not in deferred_branch and "_grant_due = True" in deferred_branch
    # tick_deferred is the deferred form (grant=False): nothing is handed over before the replay
    assert "self.tick(grant=False)" in inspect.getsource(SC.CascadeSwapDriver.tick_deferred)


def test_the_worker_sets_the_host_card_in_its_initializer(monkeypatch):
    """an unset device would read device 0 and open a primary context there behind the Hauptverteiler (mem_get_info() without a device)."""
    import torch

    dev = types.SimpleNamespace(type="cuda")
    got = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda d: got.append(("dev", threading.current_thread().name, d)))
    pl = PL.Placer()
    pl.keep_lines = 3
    pl.note_event("pass_end")
    d = types.SimpleNamespace(device=dev)
    pl.step(d, lambda dd, ep, ev: _snap_with_epoch(ep, ev))
    pl.fut.result(timeout=5.0)
    pl._pool.shutdown(wait=True)
    assert got and got[0][0] == "dev" and got[0][1].startswith("formhp-placer") and got[0][2] is dev
    got.clear()
    pl2 = PL.Placer()
    pl2.note_event("pass_end")
    pl2.step(types.SimpleNamespace(), lambda dd, ep, ev: _snap_with_epoch(ep, ev))   # a driver without a device: nothing is set, nothing raises
    pl2.fut.result(timeout=5.0)
    pl2._pool.shutdown(wait=True)
    assert got == []


def test_the_placers_measurement_does_not_ask_the_scheduler_threads_startable_fact(monkeypatch):
    from flliper.srt import formhp_chunk_fit as CF

    called = []
    monkeypatch.setattr(CF, "prefill_startable_now", lambda: called.append(1) or (True, True))
    fake = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True, mem_get_info=lambda: (3000 << 20, 32000 << 20)))
    m = CF.measure_event_avail(fake, with_startable=False)
    assert m is not None and called == [] and m["prefill_waits"] is False and m["startable_known"] is False
    m2 = CF.measure_event_avail(fake)                   # the Hauptverteiler's own event keeps asking
    assert called == [1] and m2["prefill_waits"] is True
    import inspect

    assert "with_startable=False" in inspect.getsource(PL._p_host)
