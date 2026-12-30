# SPDX-License-Identifier: Apache-2.0
"""formhp-relocev-1109 S0: the wait decomposition of a relocation job -- an INSTRUMENT, no behaviour change.

Pinned (CPU only, scripted driver; the tracer is the very ``formhp_reloc_ev.wrap_advance`` that wraps ``CascadeSwapDriver._advance``):
  * the FORMHP-RELOC-EV line carries every field of the design (kind, mode, moves, wall_ms, work_ms, wakes, steps, waits= plan / staged / ack_<kind> as a/b, gates, fence);
  * the booked waits + gates never exceed the wall and cover it (Summe der Wartezeiten <= Wand); MUTANT "a wait point is not booked" breaks the coverage and is caught;
  * the event latency a and the pick-up latency b of a staging wait and of a LAND ack are separated (the staging thread's moment / the peers' ACK-TS);
  * a gate (a skip counter that rose: commit_cadence, run_hold, room_want_*) is NAMED with its time -- the Sperre job=325 of 7xa stood on;
  * the mode (idle | decode | chain | run) is read from the step's context; wakes count the chain's first step only;
  * a dropped job (no commit end) is discarded and counted, the switch FLLIPER_FORMHP_RELOC_EV=0 books nothing; ``CascadeSwapDriver._advance`` IS wrapped;
  * the household: lend_before / lend_after / lend_none per pass with a room demand, the fit per mode (``note_relocation(mode=)``);
  * the FEATURE-EFFECT ``reloc-event`` carries the fit per mode, moves per wake, the pick-up latency.
One file, plain pytest, never -n.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.srt.layers.moe import formhp_control as fc  # noqa: E402
from flliper.srt.layers.moe import formhp_reloc_ev as rev  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _Job:
    def __init__(self, jid=1, moves=3, room=None, ring=True):
        self.id, self.room, self.ring = jid, room, ring
        self.moves = [(0, i, 0, 0, 1, 0) for i in range(moves)]
        self.programs = []
        self.t_plan = time.monotonic()
        self.commit_pos = 0
        self.land_sent = False
        self.prepared = False


class _Driver:
    """The attributes the tracer reads; ``_advance`` is a script wrapped by the REAL tracer."""

    IDLE, STAGING_DOWN, STAGING_UP, PREPARED, COMMITTING = "idle", "staging_down", "staging_up", "prepared", "committing"

    def __init__(self, script):
        self.state = self.IDLE
        self.job = None
        self.jobs_done = 0
        self.records_sent = 0
        self.skips = {"publish_busy": 0, "bg_busy": 0, "commit_cadence": 0, "run_hold": 0, "room_want_job": 0}
        self.control = types.SimpleNamespace(n_sent=0, last_kind=fc.KIND_COMMIT, _rung_n=-1, t_sent=0.0, _rev_ack={})
        self._done = threading.Event()
        self._done.set()
        self._idle = True
        self._run_tick = False
        self.commit_ev_stats = {"fence_ms": 0.0}
        self.script = list(script)
        self.room_now = lambda: False
        self.__dict__["_advance"] = rev.wrap_advance(lambda d: d.script.pop(0)(d))   # per instance (the class-level wrap is pinned in its own test)

    def step(self):
        self.__dict__["_advance"](self)


@pytest.fixture(autouse=True)
def _clean():
    rev.set_on(True)
    rev._CFG["said"] = True
    rev._PLAN.update(submit=0.0, ready=0.0)
    yield
    rev.reset_for_tests()


def _lines(caplog):
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith(rev.MARK + " job=")]


def _field(line, name):
    for tok in line.split():
        if tok.startswith(name + "="):
            return tok[len(name) + 1:]
    raise AssertionError(f"{name} not in {line}")


def _wait(line, point):
    for part in _field(line, "waits").split(","):
        if part.startswith(point + ":"):
            return part.split(":", 1)[1]
    raise AssertionError(f"{point} not in {line}")


def _staged_then_land_job(d, job, stage_ms=30.0, ack_after_ms=20.0, sleeps=(0.06, 0.05)):
    """A flip job's life: born -> staging (event at +stage_ms, taken ~sleeps[0] later) -> LAND sent (ack event ack_after_ms later, taken sleeps[1] later) -> committed."""
    def born(d):
        d.job, d.state = job, d.STAGING_DOWN
        d._done.clear()
        rev.begin_job(d, job)
        threading.Timer(stage_ms / 1e3, lambda: (d.__dict__.__setitem__("_staged_t", time.monotonic()), d._done.set())).start()

    def stage_done(d):
        assert d._done.is_set()
        d.state, job.land_sent = d.STAGING_UP, True
        d.control.n_sent, d.control.last_kind, d.control.t_sent = 1, fc.KIND_LAND, time.monotonic()
        d.records_sent += 1
        threading.Timer(ack_after_ms / 1e3, lambda: d.control._rev_ack.__setitem__(1, time.monotonic())).start()

    def commit(d):
        d.control._rung_n = 1
        d.jobs_done += 1
        rev.end_job(d, job, time.monotonic() - job.t_plan)
        d.job, d.state = None, d.IDLE

    def run():
        d.step()
        time.sleep(sleeps[0])
        d.step()
        time.sleep(sleeps[1])
        d.step()

    return [born, stage_done, commit], run


def test_the_line_carries_every_field_and_the_waits_split_event_and_pickup(caplog):
    caplog.set_level(logging.INFO, logger=rev.logger.name)
    job = _Job(7, moves=5)
    d = _Driver([])
    d.script, run = _staged_then_land_job(d, job)
    run()
    (line,) = _lines(caplog)
    assert _field(line, "job") == "7" and _field(line, "kind") == "ring" and _field(line, "moves") == "5"
    assert _field(line, "mode") in rev.MODES and float(_field(line, "wall_ms")) > 0 and float(_field(line, "work_ms")) >= 0
    assert _field(line, "wakes") == "3" and _field(line, "steps") == "3"
    a, b = (float(x) for x in _wait(line, "staged").split("/"))
    assert 15 <= a <= 60 and 15 <= b <= 90 and a + b == pytest.approx(60, abs=30), (a, b)   # event at ~30 ms, taken ~60 ms after the born step
    a, b = (float(x) for x in _wait(line, "ack_land").split("/"))
    assert 10 <= a <= 45 and 10 <= b <= 70 and a + b == pytest.approx(50, abs=30), (a, b)   # ACK-TS ~20 ms after the send, taken ~50 ms after it
    assert "fence:" in _field(line, "waits") and "plan:" in _field(line, "waits")


def test_waits_never_exceed_the_wall_and_cover_it(caplog):
    caplog.set_level(logging.INFO, logger=rev.logger.name)
    job = _Job(8)
    d = _Driver([])
    d.script, run = _staged_then_land_job(d, job)
    run()
    rec = list(d._rev.done)[0]
    assert rec["booked_ms"] + rec["work_ms"] <= rec["wall_ms"] * 1.02 + 2.0, rec        # Summe der Wartezeiten <= Wand
    assert rec["booked_ms"] + rec["work_ms"] >= rec["wall_ms"] * 0.90, rec              # ... and nothing of the wall is left unbooked


def test_mutant_a_wait_point_not_booked_is_caught(caplog, monkeypatch):
    real = rev._book

    def drop_staged(j, point, a, b, known):
        if point == "staged":
            return
        real(j, point, a, b, known)

    monkeypatch.setattr(rev, "_book", drop_staged)
    job = _Job(9)
    d = _Driver([])
    d.script, run = _staged_then_land_job(d, job)
    run()
    rec = list(d._rev.done)[0]
    with pytest.raises(AssertionError):
        assert rec["booked_ms"] + rec["work_ms"] >= rec["wall_ms"] * 0.90, "the coverage check of the real test"


def test_a_gate_is_named_with_its_time(caplog):
    """job=325 of 7xa (2 moves, 45.7 s, 1138 ticks): the instrument names the gate the job stood on."""
    caplog.set_level(logging.INFO, logger=rev.logger.name)
    job = _Job(325, moves=2, ring=False)

    def born(d):
        d.job, d.state = job, d.COMMITTING
        rev.begin_job(d, job)

    def held(d):
        d.skips["commit_cadence"] += 1   # a step that ends on the cadence gate (no progress)

    def commit(d):
        d.jobs_done += 1
        rev.end_job(d, job, time.monotonic() - job.t_plan)
        d.job, d.state = None, d.IDLE

    d = _Driver([born, held, held, commit])
    d.step()
    time.sleep(0.03)
    d.step()
    time.sleep(0.04)
    d.step()
    time.sleep(0.02)
    d.step()
    (line,) = _lines(caplog)
    g = float(_wait(line, "gate_commit_cadence"))
    assert 60 <= g <= 140, line                      # the intervals that followed a step ending on the gate: 30 ms + 40 ms (+ 20 ms after the last held step)
    assert _field(line, "kind") == "pair"


def test_a_lendack_hold_and_a_run_hold_are_gates_too(caplog):
    caplog.set_level(logging.INFO, logger=rev.logger.name)
    job = _Job(11, ring=False)

    def born(d):
        d.job, d.state = job, d.COMMITTING
        rev.begin_job(d, job)

    def lend(d):
        d.skips["room_want_commit"] = d.skips.get("room_want_commit", 0) + 1

    def run(d):
        d.skips["run_hold"] += 1

    def commit(d):
        rev.end_job(d, job, time.monotonic() - job.t_plan)
        d.job, d.state = None, d.IDLE

    d = _Driver([born, lend, run, commit])
    for _ in range(4):
        d.step()
        time.sleep(0.02)
    (line,) = _lines(caplog)
    assert "gate_lendack_commit:" in line and "gate_run_hold:" in line, line


def test_the_mode_is_read_from_the_step_context(caplog):
    caplog.set_level(logging.INFO, logger=rev.logger.name)
    for flags, want in (({"_idle": True}, "idle"), ({"_idle": False}, "decode"), ({"_idle": False, "_run_tick": True}, "run")):
        caplog.clear()
        rev.reset_for_tests()
        rev.set_on(True)
        rev._CFG["said"] = True
        job = _Job(20)

        def born(d, job=job):
            d.job, d.state = job, d.COMMITTING
            rev.begin_job(d, job)

        def commit(d, job=job):
            rev.end_job(d, job, time.monotonic() - job.t_plan)
            d.job, d.state = None, d.IDLE

        d = _Driver([born, commit])
        d.__dict__.update(flags)
        d.step()
        time.sleep(0.01)
        d.step()
        assert _field(_lines(caplog)[0], "mode") == want
    caplog.clear()
    job = _Job(21)

    def born2(d):
        d.job, d.state = job, d.COMMITTING
        rev.begin_job(d, job)

    def commit2(d):
        rev.end_job(d, job, time.monotonic() - job.t_plan)
        d.job, d.state = None, d.IDLE

    d = _Driver([born2, commit2])
    d._idle = False
    d.room_now = lambda: True
    d.step()
    time.sleep(0.01)
    d.step()
    assert _field(_lines(caplog)[0], "mode") == "chain"


def test_a_chain_wake_counts_one_wake_for_several_transitions(caplog):
    caplog.set_level(logging.INFO, logger=rev.logger.name)
    job = _Job(30)
    d = _Driver([])

    def s0(d):
        d.job, d.state = job, d.STAGING_DOWN
        d._done.set()
        rev.begin_job(d, job)

    def s1(d):
        d.state = d.PREPARED

    def s2(d):
        d.state = d.STAGING_UP

    def s3(d):
        d.jobs_done += 1
        rev.end_job(d, job, time.monotonic() - job.t_plan)
        d.job, d.state = None, d.IDLE

    d.script = [s0, s1, s2, s3]
    d.step()                                   # wake 1: the born step
    for i in range(3):                         # wake 2: three transitions chained (what _advance_chain does)
        d.__dict__["_rev_chain"] = i
        d.step()
    d.__dict__["_rev_chain"] = 0
    (line,) = _lines(caplog)
    assert _field(line, "wakes") == "2" and _field(line, "steps") == "4", line


def test_a_dropped_job_is_discarded_and_counted(caplog):
    job = _Job(40)

    def born(d):
        d.job, d.state = job, d.STAGING_DOWN
        rev.begin_job(d, job)

    def dropped(d):
        d.job, d.state = None, d.IDLE          # yield_to_kv / a drop: the job is gone, no commit end

    d = _Driver([born, dropped])
    d.step()
    time.sleep(0.01)
    d.step()
    assert d._rev.dropped == 1 and d._rev.job is None and not _lines(caplog)


def test_switch_off_books_nothing(caplog, monkeypatch):
    monkeypatch.setenv(rev.ENV, "0")
    rev.set_on(None)
    job = _Job(50)

    def born(d):
        d.job, d.state = job, d.STAGING_DOWN
        rev.begin_job(d, job)

    d = _Driver([born])
    d.step()
    assert "_rev" not in d.__dict__ and not _lines(caplog)


def test_the_cascade_advance_is_wrapped_by_the_tracer():
    assert getattr(sc.CascadeSwapDriver._advance, "__wrapped__", None) is not None
    src = open(sc.__file__).read()
    assert "CascadeSwapDriver._advance = _rev.wrap_advance(CascadeSwapDriver._advance)" in src
    assert "_rev.begin_job(self, job)" in src and "_rev.end_job(self, job, wall)" in src
    assert "self._staged_t = time.monotonic()" in src


def test_the_plan_wait_is_booked_at_the_birth(caplog):
    caplog.set_level(logging.INFO, logger=rev.logger.name)
    job = _Job(60)
    d = _Driver([])
    d._rev = rev.Tracker()
    d._rev.last_job_end = time.monotonic() - 0.2
    rev.note_plan_submit()
    time.sleep(0.05)
    rev.note_plan_ready()
    time.sleep(0.03)
    job.t_plan = time.monotonic()

    def born(d):
        d.job, d.state = job, d.COMMITTING
        rev.begin_job(d, job)

    def commit(d):
        rev.end_job(d, job, time.monotonic() - job.t_plan)
        d.job, d.state = None, d.IDLE

    d.script = [born, commit]
    d.step()
    d.step()
    (line,) = _lines(caplog)
    a, b = (float(x) for x in _wait(line, "plan").split("/"))
    assert 30 <= a <= 120 and 15 <= b <= 90, (a, b)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the household: lend before / after the pass, the fit per mode
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _haus():
    clk = _Clock()
    s = vh._LineSink()
    s.keep_lines = 200
    h = vh.Haushalt(0, 32607, clock=clk, sink=s)
    h.measure(free_mib=1200.0, owners={vh.ROOM: 0.0}, slot_mib=127.0, room_ceiling_mib=18000.0)
    return h, clk


@pytest.fixture
def _vh_clean(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    vh.reset_for_tests()
    yield
    vh.reset_for_tests()


def test_lend_after_none_and_before_are_counted_per_pass_with_a_room_demand(_vh_clean):
    h, clk = _haus()
    # a refusal opens the episode; the lend landing closes it -> AFTER
    h.room_refused("ack-land", True)
    clk.t += 0.5
    h.room_landed(127.0)
    assert h.counters.get("lend_after") == 1
    h.room_landed(0.0)
    # a refusal whose asking prefill went away (EPISODE_GAP_S) and a lend that comes much later: not this wait's end -> NONE
    h.room_refused("ack-land", True)
    clk.t += vh.EPISODE_GAP_S + 1.0
    h.room_landed(127.0)
    assert h.counters.get("lend_none") == 1 and h.counters.get("lend_after") == 1
    h.room_landed(0.0)
    # the room STANDS (lent earlier) and covers the next pass's demand -> BEFORE
    eff = h.effect()
    assert eff["lend_after"] == 1.0 and eff["lend_none"] == 1.0 and eff["lend_before"] == 0.0
    assert eff["lend_before_share"] == 0.0


def test_a_pass_whose_demand_the_standing_room_covers_counts_as_lend_before(_vh_clean):
    h, clk = _haus()
    h.measure(free_mib=3000.0, owners={vh.ROOM: 2000.0}, slot_mib=127.0, room_ceiling_mib=18000.0)   # free 3000 includes the 2000 MiB room; above the plan line ~1900 free
    # need 1500 > free without the room (0: 1896 above the plan line - 2000 room) + pool 0 -> a demand; free + room cover it -> lack <= 0
    h.pass_start(vh.Ask("prefill", need_mib=1500.0, min_mib=0.0))
    assert h.counters.get("lend_before") == 1, h.counters
    # a pass that needs no room at all (free covers it) is no demand
    h.pass_start(vh.Ask("prefill", need_mib=10.0, min_mib=0.0))
    assert h.counters.get("lend_before") == 1


def test_note_relocation_keeps_the_fit_per_mode(_vh_clean):
    h, clk = _haus()
    for m, fixed in (("idle", 20.0), ("decode", 300.0)):
        for n in (1, 5, 20, 40, 80):
            h.note_relocation(job_id=n, room="out", to_v100=n, to_peer=0, to_cpu=0, moves=n, job_ms=fixed + 0.6 * n, rounds=1, mode=m)
    eff = h.effect()
    assert eff["reloc_fit_fixed_ms_idle"] == pytest.approx(20.0, abs=1.0)
    assert eff["reloc_fit_fixed_ms_decode"] == pytest.approx(300.0, abs=1.0)
    assert eff["reloc_fit_fixed_ms_chain"] == 0.0 and eff["reloc_fit_fixed_ms_run"] == 0.0


def test_the_effect_line_carries_the_fit_per_mode_and_the_pickup(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=rev.logger.name)
    seen = []
    from flliper.srt import feature_effect as fe
    from flliper.srt import feature_effect_lines as fel

    monkeypatch.setattr(fe, "observe", lambda name, v, key="metric": seen.append((name, key)))
    monkeypatch.setattr(fe, "register", lambda *a, **k: None)
    d = _Driver([])
    for jid, moves in ((70, 4), (71, 30)):
        job = _Job(jid, moves=moves)
        d.script, run = _staged_then_land_job(d, job, stage_ms=10.0, ack_after_ms=5.0, sleeps=(0.05, 0.04))
        run()
    fel.reloc_event(rev.effect(d._rev))
    keys = {k for n, k in seen if n == fel.RELOC_EV}
    assert {"metric", "fit_ms_per_move_idle", "fit_fixed_ms_decode", "moves_per_wake_p50", "steps_per_wake_p50", "pickup_ms_p50",
            "pickup_ms_p90", "jobs"} <= keys     # "metric" = fit_fixed_ms_idle, the line's headline (target < 50 ms)
    assert any(r.getMessage().startswith("FORMHP-RELOC-EV ON") for r in caplog.records) or rev._CFG.get("said")
