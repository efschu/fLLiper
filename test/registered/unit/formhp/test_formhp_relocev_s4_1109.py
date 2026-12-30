# SPDX-License-Identifier: Apache-2.0
"""formhp-relocev-1109 S4 (F4 of raumopfer-cpu-fix-1109.md): the room wish has PRIORITY over the cascade's other jobs.

Pinned (CPU only; the real ``CascadeSwapDriver.drop_for_room`` on the v100_room driver, the real ``HostKvElastic._lane_hold`` on the growlane stub):
  * a non-room job (pair / ring / back) that edited nothing (STAGING_DOWN, STAGING_UP before its LAND) is dropped through ``yield_to_kv`` WITHOUT waiting (< 5 ms), maps
    untouched; the staging thread's end is the event (``notify("stopped")``), the room 'out' job starts at the next wake;
  * a job in its edit (COMMITTING, a flip job whose LAND is out) is NOT dropped: its commit is the event; the room's own 'out' job is never dropped;
  * ``_lane_hold`` calls it for a foreign job under LEND_NOCPU instead of waiting behind it (the 9.4-s pair job of 7xa); MUTANT ``drop_for_room`` always None -> the lend waits
    behind the job for every retry (red);
  * bundling: ``room_moves`` carries every victim the caps allow into ONE job (300 victims, caps for 300 -> one job); with narrower caps two jobs follow each other,
    the second planned at once behind the first's COMMIT (the pipeline, S3) -- no wait between;
  * ``bundle=`` in FORMHP-RELOC-EV for room 'out' jobs, the plan-application ms (``launch_ms``) and the tracer's cost per step in FEATURE-EFFECT reloc-event (risk 4).
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import test_formhp_growlane_1107 as GL  # noqa: E402
import test_formhp_v100_room_1106 as TR  # noqa: E402
from flliper.srt import formhp_kv_elastic as KE  # noqa: E402
from flliper.srt import formhp_v100_room as vr  # noqa: E402
from flliper.srt.layers.moe import formhp_cascade_wake as cw  # noqa: E402
from flliper.srt.layers.moe import formhp_reloc_ev as rev  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

T4 = GL.T4


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in ("FLLIPER_FORMHP_ROOM_PREEMPT", cw.SAFEPOINT_ENV, "FLLIPER_FORMHP_LEND_NOCPU"):
        monkeypatch.delenv(k, raising=False)
    cw.reset_for_tests()
    rev.reset_for_tests()
    vr.reset_for_tests()
    yield
    cw.reset_for_tests()
    rev.reset_for_tests()
    vr.reset_for_tests()


def _driver(room=None, state=None, **kw):
    d = TR._driver()
    d.disabled = None
    d._done, d._up_done, d._tick_ev = threading.Event(), threading.Event(), threading.Event()
    d._done.set()
    d._up_done.set()
    d._cancel = False
    d._commit_pending = []
    d._bg_error = d._up_error = None
    d._urgent_until = 0.0
    d.urgent_jobs = 0
    d.state = state or d.STAGING_DOWN
    d.job = types.SimpleNamespace(id=329, room=room, flip=True, land_sent=False, up=[], bup=[], path={}, moves=[(0, 1, 0, 0, 1, 2)], programs=[1])
    for k, v in kw.items():
        setattr(d.job, k, v)
    return d


def test_a_pair_job_that_edited_nothing_is_dropped_without_waiting_and_the_maps_stay():
    d = _driver()
    tier0 = np.asarray(d.executor.tables.tier_of).copy()
    t0 = time.perf_counter()
    assert d.drop_for_room() is True
    assert time.perf_counter() - t0 < 0.05
    assert d.job is None and d.state == d.IDLE and d.skips["room_preempt"] == 1 and d.skips["kv_cancel"] == 1
    assert np.array_equal(np.asarray(d.executor.tables.tier_of), tier0)


def test_a_back_job_and_a_flip_job_before_its_land_go_too_a_room_out_job_never():
    d = _driver(room="back")
    assert d.drop_for_room() is True and d.job is None
    d = _driver(state=D_UP(), land_sent=False)
    assert d.drop_for_room() is True
    d = _driver(room="out")
    assert d.drop_for_room() is None and d.job is not None and "room_preempt" not in d.skips


def D_UP():
    return sc.CascadeSwapDriver.STAGING_UP


def test_a_job_in_its_edit_is_not_dropped_its_commit_is_the_event():
    d = _driver(state=sc.CascadeSwapDriver.COMMITTING)
    assert d.drop_for_room() is False and d.job is not None
    d = _driver(state=sc.CascadeSwapDriver.STAGING_UP, land_sent=True)       # the LAND is out: the peers hold copies, the flip is next
    assert d.drop_for_room() is False and d.job is not None and "room_preempt" not in d.skips
    d = _driver()
    d._pf2b_swap = types.SimpleNamespace(state="commit_moved")
    assert d.drop_for_room() is False


def test_a_staging_thread_still_in_its_unit_is_answered_at_once_and_the_end_is_the_event():
    d = _driver()
    d._done.clear()
    t0 = time.perf_counter()
    assert d.drop_for_room() is False
    assert time.perf_counter() - t0 < 0.005, "no host wait"
    assert d._cancel and d.skips["room_preempt_stopping"] == 1 and d.job is not None
    d._done.set()                                                            # the unit ended (its finally rings notify("stopped"))
    assert d.drop_for_room() is True and d.job is None


def test_switches_off_keep_the_old_rule(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_PREEMPT", "0")
    d = _driver()
    assert d.drop_for_room() is None and d.job is not None
    monkeypatch.delenv("FLLIPER_FORMHP_ROOM_PREEMPT")
    monkeypatch.setenv(cw.SAFEPOINT_ENV, "0")
    d = _driver()
    assert d.drop_for_room() is None, "the pair job keeps the old wait behind it; only 'back' keeps drop_room_back"


# ---------------------------------------------------------------------------------------------------------------------------------------------
# _lane_hold: the foreign job is dropped, not waited for
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _lane(d, ex, kind="pair"):
    d.room_job_state = lambda: sc.RoomJobState(d.job is not None and bool(d.job.room), False if d.job is not None else True, 5,
                                               d.job.id if d.job is not None else -1, 0, 0.0, (d.job.room or "pair") if d.job is not None else "")


def test_the_lane_hold_drops_the_foreign_job_and_goes_on_to_the_room_job():
    d, ex = GL._stub(room_floor=0)
    d.__dict__.update({k: v for k, v in _driver().__dict__.items() if k in ("_done", "_up_done", "_tick_ev", "_cancel", "_commit_pending", "_bg_error", "_up_error", "_urgent_until", "urgent_jobs", "disabled")})
    d.state = d.STAGING_DOWN
    d.job = types.SimpleNamespace(id=329, room=None, flip=True, land_sent=False, up=[], bup=[], path={}, moves=[(0, 1, 0, 0, 1, 2)], programs=[1])
    _lane(d, ex)
    msg = ex._lane_hold(200, "room")
    assert d.job is None and d.skips["room_preempt"] == 1 and ex.counters["lane_preempt"] == 1
    assert msg and "job due" in msg, "after the drop the room job is DUE and the grow waits for it as for any room job"
    assert KE.LEND_NOCPU["foreign_waits"] == 0, "no wait behind the foreign job"


def test_mutant_drop_for_room_always_none_waits_behind_the_foreign_job(monkeypatch):
    d, ex = GL._stub(room_floor=0)
    d.__dict__.update({k: v for k, v in _driver().__dict__.items() if k in ("_done", "_up_done", "_tick_ev", "_cancel", "_commit_pending", "_bg_error", "_up_error", "_urgent_until", "urgent_jobs", "disabled")})
    d.state = d.STAGING_DOWN
    d.job = types.SimpleNamespace(id=329, room=None, flip=True, land_sent=False, up=[], bup=[], path={}, moves=[(0, 1, 0, 0, 1, 2)], programs=[1])
    _lane(d, ex)
    d.drop_for_room = lambda: None                                            # the mutant
    ex._lane_hold(200, "room")
    with pytest.raises(AssertionError):
        assert d.job is None, "the real test: the foreign job is gone"
    assert KE.LEND_NOCPU["foreign_waits"] == 1


# ---------------------------------------------------------------------------------------------------------------------------------------------
# bundling (D6)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _room_moves(n, caps_down, per_layer_cap):
    L = 2
    tier_of = np.zeros((L, 400), np.uint8)
    slot_of = np.tile(np.arange(400, dtype=np.int16), (L, 1))
    victims = {l: list(range(n // L)) for l in range(L)}
    heat = np.ones((L, 400))
    spares = lambda l, t: list(range(1000, 1000 + 400))   # noqa: E731
    caps = {(l, 2): per_layer_cap for l in range(L)}
    held = lambda l, t: False   # noqa: E731
    return vr.room_moves(tier_of, slot_of, vr.VictimSet(victims), heat, [2], spares, {2: caps_down}, held, lambda l: (), caps)


def test_all_victims_the_caps_allow_go_into_one_job_the_rest_into_the_next_at_once():
    moves = _room_moves(300, caps_down=300, per_layer_cap=150)
    assert len(moves) == 300, "caps for all 300: ONE job carries every victim"
    first = _room_moves(300, caps_down=192, per_layer_cap=150)
    assert len(first) == 192, "the mailbox share bounds one job"
    # the remaining victims are the next job; planned at once behind the COMMIT (the pipeline: no wait between the jobs)
    d = sc.CascadeSwapDriver.__new__(sc.CascadeSwapDriver)
    d._s2 = True
    d.records_sent = 3
    d.skips = {}
    d.hold = None
    d._cancel = False
    d._commit_pending = []
    d.control = types.SimpleNamespace(n_sent=7, last_kind=sc.KIND_COMMIT)
    d._note_commit_reads(types.SimpleNamespace(flip=True, land_sent=True))   # a room 'out' job is a flip job whose LAND is acked: its COMMIT reads no DOWN row (review B1)
    assert d._pipeline_ok(), "the second job of the bundle plans behind the first's COMMIT ack"


def test_the_bundle_index_counts_consecutive_room_out_jobs_and_resets(caplog):
    caplog.set_level(logging.INFO, logger=rev.logger.name)
    rev._CFG["said"] = True
    rev.set_on(True)
    seen = []

    class _Dr:
        def __init__(self):
            self.__dict__["_bundle_n"] = 0

    inner = lambda self, job: seen.append(job.room)   # noqa: E731
    launch = rev.wrap_launch(inner)
    d = _Dr()
    d.skips = {}
    d._idle = True
    d.room_now = lambda: False
    d._run_tick = False
    jobs = [types.SimpleNamespace(room="out") for _ in range(3)] + [types.SimpleNamespace(room=None)] + [types.SimpleNamespace(room="out")]
    for j in jobs:
        launch(d, j)
    assert [getattr(j, "bundle", 0) for j in jobs] == [1, 2, 3, 0, 1]
    t = rev.tracker(d)
    assert len(t.launches) == 5 and all(m == "idle" for m, _r, _ms in t.launches)


def test_the_effect_names_the_plan_application_cost_and_the_tracers_own_cost():
    d = types.SimpleNamespace()
    t = rev.Tracker()
    for m, ms in (("idle", 2.0), ("idle", 4.0), ("decode", 30.0)):
        t.launches.append((m, m == "decode", ms))
    t.tracer_s, t.tracer_n = 0.002, 1000
    e = rev.effect(t)
    assert e["launch_n"] == 3 and e["launch_ms_max"] == 30.0 and e["launch_ms_p99_decode"] == 30.0 and e["launch_ms_p99_idle"] == 4.0
    assert e["tracer_us_per_step"] == pytest.approx(2.0) and e["tracer_steps"] == 1000.0
    for k in ("launch_ms_p50", "launch_ms_p99", "bundle_max"):
        assert k in e


def test_the_cascade_launch_is_wrapped_and_the_tracer_is_timed():
    assert getattr(sc.CascadeSwapDriver._launch, "__wrapped__", None) is not None
    src = open(rev.__file__).read()
    assert "t.tracer_s += time.perf_counter() - t_acc" in src
