"""formhp-backlog-1027: a plan that leaves several jobs' worth of pairs behind opens the cascade's repair window.

formb107 (8af948677f, 1027_144219): after the probe switched phase the jobs left 875-2406 pairs behind jobs of 314-457,
each job 2-4 s (pace waits, gate waits, a COMMIT in 22-57 round boundaries) for ~0.7 s of staging; urgent=0 on all of
them -- the drift trigger never fired. Pinned here:

(1) deferred >= max(BACKLOG_MIN, BACKLOG_RATIO x taken) opens the window (named once, counted);
(2) below the bound, an idle push, a job of nothing, the switch off, the window length 0, a held prefill room: no window;
(3) the job of that very plan is a repair job (urgent: unpaced staging, one-part commit, parallel lanes);
(4) defaults on.
"""
from __future__ import annotations

import os
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402


def _driver():
    d = sc.CascadeSwapDriver.__new__(sc.CascadeSwapDriver)
    d.state, d.disabled, d.skips = d.IDLE, None, {}
    d._done, d._tick_ev = threading.Event(), threading.Event()
    d._urgent_until = 0.0
    d.urgent_jobs = 0
    return d


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("FLLIPER_FORMHP_SWAP_BACKLOG", "FLLIPER_FORMHP_SWAP_BACKLOG_RATIO", "FLLIPER_FORMHP_SWAP_BACKLOG_MIN"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_URGENT_S", "8")


def test_a_backlog_of_several_jobs_opens_the_repair_window(caplog):
    d = _driver()
    caplog.set_level("INFO", sc.logger.name)
    assert d.backlog_check(False, 432, 2406) and d.urgent_now() and d.skips["backlog"] == 1
    assert d.backlog_check(False, 314, 1465) and d.skips["backlog"] == 2
    opened = [r for r in caplog.records if "backlog=" in r.getMessage()]
    assert len(opened) == 1, "named once per opening, renewed silently"


@pytest.mark.parametrize("unbounded,took,deferred", [
    (False, 423, 170),   # formb107 job 1: less than a job behind
    (False, 192, 300),   # under ratio x took (384)
    (False, 64, 200),    # under the floor (256)
    (True, 400, 5000),   # idle push: unpaced and one part already
    (False, 0, 5000),    # nothing taken (every pair refused): not a throughput problem
])
def test_no_window_below_the_bound(unbounded, took, deferred):
    d = _driver()
    assert not d.backlog_check(unbounded, took, deferred) and not d.urgent_now()


def test_switch_off_window_length_zero_and_held_room(monkeypatch):
    d = _driver()
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_BACKLOG", "0")
    assert not d.backlog_check(False, 400, 5000)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_BACKLOG", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_URGENT_S", "0")
    assert not d.backlog_check(False, 400, 5000)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_URGENT_S", "8")
    d.room_held = lambda: True
    # formhp-chain-1027: a backlog under a held room opens the window PEERS-ONLY (CPU <-> 3080; the driver plans with
    # executor.peers_only = room_now()); was: no window -- nothing moved below the 5090 for the whole prefill
    assert d.backlog_check(False, 400, 5000) and d.urgent_now() and d.room_now()


def test_the_job_of_that_plan_is_a_repair_job(monkeypatch):
    d = _driver()
    d._idle = False
    d.settings = types.SimpleNamespace(idle_push=True, background=True, lfu=True)
    d._pre, d.prewait_stats = None, {"plans": 0, "used": 0, "stale": 0, "ms": 0.0, "ms_max": 0.0}
    d.next_job, d.ticks = 7, 100
    d.executor = types.SimpleNamespace()
    d.mailbox = types.SimpleNamespace(xfer={})
    d.control = types.SimpleNamespace(acked=lambda: False)
    chosen = [object()] * 432
    d._plan_compute = lambda unbounded: (chosen, {0: 432}, 0, 2406, float("nan"), float("nan"))
    # formhp-noinline-1107: the production driver (background True) never plans inline -- the finished plan is TAKEN (what this test is about is the job
    # made of it); the commit form comes from the aux result
    d._take_pre = lambda unb: d._plan_compute(unb)
    d._pre_flip = False
    d._aux_step = lambda cause="boundary": (False, None, None)
    d._build_items = lambda job: None
    started = []
    d._run_bg = lambda fn: started.append(fn)
    # the merged cpuswap / kvahead paths of _plan / _launch: no flip, no ladder job, a plain mover
    d._flip_ready, d._flip_on, d.ahead_due = (lambda: None), (lambda: False), (lambda: False)
    d.holder, d._overlap_ok = None, (lambda job: False)
    d.store = types.SimpleNamespace(mover=types.SimpleNamespace())
    d._plan()
    assert d.job is not None and d.job.urgent and d.urgent_jobs == 1 and started
    # a plan that leaves little behind stays a paced job
    d2 = _driver()
    d2.__dict__.update({k: v for k, v in d.__dict__.items() if k not in ("job", "skips", "_urgent_until", "urgent_jobs")})
    d2._plan_compute = lambda unbounded: (chosen, {0: 432}, 0, 170, float("nan"), float("nan"))
    d2._take_pre = lambda unb: d2._plan_compute(unb)
    d2._plan()
    assert d2.job is not None and not d2.job.urgent


def test_defaults_on():
    on, ratio, floor = sc._backlog_env()
    assert on and ratio == 2.0 and floor == 256
