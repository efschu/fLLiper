# SPDX-License-Identifier: Apache-2.0
"""formhp-exl3-1121 (warm 1): the seats' hold of the warm phases does not wait for a room job nobody launches (CPU only, plain pytest, never -n).

FINDING 22.11. -- ``FORMHP-CXXWARM BOOT FAIL phase=growbs-sampling-bs8 by=timeout`` in 2 of the last 9 boots (EXL3 13ae200748, NVFP4 d697f12ddc):
  * under the buffer-swap executor (formhp-buffer-swap-1119 S5c) ``CascadeSwapDriver._advance`` returns after ``_bufswap.tick()``: no planner of the cascade runs, a room job is
    never launched (0 of 3358 relocation jobs of a boot are room jobs), while ``_room_due`` keeps answering True;
  * the seats' hold (``set_seat_hold`` -> ``grow(why="seat-hold")`` -> ``_lane_hold_wait``, nocpu) waited for that job's COMMIT. Every GOOD boot ended the wait through the stall
    net "the cascade ticked 256 times without a plan step" (LEND-NOCPU end=gap wait_ms=783..837) -- a net that needs two asks inside 5 s;
  * with the asks further apart the wait state was dropped as "stale" at every ask (LANE-EPISODE end=stale asks=1 wait_ms=0, again and again), the net never fired, the hold
    never landed (``HOLD warmup OPEN (open 64, ask 64)`` after 3.4 min), seats 7 / 8 had no place and the bs-8 phase ran into its timeout.
Pinned: with the executor a seat hold (and a stage grow) is not held; without it the wait stands as before; a room grow keeps its own path; the mutant (no question) hangs.
"""

from __future__ import annotations

import inspect
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_growlane_1107 as GL  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_v100_room as vr  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_LEND_NOCPU", raising=False)
    vr.reset_for_tests()
    for k in list(ke.LEND_NOCPU):
        ke.LEND_NOCPU[k] = {} if isinstance(ke.LEND_NOCPU[k], dict) else 0
    yield
    vr.reset_for_tests()


def _stub(executor: bool):
    d, ex = GL._stub(room_floor=0)
    ex.room_ctx = None
    d._bufswap = object() if executor else None
    return d, ex


def test_the_driver_says_whether_a_planner_of_its_own_launches_room_jobs():
    d, _ = _stub(False)
    assert d.room_planner_live() is True
    d._bufswap = object()
    assert d.room_planner_live() is False
    src = inspect.getsource(sc.CascadeSwapDriver._advance)
    head = src.split("self._bufswap.tick()")[1].split("if self.state == self.IDLE:")[0]
    assert "return" in head, "the executor's boundary still returns before the old planners: the reason no room job is launched"


def test_with_the_executor_a_seat_hold_runs_now_and_is_named():
    d, ex = _stub(True)
    assert ex._lane_hold(200, "seat-hold") is None, "no wait for a COMMIT nobody can make"
    assert ex._lane_note[0] == "config" and "buffer-swap executor" in ex._lane_note[1]
    assert ex.counters.get("lane_no_planner") == 1 and ex.__dict__.get("_lane_wait") is None
    assert ke.LEND_NOCPU["waits"] == 0, "no wait was counted: none began"
    for _ in range(3):                                           # the hold's later asks (an event each): the same answer, no state grows
        assert ex._lane_hold(200, "seat-hold") is None
    assert ex.counters["lane_no_planner"] == 4


def test_with_the_executor_a_stage_grow_is_not_held_either():
    d, ex = _stub(True)
    assert ex._lane_hold(200, "stage") is None and ex._lane_note[0] == "config"


def test_without_the_executor_the_seat_hold_waits_for_the_room_job_as_before():
    d, ex = _stub(False)
    msg = ex._lane_hold(200, "seat-hold")
    assert msg and msg.startswith(ke.AHEAD_REFUSAL) and ke.LANE_REFUSAL_MARK in msg
    assert ex._lane_wait["nocpu"] is True and ke.LEND_NOCPU["waits"] == 1 and not ex.counters.get("lane_no_planner")


def test_a_room_grow_keeps_its_own_path_with_and_without_the_executor(monkeypatch):
    """A room grow never waits (``_lane_hold`` discards its refusal) and its target bookkeeping is the one of before: the new question is not asked for it."""
    for executor in (False, True):
        vr.reset_for_tests()
        d, ex = _stub(executor)
        monkeypatch.setattr(ke, "room_discard_on", lambda: True)
        assert ex._lane_hold(200, "room") is None
        assert ex._lane_note[0] == "discard" and ex.counters.get("room_discard") == 1, executor
        assert not ex.counters.get("lane_no_planner"), executor
        assert ex.__dict__.get("_lane_wait") is not None, "the room's wait bookkeeping (target, episode) stands"


def test_a_driver_without_the_question_is_taken_as_live():
    class Old:
        pass

    assert ke.room_planner_live(Old()) is True

    class Broken:
        def room_planner_live(self):
            raise RuntimeError("unreadable")

    assert ke.room_planner_live(Broken()) is True
    assert ke.room_planner_live(type("X", (), {"room_planner_live": lambda self: False})()) is False


def test_mutant_without_the_question_the_hold_stays_open_at_every_ask_further_apart_than_the_stale_bound(monkeypatch):
    """MUTANT = the code of before (every driver is 'live'): asks 6 s apart -- each one finds the wait state stale, opens a new wait and is refused; no net can fire.
    This is the log of the failed boots (LANE-EPISODE end=stale asks=1 wait_ms=0, HOLD warmup OPEN (open 64, ask 64))."""
    d, ex = _stub(True)
    monkeypatch.setattr(ke, "room_planner_live", lambda drv: True)
    now = [100.0]
    ex.clock = lambda: now[0]
    refused = 0
    for _ in range(8):
        d.ticks = int(getattr(d, "ticks", 0) or 0) + 300         # more cascade ticks than any stall bound between two asks
        if ex._lane_hold(200, "seat-hold"):
            refused += 1
        now[0] += 6.0
    assert refused == 8, "the mutant never lets the hold land"
    monkeypatch.undo()
    monkeypatch.delenv("FLLIPER_FORMHP_LEND_NOCPU", raising=False)
    assert ex._lane_hold(200, "seat-hold") is None, "the fix: the first ask runs"
