# SPDX-License-Identifier: Apache-2.0
"""formhp-lendcopy-1029 FILL HOLD PENDING ONLY: the hand-back's fill is held only for a PENDING prefill's room.

formb186 ``boot_..._98133fdf21_1029_074039`` "FORMHP-KVELASTIC fill stopped by a a pending chunk room (KV-AHEAD
k=122 < 156: stage 65536 standing room 3264 MiB): 899 of 1488 expert(s) issued ... nothing flipped" "still open
2039 ms ... restorable=1147", the fill landed in 367 ms -> FORMHP-ROOM-HANDBACK ms=4463: the target's stage part
predicted a KV grow, its room part was the STANDING room (no request asked for it; ``k_stage`` target, ``standing`` False), yet
``_fill_held_for_room`` matched "room" in its ``why`` and kept 1147 lent experts on the CPU tier for ~4 s of decode. 2-5 such
holds per boot (formb180-187).

Pinned: a stage+standing target never holds the fill (flag set by ahead_tick, and the ``why`` fallback for a target set
without it); a pending room still holds it (the formb155 case of test_formhp_ackroom_1028 stays); the switch off is the old
behaviour; ``ahead_tick`` marks ``room_pending`` from ``predict_room``'s standing flag.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_lc1029_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


AR = _sibling("test_formhp_ackroom_1028")


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    ke.set_boot_tokens(None)
    ke.install(None)
    monkeypatch.setattr(ke, "FILL_MAX_MS", 1e9)
    yield
    ke.set_boot_tokens(None)
    ke.install(None)


def _issued(w):
    n0 = len(w.store.mover.calls)
    w.ex.fill_free()
    return len(w.store.mover.calls) > n0


def test_repro_formb186_a_stage_target_with_the_standing_room_does_not_hold_the_fill():
    w = AR._given_back()
    # what ahead_tick set: the stage predicts a grow, the standing room deepens it (k_stage target, not standing)
    w.ex.ahead_target(3, why="stage 65536 standing room 3264 MiB", standing=False, room_pending=False)
    assert w.ex._ahead is not None and not w.ex._ahead["standing"]
    assert w.ex._fill_held_for_room() is None
    assert _issued(w) and w.ex.counters["fill_hold_skipped_standing"] >= 1


def test_the_why_fallback_without_the_flag():
    w = AR._given_back()
    w.ex.ahead_target(3, why="stage 65536 standing room 3264 MiB", standing=False)  # set without room_pending
    assert w.ex._fill_held_for_room() is None and _issued(w)


def test_a_pending_room_still_holds_the_fill():
    w = AR._given_back()
    w.ex.ahead_target(3, why="stage 1000 room 600 MiB", urgent=True, room_pending=True)
    assert w.ex._fill_held_for_room() is not None and not _issued(w)
    assert w.ex.counters.get("fill_held_for_room", 0) >= 1


def test_switch_off_is_the_old_hold(monkeypatch):
    monkeypatch.setattr(ke, "fill_hold_pending_only_on", lambda: False)
    w = AR._given_back()
    w.ex.ahead_target(3, why="stage 65536 standing room 3264 MiB", standing=False, room_pending=False)
    assert w.ex._fill_held_for_room() is not None and not _issued(w)


@pytest.mark.parametrize("standing,expect", [(False, True), (True, False)])
def test_ahead_tick_marks_a_pending_room(monkeypatch, standing, expect):
    got = {}
    monkeypatch.setattr(ke, "ahead_on", lambda: True)
    monkeypatch.setattr(ke, "predict_room", lambda sched, ex, now=None: (600, standing))

    class _Ex:
        _ahead_broken = None
        _k_cache = {}
        tokens, k, kv, gdn, boot_tokens = 1000, 6, None, None, 1000
        arena = type("A", (), {"freed": staticmethod(lambda k: (6 - k) * 200), "slots_boot": 6})()
        _ahead = None

        def clock(self):
            return 0.0

        def ahead_target(self, k, **kw):
            got.update(kw)

        def ahead_pump(self, now=None):
            return None

    ms = type("M", (), {"air_tokens": 0, "stage_tokens": [1000], "_smallest_holding": lambda self, n: 0})()
    cen = type("C", (), {"used": 0, "incoming": 0})()
    sched = type("S", (), {"running_batch": None})()
    ke.ahead_tick(sched, _Ex(), ms, cen, now=0.0)
    assert got.get("room_pending") is expect
