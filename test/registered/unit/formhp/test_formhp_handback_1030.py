# SPDX-License-Identifier: Apache-2.0
"""formhp-handback-1030: the lent host expert slots come back right after the prefill, without a fight with the cascade. CPU only.

formb205 (bcf569c18, boot_..._1030_080901.D.log, agent load):
  * "fill stopped by a a pending chunk room (KV-AHEAD k=101 < 159: stage 196608 standing room 5760 MiB)" -> the fill
    landed, FORMHP-ROOM-HANDBACK ms=5466.9 fill_wall_ms=551 lent_back=0 elsewhere=628 (cascade jobs 1878-1899 moved
    the lent experts while the fill waited) -- FILL HOLD PENDING ONLY (formhp-lendcopy-1029, lost with the 4cf36229e reset)
    and HAND-BACK BEFORE CASCADE;
  * "fill stopped by a grow: 695 of 1440 expert(s) issued ... nothing flipped" for a stage grow with demoted=0
    moved=0 arena_mib=-0.0 -> GROW KEEPS FILL;
  * a pending 8682-row prompt held the fill 5 s (1536 lent experts on the CPU tier beside 3 decoding seats); its
    room flipped 1278 of 1392 again -> FILL FIRST with the room RAM copy (a re-lend is a flip).
"""

from __future__ import annotations

import importlib.util
import os
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_hb1030_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


AR = _sibling("test_formhp_ackroom_1028")


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    ke.set_boot_tokens(None)
    ke.install(None)
    monkeypatch.setattr(ke, "FILL_MAX_MS", 1e9)
    for k in ("FLLIPER_FORMHP_HANDBACK_FILL_FIRST", "FLLIPER_FORMHP_GROW_KEEPS_FILL", "FLLIPER_FORMHP_HANDBACK_CASCADE_HOLD_S",
              "FLLIPER_FORMHP_FILL_HOLD_PENDING_ONLY"):
        monkeypatch.delenv(k, raising=False)
    yield
    ke.set_boot_tokens(None)
    ke.install(None)


class _Copy:
    def __init__(self, cov):
        self.cov = cov

    def alive(self):
        return True

    def coverage(self):
        return self.cov

    def claimed(self):
        return {}

    def protected(self):
        return set()


def _issued(w):
    n0 = len(w.store.mover.calls)
    w.ex.fill_free()
    return len(w.store.mover.calls) > n0


# --- FILL HOLD PENDING ONLY (restored) and FILL FIRST ---------------------------------------------------------------------
def test_repro_formb205_082839_the_standing_room_of_a_stage_target_holds_no_fill():
    w = AR._given_back()
    w.ex.ahead_target(3, why="stage 196608 standing room 5760 MiB", standing=False, room_pending=False)
    assert w.ex._fill_held_for_room() is None and _issued(w)


def test_fill_first_with_the_band_covered_a_pending_room_holds_no_fill():
    w = AR._given_back()
    w.ex.room_copy = _Copy(1.0)
    w.ex.ahead_target(3, why="stage 1000 room 600 MiB", urgent=True, room_pending=True)
    assert w.ex._fill_held_for_room() is None and _issued(w)
    assert w.ex.counters["fill_hold_skipped_copy"] >= 1


@pytest.mark.parametrize("cov", [None, 0.5])
def test_fill_first_needs_a_covered_band(cov):
    w = AR._given_back()
    if cov is not None:
        w.ex.room_copy = _Copy(cov)
    w.ex.ahead_target(3, why="stage 1000 room 600 MiB", urgent=True, room_pending=True)
    assert w.ex._fill_held_for_room() is not None and not _issued(w)  # the formb155 hold stands without the copy


def test_fill_first_switch_off_holds(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_FILL_FIRST", "0")
    w = AR._given_back()
    w.ex.room_copy = _Copy(1.0)
    w.ex.ahead_target(3, why="stage 1000 room 600 MiB", urgent=True, room_pending=True)
    assert w.ex._fill_held_for_room() is not None


def test_the_relend_after_fill_first_flips():
    """The pending room's lend after the fill: its victims have their CPU rows (holder) -- a flip, no conversion."""
    w = AR._given_back()
    w.ex.room_copy = _Copy(1.0)
    w.ex.ahead_target(3, why="stage 1000 room 600 MiB", urgent=True, room_pending=True)
    w.ex.fill_free()
    for _ in range(50):
        if getattr(w.ex, "_fill_job", None) is None and not w.ex._want_fill:
            break
        w.ex.fill_free()
    w.ex.room_copy = None
    ch = w.ex.set_transient(600)
    assert ch.direction == "grow" and ch.converted == 0


# --- GROW KEEPS FILL -------------------------------------------------------------------------------------------------------
def _stage_paid_by_owed_room(w):
    """formb205: the owed room's bytes pay the KV stage -- the grow keeps k, demotes / moves nothing."""
    ex = w.ex
    ex.transient = 0
    ex._k_cache.clear()
    return ex


def test_repro_formb205_082942_a_grow_without_an_edit_keeps_the_fill(monkeypatch):
    w = AR._lent_world()
    ex = w.ex
    stops = []
    monkeypatch.setattr(ex, "_fill_settle", lambda why, **kw: stops.append(why) or None)
    ex._fill_job = {"pos": 0, "batches": [1, 2]}
    k0 = ex.k
    _stage_paid_by_owed_room(w)
    tokens = int(ex.tokens) + int((ex.arena.freed(k0) - (ex.kv.need(ex.tokens, ex.boot_tokens) if ex.kv else 0)) * 10)
    assert ex.k_for(tokens) == k0
    ch = ex.grow(tokens)
    assert ch.demoted == 0 and ch.moved == 0 and ch.k_to == k0
    assert stops == [] and ex.counters["grow_kept_fill"] == 1


def _settled(ex, stops):
    """A stop of a fill that has copied nothing yet: named once, no job is left."""
    def settle(why, **_kw):
        if ex._fill_job is not None:
            stops.append(why)
            ex._fill_job = None

    return settle


def test_a_grow_that_demotes_still_stops_the_fill(monkeypatch):
    w = AR._given_back()
    ex = w.ex
    stops = []
    monkeypatch.setattr(ex, "_fill_settle", _settled(ex, stops))
    ex._fill_job = {"pos": 0, "batches": [1]}
    ex.set_transient(600)
    assert stops == ["grow"]


def test_grow_keeps_fill_switch_off(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_GROW_KEEPS_FILL", "0")
    w = AR._lent_world()
    ex = w.ex
    stops = []
    monkeypatch.setattr(ex, "_fill_settle", _settled(ex, stops))
    ex._fill_job = {"pos": 0, "batches": [1]}
    k0 = ex.k
    _stage_paid_by_owed_room(w)
    tokens = int(ex.tokens) + int((ex.arena.freed(k0) - (ex.kv.need(ex.tokens, ex.boot_tokens) if ex.kv else 0)) * 10)
    ex.grow(tokens)
    assert stops == ["grow"]


# --- HAND-BACK BEFORE CASCADE ---------------------------------------------------------------------------------------------
def test_repro_formb205_the_cascade_waits_while_lent_experts_wait_for_their_slots():
    w = AR._given_back()
    ex = w.ex
    held = []
    ex.hold = lambda on: held.append(bool(on))
    assert ex.lent_pending(restorable=True)[0] > 0
    t0 = ex._handback["t0"]
    assert ex._handback_cascade_hold(now=t0 + 0.5) is True and held[-1] is True
    assert ex._handback_cascade_hold(now=t0 + ke.handback_cascade_hold_s() + 0.1) is False  # bounded: never starves the cascade
    ex.handback_mark_end(t0 + 1.0)  # counted from the prefill's end once known
    assert ex._handback_cascade_hold(now=t0 + 1.0 + ke.handback_cascade_hold_s() - 0.1) is True
    assert ex._handback["cascade_held"] == 2 and ex.counters["handback_cascade_held"] == 2


def test_fill_free_holds_the_cascade_and_the_line_names_it(caplog):
    import logging

    caplog.set_level(logging.INFO)
    w = AR._given_back()
    ex = w.ex
    held = []
    ex.hold = lambda on: held.append(bool(on))
    ex.fill_free()
    assert True in held
    for _ in range(50):
        if ex._handback is None:
            break
        ex.fill_free()
        ex.handback_check()
    assert any("cascade_held=" in r.message for r in caplog.records if "FORMHP-ROOM-HANDBACK ms=" in r.message)


def test_no_hold_without_restorable_rows_or_with_the_switch_off(monkeypatch):
    w = AR._given_back()
    ex = w.ex
    ex.hold = lambda on: None
    monkeypatch.setattr(ex, "lent_pending", lambda restorable=False: (0, 0))
    assert ex._handback_cascade_hold() is False
    w2 = AR._given_back()
    w2.ex.hold = lambda on: None
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_CASCADE_HOLD_S", "0")
    assert w2.ex._handback_cascade_hold() is False
    w3 = AR._lent_world()  # no hand-back open
    assert w3.ex._handback_cascade_hold(now=time.monotonic()) is False


def test_switches_default_on():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_FILL_HOLD_PENDING_ONLY.get() is True
    assert envs.FLLIPER_FORMHP_HANDBACK_FILL_FIRST.get() is True
    assert envs.FLLIPER_FORMHP_GROW_KEEPS_FILL.get() is True
    assert float(envs.FLLIPER_FORMHP_HANDBACK_CASCADE_HOLD_S.get()) == 2.0
