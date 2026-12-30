# SPDX-License-Identifier: Apache-2.0
"""formhp-handback-mapup-1107 (CPU only): a room give-back whose map-up runs on the map thread keeps its hand-back OPEN until the
round boundary commits the rows -- the lend victims are then restored by the existing fill (lent first), not closed as displaced.

Evidence (boot_weg2_dkrnfnvfp4bbar1sw311070652_c88eb111a8_1107_065248.D.log, 5 cards):
  FORMHP-ROOM-HANDBACK ... lent_rows=4574 lent_back=0 ... displaced=4574 ... fills=0 ... owed_mib=186.0 why=prefill-done
  FORMHP-KVELASTIC shrink slots_per_layer=23->120 ... map-up=map-thread(committed at the next round boundary)
  FORMHP-KVELASTIC fill ... promoted=4526 why=shrink ... wall_ms=12027.8 ticks=3
The give-back's shrink submitted the map-up (formhp-roundside-B3b-1105 H6) and ``handback_check`` ran in the same call: ``k`` and
``mapped_rows`` were still the lent ones, so ``lent_pending(restorable=True)`` = 0 and the record closed (owed branch: 186 MiB residue)
-- clearing the lend ledger. The commit's fill then took the hottest CPU experts by the prefill's heat instead of the lent set
(``plan_layer_restore`` with no ledger), the decode ran with 10-110 cold lookups per round for ~2 min instead of p50 3.
The same in the 3-card boots _1106_155236 / _1106_164545 (first give-back lent_back=0, displaced>0, fills=0).

Pinned (the exact order of the boot):
  (1) give-back -> map-up submitted -> handback_check BEFORE the commit: the hand-back stays open (old code: closed, displaced, red);
  (2) mapup_finish commits the rows -> the existing fill restores exactly the lent experts -> handback_check closes with
      lent_back == lent_rows, displaced 0; back_ms / back_frac measured;
  (3) the owed variant (a residue the card cannot pay, room_owed) -- the boot's branch: the given-back rows' victims come back,
      only the residue's rows are named displaced;
  (4) switch off (FLLIPER_FORMHP_HANDBACK_WAIT_MAPUP=0) = the old close; ON line + FEATURE-EFFECT handback-return.
"""
from __future__ import annotations

import concurrent.futures
import importlib.util
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

H, C = ke.TIER_HOST, ke.TIER_CPU


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_hbm_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


KV = _sibling("test_formhp_kv_elastic_1026")  # the fake card world (FakeStore / ArenaRows / the card mover)


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    ke.set_boot_tokens(None)
    ke.install(None)
    monkeypatch.delenv("FLLIPER_FORMHP_HANDBACK_WAIT_MAPUP", raising=False)
    yield
    ke.set_boot_tokens(None)
    ke.install(None)


@pytest.fixture
def mapthread(monkeypatch):
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="pdflip-lend-map")
    monkeypatch.setattr(ke, "_mapup_executor", lambda: ex)
    yield ex
    ex.shutdown(wait=True)


def _lent_world():
    w = KV._card_world()
    w.ex.set_transient(600)  # the chunk room lends 3 rows per layer: the 3 coldest host experts 1, 3, 5 go to the CPU tier
    assert w.ex.k == 3
    for l in range(w.L):
        assert w.ex.lent[l] == {1: 4, 3: 6, 5: 8}
    return w


def _ticks(w, n=6):
    """The round boundaries after the give-back: scheduler_tick's mapup_finish + fill_free, then the hand-back check."""
    hb = None
    for _ in range(n):
        w.ex.mapup_finish()
        w.ex.fill_free()
        job = getattr(w.ex, "_fill_job", None)
        if job is not None and job.get("thread") is not None:
            job["finished"].wait(10.0)
        hb = w.ex.handback_check()
        if hb is not None:
            return hb
    return hb


def _host_set(w, l):
    return sorted(np.nonzero(w.live.tier_of[l].numpy() == H)[0].tolist())


def test_give_back_with_the_map_up_in_flight_keeps_the_hand_back_open_until_the_victims_are_back(mapthread, caplog):
    w = _lent_world()
    w.ex.handback_start("prefill-done")
    w.ex.handback_mark_end()
    w.ex.set_transient(0)                                            # the give-back: the shrink submits the map-up
    assert w.ex.__dict__.get("_mapup") is not None and w.ex.k == 3   # nothing committed yet (rows without pages)
    assert w.ex.handback_check() is None                             # (1) the room path's check right after the give-back
    hb = w.ex._handback
    assert hb is not None and int(hb.get("mapup_waits", 0)) >= 1 and w.ex.lent  # the ledger stays
    concurrent.futures.wait([w.ex._mapup["fut"]], timeout=10.0)
    with caplog.at_level(logging.INFO, logger=ke.logger.name):
        hb = _ticks(w)                                               # (2) commit -> fill -> close
    assert hb is not None, "the hand-back never closed"
    assert hb["lent_rows"] == 6 and hb["lent_back"] == 6 and hb["displaced"] == 0, hb
    assert hb["fills"] >= 1 and hb["back_frac"] == pytest.approx(1.0)
    assert hb["back_ms"] >= 0.0 and hb["mapup_wait_ms"] >= 0.0
    for l in range(w.L):
        assert _host_set(w, l) == [0, 1, 2, 3, 4, 5]                 # the decode's placement, not the prefill-hot CPU experts 9..11
    KV._host_bytes_match(w)
    line = [r.getMessage() for r in caplog.records if ke.HANDBACK_MARK in r.getMessage() and "ms=" in r.getMessage()]
    assert line and "lent_back=6" in line[-1] and "back_frac=1.00" in line[-1] and "mapup_waits=" in line[-1]
    assert "refill_pred_ms=" in line[-1]                              # the prediction stays beside it, named as such


def test_owed_residue_with_the_map_up_in_flight_returns_the_given_back_rows(mapthread):
    """The boot's branch: a residue the card cannot pay (room_owed) -- before, closed as owed with every victim displaced."""
    w = _lent_world()
    w.ex.handback_start("prefill-done")
    w.ex.handback_mark_end()
    w.ex.set_transient(200)                                          # 2 of 3 rows per layer come back, 1 stays lent (owed)
    w.ex.room_owed = True
    w.ex._want_fill = False  # as in the boot (the owed branch closed it): the async shrink asks no fill, the commit does
    assert w.ex.__dict__.get("_mapup") is not None
    assert w.ex.handback_check() is None                             # old: owed close, displaced=6, lent_back=0
    concurrent.futures.wait([w.ex._mapup["fut"]], timeout=10.0)
    hb = _ticks(w)
    assert hb is not None and hb["lent_back"] == 4 and hb["displaced"] == 2 and hb["owed_mib"] > 0.0, hb
    for l in range(w.L):
        assert len(set(_host_set(w, l)) & {1, 3, 5}) == 2            # two of the three victims are back on the card


def test_switch_off_is_the_old_close(mapthread, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_WAIT_MAPUP", "0")
    w = _lent_world()
    w.ex.handback_start("prefill-done")
    w.ex.handback_mark_end()
    w.ex.set_transient(0)
    hb = w.ex.handback_check()
    assert hb is not None and hb["lent_back"] == 0 and hb["displaced"] == 6 and w.ex.lent == {}


def test_synchronous_map_up_is_unchanged(monkeypatch):
    """No map thread (CPU rank / FLLIPER_FORMHP_MAPUP_ASYNC=0): the shrink maps and fills inline, the check closes at once."""
    w = _lent_world()
    w.ex.handback_start("prefill-done")
    w.ex.handback_mark_end()
    w.ex.set_transient(0)
    hb = w.ex.handback_check()
    assert hb is not None and hb["lent_back"] == 6 and hb["displaced"] == 0 and int(hb.get("mapup_waits", 0)) == 0


def test_on_line_and_feature_effect(mapthread, monkeypatch, caplog):
    from flliper.srt import feature_effect as fe

    ke._WAIT_MAPUP_SAID.clear()
    w = _lent_world()
    with caplog.at_level(logging.INFO, logger=ke.logger.name):
        w.ex.handback_start("prefill-done")
        w.ex.handback_mark_end()
        w.ex.set_transient(0)
        w.ex.handback_check()
        concurrent.futures.wait([w.ex._mapup["fut"]], timeout=10.0)
        _ticks(w)
    assert "HANDBACK-WAIT-MAPUP ON" in caplog.text
    f = fe._FEATURES.get("handback-return")
    assert f is not None
    assert f.samples.get("metric") and f.samples.get("back_frac") and f.samples["back_frac"][-1] == pytest.approx(1.0)
