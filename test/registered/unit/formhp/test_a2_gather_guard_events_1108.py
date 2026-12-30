# SPDX-License-Identifier: Apache-2.0
"""formhp-a2-rest-1108 (CPU only): the gatherguard reader runs on the gather calls, not on the fixed 0.25 s cadence.

Before: the reader thread woke every ``POLL_S`` = 0.25 s (~240 wakes/min) EVEN WITH NO gather activity -- although rows only change while
gathered calls run, and the calling wrapper already reads the flag of its own site for free. Now every wrapped gather call kicks one sweep
(one Event set, coalesced while the reader works); the parked thread sleeps between activities. Pinned:
  (1) switch ``FLLIPER_FORMHP_GATHER_GUARD_EVENTS`` default ON, 0 = the old cadence;
  (2) events form: install makes one immediate look, idle leaves the ticks flat (no cadence), ONE gather call bumps the ticks (the kick);
  (3) old form (=0): ticks keep climbing without any activity (the cadence the switch removes);
  (4) uninstall reaches the parked thread;
  (5) FEATURE-EFFECT ``gather_guard`` names wakes/min and reads/min.
"""
from __future__ import annotations

import logging  # noqa: F401  (kept for parity with the 1107 guard tests' logging checks)
import os
import sys
import time

import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_gather_guard as gg  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _until(cond, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.005)
    return bool(cond())


def _gather():
    src = torch.arange(12, dtype=torch.int64).view(3, 4)
    idx = torch.tensor([[0, 3], [1, 1], [2, 0]])
    return torch.gather(src, 1, idx)


@pytest.fixture()
def guard(monkeypatch):
    gg.uninstall()
    monkeypatch.setattr(gg, "DEVICE_TYPES", ("cuda", "cpu"))
    monkeypatch.setenv("FLLIPER_FORMHP_GATHER_GUARD_MIN_LANES", "1")
    assert gg.install() is True
    assert _until(lambda: gg._STATE["ticks"] >= 1)       # the first look runs at once
    yield gg
    gg.uninstall()


@pytest.fixture(autouse=True)
def _fe_reset():
    yield
    try:
        fe.reset_for_tests()
    except Exception:  # noqa: BLE001
        pass


# ------------------------------------------------------------------------------------------ the switch (both forms reachable)
def test_switch_default_on_and_old_form(monkeypatch):
    assert gg.events_on() is True
    monkeypatch.setenv("FLLIPER_FORMHP_GATHER_GUARD_EVENTS", "0")
    assert gg.events_on() is False


# ------------------------------------------------------------------------------------------ the events form
def test_events_form_parks_between_gathers_and_runs_on_the_kick(guard, monkeypatch):
    st = gg._STATE
    assert isinstance(st["wake"], type(st["stop"]))       # an Event parks the reader
    ticks0 = st["ticks"]
    time.sleep(1.0)                                        # idle stretch, no gather call: NO cadence may tick
    assert st["ticks"] == ticks0
    _gather()                                              # ONE call = the event that asks for the next sweep
    assert _until(lambda: st["ticks"] > ticks0)
    assert guard.stats()["calls"] >= 1


def test_old_form_keeps_the_cadence(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_GATHER_GUARD_EVENTS", "0")
    monkeypatch.setattr(gg, "DEVICE_TYPES", ("cuda", "cpu"))
    monkeypatch.setenv("FLLIPER_FORMHP_GATHER_GUARD_MIN_LANES", "1")
    gg.uninstall()
    assert gg.install() is True
    st = gg._STATE
    assert st["wake"] is None                              # old form: no kick event, the loop polls on POLL_S
    assert _until(lambda: st["ticks"] >= 1)
    ticks0 = st["ticks"]
    time.sleep(0.9)                                        # ~4 Hz cadence: ticks climb WITHOUT any gather call
    assert st["ticks"] >= ticks0 + 2
    gg.uninstall()


def test_uninstall_reaches_the_parked_thread(guard):
    th = gg._STATE["thread"]
    assert th is not None
    gg.uninstall()
    assert _until(lambda: not th.is_alive())
    assert guard._STATE["installed"] is False


# ------------------------------------------------------------------------------------------ the effect line
def test_feature_effect_names_wakes_and_reads_per_min(guard):
    _gather()
    assert _until(lambda: guard.stats()["calls"] >= 1)
    assert gg.census() is not None                          # the census books the FEATURE-EFFECT window
    assert "gather_guard" in fe._FEATURES
    lines = fe.tick(now=fe._clock() + 120.0)                # force-close the 60 s window
    ln = [x for x in lines if "name=gather_guard" in x]
    assert ln, lines
    assert "wakes_per_min=" in ln[0] and "reads_per_min=" in ln[0] and "park=" in ln[0]
