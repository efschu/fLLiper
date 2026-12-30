# SPDX-License-Identifier: Apache-2.0
"""formhp-a2-rest-1108 (CPU only): the early-ack worker parks on the EVENT, never on the 1 s fallback cadence.

Before: ``EarlyAck._loop`` waited ``self._wake.wait(timeout=1.0)`` -- about 60 idle wakes per minute per follower process for a look that
could only find what ``poke()`` had already announced (every setter of ``pending`` sets the event, ``stop()`` sets it too, the forward-window
opening sets it with a pending poke). Pinned:
  (1) switch ``FLLIPER_PDFLIP_TOLD_ACK_EARLY_EVENTS`` default ON, 0 = the old timeout form;
  (2) events form: idle leaves the parked thread untouched (no fallback wake inside the old 1 s step), every wake is a poke;
  (3) old form (=0): the fallback wakes on its own cadence inside the same window (the difference the switch buys);
  (4) stop() reaches a purely parked thread (join returns);
  (5) FEATURE-EFFECT ``told_ack_early`` names wakes/min (booked at the forward-window close).
"""
from __future__ import annotations

import os
import sys
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt.managers import pdflip_told_ack_early as tae  # noqa: E402
from flliper.srt.managers import pdflip_told_fallback as fb  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _sched(pump_box):
    s = types.SimpleNamespace(ps=types.SimpleNamespace(pp_rank=1, pp_size=3, tp_size=1))
    s._pdflip_fb_follower = fb._FState()

    def pump(sched):
        pump_box.append(threading.current_thread().name)

    return s, pump


def _ack(s, pump):
    ea = tae.EarlyAck(s, pump=pump)
    return ea


def _wait(cond, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.005)
    return bool(cond())


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for e in ("FLLIPER_PDFLIP_TOLD_ACK_EARLY", "FLLIPER_PDFLIP_TOLD_ACK_EARLY_EVENTS"):
        monkeypatch.delenv(e, raising=False)
    yield
    for ea in list(tae._LISTENERS):
        ea.stop()
    try:
        fe.reset_for_tests()
    except Exception:  # noqa: BLE001
        pass


# ------------------------------------------------------------------------------------------ the switch (both forms reachable)
def test_switch_default_on_and_old_form(monkeypatch):
    assert tae.events_on() is True
    monkeypatch.setenv("FLLIPER_PDFLIP_TOLD_ACK_EARLY_EVENTS", "0")
    assert tae.events_on() is False


# ------------------------------------------------------------------------------------------ the pure-event park
def test_events_form_parks_without_idle_wakes(monkeypatch):
    """No poke inside the window = no wake. The old form's timeout would add one inside the same observation window."""
    box = []
    s, pump = _sched(box)
    ea = _ack(s, pump)
    with ea.forward():
        ea.poke()
        assert _wait(lambda: len(box) == 1)
        assert box == ["pdflip-told-ack-early"]
    w_after_work = ea.loop_wakes
    assert w_after_work >= 1
    time.sleep(1.4)                                    # one whole old-form step plus margin, NO poke
    assert ea.loop_wakes == w_after_work               # pure event: nothing woke the thread
    # every further wake is a poke: inside a window the poke drives exactly one pump pass
    with ea.forward():
        ea.poke()
        assert _wait(lambda: ea.pending is False and len(box) == 2)


def test_old_form_fallback_ticks_without_work(monkeypatch):
    """Switch off = the old cadence: the thread wakes on its own about once per second although nothing was poked."""
    monkeypatch.setenv("FLLIPER_PDFLIP_TOLD_ACK_EARLY_EVENTS", "0")
    box = []
    s, pump = _sched(box)
    ea = _ack(s, pump)
    w0 = ea.loop_wakes
    time.sleep(1.4)
    assert ea.loop_wakes > w0                          # the fallback look ran without any event


def test_stop_reaches_the_parked_thread():
    box = []
    s, pump = _sched(box)
    ea = _ack(s, pump)
    ea.stop()
    ea._thread.join(2.0)
    assert not ea._thread.is_alive()                   # stop() sets the event: the pure park wakes too


# ------------------------------------------------------------------------------------------ the effect line
def test_feature_effect_names_wakes_per_min():
    box = []
    s, pump = _sched(box)
    ea = _ack(s, pump)
    with ea.forward():                                  # the close books the window's wakes
        ea.poke()
        assert _wait(lambda: len(box) == 1)
    assert "told_ack_early" in fe._FEATURES
    lines = fe.tick(now=fe._clock() + 120.0)            # force-close the 60 s window
    ln = [x for x in lines if "name=told_ack_early" in x]
    assert ln, lines
    assert "wakes_per_min=" in ln[0] and "park=" in ln[0]
    assert ea.loop_wakes >= 1
