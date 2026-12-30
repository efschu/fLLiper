# SPDX-License-Identifier: Apache-2.0
"""formhp-a2-review-1108 (CPU only): review of formhp-a2-rest-1108 / EarlyAck on a pure Event.wait().

The pure park is only safe because the worker clears the Event AFTER the wait and reads ``pending`` AFTER the clear: a poke that lands
between the wake and the clear (its set is wiped by the clear) is still seen through ``pending``. With the old 1 s timeout a lost set cost
at most a second; with the pure park it strands the ack until the next forward window. Pinned:
  (1) a poke landing exactly at the clear is pumped within the same window;
  (2) the FEATURE-EFFECT booking of the window close runs at most once per EFFECT_MIN_S after the first (the round pays one compare).
"""
from __future__ import annotations

import os
import sys
import threading
import time
import types

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt.managers import pdflip_told_ack_early as tae  # noqa: E402
from flliper.srt.managers import pdflip_told_fallback as fb  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _wait(cond, timeout=2.0):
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


def _ea(box):
    s = types.SimpleNamespace(ps=types.SimpleNamespace(pp_rank=1, pp_size=3, tp_size=1))
    s._pdflip_fb_follower = fb._FState()
    return tae.EarlyAck(s, pump=lambda sched: box.append(1))


class _PokeAtClear(threading.Event):
    """The worker's Event: the first clear() lets a poke land right before it wipes the flag (the race the order protects)."""

    def __init__(self, ea):
        super().__init__()
        self.ea = ea
        self.armed = True

    def clear(self):
        if self.armed:
            self.armed = False
            self.ea.pending = True        # poke(): pending first ...
            threading.Event.set(self)     # ... then the set -- which this very clear() wipes
        super().clear()


def test_1_a_poke_landing_at_the_clear_is_pumped_in_the_same_window():
    box = []
    ea = _ea(box)
    time.sleep(0.05)                      # the worker is parked on its first Event
    with ea.forward():
        old, ea._wake = ea._wake, _PokeAtClear(ea)
        old.set()                         # a wake without pending work (the window opening with nothing pending, a stop race, ...)
        assert _wait(lambda: len(box) == 1), "a poke between the wake and the clear was lost: the pure park strands the ack"


def test_2_the_window_close_books_at_most_once_per_effect_min_s(monkeypatch):
    box = []
    ea = _ea(box)
    calls = []
    monkeypatch.setattr(fe, "count", lambda *a, **k: calls.append(a))
    with ea.forward():
        pass                              # the first close books (and registers the line)
    n = len(calls)
    assert n >= 1 and "told_ack_early" in fe._FEATURES
    for _ in range(200):                  # 200 forward windows inside EFFECT_MIN_S
        with ea.forward():
            pass
    assert len(calls) == n, "the window close booked FEATURE-EFFECT on every forward (scheduler-thread work per round)"
    ea._effect_t -= tae.EFFECT_MIN_S
    with ea.forward():
        pass
    assert len(calls) > n                 # the accumulated windows are booked at the next close past EFFECT_MIN_S
