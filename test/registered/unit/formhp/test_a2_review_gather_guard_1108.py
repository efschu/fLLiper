# SPDX-License-Identifier: Apache-2.0
"""formhp-a2-review-1108 (CPU only): review fixes on formhp-a2-rest-1108 / gatherguard reader.

  (1) the LAST gather's row is reported although it lands AFTER the call's kick (the device writes it when the check kernel runs) and no
      further gather follows -- the violating gather before an assert / crash / hang. Drafted: the kicked sweep ran before the write, the
      reader parked, nothing looked again;
  (2) after the tail the reader is parked: no wake without a gather;
  (3) the gather path sets the wake Event only when it is not set (Event.set takes the Condition lock on every call).
"""
from __future__ import annotations

import os
import sys
import threading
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


@pytest.fixture()
def guard(monkeypatch):
    gg.uninstall()
    monkeypatch.delenv("FLLIPER_FORMHP_GATHER_GUARD_EVENTS", raising=False)
    monkeypatch.setattr(gg, "DEVICE_TYPES", ("cuda", "cpu"))
    monkeypatch.setattr(gg, "POLL_S", 0.05)
    monkeypatch.setattr(gg, "TAIL_S", 0.4)
    monkeypatch.setenv("FLLIPER_FORMHP_GATHER_GUARD_MIN_LANES", "1")
    assert gg.install() is True
    assert _until(lambda: gg._STATE["ticks"] >= 1)
    yield gg
    gg.uninstall()
    try:
        fe.reset_for_tests()
    except Exception:  # noqa: BLE001
        pass


def test_1_the_last_gathers_late_row_is_reported(guard, monkeypatch):
    orig = gg._launch

    def late(index, size, seq, site, caller):     # the device writes the row LATER than the call returns (stream order)
        threading.Timer(0.15, orig, args=(index.clone(), size, seq, site, caller)).start()
    monkeypatch.setattr(gg, "_launch", late)
    src = torch.arange(12, dtype=torch.int64).view(3, 4)
    idx = torch.tensor([[0, 9], [1, 1], [2, 0]])  # 9 is outside [0, 4): the violating gather
    with pytest.raises(Exception):
        torch.gather(src, 1, idx)                  # ... and then the process stops gathering (assert / crash / hang)
    assert gg._STATE["violations"] == 0            # the call's own self-read came before the write
    assert _until(lambda: gg._STATE["violations"] >= 1, timeout=2.0), \
        "the last gather's row landed after its kick and no sweep ever read it"


def test_2_parked_after_the_tail(guard):
    src = torch.arange(12, dtype=torch.int64).view(3, 4)
    torch.gather(src, 1, torch.tensor([[0, 3], [1, 1], [2, 0]]))
    time.sleep(gg.TAIL_S + 4 * gg.POLL_S)          # the tail ran out
    t0 = gg._STATE["ticks"]
    time.sleep(0.5)                                 # idle: no wake, no look
    assert gg._STATE["ticks"] == t0


class _CountingEvent(threading.Event):
    def __init__(self):
        super().__init__()
        self.sets = 0

    def set(self):
        self.sets += 1
        super().set()


def test_3_the_gather_path_sets_only_an_unset_wake(guard):
    ev = _CountingEvent()
    ev.set()
    ev.sets = 0
    real = gg._STATE["wake"]
    gg._STATE["wake"] = ev                          # (the reader keeps its own object; this checks only the call path)
    try:
        src = torch.arange(12, dtype=torch.int64).view(3, 4)
        for _ in range(50):
            torch.gather(src, 1, torch.tensor([[0, 3], [1, 1], [2, 0]]))
        assert ev.sets == 0
    finally:
        gg._STATE["wake"] = real                    # uninstall must reach the parked reader's own Event
