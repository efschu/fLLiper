# SPDX-License-Identifier: Apache-2.0
"""formhp-swaphot-1028: a repair job stages UNPACED beside running decode rounds when the measured fresh decode share on the
CPU tier is high (formb150: fresh_cold 0.21-0.24, 793 CPU experts per round, every repair job paced -- urgent=1 lanes=1, job 49
7.12 s for 145 ms of staging). Below the threshold decodepaced-1027 holds (cold ~0.01: unpaced cost 8.5 ms per round). CPU only.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import threading
import time
import types

import pytest

from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_DECODE_PACED", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_PACED_REPAIR_COLD", raising=False)


def _driver(fresh_cold=None):
    d = sc.CascadeSwapDriver.__new__(sc.CascadeSwapDriver)
    d._tick_ev = threading.Event()
    d.pace_waits = 0
    d.settings = types.SimpleNamespace(lfu=False, stage_budget_ms=1.0, background=True, stage_idle_s=0.01)
    d._last_round_t = time.monotonic()  # decode rounds are running
    if fresh_cold is not None:
        d._fresh_cold_last = fresh_cold
    return d


def test_formb150_repair_stages_unpaced_beside_decode_at_high_cpu_share():
    d = _driver(fresh_cold=0.21)
    assert d._decode_live()
    assert d._staging_urgent(True)  # red before the fix: paced beside decode whatever the CPU tier computes
    assert not d._staging_urgent(False)  # a non-repair job stays paced


def test_low_cpu_share_keeps_decodepaced():
    assert not _driver(fresh_cold=0.012)._staging_urgent(True)
    assert not _driver(fresh_cold=float("nan"))._staging_urgent(True)
    assert not _driver()._staging_urgent(True)  # never measured


def test_threshold_env_and_off(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_PACED_REPAIR_COLD", "0.3")
    assert not _driver(fresh_cold=0.21)._staging_urgent(True)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_PACED_REPAIR_COLD", "0")
    assert not _driver(fresh_cold=0.9)._staging_urgent(True)


def test_paced_loop_does_not_wait_when_repair_beats_pacing(monkeypatch):
    from flliper.srt import formhp_round_gate as rg

    monkeypatch.setattr(rg, "wait_outside", lambda: 0.0)
    hot = _driver(fresh_cold=0.22)
    hot._paced([1, 2, 3, 4], lambda it: time.sleep(0.003), urgent=True)
    assert hot.pace_waits == 0
    cold = _driver(fresh_cold=0.01)
    cold._paced([1, 2, 3, 4], lambda it: time.sleep(0.003), urgent=True)
    assert cold.pace_waits >= 2


def test_drift_check_records_the_measured_share(monkeypatch):
    d = _driver()
    d._drift_t = 0.0
    d.skips = {}
    d._urgent_until = 0.0
    d.executor = types.SimpleNamespace(fresh_cold_share=lambda: 0.23, cold_share=lambda: 0.01)
    d.room_now = lambda: False
    d.drift_check()
    assert d._fresh_cold_last == pytest.approx(0.23)
    assert d._staging_urgent(True)
