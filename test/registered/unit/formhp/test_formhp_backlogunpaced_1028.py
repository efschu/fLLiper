# SPDX-License-Identifier: Apache-2.0
"""formhp-backlogunpaced-1028: a repair job opened by the BACKLOG trigger stages unpaced beside running decode rounds while the
backlog stands and the measured fresh decode share on the CPU tier is at least FLLIPER_FORMHP_SWAP_PACED_BACKLOG_COLD (0.02).
formb154 under agent load (1028_173136): every job urgent=1 (backlog window open), deferred 700-1700,
fresh_cold 0.026-0.048 -- just under the hot threshold 0.05 -- so lanes=1, pace_waits +5..+8 per job, 0.46-2.6 GB/s, cold
~490 per decode round; the same jobs at fresh_cold >= 0.05 ran lanes=2 at 3-5 GB/s and worked deferred 2034 -> 577 in 6 s.
Fresh boot (1028_175658): backlog 700-941 at fresh_cold 0.004 -> stays paced (decodepaced-1027 holds). CPU only.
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
    for k in ("FLLIPER_FORMHP_SWAP_DECODE_PACED", "FLLIPER_FORMHP_SWAP_PACED_REPAIR_COLD",
              "FLLIPER_FORMHP_SWAP_PACED_BACKLOG_COLD", "FLLIPER_FORMHP_SWAP_BACKLOG", "FLLIPER_FORMHP_SWAP_BACKLOG_RATIO",
              "FLLIPER_FORMHP_SWAP_BACKLOG_MIN", "FLLIPER_FORMHP_SWAP_URGENT_S"):
        monkeypatch.delenv(k, raising=False)


def _driver(fresh_cold=None):
    d = sc.CascadeSwapDriver.__new__(sc.CascadeSwapDriver)
    d._tick_ev = threading.Event()
    d.pace_waits = 0
    d.skips = {}
    d._urgent_until = 0.0
    d.settings = types.SimpleNamespace(lfu=False, stage_budget_ms=1.0, background=True, stage_idle_s=0.01)
    d._last_round_t = time.monotonic()  # decode rounds are running
    d.room_now = lambda: False
    if fresh_cold is not None:
        d._fresh_cold_last = fresh_cold
    return d


def test_formb154_backlog_repair_stages_unpaced_at_moderate_cpu_share():
    d = _driver(fresh_cold=0.036)  # job 109: urgent=1 deferred=1256 fresh_cold=0.036 lanes=1
    assert d.backlog_check(False, 159, 1256)  # the window opens (it did on metal)
    assert d._staging_urgent(True)  # red before the fix: paced beside decode below the hot threshold 0.05
    assert d.unpaced_why() == "backlog"


def test_fresh_boot_backlog_at_low_cpu_share_stays_paced():
    d = _driver(fresh_cold=0.004)  # 1028_175658: deferred 941 at fresh_cold 0.004
    assert d.backlog_check(False, 180, 941)
    assert not d._staging_urgent(True)
    assert d.unpaced_why() == "-"


def test_backlog_worked_off_returns_to_paced():
    d = _driver(fresh_cold=0.036)
    assert d.backlog_check(False, 159, 1256)
    assert d._staging_urgent(True)
    d.backlog_check(False, 180, 90)  # Deferred 110 after a job of 97 pairs -- below max(256, 2 x)
    assert not d._staging_urgent(True)


def test_hot_share_keeps_its_own_reason_and_non_repair_stays_paced():
    d = _driver(fresh_cold=0.21)
    assert d._staging_urgent(True)
    assert d.unpaced_why() == "hot"
    d2 = _driver(fresh_cold=0.036)
    d2.backlog_check(False, 159, 1256)
    assert not d2._staging_urgent(False)  # a non-repair job never stages unpaced beside decode


def test_env_floor_and_off(monkeypatch):
    d = _driver(fresh_cold=0.036)
    d.backlog_check(False, 159, 1256)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_PACED_BACKLOG_COLD", "0.04")
    assert not d._staging_urgent(True)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_PACED_BACKLOG_COLD", "0")
    assert not d._staging_urgent(True)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_PACED_BACKLOG_COLD", "0.02")
    assert d._staging_urgent(True)


def test_backlog_switch_off_keeps_paced(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_BACKLOG", "0")
    d = _driver(fresh_cold=0.036)
    assert not d.backlog_check(False, 159, 1256)
    assert not d._staging_urgent(True)


def test_paced_loop_does_not_wait_while_the_backlog_stands(monkeypatch):
    from flliper.srt import formhp_round_gate as rg

    monkeypatch.setattr(rg, "wait_outside", lambda: 0.0)
    d = _driver(fresh_cold=0.036)
    d.backlog_check(False, 159, 1256)
    d._paced([1, 2, 3, 4], lambda it: time.sleep(0.003), urgent=True)
    assert d.pace_waits == 0
    low = _driver(fresh_cold=0.036)  # no backlog measured: decodepaced-1027 holds below the hot threshold
    low._paced([1, 2, 3, 4], lambda it: time.sleep(0.003), urgent=True)
    assert low.pace_waits >= 2
