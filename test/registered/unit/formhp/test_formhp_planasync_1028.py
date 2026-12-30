# SPDX-License-Identifier: Apache-2.0
"""formhp-planasync-1028: the swap cascade's IDLE plan runs on the plan thread, the tick only takes the finished plan. CPU only.

formb156 (72410cec5) FORMHP-SWAP prewait=1401/1385/1:29.4/163.7 -- 1401 plans computed in the decode round's length wait on the
scheduler thread, 1385 taken by the tick, 29.4 ms mean, 163.7 ms max (FORMHP-SWAP-DIR plan_ms p50 24.1 / p90 52.2); whatever
outlasted the card's wait (bs6 under load ~10 ms) lengthened the round. The scheduler needs nothing of the plan inside the
round -- it only starts a job from it at a boundary (_plan) -- so the wait hands it to the plan thread and the tick takes it
when it is ready, under the same placement / key checks, up to PLAN_ASYNC_MAX_LAG boundaries later.

Pinned:
  * repro: the wait does not compute the plan on the calling (scheduler) thread;
  * the plan taken is the inline plan (same programs, same planned / link / deferred);
  * while the plan is in flight the tick plans nothing itself (one plan at a time), and takes it at the next boundary;
  * a plan older than PLAN_ASYNC_MAX_LAG boundaries, or built on a placement that moved, is replanned;
  * disable drops a plan in flight; switch off = the plan in the wait (A/B).
"""

from __future__ import annotations

import threading
import time

import pytest

import test_formhp_hostrunde_1027 as H
from flliper.srt.layers.moe import formhp_swap_cascade as sc


@pytest.fixture(autouse=True)
def _async(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PLAN_ASYNC", "1")
    yield


def _wait_done(d, timeout=10.0):
    t0 = time.monotonic()
    while d._plan_fut is not None and not d._plan_fut.done() and time.monotonic() - t0 < timeout:
        time.sleep(0.002)


def _close(d):
    pool = getattr(d, "_plan_pool", None)
    if pool is not None:
        pool.shutdown(wait=True)


def test_repro_formb156_the_wait_does_not_plan_on_the_scheduler_thread():
    d = H._bare_driver()
    real = d._plan_compute
    seen = []

    def compute(unbounded):
        seen.append(threading.current_thread().name)
        return real(unbounded)

    d._plan_compute = compute
    assert d.prewait()
    _wait_done(d)
    assert seen and seen[0] != threading.current_thread().name and seen[0].startswith("formhp-swap-plan"), seen
    _close(d)


def test_the_plan_taken_is_the_inline_plan():
    a, b = H._bare_driver(H._noisy_executor(7)), H._bare_driver(H._noisy_executor(7))
    inline = a._plan_compute(unbounded=False)
    assert b.prewait()
    _wait_done(b)
    b.ticks += 1  # the tick that follows
    pre = b._take_pre(unbounded=False)
    assert pre is not None and b.prewait_stats["used"] == 1 and b.prewait_stats["plans"] == 1
    assert H._key(pre[0]) == H._key(inline[0]) and pre[0]
    assert pre[1] == inline[1] and pre[2:4] == inline[2:4]
    _close(b)


def test_in_flight_the_tick_plans_nothing_and_takes_it_at_the_next_boundary():
    d = H._bare_driver()
    gate = threading.Event()
    n = {"compute": 0, "threads": set()}

    def compute(unbounded):
        n["compute"] += 1
        n["threads"].add(threading.current_thread().name)
        gate.wait(5.0)
        return ([], {}, 0, 0, float("nan"), float("nan"))

    d._plan_compute = compute
    assert d.prewait()
    d.ticks += 1
    d._plan()  # still running: no inline plan beside it
    assert d.prewait_stats.get("pending", 0) == 1 and d._plan_fut is not None
    assert not d.prewait()  # one plan at a time
    gate.set()
    _wait_done(d)
    d.ticks += 1  # one boundary later
    d._plan()
    assert n["compute"] == 1 and d.prewait_stats["used"] == 1 and d._plan_fut is None
    assert threading.current_thread().name not in n["threads"]
    _close(d)


def test_too_late_or_moved_is_replanned(monkeypatch):
    # formhp-pairkey-1108: this edit has no TierTables.touch and lies in a layer the plan may not touch -- the exact crc form (switch off) sees it; the
    # generation form's cases (touched layer / other layer / mover / untouched writer) are in test_formhp_pairkey_1108
    monkeypatch.setenv("FLLIPER_FORMHP_PAIR_KEY_LOCAL", "0")
    d = H._bare_driver()
    assert d.prewait()
    _wait_done(d)
    d.ticks += sc.PLAN_ASYNC_MAX_LAG + 2
    assert d._take_pre(unbounded=False) is None and d.prewait_stats["stale"] == 1
    assert d.prewait()
    _wait_done(d)
    t = d.executor.tables.tier_of
    t[0, 0], t[0, H.E_ - 1] = t[0, H.E_ - 1].copy(), t[0, 0].copy()  # the placement moved meanwhile
    d.ticks += 1
    assert d._take_pre(unbounded=False) is None and d.prewait_stats["stale"] == 2
    _close(d)


def test_disable_drops_a_plan_in_flight():
    d = H._bare_driver()
    gate = threading.Event()
    d._plan_compute = lambda unbounded: (gate.wait(5.0), ([], {}, 0, 0, float("nan"), float("nan")))[1]
    assert d.prewait()
    d._plan_cancel()  # what _disable / close do
    gate.set()
    _wait_done(d)
    d.ticks += 1
    assert d._take_pre(unbounded=False) is None and d.prewait_stats.get("dropped", 0) == 1
    _close(d)


def test_switch_off_plans_in_the_wait(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PLAN_ASYNC", "0")
    d = H._bare_driver()
    seen = []
    real = d._plan_compute
    d._plan_compute = lambda unbounded: (seen.append(threading.current_thread().name), real(unbounded))[1]
    assert d.prewait() and seen == [threading.current_thread().name] and getattr(d, "_plan_fut", None) is None
