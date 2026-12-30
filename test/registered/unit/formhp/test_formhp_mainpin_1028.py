# SPDX-License-Identifier: Apache-2.0
"""formhp-mainpin-1028: TP0's main thread keeps off the CPU tier's (SCHED_FIFO spinning) cpus.

formb150/152: FORMHP-BG-PIN WARN thread=scheduler-main on a CPU-tier / BG-PIN cpu -- the host thread is the prefill's long
pole and the decode's host round; a SCHED_OTHER thread on a FIFO worker's cpu waits up to 8 ms per 10 ms. Real thread
affinities (Linux), never a wall time. Plain pytest, never -n.
"""

from __future__ import annotations

import os
import threading

import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

from flliper.srt import formhp_bg_pin as bg

ALLOWED = sorted(os.sched_getaffinity(0))


@pytest.fixture
def worker():
    if len(ALLOWED) < 3:
        pytest.skip("needs 3 allowed cpus")
    bg._MAIN_PIN.clear()
    ev, ready, box = threading.Event(), threading.Event(), {}

    def run():
        box["tid"] = threading.get_native_id()
        ready.set()
        ev.wait(30)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    ready.wait(5)
    yield box["tid"]
    ev.set()
    t.join(5)
    bg.release_cpus(list(bg.local_reserved_cpus()))
    if bg._MAIN_PIN:
        bg.remove_listener(bg._repin_main)
    bg._MAIN_PIN.clear()


def test_nothing_reserved_changes_nothing(worker):
    assert bg.pin_main_thread(tid=worker) == ""
    assert sorted(os.sched_getaffinity(worker)) == ALLOWED


def test_main_thread_leaves_the_cpu_tier_cpus_and_follows_the_reservation(worker):
    bg.pin_main_thread(tid=worker)  # nothing reserved yet: registers the listener, changes nothing
    tier = ALLOWED[:1]
    bg.reserve_cpus(tier)  # the CPU tier starts its workers: the listener re-pins the main thread
    assert sorted(os.sched_getaffinity(worker)) == [c for c in ALLOWED if c not in tier]
    more = ALLOWED[1:2]
    bg.reserve_cpus(more)  # predictors reserve later
    assert sorted(os.sched_getaffinity(worker)) == [c for c in ALLOWED if c not in tier + more]
    bg.release_cpus(tier + more)  # the tier goes away: the original affinity comes back
    assert sorted(os.sched_getaffinity(worker)) == ALLOWED


def test_the_watch_does_not_warn_for_the_pinned_main_thread(worker):
    bg.reserve_cpus(ALLOWED[:1])
    bg.pin_main_thread(tid=worker)
    line, warn = bg.main_thread_lines(worker)
    assert warn is None or "CPU-tier cpu" in warn  # never "a BG-PIN cpu" for the main thread pinned there on purpose
    assert "BG-PIN cpu (the background" not in (warn or "")


def test_env_off_leaves_the_thread_alone(worker, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_MAIN_PIN", "0")
    bg.reserve_cpus(ALLOWED[:1])
    assert bg.pin_main_thread(tid=worker) == ""
    assert sorted(os.sched_getaffinity(worker)) == ALLOWED
