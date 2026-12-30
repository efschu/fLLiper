# SPDX-License-Identifier: Apache-2.0
"""A forward that computes a whole prompt, and the two watchers that look for one that hangs (formhp_goes_on): every piece that is through counts for them, and nothing else does."""

import logging
import threading
import time
import types

import pytest

from flliper.srt import formhp_goes_on as GO
from flliper.srt.managers.scheduler_components import invariant_checker as IC
from flliper.srt.utils import watchdog as W
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def scheduler():
    """A scheduler whose one batch does not come back."""
    batch = types.SimpleNamespace(forward_mode=types.SimpleNamespace(name="EXTEND"), batch_size=lambda: 1, reqs=["a prompt"])
    return types.SimpleNamespace(is_initializing=False, _engine_paused=False, pdflip_dormant=False, forward_ct=7, _fwd_hang_sample=None, cur_batch_for_debug=batch, waiting_queue=[],
                                 running_batch=types.SimpleNamespace(reqs=[]), _pp_blocked_recv_since=None, _pp_blocked_recv_arm=None,
                                 invariant_checker=types.SimpleNamespace(_check_all_pools=lambda _stats: (None, [])), pool_stats_observer=types.SimpleNamespace(get_pool_stats=lambda: None))


@pytest.mark.parametrize("counted", [True, False])
def test_the_watchdog_counts_from_the_last_piece(monkeypatch, counted):
    """A forward five times as long as the watchdog waits, a piece of it through every quarter of that: the process lives. When no more come it ends, one timeout behind the last one. RED before (``counted`` False): the
    counter of the forwards stood still for the length of the prompt."""
    s, ends = scheduler(), threading.Event()
    monkeypatch.setattr(W, "pyspy_dump_schedulers", ends.set)
    if not counted:
        monkeypatch.setattr(GO, "count", lambda: 0)
    GO.begins()
    IC.create_scheduler_watchdog(s, 1.0, soft=True)
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 5.0 and not ends.is_set():
            GO.piece()
            time.sleep(0.05)
        assert ends.is_set() != counted
        assert ends.wait(10.0)
    finally:
        s.cur_batch_for_debug = None                         # (its thread lives as long as this process: from here on it has nothing to watch)


def test_a_line_and_a_stack_only_where_no_piece_comes(monkeypatch):
    monkeypatch.setattr(IC, "_admission_wedge_threshold", lambda: 0.0)
    s, now = scheduler(), time.monotonic()
    assert IC.check_forward_hang_once(s, now=now - 100.0)[0] is False
    GO.piece()
    hang, why = IC.check_forward_hang_once(s, now=time.monotonic())                          # (the counter has stood still for 100 s, the last piece is new)
    assert hang is False and s._fwd_hang_sample == (7, GO.last()), why
    assert IC.check_forward_hang_once(s, now=GO.last() + IC.FORWARD_HANG_SECONDS + 1.0)[0] is True


def test_what_a_long_forward_says_when_it_is_over(monkeypatch, caplog):
    with caplog.at_level(logging.INFO, logger=GO.__name__):
        GO.begins(), GO.piece(), GO.over("a short one")
        monkeypatch.setattr(GO, "LONG_S", 0.0)
        GO.begins(), GO.over("one without pieces")
        assert not caplog.records
        GO.begins()
        for _ in range(3):
            time.sleep(0.02)
            GO.piece()
        GO.over("a prompt")
    assert len(caplog.records) == 1 and "a prompt: one forward" in caplog.text and "3 pieces" in caplog.text
