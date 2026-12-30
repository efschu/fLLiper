# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1225: a partner card that ran no round for five seconds reports its free memory anew before a prompt's width is planned on it (formhp_peer_vram.ask_old_reports).

"peer3 binds 1 rows (free 1 + trimmable 0 ...; its free figure is STALE (8.4 s since the peer published): one page until it publishes again" -- 16 of 137 prompts began with a
pass of ONE row, the rest came 232 ms later. The card is the real loop of FormhpPeerRuntime behind a real wake socket, its driver and allocator are the tests' stand-in."""
from __future__ import annotations

import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
from test_formhp_idleloop_wake_1112 import _G, _peer, _Rec, _run, _until, _wake  # noqa: E402
from test_formhp_vramboss_s4d_1109 import MIB, _pv_board, _pv_done  # noqa: E402

from flliper.srt import formhp_peerwake as W  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

PAGE, WIDE = 1, 4096


@pytest.fixture
def world(monkeypatch):
    """(formhp_peer_vram, the card's driver, the clock, the wake, the ringer): the card reported 2 000 MiB free and its cache, the host is idle."""
    W.reset_for_tests()
    pv, sh, c, clock = _pv_board(monkeypatch)
    monkeypatch.setattr(pv, "model_price", lambda: (0.0, 0.0))
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_PLAN_LINE_MIB", "1024")
    pv.ASKED.update(n=0, silent=0, ms_max=0.0, next_t=0.0)
    pv.round_start(now=1.0)
    assert pv.cap_rows(WIDE, PAGE)[0] == WIDE                                          # beside running rounds the card carries the whole width
    pw, rg = _wake()
    monkeypatch.setattr(W, "_RINGER", rg)
    rg.ring(W.CODE_IDLE)
    assert _until(lambda: pw.idle_signalled())
    yield pv, c, clock, pw, rg
    pw.close()
    W.reset_for_tests()
    _pv_done(pv)


@pytest.fixture
def idle_card(world, monkeypatch):
    """The card's own loop, blocked in the host's idle for 8.4 s."""
    rt, ctr = _peer(monkeypatch, _G(["classic"]))
    end = [False]
    th, _box = _run(rt, lambda: end[0])
    time.sleep(0.2)
    assert th.is_alive() and ctr.sleeps == 0
    world[2]["t"] += 8.4
    yield rt
    end[0] = True
    world[3].close()
    th.join(3)


def test_the_first_pass_behind_a_pause_has_its_width(world, idle_card):
    pv, _c, clock, _pw, _rg = world
    rows, note, bind = pv.cap_rows(WIDE, PAGE)
    assert (rows, bind) == (WIDE, None), note                                          # before: 1 row, "STALE"
    assert pv.view(1)["pub_t"] == clock["t"] and pv.ASKED["n"] == 1 and pv.ASKED["silent"] == 0


def test_what_the_card_took_meanwhile_is_seen(world, idle_card):
    """The old figure does not simply go on counting: 1 992 of the 2 000 MiB are gone and the cache with them, the width is planned on the 8 that are left: too little for the rows of a full sub-chunk (10
    MiB here) and half as much beside them."""
    pv, c, _clock, _pw, _rg = world
    c.free, c.reserved = 8 * MIB, c.allocated
    rows, note, bind = pv.cap_rows(WIDE, PAGE)
    assert pv.view(1)["free"] == 8.0 and "STALE" not in note, note
    assert PAGE < rows < WIDE and bind == "peer1"
    pv.round_start(now=2.0)
    assert rows == pv.cap_rows(WIDE, PAGE)[0]                                          # the width a round start with these figures gives


def test_a_silent_card_costs_a_bounded_wait_and_is_planned_with_care(world):
    """Nobody's loop runs behind the socket."""
    pv, _c, clock, _pw, rg = world
    clock["t"] += 8.4
    t0 = time.perf_counter()
    rows, note, _bind = pv.cap_rows(WIDE, PAGE)
    took = time.perf_counter() - t0
    assert rows == pv.LEAST_ROWS and "STALE" in note
    assert pv.ASK_WAIT_S <= took < pv.ASK_WAIT_S + 0.2 and pv.ASKED["silent"] == 1
    sent = rg.counters["sent"]
    pv.cap_rows(WIDE, PAGE)
    assert rg.counters["sent"] == sent                                                 # not rung and waited for at every decision ...
    clock["t"] += pv.ASK_PAUSE_S + 0.1
    pv.cap_rows(WIDE, PAGE)
    assert rg.counters["sent"] > sent                                                  # ... but again after a while


def test_a_young_report_and_a_busy_host_ask_nobody(world, monkeypatch):
    pv, _c, clock, _pw, rg = world
    clock["t"] += 8.4
    rg.ring(W.CODE_BUSY)
    t0 = time.perf_counter()
    assert pv.ask_old_reports() == 0 and time.perf_counter() - t0 < pv.ASK_WAIT_S      # its cards do not block in the idle: no ring, no wait
    rec = _Rec()
    monkeypatch.setattr(W, "_RINGER", rec)
    pv.round_start(now=2.0)
    assert pv.cap_rows(WIDE, PAGE)[0] == WIDE and rec.codes == []


def test_the_report_follows_the_record_that_woke_the_card(world, idle_card):
    """A record may take memory: what the card reports is what it has behind it. A young report is not repeated at every ring."""
    pv, c, clock, _pw, rg = world
    owed = [700]

    def apply_control():
        if owed:
            c.free -= owed.pop() * MIB
            return 1
        return 0

    idle_card.apply_control = apply_control
    rg.ring(W.CODE_CTRL)
    assert _until(lambda: pv.view(1)["pub_t"] == clock["t"]) and pv.view(1)["free"] == 1300.0
    n = pv._PUB["n"]
    rg.ring(W.CODE_CTRL)
    time.sleep(0.2)
    assert pv._PUB["n"] == n


def test_the_report_out_of_the_idle_trims_nothing(world, monkeypatch):
    """Under the trim line a round's start gives the cache back (5 to 15 ms on the device); the host waits for this report."""
    pv, c, clock, _pw, _rg = world
    trims = []
    monkeypatch.setattr(c, "empty_cache", lambda: trims.append(1), raising=False)
    c.free, c.reserved = 450 * MIB, 1100 * MIB
    clock["t"] += 8.4
    assert pv.report_awake() and not trims
    v = pv.view(1)
    assert v["free"] == 450.0 and v["ret"] == 765.0                                    # the cache stands beside it, the host counts both
    pv.round_start(now=1e9)
    assert trims                                                                       # (the round's start does)
