# SPDX-License-Identifier: Apache-2.0
"""review lendnocpu-1108 (CPU only, plain pytest, never -n): the review fixes on formhp-lendnocpu-1108 (849ee0855 / 9377a4a55).

  F1 the wait's SUCCESS (every victim moved by the room job's commit) is no stall net: end ``none``, not ``gap:no host victim ...``; host victims left in
     layers without a free place are physics (``no_free_place_layer``), the one way to the CPU tier the rule keeps;
  F2 a stall net that cost a full bound is remembered until the next commit (an event): the next lend does not run narrow behind the same hung lane again;
  F3 the foreign-job wait has the no-tick net of the main path (LANE_IDLE_RETRIES);
  F4 the plan ledger books the mailbox per seat (the file of 4 seats holds twice the design's bytes);
  F5 the FORMHP-LEND-VICTIMS ON line names the rule that holds under FLLIPER_FORMHP_LEND_NOCPU;
  F6 the LEND-NOCPU line carries cpu_because= and its ends are keyed by it.
"""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import logging
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_growlane_1107 as GL  # noqa: E402
from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_kv_elastic as KE  # noqa: E402
from flliper.srt import formhp_lend_victims as lv  # noqa: E402
from flliper.srt import formhp_plan as fp  # noqa: E402
from flliper.srt import formhp_v100_lane_effect as lfx  # noqa: E402
from flliper.srt import formhp_v100_room as vr  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402

T4 = GL.T4
T5 = GL.T5


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_LEND_NOCPU", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_MAILBOX_PER_SEAT", raising=False)
    lv.reset_for_tests()
    vr.reset_for_tests()
    fe.reset_for_tests()
    for k in list(KE.LEND_NOCPU):
        KE.LEND_NOCPU[k] = {} if isinstance(KE.LEND_NOCPU[k], dict) else 0
    lfx.DOWN_GBPS.update(ewma=0.5, n=3)
    lfx.E2E_GBPS.update(ewma=0.5, n=3)
    yield
    lfx.DOWN_GBPS.update(ewma=None, n=0)
    lfx.E2E_GBPS.update(ewma=None, n=0)
    lv.reset_for_tests()
    vr.reset_for_tests()
    fe.reset_for_tests()


def _narrow(ex):
    ex.room_ctx = (64, 384, 384, 64)


def _commit(ex, d, layers=None):
    t = d.executor.tables
    n = 0
    for l, vs in ex.vic.items():
        if layers is not None and l not in layers:
            continue
        for e in vs:
            t.tier_of[l][e] = T4
            n += 1
    vr.STATS["out_jobs"] += 1
    vr.STATS["out_launched"] += 1
    vr.STATS["out_moves"] += n


def test_f1_the_success_is_named_none_and_never_a_stall_net(caplog):
    caplog.set_level(logging.INFO, logger=KE.logger.name)
    d, ex = GL._stub(room_floor=0)
    _narrow(ex)
    assert ex._lane_hold(200, "room")
    _commit(ex, d)
    ex._t = 0.25
    assert ex._lane_hold(200, "room") is None
    assert ex._lane_note[0] == "none" and "every victim moved" in ex._lane_note[1], ex._lane_note
    assert lv.because_key(*ex._lane_note) == "none"
    assert KE.LEND_NOCPU["ends"] == {"none": 1}, KE.LEND_NOCPU["ends"]
    line = [r.getMessage() for r in caplog.records if "LEND-NOCPU" in r.getMessage()]
    assert line and "end=none cpu_because=none" in line[0], line
    assert "_lane_stalled" not in ex.__dict__


def test_f1_host_victims_left_without_a_place_in_their_layer_are_physics():
    d, ex = GL._stub(room_floor=0)
    _narrow(ex)
    d.executor.v100_hold = {(1, T4): time.monotonic() + 60, (1, T5): time.monotonic() + 60}   # layer 1 has no place (NACK-held)
    assert ex._lane_hold(200, "room")                                                        # layer 0's victims move
    _commit(ex, d, layers={0})
    ex._t = 0.25
    assert ex._lane_hold(200, "room") is None
    assert ex._lane_note[0] == "physics", ex._lane_note
    assert lv.because_key(*ex._lane_note) in ("no_free_place_layer", "no_free_place", "nack_hold"), ex._lane_note
    if ex._lane_note[1].startswith("a layer"):
        assert lv.because_key(*ex._lane_note) == "no_free_place_layer" and "2 host victim" in ex._lane_note[1]


def test_f2_a_stall_is_remembered_until_the_next_commit(monkeypatch):
    # formhp-relocev-1109 S4 (F4): a foreign job that edited nothing is dropped for the room (FLLIPER_FORMHP_ROOM_PREEMPT, default on; test_formhp_relocev_s4_1109);
    # this test is the wait behind a foreign job (the switch off / a job already in its edit)
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_PREEMPT", "0")
    d, ex = GL._stub(room_floor=0)
    _narrow(ex)
    d.job = sc._Job(id=77, programs=[], planned={}, link=0, deferred=0)
    assert ex._lane_hold(200, "room")
    d.ticks = int(getattr(d, "ticks", 0) or 0) + KE.LANE_JOB_TICKS
    assert ex._lane_hold(200, "room") is None and ex._lane_note[0] == "gap"
    assert "_lane_stalled" in ex.__dict__
    # the next lend: no second full bound behind the same hung job -- at once, named
    ex._t = 0.5
    assert ex._lane_hold(200, "room") is None
    assert ex._lane_note[0] == "gap" and ex._lane_note[1].startswith("the lane stalled") and KE.LEND_NOCPU["stall_skips"] == 1
    ex._t = 0.6
    assert ex._lane_hold(200, "room") is None and KE.LEND_NOCPU["stall_skips"] == 2
    assert ex._lane_note[1].count("the lane stalled") == 1          # no nested text
    # a commit (the event): the wait is armed again
    d.jobs_done = int(getattr(d, "jobs_done", 0) or 0) + 1
    ex._t = 0.7
    assert ex._lane_hold(200, "room"), "a commit since the stall must re-arm the wait"
    assert "_lane_stalled" not in ex.__dict__


def test_f2_the_switch_off_keeps_no_stall_memory(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_LEND_NOCPU", "0")
    d, ex = GL._stub(room_floor=0)
    ex._lane_stalled = (KE._lane_commit_sig(d), "x")
    _narrow(ex)
    ex._lane_hold(200, "room")
    assert KE.LEND_NOCPU["stall_skips"] == 0


def test_f3_the_foreign_wait_ends_when_the_cascade_does_not_tick(monkeypatch):
    # formhp-relocev-1109 S4 (F4): a foreign job that edited nothing is dropped for the room (FLLIPER_FORMHP_ROOM_PREEMPT, default on; test_formhp_relocev_s4_1109);
    # this test is the wait behind a foreign job (the switch off / a job already in its edit)
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_PREEMPT", "0")
    d, ex = GL._stub(room_floor=0)
    _narrow(ex)
    d.job = sc._Job(id=78, programs=[], planned={}, link=0, deferred=0)
    out = None
    for i in range(KE.LANE_IDLE_RETRIES + 2):
        out = ex._lane_hold(200, "room")
        if out is None:
            break
    assert out is None and ex._lane_note[0] == "gap" and "did not tick" in ex._lane_note[1], ex._lane_note
    assert i >= KE.LANE_IDLE_RETRIES - 1


def test_f4_the_ledger_books_the_mailbox_per_seat(monkeypatch):
    assert fp.mailbox_ledger_gib(2.0, 2) == 2.0
    assert fp.mailbox_ledger_gib(2.0, 4) == 4.0
    assert fp.mailbox_ledger_gib(2.0, 3) == 3.0
    assert sc.mailbox_per_seat_on is fp.mailbox_per_seat_on and sc.MAILBOX_DESIGN_SEATS == fp.MAILBOX_DESIGN_SEATS
    import types

    codec = types.SimpleNamespace(nbytes=2764824)
    s4, _ = sc.mailbox_slots(codec, 0, n_seats=4)
    booked = fp.mailbox_ledger_gib(2.0, 4) * (1 << 30)
    real = sc.SwapMailbox.bytes_needed(codec, s4, 4)
    assert real <= booked and booked - real < 2 * 4 * 2 * (codec.nbytes + 8192), (real, booked)   # the file the ledger books, within a slot per half
    monkeypatch.setenv("FLLIPER_FORMHP_MAILBOX_PER_SEAT", "0")
    assert fp.mailbox_ledger_gib(2.0, 4) == 2.0


def test_f5_the_on_line_names_the_rule_that_holds(monkeypatch):
    lv.TOPO.update(external=[4, 5], lane=[4, 5], room=True, static=[], off="")
    s = lv.on_line()
    assert "WAITS for the room job's commit" in s and "refused once per lend" not in s
    monkeypatch.setenv("FLLIPER_FORMHP_LEND_NOCPU", "0")
    assert "refused once per lend" in lv.on_line()
