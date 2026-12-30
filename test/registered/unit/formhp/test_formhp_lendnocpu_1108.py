# SPDX-License-Identifier: Apache-2.0
"""formhp-lendnocpu-1108 (CPU only, plain pytest, never -n): a lend's victims go to free partner places, never to the CPU tier while such places are free.

Never the CPU while VRAM is free; that a prefill never waits is a derivation in the code and gives way: it
waits for a moment until the places have been moved, so nothing may hold the move up.
230v7t / 230v7s: FORMHP-LEND-VICTIMS cpu=110975 vs partner=1157 (186898 vs 1197), cpu_victims_with_free_partner = all of them; cpu_because
price_no_hold 259 / room_job_late 63 / room_job_capped 4.

Pinned (``HostKvElastic._lane_hold`` for a ROOM grow, FLLIPER_FORMHP_LEND_NOCPU default on):
  (a) a price that would have run the grow over the CPU holds instead (price_no_hold gone), also without a chunk price in hand;
  (b) no once-per-lend cut: every decision is refused until the room job moved the victims; the commit is the event that ends it;
  (c) no victim budget per wait (all victims with a free place move);
  (d) a pending room target keeps its own set and the grow waits for its job (room_job_late gone);
  (e) a foreign cascade job in flight is waited for (its commit is the event), with the stall net;
  (f) no free place -> the CPU tier, named physics / no_free_place; the stage grow is untouched;
  (g) the instrument: LEND-NOCPU line + FEATURE-EFFECT lend-nocpu (wait ms per lend, victims moved, e2e GB/s, refused decisions);
  (h) the mailbox keeps the design's slots per seat (192 at the NF payload) for any seat count -- no artificial cap on the relocation.
"""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import logging
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_growlane_1107 as GL  # noqa: E402
from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_kv_elastic as KE  # noqa: E402
from flliper.srt import formhp_lend_victims as lv  # noqa: E402
from flliper.srt import formhp_v100_lane_effect as lfx  # noqa: E402
from flliper.srt import formhp_v100_room as vr  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402

T4 = GL.T4
TIER_HOST = 0


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_LEND_NOCPU", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_MAILBOX_PER_SEAT", raising=False)
    lv.reset_for_tests()
    vr.reset_for_tests()
    fe.reset_for_tests()
    for k in list(KE.LEND_NOCPU):
        KE.LEND_NOCPU[k] = {} if isinstance(KE.LEND_NOCPU[k], dict) else 0
    lfx.DOWN_GBPS.update(ewma=0.5, n=3)       # a SLOW lane: the old price would run every room grow over the CPU
    lfx.E2E_GBPS.update(ewma=0.5, n=3)
    yield
    lfx.DOWN_GBPS.update(ewma=None, n=0)
    lfx.E2E_GBPS.update(ewma=None, n=0)
    lv.reset_for_tests()
    vr.reset_for_tests()
    fe.reset_for_tests()


def _narrow(ex):
    ex.room_ctx = (64, 384, 384, 64)   # 64 rows fit without the room, 384 wanted: the old price says "no hold"


def test_a_a_priced_out_room_grow_waits_for_the_lane_instead_of_the_cpu():
    d, ex = GL._stub(room_floor=0)
    _narrow(ex)
    msg = ex._lane_hold(200, "room")
    assert msg and msg.startswith(KE.AHEAD_REFUSAL) and KE.LANE_REFUSAL_MARK in msg, "the price ran the room grow over the CPU while places are free"
    assert ex._ahead["lane_wait"] is True and KE.LEND_NOCPU["price_overridden"] == 1 and KE.LEND_NOCPU["waits"] == 1
    d2, ex2 = GL._stub(room_floor=0)
    ex2.room_ctx = None                                     # no chunk price in hand: still the rule, not the CPU
    assert ex2._lane_hold(200, "room")


def test_a_the_switch_off_is_the_old_price(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_LEND_NOCPU", "0")
    d, ex = GL._stub(room_floor=0)
    _narrow(ex)
    assert ex._lane_hold(200, "room") is None and ex._lane_note[0] == "price" and lv.because_key(*ex._lane_note) == "price_no_hold"


def test_b_every_decision_waits_until_the_commit_moved_the_victims_and_the_end_is_named(caplog):
    caplog.set_level(logging.INFO, logger=KE.logger.name)
    d, ex = GL._stub(room_floor=0)
    _narrow(ex)
    for i in range(4):                                     # no once-per-lend cut: the next chunk decisions are refused too
        ex._t = 0.1 * i
        assert ex._lane_hold(200, "room"), i
    assert KE.LEND_NOCPU["once_overridden"] == 3 and KE.LEND_NOCPU["waits"] == 4
    t = d.executor.tables
    for l, vs in ex.vic.items():                           # the room job committed: every victim sits on a partner place now
        for e in vs:
            t.tier_of[l][e] = T4
    vr.STATS["out_jobs"] += 1
    vr.STATS["out_launched"] += 1
    vr.STATS["out_moves"] += sum(len(v) for v in ex.vic.values())
    ex._t = 0.5
    assert ex._lane_hold(200, "room") is None              # the grow runs: no host victim left to demote to the CPU
    assert KE.LEND_NOCPU["lends"] == 1 and KE.LEND_NOCPU["moved"] == 4 and KE.LEND_NOCPU["narrow"] == 4
    assert abs(KE.LEND_NOCPU["wait_ms"] - 500.0) < 1e-6
    line = [r.getMessage() for r in caplog.records if "LEND-NOCPU" in r.getMessage()]
    assert line and "wait_ms=500 victims=4 moved=4" in line[0] and "e2e_gbps=" in line[0] and "narrow_decisions=4" in line[0]
    f = fe._FEATURES.get("lend-nocpu")
    assert f is not None and f.counters.get("victims_moved") == 4 and f.counters.get("narrow_decisions") == 4


def test_c_no_victim_budget_cuts_the_set_under_the_rule(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_GROW_LANE_WAIT_MS", "1")   # the 300-ms budget squeezed to one victim
    d, ex = GL._stub(room_floor=0)
    d.executor.peer_link_gbs = {T4: 0.0001}
    _narrow(ex)
    assert ex._lane_hold(200, "room")
    assert ex._lane_wait["elig"] == 4 and KE.LEND_NOCPU["budget_overridden"] == 1


def test_d_a_pending_room_target_keeps_its_set_and_the_grow_waits_for_its_job():
    d, ex = GL._stub(room_floor=0)
    _narrow(ex)
    tgt = {"k": 6, "why": "room 900 MiB", "victims": {0: [0, 1], 1: [0, 1]}, "urgent": True, "urgent_until": 5.0, "t_victims": 0.0, "standing": False}
    ex._ahead = tgt
    assert ex._lane_hold(200, "room"), "a pending room target's victims went to the CPU (room_job_late)"
    assert ex._ahead is tgt and ex._ahead["why"] == "room 900 MiB" and ex._ahead["lane_wait"] is True
    assert KE.LEND_NOCPU["target_waits"] == 1


def test_e_a_foreign_job_in_flight_is_waited_for_and_the_stall_net_still_ends_it(monkeypatch):
    # formhp-relocev-1109 S4 (F4): a foreign job that has edited nothing is DROPPED for the room now (FLLIPER_FORMHP_ROOM_PREEMPT, default on; pinned in
    # test_formhp_relocev_s4_1109). This test is the case where it is not dropped -- the switch off (and, in production, a job already in its edit): wait + stall net
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_PREEMPT", "0")
    d, ex = GL._stub(room_floor=0)
    _narrow(ex)
    d.job = sc._Job(id=77, programs=[], planned={}, link=0, deferred=0)      # a pair / park / fill job in flight
    msg = ex._lane_hold(200, "room")
    assert msg and "foreign cascade job 77" in msg and KE.LEND_NOCPU["foreign_waits"] == 1
    d.ticks = int(getattr(d, "ticks", 0) or 0) + KE.LANE_JOB_TICKS          # no progress for the stall bound
    assert ex._lane_hold(200, "room") is None and ex._lane_note[0] == "gap" and "made no progress" in ex._lane_note[1]


def test_f_no_free_place_is_the_only_way_to_the_cpu_and_stage_grows_are_untouched():
    d, ex = GL._stub(room_floor=0, spare=())                                   # no free partner place at all
    _narrow(ex)
    assert ex._lane_hold(200, "room") is None and ex._lane_note[0] == "physics" and lv.because_key(*ex._lane_note) == "no_free_place"
    d, ex = GL._stub(room_floor=0)
    _narrow(ex)
    d.job = sc._Job(id=78, programs=[], planned={}, link=0, deferred=0)
    n0 = dict(KE.LEND_NOCPU)
    assert ex._lane_hold(200, "stage") is None and ex._lane_note[0] in ("gap", "price")   # a stage grow keeps its own rules (price / foreign job: no wait)
    assert KE.LEND_NOCPU["foreign_waits"] == n0["foreign_waits"] and KE.LEND_NOCPU["waits"] == n0["waits"]


def test_h_the_mailbox_keeps_its_slots_per_seat_for_any_seat_count(monkeypatch):
    codec = types.SimpleNamespace(nbytes=2764824)
    s2, _ = sc.mailbox_slots(codec, 0, n_seats=2)
    s4, src = sc.mailbox_slots(codec, 0, n_seats=4)
    assert s4 == s2 and s2 >= 190 and "kept per seat" in src, "the seats split the mailbox: a room job is capped at half the design"
    assert sc.SwapMailbox.bytes_needed(codec, s4, 4) == 2 * sc.SwapMailbox.bytes_needed(codec, s2, 2)
    monkeypatch.setenv("FLLIPER_FORMHP_MAILBOX_PER_SEAT", "0")
    s4_old, _ = sc.mailbox_slots(codec, 0, n_seats=4)
    assert s4_old == s2 // 2 or abs(s4_old - s2 / 2) <= 1
    assert sc.mailbox_slots(codec, 50, n_seats=4) == (50, "env")
