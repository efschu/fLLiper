# SPDX-License-Identifier: Apache-2.0
"""formhp-f2-1107: the victims of EVERY host-slot grow go to a free partner place before the CPU tier, and FORMHP-LEND-VICTIMS says where
they went and why the CPU when it did (boot 230v5m: static partner seats, swaps=0, demoted=1281 standby=1281, reserve_lk 28 of 29)."""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

import logging
import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_v100_room_1106 as TR
from flliper.srt import feature_effect as fe
from flliper.srt import formhp_kv_elastic as KE
from flliper.srt import formhp_lend_victims as lv
from flliper.srt import formhp_v100_room as vr
from flliper.srt.layers.moe import formhp_swap_cascade as sc

T4, T5 = TR.T4, TR.T5


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    lv.reset_for_tests()
    vr.reset_for_tests()
    fe.reset_for_tests()
    fe._FEATURES.pop(lv.FE_NAME, None)
    monkeypatch.delenv(lv.ENV, raising=False)
    yield
    lv.reset_for_tests()
    fe.reset_for_tests()
    fe._FEATURES.pop(lv.FE_NAME, None)


# ------------------------------------------------------------------------------------------------------- reasons + the line
def test_reason_names_the_cause_in_order_with_its_kind():
    t = {"external": (4, 5), "lane": (), "static": (4, 5), "room": False, "off": ""}
    k, txt = lv.reason(9, t)                                                        # the 230v5m case
    assert k == "config" and "no swap lane" in txt and "swaps=0" in txt
    t = {"external": (4, 5), "lane": (4,), "static": (5,), "room": False, "off": "FLLIPER_FORMHP_V100_ROOM=0"}
    k, txt = lv.reason(9, t)
    assert k == "config" and "room job not wired" in txt and "FLLIPER_FORMHP_V100_ROOM=0" in txt
    t["room"] = True
    assert lv.reason(0, t, why="room 4096 MiB")[0] == "physics" and "places full" in lv.reason(0, t, why="room 4096 MiB")[1]
    k, txt = lv.reason(5, t, why="stage 99")                                        # a stage / standing grow: not a room target
    assert k == "design" and "by design" in txt
    # review b: a 'stage ...' grow that served a pending ROOM's target names its victims to the partners -> its CPU victims are a gap
    k, txt = lv.reason(5, t, why="stage 99 room 4096 MiB", cpu=2, room_target=True)
    assert k == "gap" and "5 free partner place(s)" in txt
    assert lv.reason(0, t, why="stage 99", room_target=True)[0] == "physics"
    assert lv.reason(5, t, why="room 1 MiB", room_target=False)[0] == "design"      # the target, not the prefix, decides when it is known
    k, txt = lv.reason(5, t, why="room 1 MiB", cpu=10, detail={"held_layers": 3})
    assert k == "gap" and "3 layer(s) under a NACK hold" in txt
    # formhp-nocpu-1108: the bare mailbox size names no cap (230v7m: 70 such lines while the room jobs moved 505) -- only a job that carried a tier's share
    k, txt = lv.reason(5, t, why="room 1 MiB", cpu=10, detail={"mailbox_slots": 8})
    assert k == "gap" and "mailbox cap" not in txt and "decided at the grow" in txt
    k, txt = lv.reason(5, t, why="room 1 MiB", cpu=10, detail={"mailbox_slots": 8, "room_capped": 1})
    assert k == "gap" and "mailbox cap: 1 room job(s)" in txt and "share of 8 moves per job, 10 victims" in txt
    k, txt = lv.reason(5, t, why="room 1 MiB", cpu=10, detail={"places_min_layer": 0})
    assert k == "physics" and "no free partner place" in txt
    k, txt = lv.reason(5, t, why="room 1 MiB", cpu=2, detail={"pinned_rows": 40, "places_min_layer": 2, "mailbox_slots": 8})
    assert k == "gap" and "5 free partner place(s)" in txt and "40 CPU rows pinned for prefill copies" in txt and "heat drift" in txt
    assert lv.reason(None, {"external": (), "lane": (), "static": (), "room": False, "off": ""}) == ("config", "no external partner")


def test_a_boot_without_a_swap_lane_says_so_per_grow(caplog):
    lv.set_topology((4, 5), (), room=False)
    assert "NO swap lane on any partner seat [4, 5]" in lv.on_line() and "cold lookups" in lv.on_line()
    with caplog.at_level(logging.INFO, logger=lv.logger.name):
        line = lv.note_grow(1281, "stage 1048576 room 3000 MiB", standby=1281, converted=0, places_left=None, out_moves=0)
    assert "why=stage victims=1281 partner=0 back=0 net=0 cpu=1281 (standby=1281 converted=0) cpu_share=1.000" in line
    assert "kind=config reason=no swap lane" in line and any(r.getMessage() == line for r in caplog.records)


def test_partner_victims_are_net_of_the_way_back_and_the_line_carries_the_layer_minimum():
    lv.set_topology((4, 5), (4, 5), room=True)
    l1 = lv.note_grow(0, "room 4096 MiB", places_left=3, out_moves=10, detail={"places_min_layer": 1})
    assert "victims=10 partner=10 back=0 net=10 cpu=0" in l1 and "cpu_share=0.000" in l1 and "reason=-" in l1 and "free_min_per_layer=1" in l1
    l2 = lv.note_grow(6, "room 4096 MiB", places_left=0, out_moves=14, back_moves=3)
    assert "victims=10 partner=4 back=3 net=1 cpu=6" in l2 and "kind=physics reason=partner places full" in l2
    assert lv.note_grow(0, "stage 1", places_left=0, out_moves=14, back_moves=3) is None
    assert lv.STATS == {"grows": 2, "partner": 14, "back": 3, "cpu": 6, "cpu_free_partner": 0,
                        "cpu_free_partner_exact": 0, "cpu_free_partner_coarse": 0, "cpu_free_partner_stage": 0}   # + the counters of raumopfer-1109 R0-R4 (dc05615b8)


def test_silent_without_external_partners_and_with_the_switch_off(monkeypatch):
    assert lv.on_line() == "" and lv.note_grow(50, "room 1 MiB", out_moves=0) is None   # the 3-card form: nothing, no FEATURE-EFFECT
    assert lv.FE_NAME not in fe._FEATURES and lv.STATS["grows"] == 0
    lv.set_topology((4,), (4,), room=True)
    monkeypatch.setenv(lv.ENV, "0")
    assert lv.note_grow(50, "room 1 MiB", out_moves=0) is None


def _window(topo, *grows):
    lv.reset_for_tests()
    fe.reset_for_tests()
    fe._FEATURES.pop(lv.FE_NAME, None)
    lv.set_topology(*topo[:2], room=topo[2])
    for g in grows:
        lv.note_grow(g[0], g[1], places_left=g[2], out_moves=g[3], detail=g[4] if len(g) > 4 else None)
    with fe._LOCK:
        fe._merge_locked()
    return lv._verdict(fe._FEATURES[lv.FE_NAME], 60.0)


def test_feature_effect_verdicts_physics_config_gap_ok():
    v, why, extra = _window(((4,), (), False), (100, "stage 1", None, 0))
    assert v == "NO_EFFECT" and "cannot place victims" in why and "cpu_by_kind=config:100" in extra        # swaps=0: a configuration, not HARM
    v, why, _ = _window(((4,), (4,), True), (5, "room 1 MiB", 0, 0))
    assert v == "AT_PHYSICS" and "places full" in why
    v, why, extra = _window(((4,), (4,), True), (5, "room 1 MiB", 7, 0, {"places_min_layer": 3}))
    assert v == "IMPL_GAP" and "with a partner place free" in why and "gap:5" in extra
    v, why, extra = _window(((4,), (4,), True), (5, "stage 9", 7, 0))
    assert v == "NO_EFFECT" and "by design" in why and "cpu_by_kind=config:0,design:5" in extra     # review a: not an IMPL_GAP
    v, why, _ = _window(((4,), (4,), True), (5, "stage 9", 7, 0), (4, "room 1 MiB", 7, 0, {"places_min_layer": 3}))
    assert v == "IMPL_GAP"                                                                       # a real gap wins over a design share
    v, why, extra = _window(((4,), (4,), True), (0, "room 1 MiB", 2, 7))
    assert v == "OK" and "partner_victims=7" in extra


# --------------------------------------------------------------------------------------------- (a) which targets name their victims
def _ex(a, lent=None, jobs=0):
    ex = KE.HostKvElastic.__new__(KE.HostKvElastic)
    ex._ahead = a
    if lent is not None:
        ex.v100_room = types.SimpleNamespace(_room_lent_pruned=lambda: lent, jobs_done=jobs)
    return ex


def test_only_a_room_target_names_victims_standing_and_stage_stay_out():
    """Review A1: no swap in the middle of a decode (roomstand / standpause), the reserve is the pending room's."""
    assert _ex(None).ahead_room_victims() == {}
    assert _ex({"why": "stage 131072", "victims": {0: [1, 2]}, "standing": False}).ahead_room_victims() == {}                     # KV stage
    assert _ex({"why": "stage 9 standing room 4096 MiB", "victims": {0: [4]}, "standing": True}).ahead_room_victims() == {}       # standing room
    assert _ex({"why": "stage 9", "victims": {0: [4]}, "standing": False, "urgent": True}).ahead_room_victims() == {}             # urgent stage
    assert _ex({"why": "room 4096 MiB", "victims": {0: [3]}, "standing": False}).ahead_room_victims() == {0: [3]}
    assert _ex({"why": "stage 1", "victims": {0: [5]}, "standing": False, "room_pending": True}).ahead_room_victims() == {0: [5]}
    assert _ex({"why": "room 1 MiB", "victims": {0: [3]}, "standing": True}).ahead_room_victims() == {}
    assert _ex({"why": "room 1 MiB", "victims": None, "standing": False}).ahead_room_victims() == {}
    assert _ex({"why": "room 1 MiB", "victims": {0: [], 1: [5]}, "standing": False}).ahead_room_victims() == {1: [5]}


def test_lent_experts_stay_in_the_set_while_a_room_target_stands_and_go_when_it_is_gone():
    lent = {(0, 7): T4, (1, 2): T5}
    a = {"why": "room 1 MiB", "victims": {0: [7, 8]}, "standing": False}
    assert _ex(a, lent).ahead_room_victims() == {0: [7, 8], 1: [2]}            # no duplicate; a layer with only lent experts appears
    assert _ex(a, {}).ahead_room_victims() == {0: [7, 8]}
    assert _ex(None, lent).ahead_room_victims() == {}                          # target gone: nothing named -> the cascade brings them back
    assert _ex({"why": "stage 3 standing room 1 MiB", "victims": {0: [7]}, "standing": True}, lent).ahead_room_victims() == {}   # standing: back


def test_the_victim_set_is_cached_until_the_target_the_lent_set_or_a_job_changes():
    """Review M5: the cascade asks every 0.25 s; O(victims + lent) once, then a key compare."""
    lent = {(0, 7): T4}
    a = {"why": "room 1 MiB", "victims": {0: [1, 2]}, "standing": False, "t_victims": 1.0}
    ex = _ex(a, lent)
    first = ex.ahead_room_victims()
    assert ex.ahead_room_victims() is first
    lent[(1, 1)] = T4
    assert ex.ahead_room_victims() is not first and ex.ahead_room_victims() == {0: [1, 2, 7], 1: [1]}
    again = ex.ahead_room_victims()
    ex.v100_room.jobs_done = 3
    assert ex.ahead_room_victims() is not again
    a["victims"] = {0: [9]}
    assert ex.ahead_room_victims() == {0: [9, 7], 1: [1]}


def _driver_with(a, lent_victims=None):
    d = TR._driver(host_rows=4)
    d.add_spare_slots(T4, [2, 2])
    d.add_spare_slots(1, [2, 2])        # formhp-opferkette-1110: the lend victims' first stage is the 3080 -- free homes there (a full 3080 first sends its coldest to the x16: kind ladder)
    d.room_tiers, d.v100_room = (T4, T5), True
    d.room_held = lambda: False
    d.launched = []
    d._launch = lambda job: d.launched.append(job)
    ex = _ex(a)
    ex.v100_room = d
    d.room_victims = ex.ahead_room_victims
    return d, ex


def _commit(d, job):
    tt = d.executor.tables
    for l, e, tier, slot, row in job.ring_cells.tolist():
        tt.tier_of[l][e], tt.slot_of[l][e], tt.cpu_row[l][e] = tier, slot, row
    d.holder, d.flip_totals, d._flush = None, {"jobs": 0, "ring_jobs": 0, "moves": 0, "zero_copy": 0, "flip_ms_max": 0.0}, False
    d._commit_finish = lambda job: None
    sc.CascadeSwapDriver._commit_flip_after(d, job, 0.0, 0.0)


CAPS = {"down": 8, "up": 8, "bdown": 0, "bup": 0}


def test_a_standing_target_during_a_decode_starts_no_out_job():
    """Review A1 test: the standing target (victims named by the grow's pick) never makes the cascade move an expert off the host."""
    d, ex = _driver_with({"why": "stage 9 standing room 1 MiB", "victims": {0: [0, 1]}, "standing": True})
    ex._decoding = True
    assert sc.CascadeSwapDriver._room_due(d) is False
    assert sc.CascadeSwapDriver._plan_room_v100(d, CAPS) is False and d.launched == []


def test_fill_repick_does_not_run_the_conveyor_belt_for_standing_and_stage_targets():
    """Review A2 test: the fill refills the holes, the re-pick names new victims, the next out job follows -- not for a target that is
    not a room's. The same sequence under a ROOM target is the intended path (its victims go, once per pick)."""
    for a in ({"why": "stage 9 standing room 1 MiB", "victims": {0: [0, 1]}, "standing": True},
              {"why": "stage 9", "victims": {0: [0, 1]}, "standing": False}):
        d, ex = _driver_with(dict(a))
        for cycle in range(3):                                  # fill -> re-pick (new victims every cycle) -> plan
            ex._ahead["victims"] = {0: [cycle, cycle + 1]}
            assert sc.CascadeSwapDriver._plan_room_v100(d, CAPS) is False
        assert d.launched == []
    d, ex = _driver_with({"why": "room 1 MiB", "victims": {0: [0, 1]}, "standing": False})
    assert sc.CascadeSwapDriver._plan_room_v100(d, CAPS) is True and d.launched[-1].room == "out"


def test_a_room_target_moves_its_victims_out_and_the_cascade_does_not_bring_them_back_until_the_room_returns():
    """Mutant: without the lent experts in the set a satisfied room target (no host victims left) reads as 'room over' and the cascade
    immediately launches the way back (out / back / out ...). The way back is the event 'room returned' (no room held, no target)."""
    a = {"why": "room 1 MiB", "victims": {0: [0, 1]}, "standing": False}
    d, ex = _driver_with(a)
    assert sc.CascadeSwapDriver._plan_room_v100(d, CAPS) is True and d.launched[-1].room == "out"
    _commit(d, d.launched[-1])
    assert d.room_lent == {(0, 0): 1, (0, 1): 1}                  # on the 3080 (stage 1 of the chain)
    a["victims"] = {}                                      # the refresh: the host holds no victim any more (n_drop = 0)
    ex._arv_cache = None
    n = len(d.launched)
    assert sc.CascadeSwapDriver._plan_room_v100(d, CAPS) is False and len(d.launched) == n   # stays out while the target stands
    ex._ahead = None
    d.room_held = lambda: True                             # the grow happened: the room is held (target gone after the grow)
    assert sc.CascadeSwapDriver._plan_room_v100(d, CAPS) is False                              # a flickering target / the held room: no back
    d.room_held = lambda: False                            # the event: the room is returned
    assert sc.CascadeSwapDriver._plan_room_v100(d, CAPS) is True and d.launched[-1].room == "back"


def test_a_stage_target_that_flickers_causes_no_out_back_pairs():
    """Review M3: a stage target (look = used + incoming + 2 x air, _ahead = None after every grow) names nothing, so there is nothing
    for the way back to react to either."""
    d, ex = _driver_with({"why": "stage 9", "victims": {0: [0, 1]}, "standing": False})
    for i in range(6):
        ex._ahead = None if i % 2 else {"why": "stage 9", "victims": {0: [0, 1]}, "standing": False}
        assert sc.CascadeSwapDriver._plan_room_v100(d, CAPS) is False
    assert d.launched == []


def test_driver_detail_reads_holds_mailbox_pinned_rows_and_the_layer_minimum():
    d = TR._driver(host_rows=4)
    d.add_spare_slots(T4, [2, 0])
    d.room_tiers = (T4, T5)
    d.executor.v100_hold = {(1, T4): __import__("time").monotonic() + 60, (0, T5): 0.0}
    d.pinned_cpu_rows = {0: {1, 2, 3}, 1: set()}
    got = lv.driver_detail(d)
    assert got["held_layers"] == 1 and got["mailbox_slots"] == 8 and got["pinned_rows"] == 3 and got["places_min_layer"] == 0
    assert lv.driver_detail(None) == {}


def test_the_grow_line_is_written_for_every_why_not_only_a_room():
    src = open(KE.__file__).read()
    body = src[src.index("    def _ahead_line("):src.index("        logger.info(\"%s %s kv=%d->%d room_mib=%d")]
    i_note, i_room = body.index("note_grow("), body.index('if str(why).startswith("room"):')
    assert i_note < i_room                                  # before the room-only block: stage and standing grows are named too
    assert "back_moves=" in body and "detail=_lv.driver_detail(" in body and "room_target=bool(" in body and 'a.get("room_pending")' in body


def test_the_construction_writes_the_on_line_with_the_reason_for_static_partners():
    src = open(os.path.join(os.path.dirname(KE.__file__), "formhp_construct.py")).read()
    assert "FORMHP-LEND-VICTIMS ON line failed" in src and "_lv.set_topology(_ext_all" in src and "_lv.on_line()" in src


def test_three_card_form_is_untouched():
    """No external partner: the room victims are wired only with ``drv.v100_room`` (none here), the LEND-VICTIMS line/effect are silent."""
    src = open(KE.__file__).read()
    i = src.index("drv.room_victims = ex.ahead_room_victims")
    assert 'if getattr(drv, "v100_room", False):' in src[i - 400:i]
    lv.reset_for_tests()
    assert lv.note_grow(10, "room 1 MiB", out_moves=0) is None and lv.STATS == {"grows": 0, "partner": 0, "back": 0, "cpu": 0, "cpu_free_partner": 0,
                                                                                     "cpu_free_partner_exact": 0, "cpu_free_partner_coarse": 0, "cpu_free_partner_stage": 0}
    assert lv.FE_NAME not in fe._FEATURES


def test_the_victim_set_costs_microseconds_once_built():
    """Review M5 (the part this file owns): 1920 lent experts -- built O(n), a cached call is a key compare (target <= 0.1 ms)."""
    import time

    lent = {(l, e): T4 for l in range(48) for e in range(40)}
    a = {"why": "room 1 MiB", "victims": {l: list(range(30)) for l in range(48)}, "standing": False, "t_victims": 1.0}
    ex = _ex(a, lent)
    t0 = time.perf_counter()
    ex.ahead_room_victims()
    first_ms = (time.perf_counter() - t0) * 1e3
    t0 = time.perf_counter()
    for _ in range(200):
        ex.ahead_room_victims()
    cached_ms = (time.perf_counter() - t0) * 1e3 / 200
    print(f"ahead_room_victims: first {first_ms:.2f} ms, cached {cached_ms * 1000:.1f} us (1920 lent, 1440 victims)")
    assert cached_ms < 0.1 and first_ms < 20.0
