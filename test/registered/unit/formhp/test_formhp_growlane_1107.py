# SPDX-License-Identifier: Apache-2.0
"""formhp-growlane-1107: a KV STAGE grow's victims go to free partner places over the lane before the CPU tier (Option A).

The grow waits (AHEAD_REFUSAL) while the room job moves its victims host -> partner; it ends the wait on an EVENT only. The partners' reserve
keeps the room's share free (review A2) and holds every place its VRAM allows above it. Every wait state has a following
event (the tests enumerate them)."""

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
from flliper.srt import formhp_v100_lane_effect as lfx
from flliper.srt import formhp_v100_room as vr
from flliper.srt.layers.moe import formhp_swap_cascade as sc

T4, T5 = TR.T4, TR.T5
TIER_HOST = 0


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    lv.reset_for_tests()
    vr.reset_for_tests()
    fe.reset_for_tests()
    fe._FEATURES.pop(lv.FE_NAME, None)
    for e in (lv.ENV, "FLLIPER_FORMHP_GROW_LANE", vr.SURPLUS_ENV):
        monkeypatch.delenv(e, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_DISCARD", "0")   # formhp-roomoom-1110: these tests pin the lane hold of a room grow (the bisect path); the discard is in test_formhp_roomoom_1110
    lfx.DOWN_GBPS.update(ewma=100.0, n=1)       # a fast measured lane: the price lets the hold through (the price tests set their own rate)
    lfx.E2E_GBPS.update(ewma=100.0, n=1)        # ... end to end (a stage hold needs this one)
    monkeypatch.setattr(KE, "convert_ms_per_victim", lambda: (1.0e6, "test"))   # converting is slow: the stage hold's own ceiling does not trip (the ceiling tests set theirs)
    yield
    lfx.DOWN_GBPS.update(ewma=None, n=0)
    lfx.E2E_GBPS.update(ewma=None, n=0)
    lv.reset_for_tests()
    vr.reset_for_tests()
    fe.reset_for_tests()
    fe._FEATURES.pop(lv.FE_NAME, None)


# ------------------------------------------------------------------------------------------------------- the reserve above the room peak
def _counts():
    return {2: [60, 60, 60], 3: [60, 60, 60]}


def test_surplus_gives_every_seat_what_its_vram_holds_and_keeps_the_room_share_apart():
    fits = {2: lambda r: r <= 40, 3: lambda r: r <= 25}
    room = {}
    sp, note = vr.reserve_plan(_counts(), fits, 30 * 3, 3, [2, 3], surplus=True, room_out=room)       # the room peak: 30/layer
    assert sp == {2: 40, 3: 25} and room == {2: 30, 3: 2}                                                 # x16 first takes the peak, x4 the ring minimum
    assert "room 30" in note and "vram<= 40" in note
    sp0, _ = vr.reserve_plan(_counts(), fits, 30 * 3, 3, [2, 3])                                          # no surplus: byte for byte as before
    assert sp0 == {2: 30, 3: 2}
    sp1, _ = vr.reserve_plan(_counts(), fits, 30 * 3, 3, [2, 3], surplus=False, room_out={})
    assert sp1 == sp0
    assert vr.surplus_on({}) is True and vr.surplus_on({vr.SURPLUS_ENV: "0"}) is False


def test_the_reserve_record_names_room_share_and_surplus(monkeypatch):
    from flliper.srt import formhp_plan, formhp_topology as topo, formhp_tier_cost as tc

    monkeypatch.setattr(tc, "plan_lend_peak_mib", lambda m, c, e=None: (64.0, 3, "peak 64 MiB of n=3 (test)"))
    monkeypatch.setattr(vr, "vram_fit", lambda asg, mib: (lambda r: r <= 40))
    cards = (topo.PeerCard(name="a"), topo.PeerCard(name="b"),
             topo.PeerCard(name="v1", kernel=topo.KERNEL_SM70_NVFP4_FP16, act_dtype="fp16", link_gbs=11.1, vram_mib=16160),
             topo.PeerCard(name="v2", kernel=topo.KERNEL_SM70_NVFP4_FP16, act_dtype="fp16", link_gbs=3.3, vram_mib=16160))
    t = TR._tables()
    spare, per, note = vr.boot_reserve(np.asarray(t.tier_of), cards, [2, 3], model_dir="/m", budgets_mib=(32000, 20000, 20000, 16160, 16160),
                                       layer_bytes=1 << 20)
    assert vr.RESERVE["surplus_per_layer"] > 0 and vr.RESERVE["room_per_layer"] > 0
    assert vr.RESERVE["per_layer"] == vr.RESERVE["room_per_layer"] + vr.RESERVE["surplus_per_layer"]
    assert "stage surplus" in note and "spare_per_layer per seat" in note
    monkeypatch.setenv(vr.SURPLUS_ENV, "0")
    vr.reset_for_tests()
    vr.boot_reserve(np.asarray(t.tier_of), cards, [2, 3], model_dir="/m", budgets_mib=(32000, 20000, 20000, 16160, 16160), layer_bytes=1 << 20)
    assert vr.RESERVE["surplus_per_layer"] == 0


# --------------------------------------------------------------------------------------------------------------- the elastic side (stub)
class Stub:
    ahead_room_victims = KE.HostKvElastic.ahead_room_victims
    _lane_caps = KE.HostKvElastic._lane_caps
    _lane_hold = KE.HostKvElastic._lane_hold
    _lane_stop = KE.HostKvElastic._lane_stop
    _lane_budget = KE.HostKvElastic._lane_budget
    _lane_rate_gbps = KE.HostKvElastic._lane_rate_gbps
    _lane_predict_ms = KE.HostKvElastic._lane_predict_ms
    _lane_hold_reason = staticmethod(KE.HostKvElastic._lane_hold_reason)

    def __init__(self, d, vic, k=10, k_pre=6):
        self.v100_room, self._ahead, self.gdn, self.tokens, self.k, self._k_pre = d, None, None, 100, k, k_pre
        self.counters, self._arv_cache, self.vic, self._t = {}, None, vic, 0.0
        self.room_ctx = (1024, 4096, 1024, 64)       # ChunkFit's price context: rows_fit == target, so a hold does not narrow the chunk
        self.mirror = types.SimpleNamespace(tier_of=d.executor.tables.tier_of)
        d.room_victims = self.ahead_room_victims
        d.room_held = lambda: False

    def clock(self):
        return self._t

    def k_for(self, tokens_to, g):
        return self._k_pre

    def _victims_for(self, k):
        t = self.v100_room.executor.tables
        return {l: [e for e in v if int(t.tier_of[l][e]) == TIER_HOST] for l, v in self.vic.items()}

    def heat(self):
        return self.v100_room.executor.heat

    def ahead_target(self, k, why="", *, urgent=False, stage=None, **kw):
        if self._ahead is None:
            self._ahead = {"k": k, "why": why, "victims": self._victims_for(k), "urgent": urgent, "urgent_until": self._t + 5.0,
                           "t_victims": self._t, "standing": False}
        else:
            self._ahead["urgent_until"] = self._t + 5.0
            self._ahead["victims"] = self._victims_for(k)

    def hold(self, ex):
        return ex._lane_hold(200)


def _stub(room_floor=1, vic=None, host_rows=4, spare=(2, 2)):
    d = TR._driver(host_rows=host_rows)
    d.add_spare_slots(T4, list(spare))
    d.room_tiers, d.v100_room = (T4, T5), True
    vr.RESERVE.update(room_per_layer=room_floor, room_by_tier={T4: room_floor})
    return d, Stub(d, vic if vic is not None else {0: [0, 1], 1: [0, 1]})


def _floor(n, tier=T4):
    vr.RESERVE.update(room_per_layer=n, room_by_tier={tier: n})


def test_lane_caps_are_per_layer_and_tier_above_the_ring_spares_and_the_room_share():
    d, ex = _stub(room_floor=1)
    _floor(1)
    assert ex._lane_caps(d) == {(0, T4): 1, (1, T4): 1}           # 2 free homes of tier 4 per layer - the room's 1 (tier 5 has none)
    assert ex._lane_caps(d, for_room=True) == {(0, T4): 2, (1, T4): 2}      # a ROOM grow may use the room's share
    _floor(5)
    assert ex._lane_caps(d) == {}
    _floor(0)
    d.settings.ring_slots = 1                                     # review M2: the ring keeps its landing spare of THIS (layer, tier)
    assert ex._lane_caps(d) == {(0, T4): 1, (1, T4): 1}
    d._ring_ewma = {(1, T4): 2.0}                                 # a pair whose commits fill its ring: the adaptive target (ceil(2)+1 = 3) is kept
    assert ex._lane_caps(d) == {(0, T4): 1}
    d.settings.ring_slots = 0
    d._ring_ewma = {}
    d.executor.v100_hold = {(1, T4): __import__("time").monotonic() + 60, (1, T5): __import__("time").monotonic() + 60}
    assert ex._lane_caps(d) == {(0, T4): 2}                       # layer 1 under a NACK hold
    d.room_tiers = ()
    d.v100_room = False                                           # formhp-opferkette-1110: no V100 room = no 3080 stage of the lend chain either
    assert ex._lane_caps(d) is None


def test_a_static_tier_has_no_places_for_a_lane_victim():
    """H1: a tier that became STATIC (seat switched off / no swap lane) stays in room_tiers -- its free homes are no place."""
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    d, ex = _stub(room_floor=0)
    _floor(0)
    assert ex._lane_caps(d) != {}
    real = sc.static_partner_tiers
    try:
        sc.static_partner_tiers = lambda obj: frozenset({T4})
        assert ex._lane_caps(d) == {}
    finally:
        sc.static_partner_tiers = real


def test_a_lane_wait_target_names_the_hottest_victims_up_to_the_caps_only():
    d, ex = _stub(room_floor=1, vic={0: [0, 1, 2], 1: [3]}, host_rows=6)
    _floor(1)
    d.executor.heat = np.arange(32, dtype=np.float64).reshape(2, 16)       # expert id = heat
    ex._ahead = {"why": "stage 9", "victims": {0: [0, 1, 2], 1: [3]}, "standing": False, "lane_wait": True, "urgent_until": 5.0}
    assert ex.ahead_room_victims() == {0: [2], 1: [3]}            # cap 1 per layer: the hottest of layer 0, layer 1's only one
    ex._t = 9.0                                                    # the ask's window is over: nothing is named any more
    ex._arv_cache = None
    assert ex.ahead_room_victims() == {}
    ex._t = 0.0
    ex._ahead["standing"] = True
    assert ex.ahead_room_victims() == {}                           # the standing target never
    ex._ahead.update(standing=False, lane_wait=False)
    assert ex.ahead_room_victims() == {}                           # a stage target that is not asked for: nothing (review A1)
    ex._ahead.update(why="room 1 MiB")
    assert ex.ahead_room_victims() == {0: [0, 1, 2], 1: [3]}       # a room: all, as before


# --------------------------------------------------------------------------------- the wait: every state has a following event
def test_the_grow_waits_while_a_job_is_in_flight_or_due_and_says_so():
    d, ex = _stub(room_floor=0)
    msg = ex.hold(ex)                                              # due: free homes, host victims, the flip on
    assert msg and msg.startswith(KE.AHEAD_REFUSAL) and "job due" in msg and ex._ahead["lane_wait"] is True
    d.job = types.SimpleNamespace(room="out")
    assert "job in flight" in ex.hold(ex)
    assert ex.counters["lane_waits"] == 2


def test_no_victim_place_hold_or_job_ends_the_wait_at_once_with_a_named_cpu_fallback():
    d, ex = _stub(room_floor=2)                                    # the room share takes all 2 free homes
    assert ex.hold(ex) is None and ex._lane_note[0] == "physics" and "full" in ex._lane_note[1]
    d, ex = _stub(room_floor=0)
    d.flip = None
    d._flip_on = lambda: False                                     # the cascade's flip is off: no job will ever be due
    assert ex.hold(ex) is None and ex._lane_note[0] == "gap" and "no room job is due" in ex._lane_note[1]
    assert ex._ahead is not None and "lane_wait" not in ex._ahead   # the mark is gone: nothing is named any more
    d, ex = _stub(room_floor=0)
    ex.v100_room = None                                            # no room job wired: no wait, no note (and _grow's 3-card form never gets here)
    assert ex.hold(ex) is None and getattr(ex, "_lane_note", None) is None


def test_a_due_job_that_is_never_launched_ends_after_lane_stall_plan_steps():
    d, ex = _stub(room_floor=0)
    d._plans_done = 10
    assert ex.hold(ex)                                             # due, plans0 = 10
    d._plans_done = 10 + KE.LANE_STALL_PLANS - 1
    assert ex.hold(ex)                                             # one plan step short
    d._plans_done = 10 + KE.LANE_STALL_PLANS
    assert ex.hold(ex) is None and ex._lane_note[0] == "gap" and "not launched" in ex._lane_note[1]
    assert ex._lane_stat["waits"] == 2 and ex._lane_stat["start"] > 0


def test_a_job_in_flight_never_counts_as_a_stall_and_its_commit_ends_the_wait():
    d, ex = _stub(room_floor=0)
    d._plans_done = 0
    d.job = types.SimpleNamespace(room="out")
    for i in range(50):                                            # plan steps pass while the job runs: no give-up
        d._plans_done = i
        assert ex.hold(ex)
    d.job = None                                                   # the COMMIT: the victims left the host (tier flip)
    t = d.executor.tables
    for l in (0, 1):
        for e in (0, 1):
            t.tier_of[l][e] = T4
    d.jobs_done = 1                                                # the COMMIT counts
    ex._arv_cache = None
    assert ex.hold(ex) is None and ex._lane_note[0] in ("none", "gap", "physics")
    assert ex._lane_stat["waits"] == 50


def test_every_state_of_the_wait_machine_has_a_following_event():
    """Exhaustive over (job in flight, job due, cascade plan steps since the first wait): a refusal is only returned when a job is in
    flight (its COMMIT / NACK / drop follows) or one is due and fewer than LANE_STALL_PLANS plan steps passed (the next plan step follows).
    Everything else runs the grow at once. A property over random sequences: the number of consecutive refusals is bounded."""
    for inflight in (False, True):
        for due in (False, True):
            for steps in range(0, KE.LANE_STALL_PLANS + 3):
                d, ex = _stub(room_floor=0)
                d._plans_done = 100
                ex.hold(ex)                                         # arms the wait state (plans0 = 100)
                d._plans_done = 100 + steps
                d.job = types.SimpleNamespace(room="out") if inflight else None
                d.room_job_state = (lambda _i=inflight, _d=due, _dd=d: sc.RoomJobState(_i, _d, _dd._plans_done, 1 if _i else -1, 0, 0.0))   # the public view
                out = ex.hold(ex)
                waits = out is not None
                expect = inflight or (due and steps < KE.LANE_STALL_PLANS)
                assert waits == expect, (inflight, due, steps)
    rng = np.random.default_rng(7)
    for trial in range(40):                                         # random driver behaviour: always ends
        d, ex = _stub(room_floor=0)
        d._plans_done = 0
        n_refused = 0
        inflight_for = int(rng.integers(0, 5))
        for step in range(200):
            d._plans_done += int(rng.integers(0, 2))
            if inflight_for > 0:
                d.job, inflight_for = types.SimpleNamespace(room="out"), inflight_for - 1
            else:
                d.job = None
            if step == 20:                                          # a job finally moves everything
                t = d.executor.tables
                for l in (0, 1):
                    for e in (0, 1):
                        t.tier_of[l][e] = T4
                ex._arv_cache = None
            if ex.hold(ex) is None:
                break
            n_refused += 1
        assert n_refused < 200                                          # the wait ended (a refusal count below the loop bound)


def test_a_second_ask_after_a_long_pause_is_a_new_wait():
    d, ex = _stub(room_floor=0)
    d._plans_done = 0
    assert ex.hold(ex)
    d._plans_done = 50
    ex._t = 60.0                                                    # the earlier ask is long gone
    assert ex.hold(ex)                                              # NOT given up at once on the stale plan counter


def test_grow_calls_the_wait_only_for_a_stage_grow_and_before_any_other_check_of_the_victims():
    src = open(KE.__file__).read()
    g = src[src.index("    def _grow(self, tokens_to: int"):]
    g = g[:g.index("        job = self._ahead_job")]
    assert 'why in ("stage", "room", "seat-hold")' in g and "grow_lane_on()" in g and "self._lane_hold(tokens_to, why)" in g and "raise ElasticRefused(held)" in g
    assert "stage-running" not in g                                 # a running request's grow is never held
    run = src[src.index('why="stage-running"') - 200:src.index('why="stage-running"') + 100]
    assert "ex.grow(must" in run


def test_the_lane_off_switch_and_three_card_form_are_untouched(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_GROW_LANE", "0")
    assert KE.grow_lane_on() is False
    monkeypatch.delenv("FLLIPER_FORMHP_GROW_LANE")
    assert KE.grow_lane_on() is True
    ex = KE.HostKvElastic.__new__(KE.HostKvElastic)
    ex._ahead = {"why": "stage 3", "victims": {0: [1]}, "standing": False, "lane_wait": True, "urgent_until": 1e18}
    ex.clock = lambda: 0.0
    ex.v100_room = None                                              # the 3-card form has no room job: _grow never reaches _lane_hold
    src = open(KE.__file__).read()
    assert "if getattr(drv, \"v100_room\", False):" in src


# ------------------------------------------------------------------------------------------------------ FORMHP-LEND-VICTIMS: the source
def test_the_line_names_the_source_and_the_wait(caplog):
    lv.set_topology((4, 5), (4, 5), room=True)
    with caplog.at_level(logging.INFO, logger=lv.logger.name):
        l1 = lv.note_grow(0, "stage 99", places_left=9, out_moves=12, room_target=True,
                          lane_stat={"waits": 3, "wait_ms": 412.0, "start": 12, "moved": 12})
    assert "source=grow-wait waits=3 wait_ms=412 wait_victims=12 room_refusals_total=0 kind=- reason=-" in l1 and "partner=12" in l1
    l2 = lv.note_grow(5, "stage 99", places_left=0, out_moves=12, room_target=True,
                      lane_stat=None, lane_note=("physics", "partner places above the room's share are full"))
    assert "source=cpu" in l2 and "kind=physics reason=partner places above the room's share are full" in l2
    l3 = lv.note_grow(0, "room 4096 MiB", places_left=3, out_moves=20)
    assert "source=room" in l3
    l4 = lv.note_grow(7, "stage 5", places_left=2, out_moves=20, lane_note=("gap", "a room job was due but not launched in 2 cascade plan steps"))
    assert "kind=gap reason=a room job was due but not launched" in l4
    with fe._LOCK:
        fe._merge_locked()
    v, why, extra = lv._verdict(fe._FEATURES[lv.FE_NAME], 60.0)
    assert "by_source=grow-wait:12,room:8,cpu:12" in extra


def test_the_ladder_is_documented_as_not_using_free_homes():
    """Point 3 of the decision: ``ladder_pairs`` pairs a host victim with a COLDER partner expert (a swap); it never takes an empty home, so a
    free partner place is not found by the ladder -- the lane wait is not a duplicate of it."""
    from flliper.srt.formhp_kv_elastic import ladder_pairs

    tier_row = np.asarray([0, 0, 0, 4, 4, 4])                          # 3 host experts, 3 on tier 4; the layer's free homes are in no row
    heat = np.asarray([9.0, 8.0, 1.0, 5.0, 6.0, 7.0])
    pairs = ladder_pairs(heat, tier_row, [0, 1, 2], min_gap=1.0, peer_tiers=(4,))
    assert all(int(w) in (3, 4, 5) for _v, w, _t in pairs)             # every pair has a partner EXPERT (w): a swap, never an empty place
    assert "never uses a FREE home" in lv.source_of.__doc__


# ======================================================================================= review of 66c7cd29b (RED): liveness, effect, caps
def _retries(d, ex, n=500, step=0.05, act=None):
    """The admission retries every tick; returns the number of refusals before the grow ran (n = it never ran)."""
    refused = 0
    for i in range(n):
        ex._t += step
        if act is not None:
            act(i)
        if ex.hold(ex) is None:
            break
        refused += 1
    return refused


def test_h1_a_disabled_cascade_ends_the_wait_at_once_even_with_a_job_left_set():
    d, ex = _stub(room_floor=0)
    d.job = types.SimpleNamespace(room="out")       # _disable() does not clear self.job
    d.disabled = "RuntimeError: boom"
    assert ex.hold(ex) is None and ex._lane_note[0] == "config" and "disabled" in ex._lane_note[1]
    d2, ex2 = _stub(room_floor=0)
    d2._plans_done = 7                              # frozen plans, no job
    d2.disabled = "RuntimeError: boom"
    assert _retries(d2, ex2) == 0


def test_h1_a_launch_then_drop_cycle_ends_after_lane_stall_jobs_and_never_resets_the_plan_counter():
    d, ex = _stub(room_floor=0)
    d._plans_done = 0

    def act(i):
        if i % 2 == 0:
            d.job = types.SimpleNamespace(room="out")       # the plan launched it ...
            d._plans_done += 1
        else:
            d.job = None                                    # ... dropped before any commit (yield_to_kv / lane error / seat off)

    n = _retries(d, ex, n=600, act=act)
    assert n < 10 and ex._lane_note[0] == "gap" and ("ended without a commit" in ex._lane_note[1] or "not launched" in ex._lane_note[1])
    assert KE.LANE_STALL_JOBS >= 1


def test_h1_a_commit_is_progress_and_resets_the_stall_counters():
    d, ex = _stub(room_floor=0)
    d._plans_done = 0
    d.jobs_done = 0
    for k in range(4):                                      # four room jobs, each commits (out_jobs grows): never given up although each is gone after
        d.job = types.SimpleNamespace(room="out", id=100 + k)
        vr.STATS["out_launched"] += 1
        assert ex.hold(ex)
        d.job = None
        d.jobs_done += 1                                    # the COMMIT
        vr.STATS["out_jobs"] += 1
        d._plans_done += 3                                  # more plan steps than LANE_STALL_PLANS since the first look: progress resets them
        ex._t += 0.05
        assert ex.hold(ex), k
    assert ex._lane_wait["committed_seen"] == 4


def test_h1_the_reviewers_scenarios_all_end():
    d, ex = _stub(room_floor=0)
    d.job = types.SimpleNamespace(room="out")
    d.disabled = "RuntimeError: boom"
    assert _retries(d, ex) == 0
    d, ex = _stub(room_floor=0)
    d._plans_done = 7
    d.job = None
    d.disabled = "x"
    assert _retries(d, ex) == 0


# ---------------------------------------------------------------------------------- M1: a chunk ROOM grow, the wait budget, the narrow chunk
def test_m1_a_room_grow_is_held_like_a_stage_grow_and_may_use_the_room_share():
    d, ex = _stub(room_floor=2)                                    # the room share takes all the free homes: a STAGE grow finds none ...
    _floor(2)
    assert ex._lane_hold(200, "stage") is None and ex._lane_note[0] == "physics"
    d, ex = _stub(room_floor=2)
    _floor(2)
    msg = ex._lane_hold(200, "room")                               # ... a ROOM grow may use them
    assert msg and msg.startswith(KE.AHEAD_REFUSAL) and KE.LANE_REFUSAL_MARK in msg and "room victim(s)" in msg
    assert ex._ahead["lane_wait"] is True and ex._ahead["lane_room"] is True


def test_m1_room_grow_keeps_a_standing_room_targets_own_victim_set(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_LEND_NOCPU", "0")  # formhp-lendnocpu-1108: the old priced / once-per-lend room hold (Notaus); the rule is in test_formhp_lendnocpu_1108
    d, ex = _stub(room_floor=0)
    ex._ahead = {"k": 6, "why": "room 900 MiB", "victims": {0: [0, 1], 1: [0, 1]}, "urgent": True, "urgent_until": 5.0, "t_victims": 0.0, "standing": False}
    assert ex._lane_hold(200, "room") is None                      # a pending / standing room target is NEVER refused (the prefill never waits)
    assert "lane_wait" not in ex._ahead and getattr(ex, "_lane_note", None) is None   # and keeps its full, uncapped set


def test_m1_the_room_grow_refusal_is_re_raised_not_turned_into_a_partial_grow_on_cpu_copies():
    src = open(KE.__file__).read()
    rg = src[src.index("    def _room_grow("):src.index("    def _room_wait_grow(")]
    assert "LANE_REFUSAL_MARK in str(exc)" in rg and rg.index("LANE_REFUSAL_MARK") < rg.index("self._ready_k(k_full")


def test_m1_the_wait_budget_bounds_the_victims_by_lane_rate(monkeypatch):
    d, ex = _stub(room_floor=0)
    d.executor.peer_link_gbs = {T4: 6.0}
    caps = {(0, T4): 5, (1, T4): 5}
    monkeypatch.setenv("FLLIPER_FORMHP_GROW_LANE_WAIT_MS", "300")
    from flliper.srt.formhp_plan import expert_layer_bytes

    n = ex._lane_budget(d, caps)
    assert n == max(1, int(0.3 * 6.0e9 / expert_layer_bytes()))      # 300 ms x 6 GB/s / one expert-layer
    monkeypatch.setenv("FLLIPER_FORMHP_GROW_LANE_WAIT_MS", "0")
    assert ex._lane_budget(d, caps) is None                        # 0 = unbounded
    d.executor.peer_link_gbs = {T4: 0.0001}
    monkeypatch.setenv("FLLIPER_FORMHP_GROW_LANE_WAIT_MS", "1")
    assert ex._lane_budget(d, caps) == 1
    ex._ahead = {"why": "stage 9", "victims": {0: [0, 1, 2], 1: [3]}, "standing": False, "lane_wait": True, "urgent_until": 5.0}
    d.executor.heat = np.arange(32, dtype=np.float64).reshape(2, 16)
    _floor(0)
    assert sum(len(v) for v in ex.ahead_room_victims().values()) == 1     # only as many as the budget carries; the rest goes to the CPU


# ------------------------------------------------------------------------------------- M2: the caps reach room_moves per (layer, tier)
def test_m2_room_moves_cut_the_free_homes_to_the_caps_per_layer_and_tier():
    t = TR._tables()
    tier_of, slot_of = np.asarray(t.tier_of), np.asarray(t.slot_of)
    spares = lambda l, tt: [10, 11, 12] if tt == T4 else []             # three free homes of tier 4 in every layer
    victims = {0: [0, 1, 2], 1: [0, 1]}
    base = vr.room_moves(tier_of, slot_of, victims, None, (T4, T5), spares, {T4: 99, T5: 99})
    assert len(base) == 5
    cut = vr.room_moves(tier_of, slot_of, victims, None, (T4, T5), spares, {T4: 99, T5: 99}, caps_by_layer_tier={(0, T4): 1, (1, T4): 0})
    assert [(m[0], m[4]) for m in cut] == [(0, T4)]                    # layer 0 tier 4: one place; layer 1: none
    assert not hasattr(vr, "LANE_CAPS")                                # no module state any more


def test_m2_the_victim_set_carries_its_caps_and_a_room_set_carries_none():
    d, ex = _stub(room_floor=1)
    _floor(1)
    ex._ahead = {"why": "stage 9", "victims": {0: [0, 1, 2]}, "standing": False, "lane_wait": True, "urgent_until": 5.0}
    d.executor.heat = np.arange(32, dtype=np.float64).reshape(2, 16)
    got = ex.ahead_room_victims()
    assert isinstance(got, vr.VictimSet) and got.caps == {(0, T4): 1, (1, T4): 1} and dict(got) == {0: [2]}
    assert ex.ahead_room_victims() is got                              # cached with its caps
    ex._ahead.update(lane_wait=False, why="room 1 MiB")
    ex._arv_cache = None
    room = ex.ahead_room_victims()
    assert isinstance(room, vr.VictimSet) and room.caps is None
    ex._ahead = None
    assert isinstance(ex.ahead_room_victims(), vr.VictimSet) and ex.ahead_room_victims().caps is None


# --------------------------------------------------------------------------------------------------------------- L1: cost of a wait
def test_l1_a_retry_inside_one_commit_generation_walks_no_victims_and_sorts_no_heat():
    import time

    d, ex = _stub(room_floor=0, vic={l: list(range(0, 12)) for l in range(2)}, host_rows=12)
    calls = {"victims": 0, "target": 0}
    real_v, real_t = ex._victims_for, ex.ahead_target
    ex._victims_for = lambda k: (calls.__setitem__("victims", calls["victims"] + 1), real_v(k))[1]
    ex.ahead_target = lambda *a, **k: (calls.__setitem__("target", calls["target"] + 1), real_t(*a, **k))[1]
    assert ex.hold(ex)
    first = dict(calls)
    t0 = time.perf_counter()
    for i in range(200):
        ex._t += 0.01
        assert ex.hold(ex)
    per_us = (time.perf_counter() - t0) / 200 * 1e6
    print(f"lane retry: {per_us:.0f} us per retry (stub)")
    assert calls == first                                               # no victim walk, no second target pick on a retry of the same generation
    assert per_us < 300


# ------------------------------------------------------------------------- L3 / M3 / M4: honest line, waits and wait_ms per grow
def test_l3_the_design_text_is_honest_about_which_grows_it_covers():
    t = {"external": (4,), "lane": (4,), "static": (), "room": True, "off": ""}
    k, txt = lv.reason(5, t, why="stage 9", room_target=False)
    assert k == "design" and all(w in txt for w in ("standing room", "stage-running", "stage-kvstream-top", "room-partial", "GROW_LANE=0"))


def test_l3_partner_is_this_grows_moves_the_rest_is_other_moves():
    lv.set_topology((4,), (4,), room=True)
    line = lv.note_grow(0, "stage 9", places_left=3, out_moves=30, room_target=True, lane_stat={"waits": 2, "wait_ms": 100.0, "start": 7, "moved": 7})
    assert "partner=7" in line and "other_moves=23" in line and "victims=7" in line


def test_m3_waits_and_wait_ms_are_in_the_effect_as_p50_p90():
    lv.set_topology((4,), (4,), room=True)
    for i, (w, ms) in enumerate(((1, 10.0), (3, 200.0), (2, 400.0), (5, 900.0))):
        lv.note_grow(0, "stage 9", places_left=3, out_moves=10 * (i + 1), room_target=True,
                     lane_stat={"waits": w, "wait_ms": ms, "start": 10, "moved": 10})
    with fe._LOCK:
        fe._merge_locked()
    v, why, extra = lv._verdict(fe._FEATURES[lv.FE_NAME], 60.0)
    for k in ("wait_ms_p50=", "wait_ms_p90=", "wait_ms_max=900", "waits_p50=", "waits_p90="):
        assert k in extra


# ------------------------------------------------------------------------------------- the reserve: margin after the surplus (ON line)
def test_the_reserve_note_names_the_margin_after_the_surplus_and_the_vram_source(monkeypatch):
    from flliper.srt import formhp_tier_cost as tc
    from flliper.srt import formhp_topology as topo

    monkeypatch.setattr(tc, "plan_lend_peak_mib", lambda m, c, e=None: (64.0, 3, "peak 64 MiB of n=3 (test)"))
    cards = (topo.PeerCard(name="a"), topo.PeerCard(name="b"),
             topo.PeerCard(name="v1", kernel=topo.KERNEL_SM70_NVFP4_FP16, act_dtype="fp16", link_gbs=11.1, vram_mib=16160),
             topo.PeerCard(name="v2", kernel=topo.KERNEL_SM70_NVFP4_FP16, act_dtype="fp16", link_gbs=3.3, vram_mib=16160))
    t = TR._tables()
    spare, per, note = vr.boot_reserve(np.asarray(t.tier_of), cards, [2, 3], model_dir="/m", budgets_mib=(32000, 20000, 20000, 16160, 16160),
                                       layer_bytes=1 << 20)
    assert vr.RESERVE["margin_mib"] and all(m >= 1000 for m in vr.RESERVE["margin_mib"].values())      # the 1-GB corridor stays
    assert "V100 margin after the surplus" in note and "CUDA context" in note and "NOT read from the card" in note
    assert vr.RESERVE["room_by_tier"] and sum(vr.RESERVE["room_by_tier"].values()) == vr.RESERVE["room_per_layer"]


def test_h1_jobs_that_vanish_without_a_commit_end_the_wait_even_when_the_plan_counter_is_frozen():
    d, ex = _stub(room_floor=0)
    d._plans_done = 5                                       # frozen: only the jobs' own disappearance is an event here

    def act(i):
        d.job = types.SimpleNamespace(room="out", id=500 + i) if i % 2 == 0 else None

    n = _retries(d, ex, n=600, act=act)
    assert n <= 2 * KE.LANE_STALL_JOBS + 1 and "ended without a commit" in ex._lane_note[1]


# ======================================================================================= re-review of 527b9bb76 (RED): A, B, M1, caps
def test_a_a_drop_and_relaunch_between_two_kv_ticks_is_counted_by_the_launch_counter():
    """RUN mode: many cascade boundaries between two kv ticks -- a NEW job is launched (counter + id) and dropped, never committed."""
    d, ex = _stub(room_floor=0)
    d._plans_done = 0

    def act(i):
        vr.STATS["out_launched"] += 2                       # two launches (and drops) the kv tick never saw
        d.job = types.SimpleNamespace(room="out", id=1000 + i)
        d._plans_done += 2

    assert _retries(d, ex, n=600, act=act) <= 2
    assert "ended without a commit" in ex._lane_note[1]


def test_a_distinct_job_ids_count_even_without_the_launch_counter():
    d, ex = _stub(room_floor=0)
    d._plans_done = 0

    def act(i):
        d.job = types.SimpleNamespace(room="out", id=1000 + i)      # a NEW job object (new id) each tick, never committed
        d._plans_done += 2

    assert _retries(d, ex, n=600, act=act) <= 3


def test_b_foreign_commits_are_no_progress_when_a_room_job_is_due_but_never_launched():
    d, ex = _stub(room_floor=0)
    d._plans_done = 0
    d.jobs_done = 0
    d._room_due = lambda: True                              # due, but _plan_room_v100 yields no moves (pins, caps, mailbox 0)

    def act(i):
        d.job = None
        d._plans_done += 1
        d.jobs_done += 1                                    # a pair / ladder job committed

    assert _retries(d, ex, n=600, act=act) <= KE.LANE_STALL_PLANS + 1
    assert "not launched" in ex._lane_note[1]


def test_a_a_room_commit_resets_and_is_the_only_progress():
    d, ex = _stub(room_floor=0)
    d._plans_done = 0
    d._room_due = lambda: True
    for k in range(6):
        vr.STATS["out_launched"] += 1
        d.job = types.SimpleNamespace(room="out", id=k)
        assert ex.hold(ex)
        d.job = None
        vr.STATS["out_jobs"] += 1                           # each room job commits
        d._plans_done += 5
        ex._t += 0.05
        assert ex.hold(ex), k


def test_a_a_job_without_staging_progress_ends_after_lane_job_ticks_and_a_dead_cascade_after_idle_retries():
    d, ex = _stub(room_floor=0)
    d.ticks = 0
    d.job = types.SimpleNamespace(room="out", id=1, staged=[1], stage_down_ms=1.0, stage_up_ms=0.0)

    def act(i):
        d.ticks += 64                                       # the cascade ticks, the job's staging never moves

    n = _retries(d, ex, n=600, act=act)
    assert KE.LANE_JOB_TICKS // 64 - 2 <= n <= KE.LANE_JOB_TICKS // 64 + 2 and "no staging progress" in ex._lane_note[1]
    d, ex = _stub(room_floor=0)
    d.ticks = 7
    d.job = types.SimpleNamespace(room="out", id=1, staged=[1], stage_down_ms=1.0, stage_up_ms=0.0)
    n = _retries(d, ex, n=2000)                             # nothing moves at all
    assert KE.LANE_IDLE_RETRIES - 2 <= n <= KE.LANE_IDLE_RETRIES + 2 and "did not tick" in ex._lane_note[1]
    d, ex = _stub(room_floor=0)
    d.ticks = 0
    d.job = types.SimpleNamespace(room="out", id=1, staged=[], stage_down_ms=0.0, stage_up_ms=0.0)

    def moving(i):
        d.ticks += 1
        d.job.staged.append(i)                              # staging units arrive: progress, never a stall

    assert _retries(d, ex, n=3000, act=moving) == 3000


def test_m1_a_room_grow_is_refused_at_most_once_per_lend(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_LEND_NOCPU", "0")  # formhp-lendnocpu-1108: the old priced / once-per-lend room hold (Notaus); the rule is in test_formhp_lendnocpu_1108
    d, ex = _stub(room_floor=0)
    assert ex._lane_hold(200, "room")                       # the first room grow of the lend is refused ...
    assert ex.__dict__["_lane_room_refused"] is True
    assert ex._lane_hold(200, "room") is None               # ... the next chunk decision grows (partial + the rest over the CPU)
    assert ex._lane_note[0] == "gap" and "refused once" in ex._lane_note[1]
    assert ex._ahead.get("lane_wait") is True               # the room job keeps moving its victims beside the grow
    assert ex._lane_hold(200, "room") is None
    ex._lane_room_refused = False                           # cleared by ChunkFit.room via note_lane_pass at a NEW batch / the end of the prefill
    assert ex._lane_hold(200, "room")
    src = open(KE.__file__).read()
    st = src[src.index("    def set_transient("):][:2500]
    assert "_lane_room_refused" not in st                   # no longer re-armed per lend: boot 230v7b re-armed it per chunk


def test_m1_a_stage_grow_is_not_limited_to_one_refusal():
    d, ex = _stub(room_floor=0)
    d._plans_done = 0
    for i in range(10):
        d.job = types.SimpleNamespace(room="out", id=1)
        assert ex._lane_hold(200, "stage")


def test_the_explicit_spare_slots_note_names_the_zero_stage_cap(monkeypatch):
    from flliper.srt import formhp_tier_cost as tc
    from flliper.srt import formhp_topology as topo

    monkeypatch.setattr(tc, "plan_lend_peak_mib", lambda m, c, e=None: (64.0, 3, "peak"))
    monkeypatch.setenv(vr.SPARE_ENV, "4")
    cards = (topo.PeerCard(name="a"), topo.PeerCard(name="b"),
             topo.PeerCard(name="v1", kernel=topo.KERNEL_SM70_NVFP4_FP16, act_dtype="fp16", link_gbs=11.1, vram_mib=16160))
    t = TR._tables()
    spare, per, note = vr.boot_reserve(np.asarray(t.tier_of), cards, [2], model_dir="/m", budgets_mib=(1, 1, 1, 1), layer_bytes=1 << 20)
    assert "FLLIPER_FORMHP_V100_SPARE_SLOTS is set" in note and "STAGE cap is 0" in note
    d, ex = _stub(room_floor=0)
    vr.RESERVE.update(room_per_layer=4, room_by_tier={T4: 4})
    d.add_spare_slots(T4, [2, 2])
    assert ex._lane_caps(d) == {}                           # spare = room share: nothing above it


def test_a_due_job_with_a_ticking_but_never_planning_cascade_ends_after_lane_job_ticks():
    """Reviewer's held_ticking_noplan: due, no job, the cascade ticks every round but never plans (hold set every tick / control not acked / audit busy)."""
    d, ex = _stub(room_floor=0)
    d._plans_done = 0
    d.ticks = 0
    d._room_due = lambda: True
    d.hold = True                                       # the KV hold, set every tick
    d._audit_busy = True

    def act(i):
        d.job = None
        d.ticks += 3

    n = _retries(d, ex, n=6000, act=act)
    assert KE.LANE_JOB_TICKS // 3 - 2 <= n <= KE.LANE_JOB_TICKS // 3 + 2 and "without a plan step, launch or commit" in ex._lane_note[1]
    assert "held for a KV-elastic grow" in ex._lane_note[1] and "audit busy" in ex._lane_note[1]       # the reason, when readable


def test_plan_steps_launches_or_commits_keep_the_no_job_bound_from_firing():
    d, ex = _stub(room_floor=0)
    d._plans_done = 0
    d.ticks = 0
    d._room_due = lambda: True

    def act(i):
        d.ticks += 3
        if i % 50 == 0:
            d._plans_done += 1                          # one plan step per 50 retries: movement (the plan-step bound counts these separately)
        d.job = None

    n = _retries(d, ex, n=400, act=act)
    assert n < 400 and "not launched" in ex._lane_note[1]          # ended by the plan-step bound, not by silence


def test_the_tick_bound_is_small_enough_for_the_decode():
    """4096 ticks were 1.5-5 minutes of held admission at 20-70 ms per decode round; 256 is 5-18 s and still far above a staging unit (~1.4 ms)."""
    assert KE.LANE_JOB_TICKS == 256 and KE.LANE_IDLE_RETRIES == 256
    assert KE.LANE_JOB_TICKS * 0.07 < 20.0 and KE.LANE_JOB_TICKS * 0.02 > 4.0


# ======================================================================= formhp-growlane-api-1107: the cascade's public interface (f9551b1f1)
def test_api_lane_caps_come_from_the_public_functions_not_from_private_fields():
    src = open(KE.__file__).read()
    lc = src[src.index("    def _lane_caps("):src.index("    def _lane_budget(")]
    lc = lc[lc.index('        from flliper.srt import formhp_v100_room as _vr'):]       # the code, not the docstring
    assert "partner_free_homes_by_layer" in lc and "room_tiers_live" in lc and "_spare_counts" not in lc and "static_partner_tiers" not in lc
    lh = src[src.index("    def _lane_hold(self, tokens_to"):src.index("    # -- formhp-roomchg-1105 Hebel 4")]
    assert "room_job_state()" in lh and "_room_due" not in lh and "_plans_done" not in lh


def test_api_out_launched_comes_only_from_launch_moves_not_from_cells_of():
    d = TR._driver(host_rows=4)
    d.add_spare_slots(T4, [2, 2])
    t = d.executor.tables
    moves = [(0, 0, 0, int(np.asarray(t.slot_of)[0][0]), T4, 2)]
    before = vr.STATS["out_launched"]
    vr.cells_of(moves)
    assert vr.STATS["out_launched"] == before                      # cells_of counts nothing (no double count)
    src = open(os.path.join(os.path.dirname(KE.__file__), "layers", "moe", "formhp_swap_cascade.py")).read()
    body = src[src.index("    def _launch_moves("):]
    body = body[:body.index("\n    def ", 1)]
    assert src.count('_vr.STATS["out_launched"] += 1') == 1 and 'if kind == "out":' in body and '_vr.STATS["out_launched"] += 1' in body


def test_api_every_layer_with_named_victims_has_a_caps_cell_so_missing_cell_means_no_move_is_safe():
    d, ex = _stub(room_floor=0, vic={0: [0, 1, 2], 1: [3, 4]}, host_rows=6)
    _floor(0)
    d.executor.heat = np.arange(32, dtype=np.float64).reshape(2, 16)
    ex._ahead = {"why": "stage 9", "victims": {0: [0, 1, 2], 1: [3, 4]}, "standing": False, "lane_wait": True, "urgent_until": 5.0}
    got = ex.ahead_room_victims()
    assert got and got.caps
    t = d.executor.tables
    for l, vs in got.items():
        host = [e for e in vs if int(np.asarray(t.tier_of)[l][e]) == TIER_HOST]
        assert (not host) or any(cl == l for (cl, _tt) in got.caps), (l, got.caps)       # every layer with a host victim has at least one cell
    # the cascade's rule: a (layer, tier) cell that is missing takes no move -- room_moves with these caps places only into cells that exist
    tier_of, slot_of = np.asarray(t.tier_of), np.asarray(t.slot_of)
    spares = lambda l, tt: [10, 11, 12] if tt in (T4, T5) else []
    moves = vr.room_moves(tier_of, slot_of, dict(got), None, (T4, T5), spares, {T4: 99, T5: 99}, caps_by_layer_tier=dict(got.caps))
    assert moves and all((m[0], m[4]) in got.caps for m in moves)
    n_host = sum(1 for l, vs in got.items() for e in vs if int(tier_of[l][e]) == TIER_HOST)
    assert len(moves) <= sum(got.caps.values()) and len(moves) == n_host                                        # every named host victim finds its cell


# ======================================================================= formhp-growlane-api2-1107: RoomJobState by NAME, the ring's landing places
def test_api2_a_fake_driver_with_a_real_roomjobstate_runs_the_lane_hold():
    """The 6-field NamedTuple of the cascade API (b0f99b029): the grow path reads it by NAME -- a positional 3-unpack raised ValueError."""
    d, ex = _stub(room_floor=0)
    calls = []

    def state():
        calls.append(1)
        return sc.RoomJobState(True, False, 7, 41, 3, 12.5)           # in flight, job 41, 3 blocks staged, 12.5 ms

    d.room_job_state = state
    assert ex.hold(ex) and calls                                       # waits (a job in flight), no ValueError
    assert 41 in ex._lane_wait["seen"]
    d.room_job_state = lambda: sc.RoomJobState(True, False, 7, 41, 4, 15.0)   # the staging moved: progress, not a stall
    for _ in range(5):
        assert ex.hold(ex)
    assert ex._lane_wait["prog_sig"][2:] == (4, 15.0)
    d.room_job_state = lambda: sc.RoomJobState(False, False, 8, -1, 0, 0.0)  # the job is gone without a commit, none due
    assert ex.hold(ex) is None and ex._lane_note[0] == "gap"


def test_api2_no_private_cascade_attribute_is_read_by_the_grow_code():
    src = open(KE.__file__).read()
    lane = src[src.index("    def _lane_caps("):src.index("    # -- formhp-roomchg-1105 Hebel 4")]
    code = "\n".join(l for l in lane.splitlines() if not l.strip().startswith(("#", '"""')) and "``" not in l)
    for private in ("_ring_ewma", "_ring_target", "_ring_adapt_on", "drv.job", 'getattr(drv, "job"', "_room_due(", "_plans_done", "_spare_counts",
                    "static_partner_tiers"):
        assert private not in code, private
    assert "rjs.inflight" in code and "rjs.job_id" in code and "rjs.staged" in code and "rjs.staging_ms" in code
    assert "room_job_state()[" not in code and "= drv.room_job_state()\n        inflight, due_api, plans =" not in code


def test_api2_the_ring_landing_places_carry_the_spare_calculation():
    """ring_landing_slots_by_layer() = the ring's target per (layer, tier) (seed floor, adaptive above); the caps take only what is above the seed off."""
    d, ex = _stub(room_floor=0)
    _floor(0)
    d.settings.ring_slots = 2
    base = d.ring_landing_slots_by_layer()
    assert base[(0, T4)] == 2 and base[(1, T4)] == 2 and (0, TIER_HOST) in base          # the seed everywhere before any commit landed
    c0 = ex._lane_caps(d)
    d._ring_ewma = {(0, T4): 3.0}                                     # commits fill (layer 0, tier 4)'s ring: target max(2, ceil(3)+1) = 4
    land = d.ring_landing_slots_by_layer()
    assert land[(0, T4)] == 4 and land[(1, T4)] == 2
    c1 = ex._lane_caps(d)
    assert c1.get((0, T4), 0) == max(0, c0.get((0, T4), 0) - 2) and c1.get((1, T4)) == c0.get((1, T4))   # 2 extra landing spares come off layer 0 only
    d.settings.ring_slots = 0
    assert d.ring_landing_slots_by_layer() == {}                       # ring off: nothing is kept, nothing comes off


# ======================================================================= formhp-growlane-price-1107: the prefill never waits for the lane
from flliper.srt import formhp_chunk_fit as CF


def test_price_a_room_grow_that_would_narrow_the_chunk_is_not_held(monkeypatch):
    """Boot 230v7b: a 384-row room asked, 64 rows fit: holding for the lane ran 64-row chunks. With a slow lane (0.5 GB/s) the hold is priced out."""
    monkeypatch.setenv("FLLIPER_FORMHP_LEND_NOCPU", "0")  # formhp-lendnocpu-1108: the old priced / once-per-lend room hold (Notaus); the rule is in test_formhp_lendnocpu_1108
    lfx.DOWN_GBPS.update(ewma=0.5, n=3)
    d, ex = _stub(room_floor=0)
    ex.room_ctx = (64, 384, 384, 64)                        # rows_fit 64, remaining 384, target 384
    assert ex._lane_hold(200, "room") is None
    kind, text = ex._lane_note
    assert kind == "price" and text.startswith("no hold:") and "the grow runs now over the CPU tier" in text and "rows_fit 64 < min(target 384" in text
    assert ex.counters.get("lane_waits", 0) == 0 and "_lane_wait" not in ex.__dict__
    assert ex._ahead is None or "lane_wait" not in ex._ahead   # nothing is named: the victims are demoted by the grow right now


def test_price_a_fast_lane_with_a_small_victim_set_may_hold_when_the_chunk_stays_as_wide():
    lfx.DOWN_GBPS.update(ewma=50.0, n=3)
    d, ex = _stub(room_floor=0)
    ex.room_ctx = (384, 384, 384, 64)                       # the width that fits IS the target: holding narrows nothing
    msg = ex._lane_hold(200, "room")
    assert msg and msg.startswith(KE.AHEAD_REFUSAL)
    ok, why = CF.lane_hold_price(40.0, 384, 384, 384, 64, line=(300.0, 0.5))
    assert ok and why.startswith("hold:") and "extra 0 ms" in why


def test_price_the_arithmetic_narrow_against_wide():
    narrow, why = CF.lane_hold_price(4000.0, 64, 384, 384, 64, line=(300.0, 0.5))
    assert narrow is False and "no hold" in why and "at once" in why                 # 4 s of lane = 6 narrow chunks vs one wide
    assert CF.lane_hold_price(10.0, 64, 384, 384, 64, line=(300.0, 0.5))[0] is False   # even a 10 ms lane: one narrow chunk, then the rest wide, costs one more fixed a
    assert CF.lane_hold_price(10.0, 384, 384, 384, 64, line=(300.0, 0.5))[0] is True


def test_price_a_room_grow_without_a_chunk_price_is_never_held(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_LEND_NOCPU", "0")  # formhp-lendnocpu-1108: the old priced / once-per-lend room hold (Notaus); the rule is in test_formhp_lendnocpu_1108
    d, ex = _stub(room_floor=0)
    ex.room_ctx = None
    assert ex._lane_hold(200, "room") is None and ex._lane_note[0] == "price" and "never waits" in ex._lane_note[1]


def test_price_a_stage_grow_is_held_only_when_the_lane_beats_converting(monkeypatch):
    monkeypatch.setattr(KE, "convert_ms_per_victim", lambda: (1.5, "test"))       # converting: 1.5 ms per victim
    lfx.E2E_GBPS.update(ewma=0.5, n=3)                      # 0.5 GB/s end to end: ~16 ms per expert-layer
    d, ex = _stub(room_floor=0)
    assert ex._lane_hold(200, "stage") is None and ex._lane_note[0] == "price" and "converting" in ex._lane_note[1]
    lfx.E2E_GBPS.update(ewma=500.0, n=4)                    # a lane faster than the conversion
    d, ex = _stub(room_floor=0)
    assert ex._lane_hold(200, "stage")


def test_price_several_chunks_of_one_batch_cause_at_most_one_refusal_a_new_batch_re_arms():
    """Review A4: re-armed only by a real event -- the prefill is done (remaining 0) or the room is given back idle; NOT by a rising remaining."""
    ex = types.SimpleNamespace()
    CF.note_lane_pass(ex, 384)
    ex._lane_room_refused = True                            # the first chunk's room grow was refused
    for rem in (192, 256, 192, 256, 320, 192):              # 230v7b: remaining swings 192 <-> 256 within one batch -- it must NOT re-arm
        CF.note_lane_pass(ex, rem)
        assert ex._lane_room_refused is True, rem
    CF.note_lane_pass(ex, 128, idle=False)
    assert ex._lane_room_refused is True
    CF.note_lane_pass(ex, 64, idle=True)                    # the room is given back, no prefill wants it any more
    assert ex._lane_room_refused is False
    ex._lane_room_refused = True
    CF.note_lane_pass(ex, 0)                                # the prefill is done
    assert ex._lane_room_refused is False
    src = open(CF.__file__).read()
    rm = src[src.index("    def room(self, rows_fit"):]
    assert "note_lane_pass(ex, int(remaining), idle=(int(want) == 0))" in rm and "ex.room_ctx = (int(_rf0)" in rm


def test_price_the_line_and_the_effect_carry_the_price_and_the_held_ms():
    lv.set_topology((4,), (4,), room=True)
    line = lv.note_grow(240, "room 900 MiB", places_left=9, out_moves=0, room_target=True,
                        lane_note=("price", "no hold: the lane needs 4000 ms = 7 chunk(s) of 64 rows against the same 448 rows at 384 rows"))
    assert "kind=price reason=no hold: the lane needs 4000 ms" in line
    with fe._LOCK:
        fe._merge_locked()
    v, why, extra = lv._verdict(fe._FEATURES[lv.FE_NAME], 60.0)
    assert v == "NO_EFFECT" and "by price" in why and "price:240" in extra and "room_held_ms_max=" in extra and "(target 0)" in extra
    lv.note_grow(0, "room 900 MiB", places_left=9, out_moves=10, room_target=True, lane_stat={"waits": 1, "wait_ms": 350.0, "start": 10, "moved": 10})
    with fe._LOCK:
        fe._merge_locked()
    _v, _w, extra = lv._verdict(fe._FEATURES[lv.FE_NAME], 60.0)
    assert "room_held_ms_max=350" in extra


def test_price_the_measured_lane_rate_is_the_lanes_own_ewma():
    lfx.DOWN_GBPS.update(ewma=None, n=0)
    lfx.note_down(2, "x16", 4, 4 * (8 << 20), 0.05)         # 33.5 MB in 50 ms = 0.67 GB/s
    r1 = lfx.measured_down_gbps()
    assert 0.6 < r1 < 0.75
    lfx.note_down(2, "x16", 4, 4 * (8 << 20), 0.025)        # 1.34 GB/s: the EWMA moves a fifth of the way
    assert r1 < lfx.measured_down_gbps() < 1.34


# ======================================================================= review of 8fabad77a (A1-A5) + the room gate (230v7c)
def test_a1_a_stage_hold_stops_at_its_own_price_at_every_retry(monkeypatch):
    monkeypatch.setattr(KE, "convert_ms_per_victim", lambda: (5.0, "test"))      # 4 victims x 5 ms = 20 ms of conversion to beat
    lfx.E2E_GBPS.update(ewma=500.0, n=4)                    # the lane is predicted fast: the hold starts
    d, ex = _stub(room_floor=0)
    assert ex._lane_hold(200, "stage") and ex._lane_wait["saved_ms"] == pytest.approx(20.0)
    ex._t += 0.015                                          # 15 ms later: still under the price
    assert ex._lane_hold(200, "stage")
    ex._t += 0.010                                          # 25 ms > 20 ms: the retry ends the hold -- no timer, the admission's own retry
    assert ex._lane_hold(200, "stage") is None
    assert ex._lane_note[0] == "price" and "more than converting" in ex._lane_note[1]


def test_a1_the_rate_is_measured_end_to_end_from_the_wait_not_from_the_puts():
    lfx.E2E_GBPS.update(ewma=None, n=0)
    lfx.DOWN_GBPS.update(ewma=4.68, n=9)                    # the puts alone were 4.68 GB/s in 230v7b ...
    d, ex = _stub(room_floor=0)
    rate, src, kind = ex._lane_rate_gbps(d, {(0, T4): 1})
    assert kind == "put" and "no end-to-end measurement" in src
    assert ex._lane_hold(200, "stage") is None and "no end-to-end lane measurement" in ex._lane_note[1]      # ... a stage hold needs the e2e one (A3)
    ex._lane_wait = {"n": 2, "t0": 0.0, "victims0": 3, "out0": vr.STATS["out_moves"] - 3, "seen": {1}, "launched0": vr.STATS["out_launched"]}   # 3 victims landed in 400 ms
    ex._t = 0.4
    ex._lane_stop("gap", "x")
    from flliper.srt.formhp_plan import expert_layer_bytes

    assert lfx.measured_e2e_gbps() == pytest.approx(3 * expert_layer_bytes() / 0.4 / 1e9)
    rate, src, kind = ex._lane_rate_gbps(d, {(0, T4): 1})
    assert kind == "e2e" and rate < 4.68                     # the end-to-end rate is far below the put rate


def test_a2_the_rule_is_rows_fit_at_least_min_target_remaining_not_a_float_tie():
    line = (0.0, 0.5)                                       # a == 0: narrow and wide cost the same bit for bit -> the old `extra <= 0` said "hold" for a NARROW chunk
    ok, why = CF.lane_hold_price(10.0, 64, 384, 384, 64, line=line)
    assert ok is False and "rows_fit 64 < min(target 384, remaining 384)" in why
    assert CF.lane_hold_price(10.0, 384, 384, 384, 64, line=line)[0] is True
    assert CF.lane_hold_price(10.0, 100, 100, 384, 64, line=line)[0] is True       # remaining 100 fits: min(384, 100) = 100
    assert CF.lane_hold_price(10.0, 63, 384, 384, 64, line=(300.0, 0.5))[0] is False         # below one page: never
    ok, why = CF.lane_hold_price(10.0, 32, 32, 32, 64, line=(300.0, 0.5))
    assert ok is False and "below one page" in why
    for rf in range(1, 1100):                                # the decision is monotone in rows_fit, no ulp flips (140 sampled ties of the old rule)
        a = CF.lane_hold_price(50.0, rf, 1000, 1000, 1, line=(300.0, 0.1234567))[0]
        assert a == (rf >= 1000)


def test_a3_no_measurement_no_stage_hold_and_no_expert_size_no_hold(monkeypatch):
    lfx.E2E_GBPS.update(ewma=None, n=0)
    lfx.DOWN_GBPS.update(ewma=None, n=0)                    # no fixture at all
    d, ex = _stub(room_floor=0)
    assert ex._lane_hold(200, "stage") is None and ex._lane_note[0] == "price" and "end-to-end lane measurement" in ex._lane_note[1]
    rate, src, kind = ex._lane_rate_gbps(d, {(0, T4): 1, (0, T5): 1})
    assert kind == "design" and "slowest tier" in src and rate == 1.5            # the slowest tier's rate, not the sum
    d.executor.peer_bw = {T4: 6.0, T5: 1.5}
    assert ex._lane_rate_gbps(d, {(0, T4): 1, (0, T5): 1})[0] == 1.5
    import flliper.srt.formhp_plan as fp

    monkeypatch.setattr(fp, "expert_layer_bytes", lambda *a, **k: 0)
    lfx.E2E_GBPS.update(ewma=100.0, n=1)
    d, ex = _stub(room_floor=0)
    assert ex._lane_hold(200, "stage") is None and "cannot be priced" in ex._lane_note[1]
    d, ex = _stub(room_floor=0)
    assert ex._lane_hold(200, "room") is None and ex._lane_note[0] == "price"


def test_a5_a_priced_out_room_grow_runs_no_victim_walk_no_caps_no_k_for(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_LEND_NOCPU", "0")  # formhp-lendnocpu-1108: the old priced / once-per-lend room hold (Notaus); the rule is in test_formhp_lendnocpu_1108
    d, ex = _stub(room_floor=0)
    ex.room_ctx = (64, 384, 384, 64)
    boom = lambda *a, **k: (_ for _ in ()).throw(AssertionError("the victim run started for a priced-out room grow"))
    ex.k_for, ex._victims_for, ex._lane_caps, ex._lane_budget = boom, boom, boom, boom
    assert ex._lane_hold(200, "room") is None and ex._lane_note[0] == "price" and "rows_fit 64 < min(target 384" in ex._lane_note[1]
    ex.room_ctx = None
    assert ex._lane_hold(200, "room") is None and "no chunk price" in ex._lane_note[1]


def test_a4_a_chunkfit_sequence_like_230v7b_never_holds_and_never_waits(monkeypatch):
    """64/384 -> 320 -> 256 with remaining swinging 192 <-> 256: every ask is priced out, nothing is named, no refusal flag armed."""
    monkeypatch.setenv("FLLIPER_FORMHP_LEND_NOCPU", "0")  # formhp-lendnocpu-1108: the old priced / once-per-lend room hold (Notaus); the rule is in test_formhp_lendnocpu_1108
    d, ex = _stub(room_floor=0)
    for (fits, want, rem) in ((64, 384, 384), (64, 320, 320), (64, 256, 256), (64, 256, 192), (64, 192, 256), (64, 320, 320)):
        CF.note_lane_pass(ex, rem)
        ex.room_ctx = (fits, rem, want, 64)
        assert ex._lane_hold(200, "room") is None and ex._lane_note[0] == "price"
        assert ex._ahead is None or not ex._ahead.get("lane_wait")
    assert ex.counters.get("lane_waits", 0) == 0 and not ex.__dict__.get("_lane_room_refused")


def test_room_gate_reasons_and_the_gate_wait_ms_per_room_ask():
    assert KE.room_gate_reason("the last table record is not acked by both peers yet (lend cap") == "ack"
    assert KE.room_gate_reason("the cascade's PREPARE record is not acked yet (x)") == "prepare"
    assert KE.room_gate_reason("FORMHP-KVELASTIC: a map-up to 125 rows runs on the map thread (committed") == "mapup"
    assert KE.room_gate_reason("KV-AHEAD: 4 room victim(s) are moving to free partner places over the lane") == "lane"
    assert KE.room_gate_reason("KV-AHEAD: 12 of 90 victim(s) have no CPU copy yet") == "copies"
    ex = types.SimpleNamespace()
    ex.__dict__.setdefault("x", 1)
    KE._room_gate_note(ex, "the last table record is not acked by both peers yet", 10.0)
    KE._room_gate_note(ex, "the last table record is not acked by both peers yet", 10.5)
    KE._room_gate_note(ex, None, 11.0)                      # granted 1.0 s after the first refusal
    KE._room_gate_note(ex, None, 12.0)                      # a grant without a refusal books nothing
    with fe._LOCK:
        fe._merge_locked()
    f = fe._FEATURES[lv.GATE_NAME]
    assert f.samples["metric"] == [pytest.approx(1000.0)] and f.counters["r_ack"] == 2
    v, why, extra = lv._gate_verdict(f, 60.0)
    assert v == "IMPL_GAP" and "ack" in why and "gate_wait_ms_p50=1000" in extra and "refusals_by_reason=ack:2" in extra
    fe._FEATURES.pop(lv.GATE_NAME, None)


def test_room_grow_wraps_the_gate_note_around_the_inner_grow():
    src = open(KE.__file__).read()
    rg = src[src.index("    def _room_grow(self, old: int"):src.index("    def _room_grow_inner(")]
    assert "_room_gate_note(self, str(exc)" in rg and "_room_gate_note(self, None" in rg


def _old_test_a_room_grow_waits_for_the_previous_map_up_future_instead_of_refusing():
    src = open(KE.__file__).read()
    g = src[src.index("    def _grow(self, tokens_to: int"):]
    g = g[:g.index("        if why in (\"stage\", \"room\", \"seat-hold\")")]
    assert 'str(why).startswith("room")' in g and 'm_up["fut"].result(timeout=MAPUP_ROOM_WAIT_S)' in g and "self.mapup_finish()" in g
    assert g.index("mapup_finish()") < g.index("self.mapup_busy()")        # committed first, THEN the busy check decides
    assert KE.MAPUP_ROOM_WAIT_S > 0
    # behaviour: a done future is committed, an unfinished one that times out still refuses
    ex = KE.HostKvElastic.__new__(KE.HostKvElastic)
    import concurrent.futures as cf

    fut = cf.Future()
    fut.set_result((0, 1.0, 1.0))
    committed = []
    ex._mapup = {"fut": fut}
    ex.counters = {}
    ex.mapup_finish = lambda: committed.append(ex.__dict__.pop("_mapup", None))
    m_up = ex.__dict__.get("_mapup")
    m_up["fut"].result(timeout=KE.MAPUP_ROOM_WAIT_S)
    ex.mapup_finish()
    assert committed and ex.__dict__.get("_mapup") is None


# ======================================================================= review of b84578489 (B1 + low items)
import concurrent.futures as _cf_futures


class _Fut:
    """A map-up future that records whether anyone waited for it."""

    def __init__(self, done=True):
        self.waited = 0
        self._done = done

    def result(self, timeout=None):
        self.waited += 1
        if not self._done:
            raise _cf_futures.TimeoutError()
        return (0, 1.0, 1.0)

    def done(self):
        return self._done


def _mapup_ex(quiet=True, avg_ms=80.0, elapsed_ms=10.0, done=True, ctx=(64, 384, 384, 64)):
    import time as _time

    ex = KE.HostKvElastic.__new__(KE.HostKvElastic)
    ex.counters = {}
    ex.room_quiet = quiet
    ex.room_ctx = ctx
    fut = _Fut(done)
    ex._mapup = {"fut": fut, "t_submit": _time.perf_counter() - elapsed_ms / 1e3}
    finished = []
    ex.mapup_finish = lambda fill=True: (finished.append(fill), ex.__dict__.pop("_mapup", None) if fut.done() else None)   # (a running map-up stays)
    KE.MAPUP_STATS.update(done=4, map_ms=4 * avg_ms)
    return ex, fut, finished


def test_b1_the_mapup_wait_is_outside_grow_and_not_under_the_lanes_lock():
    src = open(KE.__file__).read()
    g = src[src.index("    def _grow(self, tokens_to: int"):]
    g = g[:g.index("        if why in (\"stage\", \"room\", \"seat-hold\")")]
    assert ".result(" not in g and "mapup_finish" not in g                       # nothing waits inside @_lane_edit_section
    deco = src[src.index("    @_lane_edit_section", src.index("    def _room_grow(self, old: int") - 3000):]
    assert "def _grow(" in deco[:200]                                             # (the decorated function is _grow)
    rg = src[src.index("    def _room_grow(self, old: int"):src.index("    def _room_grow_inner(")]
    assert rg.index("self._room_wait_mapup()") < rg.index("self._room_grow_inner(")  # BEFORE grow()
    assert "_lane_edit_section" not in src[src.index("    def _room_wait_mapup("):src.index("    def _room_grow_inner(")]


def test_b1_a_decode_running_means_no_wait():
    ex, fut, fin = _mapup_ex(quiet=False)
    assert ex._room_wait_mapup() is False and fut.waited == 0 and fin == []
    assert ex.counters["mapup_room_nowait_decode"] == 1 and ex._mapup is not None


def test_b1_the_wait_is_priced_against_the_narrow_chunk_and_needs_a_measurement():
    ex, fut, fin = _mapup_ex(avg_ms=80.0, elapsed_ms=10.0)          # rest 70 ms; a chunk's fixed cost (seed) >> 70 ms, 5 extra passes: wait
    assert ex._room_wait_mapup() is True and fut.waited == 1 and fin == [False]            # committed with fill=False
    ex, fut, fin = _mapup_ex(avg_ms=60000.0, elapsed_ms=1.0)         # a map-up that would take a minute: refuse as before
    assert ex._room_wait_mapup() is False and fut.waited == 0 and ex.counters["mapup_room_nowait_price"] == 1
    KE.MAPUP_STATS.update(done=0, map_ms=0.0)
    ex, fut, fin = _mapup_ex()
    KE.MAPUP_STATS.update(done=0, map_ms=0.0)
    assert ex._room_wait_mapup() is False and ex.counters["mapup_room_nowait_unmeasured"] == 1
    ex, fut, fin = _mapup_ex(avg_ms=80.0, elapsed_ms=10.0, ctx=(384, 384, 384, 64))          # the chunk is as wide as the room: nothing to gain beyond one pass a
    assert ex._room_wait_mapup() is True                           # (at least one pass is priced: a == 290 ms > 70 ms)


def test_b1_a_future_that_does_not_finish_in_time_still_refuses_at_the_busy_check():
    ex, fut, fin = _mapup_ex(done=False)
    assert ex._room_wait_mapup() is False and fut.waited == 1      # waited (bounded), the map-up is still in flight: the grow's busy check refuses


def test_b1_a_refused_room_grow_gives_the_deferred_fill_back():
    ex, fut, fin = _mapup_ex()
    ran = []
    ex._mapup_want_fill = lambda m, ch: ran.append("want_fill")
    ex.fill_free = lambda: ran.append("fill_free")
    import flliper.srt.formhp_kv_elastic as _ke

    real_fm = _ke.fill_mover
    _ke.fill_mover = lambda store: object()
    try:
        ex.store = None
        ex.mapup_finish = lambda fill=True: (ex.__dict__.pop("_mapup", None), ex.__dict__.__setitem__("_mapup_fill_deferred", ({"pipe": None}, object())))
        ex._room_grow_inner = lambda *a, **k: (_ for _ in ()).throw(KE.ElasticRefused("the last table record is not acked by both peers yet"))
        ex.clock = lambda: 1.0
        with pytest.raises(KE.ElasticRefused):
            ex._room_grow(0, 1 << 20, 5)
        assert ran == ["want_fill", "fill_free"]                   # the rows are the fill's again
        ran.clear()
        ex2, fut2, fin2 = _mapup_ex()                               # a fresh ask: the wait commits the map-up with fill=False, the grow then RUNS and takes the rows
        ex2._mapup_want_fill = lambda m, ch: ran.append("want_fill")
        ex2.fill_free = lambda: ran.append("fill_free")
        ex2.store = None
        ex2.clock = lambda: 1.0
        ex2.mapup_finish = lambda fill=True: (fin2.append(fill), ex2.__dict__.pop("_mapup", None), ex2.__dict__.__setitem__("_mapup_fill_deferred", ({"pipe": None}, object())))
        ex2._room_grow_inner = lambda *a, **k: types.SimpleNamespace(note="")
        ex2._room_grow(0, 1 << 20, 5)
        assert fin2 == [False] and ran == [] and "_mapup_fill_deferred" not in ex2.__dict__          # the grow took the rows: no fill for them
    finally:
        _ke.fill_mover = real_fm


def test_b1_mapup_finish_has_a_fill_switch():
    src = open(KE.__file__).read()
    mf = src[src.index("    def mapup_finish("):src.index("    def _mapup_want_fill(")]
    assert "fill: bool = True" in src[src.index("    def mapup_finish("):][:80] and "if fill:" in mf and "self._mapup_fill_deferred = (m, ch)" in mf


def test_low_a_wait_that_moved_nothing_is_a_rate_zero_probe_and_moves_count_only_this_waits_jobs():
    lfx.E2E_GBPS.update(ewma=10.0, n=3)
    d, ex = _stub(room_floor=0)
    ex._lane_wait = {"n": 2, "t0": 0.0, "victims0": 5, "out0": vr.STATS["out_moves"], "seen": set(), "launched0": vr.STATS["out_launched"]}
    vr.STATS["out_moves"] += 40                                    # other jobs moved 40 experts meanwhile -- none of them observed in THIS wait
    ex._t = 0.5
    ex._lane_stop("gap", "x")
    assert ex._lane_stat["moved"] == 0 and lfx.measured_e2e_gbps() < 10.0      # a rate-0 probe pulled the EWMA down
    ex._lane_wait = {"n": 1, "t0": 0.0, "victims0": 5, "out0": vr.STATS["out_moves"], "seen": {7}, "launched0": vr.STATS["out_launched"]}
    vr.STATS["out_moves"] += 40
    ex._lane_stop("gap", "x")
    assert ex._lane_stat["moved"] == 5                              # observed job(s): at most the victims this wait waited for


def test_low_the_end_to_end_sample_comes_from_launch_to_commit_of_every_room_job(monkeypatch):
    lfx.E2E_GBPS.update(ewma=None, n=0)
    t = [100.5]
    import time as _time

    monkeypatch.setattr(_time, "monotonic", lambda: t[0])
    vr.note_out(2, t0=100.0)                                        # the job's commit 0.5 s after ITS OWN launch time (_Job.t_plan)
    from flliper.srt.formhp_plan import expert_layer_bytes

    assert lfx.measured_e2e_gbps() == pytest.approx(2 * expert_layer_bytes() / 0.5 / 1e9)
    vr.note_out(2)                                                  # a commit without a launch time books no sample
    assert lfx.E2E_GBPS["n"] == 1
    assert not hasattr(vr, "_LAUNCH_T")


def test_c2_a_dropped_job_shifts_no_other_jobs_sample(monkeypatch):
    """The stamp FIFO shifted for good after the first job that never committed (the next commit took the DROPPED job's older stamp). Now each job carries its own
    launch time: job A launched at 100 and dropped (never calls note_out); job B launched at 200 commits at 200.5 -> exactly 0.5 s."""
    lfx.E2E_GBPS.update(ewma=None, n=0)
    import time as _time

    monkeypatch.setattr(_time, "monotonic", lambda: 200.5)
    tabs = TR._tables()
    moves_a = [(0, 0, 0, int(np.asarray(tabs.slot_of)[0][0]), T4, 2)]
    vr.cells_of(moves_a)                                            # launched, then dropped: nothing remains behind in the module
    vr.note_out(1, t0=200.0)                                        # job B
    from flliper.srt.formhp_plan import expert_layer_bytes

    assert lfx.measured_e2e_gbps() == pytest.approx(expert_layer_bytes() / 0.5 / 1e9)
    src = open(os.path.join(os.path.dirname(KE.__file__), "layers", "moe", "formhp_swap_cascade.py")).read()
    assert "_vr.note_out(len(job.moves), t0=" in src and "job, \"t_plan\"" in src


def test_b1_rest_a_stale_room_quiet_without_a_chunkfit_ask_never_waits():
    ex, fut, fin = _mapup_ex(quiet=True, ctx=None)                  # set_transient called directly, no ChunkFit context
    ex.room_ctx = None
    assert ex._room_wait_mapup() is False and fut.waited == 0 and ex.counters["mapup_room_nowait_noctx"] == 1
    src = open(CF.__file__).read()
    rm = src[src.index("    def room(self, rows_fit"):]
    fin_ = rm[rm.index("            finally:\n                ex.room_wait = None"):][:400]
    assert "ex.room_ctx = None" in fin_ and "ex.room_quiet = False" in fin_   # reset in the SAME finally


def test_c1_any_exception_of_the_inner_grow_gives_the_deferred_fill_back():
    ex, fut, fin = _mapup_ex()
    ran = []
    ex._mapup_want_fill = lambda m, ch: ran.append("want_fill")
    ex.fill_free = lambda: ran.append("fill_free")
    ex.store = None
    ex.clock = lambda: 1.0
    import flliper.srt.formhp_kv_elastic as _ke

    real_fm = _ke.fill_mover
    _ke.fill_mover = lambda store: object()
    try:
        ex.mapup_finish = lambda fill=True: (ex.__dict__.pop("_mapup", None), ex.__dict__.__setitem__("_mapup_fill_deferred", ({"pipe": None}, object())))
        ex._room_grow_inner = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("tms set_spans failed"))      # NOT an ElasticRefused
        with pytest.raises(RuntimeError):
            ex._room_grow(0, 1 << 20, 5)
        assert ran == ["want_fill", "fill_free"] and "_mapup_fill_deferred" not in ex.__dict__
        ran.clear()
        ex._mapup_fill_deferred = ({"pipe": None}, object())          # a fill left over from an earlier ask is run at the next ask, never dropped
        ex._mapup = None
        ex._room_grow_inner = lambda *a, **k: types.SimpleNamespace(note="")
        ex._room_grow(0, 1 << 20, 5)
        assert ran == ["want_fill", "fill_free"]
    finally:
        _ke.fill_mover = real_fm


def test_low_the_gate_window_is_abandoned_when_the_prefill_ends_not_measured_as_a_pause():
    ex = types.SimpleNamespace()
    KE._room_gate_note(ex, "the last table record is not acked by both peers yet", 10.0)
    assert "_room_gate" in ex.__dict__
    CF.note_lane_pass(ex, 64, idle=True)                           # the room is given back idle: the window ends here
    assert "_room_gate" not in ex.__dict__
    KE._room_gate_note(ex, None, 99.0)                              # a later grant books NO gate_wait (it would measure the pause)
    with fe._LOCK:
        fe._merge_locked()
    f = fe._FEATURES[lv.GATE_NAME]
    assert not f.samples.get("metric") and f.counters.get("abandoned") == 1
    _v, _w, extra = lv._gate_verdict(f, 60.0)
    assert "abandoned=1" in extra
    fe._FEATURES.pop(lv.GATE_NAME, None)


def test_low_the_effect_text_says_the_holds_are_practically_off_until_measured(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_LEND_NOCPU", "0")   # review lendnocpu-1108 F5: the priced text is the switch-off's; under the rule the line names the wait
    lv.set_topology((4,), (4,), room=True)
    assert "PRICED" in lv.on_line() and "practically OFF" in lv.on_line() and "end-to-end lane rate" in lv.on_line()


# ======================================================================= room-batch: room returns / map-ups / blocked holds per prefill batch
def test_batch_returns_mapups_and_blocked_per_prefill_batch():
    lv.reset_for_tests()
    fe._FEATURES.pop(lv.BATCH_NAME, None)
    lv.batch_note("mapup")                                  # outside a prefill batch: not counted
    lv.batch_open()
    lv.batch_note("mapup")
    lv.batch_note("return")                                 # the give-back at the batch end
    lv.batch_end()
    lv.batch_open()
    lv.batch_note("return")
    lv.batch_note("return")                                 # a mid-batch give-back as well
    lv.batch_note("blocked")                                # and a hold decision blocked INSIDE the batch
    lv.batch_end()
    lv.batch_end()                                          # a batch without any room event books nothing
    with fe._LOCK:
        fe._merge_locked()
    f = fe._FEATURES[lv.BATCH_NAME]
    assert f.samples["metric"] == [1.0, 2.0] and f.samples["mapups"] == [1.0, 0.0] and f.samples["blocked"] == [0.0, 1.0]
    v, why, extra = lv._batch_verdict(f, 60.0)
    assert v == "IMPL_GAP" and "blocked inside a batch" in why and "returns_max=2" in extra and "target: 1 return per batch" in extra
    fe._FEATURES.pop(lv.BATCH_NAME, None)
    lv.reset_for_tests()
    lv.batch_note("return")
    lv.batch_end()
    with fe._LOCK:
        fe._merge_locked()
    assert lv._batch_verdict(fe._FEATURES[lv.BATCH_NAME], 60.0)[0] == "OK"
    fe._FEATURES.pop(lv.BATCH_NAME, None)


def test_batch_hooks_sit_where_the_events_happen():
    cf = open(CF.__file__).read()
    room = cf[cf.index("    def room(self, rows_fit"):]
    assert '_lvb.batch_note("return")' in room
    # follow-up 3: the batch ends in the wrapper, so linger / Paket-S hold / want == held / every early return close it as well
    wrap = cf[cf.index("def _room_batch_close("):cf.index("class ChunkFit")]
    assert "if int(remaining) <= 0:" in wrap and "_lvb.batch_end()" in wrap and "finally:" in wrap and "batch_open()" in wrap
    assert "@_room_batch_close\n    def room(self, rows_fit" in cf
    hb = cf[cf.index("    def _hold_beside("):cf.index("    # -- formhp-passhold-1106")]
    assert '_lvb.batch_note("blocked")' in hb and "_room_rem_now" in hb and "> 0" in hb              # only inside a batch (rows remain)
    assert 'self._room_rem_now = int(remaining)' in room
    ke = open(KE.__file__).read()
    mf = ke[ke.index("    def mapup_finish("):ke.index("    def _mapup_want_fill(")]
    assert '_lvb.batch_note("mapup")' in mf


def test_a_linger_or_hold_return_still_closes_the_batch(monkeypatch):
    """follow-up 3: ChunkFit.room with no rows left ends the batch whatever it decides (here: an early return, nothing to do)."""
    lv.reset_for_tests()
    ends = []
    monkeypatch.setattr(lv, "batch_end", lambda: ends.append(1))
    f = CF.ChunkFit.__new__(CF.ChunkFit)

    def inner(self, rows_fit, remaining, *a, **k):
        return None  # linger / S-hold / want == held: returns early

    wrapped = CF._room_batch_close(inner)
    wrapped(f, 64, 5)
    assert ends == [] and lv._BATCH_OPEN["on"] is True        # rows remain: the batch is open, not ended
    wrapped(f, 64, 0)
    assert ends == [1]
    lv.reset_for_tests()


def test_empty_episodes_are_booked_to_the_gate_of_the_last_refusal():
    from flliper.srt import formhp_room_gate as RGt

    CF.LONGREST_STATS["empty_by"] = {}
    CF.LONGREST_EP.clear()
    CF.LONGREST_EP.update({"on": True, "t0": 0.0, "passes": 0, "tokens": 0, "wall_ms": 0.0})
    RGt.LAST_REFUSAL["gate"] = "lifetime_locked"
    CF._longrest_end(1.0, "prefill-done")
    CF.LONGREST_EP.update({"on": True, "t0": 0.0, "passes": 0, "tokens": 0, "wall_ms": 0.0})
    CF._longrest_end(1.5, "prefill-done")                     # no refusal since: other
    by = CF.LONGREST_STATS["empty_by"]
    assert by["lifetime_locked"][0] == 1 and abs(by["lifetime_locked"][1] - 1000.0) < 1e-6 and by["other"][0] == 1
    CF.LONGREST_STATS["empty_by"] = {}
