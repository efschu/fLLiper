# SPDX-License-Identifier: Apache-2.0
"""formhp-kvprotect-1027: a FORMHP-KVELASTIC grow / chunk room / fill runs beside the swap job that is staging and leaves its
homes alone, instead of dropping it with everything it already copied.

formb113 (boot ..._ef8af76619_1027_185052): 37 of 74 swap jobs "dropped in staging_down for a FORMHP-KVELASTIC
grow" -- nearly all chunk rooms (kv_tokens unchanged, slots_per_layer 101 -> 93), each with up to ~540 MB already staged; the
repair did 100 jobs in the first 3 min against formb111's 220, cold experts per round 309 against 122, bs4 81 vs 57 ms/round.

Pinned here:
  (1) the shrink plan never touches a protected expert / CPU row / destination slot; a protected home the shrink cannot keep is
      counted (``blocked``);
  (2) the fill / restore plans leave the job's experts and destination slots alone;
  (3) a grow with a protected job runs around it (the job is not dropped); a conflict drops it the old way and plans again;
      a job that cannot be dropped now makes the grow wait (named);
  (4) the cascade keeps a staging job (``yield_to_kv``) and names its homes from ``job.moves``; ``protect=False`` and the switch
      off drop it as before;
  (5) defaults on.

CPU only, one file, plain pytest (never -n).
"""

from __future__ import annotations

import threading
import types

import numpy as np
import pytest

from flliper.srt import formhp_kv_elastic as ke
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.srt.layers.moe.expert_heat_migration import TIER_CPU, TIER_HOST
from flliper.test.ci.ci_register import register_cpu_ci

import test_formhp_kv_elastic_1026 as base  # noqa: E402 -- the HostKvElastic world (same directory)

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

H, C = TIER_HOST, TIER_CPU


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_KV_PROTECT_JOB", raising=False)


def _row(tiers, slots, rows):
    return np.array(tiers, np.uint8), np.array(slots, np.int16), np.array(rows, np.int32)


# --- (1) / (2) the pure plans ----------------------------------------------------------------------------------------------
def test_shrink_plan_keeps_protected_experts_rows_and_destination_slots():
    # six host experts in slots 0..5 (heat = expert id: 0 coldest), slot 6 empty; rows 0..5 free, no standby
    t, s, r = _row([H] * 6 + [C], list(range(6)) + [-1], [-1] * 6 + [6])
    heat = np.arange(7, dtype=np.float64)
    free = ke.plan_layer_shrink(t, s, r, heat, 3, {}, 7, max_convert=8)
    assert sorted(e for e, _s, _r in free.demote) == [0, 1, 2] and not free.blocked
    # the job moves expert 0 (slot 0) and lands an expert into the EMPTY slot 6 -> 0 is no victim, row 0 no free row,
    # slot 6 (>= k) cannot stay -> blocked
    p = ke.plan_layer_shrink(t, s, r, heat, 3, {}, 7, max_convert=8,
                             protect=(frozenset({0}), frozenset({0, 6}), frozenset({0})))
    assert 0 not in {e for e, _s, _r in p.demote}
    assert 0 not in {row for _e, _s, row in p.demote}
    assert p.blocked == 1


def test_shrink_plan_blocks_a_protected_expert_above_k_and_never_moves_it():
    t, s, r = _row([H] * 6, list(range(6)), [-1] * 6)
    heat = np.array([9, 8, 7, 1, 2, 3], np.float64)  # 3,4,5 coldest -> the tail is empty without protection
    p = ke.plan_layer_shrink(t, s, r, heat, 3, {}, 6, max_convert=8,
                             protect=(frozenset({5}), frozenset({5}), frozenset()))
    assert p.blocked == 1 and all(e != 5 for e, _src, _dst in p.move) and 5 not in {e for e, _s, _r in p.demote}


def test_a_protected_destination_slot_is_no_hole_for_the_tail():
    # host experts in slots 0,1,3,4; slot 2 empty = the job's destination; k=3 -> the tail (3,4) must not move into 2
    t, s, r = _row([H, H, H, H, C], [0, 1, 3, 4, -1], [-1, -1, -1, -1, 0])
    heat = np.array([9, 8, 1, 7, 0], np.float64)
    p = ke.plan_layer_shrink(t, s, r, heat, 3, {}, 4, max_convert=8,
                             protect=(frozenset({4}), frozenset({2}), frozenset({0})))
    assert all(dst != 2 for _e, _src, dst in p.move)


def test_fill_and_restore_leave_the_job_alone():
    # slots 0,1 used; 2,3 free below k=4; CPU experts 2 (row 0) and 3 (row 1) -- the job promotes 3 into slot 2
    t, s, r = _row([H, H, C, C], [0, 1, -1, -1], [-1, -1, 0, 1])
    heat = np.array([0, 0, 5, 9], np.float64)
    prot = (frozenset({3}), frozenset({2}), frozenset({1}))
    got = ke.plan_layer_grow(t, s, r, heat, 4, prot)
    assert got == [(2, 0, 3)]  # expert 2 into slot 3; neither expert 3 nor slot 2
    assert ke.plan_layer_restore(t, s, r, heat, 4, {3: 1, 2: 0}, prot) == [(2, 0, 3)]
    assert ke.plan_layer_grow(t, s, r, heat, 4) == [(3, 1, 2), (2, 0, 3)]  # unprotected: as before


# --- (3) the grow ---------------------------------------------------------------------------------------------------------
def test_a_grow_runs_around_the_protected_job():
    w = base._world()
    # the job demotes expert 1 (layer 0, slot 1, the coldest-but-one) -> the grow takes 3, 5 and the next coldest instead
    w.ex.protect = lambda: {0: (frozenset({1}), frozenset({1}), frozenset())}
    dropped = []
    w.ex.protect_drop = lambda: dropped.append(1)
    w.ex.grow(7000)
    assert not dropped and w.ex.counters.get("protect_kept") == 1
    assert int(w.live.tier_of[0][1]) == H and int(w.live.slot_of[0][1]) == 1  # untouched, same home
    base._host_bytes_match(w)


def test_a_conflict_drops_the_job_and_plans_again_without_it():
    w = base._world()
    w.ex.protect = lambda: {0: (frozenset({4}), frozenset({4}), frozenset())}  # slot 4 >= k=3: cannot stay
    dropped = []
    w.ex.protect_drop = lambda: dropped.append(1)
    ch = w.ex.grow(7000)
    assert dropped == [1] and w.ex.counters.get("protect_dropped") == 1
    assert (ch.k_from, ch.k_to, ch.demoted, ch.moved) == (6, 3, 6, 2)  # the unprotected plan, as before this fix
    base._host_bytes_match(w)


def test_a_job_that_cannot_go_now_makes_the_grow_wait_by_name():
    w = base._world()
    w.ex.protect = lambda: {0: (frozenset({4}), frozenset({4}), frozenset())}
    w.ex.protect_drop = lambda: "the cascade's staging_down thread is stopping for the KV grow / chunk room"
    with pytest.raises(ke.ElasticRefused, match="stopping for the KV grow"):
        w.ex.grow(7000)
    assert not w.pub and w.ex.kv.mapped_at == []


def test_switch_off_no_protection_read(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_PROTECT_JOB", "0")
    w = base._world()
    w.ex.protect = lambda: {0: (frozenset({1}), frozenset({1}), frozenset())}
    assert w.ex._protect_map() == {}


# --- (4) the cascade ------------------------------------------------------------------------------------------------------
def _driver(state):
    d = sc.CascadeSwapDriver.__new__(sc.CascadeSwapDriver)
    d.state, d.disabled, d.skips = state, None, {}
    d._done, d._tick_ev = threading.Event(), threading.Event()
    d._done.set()
    d._commit_fence = lambda: None
    d._cancel = False
    d._bg_error = d._up_error = None
    d.note_kv_grow = lambda why="grow": None
    d.job = types.SimpleNamespace(id=7, programs=[], moves=[
        (0, 3, TIER_HOST, 2, TIER_CPU, 5),  # 5090 slot 2 -> CPU row 5
        (0, 9, TIER_CPU, 1, TIER_HOST, 4),  # CPU row 1 -> 5090 slot 4
        (1, 6, TIER_HOST, 0, 2, 7),  # 5090 slot 0 -> a 3080 slot (no CPU row)
    ])
    return d


def test_the_cascade_keeps_a_staging_job_and_names_its_homes():
    d = _driver(sc.CascadeSwapDriver.STAGING_DOWN)
    assert d.yield_to_kv() is None and not d._cancel and d.job is not None and d.skips["kv_kept"] == 1
    prot = d.kv_protect()
    assert prot[0] == (frozenset({3, 9}), frozenset({2, 4}), frozenset({5, 1}))
    assert prot[1] == (frozenset({6}), frozenset({0}), frozenset())
    d.state = sc.CascadeSwapDriver.IDLE
    assert d.kv_protect() == {}


def test_protect_false_and_switch_off_drop_as_before(monkeypatch):
    d = _driver(sc.CascadeSwapDriver.STAGING_DOWN)
    assert d.yield_to_kv(protect=False) is None and d.job is None and d.skips["kv_cancel"] == 1
    monkeypatch.setenv("FLLIPER_FORMHP_KV_PROTECT_JOB", "0")
    d = _driver(sc.CascadeSwapDriver.STAGING_DOWN)
    assert d.yield_to_kv() is None and d.job is None and d.skips["kv_cancel"] == 1


def test_hh_a_central_place_job_is_kept_like_a_plain_one_and_a_room_back_job_is_dropped(monkeypatch):
    """formhp-central-1118 hh (P2B51 job 1807: 581 moves dropped by the hand-back's map-up): the central distributor's room='place' job stays through a KV change
    (its homes protected), a real conflict (protect=False) still drops it, a V100 ROOM 'back' job is dropped as before, FLLIPER_FORMHP_KV_KEEP_PLACE=0 = the old drop."""
    d = _driver(sc.CascadeSwapDriver.STAGING_UP)
    d.job.room = "place"
    assert d.yield_to_kv() is None and d.job is not None and not d._cancel and d.skips["kv_kept"] == 1
    assert d.kv_protect()[0][0] == frozenset({3, 9})
    assert d.yield_to_kv(protect=False) is None and d.job is None and d.skips["kv_cancel"] == 1
    d = _driver(sc.CascadeSwapDriver.STAGING_UP)
    d.job.room = "back"
    assert d.yield_to_kv() is None and d.job is None
    d = _driver(sc.CascadeSwapDriver.STAGING_UP)
    d.job.room = "place"
    assert d.yield_to_kv(in_room=True) is None and d.job is None   # hh2: a room / its hand-back drops it (the hand-back goes first)
    d = _driver(sc.CascadeSwapDriver.STAGING_UP)
    assert d.yield_to_kv(in_room=True) is None and d.job is not None   # a plain job keeps its old rule
    monkeypatch.setenv("FLLIPER_FORMHP_KV_KEEP_PLACE", "0")
    d = _driver(sc.CascadeSwapDriver.STAGING_UP)
    d.job.room = "place"
    assert d.yield_to_kv() is None and d.job is None


def test_defaults_on():
    assert ke.protect_job_on() and sc._kv_protect_on()


# --- formhp-convfree-1027 -------------------------------------------------------------------------------------------------
def test_formb118_fewer_free_rows_than_converts_is_short_not_an_indexerror():
    # formb118: six host experts, no standby, ONE free CPU row (the job protects the other), k=3 -> three victims
    # wanted, one convert possible: the plan names the rest short instead of "IndexError: pop from empty list"
    t, s, r = _row([H] * 6 + [C, C], list(range(6)) + [-1, -1], [-1] * 6 + [-1, -1])
    heat = np.arange(8, dtype=np.float64)
    p = ke.plan_layer_shrink(t, s, r, heat, 3, {}, 2, max_convert=8,
                             protect=(frozenset(), frozenset(), frozenset({1})))
    # short = 2 victims without a row + 2 tail experts (slots 4, 5) without a hole below k
    assert len(p.convert) == 1 and p.convert[0][2] == 0 and p.short == 4


def test_kk_a_cpu_to_partner_place_job_is_kept_through_a_room_and_its_flip_waits_for_the_end(monkeypatch):
    """formhp-central-1118 kk."""
    d = _driver(sc.CascadeSwapDriver.STAGING_UP)
    d.job.room = "place"
    d.job.moves = [(0, 3, sc.TIER_CPU, 5, 2, 7), (1, 6, sc.TIER_CPU, 1, 4, 9)]          # CPU -> 3080 / V100 only
    assert d.yield_to_kv(in_room=True) is None and d.job is not None                   # kept through the room
    d.job.moves.append((2, 8, sc.TIER_CPU, 3, sc.TIER_HOST, 4))                         # a 5090 leg: dropped (hh2)
    assert d.yield_to_kv(in_room=True) is None and d.job is None
    d = _driver(sc.CascadeSwapDriver.STAGING_UP)
    d.job.room = "place"
    d.job.moves = [(0, 3, sc.TIER_CPU, 5, 2, 7)]
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_KEEP_PEER_PLACE", "0")
    assert d.yield_to_kv(in_room=True) is None and d.job is None


def test_kk_the_flip_of_a_landed_place_job_is_held_while_a_room_or_hand_back_is_open(monkeypatch):
    d = _driver(sc.CascadeSwapDriver.STAGING_UP)
    d.job.room, d.job.flip, d.job.land_sent = "place", True, True
    d.room_wanted = 0.0
    d.room_now = lambda: True
    sc.CascadeSwapDriver._commit_body(d)
    assert d.skips.get("room_place_held") == 1
    d.room_now = lambda: False
    hb = types.SimpleNamespace(_handback={"t0": 1.0})
    monkeypatch.setattr(ke, "installed", lambda: hb)
    assert sc.CascadeSwapDriver._place_flip_held(d)
    hb._handback = None
    assert not sc.CascadeSwapDriver._place_flip_held(d)


def test_kk_lendack_holds_a_place_job_and_still_exempts_the_v100_room_kinds(monkeypatch):
    from flliper.srt import formhp_lendack as la

    assert la._room_exempt("out") and la._room_exempt("back") and la._room_exempt("peer-out:4:1")
    assert not la._room_exempt("place") and not la._room_exempt(None)
    monkeypatch.setenv("FLLIPER_FORMHP_LENDACK_PLACE_EXEMPT", "1")
    assert la._room_exempt("place")
    assert ke.handback_claims_channel_on()
    import inspect

    assert "handback_claims_channel_on()" in inspect.getsource(ke.HostKvElastic.handback_start)


def test_mm_room_wishes_do_not_hold_the_distributor_or_a_cpu_to_partner_job_the_hand_back_does(monkeypatch):
    """formhp-central-1118 mm (P2B61: one central job in a 25 s prefill, then preempted and dropped)."""
    from flliper.srt import formhp_lendack as la

    monkeypatch.setattr(la, "on", lambda: True)
    d = _driver(sc.CascadeSwapDriver.STAGING_UP)
    d.job.room = "place"
    d.job.moves = [(0, 3, sc.TIER_CPU, 5, 2, 7)]
    d.room_wanted = 1e18
    d._lendack_want = {"room": 1e18}
    assert la.defer(d, "job", central=True, clock=lambda: 1e18) is False          # the distributor plans in a room
    assert la.defer(d, "land", d.job, clock=lambda: 1e18) is False                # a CPU -> partner job's LAND goes
    d._lendack_want = {"room": 1e18, "handback": 1e18}
    assert la.defer(d, "land", d.job, clock=lambda: 1e18) is True                 # the hand-back's claim holds it
    d.job.moves = [(0, 3, sc.TIER_CPU, 5, sc.TIER_HOST, 7)]
    d._lendack_want = {"room": 1e18}
    assert la.defer(d, "land", d.job, clock=lambda: 1e18) is True                 # a 5090 leg waits for the room as before


def test_mm_the_room_preempt_keeps_a_cpu_to_partner_place_job(monkeypatch):
    d = _driver(sc.CascadeSwapDriver.STAGING_UP)
    d.job.room = "place"
    d.job.moves = [(0, 3, sc.TIER_CPU, 5, 2, 7)]
    monkeypatch.setattr(sc, "_cw_safepoint_on", lambda: True)
    monkeypatch.setattr(sc, "_room_preempt_on", lambda: True)
    assert sc.CascadeSwapDriver.drop_for_room(d) is None and d.job is not None and not d._cancel
    assert d.skips["room_preempt_peer_place_kept"] == 1
