# SPDX-License-Identifier: Apache-2.0
"""formhp-auxkey-1108: the aux key's placement field is the mirror's generation, and a change of the placement ALONE makes no aux result stale. CPU only.

Boot f2579097c: aux stale 474 of 532 hand-overs, aux_stale_by fp:363, pair_wait_aux ~ stale, sched_key_us p50 95-111 us (target <= 50). The field ``fp`` was a crc
over the WHOLE mirror (tier_of / slot_of / cpu_row): any edit of any layer dropped a plan whose moves the take re-checks live anyway. Now:
  * the key carries ``(id(tables), gen)`` -- no crc at a plan boundary (the crc audits the generation on the plan thread over its own copy);
  * a result WITH moves survives a placement-only change: the take compares the rows of every TOUCHED layer with the plan thread's copy (a changed layer's moves
    are not launched: room refused, ring keeps the other layers' moves) and then checks destinations / sources / holds live as before;
  * a result WITHOUT moves stays valid for the boundary and is revalidated on the plan thread (a placement edit may have created work);
  * a deferred drop of an unbacked standby claim re-checks the row live (a fill may have landed meanwhile).
Each case of the analysis has a test; the mutants (re-check off, switch off) turn them red."""
from __future__ import annotations

import types
import zlib

import numpy as np
import pytest

import test_formhp_noinline_1107 as N
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1
from flliper.srt.layers.moe import formhp_swap_cascade as sc


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PLAN_ASYNC", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_TICK_PLAN_ASYNC", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_IDLE_PLAN_ASYNC", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_AUX_KEY_LOCAL", raising=False)
    sc._INLINE_PLANS_WIN.clear()
    sc._PLAN_SKIPS_WIN.clear()


def _off(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_AUX_KEY_LOCAL", "0")


def _host_e(t, l):
    return [int(e) for e in np.nonzero(np.asarray(t.tier_of[l]) == TIER_HOST)[0]]


def _move_to(t, l, e, tier, addr, touch=True):
    """a foreign writer of the mirror (KV-elastic lend / fill landing): expert e of layer l to (tier, addr)"""
    t.tier_of[l, e] = tier
    if tier == TIER_CPU:
        t.slot_of[l, e], t.cpu_row[l, e] = sc.NO_SLOT, addr
    else:
        t.slot_of[l, e], t.cpu_row[l, e] = addr, sc.NO_ROW
    if touch:
        t.touch()


def _ring_world(moves_of):
    """a ring that parks HOST experts into the free PEER1 homes 16 / 17 of the layers ``moves_of`` names (or into CPU rows), computed on the plan thread"""
    d = N._aux_driver()
    t = d.executor.tables
    n1 = int((np.asarray(t.tier_of[0]) == TIER_PEER1).sum())
    L = int(np.asarray(t.tier_of).shape[0])
    d._caps = {(l, TIER_PEER1): n1 + 2 for l in range(L)}
    d.seat_of_tier = {TIER_PEER1: 0}
    d.skips = {}
    d.holder = {}
    d._ring_last_grew = False
    d.store = types.SimpleNamespace(cpu={l: [object()] * 18 for l in range(L)}, open_rows=lambda l: set())
    mv = moves_of(t, n1)
    d._ring_compute = lambda caps, used: list(mv)
    launched = []
    d._ring_launch = lambda moves, caps: launched.append(list(moves)) or True
    d._replay_tick = True
    return d, mv, launched


def _one_park(t, n1, l=0):
    e = _host_e(t, l)[0]
    return [(l, e, TIER_HOST, int(t.slot_of[l][e]), TIER_PEER1, n1)]


def _boundary_pair(d, edit):
    """boundary 1 hands the aux over (the plan thread computes on the placement as it is), a foreign writer edits, boundary 2 takes"""
    d._plan()
    N._wait_all(d)
    edit(d.executor.tables)
    d.ticks += 1
    d._plan()
    N._wait_all(d)
    N._close(d)


# ------------------------------------------------------------------------------------------------------------------------------------- the key
def test_the_key_takes_no_crc_at_a_boundary_the_generation_moves_it(monkeypatch):
    d = N._aux_driver()
    t = d.executor.tables
    calls = []
    real = zlib.crc32
    monkeypatch.setattr(sc.zlib, "crc32", lambda *a: calls.append(1) or real(*a))
    k0 = d._aux_key()
    for i in range(200):                                                   # a writer at EVERY boundary (the load case of f2579097c)
        _move_to(t, 3, _host_e(t, 3)[0], TIER_HOST, int(t.slot_of[3][_host_e(t, 3)[0]]))
        d._aux_key()
    assert calls == []                                                     # no crc over the whole tables at a plan boundary
    assert d._aux_key() != k0 and d._aux_key()[0] == (id(t), t.gen, 0)          # pairkey-1108: + the engine commit epoch (0: no getter)


def test_mutant_switch_off_takes_the_crc_at_every_moved_boundary(monkeypatch):
    _off(monkeypatch)
    d = N._aux_driver()
    t = d.executor.tables
    calls = []
    real = zlib.crc32
    monkeypatch.setattr(sc.zlib, "crc32", lambda *a: calls.append(1) or real(*a))
    for i in range(20):
        t.touch()
        d._aux_key()
    assert len(calls) >= 20 * 3                                            # the old form: three crcs per generation move


# ------------------------------------------------------------------------------------------------------------------------------------- case A: another layer edited
def test_a_ring_plan_survives_an_edit_of_another_layer_and_is_launched():
    d, mv, launched = _ring_world(lambda t, n1: _one_park(t, n1, 0))
    _boundary_pair(d, lambda t: _move_to(t, 5, _host_e(t, 5)[0], TIER_PEER1, 16))
    assert launched == [mv]
    ps = d.prewait_stats
    assert ps.get("aux_stale", 0) == 0 and ps.get("aux_keep", 0) == 1 and ps.get("recheck_rows_reject", 0) == 0


def test_mutant_switch_off_drops_the_same_plan_as_stale_by_fp(monkeypatch):
    _off(monkeypatch)
    d, mv, launched = _ring_world(lambda t, n1: _one_park(t, n1, 0))
    _boundary_pair(d, lambda t: _move_to(t, 5, _host_e(t, 5)[0], TIER_PEER1, 16))
    assert launched == []
    assert d.prewait_stats.get("aux_stale", 0) == 1 and (d.prewait_stats.get("aux_stale_by") or {}).get("fp") == 1


# ------------------------------------------------------------------------------------------------------------------------------------- case B: the destination is occupied
def test_an_occupied_destination_in_the_plans_layer_is_refused():
    d, mv, launched = _ring_world(lambda t, n1: _one_park(t, n1, 0))
    _boundary_pair(d, lambda t: _move_to(t, 0, _host_e(t, 0)[1], TIER_PEER1, 16))     # another expert landed in the planned home
    assert launched == [] and d.prewait_stats.get("recheck_rows_reject", 0) == 1


def test_mutant_without_any_take_check_the_occupied_home_would_be_overwritten(monkeypatch):
    d, mv, launched = _ring_world(lambda t, n1: _one_park(t, n1, 0))
    d._aux_recheck_rows = lambda room, ring: (room, ring)
    d._aux_check_moves = lambda moves: None
    d._check_flip = lambda moves: None
    _boundary_pair(d, lambda t: _move_to(t, 0, _host_e(t, 0)[1], TIER_PEER1, 16))
    assert launched == [mv]                                                # the danger the checks exist for: a launch onto a live home


def test_the_live_check_alone_still_refuses_the_occupied_home_when_the_row_check_is_off():
    d, mv, launched = _ring_world(lambda t, n1: _one_park(t, n1, 0))
    d._aux_recheck_rows = lambda room, ring: (room, ring)                  # defence in depth: the H1 check stands behind the row check
    _boundary_pair(d, lambda t: _move_to(t, 0, _host_e(t, 0)[1], TIER_PEER1, 16))
    assert launched == []


# ------------------------------------------------------------------------------------------------------------------------------------- case C: the need of the layer moved
def test_a_layer_whose_rows_changed_is_not_parked_even_when_source_and_destination_are_still_valid():
    """only the row check sees this: another HOST expert of the planned layer left for the other spare (the layer's need was met by the foreign edit) -- the
    source is the live home, the destination is still free, the H1 check would launch a needless park"""
    d, mv, launched = _ring_world(lambda t, n1: _one_park(t, n1, 0))
    _boundary_pair(d, lambda t: _move_to(t, 0, _host_e(t, 0)[1], TIER_PEER1, 17))
    assert launched == [] and d.prewait_stats.get("recheck_rows_reject", 0) == 1


def test_mutant_row_check_off_parks_into_the_layer_whose_need_moved():
    d, mv, launched = _ring_world(lambda t, n1: _one_park(t, n1, 0))
    d._aux_recheck_rows = lambda room, ring: (room, ring)
    _boundary_pair(d, lambda t: _move_to(t, 0, _host_e(t, 0)[1], TIER_PEER1, 17))
    assert launched == [mv]


# ------------------------------------------------------------------------------------------------------------------------------------- case D: the source moved / other tier
def test_a_moved_source_is_refused():
    d, mv, launched = _ring_world(lambda t, n1: _one_park(t, n1, 0))
    e = mv[0][1]
    _boundary_pair(d, lambda t: _move_to(t, 0, e, TIER_PEER1, 17))       # the planned expert itself went to another tier
    assert launched == [] and d.prewait_stats.get("recheck_rows_reject", 0) == 1


def test_with_the_row_check_off_the_flip_check_refuses_a_moved_source():
    d, mv, launched = _ring_world(lambda t, n1: _one_park(t, n1, 0))
    d._aux_recheck_rows = lambda room, ring: (room, ring)
    e = mv[0][1]
    _boundary_pair(d, lambda t: _move_to(t, 0, e, TIER_PEER1, 17))
    ps = d.prewait_stats
    assert launched == [] and ps.get("take_flip_reject", 0) == 1             # _check_flip: "is at ..., its move starts at ..."
    assert ps.get("aux_stale", 0) == 0 and ps.get("recheck_rows_reject", 0) == 0   # review a66d5746c (4): a take refusal is no key change


# ------------------------------------------------------------------------------------------------------------------------------------- case E: cpu_row changed
def test_a_cpu_row_taken_by_a_cpu_row_change_is_refused():
    def cpu_park(t, n1):
        e = _host_e(t, 0)[0]
        return [(0, e, TIER_HOST, int(t.slot_of[0][e]), TIER_CPU, 16)]

    d, mv, launched = _ring_world(cpu_park)
    cpu_e = lambda t: int(np.nonzero(np.asarray(t.tier_of[0]) == TIER_CPU)[0][0])
    _boundary_pair(d, lambda t: _move_to(t, 0, cpu_e(t), TIER_CPU, 16))  # a CPU expert's row became the planned destination row
    assert launched == [] and d.prewait_stats.get("recheck_rows_reject", 0) == 1


def test_a_cpu_row_change_in_another_layer_keeps_the_cpu_park():
    def cpu_park(t, n1):
        e = _host_e(t, 0)[0]
        return [(0, e, TIER_HOST, int(t.slot_of[0][e]), TIER_CPU, 16)]

    d, mv, launched = _ring_world(cpu_park)
    cpu_e = lambda t: int(np.nonzero(np.asarray(t.tier_of[2]) == TIER_CPU)[0][0])
    _boundary_pair(d, lambda t: _move_to(t, 2, cpu_e(t), TIER_CPU, 16))
    assert launched == [mv] and d.prewait_stats.get("aux_keep", 0) == 1


# ------------------------------------------------------------------------------------------------------------------------------------- partial ring (remap)
def test_a_ring_over_two_layers_keeps_the_moves_of_the_unchanged_layer():
    d, mv, launched = _ring_world(lambda t, n1: _one_park(t, n1, 0) + _one_park(t, n1, 1))
    _boundary_pair(d, lambda t: _move_to(t, 1, _host_e(t, 1)[1], TIER_PEER1, 17))
    assert launched == [[mv[0]]]
    assert d.prewait_stats.get("recheck_remap", 0) == 1 and d.prewait_stats.get("recheck_rows_reject", 0) == 0


# ------------------------------------------------------------------------------------------------------------------------------------- the room job
def _room_world(monkeypatch, layer):
    d = N._aux_driver(v100_room=True)
    t = d.executor.tables
    n1 = int((np.asarray(t.tier_of[0]) == TIER_PEER1).sum())
    L = int(np.asarray(t.tier_of).shape[0])
    d._caps = {(l, TIER_PEER1): n1 + 2 for l in range(L)}
    d.seat_of_tier = {TIER_PEER1: 0}
    d.external_seats = frozenset({0})   # formhp-opferkette-1110: this double's one partner is the room's partner (a V100 seat), not a 3080 stage of the lend chain
    d.room_victims = lambda: {layer: [1]}
    d.room_held = lambda: False
    d._replay_tick = True
    mv = _one_park(t, n1, layer)
    monkeypatch.setattr(sc.CascadeSwapDriver, "_plan_room_v100", lambda self, caps, cbl=None, launch=True, victims=None, lent=None: (list(mv), "out"))
    launched = []
    monkeypatch.setattr(sc.CascadeSwapDriver, "_launch_moves", lambda self, moves, kind: launched.append((list(moves), kind)) or True)
    return d, mv, launched


def test_a_room_job_survives_an_edit_of_another_layer(monkeypatch):
    d, mv, launched = _room_world(monkeypatch, 0)
    _boundary_pair(d, lambda t: _move_to(t, 4, _host_e(t, 4)[0], TIER_PEER1, 16))
    assert launched == [(mv, "out")] and d.prewait_stats.get("aux_stale", 0) == 0


def test_a_room_job_with_a_changed_layer_is_refused_whole(monkeypatch):
    d, mv, launched = _room_world(monkeypatch, 0)
    _boundary_pair(d, lambda t: _move_to(t, 0, _host_e(t, 0)[1], TIER_PEER1, 17))
    assert launched == [] and d.prewait_stats.get("recheck_rows_reject", 0) == 1


# ------------------------------------------------------------------------------------------------------------------------------------- case F: a partner gone
def test_a_partner_locked_out_or_held_is_a_key_event_never_kept_by_the_placement_rule():
    d, mv, launched = _ring_world(lambda t, n1: _one_park(t, n1, 0))

    def edit(t):
        _move_to(t, 5, _host_e(t, 5)[0], TIER_PEER1, 16)
        d.seats_off = frozenset({0})                                       # the seat died / was locked out together with a foreign edit

    _boundary_pair(d, edit)
    assert launched == []
    by = d.prewait_stats.get("aux_stale_by") or {}
    assert by.get("seats_off") == 1 and d.prewait_stats.get("aux_keep", 0) == 0


# ------------------------------------------------------------------------------------------------------------------------------------- results without moves
def _quiet(d):
    N._step(d)
    r = N._step(d)
    assert r is not None and r[1] is None and r[2] is None


def test_a_result_without_moves_is_kept_across_a_foreign_edit_and_revalidated_on_the_plan_thread():
    d = N._aux_driver()
    calls = []
    d._ring_compute = lambda caps, used: calls.append(1) or []
    _quiet(d)
    n0 = len(calls)
    t = d.executor.tables
    _move_to(t, 3, _host_e(t, 3)[0], TIER_PEER1, 16)
    r = d._aux_step()
    assert r is not None and r[0] is True                                   # this boundary is served by the kept result
    assert d._aux_fresh()                                                   # ... and the pair hand-over does not wait (pair_wait_aux)
    ps = d.prewait_stats
    assert ps.get("aux_stale", 0) == 0 and ps.get("aux_reval", 0) == 1
    N._wait_all(d)
    assert len(calls) == n0 + 1                                             # revalidated: computed once more on the new placement
    d._aux_step()
    assert d.__dict__["_aux"]["res"][0] == d._aux_key()
    N._close(d)


def test_work_created_by_a_foreign_edit_arrives_with_the_revalidation():
    d = N._aux_driver()
    t = d.executor.tables
    n1 = int((np.asarray(t.tier_of[0]) == TIER_PEER1).sum())
    d._caps = {(0, TIER_PEER1): n1 + 2}
    d.seat_of_tier = {TIER_PEER1: 0}
    work = {"mv": []}
    d._ring_compute = lambda caps, used: list(work["mv"])
    _quiet(d)
    work["mv"] = _one_park(t, n1, 0)                                         # the edit below leaves layer 0 short: the next computation parks
    _move_to(t, 7, _host_e(t, 7)[0], TIER_PEER1, 16)
    d._aux_step()
    N._wait_all(d)
    r = d._aux_step()
    assert r is not None and r[2] == work["mv"]
    N._close(d)


def test_mutant_switch_off_a_result_without_moves_goes_stale_and_the_boundary_waits(monkeypatch):
    _off(monkeypatch)
    d = N._aux_driver()
    _quiet(d)
    t = d.executor.tables
    _move_to(t, 3, _host_e(t, 3)[0], TIER_PEER1, 16)
    d._aux_step()
    assert d.prewait_stats.get("aux_stale", 0) == 1 and not d._aux_fresh()
    N._wait_all(d)
    N._close(d)


# ------------------------------------------------------------------------------------------------------------------------------------- deferred claim drop
def _drop_world(filled):
    d = N._aux_driver()
    d.skips = {}
    d.holder = {0: {5: 9}}
    d.store = types.SimpleNamespace(cpu={0: [types.SimpleNamespace(_reserve=True, _filled=filled) for _ in range(8)]}, open_rows=lambda l: set())
    d._aux_fx = ({"drops": [(0, 5, 9, "row pick")], "ring_grew": None, "ring_notes": []}, False)
    d._aux_apply_fx()
    return d


def test_a_deferred_drop_of_a_row_filled_meanwhile_keeps_the_claim():
    d = _drop_world(filled=True)
    assert d.holder == {0: {5: 9}} and d.prewait_stats.get("recheck_claim_kept") == 1


def test_a_deferred_drop_of_a_row_still_empty_drops_the_claim():
    d = _drop_world(filled=False)
    assert d.holder == {0: {}} and not d.prewait_stats.get("recheck_claim_kept")


def test_mutant_switch_off_drops_a_filled_row_claim(monkeypatch):
    _off(monkeypatch)
    d = _drop_world(filled=True)
    assert d.holder == {0: {}}


# ------------------------------------------------------------------------------------------------------------------------------------- the generation audit
def test_the_plan_threads_audit_confirms_a_writer_without_touch_and_bumps_the_generation():
    d = N._aux_driver()
    t = d.executor.tables
    k = d._aux_key()
    a1 = d._aux_rows_ref(k)[1]
    assert a1 is not None and a1[:2] == (id(t), (t.gen, 0))
    t.tier_of[2, 0] = (int(t.tier_of[2, 0]) + 1) % 3                       # a writer that does NOT touch
    a2 = d._aux_rows_ref(d._aux_key())[1]
    assert a2[:2] == a1[:2] and a2[2] != a1[2]
    g = t.gen
    res = lambda a: (k, True, None, None, {"audit": a})
    d._aux_audit_take(res(a1))
    d._aux_audit_take(res(a2))
    assert not d.prewait_stats.get("fp_gen_miss") and t.gen == g           # one differing audit is only a suspect (a writer between its edit and its touch)
    d._aux_audit_take(res(a2))
    assert d.prewait_stats.get("fp_gen_miss") == 1 and t.gen == g + 1      # confirmed: counted, the generation bumped so the key moves


def test_a_torn_copy_followed_by_the_writers_touch_is_never_counted():
    d = N._aux_driver()
    t = d.executor.tables
    a1 = d._aux_rows_ref(d._aux_key())[1]
    t.tier_of[2, 0] = (int(t.tier_of[2, 0]) + 1) % 3
    a_mid = d._aux_rows_ref(d._aux_key())[1]                                # copied between the edit and the touch
    t.touch()
    a3 = d._aux_rows_ref(d._aux_key())[1]
    for a in (a1, a_mid, a3, a3):
        d._aux_audit_take((None, True, None, None, {"audit": a}))
    assert not d.prewait_stats.get("fp_gen_miss")


def test_the_audit_is_invalid_when_a_writer_ran_after_the_hand_over():
    d = N._aux_driver()
    t = d.executor.tables
    k = d._aux_key()
    t.touch()
    assert d._aux_rows_ref(k)[1] is None


# ------------------------------------------------------------------------------------------------------------------------------------- instrument
def test_the_summary_names_the_new_counters():
    d = N._aux_driver()
    d.prewait_stats.update(aux_n=3, aux_keep=4, aux_reval=5, recheck_rows_reject=2, aux_refused=3, take_flip_reject=1, recheck_remap=1,
                           recheck_skip=9, recheck_claim_kept=6)
    txt = d._prewait_fmt()
    for k, n in (("aux_keep", 4), ("aux_reval", 5), ("recheck_remap", 1), ("recheck_skip", 9), ("recheck_claim_kept", 6)):
        assert f"{k}={n}" in txt, txt
    assert "recheck_reject=6[rows:2,live:3,flip:1]" in txt, txt               # the causes apart, the live refusal counted once (``refused=``)
    assert "auxkey_local=on" in txt and "aux_stale_by=[" in txt


def test_the_on_line_is_logged_once(caplog):
    import logging

    d = N._aux_driver()
    with caplog.at_level(logging.INFO, logger=sc.logger.name):
        N._settle_aux(d)
        d.ticks += 1
        d._plan()
        N._wait_all(d)
    N._close(d)
    assert sum("FORMHP-SWAP-AUXKEY on" in r.getMessage() for r in caplog.records) == 1


def test_the_key_cost_with_a_writer_at_every_boundary_on_the_bpfix_world_sizes(monkeypatch):
    """the load case of f2579097c: the generation moves at (almost) every boundary. Printed for the report (AUXKEY_US local / off); the switch-off form pays
    the whole-table crc at each of them."""
    import time

    import test_formhp_v100_bpfix_1106 as bp

    def world():
        ex = bp._world("full_v100_hot")
        d = bp._driver("full_v100_hot", ex)
        d._local_ok = lambda: True
        d.mailbox.vlanes = {}
        d.store = types.SimpleNamespace(cpu={l: list(range(120)) for l in range(48)}, open_rows=lambda l: frozenset())
        d.cpu_rows_claimed_any = lambda: True
        d.slot_bound_gen = lambda: (4, 100)
        d.jobs_done = 5
        return d

    def cost():
        d = world()
        t = d.executor.tables
        d._aux_key()
        t0 = time.perf_counter()
        for _ in range(300):
            t.touch()
            d._aux_key()
        return (time.perf_counter() - t0) / 300 * 1e6

    local = cost()
    _off(monkeypatch)
    off = cost()
    print(f"AUXKEY_US local={local:.1f} off={off:.1f}")
    assert local < off, (local, off)


# ------------------------------------------------------------------------------------------------------------------------------------- review a66d5746c (HOCH)
def _counting_compare(d):
    calls = []
    real = d._aux_rows_changed
    d._aux_rows_changed = lambda rows: calls.append(1) or real(rows)
    return calls


def test_the_row_compare_is_skipped_while_the_generation_stands():
    d, mv, launched = _ring_world(lambda t, n1: _one_park(t, n1, 0))
    calls = _counting_compare(d)
    _boundary_pair(d, lambda t: None)                                       # no writer between the plan thread's copy and the take
    assert launched == [mv]
    assert calls == [] and d.prewait_stats.get("recheck_skip", 0) == 1      # O(1): no row compare (mutant "compare at the same generation" -> red)


def test_a_moved_generation_compares_once_per_take():
    d, mv, launched = _ring_world(lambda t, n1: _one_park(t, n1, 0))
    calls = _counting_compare(d)
    _boundary_pair(d, lambda t: _move_to(t, 5, _host_e(t, 5)[0], TIER_PEER1, 16))
    assert launched == [mv] and len(calls) == 1 and not d.prewait_stats.get("recheck_skip")


def test_an_untouched_writer_is_left_to_the_live_check_and_the_audit():
    """the known price of the O(1) skip (the key had the same one): a writer WITHOUT touch is not seen by the row compare -- the live check still refuses an
    occupied home, the plan thread's audit names the writer"""
    d, mv, launched = _ring_world(lambda t, n1: _one_park(t, n1, 0))
    _boundary_pair(d, lambda t: _move_to(t, 0, _host_e(t, 0)[1], TIER_PEER1, 16, touch=False))
    assert launched == [] and d.prewait_stats.get("aux_refused", 0) == 1 and d.prewait_stats.get("recheck_skip", 0) == 1


def test_the_row_compare_cost_over_48_layers_is_documented():
    """documented, not bounded hard (build machine is not the rig): the take's row compare over 48 touched layers x 512 experts with a moved generation
    (review a66d5746c: 422 us with three array_equal per layer, 37 us vectorised)"""
    import time

    from flliper.srt.layers.moe.formhp_swaps import TierTables

    d = N._aux_driver()
    t = TierTables.initial(48, 512, {TIER_HOST: 128, TIER_PEER1: 128, 2: 128, TIER_CPU: 128})
    d.executor.tables = t
    idx = np.arange(48, dtype=np.int64)
    rows = {"idx": idx, "tier": np.asarray(t.tier_of)[idx].copy(), "slot": np.asarray(t.slot_of)[idx].copy(), "cpu": np.asarray(t.cpu_row)[idx].copy(),
            "gen": d._tables_gen_key()}
    ring = [(l, 0, TIER_HOST, 0, TIER_CPU, 200) for l in range(48)]
    t.touch()                                                                # the generation moved: the compare runs
    d._aux_fx = ({"rows": rows, "ring_notes": []}, False)
    d._aux_recheck_rows(None, ring)
    n = 200
    t0 = time.perf_counter()
    for _ in range(n):
        d._aux_recheck_rows(None, ring)
    us = (time.perf_counter() - t0) / n * 1e6
    rows["gen"] = d._tables_gen_key()                                        # ... and the O(1) skip
    t1 = time.perf_counter()
    for _ in range(n):
        d._aux_recheck_rows(None, ring)
    us_skip = (time.perf_counter() - t1) / n * 1e6
    print(f"RECHECK_US layers=48 compare={us:.1f} skip={us_skip:.1f}")
    assert us < 5000.0 and us_skip < us
