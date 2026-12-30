# SPDX-License-Identifier: Apache-2.0
"""formhp-ringgpu-1107 (CPU): the ring parks the coldest expert of a card short of spares on a FREE GPU home first (fastest card first, tier_rank_keys), on the CPU row only
when no GPU has a free home (named line); the rule.

* a 5090 short of spares + free V100 homes (and the 5090's own ring homes untouched) -> no CPU destination, the home is the fastest free tier's;
* all GPU homes full -> CPU row, named line with the homes per tier, counted as physics (AT_PHYSICS);
* mutant "CPU first" -> red in the same checker;
* the cells of the ring job: GPU home (tier, home, no row), CPU (CPU, no slot, row); the admission bounds the DOWN items per seat;
* a partner card's expert still parks on the CPU row (no card-to-card path in this tree), named ``no_path`` and counted apart;
* the rank source is tier_rank_keys; a tier without a rate goes last and is named; FE ``ring-park``.
"""
from __future__ import annotations

import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest

from flliper.srt import feature_effect as fe
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

L = 2
T3080, T4, T5 = 1, 4, 5          # a 3080 (fast), the x16, the x4
E = 12


def _drv(have, links=None, spares=None):
    """tier_of: experts 0..5 on the 5090 (heat = id), 6..8 on the 3080, 9..10 x16, 11 x4; ``have`` = spare homes per tier and layer; ``spares[(l, tier)]`` = home numbers"""
    tier_of = np.zeros((L, E), np.int32)
    tier_of[:, 6:9], tier_of[:, 9:11], tier_of[:, 11] = T3080, T4, T5
    slot_of = np.tile(np.arange(E, dtype=np.int32), (L, 1))
    heat = np.tile(np.arange(E, dtype=float), (L, 1))
    rows = {"n": 0}

    def cpu_row_for(l, e, taken):
        rows["n"] += 1
        return 500 + rows["n"], False

    spares = spares or {}

    def _spares(l, tier, taken=None):
        return list(spares.get((l, tier), list(range(100, 100 + int(have[tier][l])))))

    return types.SimpleNamespace(
        settings=types.SimpleNamespace(ring_slots=2),
        executor=types.SimpleNamespace(tables=types.SimpleNamespace(tier_of=tier_of, slot_of=slot_of), heat=heat, cfg=types.SimpleNamespace(pinned={}),
                                       peer_link_gbs=links if links is not None else {T3080: 20.45, T4: 11.1, T5: 3.3}),
        seat_of_tier={T3080: 1, T4: 2, T5: 3},
        _ring_ewma={},
        _spare_counts=lambda tier: np.asarray(have[tier], np.int64),
        _spares=_spares,
        _cpu_row_for=cpu_row_for,
    )


@pytest.fixture(autouse=True)
def _clean():
    for k in sc.RING_PARK:
        sc.RING_PARK[k] = 0
    sc._RING_PARK_SAID.clear()
    fe.reset_for_tests()
    fe._FEATURES.pop(sc.RING_PARK_FE, None)
    yield
    fe._FEATURES.pop(sc.RING_PARK_FE, None)


def _moves(d, book=True, **kw):
    mv = sc.CascadeSwapDriver._ring_moves(d, lambda seat: True, kw.get("admit_down", lambda seat: True))
    if book:
        sc._ring_book(d._ring_notes)       # the parks are counted when the job LAUNCHES (here: the test plays the launch)
    return mv


def test_a_full_5090_with_free_v100_homes_parks_on_the_fastest_free_gpu_home_never_the_cpu():
    # the 5090 keeps 0 spares (seed 2 -> needs 2 per layer); the 3080 is at its seed, the x16 has 3 free above the seed, the x4 2
    have = {TIER_HOST: [0, 0], T3080: [2, 2], T4: [5, 5], T5: [4, 4]}
    d = _drv(have)
    mv = _moves(d)
    assert len(mv) == 4 and all(m[2] == TIER_HOST for m in mv)
    assert all(m[4] in (T4, T5) and m[4] != TIER_CPU for m in mv)            # NO CPU destination
    assert {m[4] for m in mv} == {T4}                                         # the fastest card with free homes (the 3080 has none above its seed): the x16
    assert [m[1] for m in mv if m[0] == 0] == [0, 1]                          # the COLDEST experts of the 5090 (heat = id)
    assert len({(m[0], m[4], m[5]) for m in mv}) == 4                         # every parked expert has its OWN home
    assert sc.RING_PARK["gpu"] == 4 and sc.RING_PARK["cpu"] == 0


def test_the_fastest_card_first_and_the_next_one_when_it_runs_out():
    have = {TIER_HOST: [0, 2], T3080: [3, 2], T4: [2, 2], T5: [4, 2]}        # layer 0: the 3080 has 1 free above the seed, the x16 0, the x4 2
    d = _drv(have)
    mv = [m for m in _moves(d) if m[0] == 0]
    assert [m[4] for m in mv] == [T3080, T5]                                  # 3080 (20.45) first, then the x4 (the x16 has none above its seed)
    assert sc.RING_PARK["cpu"] == 0


def test_all_gpu_homes_full_parks_on_the_cpu_row_with_a_named_line(caplog):
    caplog.set_level(logging.INFO)
    have = {TIER_HOST: [0, 0], T3080: [2, 2], T4: [2, 2], T5: [2, 2]}        # every partner at its seed: no free home
    d = _drv(have)
    mv = _moves(d)
    assert len(mv) == 4 and all(m[4] == TIER_CPU for m in mv) and [m[5] for m in mv] == [501, 502, 503, 504]
    assert "FORMHP-SWAP-RING-PARK cpu" in caplog.text and "no GPU has a free home" in caplog.text and "free homes per tier" in caplog.text
    # formhp-ringfill-1111: the registry carries the home fill's gate census as well (fill_gate_room / fill_gate_lent / fill_runs), all zero here -- this plan
    # passes no admit_fill, so the fill's gate is never asked
    assert sc.RING_PARK == {"gpu": 0, "cpu": 4, "cpu_free": 0, "cpu_reserved": 0, "cpu_no_path": 0, "cpu_no_path_free": 0, "fill": 0, "relay": 0,
                            "fill_gate_room": 0, "fill_gate_lent": 0, "fill_runs": 0}
    v, why, extra = sc._ring_park_verdict(fe._FEATURES[sc.RING_PARK_FE], 60.0)
    assert v == "AT_PHYSICS" and "ring_cpu_parks_per_min=4.00" in extra


def test_mutant_cpu_first_is_red_in_the_same_checker(monkeypatch):
    """the checker: with a free GPU home anywhere, no move may have a CPU destination"""
    have = {TIER_HOST: [0, 0], T3080: [2, 2], T4: [5, 5], T5: [4, 4]}

    def checker(mv, have):
        free = any(max(0, have[u][l] - 2) > 0 for u in (T3080, T4, T5) for l in range(L))
        return not (free and any(m[2] == TIER_HOST and m[4] == TIER_CPU for m in mv))

    assert checker(_moves(_drv(have)), have)
    monkeypatch.setattr(sc, "_ring_park_order", lambda drv, tiers: [])        # mutant: no GPU target is ever considered ("CPU first")
    assert not checker(_moves(_drv(have)), have)
    v, _w, _x = sc._ring_park_verdict(fe._FEATURES[sc.RING_PARK_FE], 60.0)
    assert v == "IMPL_GAP"                                                    # ... and the FE says so (free homes existed)


def test_the_admission_bounds_the_down_items_per_seat():
    have = {TIER_HOST: [0, 0], T3080: [2, 2], T4: [9, 9], T5: [4, 4]}
    used = {}

    def admit_down(seat):
        used[seat] = used.get(seat, 0) + 1
        return seat != 2 or used[seat] <= 1                                   # the x16's seat (2) takes ONE item per job

    mv = _moves(_drv(have), admit_down=admit_down)
    by = {}
    for m in mv:
        by[m[4]] = by.get(m[4], 0) + 1
    assert by.get(T4) == 1 and by.get(T5) == 3                                # the rest went to the next free card, none to the CPU


def test_a_partner_cards_expert_still_parks_on_the_cpu_row_named_no_path(caplog):
    caplog.set_level(logging.INFO)
    have = {TIER_HOST: [2, 2], T3080: [1, 2], T4: [6, 6], T5: [4, 4]}        # the 3080 is short on layer 0; the x16 / x4 have free homes
    mv = _moves(_drv(have))
    assert len(mv) == 1 and mv[0][2] == T3080 and mv[0][4] == TIER_CPU        # the 3080's coldest -> CPU row (no card-to-card path here)
    assert sc.RING_PARK["cpu_no_path"] == 1 and sc.RING_PARK["cpu_no_path_free"] == 1
    assert "DEFECT" in caplog.text and "peer relay" in caplog.text          # formhp-nocpu-1108: without the relay's admission (no admit_fill here) it is a gap
    v, why, extra = sc._ring_park_partner_verdict(fe._FEATURES[sc.RING_PARK_PARTNER_FE], 60.0)       # its OWN verdict (review M4)
    assert v == "IMPL_GAP" and "with_free_gpu_home=1" in extra
    assert sc.RING_PARK_FE not in fe._FEATURES or sc._ring_park_verdict(fe._FEATURES[sc.RING_PARK_FE], 60.0)[0] == "OK"   # the 5090 verdict is not held at IMPL_GAP by it


def test_the_rank_source_is_tier_rank_keys_and_a_tier_without_a_rate_goes_last_named(caplog):
    caplog.set_level(logging.WARNING)
    d = _drv({TIER_HOST: [0, 0], T3080: [9, 9], T4: [9, 9], T5: [9, 9]}, links={T4: 11.1, T5: 3.3})   # the 3080 has no rate
    assert sc._ring_park_order(d, [T3080, T4, T5]) == [T4, T5, T3080]
    assert "RANK-MISSING" in caplog.text
    d2 = _drv({TIER_HOST: [0, 0], T3080: [9, 9], T4: [9, 9], T5: [9, 9]}, links={T3080: 3.3, T4: 20.0, T5: 11.1})   # swapped rates: the order follows the rates, not the names
    assert sc._ring_park_order(d2, [T3080, T4, T5]) == [T4, T5, T3080]
    import inspect

    assert "tier_rank_keys(" in inspect.getsource(sc._ring_park_order)


def _real_driver(spare_t4=3, seed=2):
    """a real CascadeSwapDriver (the room tests' stub) with a short 5090 and free x16 homes, _launch captured"""
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import test_formhp_v100_room_1106 as TR

    d = TR._driver(host_rows=4)
    d.settings.ring_slots = seed
    d.add_spare_slots(TR.T4, [spare_t4, spare_t4])
    d.executor.peer_link_gbs = {TR.T4: 11.1, TR.T5: 3.3}
    d._idle = False
    d._ring_ewma = {}
    d.launched = []
    d._launch = lambda job: d.launched.append(job)
    d._cpu_row_for = lambda l, e, taken: (50 + int(e), False)
    return d, TR


def test_the_real_ring_job_carries_gpu_cells_and_cpu_cells_passes_check_flip_and_books_at_the_launch():
    d, TR = _real_driver()
    caps = {"down": 8, "up": 8, "bdown": 0, "bup": 0}
    used = {s_: dict.fromkeys(caps, 0) for s_ in d.seat_of_tier.values()}
    assert sc.CascadeSwapDriver._ring_moves(d, lambda seat: True, lambda seat: True) and sc.RING_PARK["gpu"] == 0      # PLANNING books nothing (review M1)
    d._ring_notes = []
    assert sc.CascadeSwapDriver._plan_ring(d, caps, used) is True
    job = d.launched[-1]
    assert job.ring and job.flip
    dsts = {(m[0], m[1]): m[4] for m in job.moves}
    assert TR.T4 in dsts.values() and TIER_CPU in dsts.values()                          # a mixed job: GPU homes (1 free above the seed per layer) and CPU rows
    cells = job.ring_cells.tolist()
    for (l, e, st_, sa, dt, da) in job.moves:
        assert ([l, e, TIER_CPU, sc.NO_SLOT, da] if dt == TIER_CPU else [l, e, dt, da, sc.NO_ROW]) in cells
    d._check_flip(job.moves)                                                              # every destination unreferenced, every source the live home
    assert sc.RING_PARK["gpu"] == sum(1 for m in job.moves if m[4] == TR.T4)                       # booked at the launch ...
    assert sc.RING_PARK["cpu"] == sum(1 for m in job.moves if m[4] == TIER_CPU and m[2] == TIER_HOST)       # ... the 5090's CPU parks
    assert sc.RING_PARK["cpu_no_path"] == sum(1 for m in job.moves if m[4] == TIER_CPU and m[2] != TIER_HOST)   # ... and the partners' own (the ladder's PP_HOST_COPY)


def test_b1_the_room_share_is_used_while_no_room_is_held_or_due_and_reserved_when_one_is(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    from flliper.srt import formhp_v100_room as vr

    monkeypatch.setitem(vr.RESERVE, "room_by_tier", {T4: 3})                              # the x16 keeps 3 homes per layer for the room (here: all of its free ones)
    have = {TIER_HOST: [0, 0], T3080: [2, 2], T4: [5, 5], T5: [2, 2]}                    # x16: 3 free above the seed
    d = _drv(have)
    d.room_now = lambda: False
    assert {m[4] for m in _moves(d)} == {T4} and sc.RING_PARK["cpu"] == 0              # no room held or due: the reserve's homes ARE free for parking
    for k in sc.RING_PARK:
        sc.RING_PARK[k] = 0
    fe.reset_for_tests()
    d2 = _drv(have)
    d2.room_now = lambda: True                                                           # a room is held ...
    assert {m[4] for m in _moves(d2)} == {T4} and sc.RING_PARK["cpu"] == 0              # formhp-nocpu-1108: ... its reserve's free homes are HOMES (default)
    for k in sc.RING_PARK:
        sc.RING_PARK[k] = 0
    fe.reset_for_tests()
    monkeypatch.setenv("FLLIPER_FORMHP_RING_RESERVE_IS_HOME", "0")                      # the old rule (bisect only): the share is reserved while a room is held
    mv = _moves(d2)
    assert all(m[4] == TIER_CPU for m in mv) and sc.RING_PARK["cpu_reserved"] == 4 and sc.RING_PARK["cpu_free"] == 0
    assert "RESERVED" in caplog.text
    v, why, extra = sc._ring_park_verdict(fe._FEATURES[sc.RING_PARK_FE], 60.0)
    assert v == "IMPL_GAP" and "RESERVED" in why and v != "AT_PHYSICS"                   # honest: homes were free, only reserved (review B1b)


def test_m3_a_seat_under_a_nack_hold_is_skipped_for_that_layer_only():
    have = {TIER_HOST: [0, 0], T3080: [2, 2], T4: [5, 5], T5: [4, 4]}
    d = _drv(have)
    d._v100_held = lambda l, u: (l, u) == (0, T4)                                        # the x16 refused a LAND in layer 0
    mv = _moves(d)
    assert {m[4] for m in mv if m[0] == 0} == {T5} and {m[4] for m in mv if m[0] == 1} == {T4}
    assert sc.RING_PARK["cpu"] == 0


def test_m2_the_park_structures_are_lazy_and_the_order_is_cached(monkeypatch):
    calls = []
    real = sc._ring_park_order
    monkeypatch.setattr(sc, "_ring_park_order", lambda drv, tiers: calls.append(1) or real(drv, tiers))
    have = {TIER_HOST: [2, 2], T3080: [2, 2], T4: [5, 5], T5: [4, 4]}                  # the 5090 is complete: nobody needs a home
    d = _drv(have)
    assert _moves(d, book=False) == [] and calls == []                                  # nothing was built (no order, no free-home dict, no room check)
    have2 = {TIER_HOST: [0, 0], T3080: [2, 2], T4: [5, 5], T5: [4, 4]}
    d2 = _drv(have2)
    _moves(d2, book=False)
    _moves(d2, book=False)
    assert len(calls) == 2                                                               # asked per plan ...
    import inspect

    assert "_ring_park_cache" in inspect.getsource(real)                                 # ... but computed once: cached on the driver per (tiers, link rates)
    from flliper.srt import formhp_topology as topo

    n = []
    monkeypatch.setattr(topo, "tier_rank_keys", lambda link: n.append(1) or {t: 1.0 / g for t, g in link.items()})
    monkeypatch.setattr(sc, "_ring_park_order", real)
    d3 = _drv(have2)
    sc._ring_park_order(d3, [T3080, T4, T5])
    sc._ring_park_order(d3, [T3080, T4, T5])
    assert len(n) == 1


def test_m4_one_on_line_per_boot_and_the_benefit_measure_in_the_verdict(caplog):
    caplog.set_level(logging.INFO)
    have = {TIER_HOST: [0, 0], T3080: [2, 2], T4: [5, 5], T5: [4, 4]}
    _moves(_drv(have))
    _moves(_drv(have))
    assert caplog.text.count("FORMHP-SWAP-RING-PARK ON") == 1
    fe.register("cold-source", "lent_uniq", 0.0, 0.0, lower_is_better=True)
    for v in (8.0, 9.0, 10.0):
        fe.observe("cold-source", v, key="reserve_uniq")
    v, why, extra = sc._ring_park_verdict(fe._FEATURES[sc.RING_PARK_FE], 60.0)
    assert "cold_reserve_uniq_p50=9" in extra and v == "OK"
    fe._FEATURES.pop("cold-source", None)


def test_minor_the_admission_counts_only_a_down_item_that_has_a_home():
    have = {TIER_HOST: [0, 0], T3080: [2, 2], T4: [5, 5], T5: [2, 2]}
    d = _drv(have, spares={(0, T4): [], (1, T4): []})                                    # free count says 3 but no spare home is NAMED
    asked = []
    mv = _moves(d, admit_down=lambda seat: asked.append(seat) or True)
    assert asked == [] and all(m[4] == TIER_CPU for m in mv)                             # the seat was never charged for an item that had no home


def test_without_an_admission_there_is_no_gpu_parking_never_unlimited():
    have = {TIER_HOST: [0, 0], T3080: [2, 2], T4: [5, 5], T5: [4, 4]}
    mv = sc.CascadeSwapDriver._ring_moves(_drv(have), lambda seat: True)               # admit_down=None
    assert all(m[4] == TIER_CPU for m in mv)
