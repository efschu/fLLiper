# SPDX-License-Identifier: Apache-2.0
"""formhp-cascade-api-1107: the cascade's public surface for the V100 seat's grow-victim target (it read private fields / module state), and a real defect.

(a) partner_free_homes_by_layer() -> {(layer, tier): free homes}; (b) room_job_state() -> RoomJobState(inflight, due, plans_done, job_id, staged, staging_ms); (b2) ring_landing_slots_by_layer() -> {(layer, tier): kept spares}; (c) room_moves / return_moves take
``caps_by_layer_tier`` as a PARAMETER (None = as before), _plan_room_v100 carries a VictimSet's ``.caps`` through; (d) a tier that became STATIC is no room tier:
after a SEAT-OFF the room job went on planning to the dead seat; (e) STATS["out_launched"] counted where an out job is launched. CPU only."""

from __future__ import annotations

import os
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import formhp_v100_room as vr  # noqa: E402
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_direct as sd  # noqa: E402
from flliper.srt.layers.moe.expert_heat_migration import STATIC_CLASS, tier_class_table  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

D = sc.CascadeSwapDriver
L, E = 4, 20
T4, T5 = 4, 5                                       # the two external (V100-class) partner tiers; seats 2 / 3


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv(sc.SEAT_OFF_ENV, raising=False)
    monkeypatch.delenv(sc.STATIC_SEATS_ENV, raising=False)
    yield


def _driver(static=(), t3080_free=2):
    d = object.__new__(D)
    tier_of = np.zeros((L, E), np.int32)              # everything on the host ...
    slot_of = np.tile(np.arange(E, dtype=np.int32), (L, 1))
    tier_of[:, 10:14] = T4                              # ... except four experts per layer on each V100 tier
    tier_of[:, 14:18] = T5
    tier_of[:, 18], slot_of[:, 18] = 1, 0              # formhp-opferkette-1110: one expert on each 3080 (the chain's stage 1 gives its coldest to the x16 when it is full)
    tier_of[:, 19], slot_of[:, 19] = 2, 0
    d.executor = types.SimpleNamespace(tables=types.SimpleNamespace(tier_of=tier_of, slot_of=slot_of), heat=np.tile(np.arange(E, dtype=float), (L, 1)),
                                       cfg=types.SimpleNamespace(pinned={}, tier_class=tuple(tier_class_table(4, static))), ladder_tiers=(T4, T5),
                                       tuner=types.SimpleNamespace(tier_class={}), v100_hold={})
    d.settings = types.SimpleNamespace(ring_slots=2)
    d.seat_of_tier = {1: 0, 2: 1, T4: 2, T5: 3}
    d.external_seats = frozenset({2, 3})              # formhp-opferkette-1110: the V100 seats are external; tiers 1 / 2 are the 3080s = stage 1 of the lend chain
    d.skips, d.jobs_done, d.v100_room = {}, 0, True
    d.room_tiers = (T4, T5)
    d.room_lent, d.seats_off = {}, frozenset()
    d.IDLE_STATE = d.IDLE
    d.state, d.job, d.disabled = d.IDLE, None, None
    d._in_commit = d._commit_dirty = False
    d._prerow = None
    d._cancel = False
    d._bg_error = d._up_error = None
    d._prerow_drop = lambda why: None
    d._plan_cancel = lambda: None
    d._up_idle = lambda: True
    d._flip_on = lambda: True
    d.room_now = lambda: False
    free = {0: 3, 1: int(t3080_free), 2: int(t3080_free), T4: 6, T5: 5}
    d._spare_counts = lambda tier: np.full(L, free.get(int(tier), 0), np.int64)
    d._spares = lambda l, t: list(range(100, 100 + free.get(int(t), 0)))
    d._victims = {0: [0, 1], 2: [3]}
    d.room_victims = lambda: d._victims
    launched = []
    d.next_job, d.ticks = 1, 0
    d._launch = lambda job: launched.append((job.room, list(job.moves)))
    d.launched = launched
    return d


# ---- (a) / (b) ------------------------------------------------------------------------------------------------------------------------------
def test_free_homes_by_layer_are_the_per_layer_form_and_skip_static_tiers():
    d = _driver()
    got = d.partner_free_homes_by_layer()
    assert got[(0, T4)] == 6 - 2 and got[(3, T5)] == 5 - 2 and (0, 1) not in got          # tiers 1 / 2 have nothing above the ring seed (2 - 2)
    assert sum(v for (l, t), v in got.items() if t == T4) == L * 4 == d.partner_free_homes()[T4]
    ds = _driver(static=(3,))                                                              # seat 3 (tier 5) STATIC
    assert all(t != T5 for (_l, t) in ds.partner_free_homes_by_layer())


def test_room_job_state_says_inflight_due_and_plans_done():
    d = _driver()
    st = d.room_job_state()
    inflight, due, n = st.inflight, st.due, st.plans_done
    assert (inflight, n) == (False, 0) and due is True                                     # victims on the host, free V100 homes
    d._victims = {}
    assert d.room_job_state()[1] is False
    d.job, d.state = types.SimpleNamespace(room="out"), d.STAGING_UP
    assert d.room_job_state()[0] is True
    d._plans_done = 7
    assert d.room_job_state()[2] == 7
    d.v100_room = False
    assert d.room_job_state()[1] is False


def test_room_job_state_carries_the_job_id_and_the_staging_progress():
    d = _driver()
    st = d.room_job_state()
    assert (st.job_id, st.staged, st.staging_ms) == (-1, 0, 0.0)                           # no job: no id, no progress
    job = types.SimpleNamespace(room="out", id=41, staged=[], stage_down_ms=0.0, stage_up_ms=0.0)
    d.job, d.state = job, d.STAGING_DOWN
    a = d.room_job_state()
    assert (a.inflight, a.job_id, a.staged, a.staging_ms) == (True, 41, 0, 0.0)
    job.staged.extend([(4, 0, 1, object()), (4, 1, 2, object())])
    job.stage_down_ms = 1.5
    job.stage_up_ms = 0.5
    b = d.room_job_state()
    assert (b.job_id, b.staged, b.staging_ms) == (41, 2, 2.0)                              # same job, progress moved
    d.job = types.SimpleNamespace(room="out", id=42, staged=[], stage_down_ms=0.0, stage_up_ms=0.0)
    assert d.room_job_state().job_id == 42                                                 # a new id = a new job
    d.state = d.IDLE
    assert d.room_job_state().job_id == -1 and d.room_job_state().inflight is False
    assert tuple(d.room_job_state())[:3] == (False, True, 0)                               # the first three keep their index


def test_ring_landing_slots_are_the_seed_and_the_adaptive_target_and_skip_static_tiers(monkeypatch):
    monkeypatch.setattr(sc, "_ring_adapt_on", lambda: True)
    d = _driver()
    got = d.ring_landing_slots_by_layer()
    assert got[(0, TIER_HOST)] == 2 and got[(3, T5)] == 2 and len(got) == L * (1 + 4)       # host + four swapping tiers, every layer, the seed
    d._ring_ewma = {(1, T4): 4.2, (2, T5): 0.0, (9, T4): 7.0}                                # (9, ..): a layer that does not exist is ignored
    got = d.ring_landing_slots_by_layer()
    assert got[(1, T4)] == sc._ring_target(4.2, 2, True) == 6 and got[(0, T4)] == 2 and got[(2, T5)] == 2 and (9, T4) not in got
    monkeypatch.setattr(sc, "_ring_adapt_on", lambda: False)
    assert d.ring_landing_slots_by_layer()[(1, T4)] == 2                                    # adaptation off: the seed
    monkeypatch.setattr(sc, "_ring_adapt_on", lambda: True)
    ds = _driver(static=(3,))                                                              # seat 3 (tier 5) STATIC: never a ring card
    assert all(t != T5 for (_l, t) in ds.ring_landing_slots_by_layer())
    d.settings.ring_slots = 0
    assert d.ring_landing_slots_by_layer() == {}


# ---- (c) caps_by_layer_tier as a parameter -------------------------------------------------------------------------------------------------
def _world():
    tier_of = np.zeros((2, 8), np.int32)
    slot_of = np.tile(np.arange(8, dtype=np.int32), (2, 1))
    return tier_of, slot_of


def test_room_moves_caps_by_layer_tier_limit_each_cell_and_none_is_as_before():
    tier_of, slot_of = _world()
    victims = {0: [0, 1, 2], 1: [3]}
    spares = lambda l, t: [50, 51, 52, 53]                                                 # noqa: E731
    base = vr.room_moves(tier_of, slot_of, victims, None, (T4,), spares, {T4: 10})
    assert len(base) == 4
    cap = {(0, T4): 1, (1, T4): 5}                                                          # layer 0 may take ONE move to tier 4, layer 1 up to five
    got = vr.room_moves(tier_of, slot_of, victims, None, (T4,), spares, {T4: 10}, caps_by_layer_tier=cap)
    assert [m[0] for m in got].count(0) == 1 and [m[0] for m in got].count(1) == 1 and cap == {(0, T4): 0, (1, T4): 4}
    # a cell ABSENT from the caps takes none (formhp-growlane-1107 semantics: the caps name the places above the room's share)
    assert vr.room_moves(tier_of, slot_of, victims, None, (T4,), spares, {T4: 10}, caps_by_layer_tier={(0, T4): 3}) and \
        all(m[0] == 0 for m in vr.room_moves(tier_of, slot_of, victims, None, (T4,), spares, {T4: 10}, caps_by_layer_tier={(0, T4): 3}))
    got0 = vr.room_moves(tier_of, slot_of, victims, None, (T4, T5), spares, {T4: 10, T5: 10}, caps_by_layer_tier={(0, T4): 0, (0, T5): 5})
    assert {m[4] for m in got0 if m[0] == 0} == {T5}                                         # the capped cell is skipped, the next tier takes it


def test_return_moves_take_the_same_limit():
    tier_of, slot_of = _world()
    tier_of[0, :3] = T4
    lent = {(0, 0): T4, (0, 1): T4, (0, 2): T4}
    got = vr.return_moves(tier_of, slot_of, lent, None, lambda l: [9, 8, 7], {T4: 5}, caps_by_layer_tier={(0, T4): 2})
    assert len(got) == 2
    assert len(vr.return_moves(tier_of, slot_of, lent, None, lambda l: [9, 8, 7], {T4: 5})) == 3


def test_plan_room_v100_carries_a_victim_sets_caps_through_a_copy(monkeypatch):
    from flliper.srt import formhp_lend_cascade as lc   # formhp-opferkette-1110: the lend chain plans the victims; the caps are its ``cell_caps`` (the places of a cell)

    d = _driver()
    seen = {}
    real = lc.plan_cascade

    def spy(*a, **k):
        seen["caps"] = k.get("cell_caps")
        return real(*a, **k)

    monkeypatch.setattr(lc, "plan_cascade", spy)
    vs = sc._RoomVictims({0: [0, 1], 2: [3]})
    vs.caps = {(0, T4): 1, (0, T5): 1}
    d.room_victims = lambda: vs
    assert D._plan_room_v100(d, {"down": 8, "up": 8}) is True
    assert seen["caps"] == {(0, T4): 1, (0, T5): 1} and seen["caps"] is not vs.caps          # a COPY of the producer's caps
    kind, moves = d.launched[-1]
    assert kind == "ladder" and {m[0] for m in moves} == {0}                                  # only layer 0 has places (a cell the set does not name has none)
    assert vs.caps == {(0, T4): 1, (0, T5): 1}                                               # the producer's dict was not consumed
    d.room_victims = lambda: {0: [0, 1], 2: [3]}                                             # a plain dict: no caps, every free home counts (3080 homes first)
    d.launched.clear()
    assert D._plan_room_v100(d, {"down": 8, "up": 8}) is True
    assert d.launched[-1][0] == "out" and {m[4] for m in d.launched[-1][1]} <= {1, 2}


def test_room_victims_now_keeps_caps():
    d = _driver()
    vs = sc._RoomVictims({1: [2]})
    vs.caps = {(1, T4): 3}
    d.room_victims = lambda: vs
    got = D._room_victims_now(d)
    assert dict(got) == {1: [2]} and got.caps == {(1, T4): 3}
    d.room_victims = lambda: {1: [2]}
    assert D._room_victims_now(d).caps is None


# ---- (d) a STATIC tier is no room tier ----------------------------------------------------------------------------------------------------
def test_after_a_seat_off_the_room_job_plans_nothing_to_the_dead_seat():
    # formhp-opferkette-1110: the chain's first stage is the 3080s; the V100 tier is reached only through a full 3080's displaced expert (kind ladder), so the 3080s are full here
    d = _driver(t3080_free=0)
    assert D._plan_room_v100(d, {"down": 8, "up": 8}) is True
    assert d.launched[-1][0] == "ladder" and {m[4] for m in d.launched[-1][1]} == {T4}      # before: the first V100 stage (x16, tier 4) takes the displaced 3080 experts
    d.launched.clear()
    d.job, d.state = types.SimpleNamespace(id=1), d.STAGING_UP
    d._done = threading.Event()
    d._done.set()
    d._tick_ev = threading.Event()
    try:
        _lanes = sd.DirectLanes({0: {l: {"w13": (16, 8)} for l in range(L)}}, write=lambda *a: None, read=lambda *a: None, fence=lambda s: None,
                                sync=lambda x: None)
        _lanes._layout(2, 0)
    except sd.SeatLaneError as exc:
        d._disable(exc)                                                                     # seat 2 = tier 4 locked out
    assert d.disabled is None and d.seats_off == frozenset({2})
    assert d.room_tiers == (T5,) and d.executor.ladder_tiers == (T5,) and D.room_tiers_live(d) == (T5,)
    d._victims = {0: [0, 1], 2: [3]}
    assert D._plan_room_v100(d, {"down": 8, "up": 8}) is True
    assert {m[4] for m in d.launched[-1][1]} == {T5}                                         # the live tier only
    assert d.partner_free_homes() == {1: 0, 2: 0, T5: L * 3}                                 # and its free homes are nobody's target any more
    assert all(t != T4 for (_l, t) in d.partner_free_homes_by_layer())
    d2 = _driver()                                                                            # free 3080 homes: the victims never reach a V100 at all
    assert D._plan_room_v100(d2, {"down": 8, "up": 8}) is True
    assert d2.launched[-1][0] == "out" and {m[4] for m in d2.launched[-1][1]} <= {1, 2}


def test_a_tier_static_from_the_boot_is_no_room_tier_and_the_lent_on_a_dead_seat_stay():
    d = _driver(static=(2,), t3080_free=0)                                                     # seat 2 (tier 4): swaps=0; the 3080s are full
    assert D.room_tiers_live(d) == (T5,)
    assert D._plan_room_v100(d, {"down": 8, "up": 8}) is True and {m[4] for m in d.launched[-1][1]} == {T5}
    d.launched.clear()
    d._victims = {}
    d.executor.heat[:, 14:20] = 0.0                                                            # (backheat-1110 A1b: a HOT resident of the LIVE seat T5 is a one-way candidate too; cold here (7xc5b: also the opferkette 3080 residents, columns 18-19): this test is about the dead seat)
    d.room_lent = {(0, 10): T4}                                                                # lent onto the dead seat
    assert D._room_due(d) is False and D._plan_room_v100(d, {"down": 8, "up": 8}) is False    # nothing is brought back from / to a dead seat
    d.room_lent = {(0, 14): T5}
    assert D._room_due(d) is True and D._plan_room_v100(d, {"down": 8, "up": 8}) is True and d.launched[-1][0] == "back"


def test_no_live_room_tier_means_no_room_job_to_a_v100_the_3080s_still_take_victims():
    d = _driver(static=(2, 3), t3080_free=0)
    assert D.room_tiers_live(d) == () and D.lend_tiers_live(d) == (1, 2)
    assert D._room_due(d) is False and D._plan_room_v100(d, {"down": 8, "up": 8}) is False    # 3080s full, no V100: the chain is exhausted -> the CPU
    assert d.room_spares_left() == 0
    d2 = _driver(static=(2, 3))                                                                # free 3080 homes: stage 1 still works without any V100
    assert D._room_due(d2) is True and D._plan_room_v100(d2, {"down": 8, "up": 8}) is True
    assert d2.launched[-1][0] == "out" and {m[4] for m in d2.launched[-1][1]} <= {1, 2}


# ---- (e) -----------------------------------------------------------------------------------------------------------------------------------------
def test_out_launched_is_counted_where_the_job_is_launched():
    d = object.__new__(D)
    d.next_job, d.ticks = 5, 0
    d.executor = types.SimpleNamespace(tables=None)   # formhp-inplace-1111 (35d84832402): _launch_moves reads executor.tables for is_inplace_swap; these moves are no permutation, the tables are never read
    d._launch = lambda job: None
    before = vr.STATS["out_launched"]
    D._launch_moves(d, [(0, 1, TIER_HOST, 3, T4, 100)], "out")
    D._launch_moves(d, [(0, 1, T4, 100, TIER_HOST, 3)], "back")
    assert vr.STATS["out_launched"] == before + 1
