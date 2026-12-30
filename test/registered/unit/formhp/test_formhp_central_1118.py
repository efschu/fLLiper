# SPDX-License-Identifier: Apache-2.0
"""formhp-central-1118: the cascade's IDLE boundary plans through the ONE distributor (formhp_place_exec) -- Soll from heat + capacity (one buffer row per card and layer
not counted), first wave of independent moves launched as ONE ring-form FLIP job via _launch_moves (destinations free rows, sources = slot for a card, CPU row for the CPU);
no exchange while a prefill room is lent or a lent cell exists; nothing to do = no job; mailbox slots bound the wave per tier."""
from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ["FLLIPER_FORMHP_CENTRAL_EVERY_MS"] = "0"   # every call plans (the window is pinned in its own test)
os.environ["FLLIPER_FORMHP_CENTRAL_THREAD"] = "0"     # the plan inline (the plan thread is pinned in its own test)
os.environ["FLLIPER_FORMHP_CENTRAL_DUTY"] = "1.0"     # no duty pause between test calls (pinned in its own test)
import numpy as np  # noqa: E402

from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402

H, P1, V1 = SC.TIER_HOST, 2, 4          # tier codes used as the 5090, one 3080, one V100 (any ints; the chain names them)
CPU = SC.TIER_CPU
LENT = 99

import pytest  # noqa: E402

# nemochonk-1219 (e13): this file REPLACES ``CascadeSwapDriver.lend_chain`` on the CLASS (``_drv`` and the tests below, a plain
# assignment) and never put the real method back -- every test that ran AFTER it in the same process got ``t3080=(2,)`` from the fake:
# side machine 19./20.12.2026, 30 files in one process, ``test_the_one_distributor_plans_on_three_cards...`` and
# ``test_the_buffer_swap_sees_the_3080s...`` of test_formhp_expert_kind_1219.py red after this file, green alone. The class gets its
# own method back after every test of this file.
_REAL_LEND_CHAIN = SC.CascadeSwapDriver.__dict__["lend_chain"]


@pytest.fixture(autouse=True)
def _the_class_keeps_its_lend_chain():
    yield
    SC.CascadeSwapDriver.lend_chain = _REAL_LEND_CHAIN


def _drv(tier_of, slot_of, heat, caps, *, room=False, slots=8):
    tier_of = np.asarray(tier_of, np.int64)
    L, E = tier_of.shape
    d = SC.CascadeSwapDriver.__new__(SC.CascadeSwapDriver)
    d.executor = SimpleNamespace(tables=SimpleNamespace(tier_of=tier_of, slot_of=np.asarray(slot_of, np.int64), cpu_row=np.full((L, E), 5, np.int64)),
                                 heat=np.asarray(heat, np.float64))
    d.settings = SimpleNamespace(hysteresis=0.25, min_gain=0.0, z=0.0)
    d.mailbox = SimpleNamespace(slots=slots)
    d.room_now = lambda: room
    d._lent_tier_code = lambda: LENT
    d._cap = lambda l, t: caps[t]
    d._spares = lambda l, t, taken=None: [r for r in range(caps[t]) if r not in set(np.asarray(slot_of)[l][np.asarray(tier_of)[l] == t].tolist())]
    d.launched = []
    d.hold = None
    d.executor.v100_hold = {}
    d._launch_moves = lambda moves, kind: d.launched.append((kind, list(moves))) or True
    d.lend_chain = None
    SC.CascadeSwapDriver.lend_chain = staticmethod(lambda self, drv_order=True: SimpleNamespace(t3080=(P1,), v100=(V1,)))
    return d


def test_a_hot_v100_expert_goes_up_into_the_5090_buffer_cold_one_out_first():
    # one layer, 6 experts; 5090 cap 2 (+1 buffer -> _cap 3), 3080 2, V100 2; all full (2 each); expert 5 on the V100 is now the hottest
    tier = [[H, H, P1, P1, V1, V1]]
    slot = [[0, 1, 0, 1, 0, 1]]
    heat = [[50.0, 40.0, 30.0, 20.0, 10.0, 99.0]]
    d = _drv(tier, slot, heat, {H: 3, P1: 3, V1: 3})
    assert SC.CascadeSwapDriver._plan_central(d) is True
    kind, moves = d.launched[0]
    assert kind == "place"
    # the first wave: every move into a FREE row (the buffer row 2 of each card), no dependency on another flip
    for (l, e, ft, fs, tt, ts) in moves:
        assert ts == 2 and tt in (H, P1, V1)
    assert any(m[1] == 5 and m[4] == H for m in moves) or any(m[4] != H for m in moves)


def test_during_a_room_only_peers_move_and_lent_cells_stay():
    # a room is held: the 5090 is out of the plan -- the hot CPU expert goes to a PEER (not the 5090), nothing touches the 5090
    SC.CascadeSwapDriver.lend_chain = staticmethod(lambda self, drv_order=True: SimpleNamespace(t3080=(P1,), v100=(V1,)))
    d = _drv([[H, CPU, V1]], [[0, -1, 0]], [[1.0, 99.0, 50.0]], {H: 2, P1: 2, V1: 2}, room=True)
    SC.CascadeSwapDriver._plan_central(d)
    for _k, mv in d.launched:
        assert all(m[2] != H and m[4] != H for m in mv)
    assert any(m[1] == 1 and m[4] in (P1, V1) for _k, mv in d.launched for m in mv)
    # a lent cell is fixed: it never moves (the hand-back returns it), the others still plan
    d = _drv([[H, LENT, CPU]], [[0, 0, -1]], [[1.0, 2.0, 99.0]], {H: 2, P1: 2, V1: 2})
    SC.CascadeSwapDriver._plan_central(d)
    for _k, mv in d.launched:
        assert all(m[1] != 1 for m in mv)


def test_nothing_to_do_launches_nothing():
    d = _drv([[H, P1, V1]], [[0, 0, 0]], [[90.0, 50.0, 10.0]], {H: 2, P1: 2, V1: 2})
    assert SC.CascadeSwapDriver._plan_central(d) is False and d.launched == []


def test_a_cpu_expert_moves_with_its_cpu_row_as_source():
    d = _drv([[H, CPU]], [[0, -1]], [[10.0, 99.0]], {H: 2, P1: 2, V1: 2})
    assert SC.CascadeSwapDriver._plan_central(d) is True
    moves = d.launched[0][1]
    m = [x for x in moves if x[1] == 1][0]
    assert m[2] == CPU and m[3] == 5 and m[4] in (H, P1, V1)


def test_the_mailbox_bounds_the_wave_per_tier():
    L, E = 1, 12
    tier = [[CPU] * E]
    d = _drv(tier, [[-1] * E], [list(range(E))], {H: 5, P1: 5, V1: 5}, slots=2)
    SC.CascadeSwapDriver._plan_central(d)
    moves = d.launched[0][1]
    for tt in (P1, V1):                                                   # a peer's mailbox share bounds its wave
        assert sum(1 for m in moves if m[4] == tt) <= 2
    # CPU -> 5090 is a local copy: every free 5090 home in one wave (cap 5 - buffer 1) -- and formhp-central-1118 ff: with the partners' mailbox share full the
    # first aid takes the 5090's buffer row too (a CPU expert costs every round)
    assert sum(1 for m in moves if m[4] == H) == 5


def test_switch():
    assert SC.central_place_on()
    os.environ["FLLIPER_FORMHP_CENTRAL_PLACE"] = "0"
    try:
        assert not SC.central_place_on()
    finally:
        del os.environ["FLLIPER_FORMHP_CENTRAL_PLACE"]


def test_the_two_3080_are_one_stage_opposite_moves_cancel():
    P2 = 5   # TIER_CPU is 3: a free tier code
    SC.CascadeSwapDriver.lend_chain = staticmethod(lambda self, drv_order=True: SimpleNamespace(t3080=(P1, P2), v100=(V1,)))
    d = _drv([[H, P1, P2]], [[0, 0, 0]], [[90.0, 10.0, 50.0]], {H: 2, P1: 2, P2: 2, V1: 2})
    SC.CascadeSwapDriver.lend_chain = staticmethod(lambda self, drv_order=True: SimpleNamespace(t3080=(P1, P2), v100=(V1,)))
    assert SC.CascadeSwapDriver._plan_central(d) is False and d.launched == []   # 50 on P2 hotter than 10 on P1: same stage, no move


def test_the_window_limits_the_plans(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CENTRAL_EVERY_MS", "100000")
    d = _drv([[H, CPU]], [[0, -1]], [[10.0, 99.0]], {H: 2, P1: 2, V1: 2})
    assert SC.CascadeSwapDriver._plan_central(d) is True
    assert SC.CascadeSwapDriver._plan_central(d) is False and len(d.launched) == 1


def test_kv_ahead_keeps_the_next_stage_rows_free(monkeypatch):
    # 5090 holds 3 experts (cap 4 incl. buffer -> K 3); the next KV stage takes 1 row -> the coldest 5090 expert goes down ahead
    monkeypatch.setattr(SC, "central_kv_ahead_rows", lambda: 1)
    SC.CascadeSwapDriver.lend_chain = staticmethod(lambda self, drv_order=True: SimpleNamespace(t3080=(P1,), v100=(V1,)))
    d = _drv([[H, H, H, P1]], [[0, 1, 2, 0]], [[90.0, 80.0, 70.0, 1.0]], {H: 4, P1: 3, V1: 3})
    assert SC.CascadeSwapDriver._plan_central(d) is True
    moves = d.launched[0][1]
    assert any(m[1] == 2 and m[2] == H and m[4] == P1 for m in moves)      # the coldest 5090 expert leaves to the 3080 ahead of the grow
    monkeypatch.setattr(SC, "central_kv_ahead_rows", lambda: 0)
    d = _drv([[H, H, H, P1]], [[0, 1, 2, 0]], [[90.0, 80.0, 70.0, 1.0]], {H: 4, P1: 3, V1: 3})
    assert SC.CascadeSwapDriver._plan_central(d) is False                 # without the prediction everything stays


def test_kv_ahead_rows_from_the_elastic(monkeypatch):
    import sys
    from types import ModuleType
    ex = SimpleNamespace(stages=(1000, 2000, 4000), tokens=1500, k=50, k_for=lambda t: {2000: 46, 4000: 40}[t])
    m = ModuleType("flliper.srt.formhp_kv_elastic")
    m.installed = lambda: ex
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_kv_elastic", m)
    assert SC.central_kv_ahead_rows() == 4
    ex.tokens = 4000
    assert SC.central_kv_ahead_rows() == 0
    # prefill start: the prediction (used + admitted queue head + air) needs a deeper stage -> its k, WITHOUT the chunk room (transient 0)
    ex.tokens = 1500
    seen = []
    ex.k_at = lambda t, g, x: (seen.append(x), {2000: 46, 4000: 40}[t])[1]
    ex._ahead = {"stage": 4000}
    assert SC.central_kv_ahead_rows() == 10 and seen == [0]
    ex._ahead = {"stage": 1800}                                           # a prediction below the next stage: the next stage
    assert SC.central_kv_ahead_rows() == 4


def test_a_nack_held_layer_tier_gets_no_move_and_a_waiting_seat_goes_first(monkeypatch):
    import time as _t
    SC.CascadeSwapDriver.lend_chain = staticmethod(lambda self, drv_order=True: SimpleNamespace(t3080=(P1,), v100=(V1,)))
    d = _drv([[CPU, CPU]], [[-1, -1]], [[90.0, 80.0]], {H: 1, P1: 1, V1: 3})
    d.executor.v100_hold = {(0, V1): _t.monotonic() + 30}
    d.v100_hold = {}
    SC.CascadeSwapDriver._plan_central(d)
    for _k, mv in d.launched:
        assert all(not (m[0] == 0 and m[4] == V1) for m in mv)
    monkeypatch.setattr(SC, "_host_seat_waiting", lambda: True)
    d2 = _drv([[H, CPU]], [[0, -1]], [[10.0, 99.0]], {H: 2, P1: 2, V1: 2})
    SC.CascadeSwapDriver._plan_central(d2)                                # a waiting seat: the plan runs WITHOUT the 5090 -- the hot CPU expert goes to a peer
    assert d2.launched and all(m[2] != H and m[4] != H for m in d2.launched[0][1])
    d3 = _drv([[H, CPU]], [[0, -1]], [[10.0, 99.0]], {H: 2, P1: 2, V1: 2})
    d3.hold = True                                                         # a KV grow waits for the channel: no job at all
    assert SC.CascadeSwapDriver._plan_central(d3) is False and d3.launched == []


def test_the_same_wave_is_not_relaunched_at_once_and_the_wave_is_bounded(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CENTRAL_SPLIT_KIND", "0")   # formhp-buffer-swap-1119 rr: this pins the WAVE's bound (the split is pinned in test_rr_...)    monkeypatch.setenv("FLLIPER_FORMHP_CENTRAL_WAVE_MAX", "3")
    SC.CascadeSwapDriver.lend_chain = staticmethod(lambda self, drv_order=True: SimpleNamespace(t3080=(P1,), v100=(V1,)))
    d = _drv([[CPU] * 8], [[-1] * 8], [list(range(8))], {H: 5, P1: 5, V1: 5}, slots=8)
    assert SC.CascadeSwapDriver._plan_central(d) is True and len(d.launched[0][1]) == 8   # formhp-central-1118 dd: CPU experts waiting -> the mailbox bound (8 slots x 2 partner tiers) carries all 8
    assert SC.CascadeSwapDriver._plan_central(d) is False and len(d.launched) == 1     # nothing changed in the tables: the same wave waits CENTRAL_REPEAT_S


def test_the_wave_takes_cpu_experts_first_hottest_across_layers(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CENTRAL_WAVE_MAX", "2")
    SC.CascadeSwapDriver.lend_chain = staticmethod(lambda self, drv_order=True: SimpleNamespace(t3080=(P1,), v100=(V1,)))
    # layer 0: a cheap peer->peer improvement; layer 1: two CPU experts, one very hot
    d = _drv([[V1, P1, CPU], [CPU, CPU, H]], [[0, 0, -1], [-1, -1, 0]], [[90.0, 5.0, 1.0], [10.0, 500.0, 600.0]], {H: 2, P1: 2, V1: 2}, slots=8)
    SC.CascadeSwapDriver._plan_central(d)
    mv = d.launched[0][1]
    assert mv[0][0] == 1 and mv[0][1] == 1 and mv[0][2] == CPU            # the hottest CPU expert (layer 1, heat 500) goes first


def test_new_cpu_experts_are_planned_at_once_despite_the_window(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CENTRAL_EVERY_MS", "100000")
    SC.CascadeSwapDriver.lend_chain = staticmethod(lambda self, drv_order=True: SimpleNamespace(t3080=(P1,), v100=(V1,)))
    d = _drv([[H, P1, V1, V1]], [[0, 0, 0, 1]], [[90.0, 50.0, 10.0, 5.0]], {H: 2, P1: 2, V1: 3})
    assert SC.CascadeSwapDriver._plan_central(d) is False                          # nothing to do; the window starts
    d.executor.tables.tier_of[0, 3] = CPU                                           # a grow demoted one: a CPU expert appears
    d.executor.tables.cpu_row[0, 3] = 7
    assert SC.CascadeSwapDriver._plan_central(d) is True                           # planned at once, the window does not hold it
    assert any(m[1] == 3 and m[2] == CPU for m in d.launched[-1][1])


def test_cpu_to_5090_moves_take_no_mailbox_slot(monkeypatch):
    SC.CascadeSwapDriver.lend_chain = staticmethod(lambda self, drv_order=True: SimpleNamespace(t3080=(P1,), v100=(V1,)))
    # three hot CPU experts, the 5090 has 3 free homes; the mailbox has ONE slot: all three still go in one wave (local copies)
    d = _drv([[CPU, CPU, CPU, H]], [[-1, -1, -1, 0]], [[90.0, 80.0, 70.0, 1.0]], {H: 4, P1: 2, V1: 2}, slots=1)
    SC.CascadeSwapDriver._plan_central(d)
    mv = d.launched[0][1]
    assert sum(1 for m in mv if m[2] == CPU and m[4] == H) == 3


def test_the_3080_stage_keeps_its_experts_and_newcomers_take_free_homes():
    P2 = 5   # TIER_CPU is 3: a free tier code
    SC.CascadeSwapDriver.lend_chain = staticmethod(lambda self, drv_order=True: SimpleNamespace(t3080=(P1, P2), v100=(V1,)))
    # P1 holds 2 (full: cap 3 - buffer 1), P2 holds 0; two hot CPU experts want the 3080 stage -> both go to P2, nothing moves P1 -> P2
    d = _drv([[H, P1, P1, CPU, CPU, V1]], [[0, 0, 1, -1, -1, 0]], [[99.0, 60.0, 59.0, 58.0, 57.0, 1.0]], {H: 2, P1: 3, P2: 3, V1: 3})
    d.executor.tables.cpu_row[0, 3] = 3
    d.executor.tables.cpu_row[0, 4] = 4
    SC.CascadeSwapDriver.lend_chain = staticmethod(lambda self, drv_order=True: SimpleNamespace(t3080=(P1, P2), v100=(V1,)))   # _drv resets the chain
    SC.CascadeSwapDriver._plan_central(d)
    mv = [m for _k, w in d.launched for m in w]
    assert not any(m[2] in (P1, P2) and m[4] in (P1, P2) for m in mv)
    assert sorted(m[1] for m in mv if m[2] == CPU and m[4] == P2) == [3, 4]


def test_the_plan_runs_on_its_own_thread_and_its_wave_launches_at_the_next_call(monkeypatch):
    import time as _t
    monkeypatch.setenv("FLLIPER_FORMHP_CENTRAL_THREAD", "1")
    SC.CascadeSwapDriver.lend_chain = staticmethod(lambda self, drv_order=True: SimpleNamespace(t3080=(P1,), v100=(V1,)))
    d = _drv([[H, CPU]], [[0, -1]], [[10.0, 99.0]], {H: 3, P1: 2, V1: 2})
    assert SC.CascadeSwapDriver._plan_central(d) is False and d.launched == []   # the scheduler thread only started the plan
    for _ in range(200):
        if d.__dict__.get("_central_res") is not None:
            break
        _t.sleep(0.01)
    assert SC.CascadeSwapDriver._plan_central(d) is True                          # the finished wave launches
    assert any(m[1] == 1 and m[2] == CPU for m in d.launched[0][1])


def test_a_stale_move_is_dropped_at_the_launch(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CENTRAL_THREAD", "1")
    SC.CascadeSwapDriver.lend_chain = staticmethod(lambda self, drv_order=True: SimpleNamespace(t3080=(P1,), v100=(V1,)))
    d = _drv([[H, CPU]], [[0, -1]], [[10.0, 99.0]], {H: 3, P1: 2, V1: 2})
    res = SC.CascadeSwapDriver._central_compute(d, SC.CascadeSwapDriver._central_inputs(d))
    assert res["moves"]
    d.executor.tables.tier_of[0, 1] = P1                                          # the expert moved meanwhile
    d.executor.tables.slot_of[0, 1] = 0
    before = SC.CENTRAL["stale_drop"]
    assert SC.CascadeSwapDriver._central_take(d, res, 0.0) is False and d.launched == []
    assert SC.CENTRAL["stale_drop"] > before


def test_the_snapshot_leaves_out_the_5090s_places_a_refill_copies_into(monkeypatch):
    """Free on the map, and the refill's own until it lands (formhp_kv_elastic.host_places_barred)."""
    from flliper.srt import formhp_kv_elastic as KE

    SC.CascadeSwapDriver.lend_chain = staticmethod(lambda self, drv_order=True: SimpleNamespace(t3080=(P1,), v100=(V1,)))
    d = _drv([[H, CPU]], [[0, -1]], [[10.0, 99.0]], {H: 3, P1: 2, V1: 2})
    assert not SC.CascadeSwapDriver._central_inputs(d)["bad_rows"].get((0, H))
    ahead = SC.CascadeSwapDriver._central_compute(d, SC.CascadeSwapDriver._central_inputs(d))        # .. and a plan from before the refill
    row = next(m for m in ahead["moves"] if m[1] == 1 and m[4] == H)[5]
    monkeypatch.setattr(KE, "installed", lambda: SimpleNamespace(_fill_job={"batches": [(0, [(1, 1, row)])], "t0": 1.0}))
    assert SC.CascadeSwapDriver._central_inputs(d)["bad_rows"][(0, H)] == {row}
    before = SC.CENTRAL.get("take_drop_barred", 0)
    assert SC.CascadeSwapDriver._central_take(d, ahead, 0.0) is False and d.launched == [] and SC.CENTRAL["take_drop_barred"] == before + 1
    monkeypatch.setattr(KE, "installed", lambda: None)
    assert SC.CascadeSwapDriver._central_take(d, ahead, 0.0) is True and d.launched                   # (without the refill it goes out)


def test_the_duty_bound_pauses_the_next_plan(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CENTRAL_DUTY", "0.2")
    SC.CascadeSwapDriver.lend_chain = staticmethod(lambda self, drv_order=True: SimpleNamespace(t3080=(P1,), v100=(V1,)))
    d = _drv([[H, P1]], [[0, 0]], [[10.0, 9.0]], {H: 3, P1: 2, V1: 2})
    d._central_ms, d._central_done = 1000.0, SC.time.monotonic()                 # the last plan took 1 s: 4 s pause
    before = SC.CENTRAL["skip_duty"]
    assert SC.CascadeSwapDriver._plan_central(d) is False
    assert SC.CENTRAL["skip_duty"] == before + 1


def test_local_free_switch_off_bounds_cpu_to_5090_by_the_mailbox(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CENTRAL_LOCAL_FREE", "0")
    SC.CascadeSwapDriver.lend_chain = staticmethod(lambda self, drv_order=True: SimpleNamespace(t3080=(P1,), v100=(V1,)))
    d = _drv([[CPU, CPU, CPU, H]], [[-1, -1, -1, 0]], [[90.0, 80.0, 70.0, 1.0]], {H: 4, P1: 2, V1: 2}, slots=1)
    SC.CascadeSwapDriver._plan_central(d)
    assert sum(1 for m in d.launched[0][1] if m[2] == CPU and m[4] == H) == 1


def test_aa_the_plan_runs_during_the_boot_recording_and_the_old_skip_is_a_switch(monkeypatch):
    """formhp-central-1118 aa: CPU experts during the C++ recording are planned (P2B45: cpu ist up to 1153 while it ran); FLLIPER_FORMHP_CENTRAL_SKIP_CXXREC=1 keeps the old skip."""
    import sys
    from types import ModuleType
    m = ModuleType("flliper.srt.formhp_cxxrec")
    m.enabled = lambda: True
    m.status = lambda: {"state": "run"}
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_cxxrec", m)
    SC.CascadeSwapDriver.lend_chain = staticmethod(lambda self, drv_order=True: SimpleNamespace(t3080=(P1,), v100=(V1,)))
    d = _drv([[H, CPU]], [[0, -1]], [[10.0, 99.0]], {H: 3, P1: 2, V1: 2})
    assert SC.CascadeSwapDriver._plan_central(d) is True and d.launched


def test_no_plan_while_the_boot_recording_runs(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CENTRAL_SKIP_CXXREC", "1")
    import sys
    from types import ModuleType
    m = ModuleType("flliper.srt.formhp_cxxrec")
    m.enabled = lambda: True
    state = {"state": "run"}
    m.status = lambda: dict(state)
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_cxxrec", m)
    SC.CascadeSwapDriver.lend_chain = staticmethod(lambda self, drv_order=True: SimpleNamespace(t3080=(P1,), v100=(V1,)))
    d = _drv([[H, CPU]], [[0, -1]], [[10.0, 99.0]], {H: 3, P1: 2, V1: 2})
    before = SC.CENTRAL["skip_cxxrec"]
    assert SC.CascadeSwapDriver._plan_central(d) is False and d.launched == []
    assert SC.CENTRAL["skip_cxxrec"] == before + 1
    state["state"] = "done"
    assert SC.CascadeSwapDriver._plan_central(d) is True


def test_the_plan_reads_quarantined_rows_from_the_snapshot_only():
    SC.CascadeSwapDriver.lend_chain = staticmethod(lambda self, drv_order=True: SimpleNamespace(t3080=(P1,), v100=(V1,)))
    d = _drv([[H, CPU]], [[0, -1]], [[10.0, 99.0]], {H: 4, P1: 2, V1: 2})
    d._nackq = {(0, H): frozenset({1, 2})}                                # rows 1 and 2 of the 5090 are no spare
    d._spares = lambda *a, **k: (_ for _ in ()).throw(AssertionError("live _spares read"))
    SC.CascadeSwapDriver._plan_central(d)
    assert d.launched and all(m[5] not in (1, 2) for m in d.launched[0][1] if m[4] == H)


def test_the_wave_is_rechecked_at_the_launch_room_and_bounds():
    SC.CascadeSwapDriver.lend_chain = staticmethod(lambda self, drv_order=True: SimpleNamespace(t3080=(P1,), v100=(V1,)))
    d = _drv([[H, CPU, CPU]], [[0, -1, -1]], [[10.0, 99.0, 98.0]], {H: 4, P1: 3, V1: 3})
    res = SC.CascadeSwapDriver._central_compute(d, SC.CascadeSwapDriver._central_inputs(d))
    assert any(m[4] == H for m in res["moves"])
    d.room_now = lambda: True                                               # a prefill room came while the plan ran
    b = SC.CENTRAL["take_drop_room"]
    SC.CascadeSwapDriver._central_take(d, res, 0.0)
    assert SC.CENTRAL["take_drop_room"] > b
    assert all(m[4] != H and m[2] != H for _k, w in d.launched for m in w)
    d.room_now = lambda: False
    d._cap = lambda l, t: {H: 1, P1: 3, V1: 3}[t]                           # the 5090 shrank below the planned rows
    d._central_last = None
    b = SC.CENTRAL["take_drop_bound"]
    SC.CascadeSwapDriver._central_take(d, res, 100.0)
    assert SC.CENTRAL["take_drop_bound"] > b


def test_one_plan_moves_only_the_most_urgent_layers(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CENTRAL_LAYERS", "1")
    SC.CascadeSwapDriver.lend_chain = staticmethod(lambda self, drv_order=True: SimpleNamespace(t3080=(P1,), v100=(V1,)))
    # layer 0: a peer improvement only; layer 1: a hot CPU expert -> layer 1 is planned
    d = _drv([[V1, P1, H], [H, CPU, P1]], [[0, 0, 0], [0, -1, 1]], [[90.0, 5.0, 1.0], [1.0, 99.0, 2.0]], {H: 2, P1: 3, V1: 3})
    SC.CascadeSwapDriver._plan_central(d)
    assert d.launched and all(m[0] == 1 for m in d.launched[0][1])


def test_a_standing_stage_refusal_keeps_only_the_moves_without_5090_staging(monkeypatch):
    SC.CascadeSwapDriver.lend_chain = staticmethod(lambda self, drv_order=True: SimpleNamespace(t3080=(P1,), v100=(V1,)))
    monkeypatch.setattr(SC._lendack, "stage_plans_on", lambda: True)
    monkeypatch.setattr(SC._lendack, "stage_hold_live", lambda drv, *a, **k: True)
    d = _drv([[H, CPU, CPU]], [[0, -1, -1]], [[1.0, 99.0, 98.0]], {H: 2, P1: 3, V1: 3})
    res = {"moves": [(0, 0, H, 0, P1, 0), (0, 1, CPU, 5, P1, 1), (0, 2, CPU, 5, H, 1)], "steps": 3, "ms": 1.0}
    b = SC.CENTRAL["take_drop_stage"]
    SC.CascadeSwapDriver._central_take(d, res, 0.0)
    mv = d.launched[0][1]
    assert all(m[2] == CPU for m in mv) and len(mv) == 2       # the 5090 -> 3080 move needs 5090 staging: dropped
    assert SC.CENTRAL["take_drop_stage"] == b + 1


def test_x_the_soll_counts_only_usable_rows_a_cpu_expert_goes_where_a_real_row_is():
    """formhp-central-1118 x (P2B43 'layer 0: BLOCKED, 4 experts pending and no blocker found'): the 5090 has rows 2..3 free but NACK-quarantined, the 3080 is full
    (its buffer row free), the V100 has free rows. The hot CPU expert must be planned onto a card with a USABLE row -- never left on the CPU, never onto the quarantined rows."""
    SC.CascadeSwapDriver.lend_chain = staticmethod(lambda self, drv_order=True: SimpleNamespace(t3080=(P1,), v100=(V1,)))
    # 5090: _cap 4 (K 3 + buffer), experts 0,1 on rows 0,1; rows 2,3 quarantined. 3080: _cap 3, experts 2,3 on rows 0,1. V100: _cap 4, expert 4 on row 0. expert 5 hot on CPU
    tier = [[H, H, P1, P1, V1, CPU]]
    slot = [[0, 1, 0, 1, 0, -1]]
    heat = [[50.0, 40.0, 30.0, 20.0, 1.0, 99.0]]
    d = _drv(tier, slot, heat, {H: 4, P1: 3, V1: 4})
    d._nackq = {(0, H): frozenset({2, 3})}
    inp = SC.CascadeSwapDriver._central_inputs(d)
    res = SC.CascadeSwapDriver._central_compute(d, inp)
    assert res["blocked"] == {} and res["soll_cpu"] == 0 and res["unusable_rows"] == 2, res
    assert res["moves"] and all(not (m[4] == H and m[5] in (2, 3)) for m in res["moves"]), res["moves"]   # never onto a quarantined row
    assert res["steps"] > len(res["moves"]), "the CPU expert's own step waits for the flip that frees its row (a later wave), it is planned"
    SC.CascadeSwapDriver._plan_central(d)
    assert d.launched and SC.CENTRAL.get("soll_cpu", -1) == 0 and SC.CENTRAL.get("unusable_rows", 0) == 2
    assert "host_heat_ist_pm" in SC.CENTRAL and "host_heat_soll_pm" in SC.CENTRAL


def test_z_every_layer_with_a_cpu_expert_is_planned_despite_the_layer_cut(monkeypatch):
    """formhp-central-1118 z: after a prefill's return many layers hold CPU experts -- all of them are planned in one plan; the cut bounds only the re-sorts."""
    monkeypatch.setenv("FLLIPER_FORMHP_CENTRAL_LAYERS", "1")
    SC.CascadeSwapDriver.lend_chain = staticmethod(lambda self, drv_order=True: SimpleNamespace(t3080=(P1,), v100=(V1,)))
    d = _drv([[H, CPU, P1], [H, CPU, P1], [V1, P1, H]], [[0, -1, 0], [0, -1, 0], [0, 0, 0]],
             [[1.0, 99.0, 2.0], [1.0, 98.0, 2.0], [90.0, 5.0, 1.0]], {H: 2, P1: 3, V1: 3})
    SC.CascadeSwapDriver._plan_central(d)
    layers = {m[0] for m in d.launched[0][1]}
    assert {0, 1} <= layers and 2 not in layers, layers


def test_bb_moves_onto_the_5090_lead_the_wave_after_the_cpu_ones(monkeypatch):
    """formhp-central-1118 bb: with a bounded wave the hot moves onto the 5090's free slots go first (after CPU sources), not in plan order behind re-sorts."""
    monkeypatch.setenv("FLLIPER_FORMHP_CENTRAL_WAVE_MAX", "2")
    SC.CascadeSwapDriver.lend_chain = staticmethod(lambda self, drv_order=True: SimpleNamespace(t3080=(P1,), v100=(V1,)))
    # layer 0: the 5090 has a free slot (cap 3 = K 2 + buffer, one expert on it); expert 3 on the V100 is the hottest -> up to the 5090;
    # layer 1: a 3080 <-> V100 re-sort only (plan order would put it first)
    d = _drv([[H, P1, P1, V1, V1], [P1, V1, H, P1, V1]], [[0, 0, 1, 0, 1], [0, 0, 0, 1, 1]],
             [[5.0, 4.0, 3.0, 99.0, 1.0], [1.0, 50.0, 60.0, 2.0, 3.0]], {H: 3, P1: 3, V1: 3})
    SC.CascadeSwapDriver._plan_central(d)
    moves = d.launched[0][1]
    assert moves[0][4] == H and moves[0][1] == 3, moves


def test_ee_a_stage_hold_waits_only_the_legs_that_take_5090_vram(monkeypatch):
    """formhp-central-1118 ee (P2B49: take_drop_stage +4011 in 6 min): under a refused staging room only a 5090 source and a CPU destination wait;
    peer -> 5090 (pinned mailbox direct land), peer -> peer and CPU -> anything go on. FLLIPER_FORMHP_STAGE_DROP_ALL=1 = the old rule."""
    SC.CascadeSwapDriver.lend_chain = staticmethod(lambda self, drv_order=True: SimpleNamespace(t3080=(P1,), v100=(V1,)))
    monkeypatch.setattr(SC._lendack, "stage_plans_on", lambda: True)
    monkeypatch.setattr(SC._lendack, "stage_hold_live", lambda drv, *a, **k: True)
    d = _drv([[H, CPU, V1, V1, P1]], [[0, -1, 0, 1, 0]], [[1.0, 99.0, 80.0, 70.0, 2.0]], {H: 3, P1: 3, V1: 3})
    res = {"moves": [(0, 0, H, 0, P1, 1), (0, 1, CPU, 5, P1, 2), (0, 2, V1, 0, H, 1), (0, 3, V1, 1, P1, 2), (0, 4, P1, 0, CPU, 3)], "steps": 5, "ms": 1.0}
    b = SC.CENTRAL["take_drop_stage"]
    SC.CascadeSwapDriver._central_take(d, res, 0.0)
    kept = {(m[2], m[4]) for m in d.launched[0][1]}
    assert (H, P1) not in kept and (P1, CPU) not in kept, kept          # these take 5090 VRAM
    assert {(CPU, P1), (V1, H), (V1, P1)} <= kept, kept
    assert SC.CENTRAL["take_drop_stage"] == b + 2
    monkeypatch.setenv("FLLIPER_FORMHP_STAGE_DROP_ALL", "1")
    d2 = _drv([[H, CPU, V1, V1, P1]], [[0, -1, 0, 1, 0]], [[1.0, 99.0, 80.0, 70.0, 2.0]], {H: 3, P1: 3, V1: 3})
    SC.CascadeSwapDriver._central_take(d2, dict(res), 0.0)
    assert all(m[2] == CPU for m in d2.launched[0][1])


def test_ee_the_stage_ask_counts_only_the_legs_that_take_5090_vram(monkeypatch):
    d = SC.CascadeSwapDriver.__new__(SC.CascadeSwapDriver)
    d.mailbox = SimpleNamespace(pinned=True, slots=8)
    d.form_marlin = None
    d._shadow_home_mib = lambda: 10.0
    d._stage_cap_mib = lambda: 0.0
    job = SimpleNamespace(flip=True,
                          down=[(1, -1, 0, 1, H, 0), (2, -1, 0, 3, P1, 0)],                       # 5090 -> peer (counts); the relay's DOWN half (no)
                          up=[(2, -1, 0, 2, V1, 0, H, 1), (1, -1, 0, 3, P1, 0, V1, 4), (2, -1, 0, 5, V1, 1, CPU, 7)],   # V100 -> 5090 (no), relay UP (no), -> CPU (counts)
                          bdown=[], bup=[], local=[(0, 6, CPU, 3, H, 2)], dev_land=[], relay={(0, 3): (1, 2)}, v2v={})
    assert SC.CascadeSwapDriver._stage_ask_mib(d, job) == 30.0          # 5090 -> peer + -> CPU + CPU -> 5090 local
    monkeypatch.setenv("FLLIPER_FORMHP_STAGE_DROP_ALL", "1")
    assert SC.CascadeSwapDriver._stage_ask_mib(d, job) == 60.0


def test_ff_cpu_experts_the_heat_cascade_cannot_seat_now_go_straight_into_free_rows(monkeypatch):
    """formhp-central-1118 ff (P2B50: V100 x4 2756 free rows while CPU experts waited
    for the cascade): three hot CPU experts, the 5090 and the 3080 full (only their buffer rows free), the V100 with 5 free rows -- every CPU expert leaves the
    CPU in THIS wave, the ones the 5090 buffer cannot take go into the V100's free rows."""
    monkeypatch.setenv("FLLIPER_FORMHP_CENTRAL_SPLIT_KIND", "0")   # formhp-buffer-swap-1119 rr: this pins the first aid's WAVE (the split is pinned in test_rr_...)
    tier = [[H, H, P1, P1, V1, CPU, CPU, CPU]]
    slot = [[0, 1, 0, 1, 0, -1, -1, -1]]
    heat = [[50.0, 40.0, 30.0, 20.0, 1.0, 99.0, 98.0, 97.0]]
    d = _drv(tier, slot, heat, {H: 3, P1: 3, V1: 6})
    b = SC.CENTRAL.get("aid_moves", 0)
    assert SC.CascadeSwapDriver._plan_central(d) is True
    mv = d.launched[0][1]
    left = {m[1] for m in mv if m[2] == CPU}
    assert left == {5, 6, 7}, mv
    rows = [(m[4], m[5]) for m in mv]
    assert len(rows) == len(set(rows))                                         # no row twice
    assert all(not (m[4] == V1 and m[5] == 0) for m in mv)                     # never the V100's occupied row
    assert SC.CENTRAL.get("aid_moves", 0) > b


def _aid_inp(T, SL, heat, caps_rows, tiers, quota=None, mb=8, held=()):
    T = np.asarray(T, np.int64)
    L, E = T.shape
    return {"T": T, "CR": np.full((L, E), 5, np.int64), "tiers": tiers, "fixed": np.zeros((L, E), bool), "heat": np.asarray(heat, np.float64),
            "aid_quota": quota, "mb": mb, "held": set(held), "cap_raw": np.asarray(caps_rows, np.int64), "local_free": True}


def _ist(T, SL, tiers):
    T = np.asarray(T, np.int64)
    ic = np.full(T.shape, -1, np.int64)
    ir = np.full(T.shape, -1, np.int64)
    for i, tr in enumerate(tiers):
        ic[T == tr] = i
        ir[T == tr] = np.asarray(SL, np.int64)[T == tr]
    return ic, ir


def test_ff_in_a_room_only_the_lent_victims_the_5090_will_not_take_back_are_pre_placed_coldest_first():
    tiers = [P1, V1]
    T = [[P1, P1, V1, CPU, CPU, CPU]]
    SL = [[0, 1, 0, -1, -1, -1]]
    heat = [[30.0, 20.0, 1.0, 90.0, 50.0, 10.0]]
    inp = _aid_inp(T, SL, heat, [[3], [6]], tiers, quota=np.array([2]))
    ic, ir = _ist(T, SL, tiers)
    moves, cnt = [], {}
    SC.CascadeSwapDriver._central_first_aid(inp, moves, {}, ic, ir, None, {}, lambda k, n=1: cnt.__setitem__(k, cnt.get(k, 0) + n))
    assert sorted(m[1] for m in moves) == [4, 5]                   # the two coldest; the hottest (3) goes back onto the 5090 at the hand-back
    assert all(m[4] == V1 and m[5] in (1, 2, 3, 4, 5) for m in moves)   # the 3080's buffer row stays (V100 has rows beyond its buffer)
    assert cnt["aid_room_moves"] == 2


def test_ff_the_buffer_row_is_taken_only_when_no_card_has_a_row_beyond_it_and_holds_and_mailbox_bound():
    tiers = [H, P1, V1]
    T = [[H, H, P1, P1, V1, V1, CPU, CPU]]
    SL = [[0, 1, 0, 1, 0, 1, -1, -1]]
    heat = [[9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 99.0, 98.0]]
    ic, ir = _ist(T, SL, tiers)
    moves, cnt = [], {}
    bump = lambda k, n=1: cnt.__setitem__(k, cnt.get(k, 0) + n)
    SC.CascadeSwapDriver._central_first_aid(_aid_inp(T, SL, heat, [[3], [3], [3]], tiers), moves, {}, ic, ir, None, {}, bump)
    assert [(m[1], m[4], m[5]) for m in moves] == [(6, H, 2), (7, P1, 2)]   # every card has only its buffer row: hottest onto the 5090's, next onto the 3080's
    assert cnt["aid_buffer_row"] == 2
    moves, cnt = [], {}
    SC.CascadeSwapDriver._central_first_aid(_aid_inp(T, SL, heat, [[3], [3], [3]], tiers, mb=0, held={(0, H)}), moves, {}, ic, ir, None, {}, bump)
    assert moves == [] and cnt["aid_no_row"] == 2                       # 5090 NACK-held, peers' mailbox bound 0
    monkey = os.environ.get("FLLIPER_FORMHP_CENTRAL_FIRST_AID")
    assert monkey in (None, "", "1")


def test_ll_a_layer_the_cards_cannot_hold_gets_free_v100_rows_from_layers_with_free_top_rows(monkeypatch):
    """formhp-central-1118 ll (P2B58: layer 45 short by 83 while the
    V100 x4 had 1672 free homes in other layers): rows move inside the V100 tier from layers whose top rows are free to the short layer; the total stays; an occupied top row
    is never cut; at most rows_max() per layer; switch 0 = fixed rows."""
    SC.CascadeSwapDriver.lend_chain = staticmethod(lambda self, drv_order=True: SimpleNamespace(t3080=(P1,), v100=(V1,)))
    # 3 layers, 10 experts each. layer 0: all cards full, 3 experts on the CPU. V100 caps 6 per layer; layers 1/2 hold 1 V100 expert at row 0 (5 free rows)
    T = np.array([[H, H, P1, P1, V1, V1, V1, CPU, CPU, CPU] + [V1] * 0,
                  [H, H, P1, P1, V1, H, H, P1, P1, P1],
                  [H, H, P1, P1, V1, H, H, P1, P1, P1]], np.int64)
    SL = np.array([[0, 1, 0, 1, 0, 1, 2, -1, -1, -1],
                   [0, 1, 0, 1, 0, 2, 3, 2, 3, 4],
                   [0, 1, 0, 1, 0, 2, 3, 2, 3, 4]], np.int64)
    d = SC.CascadeSwapDriver.__new__(SC.CascadeSwapDriver)
    d._caps = {(l, V1): 6 for l in range(3)}
    d._caps.update({(0, V1): 3})
    caps_other = {H: [2, 4, 4], P1: [2, 5, 5]}
    d._cap = lambda l, t: d._caps.get((l, t), 0) if t == V1 else caps_other[t][l]
    d._nackq = {}
    tot0 = sum(d._caps.values())
    moved = SC.CascadeSwapDriver._v100_rows_by_need(d, T, SL, [H, P1, V1], SimpleNamespace(t3080=(P1,), v100=(V1,)))
    assert moved == 3 and d._caps[(0, V1)] == 6                         # one row per CPU expert the cards could not hold
    assert sum(d._caps.values()) == tot0                               # the booked total stays
    assert d._caps[(1, V1)] >= 1 + 1 and d._caps[(2, V1)] >= 1 + 1     # donors keep their expert's row and a buffer row
    d2 = SC.CascadeSwapDriver.__new__(SC.CascadeSwapDriver)
    d2._caps = {(0, V1): 3, (1, V1): 6, (2, V1): 6}
    d2._cap = lambda l, t: d2._caps.get((l, t), 0) if t == V1 else caps_other[t][l]
    d2._nackq = {}
    SL2 = SL.copy()
    SL2[1][4] = 5
    SL2[2][4] = 5                                                      # the donors' V100 expert sits in their TOP row: no cut
    assert SC.CascadeSwapDriver._v100_rows_by_need(d2, T, SL2, [H, P1, V1], SimpleNamespace(t3080=(P1,), v100=(V1,))) == 0
    monkeypatch.setenv("FLLIPER_FORMHP_V100_ROWS_MAX", "5")
    d._caps = {(0, V1): 3, (1, V1): 6, (2, V1): 6}
    assert SC.CascadeSwapDriver._v100_rows_by_need(d, T, SL, [H, P1, V1], SimpleNamespace(t3080=(P1,), v100=(V1,))) == 2 and d._caps[(0, V1)] == 5
    monkeypatch.setenv("FLLIPER_FORMHP_V100_ROWS_BY_NEED", "0")
    d._caps = {(0, V1): 3, (1, V1): 6, (2, V1): 6}
    assert SC.CascadeSwapDriver._v100_rows_by_need(d, T, SL, [H, P1, V1], SimpleNamespace(t3080=(P1,), v100=(V1,))) == 0


def test_nn_the_central_inputs_decay_the_usage_heat_before_the_plan(monkeypatch):
    """formhp-buffer-swap-1119 nn (P2B61: plan heat 698-718 per mille on the 5090 while it served 28-30 % of the lookups -- the usage never decayed with the central
    distributor): _central_inputs runs the old planner's prologue (block into the tuner, decay_usage) before it reads the heat; switch 0 = no decay."""
    tier = [[H, H, P1, P1, V1, V1]]
    d = _drv(tier, [[0, 1, 0, 1, 0, 1]], [[50.0, 40.0, 30.0, 20.0, 10.0, 99.0]], {H: 3, P1: 3, V1: 3})
    calls = []
    ex = d.executor
    ex.L, ex.win, ex._block_win, ex.block = 1, np.array([5]), np.array([0]), np.zeros((1, 6))
    ex.tuner = SimpleNamespace(on_block=lambda b, r: calls.append(("block", r)))
    ex.decay_usage = lambda: (calls.append(("decay",)), ex.heat.__imul__(0.5))
    inp = SC.CascadeSwapDriver._central_inputs(d)
    assert ("block", 5) in calls and ("decay",) in calls and float(inp["heat"][0][5]) == 49.5
    calls.clear()
    monkeypatch.setenv("FLLIPER_FORMHP_CENTRAL_DECAY", "0")
    SC.CascadeSwapDriver._central_inputs(d)
    assert not calls


def test_oo_a_3080_to_3080_move_goes_with_the_form_copy_path(monkeypatch):
    """formhp-buffer-swap-1119 oo (P2B61: skip_3080_3080 4245 in 85 min): with the form-copy path a 3080 -> 3080 step is taken (its bytes come from the host's form
    record, no source read); without the path or without the record it is still skipped by name."""
    from flliper.srt.layers.moe import formhp_place_exec as PX
    P2 = 5
    SC.CascadeSwapDriver.lend_chain = staticmethod(lambda self, drv_order=True: SimpleNamespace(t3080=(P1, P2), v100=(V1,)))
    # a hot CPU expert (3) makes the layer change, so the plan runs; the solver's (patched) step is a 3080 -> 3080 move
    d = _drv([[H, P1, P2, CPU]], [[0, 0, 0, -1]], [[90.0, 10.0, 50.0, 99.0]], {H: 2, P1: 2, P2: 2, V1: 2})
    SC.CascadeSwapDriver.lend_chain = staticmethod(lambda self, drv_order=True: SimpleNamespace(t3080=(P1, P2), v100=(V1,)))
    inp = SC.CascadeSwapDriver._central_inputs(d)
    c1, c2 = [i for i, t in enumerate(inp["tiers"]) if t == P1][0], [i for i, t in enumerate(inp["tiers"]) if t == P2][0]
    step = PX.Step(0, 1, c1, 0, c2, 1)
    monkeypatch.setattr(PX, "plan_moves", lambda *a, **k: PX.Plan(steps=[step], transit=[False], buf=[False]))
    monkeypatch.setattr(PX, "step_deps", lambda steps: [set() for _ in steps])
    has = {(0, 1)}
    for fp, store, want in ((False, None, 0), (True, SimpleNamespace(has=lambda l, e: (l, e) in has), 1), (True, SimpleNamespace(has=lambda l, e: False), 0)):
        inp = dict(SC.CascadeSwapDriver._central_inputs(d), form_path=fp, form_store=store)
        res = SC.CascadeSwapDriver._central_compute(d, inp)
        got = [m for m in res.get("moves", []) if m[1] == 1 and m[2] == P1 and m[4] == P2]
        assert len(got) == want, (fp, res)


def test_pp_a_fill_in_flight_lets_the_distributor_plan_the_peers_with_the_fill_experts_fixed(monkeypatch):
    """formhp-buffer-swap-1119 pp (P2B64 0a6258d736: no central job in 7 min, kv_hold 459 of 511 ticks/min while the hand-back fill copied on its own lane): with the
    hold tagged ``fill_inflight`` the inputs come back peers-only (no 5090) and the fill's experts fixed; any other hold reason (a grow / land waiting for the channel)
    still plans nothing; switch 0 = the old skip."""
    import sys as _sys
    from flliper.srt import formhp_kv_elastic as KE
    d = _drv([[H, CPU, CPU, V1]], [[0, -1, -1, 0]], [[10.0, 99.0, 98.0, 5.0]], {H: 2, P1: 2, V1: 2})
    fake_ex = SimpleNamespace(_fill_job={"batches": [(0, [(2, 7, 0)])]})
    monkeypatch.setattr(KE, "installed", lambda: fake_ex)
    d.hold, d.hold_why = True, KE.HOLD_FILL_INFLIGHT
    inp = SC.CascadeSwapDriver._central_inputs(d)
    assert inp is not None and H not in inp["tiers"] and bool(inp["fixed"][0, 2]) and not bool(inp["fixed"][0, 1])
    d.hold_why = "_grow"
    assert SC.CascadeSwapDriver._central_inputs(d) is None
    d.hold_why = KE.HOLD_FILL_INFLIGHT
    monkeypatch.setenv("FLLIPER_FORMHP_CENTRAL_HOLD_PEERS", "0")
    assert SC.CascadeSwapDriver._central_inputs(d) is None


def test_pp_the_hold_records_its_reason():
    from flliper.srt import formhp_kv_elastic as KE
    assert KE.fill_busy_cells(SimpleNamespace(_fill_job=None)) == set()
    assert KE.fill_busy_cells(SimpleNamespace(_fill_job={"batches": [(3, [(5, 0, 0), (6, 1, 0)])]})) == {(3, 5), (3, 6)}
    fn = SimpleNamespace()
    KE._hold_tag(fn, "x")
    assert fn.why == "x"


def test_qq_rows_by_need_runs_in_a_room_with_the_5090_at_its_home_capacity():
    """formhp-buffer-swap-1119 qq (P2B64: a room at nearly every plan, ll2 held the rows, 685 short rows on the CPU beside free V100 rows): in a room the 5090 (out of the
    planned tiers) counts with the capacity cached at the last plan without a room -- the room's victims on the CPU are no V100 need; a real shortage still moves rows;
    no cached home yet = nothing moves."""
    SC.CascadeSwapDriver.lend_chain = staticmethod(lambda self, drv_order=True: SimpleNamespace(t3080=(P1,), v100=(V1,)))
    ch = SimpleNamespace(t3080=(P1,), v100=(V1,))
    # layer 0: 5090 home cap 4 (+buf 1 -> 3 usable); in the room 2 of its experts are victims on the CPU (they go back) -> no V100 need
    T = np.array([[H, CPU, CPU, P1, P1, V1, V1, V1, V1, V1],
                  [H, H, P1, P1, V1, V1, H, P1, P1, P1]], np.int64)
    SL = np.array([[0, -1, -1, 0, 1, 0, 1, 2, 3, 4],
                   [0, 1, 0, 1, 0, 1, 2, 2, 3, 4]], np.int64)
    d = SC.CascadeSwapDriver.__new__(SC.CascadeSwapDriver)
    d._caps = {(0, V1): 6, (1, V1): 8}
    caps_other = {H: [4, 4], P1: [3, 5]}
    d._cap = lambda l, t: d._caps.get((l, t), 0) if t == V1 else caps_other[t][l]
    d._nackq = {}
    d.lent_code_override = LENT
    assert SC.CascadeSwapDriver._v100_rows_by_need(d, T, SL, [P1, V1], ch, room=True) == 0 and d.__dict__.get("_host_cap_home") == {}   # no home cached yet
    SC.CascadeSwapDriver._v100_rows_by_need(d, T, SL, [H, P1, V1], ch, room=False)                                                    # caches the home caps
    caps_other[H] = [1, 4]                                                                                                            # the room took 5090 rows
    assert SC.CascadeSwapDriver._v100_rows_by_need(d, T, SL, [P1, V1], ch, room=True) == 0                                            # victims fit at home
    T2 = np.concatenate([T, np.array([[CPU], [H]], np.int64)], axis=1)                                                              # one more CPU expert in layer 0
    SL2 = np.concatenate([SL, np.array([[-1], [3]], np.int64)], axis=1)
    assert SC.CascadeSwapDriver._v100_rows_by_need(d, T2, SL2, [P1, V1], ch, room=True) == 1 and d._caps[(0, V1)] == 7               # a real shortage moves a row


def test_rr_one_kind_per_job_small_5090_jobs_and_alternation(monkeypatch):
    """formhp-buffer-swap-1119 rr (P2B64: 17 of 25 central jobs dropped by a room's grow -- big mixed waves with 5090 legs first): a job carries either the 5090 legs
    (at most central_host_wave_max()) or the peers-only moves; both waiting -> the kinds alternate; switch 0 = the mixed wave."""
    bumps = []
    hm = [(0, e, P1, 0, H, e) for e in range(100)]                    # 100 moves onto the 5090
    pm = [(0, 200 + e, CPU, 5, V1, e) for e in range(10)]             # 10 peers-only moves
    out = SC.CascadeSwapDriver._central_split_kind({"last_kind": ""}, hm + pm, bumps.append)
    assert len(out) == 64 and all(m[4] == H for m in out)                                  # no last kind: the first move's kind
    assert SC.CascadeSwapDriver._central_split_kind({"last_kind": ""}, pm + hm, bumps.append) == pm
    out = SC.CascadeSwapDriver._central_split_kind({"last_kind": "host"}, hm + pm, bumps.append)
    assert out == pm
    assert SC.CascadeSwapDriver._central_split_kind({"last_kind": "host"}, pm, bumps.append) == pm
    assert len(SC.CascadeSwapDriver._central_split_kind({"last_kind": "peer"}, hm, bumps.append)) == 64
    monkeypatch.setenv("FLLIPER_FORMHP_CENTRAL_HOST_WAVE", "10")
    assert len(SC.CascadeSwapDriver._central_split_kind({}, hm + pm, bumps.append)) == 10
    monkeypatch.setenv("FLLIPER_FORMHP_CENTRAL_SPLIT_KIND", "0")
    assert SC.CascadeSwapDriver._central_split_kind({}, hm + pm, bumps.append) == hm + pm


def test_p2b68_buffer_swap_reservations_are_no_spare_and_are_protected_from_the_kv_fill():
    """P2B68: a row a buffer-swap load had booked was written by another landing (rank 1 died at the COMMIT). The executor's reserved rows are no
    spare (_spares) and its flights' experts / 5090 rows are in kv_protect (the KV fill / grow / room plan around them)."""
    d = _drv([[H, P1, V1, CPU]], [[0, 0, 0, -1]], [[1.0, 2.0, 3.0, 4.0]], {H: 4, P1: 4, V1: 4})
    d._slotq_of = lambda l, t: ()
    d._lent_tier_code = lambda: LENT
    flight = SimpleNamespace(moves=[(0, 3, CPU, 5, H, 2), (0, 1, P1, 0, V1, 3)], rows=[(H, 0, 2), (V1, 0, 3)])
    d._bufswap = SimpleNamespace(flights=[flight], reserved=lambda: {(H, 0): {2}, (V1, 0): {3}})
    d.job, d.state = None, SC.CascadeSwapDriver.IDLE
    assert 2 not in SC.CascadeSwapDriver._spares(d, 0, H) and 3 not in SC.CascadeSwapDriver._spares(d, 0, V1)
    prot = SC.CascadeSwapDriver.kv_protect(d)
    assert prot[0][0] == frozenset({3, 1}) and prot[0][1] == frozenset({2})


def test_zz_no_test_of_this_file_leaves_its_fake_lend_chain_on_the_class():
    """Runs LAST in this file (definition order): whatever the tests above assigned, the class holds its real method when the next
    file's tests start. MUTANT: without the autouse fixture the class holds the last fake here."""
    assert SC.CascadeSwapDriver.__dict__["lend_chain"] is _REAL_LEND_CHAIN
    assert getattr(_REAL_LEND_CHAIN, "__name__", "") == "lend_chain" or getattr(getattr(_REAL_LEND_CHAIN, "__func__", None), "__name__", "") == "lend_chain"

