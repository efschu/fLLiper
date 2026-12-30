# SPDX-License-Identifier: Apache-2.0
"""formhp-vramboss-s4d-1109: the S4-Nachtrag (N2-N4) -- the peer room's cascade jobs.

  D1  the 'peer-out' job: the plan thread computes the 3080 tail's victims over the aux key / snapshot (``_aux_compute``), the scheduler thread takes them at a plan
      boundary (the cascade bound of the tier FIRST), the commit sends the ROWS LEND_ROOM, the ack is read at the next plan boundary; the RETURN likewise;
  D2  no move inside the 3080: the tail is CHOSEN where the fewest hot experts sit (``peer_tail_plan``); ``fhpr_maxreq`` of the allocator;
  D3  the way home: after the RETURN's ack the bound is lifted and the CPU victims return in a one-way DOWN job ('peer-back'); the V100 victims stay.

CPU only (a driver double over the real planning functions, the real ROWS host protocol over a fake control channel). One file, plain pytest, never -n."""
from __future__ import annotations

import os
import time
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_v100_room_1106 as TR  # noqa: E402
from flliper.srt import formhp_peer_rows as pr  # noqa: E402
from flliper.srt import formhp_v100_room as vr  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

T4, T5 = TR.T4, TR.T5
VRAMHAUS_ON = True
MIB = 1 << 20


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_PEER_RELAY", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMBOSS_PEER_BACK", raising=False)
    vh.reset_for_tests()
    vh._LOG.keep_lines = 400
    vh._LOG.lines.clear()
    pr.reset_for_tests()
    vr.reset_for_tests()
    sc._AUX_TL.snap = None
    from flliper.srt import formhp_peer_vramask as _v1
    _v1.reset_for_tests()
    yield
    _v1.reset_for_tests()
    vh.reset_for_tests()
    pr.reset_for_tests()
    vr.reset_for_tests()
    sc._AUX_TL.snap = None


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the world: 2 layers x 16 experts (host 0-3 / peer1 4-5 / peer2 6-7 / x16 8-9 / x4 10-11 / CPU 12-15), peer1's arena has 6 slots (2 used), V100 homes, CPU rows
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _world(v100_homes=(2, 2), peer_cap=6, cpu_free=16, background=False):
    d = TR._driver(host_rows=6)
    for l in range(2):
        d._caps[(l, TIER_PEER1)] = peer_cap
    d.add_spare_slots(T4, [v100_homes[0]] * 2)
    d.add_spare_slots(T5, [v100_homes[1]] * 2)
    d.room_tiers, d.v100_room = (T4, T5), True
    d.store = types.SimpleNamespace(host=d.store.host, cpu={l: [object()] * (4 + cpu_free) for l in range(2)}, open_rows=lambda l: set())
    d.settings = types.SimpleNamespace(flip=True, idle_push=False, background=background, ring_slots=0)
    d._flip_on = lambda: True
    d._flip_ready = lambda: True
    d.room_held = lambda: False
    d.room_victims = lambda: {}
    d.holder = {}
    d.jobs_done = 0
    d._ring_compute = lambda caps, used: []
    return d


def _launched(d):
    out = []
    d._launch = lambda job: out.append(job)
    return out


def _room_of(d):
    r = d._aux_step()
    assert r is not None, "the synchronous aux step computed nothing"
    return r[1]


def _fake_control(acks=None):
    """The control channel of the ROWS host protocol: records the sends, answers ``verify`` / ``take_nacks`` as told."""
    c = types.SimpleNamespace(sent=[], acked=True, nacks={}, unacked=False, strict=False, capacity=False)

    def preflight(n):
        # the REAL HostControl.preflight answers "table record N is not acked by every peer yet" while the record just sent (the COMMIT) is outstanding (review s4d P1)
        if c.capacity:
            return f"{n} cells exceed the control capacity 64"
        if c.strict and c.unacked:
            return f"table record {len(c.sent)} is not acked by every peer yet"
        return None
    c.preflight = preflight
    c.send = lambda cells, digest, kind=None, job=None: c.sent.append((np.asarray(cells).copy(), kind, int(job)))
    c.verify = lambda block=False: bool(c.acked)
    c.take_nacks = lambda job: list(c.nacks.get(int(job), []))
    return c


@pytest.fixture
def ctl(monkeypatch):
    from flliper.srt.layers.moe import formhp_control as fc

    monkeypatch.setattr(fc, "tier_map_digest", lambda m, prefer_host=False: 0)
    return _fake_control()


def _attach(d, ctl):
    d.peer_room_attach(ctl, object(), pr)
    vh.BOSS.peer_room_starter = d._peer_room_start
    vh.BOSS.peer_room_executor = d._peer_room_exec_return


# ---------------------------------------------------------------------------------------------------------------------------------------------
# D1
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_d1_t1_a_peer_room_request_moves_the_aux_key_and_the_spare_generation():
    d = _world()
    k0, g0 = d._aux_key(), d._spare_gen if hasattr(d, "_spare_gen") else 0
    seq = d.peer_room_request(1, {0: 1, 1: 1}, 100.0)
    k1 = d._aux_key()
    assert k1 != k0 and getattr(d, "_spare_gen", 0) == g0 + 1
    assert k1[5][-1] == ((1, seq, "want-out"),)                                   # the room field carries (tier, seq, state)
    d._peer_room_put(1, state="out-launched")
    assert d._aux_key() != k1                                                      # a state change makes a result computed before it stale
    assert sc._AUX_KEY_NAMES[5] == "room"                                          # the name list stays: the field lies inside "room"
    info = d.peer_room_info()
    assert info[1]["state"] == "out-launched" and info[1]["kept"] == {0: 1, 1: 1} and info[1]["seq"] == seq


def test_d1_t2_the_synchronous_aux_step_plans_the_tail_to_the_v100s_then_the_cpu():
    d = _world(v100_homes=(1, 0))                                                  # x16 has ONE free home per layer, x4 none -> the rest goes to the CPU
    seq = d.peer_room_request(1, {0: 0, 1: 0}, 100.0)                              # the whole arena is the tail: experts 4, 5 of both layers leave
    room = _room_of(d)
    assert room is not None and room[1] == f"peer-out:1:{seq}", room
    mv = room[0]
    assert len(mv) == 4 and all(m[2] == 1 and m[3] >= 0 for m in mv)               # every move starts on tier 1, at/above kept (0)
    assert all(m[4] in (T4, TIER_CPU) for m in mv)                                 # never 1 -> 1 / 1 -> 2 (D2: no move inside the 3080s)
    assert [m[4] for m in sorted(mv, key=lambda m: (m[0], -d.executor.heat[m[0]][m[1]]))] == [T4, TIER_CPU, T4, TIER_CPU]   # V100 homes first, the CPU as the rest
    assert {m[1] for m in mv} == {4, 5}


def test_d1_t2b_without_the_relay_only_the_cpu_takes_the_victims(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_RELAY", "0")
    d = _world()
    d.peer_room_request(1, {0: 0, 1: 0}, 100.0)
    room = _room_of(d)
    assert room[0] and all(m[4] == TIER_CPU for m in room[0]), room                # a 3080 -> V100 move is the relay's path: off -> CPU only (pinned)


def test_d1_t3_the_take_sets_the_cascade_bound_before_the_launch():
    d = _world()
    log = []
    orig = sc.CascadeSwapDriver.set_peer_row_bound
    d.set_peer_row_bound = lambda tier, rows: (log.append(("bound", int(tier), None if rows is None else dict(rows))), orig(d, tier, rows))[1]
    launched = []
    d._launch = lambda job: (log.append(("launch", job.room, getattr(job, "peer_tier", None))), launched.append(job))[1]
    seq = d.peer_room_request(1, {0: 1, 1: 1}, 100.0)
    room = _room_of(d)
    assert sc.CascadeSwapDriver._launch_moves(d, room[0], room[1]) is True
    assert log[0] == ("bound", 1, {0: 1, 1: 1}) and log[1] == ("launch", "peer-out", 1), log      # the bound FIRST
    assert d._spares(0, 1) == [] and d._spares(1, 1) == []                           # no spare at / above the kept rows (kept 1, the arena's 6 slots)
    e = d.peer_room_info()[1]
    assert e["state"] == "out-launched" and launched[0].peer_seq == seq


def test_d1_t4_build_items_of_the_started_job_does_not_raise_relay_and_up():
    d = _world(v100_homes=(1, 0))
    d.mailbox = types.SimpleNamespace(slots=8, bar=None)
    d.peer_room_request(1, {0: 0, 1: 0}, 100.0)
    room = _room_of(d)
    jobs = _launched(d)
    assert sc.CascadeSwapDriver._launch_moves(d, room[0], room[1]) is True
    job = jobs[0]
    d._build_items(job)                                                             # 3080 -> V100 over the relay, 3080 -> CPU as UP items: no FormhpControlError
    assert job.relay and all(isinstance(k, tuple) for k in job.relay)
    assert any(int(m[4]) == TIER_CPU for m in job.moves) and len(job.up) + len(job.bup) >= 2
    assert not job.local and all(it[4] == 1 for it in job.down)                      # the DOWN halves of the relay leave tier 1


def test_d1_t5_commit_sends_lend_room_ack_lands_nack_marks_the_card(ctl):
    d = _world()
    _attach(d, ctl)
    seq = d.peer_room_request(1, {0: 1, 1: 1}, 100.0)
    room = _room_of(d)
    jobs = _launched(d)
    sc.CascadeSwapDriver._launch_moves(d, room[0], room[1])
    vh.BOSS._peer_room[1] = {"kept": {0: 1, 1: 1}, "mib": 100.0, "job": -1, "state": "out"}
    t = d.executor.tables
    for l, e, _st, _sa, dt, da in jobs[0].moves:                                          # the commit's flip of the mirror (the tail is empty when the hook runs)
        t.tier_of[l][e], t.slot_of[l][e] = dt, da
    d._peer_room_committed(jobs[0])
    assert d.peer_room_info()[1]["state"] == "lend-sent"
    cells, kind, job_id = ctl.sent[-1]
    assert (job_id & 3) == pr.OP_LEND_ROOM and sorted((int(c[0]), int(c[3])) for c in cells) == [(0, 1), (1, 1)]    # OP_LEND_ROOM with the kept rows
    vh.BOSS._ep_open = True                                                              # the prefill episode is open (P2a: a room landing after its end goes straight back)
    d._peer_room_poll()
    assert d.peer_room_info()[1]["state"] == "lent" and vh.BOSS._peer_room[1]["state"] == "lent"      # ACK -> lent + peer_room_landed(True)
    # NACK on another tier: the card is marked not lendable, the bound is lifted, the entry is gone, the Hauptverteiler told
    d2 = _world()
    _attach(d2, ctl)
    d2.peer_room_request(1, {0: 1, 1: 1}, 100.0)
    d2._peer_room_put(1, state="out-launched")
    vh.BOSS._peer_room[1] = {"kept": {0: 1}, "mib": 50.0, "job": -1, "state": "out"}
    d2._launch = lambda job: None
    d2.set_peer_row_bound(1, {0: 1, 1: 1})
    d2._peer_room_lend(1)
    nack_job = d2.peer_room_info()[1]["job"] if False else int(d2._peer_room_req[1]["lend_job"])
    ctl.nacks[nack_job] = [{"why": "no allocator on the peer", "expert": pr.NACK_NO_BACKEND}]   # pf2bfix2-1110: a PERMANENT code marks the card for the boot
    d2._peer_room_poll()
    assert 1 not in d2.peer_room_info() and 1 in pr.HOST_NOT_LENDABLE and 1 not in vh.BOSS._peer_room
    assert d2._spares(0, 1) == [2, 3, 4, 5]                                              # the bound is lifted (the home range is the arena's again)


def test_d1_t6_a_stale_seq_is_dropped_and_counted():
    d = _world()
    s1 = d.peer_room_request(1, {0: 1, 1: 1}, 100.0)
    room = _room_of(d)
    s2 = d.peer_room_request(1, {0: 2, 1: 2}, 80.0)                                   # a newer request overwrote the state before the take
    assert s2 == s1 + 1
    jobs = _launched(d)
    assert sc.CascadeSwapDriver._launch_moves(d, room[0], room[1]) is False
    assert not jobs and d._peer_room_stats["stale"] == 1 and d.peer_room_info()[1]["state"] == "want-out" and d._spares(0, 1) != []   # nothing launched, no bound set


def test_d1_t7_the_return_nack_keeps_the_room_ack_lifts_the_bound_and_starts_the_way_home(ctl):
    d = _world()
    _attach(d, ctl)
    d.set_peer_row_bound(1, {0: 1, 1: 1})
    d._peer_room_req = {1: {"kept": {0: 1, 1: 1}, "mib": 100.0, "seq": 7, "state": "lent", "job": 3, "victims": {(0, 5): TIER_CPU, (1, 5): T4}}}
    vh.BOSS._peer_room[1] = {"kept": {0: 1, 1: 1}, "mib": 100.0, "job": -1, "state": "lent"}
    assert d.peer_room_release(1) is True and d.peer_room_info()[1]["state"] == "want-return"
    d._peer_room_poll()                                                                # the RETURN goes out at this plan boundary
    assert d.peer_room_info()[1]["state"] == "return-sent" and (ctl.sent[-1][2] & 3) == pr.OP_RETURN
    ret_job = ctl.sent[-1][2]
    ctl.nacks[ret_job] = [{"why": "pool live"}]
    d._peer_room_poll()                                                                # NACK: the pool lives -> lent again, the book is back for the next episode end
    assert d.peer_room_info()[1]["state"] == "lent" and vh.BOSS._peer_room[1]["state"] == "lent"
    assert d._spares(0, 1) == []                                                       # the bound stays
    assert d.peer_room_release(1) is True
    d._peer_room_poll()
    ret2 = ctl.sent[-1][2]
    ctl.nacks.pop(ret_job, None)
    d._peer_room_poll()                                                                # ACK: host_result lifted the bound; the state is "back" (the CPU victim has a way home)
    assert d.peer_room_info()[1]["state"] == "back" and d._spares(0, 1) == [2, 3, 4, 5]
    assert d.peer_room_release(1) is False                                             # only from "lent"


def test_d1_the_poll_is_a_dict_read_without_requests_and_never_waits():
    d = _world()
    d._peer_room_poll()                                                                # nothing: no state, no channel needed
    assert not d.__dict__.get("_peer_room_req")


def test_d1_the_cascade_hooks_are_at_the_plan_boundary_not_the_round_path():
    import inspect

    src = inspect.getsource(sc.CascadeSwapDriver._plan_body)
    assert src.index("_peer_room_poll") < src.index("self._aux_step()")               # read the ack where the job is taken: the plan boundary
    assert "_peer_room_poll" not in inspect.getsource(sc.CascadeSwapDriver.tick)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# D2 -- peer_tail_plan
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _tail_world(heat_rows, pinned=None, slots=4):
    L = len(heat_rows)
    tier_of = np.full((L, 8), -1, np.int64)
    slot_of = np.full((L, 8), -1, np.int64)
    for l in range(L):
        for s in range(slots):
            tier_of[l][s], slot_of[l][s] = TIER_PEER1, s
    heat = np.zeros((L, 8))
    for l, h in enumerate(heat_rows):
        heat[l][:len(h)] = h
    return tier_of, slot_of, heat, (lambda l: set((pinned or {}).get(l, ())))


SB = 100


def test_d2_t1_the_tail_comes_from_the_layer_whose_top_slots_are_cold():
    tier_of, slot_of, heat, pin = _tail_world([[5, 5, 0.1, 0.1], [5, 5, 10, 10]])
    kept, moved_heat, moves = vr.peer_tail_plan(tier_of, slot_of, heat, TIER_PEER1, [4, 4], SB, 2 * SB, SB, pin)
    assert kept == {0: 2} and moved_heat == pytest.approx(0.2) and moves == 2            # layer A's top two slots, layer B untouched


def test_d2_t2_min_range_forces_a_minimum_tail_per_layer():
    tier_of, slot_of, heat, pin = _tail_world([[5, 5, 0.1, 0.1], [5, 5, 10, 10]])
    kept, moved_heat, moves = vr.peer_tail_plan(tier_of, slot_of, heat, TIER_PEER1, [4, 4], SB, 1 * SB, 3 * SB, pin)
    assert kept == {0: 1} and moves == 3                                                  # the first extension of a layer is ceil(min_range / slot) = 3 slots, though one slot would do
    kept2, _h, _m = vr.peer_tail_plan(tier_of, slot_of, heat, TIER_PEER1, [4, 4], SB, 1 * SB, 1 * SB, pin)
    assert kept2 == {0: 3}                                                                # the room's own min range = 1 slot


def test_d2_t3_a_pinned_expert_in_the_top_slot_excludes_the_layer():
    tier_of, slot_of, heat, pin = _tail_world([[5, 5, 0.1, 0.1], [5, 5, 10, 10]], pinned={0: {3}})
    kept, moved_heat, moves = vr.peer_tail_plan(tier_of, slot_of, heat, TIER_PEER1, [4, 4], SB, 2 * SB, SB, pin)
    assert 0 not in kept and kept == {1: 2} and moved_heat == pytest.approx(20.0)         # A's top is pinned -> B takes it (hot, but the only way)


def test_d2_t4_unsatisfiable_gives_nothing_and_the_starter_names_the_reason():
    tier_of, slot_of, heat, pin = _tail_world([[5, 5, 0.1, 0.1]], pinned={0: {3, 2, 1, 0}})
    assert vr.peer_tail_plan(tier_of, slot_of, heat, TIER_PEER1, [4], SB, SB, SB, pin) == ({}, float("inf"), 0)
    assert vr.peer_tail_plan(tier_of, slot_of, heat, TIER_PEER1, [4], SB, 9 * SB, SB) == ({}, float("inf"), 0)    # more than the arena has
    d = _world()
    d.executor._pinned = lambda l: frozenset({4, 5})                                   # every expert of tier 1 pinned in both layers
    d.peer_room_attach(_fake_control(), object(), pr)
    why = d._peer_room_start(1, {}, 24.0)
    assert why and "Schwanz unmöglich" in why and 1 not in d.peer_room_info()


def test_d2_the_free_slots_cost_nothing_so_the_empty_tail_needs_no_move():
    tier_of, slot_of, heat, pin = _tail_world([[5, 5, 0.1, 0.1]], slots=2)               # experts in slots 0,1; slots 2,3 are free homes
    kept, moved_heat, moves = vr.peer_tail_plan(tier_of, slot_of, heat, TIER_PEER1, [4], SB, 2 * SB, SB, pin)
    assert kept == {0: 2} and moved_heat == 0.0 and moves == 0                            # the two free slots are the tail: nobody has to move


def test_d2_the_starter_takes_the_tail_from_the_plan_and_the_request_carries_it():
    d = _world()
    d.executor._pinned = lambda l: ()
    d.peer_room_attach(_fake_control(), object(), pr)
    mib = (2 * 6 - 4) * (d._peer_slot_bytes() / MIB)                                      # most of the free homes of both layers
    assert d._peer_room_start(1, {}, mib) is None
    e = d.peer_room_info()[1]
    assert e["state"] == "want-out" and e["kept"] and all(0 <= k < 6 for k in e["kept"].values())
    assert d._peer_room_start(1, {}, mib).startswith("auf Karte 1 läuft schon")


def test_d2_fhpr_maxreq_is_the_largest_single_request(tmp_path):
    import ctypes
    import shutil

    if shutil.which("gcc") is None:
        pytest.skip("no gcc on this test host")
    path, how = pr.build_allocator(str(tmp_path))
    assert path is not None, how
    lib = pr._load(path)
    lib.fhpr_malloc.restype = ctypes.c_void_p
    lib.fhpr_malloc.argtypes = [ctypes.c_ssize_t, ctypes.c_int, ctypes.c_void_p]
    assert lib.fhpr_maxreq() == 0
    assert lib.fhpr_add(1 << 30, 1 << 20)
    lib.fhpr_malloc(3000, 0, None)
    lib.fhpr_malloc(70000, 0, None)
    lib.fhpr_malloc(1000, 0, None)
    assert lib.fhpr_maxreq() == 70144                                                     # 512-rounded, the largest of the three
    pr._ST["lib"] = lib
    pr._ST["lent"] = {0: 1}
    assert pr.pool_stats()["maxreq_mib"] == pytest.approx(70144 / MIB)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# D3 -- peer_back_moves / the way home
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _back_tables():
    L, E = 2, 16
    tier_of = np.full((L, E), TIER_HOST, np.int64)
    slot_of = np.arange(E, dtype=np.int64)[None, :].repeat(L, 0)
    cpu_row = np.full((L, E), -1, np.int64)
    for l in range(L):
        tier_of[l][4], slot_of[l][4] = TIER_PEER1, 0                                      # a 3080 expert that stayed (kept row 0)
        for e, row in ((5, 0), (6, 1), (7, 2), (8, 3)):
            tier_of[l][e], slot_of[l][e], cpu_row[l][e] = TIER_CPU, -1, row               # CPU victims
        tier_of[l][9], slot_of[l][9] = T4, 0                                              # a V100 victim (stays)
    return tier_of, slot_of, cpu_row


def test_d3_t1_peer_back_moves_take_only_cpu_experts_into_freed_homes_hottest_first():
    tier_of, slot_of, cpu_row = _back_tables()
    heat = np.zeros((2, 16))
    heat[0][5], heat[0][6], heat[0][7], heat[0][9], heat[1][8] = 3.0, 9.0, 1.0, 100.0, 4.0
    freed = {0: [2, 3], 1: [2]}                                                              # the tail homes at/above kept
    mv = vr.peer_back_moves(tier_of, slot_of, cpu_row, heat, TIER_PEER1, freed, cap=8)
    assert [(m[0], m[1]) for m in mv] == [(0, 6), (1, 8), (0, 5)]                            # hottest first across layers, a home per move, layer 0 has two homes
    assert all(m[2] == TIER_CPU and m[4] == TIER_PEER1 and m[5] in freed[m[0]] for m in mv)
    assert (0, 9) not in {(m[0], m[1]) for m in mv}                                          # the V100 expert (heat 100) stays: no way V100 -> 3080
    assert [m[3] for m in mv] == [int(cpu_row[m[0]][m[1]]) for m in mv]                       # the source is the CPU row
    assert len(vr.peer_back_moves(tier_of, slot_of, cpu_row, heat, TIER_PEER1, freed, cap=1)) == 1
    only = vr.peer_back_moves(tier_of, slot_of, cpu_row, heat, TIER_PEER1, freed, cap=8, only={(0, 5)})
    assert [(m[0], m[1]) for m in only] == [(0, 5)]                                          # only the room's own victims when the book says so


def test_d3_t2_a_flip_job_of_cpu_to_tier1_moves_only_builds_down_items():
    d = _world()
    d.mailbox = types.SimpleNamespace(slots=8, bar=None)
    tier_of, slot_of, cpu_row = _back_tables()
    for l in range(2):                                                                       # the world's tables: CPU victims of tier 1 (experts 12, 13 of each layer)
        pass
    t = d.executor.tables
    mv = [(0, 12, TIER_CPU, int(t.cpu_row[0][12]), TIER_PEER1, 2), (1, 13, TIER_CPU, int(t.cpu_row[1][13]), TIER_PEER1, 3)]
    job = sc._Job(id=9, programs=[], planned={}, link=0, deferred=0)
    job.ring, job.flip, job.room = True, True, "peer-back"
    job.moves, job.ring_cells = mv, vr.cells_of(mv)
    d.holder = {}
    d._build_items(job)                                                                      # DOWN only: more DOWN than UP is allowed in a flip job -- no raise
    assert len(job.down) + len(job.bdown) == 2 and not job.up and not job.bup and not job.local


def test_d3_t3_the_bound_is_lifted_before_the_back_job_is_planned(ctl):
    d = _world()
    _attach(d, ctl)
    log = []
    orig = sc.CascadeSwapDriver.set_peer_row_bound
    d.set_peer_row_bound = lambda tier, rows: (log.append(("bound", None if rows is None else dict(rows))), orig(d, tier, rows))[1]
    orig_plan = sc.CascadeSwapDriver._plan_peer_room
    d._plan_peer_room = lambda pr_, sn: (log.append(("plan", sorted(pr_.values())[0][1])), orig_plan(d, pr_, sn))[1]
    # the room is lent, one CPU victim waits at (layer 0, expert 12)
    d.set_peer_row_bound(1, {0: 1, 1: 1})
    d._peer_room_req = {1: {"kept": {0: 1, 1: 1}, "mib": 100.0, "seq": 4, "state": "return-sent", "ret_job": 11, "job": 3, "victims": {(0, 12): TIER_CPU}}}
    log.clear()
    d._peer_room_poll()                                                                      # the ACK of the RETURN (host_result lifts the bound)
    assert d.peer_room_info()[1]["state"] == "back"
    room = _room_of(d)                                                                       # now the back job is computed
    assert log[0] == ("bound", None) and log[1] == ("plan", "back"), log                    # lifted FIRST, planned after
    assert room[1] == "peer-back:1:4" and [(m[0], m[1], m[2], m[4]) for m in room[0]] == [(0, 12, TIER_CPU, 1)] and room[0][0][5] >= 1


def test_d3_the_commit_of_the_back_job_ends_the_request_and_the_switch_off_keeps_the_cpu_victims(ctl, monkeypatch):
    d = _world()
    _attach(d, ctl)
    d._peer_room_req = {1: {"kept": {0: 1, 1: 1}, "mib": 100.0, "seq": 4, "state": "back", "job": 3, "victims": {(0, 12): TIER_CPU}}}
    job = types.SimpleNamespace(room="peer-back", peer_tier=1, peer_seq=4, moves=[])
    d._peer_room_committed(job)
    assert 1 not in d.peer_room_info() and d._peer_room_stats["back_done"] == 1
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMBOSS_PEER_BACK", "0")
    d._peer_room_req = {1: {"kept": {0: 1}, "mib": 10.0, "seq": 5, "state": "return-sent", "ret_job": 12, "job": 3, "victims": {(0, 12): TIER_CPU}}}
    d._peer_room_poll()
    assert 1 not in d.peer_room_info()                                                       # peer-back off: nothing planned, the entry ends with the RETURN's ack


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the Hauptverteiler side: price without a way home for V100 victims, the forced room, the info, the wiring
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_d3_price_the_v100_victims_cost_no_way_home_the_cpu_victims_do():
    h = vh.arm(0, 32607, plan_line_mib=1024.0, hard_floor_mib=656.0, clock=lambda: 1000.0, sink=vh._LineSink())
    h.measure(free_mib=1100.0, owners={vh.ROOM: 0.0, vh.EXPERTS: 11544.0}, slot_mib=1068.0, room_ceiling_mib=10441.0, move_mib=24.0)
    for rows in (512, 1024, 2048, 4096, 8192):
        h.note_prefill_pass(rows, 190.0 + 0.05 * rows)
    for m in (50, 100, 150):
        vh.BOSS.note_dests({"4": m}, 100.0 + 8.0 * m)                                      # tier 4 = card 3, measured out line
    view = {"w": 2048.0, "a": 300.0, "b": 0.29297, "stage": 0.0, "knee": 0.0, "have": 1924.0, "plan": 1024.0}
    info = {1: {"lend_ok": True, "ceiling_mib": 4000.0, "targets": [(3, 500)]}}              # every victim fits the V100: no CPU victim
    pw = vh.BOSS.plan_width(8192, 60000, 1024, 64, {1: view}, rooms=info)
    moves = -(-1800 // 24)
    out = 100.0 + 8.0 * moves
    assert pw.w == 8192 and pw.price_ms[1] == pytest.approx(out, rel=0.02)                  # out only (before D3: out x 2)
    for m in (30, 60, 90):
        vh.BOSS.note_dests({"cpu": m}, 300.0 + 10.0 * m)                                    # the CPU line (card -1): 300 ms + 10 ms / move
    targets = [(3, 20), (-1, 1 << 30)]                                                       # 20 places on the V100, the other 55 victims on the CPU
    info2 = {1: {"lend_ok": True, "ceiling_mib": 4000.0, "targets": targets}}
    vh.BOSS._last_width = None
    pw2 = vh.BOSS.plan_width(8192, 60000, 1024, 64, {1: view}, rooms=info2)
    vc = vh.BOSS._victim_cost(moves, targets)[0]
    assert pw2.w == 8192 and pw2.price_ms[1] == pytest.approx(vc + vc * 55.0 / moves, rel=0.02)   # out + the way home of the 55 CPU victims (the out price while 'peer-back' is unmeasured)
    for _ in range(3):
        vh.BOSS.note_dests({"peer1": 55}, 400.0, "peer-back")                                # the receiving 3080's way-home line is measured: 400 ms flat
    vh.BOSS._last_width = None
    pw3 = vh.BOSS.plan_width(8192, 60000, 1024, 64, {1: view}, rooms=info2)
    assert pw3.price_ms[1] == pytest.approx(vc + 400.0, rel=0.02)


def test_d3_the_victim_split_counts_the_cpu_rest():
    assert vh.Hauptverteiler._victim_cpu_moves(75, [(3, 20), (-1, 1 << 30)]) == 55
    assert vh.Hauptverteiler._victim_cpu_moves(75, [(3, 500)]) == 0
    assert vh.Hauptverteiler._victim_cpu_moves(75, [(3, 20)]) == 55                          # nothing else takes them: the CPU, as the rest


def test_d3_note_dests_keeps_the_peer_back_side_apart_from_the_out_prices():
    for _ in range(3):
        vh.BOSS.note_dests({"peer1": 40}, 300.0, "peer-back")
        vh.BOSS.note_dests({"4": 40}, 200.0, "peer-out")
    assert vh.BOSS.dir_cost(1, "peer-back", 40) is not None                                    # the receiving 3080's way-home line
    assert vh.BOSS.dir_cost(3, "out", 40) is not None and vh.BOSS.dest_cost(1, 40) is None      # peer-back is no out price of card 1; peer-out feeds card 3's
    assert vh.BOSS.dest_cost(3, 40) is not None


def test_the_forced_room_starts_once_at_the_first_long_prefill_only_with_the_test_switch(monkeypatch):
    seen = []
    vh.BOSS.peer_room_starter = lambda c, k, m: seen.append((c, dict(k), m)) or None
    assert vh.BOSS.force_peer_room(40000) is False and not seen                              # default 0 = off
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMBOSS_PEER_ROOM_FORCE_MIB", "900")
    assert vh.BOSS.force_peer_room(4000) is False                                              # a rest under 8192: not yet
    assert vh.BOSS.force_peer_room(40000) is True and seen == [(1, {}, 900.0)]
    assert vh.BOSS.force_peer_room(40000) is False and len(seen) == 1                          # once per boot
    assert 1 in vh.BOSS._peer_room and vh.BOSS.counters["peer_room_forced"] == 1
    assert any("FORCE_MIB=900" in ln for ln in vh._LOG.lines)


def test_peer_room_info_is_the_mechanisms_answer_for_the_chunk_fit(ctl):
    d = _world()
    d.executor._pinned = lambda l: frozenset({4})
    d.settings.ring_slots = 1
    assert pr.peer_room_info() is None                                                         # no driver registered: no mechanism, S4a only
    _attach(d, ctl)
    pr.register_host_driver(d)
    info = pr.peer_room_info()
    # v100lend-host-1110 H2: the V100 tiers (card 3 / 4) are rows of the mechanism now (contract v2 §5.5) -- but WITHOUT a registered geometry they lend nothing (ceiling 0, lend_ok False)
    assert set(info) == {1, 2, 3, 4} and info[1]["lend_ok"] is True
    assert info[3]["lend_ok"] is False and info[3]["ceiling_mib"] == 0.0 and info[3]["backend"] == "release" and info[1]["backend"] == "pool"
    sb = d._peer_slot_bytes() / MIB
    assert info[1]["ceiling_mib"] == pytest.approx(2 * (6 - 1) * sb)                          # per layer: cap 6 - max(1 pinned, ring seed 1)
    tg = info[1]["targets"]
    assert tg[-1] == (-1, 1 << 30) and all(c not in (1,) for c, _n in tg)                      # the CPU last; never the card itself
    pr.HOST_NOT_LENDABLE[1] = "NACK"
    assert pr.peer_room_info()[1]["lend_ok"] is False and pr.lendable_mib(2) > 0


def test_the_construction_wires_the_mechanism_into_the_hauptverteiler():
    import inspect

    from flliper.srt import formhp_construct as FC

    src = inspect.getsource(FC)
    assert "_drv.peer_room_attach(" in src and "register_host_driver(_drv)" in src
    assert "_vh_h.BOSS.peer_room_starter = _drv._peer_room_start" in src and "_vh_h.BOSS.peer_room_executor = _drv._peer_room_exec_return" in src


def test_the_switches_are_declared_on():
    from flliper.srt.environ import envs

    assert bool(envs.FLLIPER_FORMHP_VRAMBOSS_PEER_BACK.get()) is True
    assert int(envs.FLLIPER_FORMHP_VRAMBOSS_PEER_ROOM_FORCE_MIB.get()) == 0


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the peer side without a cold share (D0b boots): the round enters the room pool; the POOL line
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _Cuda:
    def __init__(self):
        self.free, self.total, self.allocated, self.reserved, self.peak = 2000 * MIB, 20480 * MIB, 335 * MIB, 556 * MIB, 335 * MIB

    def mem_get_info(self, *a, **k):
        return self.free, self.total

    def memory_allocated(self, *a, **k):
        return self.allocated

    def memory_reserved(self, *a, **k):
        return self.reserved

    def max_memory_allocated(self, *a, **k):
        return self.peak

    def max_memory_reserved(self, *a, **k):
        return self.reserved

    def reset_peak_memory_stats(self, *a, **k):
        self.peak = self.allocated

    def empty_cache(self):
        pass


def test_a_board_round_enters_the_room_pool_and_leaves_it_before_the_measurement(monkeypatch):
    from flliper.srt import formhp_peer_vram as pv
    from flliper.srt.layers.moe import formhp_peer_cold as PC

    log = []
    monkeypatch.setattr(PC, "_enter_room_pool", lambda: log.append("enter") or "CM")
    monkeypatch.setattr(PC, "_exit_room_pool", lambda cm: log.append(("exit", cm)))
    orig_end = pv.prefill_end
    monkeypatch.setattr(pv, "prefill_end", lambda tokens, **kw: log.append("measure") or orig_end(tokens, **kw))
    pv.detach_peer()
    pv.MEM["cuda"] = _Cuda()
    try:
        pv.attach_peer(PC.create_local(PC.ColdShare.layout_board_only(3)), 1, "cpu")
        pv.board_round_rows(300)
        pv.board_round_rows(300)
        assert log == ["enter"]                                                           # opened ONCE per round
        pv.board_round_end()
        assert log == ["enter", ("exit", "CM"), "measure"]                                 # left before the round is measured
        assert pv.board_round_end() is None and log.count("enter") == 1
    finally:
        pv.detach_peer()
        pv.MEM["cuda"] = None


def test_the_pool_line_names_peak_spills_and_the_largest_request_once_per_episode(caplog):
    import logging

    class _Lib:
        def fhpr_total(self): return 300 * MIB
        def fhpr_live(self): return 10 * MIB
        def fhpr_peak(self): return 200 * MIB
        def fhpr_fails(self): return 0
        def fhpr_spills(self): return 2
        def fhpr_spill_live(self): return 0
        def fhpr_spill_peak(self): return 40 * MIB
        def fhpr_maxreq(self): return 64 * MIB
        def fhpr_blocks(self): return 1

    pr._ST.update(lib=_Lib(), lent={0: 1, 1: 1}, room_mode=True, room_rounds=0)
    with caplog.at_level(logging.INFO):
        pr.note_pool_round()
        pr.note_pool_round()
    lines = [r.getMessage() for r in caplog.records if " POOL " in r.getMessage()]
    assert len(lines) == 1                                                                  # the first round of the episode says it
    ln = lines[0]
    assert "room_mode=1" in ln and "peak_mib=200" in ln and "spills=2" in ln and "spill_peak_mib=40" in ln and "maxreq_mib=64.0" in ln and "rounds=1" in ln
    pr._ST["lib"] = None


# ---------------------------------------------------------------------------------------------------------------------------------------------
# D2 in the price: the tail's experts (not "all slots") and their heat weight the cold term; no tail -> no room, the reason named
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _measured_boss():
    h = vh.arm(0, 32607, plan_line_mib=1024.0, hard_floor_mib=656.0, clock=lambda: 1000.0, sink=vh._LineSink())
    h.measure(free_mib=1100.0, owners={vh.ROOM: 0.0, vh.EXPERTS: 11544.0}, slot_mib=1068.0, room_ceiling_mib=10441.0, move_mib=24.0)
    for rows in (512, 1024, 2048, 4096, 8192):
        h.note_prefill_pass(rows, 190.0 + 0.05 * rows)
    for m in (50, 100, 150):
        vh.BOSS.note_dests({"4": m}, 100.0 + 8.0 * m)
    return h


_VIEW = {"w": 2048.0, "a": 300.0, "b": 0.29297, "stage": 0.0, "knee": 0.0, "have": 1924.0, "plan": 1024.0}


def test_d2_t4_no_tail_possible_means_no_peer_room_and_the_reason_is_named():
    _measured_boss()
    info = {1: {"lend_ok": True, "ceiling_mib": 4000.0, "targets": [(3, 500)], "tail_fn": lambda mib: None}}
    pw = vh.BOSS.plan_width(8192, 60000, 1024, 64, {1: dict(_VIEW)}, rooms=info)
    assert pw.w == 2048 and not pw.room_mib and "Schwanz auf Karte 1 unmöglich" in pw.why, pw.why


def test_d2_the_price_counts_the_tails_experts_and_weights_the_cold_term_by_their_heat():
    _measured_boss()
    vh.BOSS._eff_lent[:] = [30.0, 30.0]
    vh.BOSS._eff_free[:] = [20.0, 20.0]
    vh.BOSS.note_episode_rounds(100, same_episode=False)
    vh.BOSS.note_episode_rounds(104, same_episode=True)
    cold = 10.0 * 4 * 8                                                                  # 10 ms x D4 x 8 passes (as in the s4 file)
    seen = []
    # a tail of 30 experts only (the rest free slots), cold ones: heat 2 each against a tier mean of 4 -> weight 0.5
    info = {1: {"lend_ok": True, "ceiling_mib": 4000.0, "targets": [(3, 500)], "tail_fn": lambda mib: seen.append(mib) or (30, 60.0, 4.0)}}
    pw = vh.BOSS.plan_width(8192, 60000, 1024, 64, {1: dict(_VIEW)}, rooms=info)
    assert pw.w == 8192 and seen and seen[-1] == pytest.approx(1800.0, abs=2.0)             # asked per candidate width (4096: 600 MiB, 8192: 1800 MiB)
    assert pw.price_ms[1] == pytest.approx((100.0 + 8.0 * 30) + 0.5 * cold, rel=0.02)    # 30 victims (not ceil(1800 / 24) = 75), the cold term halved
    vh.BOSS._last_width = None
    info0 = {1: {"lend_ok": True, "ceiling_mib": 4000.0, "targets": [(3, 500)], "tail_fn": lambda mib: (0, 0.0, 4.0)}}   # an empty tail: nobody moves, nothing runs cold
    pw0 = vh.BOSS.plan_width(8192, 60000, 1024, 64, {1: dict(_VIEW)}, rooms=info0)
    assert pw0.w == 8192 and pw0.price_ms[1] == pytest.approx(0.0, abs=1e-6)


def test_d2_the_driver_info_carries_a_tail_function_over_the_live_mirror(ctl):
    d = _world()
    d.executor._pinned = lambda l: ()
    _attach(d, ctl)
    pr.register_host_driver(d)
    fn = pr.peer_room_info()[1]["tail_fn"]
    sb = d._peer_slot_bytes() / MIB
    got = fn(3 * sb)                                                                       # 3 slots: the free homes of the arena (cap 6, 2 used) -> nobody has to move
    assert got is not None and got[0] == 0 and got[1] == 0.0
    big = fn(9 * sb)                                                                       # more than the free homes: experts of both layers' tails must move
    assert big is not None and big[0] >= 1 and big[2] > 0.0
    assert fn(100 * sb) is None                                                            # more than the arena holds: no tail


# ---------------------------------------------------------------------------------------------------------------------------------------------
# F3: the target order carries the LINK's prefill price, a near-tie never flutters, the far card is never refused
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _costs(monkeypatch, c3, c4):
    cur = {3: c3, 4: c4}
    monkeypatch.setattr(vh.BOSS, "dest_cost", lambda c, m: cur.get(c))
    return cur


LINK = {4: 11.1, 5: 3.3}                      # tier 4 = V100 r3 (x16), tier 5 = V100 r4 (Gen3 x4): the static link rates of the 7xa rig


def test_f3_the_link_price_puts_the_x16_card_first_although_its_job_is_dearer(monkeypatch):
    _costs(monkeypatch, 612.0, 572.0)                                                 # x16's job 612 ms, x4's 572 ms (equal software per expert, the link differs)
    assert vh.BOSS.target_order((4, 5), 64) == (5, 4)                                  # the job price alone: x4 first (the 40 ms are over the near-tie margin)
    vh.BOSS._order_mem.clear()
    got = vh.BOSS.target_order((4, 5), 64, link_gbs=LINK, hit_rows=300.0, row_bytes=20480.0)
    assert got == (4, 5)                                                               # + 64 x 300 x 20 KiB over 11.1 vs 3.3 GB/s: 35 ms against 119 ms -> x16 first
    ln = [x for x in vh._LOG.lines if "ev=target_order" in x][-1]
    assert "mit Linkpreis" in ln and "Link 11.1 GB/s Prefill 35" in ln and "Link 3.3 GB/s Prefill 119" in ln, ln


def test_f3_no_link_input_means_the_old_order(monkeypatch):
    _costs(monkeypatch, 612.0, 572.0)
    for kw in ({}, {"link_gbs": LINK}, {"link_gbs": LINK, "hit_rows": 300.0}, {"link_gbs": {4: 11.1}, "hit_rows": 300.0, "row_bytes": 20480.0}):
        vh.BOSS._order_mem.clear()
        assert vh.BOSS.target_order((4, 5), 64, **kw) == (5, 4), kw                    # unmeasured (a missing input / a card without a rate) = no link term at all


def test_f3_a_near_tie_does_not_flutter_between_4_5_and_5_4(monkeypatch):
    cur = _costs(monkeypatch, 83.0, 83.0)
    heads = []
    for i in range(40):                                                                # the 7xa flutter: k4 83 ms / k3 83 ms, then a 1-3 ms swing either way
        cur[3], cur[4] = (83.0 + (i % 2) * 3.0, 83.0 + ((i + 1) % 2) * 3.0)
        heads.append(vh.BOSS.target_order((4, 5), 64)[0])
    assert set(heads) == {4}                                                           # the link order decides the tie ONCE, the order never turns
    lines = [x for x in vh._LOG.lines if "ev=target_order" in x]
    assert len(lines) == 1                                                             # one line: the order never changed after the first decision
    assert vh.BOSS.counters.get("target_order_hysteresis", 0) == 20                    # the effect counter: 20 of the 40 swings would have turned the order
    cur[3], cur[4] = 83.0, 40.0                                                        # a real difference (43 ms > margin): the order turns
    assert vh.BOSS.target_order((4, 5), 64)[0] == 5
    cur[3], cur[4] = 83.0, 80.0                                                        # back inside the margin: the NEW head stays (no turn back)
    assert vh.BOSS.target_order((4, 5), 64)[0] == 5 and vh.BOSS.counters["target_order_hysteresis"] >= 1


def test_f3_the_x4_card_is_never_refused_when_x16_is_full():
    tier_of, slot_of, _c = _back_tables()
    victims = {0: [0, 1, 2], 1: [3]}
    heat = np.arange(32, dtype=np.float64).reshape(2, 16)
    homes = {(0, T4): [], (1, T4): [], (0, T5): [10, 11, 12], (1, T5): [20]}              # x16 (T4) has no free home in either layer; x4 (T5) has
    spares = lambda l, t: list(homes.get((l, t), []))                                       # noqa: E731
    mv = vr.room_moves(tier_of, slot_of, victims, heat, (T4, T5), spares, {T4: 10, T5: 10})
    assert len(mv) == 4 and all(m[4] == T5 for m in mv)                                    # every victim lands on x4: a full x16 refuses nothing, the CPU is not asked


def test_f3_the_exchange_plan_puts_a_hot_victim_on_the_full_x16_and_leaves_the_cold_one_to_x4():
    tier_of, slot_of, _c = _back_tables()
    for l in range(2):                                                                     # three x16 experts (10, 11, 12) in each layer, heats 5, 1, 9
        for e in (10, 11, 12):
            tier_of[l][e], slot_of[l][e] = T4, e - 10
    heat = np.zeros((2, 16))
    heat[:, 9], heat[:, 10], heat[:, 11], heat[:, 12] = 30.0, 5.0, 1.0, 9.0                # (expert 9 of the fixture is a x4 expert: hot, never the coldest of x16)
    tier_of[:, 9] = T5
    heat[0, 0], heat[0, 1], heat[1, 0] = 7.0, 0.5, 3.0                                    # the room victims' heat (experts 0, 1 of layer 0; 0 of layer 1)
    victims = {0: [0, 1], 1: [0]}
    full = lambda l, t: []                                                                  # noqa: E731  x16 has no free home anywhere
    pairs = vr.tier_swap_pairs(tier_of, slot_of, victims, heat, (T4, T5), full)
    # layer 0: the hot victim (7) takes the coldest x16 expert's place (heat 1); the 0.5 victim is cooler than the next x16 expert (5): no pair;
    # layer 1: victim heat 3 > the coldest x16 expert (1) -> a pair as well
    assert pairs == [(0, 0, 11, T4), (1, 0, 11, T4)]
    assert vr.tier_swap_pairs(tier_of, slot_of, victims, heat, (T4, T5), full, margin=4.0) == [(0, 0, 11, T4)]   # a margin of 4x keeps the 3-vs-1 exchange out
    # a free home on x16 is used first (no exchange for the hottest victim); pinned experts never leave
    one_free = lambda l, t: [7] if (l, t) == (0, T4) else []                                # noqa: E731
    assert vr.tier_swap_pairs(tier_of, slot_of, {0: [0, 1]}, heat, (T4, T5), one_free) == []
    assert vr.tier_swap_pairs(tier_of, slot_of, victims, heat, (T4, T5), full, pinned=lambda l: {11}) != pairs
    assert vr.tier_swap_pairs(tier_of, slot_of, victims, heat, (T4, T5), full, held=lambda l, t: True) == []


def test_f3_the_glue_reads_the_links_inputs_from_the_drivers_own_measurements(monkeypatch):
    _costs(monkeypatch, 612.0, 572.0)
    ex = types.SimpleNamespace(peer_link_gbs=dict(LINK), prefill_lookups=480000.0, prefill_windows=100.0, E=16)
    drv = types.SimpleNamespace(executor=ex, link_row_bytes=20480.0)
    assert sc._link_inputs(drv) == (LINK, pytest.approx(300.0), 20480.0)                    # lookups per expert and window = 480000 / (100 x 16)
    vh.BOSS._order_mem.clear()
    assert sc._boss_target_order((4, 5), drv=drv) == (4, 5)                                 # the glue passes the three inputs -> x16 first
    vh.BOSS._order_mem.clear()
    assert sc._boss_target_order((4, 5), drv=types.SimpleNamespace(executor=types.SimpleNamespace(), link_row_bytes=0.0)) == (5, 4)   # nothing measured: as before
    vh.BOSS._order_mem.clear()
    assert sc._boss_target_order((4, 5, 3), src_card=1, drv=drv)[-1] == 3                    # a peer room's order: x16 first, the CPU last (F3 + D1)


def test_f3_the_construction_gives_the_driver_the_rows_bytes():
    import inspect

    from flliper.srt import formhp_construct as FC

    assert "_drv.link_row_bytes = 4 * int(parts.exchange.geometry.hidden_size)" in inspect.getsource(FC)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# robustness found in review: a dropped job re-arms the request; a peer room that lands after the 5090's own return still goes back at the next tick
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_d1_a_job_dropped_without_a_commit_rearms_the_request_instead_of_blocking_the_tier(ctl):
    d = _world()
    _attach(d, ctl)
    d._peer_room_req = {1: {"kept": {0: 1}, "mib": 10.0, "seq": 3, "state": "out-launched", "job": 5, "victims": {}}}
    d.job = types.SimpleNamespace(id=5)
    g0 = getattr(d, "_spare_gen", 0)
    d._peer_room_poll()
    assert d.peer_room_info()[1]["state"] == "out-launched"                            # the job is still the one in flight: nothing happens
    d.job = None                                                                         # a KV grow dropped it (kv_cancel): no commit, the job is gone
    d._peer_room_poll()
    assert d.peer_room_info()[1]["state"] == "want-out" and d._peer_room_stats["job_dropped"] == 1 and d._spare_gen == g0 + 1   # planned afresh
    d._peer_room_req = {1: {"kept": {0: 1}, "mib": 10.0, "seq": 4, "state": "back-launched", "job": 6, "victims": {(0, 12): TIER_CPU}}}
    d._peer_room_poll()
    assert d.peer_room_info()[1]["state"] == "back"                                      # the way home likewise


def test_s4b_a_peer_room_that_landed_after_the_5090_gave_back_goes_back_at_the_next_tick_without_a_line_per_tick():
    from test_formhp_vramboss_s4_1109 import _acct5090

    h = _acct5090(arm=True)
    h.measure(owners={vh.ROOM: 0.0, vh.EXPERTS: 11544.0})                               # the 5090's room is already back (nothing to give)
    vh.BOSS._peer_room[1] = {"kept": {}, "mib": 900.0, "job": 7, "state": "lent"}
    calls = []
    vh.BOSS.peer_room_executor = lambda c, why: calls.append(c) or (len(calls) >= 3)        # not lendable twice (still going out), then taken
    f = lambda **k: vh.TickFacts(room_mib=0.0, prefill_waits=k.get("pw", False), chain_decoded=False, next_admitted=0, kv_blocked=False,   # noqa: E731
                                 decode_batch=False, event=9, why="kein Prefill wartet")
    vh._LOG.lines.clear()
    h.tick(f(pw=True))                                                                    # a prefill waits: the episode is open, nothing goes back
    assert calls == []
    h.tick(f())
    h.tick(f())
    assert calls == [1, 1] and 1 in vh.BOSS._peer_room
    assert len([x for x in vh._LOG.lines if "ev=peer_room_return" in x]) == 1               # said once per room while it waits
    h.tick(f())
    assert calls == [1, 1, 1] and 1 not in vh.BOSS._peer_room                              # taken: the entry goes
    assert vh.BOSS.counters["peer_room_return_wait"] == 2


# ---------------------------------------------------------------------------------------------------------------------------------------------
# F4: the CPU takes a victim only when NO partner card has a free home
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _old_peer_room_moves(tier_of, slot_of, src_tier, kept, heat, tiers, spares, caps, held=lambda l, t: False):
    """The loop as it stood in 7c9267ae3 / D1 (the MUTANT): a tier whose job share is used up is skipped and the next tier -- the CPU, last -- takes the victim."""
    vic = vr.peer_room_victims(tier_of, slot_of, src_tier, kept)
    cand = sorted(((-float(heat[l][e]), l, e) for l, es in vic.items() for e in es))
    free, out = {}, []
    for _h, l, e in cand:
        for t in tiers:
            if caps.get(int(t), 0) <= 0 or held(l, int(t)):
                continue
            k = (l, int(t))
            if k not in free:
                free[k] = list(spares(l, int(t)))
            if not free[k]:
                continue
            out.append((l, e, int(src_tier), int(slot_of[l][e]), int(t), int(free[k].pop(0))))
            caps[int(t)] -= 1
            break
    return out


def _f4_tables():
    tier_of, slot_of, _c = _back_tables()
    for l in range(2):
        for e in (4, 5, 6, 7):                                                              # four experts of tier 1 in slots 0..3 (all in the tail below)
            tier_of[l][e], slot_of[l][e] = TIER_PEER1, e - 4
        tier_of[l][9] = T4                                                                    # the fixture's V100 expert moves off the tier-1 test
    return tier_of, slot_of


def test_f4_a_free_partner_home_means_no_cpu_victim_even_when_the_jobs_share_is_used_up():
    tier_of, slot_of = _f4_tables()
    heat = np.arange(32, dtype=np.float64).reshape(2, 16)
    spares = lambda l, t: {T4: [10, 11, 12, 13], T5: [], TIER_CPU: [0, 1, 2, 3, 4, 5]}.get(t, []) if l == 0 else []          # noqa: E731
    mv = vr.peer_room_moves(tier_of, slot_of, TIER_PEER1, {0: 0}, heat, (T4, T5, TIER_CPU), spares, {T4: 2, T5: 2, TIER_CPU: 8})
    assert len(mv) == 2 and all(m[4] == T4 for m in mv)                                      # two victims fit the share; the other two WAIT (T4 has 2 more homes), they do not go to the CPU
    caps2 = {T4: 2, T5: 2, TIER_CPU: 8}
    old = _old_peer_room_moves(tier_of, slot_of, TIER_PEER1, {0: 0}, heat, (T4, T5, TIER_CPU), spares, caps2)
    assert sorted(m[4] for m in old) == [TIER_CPU, TIER_CPU, T4, T4]                         # the MUTANT (the old loop) puts two victims on the CPU although T4 has free homes: the test above has teeth


def test_f4_a_full_partner_lets_the_cpu_take_the_rest():
    tier_of, slot_of = _f4_tables()
    heat = np.arange(32, dtype=np.float64).reshape(2, 16)
    spares = lambda l, t: {T4: [10], T5: [], TIER_CPU: [0, 1, 2, 3, 4, 5]}.get(t, []) if l == 0 else []                       # noqa: E731
    mv = vr.peer_room_moves(tier_of, slot_of, TIER_PEER1, {0: 0}, heat, (T4, T5, TIER_CPU), spares, {T4: 8, T5: 8, TIER_CPU: 8})
    assert [m[4] for m in sorted(mv, key=lambda m: -heat[m[0]][m[1]])] == [T4, TIER_CPU, TIER_CPU, TIER_CPU]                  # the only partner home taken, then the physics: no partner place -> CPU
    none = vr.peer_room_moves(tier_of, slot_of, TIER_PEER1, {0: 0}, heat, (T4, T5, TIER_CPU), lambda l, t: [], {T4: 8, T5: 8, TIER_CPU: 8})
    assert none == []                                                                         # nowhere at all: no move (the caller names the room as impossible)


def test_f4_the_driver_places_a_tail_over_several_jobs_with_zero_cpu_victims_while_a_partner_has_room(ctl):
    d = _world(v100_homes=(2, 2))                                                            # 2 free homes per layer on each V100: 4 per layer, the tail has 2 victims per layer
    d.mailbox = types.SimpleNamespace(slots=1, bar=None)                                     # one move per tier per job: a job carries 3 moves at most (V100 x2, CPU), the tail has 4
    _attach(d, ctl)
    jobs = _launched(d)
    vh.BOSS._peer_room[1] = {"kept": {0: 0, 1: 0}, "mib": 100.0, "job": -1, "state": "out"}
    d.peer_room_request(1, {0: 0, 1: 0}, 100.0)
    moved = 0
    for rnd in range(1, 6):
        room = _room_of(d)
        assert room is not None and room[1].startswith("peer-out:"), (rnd, room)
        assert sc.CascadeSwapDriver._launch_moves(d, room[0], room[1]) is True
        job = jobs[-1]
        assert all(m[4] != TIER_CPU for m in job.moves)                                       # no CPU victim while a V100 home is free
        t = d.executor.tables
        for l, e, _st, _sa, dt, da in job.moves:                                              # the commit's flip of the mirror
            t.tier_of[l][e], t.slot_of[l][e] = dt, da
        t.touch()
        d._peer_room_committed(job)
        moved += len(job.moves)
        if d.peer_room_info()[1]["state"] == "lend-sent":
            break
        assert d.peer_room_info()[1]["state"] == "want-out"                                   # the rest of the tail follows in the next job
    else:
        pytest.fail("the tail was not emptied in 5 jobs")
    assert moved == 4 and d._peer_room_stats["out_rounds"] >= 1 and d._peer_room_stats.get("cpu_victims", 0) == 0
    assert d._peer_room_stats.get("cpu_victims_with_free_partner", 0) == 0
    assert vh.BOSS.counters["peer_out_jobs"] >= 2 and vh.BOSS.counters["peer_cpu_victims_with_free_partner"] == 0
    ln = [x for x in vh._LOG.lines if "ev=peer_out" in x]
    assert ln and all("cpu_victims_with_free_partner=0 (Soll 0)" in x for x in ln)


def test_f4_the_instrument_counts_a_cpu_victim_with_a_free_partner_as_a_defect():
    vh.BOSS.note_peer_out(1, 10, 3, 3)                                                       # 3 CPU victims, all in layers where a partner still had a free home: the rule is violated
    vh.BOSS.note_peer_out(1, 10, 3, 0)                                                       # 3 CPU victims, partners full in their layers: physics, not counted
    assert vh.BOSS.counters["peer_cpu_victims"] == 6 and vh.BOSS.counters["peer_cpu_victims_with_free_partner"] == 3
    assert "cpu_victims_with_free_partner=3 (Soll 0)" in [x for x in vh._LOG.lines if "ev=peer_out" in x][0]


def test_f4_the_order_never_puts_the_cpu_before_a_partner_card():
    import itertools

    for perm in itertools.permutations((4, 5, 3)):
        vh.BOSS._order_mem.clear()
        got = vh.BOSS.target_order(perm, 64, src_card=1)
        assert got[-1] == 3 and set(got) == {3, 4, 5}, (perm, got)                           # whatever the input order: the CPU last
    # the price model fills partner places first and charges the CPU only for the rest
    assert vh.Hauptverteiler._victim_cpu_moves(75, [(3, 40), (4, 40), (-1, 1 << 30)]) == 0
    assert vh.Hauptverteiler._victim_cpu_moves(75, [(3, 40), (4, 10), (-1, 1 << 30)]) == 25


def test_f4_the_places_the_price_sees_are_every_free_home_not_those_above_the_ring_seed(ctl):
    d = _world(v100_homes=(3, 3))
    d.settings.ring_slots = 2                                                                  # the ring wants 2 homes per layer kept: ``partner_free_homes_by_layer`` would count 1
    d.executor._pinned = lambda l: ()
    _attach(d, ctl)
    pr.register_host_driver(d)
    info = pr.peer_room_info()
    places = dict((c, n) for c, n in info[1]["targets"] if c != -1)
    assert places[3] == 2 * 3 and places[4] == 2 * 3                                           # 3 free homes x 2 layers on each V100 (cards 3 / 4): all of them, what the moves use


# ---------------------------------------------------------------------------------------------------------------------------------------------
# Review s4d (review, 09.11.) -- P1..P4 and A1..A9, each with a test that is red without its fix
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _out_launched_world(ctl, strict=True):
    d = _world()
    ctl.strict = strict
    _attach(d, ctl)
    jobs = _launched(d)
    d.peer_room_request(1, {0: 1, 1: 1}, 100.0)
    room = _room_of(d)
    sc.CascadeSwapDriver._launch_moves(d, room[0], room[1])
    vh.BOSS._peer_room[1] = {"kept": {0: 1, 1: 1}, "mib": 100.0, "job": -1, "state": "out"}
    t = d.executor.tables
    for l, e, _st, _sa, dt, da in jobs[0].moves:
        t.tier_of[l][e], t.slot_of[l][e] = dt, da
    return d, jobs[0]


def test_p1_a_lend_right_after_the_commit_is_deferred_not_failed(ctl):
    """RED before: the preflight's 'not acked by every peer yet' (the COMMIT just sent) failed the room, lifted the bound and dropped the entry."""
    d, job = _out_launched_world(ctl)
    ctl.unacked = True                                                                  # the COMMIT of the victims' job is outstanding: the peers ack at THEIR round boundary
    d._peer_room_committed(job)
    assert d.peer_room_info()[1]["state"] == "want-lend" and d._peer_room_stats.get("failed", 0) == 0
    assert d._spares(0, 1) == [] and not ctl.sent                                         # the bound stays, nothing sent yet
    d._peer_room_poll()                                                                   # the next plan boundary: still outstanding -> still waiting, no fail
    assert d.peer_room_info()[1]["state"] == "want-lend" and d._peer_room_stats["lend_deferred"] == 2
    ctl.unacked = False
    d._peer_room_poll()
    assert d.peer_room_info()[1]["state"] == "lend-sent" and (ctl.sent[-1][2] & 3) == pr.OP_LEND_ROOM
    assert d._peer_room_stats.get("failed", 0) == 0


def test_p1_only_a_record_that_can_never_go_out_fails_the_room(ctl):
    d, job = _out_launched_world(ctl)
    ctl.capacity = True
    d._peer_room_committed(job)
    assert d._peer_room_stats["failed"] == 1 and d.peer_room_info()[1]["state"] == "back"     # (N3: the victims of the job that committed come home by peer-back)


def test_p1_a_lane_gate_defers_too(ctl):
    d, job = _out_launched_world(ctl)
    ctl.preflight = lambda n: "lane gate: a lane round is open"
    d._peer_room_committed(job)
    assert d.peer_room_info()[1]["state"] == "want-lend"


def test_p1_want_lend_is_in_the_aux_key(ctl):
    d = _world()
    d.peer_room_request(1, {0: 1}, 10.0)
    k0 = d._aux_key()
    d._peer_room_put(1, state="want-lend")
    assert d._aux_key() != k0


# ---- P2: a room whose episode ends before the ACK
def _lent_entry(ctl, state):
    d = _world()
    _attach(d, ctl)
    d._peer_room_req = {1: {"kept": {0: 1, 1: 1}, "mib": 100.0, "seq": 3, "state": state, "job": 5, "lend_job": 9, "victims": {(0, 12): TIER_CPU}}}
    d.set_peer_row_bound(1, {0: 1, 1: 1})
    vh.BOSS._peer_room[1] = {"kept": {0: 1, 1: 1}, "mib": 100.0, "job": -1, "state": "out"}
    return d


def test_p2_the_real_hook_returns_a_peer_room_when_the_5090_holds_no_room(monkeypatch, ctl):
    """RED before: BOSS.tick only runs while ``ex.transient > 0``; with transient 0 the hook never reached the peer room."""
    from test_formhp_vramhaus_episode_1109 import _tick

    s, ex, fit, h = _tick(monkeypatch)
    ex.transient = 0                                                                      # the 5090 has no room (it was returned before the peer room landed)
    s.waiting_queue = []                                                                  # no prefill waits
    d = _lent_entry(ctl, "lent")
    vh.BOSS._peer_room[1]["state"] = "lent"
    from flliper.srt import formhp_scheduler_hooks as hooks

    hooks._HAUS_EV["n"] = 1
    hooks.handback_tick(s, ex)
    assert d.peer_room_info()[1]["state"] == "want-return" and 1 not in vh.BOSS._peer_room


def test_p2_a_prefill_that_waits_keeps_the_peer_room(monkeypatch, ctl):
    from test_formhp_vramhaus_episode_1109 import _tick
    from flliper.srt import formhp_scheduler_hooks as hooks

    s, ex, fit, h = _tick(monkeypatch, waiting=True)
    ex.transient = 0
    d = _lent_entry(ctl, "lent")
    hooks._HAUS_EV["n"] = 1
    hooks.handback_tick(s, ex)
    assert d.peer_room_info()[1]["state"] == "lent" and 1 in vh.BOSS._peer_room


def test_p2b_an_episode_end_during_want_out_aborts_lifts_the_bound_and_brings_the_cpu_victims_home(monkeypatch, ctl):
    from test_formhp_vramhaus_episode_1109 import _tick
    from flliper.srt import formhp_scheduler_hooks as hooks

    s, ex, fit, h = _tick(monkeypatch)
    ex.transient = 0
    s.waiting_queue = []
    d = _lent_entry(ctl, "out-launched")
    hooks._HAUS_EV["n"] = 1
    hooks.handback_tick(s, ex)
    assert d.peer_room_info()[1]["state"] == "back" and d._peer_room_stats["aborted"] == 1       # the CPU victim comes home by peer-back
    assert d._spares(0, 1) == [2, 3, 4, 5] and not ctl.sent                                       # bound lifted, no LEND ever went out
    assert 1 not in vh.BOSS._peer_room
    d2 = _lent_entry(ctl, "want-out")
    d2._peer_room_req[1]["victims"] = {}
    assert d2._peer_room_exec_return(1, "episode over") is True and 1 not in d2.peer_room_info()   # nothing moved: the entry is simply gone


def test_p2b_a_lend_already_on_the_wire_cannot_be_recalled_and_goes_back_after_its_ack(monkeypatch, ctl):
    d = _lent_entry(ctl, "lend-sent")
    assert d._peer_room_exec_return(1, "episode over") is False                                    # wait: the ack comes first
    vh.BOSS._ep_open = False                                                                      # the episode is over when the ack lands (P2a)
    vh.BOSS.peer_room_executor = d._peer_room_exec_return
    d._peer_room_poll()                                                                           # ACK -> lent -> BOSS.landed(True) sees no open episode
    assert d.peer_room_info()[1]["state"] == "want-return"


def test_p2a_a_room_that_lands_after_the_episode_ended_returns_at_once():
    calls = []
    vh.BOSS.peer_room_executor = lambda c, why: calls.append((c, why)) or True
    vh.BOSS._peer_room[1] = {"kept": {}, "mib": 10.0, "job": -1, "state": "out"}
    vh.BOSS._ep_open = False
    vh.BOSS.peer_room_landed(1, True)
    assert calls and "Episode vor dem ACK" in calls[0][1] and 1 not in vh.BOSS._peer_room
    calls.clear()
    vh.BOSS._peer_room[1] = {"kept": {}, "mib": 10.0, "job": -1, "state": "out"}
    vh.BOSS._ep_open = True                                                                       # an open episode keeps it
    vh.BOSS.peer_room_landed(1, True)
    assert not calls and vh.BOSS._peer_room[1]["state"] == "lent"


# ---- P3
def test_p3_host_send_digests_the_host_copy_never_the_device_tables():
    """RED before: ``tier_map_digest(live_map)`` read the DEVICE tables (a stream sync on the scheduler thread)."""
    import torch

    class Boom:
        shape = (2, 2)

        def detach(self):
            raise AssertionError("a device table was read on the scheduler thread")

    host = tuple(torch.zeros(2, 2, dtype=torch.int32) for _ in range(3))
    live = types.SimpleNamespace(tier_of=Boom(), slot_of=Boom(), cpu_row=Boom(), host_tables=lambda: host)
    c = _fake_control()
    why, job = pr.host_send(c, live, 1, {0: 1}, pr.OP_LEND_ROOM)
    assert why is None and c.sent
    import inspect

    assert "tier_map_digest(live_map, prefer_host=True)" in inspect.getsource(pr.host_send)


# ---- P4
def test_p4_the_board_publisher_runs_at_events_only(monkeypatch):
    from flliper.srt import formhp_peer_vram as pv
    from flliper.srt.layers.moe import formhp_peer_cold as PC

    pv.detach_peer()
    c = _Cuda()
    pv.MEM["cuda"] = c
    pv.attach_peer(PC.create_local(PC.ColdShare.layout_board_only(3)), 1, "cpu")
    spy = {"alloc": 0}
    orig = pv._alloc_reserved
    monkeypatch.setattr(pv, "_alloc_reserved", lambda cu, dv: spy.__setitem__("alloc", spy["alloc"] + 1) or orig(cu, dv))
    try:
        assert pv.publish_due() is True                                                      # the first round after the attach
        assert pv.round_start() is not None and spy["alloc"] == 1                            # ONE allocator stats call
        assert pv.publish_due() is False and pv.publish_due() is False                       # decode rounds: nothing owed
        assert pv._PUB["skipped"] == 2
        pv.note_event()                                                                      # an applied control / ROWS record
        assert pv.publish_due() is True
        pv.round_start()
        pv.board_round_rows(100, 1)
        pv.board_round_end()                                                                 # a prefill round's end
        assert pv.publish_due() is True
        assert len(pv._PUB["cost_us"]) == 2 and min(pv._PUB["cost_us"]) > 0.0                  # the cost in us, for the FE line
    finally:
        pv.detach_peer()
        pv.MEM["cuda"] = None


def test_p4_the_hooks_gate_the_publication_and_a_record_marks_it_due():
    import inspect

    from flliper.srt import formhp_worker_forward as FW

    src = inspect.getsource(FW.FormhpPeerRuntime)
    assert "_pvb.attached() and _pvb.publish_due()" in src and "_pvn.note_event()" in src


# ---- A9
def test_a9_an_unfinished_board_round_is_closed_before_the_next_one_opens(monkeypatch):
    from flliper.srt import formhp_peer_vram as pv
    from flliper.srt.layers.moe import formhp_peer_cold as PC

    log = []
    monkeypatch.setattr(PC, "_enter_room_pool", lambda: log.append("enter") or "CM")
    monkeypatch.setattr(PC, "_exit_room_pool", lambda cm: log.append("exit"))
    pv.detach_peer()
    pv.MEM["cuda"] = _Cuda()
    try:
        pv.attach_peer(PC.create_local(PC.ColdShare.layout_board_only(3)), 1, "cpu")
        pv.board_round_rows(100, 7)                                                          # round 7 never reaches its last layer
        pv.board_round_rows(100, 8)                                                          # round 8: the stale context goes first
        assert log == ["enter", "exit", "enter"] and pv._P["bd_discarded"] == 1
        pv.board_round_rows(50, 8)
        assert log == ["enter", "exit", "enter"]
    finally:
        pv.detach_peer()
        pv.MEM["cuda"] = None


# ---- A1 / A2
def test_a1_the_instrument_checks_per_victim_layer(ctl):
    d = _world(v100_homes=(0, 0))                                                            # no V100 home anywhere: the CPU is physics
    _attach(d, ctl)
    d._peer_room_req = {1: {"kept": {0: 0, 1: 0}, "mib": 10.0, "seq": 1, "state": "out-launched", "job": 1, "victims": {}}}
    t = d.executor.tables
    job = types.SimpleNamespace(room="peer-out", peer_tier=1, peer_seq=1, moves=[(0, 5, 1, 1, TIER_CPU, 4)])
    d.add_spare_slots(T4, [0, 3])                                                            # layer 1 has 3 free V100 homes, layer 0 none
    t.tier_of[0][5], t.slot_of[0][5] = TIER_CPU, -1
    d._peer_room_committed(job)
    assert d._peer_room_stats.get("cpu_victims", 0) == 1 and d._peer_room_stats.get("cpu_victims_with_free_partner", 0) == 0       # layer 0 is full: the CPU victim is physics (a free home in layer 1 is no excuse)
    d._peer_room_req = {1: {"kept": {0: 0, 1: 0}, "mib": 10.0, "seq": 1, "state": "out-launched", "job": 1, "victims": {}}}
    job2 = types.SimpleNamespace(room="peer-out", peer_tier=1, peer_seq=1, moves=[(1, 5, 1, 1, TIER_CPU, 4)])
    t.tier_of[1][5], t.slot_of[1][5] = TIER_CPU, -1
    d._peer_room_committed(job2)
    assert d._peer_room_stats["cpu_victims_with_free_partner"] == 1                          # layer 1 still has free partner homes: a violation


def test_a2_a_partner_under_a_nack_hold_with_a_free_home_does_not_let_the_cpu_take_the_victim():
    tier_of, slot_of = _f4_tables()
    heat = np.arange(32, dtype=np.float64).reshape(2, 16)
    spares = lambda l, t: {T4: [10, 11], T5: [], TIER_CPU: [0, 1, 2, 3]}.get(t, []) if l == 0 else []    # noqa: E731
    mv = vr.peer_room_moves(tier_of, slot_of, TIER_PEER1, {0: 0}, heat, (T4, T5, TIER_CPU), spares, {T4: 8, T5: 8, TIER_CPU: 8}, held=lambda l, t: t == T4)
    assert mv == []                                                                           # RED before: the held V100 was skipped and all four victims went to the CPU
    mv = vr.peer_room_moves(tier_of, slot_of, TIER_PEER1, {0: 0}, heat, (T4, T5, TIER_CPU), lambda l, t: {T4: [], T5: [], TIER_CPU: [0, 1, 2, 3]}.get(t, []), {T4: 8, T5: 8, TIER_CPU: 8}, held=lambda l, t: t == T4)
    assert len(mv) == 4 and all(m[4] == TIER_CPU for m in mv)                                  # a held partner WITHOUT a free home: physics, the CPU takes them


# ---- A5 / A6
def test_a5_a6_the_ack_latency_and_the_drivers_counters_reach_the_fe_line(ctl, monkeypatch):
    d = _world()
    _attach(d, ctl)
    d._peer_room_req = {1: {"kept": {0: 1}, "mib": 10.0, "seq": 3, "state": "lend-sent", "lend_job": 9, "lend_t": time.monotonic() - 0.25, "job": 5, "victims": {}}}
    d._peer_room_poll()
    e = vh.BOSS.effect()
    assert 200.0 <= e["lend_ack_ms"] < 2000.0 and e["pr_lent"] == 1.0                         # latency send -> ack, and the driver's counter ``lent`` as ``pr_lent``
    d._peer_room_count("failed")
    assert vh.BOSS.effect()["pr_failed"] == 1.0
    import flliper.srt.feature_effect_lines as fel
    import inspect

    src = inspect.getsource(fel.vram_boss)
    assert "lend_ack_ms" in src and 'startswith("pr_")' in src


# ---- A7
def test_a7_the_tail_plan_is_cached_per_placement_and_measured(ctl):
    d = _world()
    d.executor._pinned = lambda l: ()
    _attach(d, ctl)
    fn = sc.CascadeSwapDriver._peer_tail_cost
    sb = d._peer_slot_bytes() / MIB
    a = fn(d, 1, 9 * sb)
    b = fn(d, 1, 9 * sb)
    assert a == b and d._peer_room_stats["tail_plan_n"] == 1 and d._peer_room_stats["tail_plan_cached"] == 1 and d._peer_room_stats["tail_plan_us"] > 0
    d.executor.tables.touch()                                                                  # the placement moved: planned afresh
    fn(d, 1, 9 * sb)
    assert d._peer_room_stats["tail_plan_n"] == 2


# ---- A8
def test_a8_the_5090s_room_job_goes_before_a_peer_room_and_the_wait_is_counted(ctl):
    d = _world()
    _attach(d, ctl)
    d.room_victims = lambda: {0: [0, 1]}                                                         # the 5090's room wants two host experts moved to the V100s
    d.peer_room_request(1, {0: 1, 1: 1}, 100.0)
    room = _room_of(d)
    assert room is not None and room[1] == "out", room                                           # RED before: ``peer-out:...`` went first
    assert d._pstats().get("peer_behind_5090", 0) >= 1


# ---------------------------------------------------------------------------------------------------------------------------------------------
# s4-restbefunde B6..B11 --------------------------------------------------------------------------------------------------------------------------------------------
# -
def test_b6_the_cold_term_is_named_in_the_line_also_when_unmeasured():
    _measured_boss()
    info = {1: {"lend_ok": True, "ceiling_mib": 4000.0, "targets": [(3, 500)]}}
    pw = vh.BOSS.plan_width(8192, 60000, 1024, 64, {1: dict(_VIEW)}, rooms=info)
    assert pw.w == 8192 and "kalt ungemessen" in pw.why, pw.why                              # RED before: only the static word 'kalt'
    vh.BOSS._eff_lent[:] = [30.0]
    vh.BOSS._eff_free[:] = [20.0]
    vh.BOSS.note_episode_rounds(100, same_episode=False)
    vh.BOSS.note_episode_rounds(104, same_episode=True)
    vh.BOSS._last_width = None
    pw2 = vh.BOSS.plan_width(8192, 60000, 1024, 64, {1: dict(_VIEW)}, rooms=info)
    assert "kalt " in pw2.why and "ungemessen" not in pw2.why.split("Opfer raus+zurück;")[1].split(")")[0], pw2.why   # measured: its ms are named


def test_b7_the_saved_mib_per_pass_is_on_the_line_and_the_counter_is_a_sum():
    vh.BOSS.plan_width(16384, 60000, 1024, 64, {1: {"w": 2048.0}})
    vh.BOSS._last_width = None
    vh.BOSS.plan_width(16384, 60000, 1024, 64, {1: {"w": 2048.0}}, need_mib=lambda r: 0.3 * r + 200.0)
    assert any("host-seitig gespart" in x and "ev=plan_width" in x for x in vh._LOG.lines)
    assert vh.BOSS.effect()["width_lend_saved_mib"] == pytest.approx(0.3 * (16384 - 2048), abs=2.0)   # the counter SUMS the per-pass figures (the first call had no need function: 0)


def test_b9_the_cross_card_return_counts_on_its_own_key_not_on_the_pf2b_episode_end():
    vh.BOSS._peer_room[1] = {"kept": {}, "mib": 100.0, "job": 1, "state": "lent"}
    vh.BOSS.peer_room_executor = lambda c, why: True
    h = vh.arm(0, 32607, plan_line_mib=1024.0, hard_floor_mib=656.0, clock=lambda: 1.0, sink=vh._LineSink())
    h.measure(free_mib=8000.0, owners={vh.ROOM: 0.0, vh.EXPERTS: 11544.0})
    vh.BOSS.peer_rooms_idle(False)
    assert vh.BOSS.counters.get("episode_end_cross") == 1 and vh.BOSS.counters.get("episode_end", 0) == 0
    vh.BOSS.episode_end("pf2b", accounts={})
    assert vh.BOSS.counters["episode_end"] == 1 and vh.BOSS.counters["episode_end_cross"] == 1


def test_b10_the_host_never_reports_a_pool_spills_counter_that_is_always_zero():
    import inspect

    import flliper.srt.feature_effect_lines as fel

    assert "pool_spills" not in vh.BOSS.effect() and '"pool_spills"' not in inspect.getsource(fel.vram_boss)


def test_b11_the_deadband_counts_the_chunks_of_the_width_the_lend_is_priced_for(monkeypatch):
    """RED before: ``saved_chunks(remaining, rows_fit, target)`` with the 16384 target a peer cuts to 64 anyway."""
    from test_formhp_vramboss_s4_1109 import _room_fit, _peer_widths

    seen = []
    from flliper.srt import formhp_chunk_fit as cf

    orig = cf.saved_chunks
    monkeypatch.setattr(cf, "saved_chunks", lambda rem, fit, tgt, page: seen.append(int(tgt)) or orig(rem, fit, tgt, page))
    f, ex = _room_fit(monkeypatch)
    f._avail = int(cf.plan_line_mib() + 100) * MIB                                           # 100 MiB above the plan line: a 128-row pass (238 MiB) lacks room -> the deadband is asked
    _peer_widths(monkeypatch, {1: 128})
    f.room(64, 40000, decode_live=False, long_queued=True, long_rest=40000)
    assert seen and all(t <= 128 + 64 for t in seen), seen


# ---------------------------------------------------------------------------------------------------------------------------------------------
# Delta review (review, 09.11.): N1..N6 and B11 (a)(b)
# ---------------------------------------------------------------------------------------------------------------------------------------------------
def _pv_board(monkeypatch, free=2000):
    from flliper.srt import formhp_peer_vram as pv
    from flliper.srt.layers.moe import formhp_peer_cold as PC

    pv.detach_peer()
    pv.detach_host()
    c = _Cuda()
    c.free = free * MIB
    pv.MEM["cuda"] = c
    sh = PC.create_local(PC.ColdShare.layout_board_only(3))
    clock = {"t": 1000.0}
    monkeypatch.setattr(pv, "_now", lambda: clock["t"])
    monkeypatch.setattr(vh, "register_peers", lambda *a, **k: ())
    pv.attach_host(sh)
    pv.attach_peer(sh, 1, "cpu")
    pv.set_room_geometry(2048, 0.0, 5120)
    return pv, sh, c, clock


def _pv_done(pv):
    pv.detach_peer()
    pv.detach_host()
    pv.MEM["cuda"] = None


def test_n1_the_publication_carries_the_peers_stamp_and_the_host_ages_against_it(monkeypatch):
    pv, sh, c, clock = _pv_board(monkeypatch)
    try:
        assert pv.PUB_STALE_S == vh.FREE_FRESH_S and pv.PUB_MAX_AGE_S <= vh.FREE_FRESH_S / 2
        pv.round_start(now=1.0)
        assert pv.view(1)["pub_t"] == 1000.0
        # the host's household takes the PEER's stamp: a figure published 20 s ago is stale at the pass start whatever the time the host looks
        fake = types.SimpleNamespace(view=lambda c_: {"free": 2000.0, "ret": 0.0, "rounds": 1.0, "pub_t": 980.0})
        monkeypatch.setitem(sys.modules, "flliper.srt.formhp_peer_vram", fake)
        h = vh.arm(1, 20480, plan_line_mib=1024.0, hard_floor_mib=656.0, clock=lambda: 1000.0, sink=vh._LineSink())
        vh._peer_refresh(1)
        assert h.snapshot.free_t == 980.0                                                 # RED (mutant): the host's read time 1000.0 made the figure forever fresh
        assert h.pass_start(vh.Ask("chunk-room", 500.0, rows=2048)).room_target_mib >= 0.0
        s = h.snapshot
        assert (1000.0 - s.free_t) > vh.FREE_FRESH_S                                      # stale: ``pass_start`` counts no free
    finally:
        _pv_done(pv)


def test_n1_a_stale_figure_makes_the_peer_width_careful_and_says_so(monkeypatch):
    pv, sh, c, clock = _pv_board(monkeypatch)
    try:
        monkeypatch.setattr(pv, "model_price", lambda: (0.0, 0.0))
        monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_PLAN_LINE_MIB", "1024")
        pv.round_start(now=1.0)
        rows, note, bind = pv.cap_rows(16384, 64)
        assert rows == 16384 and not bind                                                  # fresh: 2000 MiB free carries it
        clock["t"] += pv.PUB_STALE_S + 1.0                                                 # a long decode phase, nothing renewed it (a foreign allocation may have taken the room)
        rows, note, bind = pv.cap_rows(16384, 64)
        assert rows == 64 and bind == "peer1" and "STALE" in note, (rows, note)            # careful: one page, named
        pv.round_start(now=2.0)                                                            # the peer publishes again
        assert pv.cap_rows(16384, 64)[0] == 16384
    finally:
        _pv_done(pv)


def test_n1_a_round_boundary_publishes_by_age_without_a_thread(monkeypatch):
    pv, sh, c, clock = _pv_board(monkeypatch)
    try:
        assert pv.publish_due() is True
        pv.round_start(now=1.0)
        assert pv.publish_due() is False                                                   # nothing owed, the figure is young
        clock["t"] += pv.PUB_MAX_AGE_S - 0.1
        assert pv.publish_due() is False
        clock["t"] += 0.2                                                                  # older than half the host's window: the boundary publishes
        assert pv.publish_due() is True and pv._PUB["by_age"] == 1
        pv.round_start(now=3.0)
        assert pv.view(1)["pub_t"] == clock["t"] and pv.publish_due() is False
    finally:
        _pv_done(pv)


def test_n1_a_trim_that_was_refused_stays_owed(monkeypatch):
    from flliper.srt import formhp_chunk_fit as cf

    pv, sh, c, clock = _pv_board(monkeypatch, free=300)                                   # under the trim line
    try:
        c.reserved, c.allocated = 3000 * MIB, 335 * MIB                                  # 2.6 GiB of whole-free cache to return
        monkeypatch.setattr(cf, "trim_general_cache", lambda torch, free, cache, returnable, now=None, **k: (free, cache))   # the period / a side read refused the trim
        pv.round_start(now=1.0)
        assert pv._PUB["due"] is True                                                      # RED before: ``due`` was cleared and the cache stood over the whole decode phase
        c.free = 4000 * MIB
        pv.round_start(now=2.0)
        assert pv._PUB["due"] is False                                                     # nothing owed any more
    finally:
        _pv_done(pv)


# ---- N2
def test_n2_a_partner_that_is_held_makes_the_room_wait_not_fail():
    d = _world()
    d.peer_room_request(1, {0: 0, 1: 0}, 100.0)
    now = time.monotonic()
    d.executor.v100_hold = {(l, t): now + 100.0 for l in range(2) for t in (T4, T5)}     # every V100 home is under a NACK hold (time-bound)
    r = d._aux_step()
    assert r is not None and (r[1] is None or not r[1][1].startswith("peer-out")), r      # RED before: ``peer-out-short`` failed the room (a V100 'back' refill may take the boundary meanwhile)
    assert d._pstats().get("peer_out_wait_hold", 0) == 1
    d.__dict__.pop("_aux", None)
    d.executor.v100_hold = {}
    d.jobs_done += 1
    r = d._aux_step()
    assert r[1] is not None and r[1][1].startswith("peer-out:")                            # the holds ended: planned


def test_n2_a_static_seat_is_no_target(monkeypatch):
    d = _world()
    monkeypatch.setattr(sc, "static_partner_tiers", lambda obj: frozenset({T4}))
    order = d._peer_room_order(1)
    assert T4 not in order and order[-1] == TIER_CPU


# ---- N3
def test_n3_a_room_that_fails_after_an_earlier_job_brings_its_cpu_victims_home(ctl):
    d = _world()
    _attach(d, ctl)
    d.set_peer_row_bound(1, {0: 1})
    d._peer_room_req = {1: {"kept": {0: 1}, "mib": 10.0, "seq": 2, "state": "out-launched", "job": 4, "victims": {(0, 12): TIER_CPU}}}
    d._peer_room_fail(1, "peer-out-short in round 2")
    assert d.peer_room_info()[1]["state"] == "back" and d._spares(0, 1) == [2, 3, 4, 5]    # RED before: the entry was deleted, the CPU victim stayed
    d._peer_room_req = {1: {"kept": {0: 1}, "mib": 10.0, "seq": 3, "state": "want-out", "job": -1, "victims": {}}}
    d._peer_room_fail(1, "nothing moved")
    assert 1 not in d.peer_room_info()


# ---- N4
def test_n4_the_instrument_counts_only_homes_the_moves_could_reach(monkeypatch, ctl):
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_RELAY", "0")                                  # no 3080 -> V100 path: only the CPU can take a victim
    d = _world(v100_homes=(0, 0))
    _attach(d, ctl)
    d.add_spare_slots(T4, [3, 3])                                                         # free V100 homes exist, but unreachable without the relay
    d._peer_room_req = {1: {"kept": {0: 0, 1: 0}, "mib": 10.0, "seq": 1, "state": "out-launched", "job": 1, "victims": {}}}
    t = d.executor.tables
    t.tier_of[0][5], t.slot_of[0][5] = TIER_CPU, -1
    d._peer_room_committed(types.SimpleNamespace(room="peer-out", peer_tier=1, peer_seq=1, moves=[(0, 5, 1, 1, TIER_CPU, 4)]))
    assert d._peer_room_stats["cpu_victims"] == 1 and d._peer_room_stats.get("cpu_victims_with_free_partner", 0) == 0     # RED before: a false "Soll 0" alarm


# ---- N5
def test_n5_the_behind_5090_counter_is_a_driver_counter_on_the_scheduler_thread():
    import inspect

    src = inspect.getsource(sc.CascadeSwapDriver._plan_body)
    assert '_peer_room_count("behind_5090")' in src
    d = _world()
    d._peer_room_count("behind_5090")
    assert vh.BOSS.effect()["pr_behind_5090"] == 1.0


def test_n5_an_orphaned_board_round_is_closed_at_the_next_boundary_per_runtime(monkeypatch):
    from flliper.srt import formhp_peer_vram as pv
    from flliper.srt.layers.moe import formhp_peer_cold as PC

    log = []
    monkeypatch.setattr(PC, "_enter_room_pool", lambda: log.append("enter") or "CM")
    monkeypatch.setattr(PC, "_exit_room_pool", lambda cm: log.append("exit"))
    pv.detach_peer()
    pv.MEM["cuda"] = _Cuda()
    try:
        pv.attach_peer(PC.create_local(PC.ColdShare.layout_board_only(3)), 1, "cpu")
        pv.board_round_rows(100, 7, owner=11)
        assert pv.board_round_check(7, owner=11) is False                                 # the same round: nothing
        assert pv.board_round_check(8, owner=22) is False                                 # another runtime's boundary does not close it
        assert pv.board_round_check(8, owner=11) is True and log == ["enter", "exit"]     # RED before: the context stood until the next PREFILL window
        import inspect

        from flliper.srt import formhp_worker_forward as FW

        assert "_pvb.board_round_check(self._cursor.round, id(self))" in inspect.getsource(FW.FormhpPeerRuntime)
    finally:
        pv.detach_peer()
        pv.MEM["cuda"] = None


# ---- N6
def test_n6_the_deferral_commit_to_lend_is_a_fe_field(ctl):
    d, job = _out_launched_world(ctl)
    ctl.unacked = True
    d._peer_room_committed(job)
    assert d.peer_room_info()[1]["state"] == "want-lend"
    time.sleep(0.02)
    ctl.unacked = False
    d._peer_room_poll()
    assert d.peer_room_info()[1]["state"] == "lend-sent"
    e = vh.BOSS.effect()
    assert e["lend_defer_ms"] >= 15.0
    import flliper.srt.feature_effect_lines as fel
    import inspect

    assert "lend_defer_ms" in inspect.getsource(fel.vram_boss)


# ---- B11 (a)(b)
def test_b11_a_pass_only_the_priced_width_refuses_is_counted_and_the_line_names_the_width(monkeypatch, caplog):
    import logging

    from test_formhp_vramboss_s4_1109 import _room_fit, _peer_widths
    from flliper.srt import formhp_chunk_fit as cf

    f, ex = _room_fit(monkeypatch)
    f._avail = int(cf.plan_line_mib() + 100) * MIB
    _peer_widths(monkeypatch, {1: 64})                                                       # the peer carries what fits anyway: the lend would save nothing at ITS width
    with caplog.at_level(logging.INFO):
        f.room(64, 40000, decode_live=False, long_queued=True, long_rest=40000)
    assert vh.BOSS.counters.get("deadband_b11_refused", 0) == 1                              # the target's own saving would have grown the room
    ln = [r.getMessage() for r in caplog.records if "deadband" in r.getMessage()]
    assert ln and "priced at 64 rows" in ln[0], ln


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the HOST asks NVML for the physical card's free memory at every planning event (nothing aged, no peer publication needed)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_nvml_a_foreign_allocation_between_two_plannings_is_seen_by_the_next_planning(monkeypatch):
    """RED (mutant: planning on the peer's old value): the peer published 2000 MiB free, a foreign gpuq window took the room afterwards -- no publication followed."""
    from flliper.srt.layers.moe import formhp_peer_cold as PC

    pv, sh, c, clock = _pv_board(monkeypatch)
    try:
        monkeypatch.setattr(pv, "model_price", lambda: (0.0, 0.0))
        monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_PLAN_LINE_MIB", "1024")
        sh.stats[1, PC.ST_PV_UUID] = 424242.0
        reading = {424242: 2000.0}
        pv.set_nvml_reader(lambda uh: reading.get(int(uh)))
        pv.round_start(now=1.0)
        assert pv.cap_rows(16384, 64)[0] == 16384                                          # 2000 MiB free: carries the target
        # a foreign allocation; the peer published nothing since (a full sub-chunk's rows take 10 MiB here, and a card that has them and half as much narrows nothing: formhp_peer_vram.short_rows)
        reading[424242] = 10.0
        rows, note, bind = pv.cap_rows(16384, 64)
        assert rows < 16384 and bind == "peer1" and "STALE" not in note, (rows, note)     # seen at THIS planning (no age involved)
        clock["t"] += 60.0                                                                 # even a very old peer stamp changes nothing: NVML is the truth, not the publication
        r2, n2, _b2 = pv.cap_rows(16384, 64)
        assert r2 <= rows and "STALE" not in n2                                           # (only the peer's trimmable cache stops counting once ITS publication is old; the free is NVML's)
        reading[424242] = 3000.0
        assert pv.cap_rows(16384, 64)[0] == 16384
    finally:
        pv.set_nvml_reader(None)
        _pv_done(pv)


def test_nvml_first_read_names_the_source_once_per_card(monkeypatch, caplog):
    import logging

    from flliper.srt.layers.moe import formhp_peer_cold as PC

    pv, sh, c, clock = _pv_board(monkeypatch)
    try:
        pv.NVML.pop("said", None)
        sh.stats[1, PC.ST_PV_UUID] = 777.0
        pv.set_nvml_reader(lambda uh: 1500.0)
        with caplog.at_level(logging.INFO):
            pv.nvml_free_mib(1)
            pv.nvml_free_mib(1)
        assert sum("FORMHP-VRAMBOSS src=nvml card=1" in r.getMessage() for r in caplog.records) == 1
    finally:
        pv.set_nvml_reader(None)
        _pv_done(pv)


def test_nvml_the_household_free_is_the_nvml_figure_read_at_the_asking_event(monkeypatch):
    from flliper.srt.layers.moe import formhp_peer_cold as PC

    pv, sh, c, clock = _pv_board(monkeypatch)
    try:
        sh.stats[1, PC.ST_PV_UUID] = 777.0
        reading = {777: 1500.0}
        pv.set_nvml_reader(lambda uh: reading.get(int(uh)))
        pv.round_start(now=1.0)
        h = vh.arm(1, 20480, plan_line_mib=1024.0, hard_floor_mib=656.0, clock=time.monotonic, sink=vh._LineSink())
        vh._peer_refresh(1)
        assert h.snapshot.free_mib >= 1500.0 and h.snapshot.free_mib < 1500.0 + pv.view(1)["ret"] + 1.0
        reading[777] = 300.0                                                               # taken meanwhile
        vh._peer_refresh(1)
        assert h.snapshot.free_mib < 300.0 + pv.view(1)["ret"] + 1.0                       # the next asking event sees it
        assert time.monotonic() - h.snapshot.free_t < 1.0                                  # a fresh reading (the host just read the driver), not the peer's old stamp
    finally:
        pv.set_nvml_reader(None)
        _pv_done(pv)


def test_nvml_without_an_answer_the_peers_own_figure_stays_with_its_age_check(monkeypatch):
    from flliper.srt.layers.moe import formhp_peer_cold as PC

    pv, sh, c, clock = _pv_board(monkeypatch)
    try:
        monkeypatch.setattr(pv, "model_price", lambda: (0.0, 0.0))
        monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_PLAN_LINE_MIB", "1024")
        sh.stats[1, PC.ST_PV_UUID] = 5.0
        pv.set_nvml_reader(lambda uh: None)                                                # NVML cannot place the card
        pv.round_start(now=1.0)
        assert pv.cap_rows(16384, 64)[0] == 16384
        clock["t"] += pv.PUB_STALE_S + 1.0
        assert pv.cap_rows(16384, 64)[0] == 64                                             # the N1 fallback: stale -> careful
    finally:
        pv.set_nvml_reader(None)
        _pv_done(pv)


def test_nvml_the_peer_names_its_physical_card_and_the_default_reader_finds_it(monkeypatch):
    from flliper.srt import formhp_peer_vram as pv
    from flliper.srt.layers.moe import formhp_peer_cold as PC
    from flliper.srt.registry import nvml as N

    assert pv.hash_uuid("GPU-aaa") == pv.hash_uuid("GPU-aaa") != pv.hash_uuid("GPU-bbb") and pv.hash_uuid("") == 0.0
    assert pv.hash_uuid("GPU-aaa") == float(int(pv.hash_uuid("GPU-aaa")))                  # exact in a float64
    monkeypatch.setattr(pv, "_peer_uuid", lambda: "GPU-3080-a")
    pv.detach_peer()
    pv.MEM["cuda"] = _Cuda()
    sh = PC.create_local(PC.ColdShare.layout_board_only(3))
    try:
        pv.attach_peer(sh, 1, "cpu")
        assert sh.stats[1, PC.ST_PV_UUID] == pv.hash_uuid("GPU-3080-a")

        class Mem:
            def __init__(self, free):
                self.free = free

        class Py:
            def nvmlInit(self): pass
            def nvmlDeviceGetCount(self): return 3
            def nvmlDeviceGetHandleByIndex(self, i): return i
            def nvmlDeviceGetUUID(self, h): return ["GPU-5090", "GPU-3080-a", "GPU-3080-b"][h]
            def nvmlDeviceGetMemoryInfo(self, h): return Mem([1000 * MIB, 1700 * MIB, 900 * MIB][h])

        monkeypatch.setattr(N, "_pynvml", lambda: Py())
        pv.set_nvml_reader(None)
        pv.NVML.update(handles=None, err="")
        assert pv._default_nvml_reader(int(pv.hash_uuid("GPU-3080-a"))) == pytest.approx(1700.0)
        assert pv._default_nvml_reader(int(pv.hash_uuid("GPU-3080-b"))) == pytest.approx(900.0)
        assert pv._default_nvml_reader(12345) is None                                      # a card NVML does not list
    finally:
        pv.NVML.update(handles=None, err="")
        pv.detach_peer()
        pv.MEM["cuda"] = None


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (second NVML correction): the V100 free memory is the DRIVER's, asked through the V100 seat's NVML helper client at the planning event
# (the 580 NVML cannot load in the host namespace); the 5090/3080 through the 595 NVML. Two NVML dummies; the peers' board word is the named fallback.
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _V100Src:
    def __init__(self, free=9000):
        from flliper.srt.layers.moe import formhp_v100_peer as P
        self.P, self.word, self.beat = P, P.pack_vram(free, 512, 0, 1), time.monotonic_ns()

    def __call__(self):
        return self.word, self.beat


def test_v100_nvml_foreign_allocation_between_two_plannings_is_seen(monkeypatch):
    """RED (mutant: planning on the peer's old word -> no client bound): the peer's word says 9000 free and beats; a foreign process took 7000 afterwards."""
    from flliper.srt import formhp_peer_vramask as v1

    src = _V100Src(9000)
    vh.register_v100(3, src, total_mib=16384.0, label="seat 2 bdf 0000:14:00.0", bdf="0000:14:00.0")
    driver = {"0000:14:00.0": (9000.0, 16384.0)}
    asked = []
    v1.set_client(lambda bdfs: (asked.append(list(bdfs)), {b: driver[b] for b in bdfs})[1])
    vh.v100_event_ask()                                                                    # vramask-1110: the planning event asks ONCE (gate worker); get() takes that reading
    assert vh.get(3).snapshot.free_mib == 9000.0
    driver["0000:14:00.0"] = (2000.0, 16384.0)                                             # a foreign allocation; the peer's word (heartbeat fresh) still says 9000
    vh.v100_event_ask()                                                                    # the next planning event
    h = vh.get(3)
    assert h.snapshot.free_mib == 2000.0 and h.v100["fresh"] == 1                          # seen at THIS planning
    assert asked and all(a == ["0000:14:00.0"] for a in asked)                            # the card is asked by its PCI bus id
    assert "V100 driver free of 0000:14:00.0" in str(h.snapshot.src)
    v1.set_client(None)                                                                    # the mutant: no helper -> the old word
    vh._V100[3].pop("event", None)
    vh.v100_event_ask()
    assert vh.get(3).snapshot.free_mib == 9000.0, "the mutant plans on the old peer value (this is what the test must catch)"


def test_v100_nvml_swap_and_stage_stay_the_peers_and_the_driver_gives_only_free(monkeypatch):
    from flliper.srt import formhp_peer_vramask as v1
    from flliper.srt.layers.moe import formhp_v100_peer as P

    src = _V100Src()
    src.word = P.pack_vram(9000, 512, 3000, 1)
    vh.register_v100(3, src, total_mib=16384.0, bdf="0000:14:00.0")
    v1.set_client(lambda bdfs: {b: (4000.0, 16384.0) for b in bdfs})
    vh.v100_event_ask()
    h = vh.get(3)
    assert h.snapshot.free_mib == 4000.0 and h.v100["stage"] == 3000 and h.v100["swap"] == 512


def test_v100_nvml_no_helper_is_loud_at_boot_and_the_peer_word_with_its_age_check_is_the_fallback(caplog):
    import logging

    from flliper.srt import formhp_peer_vramask as v1

    src = _V100Src(9000)
    vh.register_v100(4, src, total_mib=16384.0, bdf="0000:11:00.0")
    with caplog.at_level(logging.WARNING):
        assert v1.connect() is False
    assert any("FORMHP-V100-NVML NOT AVAILABLE" in r.getMessage() and "board word" in r.getMessage() for r in caplog.records)
    assert vh.get(4).snapshot.free_mib == 9000.0                                           # fallback: the peer's word
    src.beat = time.monotonic_ns() - int(5e9)                                              # ... with the heartbeat age check
    assert vh.get(4).v100["fresh"] == 0


def test_v100_nvml_a_failing_helper_is_named_once_and_falls_back_to_the_word(caplog):
    import logging

    from flliper.srt import formhp_peer_vramask as v1

    src = _V100Src(9000)
    vh.register_v100(3, src, total_mib=16384.0, bdf="0000:14:00.0")

    def boom(bdfs):
        raise ConnectionRefusedError("socket gone")

    v1.set_client(boom)
    with caplog.at_level(logging.WARNING):
        vh.v100_event_ask()
        vh.v100_event_ask()
        assert vh.get(3).snapshot.free_mib == 9000.0 and vh.get(3).snapshot.free_mib == 9000.0
    named = [r for r in caplog.records if "FORMHP-V100-NVML query for 0000:14:00.0 failed" in r.getMessage()]
    assert len(named) == 1 and v1.stats()["fails"] == 2


def test_two_nvml_dummies_595_for_the_3080_and_the_helper_for_the_v100_in_one_planning(monkeypatch):
    """Both NVMLs at the same asking events: card 1 (3080, 595 NVML via the board's UUID hash) and card 3 (V100, helper by BDF)."""
    from flliper.srt import formhp_peer_vram as pv
    from flliper.srt import formhp_peer_vramask as v1
    from flliper.srt.layers.moe import formhp_peer_cold as PC

    pv_, sh, c, clock = _pv_board(monkeypatch)
    try:
        sh.stats[1, PC.ST_PV_UUID] = 777.0
        r595, r580 = {777: 1500.0}, {"0000:14:00.0": (6000.0, 16384.0)}
        pv.set_nvml_reader(lambda uh: r595.get(int(uh)))
        v1.set_client(lambda bdfs: {b: r580[b] for b in bdfs})
        vh.register_v100(3, _V100Src(9000), total_mib=16384.0, bdf="0000:14:00.0")
        pv.round_start(now=1.0)
        vh.v100_event_ask()
        h1 = vh.arm(1, 20480, plan_line_mib=1024.0, hard_floor_mib=656.0, clock=time.monotonic, sink=vh._LineSink())
        vh._peer_refresh(1)
        assert 1500.0 <= h1.snapshot.free_mib < 1500.0 + pv.view(1)["ret"] + 1.0 and vh.get(3).snapshot.free_mib == 6000.0
        r595[777], r580["0000:14:00.0"] = 300.0, (800.0, 16384.0)                           # foreign allocations on BOTH families between two plannings
        vh.v100_event_ask()
        vh._peer_refresh(1)
        assert h1.snapshot.free_mib < 300.0 + pv.view(1)["ret"] + 1.0 and vh.get(3).snapshot.free_mib == 800.0
    finally:
        pv.set_nvml_reader(None)
        _pv_done(pv)


def test_v100_nvml_module_is_the_narrow_interface_without_ctypes_and_the_register_path_passes_the_bdf():
    src = open(os.path.join(os.path.dirname(vh.__file__), "formhp_peer_vramask.py")).read()
    body = src.split('"""', 2)[2]
    i, j = body.index("def _pidfd_open"), body.index("_NAMED_ONCE: set")      # the raw pidfd_open syscall (no NVML) is the one place this module touches the C library (A2b: the pidfd of the seat's death)
    assert "ctypes" not in body[:i] + body[j:] and "nvml" not in (body[i:j]).lower(), "the 580 NVML is NOT loaded in the host namespace"
    host = open(os.path.join(os.path.dirname(vh.__file__), "layers", "moe", "formhp_v100_host.py")).read()
    assert "bdf=str(jp.bdf or \"\")" in host and "formhp_peer_vramask" in host


# ---- (221f) formhp-pf2b-v100roomfirst-1125
def test_221f_a_release_cards_stage_room_goes_before_the_5090s_room_job(ctl, monkeypatch):
    """Z1D32 (c5a23000d2), the cut with an attention layer on each V100: "peer_room_lend card=3 ... gesendet", then four forwards
    of the 5090's own room jobs and "PEER-ROOM tier=4 seq=33 aborted before the LEND ... 0 victim(s) none moved", "the V100 rooms were not lent
    within 4 forwards" -- A8's order kept the stage's room behind every room job of the pass that only bridged the wait for it. A RELEASE card's
    want-out room (a V100's tail for a PF2b stage) is planned first; a 3080's room stays behind the 5090's (A8, the test above)."""
    d = _world()
    _attach(d, ctl)
    d.room_victims = lambda: {0: [0, 1]}
    monkeypatch.setattr(sc.CascadeSwapDriver, "_release_geo", lambda self, tier, L=None: object() if int(tier) == 1 else None)
    monkeypatch.delenv(sc.PEER_ROOM_FIRST_ENV, raising=False)
    d.peer_room_request(1, {0: 1, 1: 1}, 100.0)
    room = _room_of(d)
    assert room is not None and str(room[1]).startswith("peer-out:1:"), room
    assert d._pstats().get("peer_room_first", 0) >= 1 and d._pstats().get("peer_behind_5090", 0) == 0
    # the switch off: A8's order
    d2 = _world()
    _attach(d2, ctl)
    d2.room_victims = lambda: {0: [0, 1]}
    monkeypatch.setenv(sc.PEER_ROOM_FIRST_ENV, "0")
    d2.peer_room_request(1, {0: 1, 1: 1}, 100.0)
    room2 = _room_of(d2)
    assert room2 is not None and room2[1] == "out" and d2._pstats().get("peer_behind_5090", 0) >= 1


# ---------------------------------------------------------------------------------------------------------------------------------------------
# formhp-peerroom-empty-1126 (238): a room whose tail holds no expert is lent at its request
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_238_an_empty_tail_is_lent_at_the_request_without_a_plan_result(ctl, monkeypatch):
    """Z1D40 (9d5f75fc95), the cut with an attention layer on each V100: "the V100 rooms were not lent within 4 forwards
    [household book {3: 'out', 4: 'out'}; cascade request(s): tier 4: want-out job=-1 victims=0, tier 5: want-out job=-1 victims=0; lane job
    now: -; plan counters: room_requests=2]" -- nothing to move out, and only a plan result moved the request on."""
    monkeypatch.delenv(sc.PEER_ROOM_EMPTY_NOW_ENV, raising=False)
    d = _world()
    _attach(d, ctl)
    lent = []
    monkeypatch.setattr(sc.CascadeSwapDriver, "_peer_room_lend", lambda self, tier: lent.append(int(tier)))
    seq = d.peer_room_request(1, {0: 64, 1: 64}, 100.0)          # every layer keeps more rows than the tier holds experts: the tail is empty
    assert lent == [1]
    assert d._peer_room_stats.get("tail_empty_at_request") == 1
    assert d._peer_room_req[1]["seq"] == seq


def test_238_a_tail_with_experts_goes_the_plan_threads_way_as_before(ctl, monkeypatch):
    monkeypatch.delenv(sc.PEER_ROOM_EMPTY_NOW_ENV, raising=False)
    d = _world()
    _attach(d, ctl)
    lent = []
    monkeypatch.setattr(sc.CascadeSwapDriver, "_peer_room_lend", lambda self, tier: lent.append(int(tier)))
    d.peer_room_request(1, {0: 1, 1: 1}, 100.0)                  # experts sit at / above the kept row: victims
    assert lent == [] and d._peer_room_req[1]["state"] == "want-out"
    assert "tail_empty_at_request" not in d._peer_room_stats


def test_238_without_a_record_channel_or_with_the_switch_off_only_a_plan_lends(ctl, monkeypatch):
    lent = []
    monkeypatch.setattr(sc.CascadeSwapDriver, "_peer_room_lend", lambda self, tier: lent.append(int(tier)))
    d = _world()                                                 # not attached: no record channel yet
    d.peer_room_request(1, {0: 64, 1: 64}, 100.0)
    assert lent == [] and d._peer_room_req[1]["state"] == "want-out"
    monkeypatch.setenv(sc.PEER_ROOM_EMPTY_NOW_ENV, "0")
    d2 = _world()
    _attach(d2, ctl)
    d2.peer_room_request(1, {0: 64, 1: 64}, 100.0)
    assert lent == [] and d2._peer_room_req[1]["state"] == "want-out"


# ---------------------------------------------------------------------------------------------------------------------------------------------
# formhp-peerroom-bufswap-1126 (245): a peer room is planned at the cascade's idle boundary also while the buffer-swap executor runs
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _bufswap(flights=(), switched=()):
    bx = types.SimpleNamespace(flights=list(flights), switched=list(switched), pf2b_hold=None, holds=[], ticks=0)

    def hold_for_pf2b(on, why=""):
        if on and bx.pf2b_hold is None:
            bx.pf2b_hold = str(why or "pf2b")
            bx.holds.append(bx.pf2b_hold)
        elif not on:
            bx.pf2b_hold = None
    bx.hold_for_pf2b = hold_for_pf2b
    bx.idle_for_pf2b = lambda: not bx.flights and not bx.switched
    return bx


def test_245_a_tail_with_experts_gets_its_job_beside_the_buffer_swap_executor(ctl, monkeypatch, caplog):
    """Z1D41 (9c2cf9dac5): "VRAMBOSS ev=peer_room_lend card=3 ... gesendet", then "the V100 rooms were not lent within 4 forwards [...
    cascade request(s): tier 4: want-out job=-1 victims=0 ...]" -- since the executor replaced the old planners nothing planned a peer room."""
    monkeypatch.delenv(sc.PEER_ROOM_BUFSWAP_ENV, raising=False)
    d = _world()
    _attach(d, ctl)
    jobs = _launched(d)
    d._bufswap = _bufswap()
    d.peer_room_request(1, {0: 1, 1: 1}, 100.0)                   # experts sit at / above the kept row: victims ((238) does not lend)
    assert d._peer_room_req[1]["state"] == "want-out"
    with caplog.at_level("INFO"):
        assert sc.CascadeSwapDriver._peer_room_plan_now(d) is True
    assert d._peer_room_req[1]["state"] == "out-launched" and len(jobs) == 1 and jobs[0].room == "peer-out"
    assert d._bufswap.pf2b_hold == "pf2b peer room"               # the executor stands clear while the room's job runs; the episode's end releases it
    assert d.skips.get("peer_room_bufswap_plans") == 1
    assert any("FORMHP-PEER-ROOM peer-out:1:" in r.getMessage() and "-> launched" in r.getMessage() for r in caplog.records)
    assert sc.CascadeSwapDriver._peer_room_plan_now(d) is False   # out-launched: nothing more to plan


def test_245_the_executor_is_asked_to_stand_clear_first(ctl, monkeypatch):
    monkeypatch.delenv(sc.PEER_ROOM_BUFSWAP_ENV, raising=False)
    d = _world()
    _attach(d, ctl)
    jobs = _launched(d)
    d._bufswap = _bufswap(flights=[object()])                     # a load of the executor is writing into a row the tables call free
    d.peer_room_request(1, {0: 1, 1: 1}, 100.0)
    assert sc.CascadeSwapDriver._peer_room_plan_now(d) is False and jobs == []
    assert d._bufswap.pf2b_hold == "pf2b peer room" and d.skips.get("peer_room_bufswap_wait") == 1
    assert d._peer_room_req[1]["state"] == "want-out"
    d._bufswap.flights.clear()                                    # its hold tick let the group leave
    assert sc.CascadeSwapDriver._peer_room_plan_now(d) is True and len(jobs) == 1 and d._bufswap.holds == ["pf2b peer room"]


def test_245_a_room_that_came_back_ends_and_nothing_else_is_touched(ctl, monkeypatch):
    monkeypatch.delenv(sc.PEER_ROOM_BUFSWAP_ENV, raising=False)
    d = _world()
    _attach(d, ctl)
    jobs = _launched(d)
    d._bufswap = _bufswap()
    assert sc.CascadeSwapDriver._peer_room_plan_now(d) is False   # no request: the executor's tick as before
    assert d._bufswap.pf2b_hold is None
    d.peer_room_request(1, {0: 1, 1: 1}, 100.0)
    d._peer_room_put(1, state="back", job=-1)                     # the RETURN was acked: the tail's homes are homes again
    assert sc.CascadeSwapDriver._peer_room_plan_now(d) is True
    assert 1 not in (d._peer_room_req or {}) and jobs == []       # the executor's own placement fills them by heat; no hold for that
    assert d._bufswap.pf2b_hold is None


def test_245_a_kv_grow_goes_first_and_the_switch_is_the_state_of_before(ctl, monkeypatch):
    monkeypatch.delenv(sc.PEER_ROOM_BUFSWAP_ENV, raising=False)
    d = _world()
    _attach(d, ctl)
    jobs = _launched(d)
    d._bufswap = _bufswap()
    d.peer_room_request(1, {0: 1, 1: 1}, 100.0)
    d.hold = True
    monkeypatch.setattr(sc, "_hold_peers_ok", lambda drv: False)
    assert sc.CascadeSwapDriver._peer_room_plan_now(d) is False and d.skips.get("peer_room_kv_hold") == 1 and jobs == []
    d.hold = False
    monkeypatch.setenv(sc.PEER_ROOM_BUFSWAP_ENV, "0")
    assert sc.CascadeSwapDriver._peer_room_plan_now(d) is False and jobs == [] and d._peer_room_req[1]["state"] == "want-out"


def test_372_metal_a_dropped_rooms_job_is_not_launched_again_while_a_pf2b_run_stands_ready(ctl, monkeypatch, caplog):
    """Z1E16 (7625742643): "PEER-ROOM peer-out:1:3 ... 210 move(s) ... launched (plan #5)" at the END of the episode's stage pass (its first job,
    had been dropped by a KV grow), then twice "ROWS XPUT (3080 <-> 3080 write (back)) of card 1 not answered within 90 s": 228.9 s for 125k."""
    monkeypatch.delenv(sc.PEER_ROOM_BUFSWAP_ENV, raising=False)
    monkeypatch.delenv(sc.PEER_ROOM_NOT_IN_READY_ENV, raising=False)
    d = _world()
    _attach(d, ctl)
    jobs = _launched(d)
    d._bufswap = _bufswap()
    d.peer_room_request(1, {0: 1, 1: 1}, 100.0)                   # the request stands at want-out (its job was dropped: ``job_dropped``)
    ready = [True]
    monkeypatch.setattr(sc.CascadeSwapDriver, "_pf2b_run_ready", staticmethod(lambda: ready[0]))
    with caplog.at_level("INFO"):
        assert sc.CascadeSwapDriver._peer_room_plan_now(d) is False
        assert sc.CascadeSwapDriver._peer_room_plan_now(d) is False
    assert jobs == [] and d._peer_room_req[1]["state"] == "want-out", "a job went out while the run's put-back owns the cards"
    assert d._bufswap.pf2b_hold is None and d.skips.get("peer_room_pf2b_ready") == 2 and not d.skips.get("peer_room_bufswap_plans")
    said = [r.getMessage() for r in caplog.records if "NOT planned at this boundary: a PF2b run stands READY" in r.getMessage()]
    assert len(said) == 2 and "tier(s) [1]" in said[0]
    ready[0] = False                                              # the run ended: the first boundary behind it plans the room as before
    assert sc.CascadeSwapDriver._peer_room_plan_now(d) is True
    assert d._peer_room_req[1]["state"] == "out-launched" and len(jobs) == 1 and jobs[0].room == "peer-out"


def test_372_a_room_that_came_back_still_ends_and_the_switch_is_the_form_of_245(ctl, monkeypatch):
    monkeypatch.delenv(sc.PEER_ROOM_BUFSWAP_ENV, raising=False)
    monkeypatch.setattr(sc.CascadeSwapDriver, "_pf2b_run_ready", staticmethod(lambda: True))
    d = _world()
    _attach(d, ctl)
    jobs = _launched(d)
    d._bufswap = _bufswap()
    d.peer_room_request(1, {0: 1, 1: 1}, 100.0)
    d._peer_room_put(1, state="back", job=-1)                     # no victims' job: the request only ends -- also inside a run
    assert sc.CascadeSwapDriver._peer_room_plan_now(d) is True and 1 not in (d._peer_room_req or {}) and jobs == []
    d.peer_room_request(1, {0: 1, 1: 1}, 100.0)
    monkeypatch.setenv(sc.PEER_ROOM_NOT_IN_READY_ENV, "0")
    assert sc.CascadeSwapDriver._peer_room_plan_now(d) is True and len(jobs) == 1


def test_372_run_ready_reads_the_executors_run_and_never_raises(monkeypatch):
    from flliper.srt import formhp_pf2b_exec as px

    monkeypatch.setitem(px._EX, "ex", None)
    assert px.run_ready() is False and sc.CascadeSwapDriver._pf2b_run_ready() is False
    for phase, want in (("plan", False), ("lendopen", False), ("armwait", False), ("go", False), ("ready", True), ("ended", False), ("", False)):
        monkeypatch.setitem(px._EX, "ex", types.SimpleNamespace(run=types.SimpleNamespace(phase=phase)))
        assert px.run_ready() is want and sc.CascadeSwapDriver._pf2b_run_ready() is want, phase
    monkeypatch.setitem(px._EX, "ex", types.SimpleNamespace(run=None))
    assert px.run_ready() is False

    class _Bad:
        @property
        def run(self):
            raise RuntimeError("unreadable")

    monkeypatch.setitem(px._EX, "ex", _Bad())
    assert px.run_ready() is False and sc.CascadeSwapDriver._pf2b_run_ready() is False


def test_375_metal_a_tail_whose_victims_would_go_to_the_cpu_tier_is_not_emptied(ctl, monkeypatch, caplog):
    """Z1E18 (f5960f22fb): "V100-ROOM job=2510 peer-out: 293 move(s) 3080 tail -> V100 (relay) / CPU (peer room victims)", then
    "FORMHP-CPU-ROW TIER_CPU without cpu_row: 165 cell(s) ... record REFUSED" under ``_advance -> _commit`` and "the swap cascade is disabled
    (FormhpControlError: FORMHP-CPU-ROW ...): nothing moves any more" for the rest of the boot (also Z1E14, Z1E15, Z1E16)."""
    from flliper.srt.layers.moe import formhp_control as fc

    monkeypatch.delenv(sc.PEER_ROOM_BUFSWAP_ENV, raising=False)
    monkeypatch.delenv(sc.PEER_ROOM_NO_CPU_DST_ENV, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_RELAY", "0")          # no relay: the tail's victims have no partner home, only the CPU tier
    d = _world()
    d.peer_room_request(1, {0: 0, 1: 0}, 100.0)
    room = _room_of(d)
    assert room[0] and all(m[4] == TIER_CPU for m in room[0])
    cells = vr.cells_of(room[0])                                  # what such a job commits: the CPU tier, and NO row
    assert all(int(c[2]) == TIER_CPU and int(c[4]) == vr.NO_ROW for c in cells)
    with pytest.raises(fc.FormhpControlError, match="FORMHP-CPU-ROW"):
        fc.check_cpu_rows(cells)                                  # the commit the control refuses -- after which the cascade disables itself
    d = _world()
    _attach(d, ctl)
    jobs = _launched(d)
    d._bufswap = _bufswap()
    d.peer_room_request(1, {0: 0, 1: 0}, 100.0)
    with caplog.at_level("INFO"):
        assert sc.CascadeSwapDriver._peer_room_plan_now(d) is False
    assert jobs == [], "a job with victims for the CPU tier went out: its commit is refused and the cascade stops for the rest of the boot"
    assert 1 not in (d._peer_room_req or {}) and d.skips.get("peer_room_cpu_dst") == 1          # the room failed by name: nothing lent, the tail stays
    said = [r.getMessage() for r in caplog.records]
    assert any("FORMHP-PEER-ROOM peer-out:1:" in m and "NOT launched" in m and "would put an expert on the CPU tier without a CPU row" in m for m in said)
    assert any("FORMHP-PEER-ROOM tier=1" in m and "failed:" in m and "have no partner home" in m for m in said)


def test_375_a_tail_with_partner_homes_for_every_victim_still_gets_its_job_and_the_switch_is_the_form_before(ctl, monkeypatch):
    monkeypatch.delenv(sc.PEER_ROOM_BUFSWAP_ENV, raising=False)
    monkeypatch.delenv(sc.PEER_ROOM_NO_CPU_DST_ENV, raising=False)
    d = _world()
    _attach(d, ctl)
    jobs = _launched(d)
    d._bufswap = _bufswap()
    d.peer_room_request(1, {0: 1, 1: 1}, 100.0)                   # the world of (245): the victims have V100 homes
    assert sc.CascadeSwapDriver._peer_room_plan_now(d) is True and len(jobs) == 1
    assert all(int(m[4]) != TIER_CPU for m in jobs[0].moves) and not d.skips.get("peer_room_cpu_dst")
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_RELAY", "0")
    monkeypatch.setenv(sc.PEER_ROOM_NO_CPU_DST_ENV, "0")          # the switch: launched as before (the form whose commit the control refuses)
    d2 = _world()
    _attach(d2, ctl)
    jobs2 = _launched(d2)
    d2._bufswap = _bufswap()
    d2.peer_room_request(1, {0: 0, 1: 0}, 100.0)
    assert sc.CascadeSwapDriver._peer_room_plan_now(d2) is True and len(jobs2) == 1 and any(int(m[4]) == TIER_CPU for m in jobs2[0].moves)


def test_245_the_idle_boundary_asks_the_room_in_front_of_the_executor_s_tick():
    import inspect

    src = inspect.getsource(sc.CascadeSwapDriver._advance)
    i = src.index("if CascadeSwapDriver._peer_room_plan_now(self):")
    assert src.index('if self.state == self.IDLE and getattr(self, "_bufswap", None) is not None:') < i < src.index("self._bufswap.tick()", i)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# formhp-pf2b-v100yield-1126 (246): a V100's room whose residents YIELD on the card for the episode -- no victim job, the LEND goes out with the placement
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _yield_room(d, tier=1, kept=None, mib=100.0):
    kept = dict(kept or {0: 1, 1: 1})
    d.set_peer_row_bound(tier, kept)                               # ``_peer_room_start`` sets a release card's bound before the request
    return sc.CascadeSwapDriver._peer_room_yield_request(d, tier, kept, mib)


def test_246_a_yield_room_plans_no_job_and_its_lend_goes_out_at_the_go(ctl, monkeypatch, caplog):
    """Z1D47 (23560943f2): "V100-ROOM job=1769 peer-out: 233 move(s)" of a tail of 1090, "SWAP job=1769 dropped ... for a FORMHP-KVELASTIC grow",
    "the V100 rooms were not lent within 4 forwards [... tier 4: out-launched job=1769 moved=233 tail=1090 ...]" -- ten jobs a room, every episode refused."""
    monkeypatch.delenv(sc.PEER_ROOM_YIELD_ENV, raising=False)
    d = _world()
    _attach(d, ctl)
    jobs = _launched(d)
    d._bufswap = _bufswap()
    with caplog.at_level("INFO"):
        _yield_room(d)
    assert d._peer_room_req[1]["state"] == "want-yield" and d._peer_room_req[1]["yield"] is True
    assert any("YIELD room of 100 MiB asked" in r.getMessage() for r in caplog.records)
    assert sc.CascadeSwapDriver._peer_room_plan_now(d) is False and jobs == [] and ctl.sent == []     # no victims' job, nothing on the wire
    assert d._peer_bound == {(0, 1): 1, (1, 1): 1} and d.peer_room_yield_away() == []                  # the bound stands, nobody is away yet
    assert d.peer_room_yield_step(False) == [] and d._peer_room_req[1]["state"] == "want-yield"        # a poll before the placement changes nothing
    assert d.peer_room_yield_go() == [1]
    cells, _kind, job = ctl.sent[-1]
    assert set(cells[:, 1].tolist()) == {pr.YIELD_ROWS_MARK} and (job & 3) == pr.OP_LEND_ROOM and len(ctl.sent) == 1
    assert d._peer_room_req[1]["state"] == "lend-sent" and d.peer_room_yield_away() == [1]
    assert d.peer_room_yield_go() == [] and len(ctl.sent) == 1                                         # once
    assert d.peer_room_yield_step(False) == [1] and d._peer_room_req[1]["state"] == "lent"             # the ack: lent, the residents are away
    assert jobs == []


def test_246_the_way_home_sends_the_return_and_the_room_ends_without_a_back_job(ctl):
    d = _world()
    _attach(d, ctl)
    jobs = _launched(d)
    _yield_room(d)
    d.peer_room_yield_go()
    d.peer_room_yield_step(False)
    assert d.peer_room_yield_step(True, "pf2b episode 3 end") == [1]
    assert len(ctl.sent) == 2 and (ctl.sent[-1][2] & 3) == pr.OP_RETURN and d._peer_room_req[1]["state"] == "return-sent"
    assert d.peer_room_yield_step(True, "pf2b episode 3 end") == [] and 1 not in d._peer_room_req      # acked: gone -- no 'back' state, no job
    assert d._peer_bound == {} and jobs == [] and len(ctl.sent) == 2


def test_246_the_episode_s_end_starts_the_way_home_at_once(ctl):
    """``BOSS.peer_room_executor`` at the episode's end: a lent yield room's RETURN goes out in the same event (the card reads its form copies while the
    host puts its own rows back); the old way's room waits for the next plan boundary, as before."""
    d = _world()
    _attach(d, ctl)
    _yield_room(d)
    d.peer_room_yield_go()
    d.peer_room_yield_step(False)
    assert d._peer_room_exec_return(1, "PF2b-Episode endet") is True
    assert d._peer_room_req[1]["state"] == "return-sent" and (ctl.sent[-1][2] & 3) == pr.OP_RETURN
    d2 = _lent_entry(_fake_control(), "lent")
    assert d2._peer_room_exec_return(1, "x") is True and d2._peer_room_req[1]["state"] == "want-return"


def test_246_a_refused_return_is_asked_again_and_the_book_is_not_reopened(ctl, monkeypatch):
    d = _world()
    _attach(d, ctl)
    _yield_room(d)
    d.peer_room_yield_go()
    d.peer_room_yield_step(False)
    told = []
    monkeypatch.setattr(vh.BOSS, "peer_room_rebook", lambda *a, **k: told.append(a), raising=False)
    d.peer_room_yield_step(True, "end")                                                                # RETURN #1 sent
    ctl.nacks[ctl.sent[-1][2]] = [{"expert": pr.NACK_YIELD_HOME, "layer": 0, "capacity": 2, "held": 1}]
    assert d.peer_room_yield_step(True, "end") == [1]                                                  # refused -> lent again -> RETURN #2 sent in the same step
    assert told == [] and d._peer_room_req[1]["state"] == "return-sent" and d._peer_room_req[1]["ret_nacks"] == 1 and len(ctl.sent) == 3
    assert d._peer_bound == {(0, 1): 1, (1, 1): 1}                                                     # the bound stays while they are away
    assert d.peer_room_yield_step(True, "end") == [] and 1 not in d._peer_room_req


def test_246_an_episode_that_ends_before_the_placement_closes_the_room_with_nothing_sent(ctl):
    d = _world()
    _attach(d, ctl)
    _yield_room(d)
    assert d._peer_room_exec_return(1, "PF2b-Episode endet (refused)") is True
    assert 1 not in d._peer_room_req and d._peer_bound == {} and ctl.sent == []
    _yield_room(d)
    assert d.peer_room_yield_step(True, "a pass of today's path") == [] and 1 not in d._peer_room_req and ctl.sent == []


def test_246_only_a_card_that_says_so_yields(monkeypatch):
    d = _world()
    geo = types.SimpleNamespace(yields=True)
    monkeypatch.setattr(sc.CascadeSwapDriver, "_release_geo", lambda self, tier, L=None: geo)
    assert sc.CascadeSwapDriver._peer_room_yield_ok(d, 4) is True
    geo.yields = False
    assert sc.CascadeSwapDriver._peer_room_yield_ok(d, 4) is False                                     # the card's geometry carries no "yield": the cascade's jobs
    geo.yields = True
    monkeypatch.setenv(sc.PEER_ROOM_YIELD_ENV, "0")
    assert sc.CascadeSwapDriver._peer_room_yield_ok(d, 4) is False
    monkeypatch.delenv(sc.PEER_ROOM_YIELD_ENV)
    monkeypatch.setattr(sc.CascadeSwapDriver, "_release_geo", lambda self, tier, L=None: None)
    assert sc.CascadeSwapDriver._peer_room_yield_ok(d, 1) is False                                     # a 3080: no release geometry


# ---------------------------------------------------------------------------------------------------------------------------------------------
# formhp-pf2b-v100return-many-1126 (252): the yield rooms of several cards go home in ONE record -- the cards work at the same time
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _two_lent_yield_rooms(d, ctl):
    _attach(d, ctl)
    _yield_room(d, tier=1)
    _yield_room(d, tier=2)
    d.peer_room_yield_go()
    d.peer_room_yield_step(False)
    assert d._peer_room_req[1]["state"] == "lent" and d._peer_room_req[2]["state"] == "lent"
    return len(ctl.sent)


def test_252_the_yield_rooms_of_two_cards_go_home_in_one_record(ctl, monkeypatch):
    """Z1D49 (ba4ea04dd3): "ACK-LAT record 1476 3: ... seat2=2873.2" (tier 4's RETURN), then tier 5's -- "YIELD HOME: 922 resident(s) ... in
    2881.5 ms": the channel carries one record at a time and a card acks its RETURN when its residents are home, 5.8 s one behind the other."""
    monkeypatch.delenv(sc.PEER_ROOM_RETURN_MANY_ENV, raising=False)
    d = _world()
    n0 = _two_lent_yield_rooms(d, ctl)
    assert d.peer_room_yield_step(True, "pf2b episode 3 end") == [1, 2]
    assert len(ctl.sent) == n0 + 1                                                                     # ONE record
    cells, _kind, job = ctl.sent[-1]
    assert (job & 3) == pr.OP_RETURN and sorted(set(cells[:, 2].tolist())) == [1, 2] and len(cells) == 4
    assert [d._peer_room_req[t]["state"] for t in (1, 2)] == ["return-sent"] * 2
    assert d._peer_room_req[1]["ret_job"] == d._peer_room_req[2]["ret_job"] == job and d._peer_room_req[1]["ret_group"] == (1, 2)
    assert d.peer_room_yield_step(True, "pf2b episode 3 end") == [] and not d._peer_room_req           # both acked: both home, both rooms gone
    assert d._peer_bound == {} and len(ctl.sent) == n0 + 1
    assert d._peer_room_stats.get("return_many") == 1 and d._peer_room_stats.get("returned") == 2


def test_252_a_card_that_refuses_its_share_is_asked_again_alone(ctl, monkeypatch):
    monkeypatch.delenv(sc.PEER_ROOM_RETURN_MANY_ENV, raising=False)
    d = _world()
    n0 = _two_lent_yield_rooms(d, ctl)
    told = []
    monkeypatch.setattr(vh.BOSS, "peer_room_rebook", lambda *a, **k: told.append(a), raising=False)
    d.peer_room_yield_step(True, "end")
    job = ctl.sent[-1][2]
    ctl.nacks[job] = [{"expert": pr.NACK_YIELD_HOME, "layer": 0, "capacity": 2, "held": 1, "peer": 2, "seat": 1}]      # card 2's residents are not all home
    assert d.peer_room_yield_step(True, "end") == [2]                                                  # card 1 is home; card 2 is asked again in the same step
    assert 1 not in d._peer_room_req and d._peer_room_req[2]["state"] == "return-sent" and d._peer_room_req[2]["ret_nacks"] == 1
    assert told == [] and len(ctl.sent) == n0 + 2 and set(ctl.sent[-1][0][:, 2].tolist()) == {2}       # its own record, the book is not re-opened
    assert d._peer_bound == {(0, 2): 1, (1, 2): 1}                                                     # card 1's bound is lifted, card 2's stays
    ctl.nacks.clear()
    assert d.peer_room_yield_step(True, "end") == [] and not d._peer_room_req and d._peer_bound == {}


def test_252_a_refusal_that_names_no_card_counts_for_every_card_of_the_record(ctl):
    assert pr.host_result_many(ctl, 7, (1, 2), pr.OP_RETURN) == {1: True, 2: True}
    ctl.nacks[7] = [{"expert": pr.NACK_YIELD_HOME, "layer": 0}]
    assert pr.host_result_many(ctl, 7, (1, 2), pr.OP_RETURN) == {1: False, 2: False}
    ctl.acked = False
    assert pr.host_result_many(ctl, 7, (1, 2), pr.OP_RETURN) is None                                   # not acked by every seat yet: no verdict, no wait
    assert pr.host_send_many(ctl, object(), [(1, {0: 1}), (2, {0: 1})], pr.OP_LEND_ROOM)[0] is not None and ctl.sent == []     # a LEND: one record a tier


def test_252_a_busy_channel_holds_the_group_together(ctl, monkeypatch):
    monkeypatch.delenv(sc.PEER_ROOM_RETURN_MANY_ENV, raising=False)
    d = _world()
    n0 = _two_lent_yield_rooms(d, ctl)
    ctl.strict, ctl.unacked = True, True                                                               # another record is still out
    assert d.peer_room_yield_step(True, "end") == [1, 2] and len(ctl.sent) == n0                       # nothing leaves -- and never one of the two alone
    assert [d._peer_room_req[t]["state"] for t in (1, 2)] == ["want-return"] * 2
    assert d.peer_room_yield_step(True, "end") == [1, 2] and len(ctl.sent) == n0
    ctl.unacked = False
    d.peer_room_yield_step(True, "end")                                                                # the channel is free: ONE record (the stand-in acks it at once)
    assert len(ctl.sent) == n0 + 1 and sorted(set(ctl.sent[-1][0][:, 2].tolist())) == [1, 2] and not d._peer_room_req


def test_252_switch_off_one_record_a_card(ctl, monkeypatch):
    monkeypatch.setenv(sc.PEER_ROOM_RETURN_MANY_ENV, "0")
    d = _world()
    n0 = _two_lent_yield_rooms(d, ctl)
    d.peer_room_yield_step(True, "end")
    assert len(ctl.sent) == n0 + 2 and [set(c[:, 2].tolist()) for c, _k, _j in ctl.sent[-2:]] == [{1}, {2}]
    assert all(not d._peer_room_req[t].get("ret_group") for t in (1, 2))
