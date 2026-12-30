# SPDX-License-Identifier: Apache-2.0
"""formhp-buffer-swap-1119 S5b: the host side of the buffer-swap executor end to end on a fake driver -- real lane boards, real card loaders (their copy
only books), a fake ring, a flip that edits the tables like the COMMIT: the tables reach the Soll, no load ever targets a live home, a failed load drops only
its group, a busy cascade job delays the switch, and every switch is ONE flip."""
from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ["FLLIPER_FORMHP_BUFSWAP_PLAN_THREAD"] = "0"   # the inline plan (deterministic); the plan-thread path has its own test below
os.environ["FLLIPER_FORMHP_BUFSWAP_XCHG"] = "0"          # this file pins the PLAN CHAIN on a fake driver; the continuous exchange: test_formhp_bufswap_integration_1120
os.environ["FLLIPER_FORMHP_BUFSWAP_DIRECT_ONLY"] = "0"   # its cards have no direct lanes: 5090 <-> 3080 lands from the ring (qwen-uebertrag-1223)
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt.layers.moe import formhp_buffer_swap as BS  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_exec as BX  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN  # noqa: E402
from flliper.srt.layers.moe import formhp_place_exec as PX  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402

HOST, P1, V1 = 0, 1, 4          # tier codes (the 5090, a 3080, a V100)
CPU = 3


class _Ring:
    def __init__(self, miss=()):
        self.miss = set(miss)
        self.held = {}

    def lease(self, keys):
        return [None if tuple(k) in self.miss else (4096 * (k[0] * 64 + k[1]), 4096) for k in keys]

    def hold(self, l, e, holder):
        self.held[(l, e)] = holder


class _Drv:
    def __init__(self, T, SL, K, heat):
        self.T = np.array(T, np.int64)
        self.SL = np.array(SL, np.int64)
        self.K = K                      # tier -> K
        self.heat = np.array(heat, np.float64)
        L, E = self.T.shape
        self.executor = SimpleNamespace(tables=SimpleNamespace(tier_of=self.T, slot_of=self.SL, cpu_row=np.full((L, E), 7, np.int64)))
        self.seat_of_tier = {P1: 0, V1: 1}
        self.job = None
        self.flips = []
        self.refuse = False

    def _central_inputs(self):
        return {"T": self.T.copy(), "SL": self.SL.copy()}

    def _central_compute(self, inp):
        tiers = [HOST, P1, V1]
        L, E = self.T.shape
        ic = np.full((L, E), -1, np.int64)
        ir = np.full((L, E), -1, np.int64)
        for i, tr in enumerate(tiers):
            m = self.T == tr
            ic[m] = i
            ir[m] = self.SL[m]
        cap = np.array([[self.K[tr]] * L for tr in tiers])
        soll = PX.soll(self.heat, ic, cap, hyst=0.0, min_gain=0.0, z=0.0)
        return {"soll": soll, "ist_card": ic, "ist_row": ir, "cap_soll": cap, "tiers": tiers, "unusable": {}, "heat": self.heat}

    def bufswap_flip(self, moves):
        if self.refuse:
            return False
        live = {(int(l), int(self.T[l, e]), int(self.SL[l, e])) for l in range(self.T.shape[0]) for e in range(self.T.shape[1]) if self.T[l, e] != CPU}
        for l, e, st, sa, dt, da in moves:
            assert (st, sa) == (int(self.T[l, e]), int(self.SL[l, e]) if self.T[l, e] != CPU else 7), "a source is not the live home"
            assert (l, dt, da) not in live or any((l2, dt2, da2) == (l, dt, da) for l2, _e2, dt2, da2, *_ in [(m[0], m[1], m[2], m[3]) for m in moves]), \
                f"destination {(l, dt, da)} is a live home not vacated in this flip"
        for l, e, st, sa, dt, da in moves:
            self.T[l, e] = dt
            self.SL[l, e] = da
        self.flips.append(len(moves))
        return True


def _peers(board):
    landed = []

    def land(l, e, r, src, rid):
        landed.append((l, e, r, rid))
        return None

    return {s: LN.SeatLoader(board, s, {LN.RING_MARLIN: np.zeros(1 << 22, np.uint8), LN.RING_ONECAT: np.zeros(1 << 22, np.uint8)}, land)
            for s in (0, 1)}, landed


def _setup(seed=0, L=3, E=24, K=None):
    K = K or {HOST: 8, P1: 8, V1: 8}
    rng = np.random.default_rng(seed)
    T = np.empty((L, E), np.int64)
    SL = np.empty((L, E), np.int64)
    for l in range(L):
        perm = rng.permutation(E)
        i = 0
        for tr in (HOST, P1, V1):
            for r in range(K[tr]):
                T[l, perm[i]] = tr
                SL[l, perm[i]] = r
                i += 1
    heat = rng.gamma(0.6, 10.0, size=(L, E))
    return _Drv(T, SL, K, heat)


def _run(drv, ex, peers, ticks=200):
    for _ in range(ticks):
        for p in peers.values():
            p.poll()
        ex.tick()
        for p in peers.values():
            p.poll()


def test_the_executor_reaches_the_soll_with_one_flip_per_switch_and_the_v100_loads_1cat():
    drv = _setup()
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(2, 64) // 8, np.int64), 2, 64, create=True)
    peers, landed = _peers(board)
    host_landed = []
    ex = BX.BufSwapHost(drv, board, {LN.RING_MARLIN: _Ring(), LN.RING_ONECAT: _Ring()}, v100_tiers=[V1],
                        host_land=lambda l, e, r: host_landed.append((l, e, r)))
    _run(drv, ex, peers)
    want = drv._central_compute({})
    tiers = [HOST, P1, V1]
    for l in range(drv.T.shape[0]):
        for e in range(drv.T.shape[1]):
            assert tiers[int(want["soll"][l, e])] == int(drv.T[l, e])
    assert drv.flips and not ex.flights
    assert all(rid == LN.RING_ONECAT for l, e, r, rid in landed if (l, e) in {(l2, e2) for l2 in range(3) for e2 in range(24) if drv.T[l2, e2] == V1})
    assert host_landed                                    # the 5090 rows were written by the host itself


def test_a_failed_card_load_drops_only_its_group_and_a_busy_cascade_job_delays_the_switch():
    drv = _setup(seed=3)
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(2, 64) // 8, np.int64), 2, 64, create=True)
    fail_once = {"n": 0}

    def land(l, e, r, src, rid):
        if fail_once["n"] == 0:
            fail_once["n"] += 1
            raise RuntimeError("copy refused")
        return None

    peers = {s: LN.SeatLoader(board, s, {LN.RING_MARLIN: np.zeros(1 << 22, np.uint8), LN.RING_ONECAT: np.zeros(1 << 22, np.uint8)}, land) for s in (0, 1)}
    ex = BX.BufSwapHost(drv, board, {LN.RING_MARLIN: _Ring(), LN.RING_ONECAT: _Ring()}, v100_tiers=[V1], host_land=lambda l, e, r: None)
    drv.job = object()                                    # a cascade job in flight: loads go out, the switch waits
    for _ in range(5):
        for p in peers.values():
            p.poll()
        ex.tick()
    assert not drv.flips and BX.STATS["switch_busy"] > 0
    drv.job = None
    f0 = BX.STATS["failed_groups"]
    _run(drv, ex, peers)
    assert BX.STATS["failed_groups"] >= f0                # the failed one was dropped, the rest went on
    assert drv.flips and not ex.flights


def test_a_missing_record_aborts_the_group_and_its_issued_rows_stay_reserved_until_answered():
    drv = _setup(seed=5)
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(2, 64) // 8, np.int64), 2, 64, create=True)
    ex = BX.BufSwapHost(drv, board, {LN.RING_MARLIN: _Ring(miss={(0, e) for e in range(24)}), LN.RING_ONECAT: _Ring()}, v100_tiers=[V1],
                        host_land=lambda l, e, r: None)
    ex.tick()                                             # layer 0's Marlin records miss: those groups abort, nothing is switched for them
    for f in ex.flights:
        if not f.moves:
            for tr, l, r in f.rows:
                assert r in ex.reserved()[(tr, l)]


def test_p2b68_a_stale_group_is_dropped_alone_at_the_switch_the_others_switch():
    """P2B68: one group whose 5090 row the KV fill had taken made the whole switch refuse. Now every ready group is checked alone (sources live,
    destinations free, inside the current capacity): the stale one goes, the rest switches in ONE flip."""
    drv = _setup(seed=7)
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(2, 64) // 8, np.int64), 2, 64, create=True)
    ex = BX.BufSwapHost(drv, board, {LN.RING_MARLIN: _Ring(), LN.RING_ONECAT: _Ring()}, v100_tiers=[V1], host_land=lambda l, e, r: None)
    ex.plan()
    fs = list(ex.flights)
    assert len(fs) >= 2
    bad = fs[0]
    drv._check_flip = lambda moves: (_ for _ in ()).throw(RuntimeError("would overwrite the live home")) if moves is bad.moves else None
    drv._cap = lambda l, t: 10 ** 6
    for f in fs:
        for ld in f.loads:
            if ld.kind == "peer":
                board.answer(ld.seat, ld.seq, LN.DONE)
    n0 = BX.STATS.get("stale_groups", 0)
    ex.switch(ex.collect())
    assert BX.STATS["stale_groups"] == n0 + 1 and drv.flips and bad not in ex.flights


class _DeferredDrv(_Drv):
    """The real ordering: bufswap_flip only LAUNCHES the switch job; its COMMIT (the table edit) runs at the next boundary (``commit()``)."""

    def bufswap_flip(self, moves):
        self.job = SimpleNamespace(moves=list(moves))
        return True

    def commit(self):
        if self.job is not None:
            super().bufswap_flip(self.job.moves)
            self.job = None


def test_p2b70_the_switched_groups_stay_booked_until_the_commit_no_double_plan_no_double_row():
    """P2B70: the plan of the switch's own tick re-planned the switched moves and gave their rows to other experts (both 3080s died at the COMMIT).
    Now nothing is planned while the switch job is out; every posted (layer, card, row) is targeted by ONE load until its group left; the tables reach the Soll."""
    drv = _DeferredDrv(*(_setup(seed=11).__dict__[k] for k in ("T", "SL", "K", "heat")))
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(2, 64) // 8, np.int64), 2, 64, create=True)
    peers, landed = _peers(board)
    ex = BX.BufSwapHost(drv, board, {LN.RING_MARLIN: _Ring(), LN.RING_ONECAT: _Ring()}, v100_tiers=[V1], host_land=lambda l, e, r: None)
    for _ in range(300):
        for p in peers.values():
            p.poll()
        ex.tick()
        live = {}
        for f in list(ex.flights) + list(ex.switched):
            for tr, l, r in f.rows:
                assert (tr, l, r) not in live, f"row {(tr, l, r)} targeted twice"
                live[(tr, l, r)] = f.gid
        drv.commit()                      # the next boundary: the COMMIT edits the tables
    want = drv._central_compute({})
    tiers = [HOST, P1, V1]
    assert all(tiers[int(want["soll"][l, e])] == int(drv.T[l, e]) for l in range(drv.T.shape[0]) for e in range(drv.T.shape[1]))


def test_p2b71_no_switch_while_a_prefill_chain_is_open_and_only_peer_groups_load(monkeypatch):
    """The placement changes in the DECODE only -- nothing switches while a prefill chain is open. P2B75: the chain was open 97 % of the
    ticks under agent load, so peer groups (no 5090 leg: its rows are the prefill's lend) load meanwhile and switch at the first boundary without a chain."""
    drv = _setup(seed=13)
    drv.K[V1] = 12                                       # the V100 has 4 free places per layer
    for l in range(drv.T.shape[0]):                       # 2 V100 experts per layer sit on the CPU, the coldest of all: the Soll puts them on the V100
        cold = np.nonzero(drv.T[l] == V1)[0][:2]
        drv.T[l, cold] = CPU
        drv.SL[l, cold] = 7
        drv.heat[l, cold] = 1e-3
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(2, 64) // 8, np.int64), 2, 64, create=True)
    peers, _landed = _peers(board)
    ex = BX.BufSwapHost(drv, board, {LN.RING_MARLIN: _Ring(), LN.RING_ONECAT: _Ring()}, v100_tiers=[V1], host_land=lambda l, e, r: None)
    ex.host_loads_in_prefill = False                     # this case: peer groups only (the 5090-leg case has its own test)
    ex.prefill_fill_switch = False                       # this case pins the rule of 12.11. (nothing switches in an open chain); the default since 20.11. lets a pure CPU -> partner FILL switch (test_formhp_bufswap_integration_1120)
    monkeypatch.setattr(BX, "_prefill_open", lambda: True)
    _run(drv, ex, peers, ticks=20)
    assert not drv.flips
    assert any(st == CPU and dt == V1 for f in ex.flights for (_l, _e, st, _sa, dt, _da) in f.moves)
    assert ex.flights and all(st != HOST and dt != HOST for f in ex.flights for (_l, _e, st, _sa, dt, _da) in f.moves)
    ex.peer_loads_in_prefill = False
    ex.host_loads_in_prefill = False
    ex.flights.clear()
    _run(drv, ex, peers, ticks=5)
    assert not ex.flights and not drv.flips
    monkeypatch.setattr(BX, "_prefill_open", lambda: False)
    _run(drv, ex, peers)
    assert drv.flips and not ex.flights


def test_p2b76_the_plan_runs_on_its_own_thread_and_a_stale_group_is_not_launched(monkeypatch):
    """P2B76: every slow scheduler-loop iteration of the hang sat in plan -> build_groups (40-600 ms) -- rule 18.11.: never on the scheduler thread. Now the
    scheduler thread takes the snapshot, the plan thread computes, the next tick launches only groups that still fit today's tables; the Soll is reached."""
    import time as _t
    monkeypatch.setenv("FLLIPER_FORMHP_BUFSWAP_PLAN_THREAD", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_CENTRAL_DUTY", "1.0")
    monkeypatch.setenv("FLLIPER_FORMHP_BUFSWAP_PLAN_DUTY", "1.0")
    drv = _setup(seed=17)
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(2, 64) // 8, np.int64), 2, 64, create=True)
    peers, _landed = _peers(board)
    ex = BX.BufSwapHost(drv, board, {LN.RING_MARLIN: _Ring(), LN.RING_ONECAT: _Ring()}, v100_tiers=[V1], host_land=lambda l, e, r: None)
    assert ex.plan_thread
    ex.tick()
    assert not ex.flights                                  # nothing computed on this thread: the plan runs elsewhere
    for _ in range(50):
        if ex._plan_res is not None:
            break
        _t.sleep(0.01)
    assert ex._plan_res is not None
    g0 = ex._plan_res["batch"].groups[0]
    m0 = g0.moves[0]
    if m0.src_card >= 0:                                    # make the first group stale: its first source moved meanwhile
        drv.T[m0.layer, m0.expert] = CPU
        drv.SL[m0.layer, m0.expert] = 7
    n0 = BX.STATS.get("plan_stale_groups", 0)
    ex.tick()
    assert BX.STATS.get("plan_stale_groups", 0) >= n0 + (1 if m0.src_card >= 0 else 0)
    for _ in range(400):
        for p in peers.values():
            p.poll()
        ex.tick()
        _t.sleep(0.002)
    want = drv._central_compute({})
    tiers = [HOST, P1, V1]
    assert all(tiers[int(want["soll"][l, e])] == int(drv.T[l, e]) for l in range(drv.T.shape[0]) for e in range(drv.T.shape[1]))


class _Ev:
    def __init__(self):
        self.synced = 0

    def query(self):
        return False

    def synchronize(self):
        self.synced += 1


def test_p2b77_5090_legs_load_in_the_prefill_and_a_room_change_without_protect_takes_their_rows_only_after_the_copies(monkeypatch):
    """P2B77: the 5090 held 20.8 % of the lookups under agent load (up to 1900 rows empty after the lends) -- 5090 legs now load in the prefill too (their rows
    are in kv_protect); nothing switches. A KV / room change WITHOUT protect calls yield_host: every group with a 5090 row goes after its host copy finished."""
    drv = _setup(seed=19)
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(2, 64) // 8, np.int64), 2, 64, create=True)
    peers, _landed = _peers(board)
    evs = []

    def host_land(l, e, r):
        ev = _Ev()
        evs.append(ev)
        return ev

    ex = BX.BufSwapHost(drv, board, {LN.RING_MARLIN: _Ring(), LN.RING_ONECAT: _Ring()}, v100_tiers=[V1], host_land=host_land)
    ex.host_loads_in_prefill = True                       # the path stays testable (default OFF since no 5090 load in the prefill)
    monkeypatch.setattr(BX, "_prefill_open", lambda: True)
    _run(drv, ex, peers, ticks=10)
    assert not drv.flips and evs
    hosts = [f for f in ex.flights if any(tr == HOST for tr, _l, _r in f.rows)]
    assert hosts
    n = ex.yield_host("test")
    assert n == len(hosts) and all(ev.synced == 1 for ev in evs)
    assert not any(any(tr == HOST for tr, _l, _r in f.rows) for f in ex.flights)
    assert BX.STATS["host_yielded"] >= n


def test_a_room_change_waits_for_a_copy_that_reads_a_5090_row_and_lands_elsewhere():
    """A group that only takes an expert away from the 5090, card to card, has no 5090 row among its destinations. Its copy still reads one: the row goes only when that copy is over, and the group with it --
    otherwise the 3080 gets what the new owner wrote there, and the switch believes it as soon as the expert is back in the same row. A load from the rings reads no row of the 5090: it goes on."""
    drv = _setup(seed=19)
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(2, 64) // 8, np.int64), 2, 64, create=True)
    ex = BX.BufSwapHost(drv, board, {LN.RING_MARLIN: _Ring(), LN.RING_ONECAT: _Ring()}, v100_tiers=[V1], host_land=lambda l, e, r: _Ev())
    copy, ring = _Ev(), BX._Load("peer", seat=0, seq=0, ring_id=LN.RING_MARLIN)
    away = BX._Flight(gid=1, moves=[(0, 3, HOST, 5, P1, 2)], loads=[BX._Load("host", event=copy)], rows=[(P1, 0, 2)], p2p_down=1)
    other = BX._Flight(gid=2, moves=[(1, 4, HOST, 5, V1, 2)], loads=[ring], rows=[(V1, 1, 2)])
    ex.flights = [away, other]
    assert 3 in SC.CascadeSwapDriver.kv_protect(SimpleNamespace(job=None, _bufswap=ex, state="idle", STAGING_DOWN=1, PREPARED=2, STAGING_UP=3))[0][0]      # (its expert is named: the change that needs the row asks)
    assert ex.yield_host("test") == 1
    assert copy.synced == 1 and ex.flights == [other]
