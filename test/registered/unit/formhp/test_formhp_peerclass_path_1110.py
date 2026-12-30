# SPDX-License-Identifier: Apache-2.0
"""formhp-peertier-1110 step 3 (decision 10.11.): the DATA PATH of a partner<->partner exchange as a FLIP job the C++ plan triggers -- a 3080 -> V100 half = the PEER
RELAY, a V100 -> 3080 / V100 -> V100 half = the V100's UP slot + ``SwapMailbox.copy_slot`` into the destination seat's DOWN slot (``job.v2v``); the LAND of such a job
waits for the up staging that writes the slot. CPU only. (The planning itself: test_formhp_peerclass_1110.)"""

from __future__ import annotations

import os
import types

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.srt.layers.moe.expert_heat_migration import TIER_CPU, TIER_HOST, tier_class_table

T1, T2, T4, T5 = 1, 2, 4, 5
SEAT = {T1: 0, T2: 1, T4: 2, T5: 3}
TC4 = tier_class_table(4)
CAPS = {T1: 4, T2: 4, T4: 4, T5: 4}
L_, E_ = 3, 18

def _world():
    """per layer: host 0-3, 3080a 4-5, 3080b 6-7, v100a 8-9, v100b 10-11, CPU 12-17; every partner card has 2 free homes (CAPS 4). Heat: quiet baseline (host 40..,
    3080 20-17, v100a 10-9, v100b 6-5), then the INVERSIONS: layer 0 a hot v100a expert (100) and a hotter v100b one (200), layer 1 a hot second v100a expert (60),
    layer 2 a v100b expert (35) above everything on the 3080s (20): it needs two plans to reach a 3080 (v100b -> v100a -> 3080)."""
    tier_of = np.zeros((L_, E_), np.int64)
    slot_of = np.full((L_, E_), -1, np.int64)
    heat = np.zeros((L_, E_))
    for l in range(L_):
        for e in range(E_):
            if e < 4:
                tier_of[l, e], slot_of[l, e], heat[l, e] = TIER_HOST, e, 40 - e
            elif e < 6:
                tier_of[l, e], slot_of[l, e], heat[l, e] = T1, e - 4, 20 - (e - 4)
            elif e < 8:
                tier_of[l, e], slot_of[l, e], heat[l, e] = T2, e - 6, 18 - (e - 6)
            elif e < 10:
                tier_of[l, e], slot_of[l, e], heat[l, e] = T4, e - 8, 10 - (e - 8)
            elif e < 12:
                tier_of[l, e], slot_of[l, e], heat[l, e] = T5, e - 10, 6 - (e - 10)
            else:
                tier_of[l, e] = TIER_CPU
                heat[l, e] = 1.0
    heat[0, 8], heat[0, 10] = 100.0, 200.0
    heat[1, 9] = 60.0
    heat[2, 11] = 35.0
    return tier_of, slot_of, heat



def _spares_of(tier_of, slot_of):
    def spares(l, t):
        used = {int(slot_of[l, e]) for e in range(E_) if int(tier_of[l, e]) == int(t)}
        return [x for x in range(CAPS.get(int(t), 0)) if x not in used]

    return spares


def _marlin_ns(n_exp=4, seed=0):
    g = torch.Generator().manual_seed(seed)

    def r(*s_, dt=torch.int32):
        return torch.randint(0, 100, s_, generator=g).to(dt)

    return types.SimpleNamespace(w13=r(n_exp, 32, 128), w2=r(n_exp, 16, 256), s13=r(n_exp, 4, 512, dt=torch.uint8), s2=r(n_exp, 2, 512, dt=torch.uint8),
                                 gs13=r(n_exp, 1, dt=torch.bfloat16), gs2=r(n_exp, 1, dt=torch.bfloat16), gs13_f32=None, gs2_f32=None)


def _driver():
    d = object.__new__(sc.CascadeSwapDriver)
    t, s, h = _world()
    d.executor = types.SimpleNamespace(tables=types.SimpleNamespace(tier_of=t, slot_of=s, cpu_row=np.full(t.shape, -1, np.int64)), heat=h,
                                       cfg=types.SimpleNamespace(pinned={}, tier_class=tuple(TC4)), tuner=types.SimpleNamespace(tier_class={}), v100_hold={})
    d.settings = types.SimpleNamespace(ring_slots=2, idle_push=False, min_gap=1.0, min_usage=0.0, flip=True)
    d.seat_of_tier = dict(SEAT)
    d.external_seats = frozenset({2, 3})
    d.skips, d.jobs_done, d.v100_room = {}, 0, False
    d.room_lent, d.seats_off = {}, frozenset()
    d.state, d.job, d.disabled = d.IDLE, None, None
    d._flip_on = lambda: True
    d.mailbox = types.SimpleNamespace(slots=64, bar=None, vlanes={})
    d._spares = _spares_of(t, s)
    d._lent_tier_code = lambda: 99
    d.next_job, d.ticks, d._idle = 1, 0, False
    return d


def _jobof(moves, flip=True):
    job = sc._Job(1, [], {}, 0, 0, t_plan=0.0, tick_plan=0, urgent=True)
    job.ring = True
    job.flip = flip
    job.moves = list(moves)
    return job


def _buildable():
    d = _driver()
    d.holder = {}
    d._row_backed = lambda *a, **k: False
    return d


def test_a_3080_v100_exchange_builds_a_relay_half_and_a_v2v_half_and_no_host_leg():
    d = _buildable()
    # layer 0: the v100a's hot expert 8 (slot 0) goes to a free 3080b home 2, the 3080b's cold expert 7 (slot 1) to a free v100a home 2
    job = _jobof([(0, 8, T4, 0, T2, 2), (0, 7, T2, 1, T4, 2)])
    d._build_items(job)
    assert job.relay == {(0, 7): (1, 2)}                    # 3080b (seat 1) -> v100a (seat 2): the peer relay
    assert job.v2v == {(0, 8): (2, 1)}                      # v100a (seat 2) -> 3080b (seat 1): its UP slot + a host slot copy
    assert sorted((it[0], it[2], it[3]) for it in job.up) == [(1, 0, 7), (2, 0, 8)]
    assert sorted((it[0], it[2], it[3]) for it in job.down) == [(1, 0, 8), (2, 0, 7)]
    assert not job.local and not job.bup and not job.bdown


def test_a_v100_to_v100_exchange_is_two_v2v_halves():
    d = _buildable()
    job = _jobof([(0, 10, T5, 0, T4, 2), (0, 9, T4, 1, T5, 2)])
    d._build_items(job)
    assert job.v2v == {(0, 10): (3, 2), (0, 9): (2, 3)} and job.relay == {}


def test_without_a_flip_a_v100_half_has_no_data_path_and_a_3080_to_3080_move_never_has_one():
    d = _buildable()
    with pytest.raises(sc.FormhpControlError, match="no data path"):
        d._build_items(_jobof([(0, 8, T4, 0, T2, 1), (0, 7, T2, 1, T4, 0)], flip=False))     # a permutation of homes, but a pair job has no V100 -> 3080 way
    with pytest.raises(sc.FormhpControlError, match="no data path"):
        d._build_items(_jobof([(0, 4, T1, 0, T2, 2)]))


def test_copy_slot_moves_a_valid_v100_up_payload_into_a_3080_down_slot_header_last():
    blocks = {0: _marlin_ns(seed=3)}
    codec = sc.MarlinPayloadCodec.from_blocks(blocks)
    mb = sc.SwapMailbox(torch.zeros(sc.SwapMailbox.bytes_needed(codec, 3, 4), dtype=torch.uint8), codec, 3, n_seats=4)
    fields = sc.block_read(blocks[0], 2)
    mb.put(2, sc.UP, 1, 9, 0, 5, fields, (0.5, 0.25))
    n = mb.copy_slot(2, sc.UP, 1, 1, sc.DOWN, 2, job=9, layer=0, expert=5)          # seat 2 (a V100) -> seat 1 (a 3080)
    assert n == codec.nbytes
    got, exact = mb.get(1, sc.DOWN, 2, job=9, layer=0, expert=5)
    for f in sc.MARLIN_FIELDS:
        assert torch.equal(got[f].view(torch.uint8), fields[f].view(torch.uint8)), f
    assert exact[0] == 0.5 and exact[1] == 0.25
    with pytest.raises(Exception, match="no staged payload"):
        mb.copy_slot(2, sc.UP, 1, 1, sc.DOWN, 0, job=10, layer=0, expert=5)         # another job's slot: refused
    with pytest.raises(Exception, match="no staged payload"):
        mb.copy_slot(2, sc.UP, 0, 1, sc.DOWN, 0, job=9, layer=0, expert=5)          # an empty slot: refused


def test_the_stage_up_copies_every_v2v_slot_into_the_destination_down_slot_and_nothing_lands_on_the_host(monkeypatch):
    blocks = {0: _marlin_ns(seed=5)}
    codec = sc.MarlinPayloadCodec.from_blocks(blocks)
    mb = sc.SwapMailbox(torch.zeros(sc.SwapMailbox.bytes_needed(codec, 6, 4), dtype=torch.uint8), codec, 6, n_seats=4)
    f1, f2 = sc.block_read(blocks[0], 1), sc.block_read(blocks[0], 3)
    mb.put(2, sc.UP, 0, 7, 0, 8, f1, (1.0, 1.0))        # the v100a's expert 8 sits in its UP slot 0 (job 7)
    mb.put(3, sc.UP, 1, 7, 0, 10, f2, (1.0, 1.0))       # the v100b's expert 10 in its UP slot 1
    d = object.__new__(sc.CascadeSwapDriver)
    d.mailbox = mb
    d.store = types.SimpleNamespace(mover=types.SimpleNamespace(device=torch.device("cpu"), bytes_h2d=0, bytes_d2h=0), host=types.SimpleNamespace(blocks={0: object()}),
                                    cpu={})
    d.external_seats = frozenset({2, 3})

    class _Job:
        id = 7
        flip = True
        # (seat, k, layer, expert, src tier, src slot, dst tier, dst home): the V100 halves of two exchanges
        up = [(2, 0, 0, 8, T4, 0, T1, 2), (3, 1, 0, 10, T5, 0, T4, 2)]
        down = [(0, 3, 0, 8, T4, 0), (2, 5, 0, 10, T5, 0)]       # (seat, k, layer, expert, src tier, src slot): their DOWN halves at the destinations
        bup = []
        cup_direct = []
        dev_land = []
        staged = []
        xfer_bytes = 0
        stage_up_ms = 0.0
        path = {}
        relay = {}
        v2v = {(0, 8): (2, 0), (0, 10): (3, 2)}

    seen = {}

    def _run_lanes(lanes, job, link=None):
        seen.update({k: len(v) for k, v in lanes.items()})
        for v in lanes.values():
            for u in v:
                u()

    monkeypatch.setattr(d, "_run_lanes", _run_lanes, raising=False)
    monkeypatch.setattr(d, "_timed", lambda route, pairs, fn, job=None, link=None, step=None, link_gbs=None, link_gbps=None: (lambda: fn()), raising=False)
    monkeypatch.setattr(d, "_lane_share", lambda job, n: 1, raising=False)
    monkeypatch.setattr(d, "_stage_bytes", lambda mv, job: 0, raising=False)
    monkeypatch.setattr(d, "_batches", lambda xs: [xs], raising=False)
    job = _Job()
    d._stage_up(job)
    assert seen == {"seat2": 1, "seat3": 1}                 # one copy unit per source seat; no host run, no CPU run
    g1, _ = mb.get(0, sc.DOWN, 3, job=7, layer=0, expert=8)
    g2, _ = mb.get(2, sc.DOWN, 5, job=7, layer=0, expert=10)
    for f in sc.MARLIN_FIELDS:
        assert torch.equal(g1[f].view(torch.uint8), f1[f].view(torch.uint8)), f
        assert torch.equal(g2[f].view(torch.uint8), f2[f].view(torch.uint8)), f
    assert not job.staged


def test_the_early_land_waits_for_a_job_with_a_v2v_half_and_goes_early_without_one(monkeypatch):
    def run(v2v):
        d = object.__new__(sc.CascadeSwapDriver)
        sent = []
        d.job = types.SimpleNamespace(id=1, flip=True, prepared=False, v2v=v2v, bup=[], up=[], down=[])
        d.mailbox = types.SimpleNamespace(bar=None, vlanes={})
        d.external_seats = frozenset({2, 3})
        d.settings = types.SimpleNamespace(background=True)
        monkeypatch.setattr(d, "_send_land", lambda: sent.append(1), raising=False)
        monkeypatch.setattr(d, "_run_bg", lambda f: None, raising=False)
        d._start_stage_up()
        return sent

    assert run({(0, 8): (2, 1)}) == []                      # the LAND waits for the staging that writes its DOWN slot (the commit entry sends it)
    assert run({}) == [1]                                   # an ordinary flip job: LAND beside the up staging, as before



# ------------------------------------------------------------------------------------------------------------------------------- boot 58bd33b06 115324: the swap disabled by ONE job
def test_the_early_land_waits_for_a_v2v_job_also_when_the_pair_land_cells_of_its_external_seats_exist(monkeypatch):
    """the first form of the guard ``(flip and not v2v) or _pair_land_cells`` still sent the LAND: the DOWN halves of the external seats made ``_pair_land_cells`` non-empty
    (it does not look at ``flip``), the LAND gate read the seat's DOWN slot BEFORE ``v2v_copy`` wrote it -> zero globals -> ZeroGlobalsError -> DISABLED (job 1, seat3:0, (0, 365))"""
    d = object.__new__(sc.CascadeSwapDriver)
    sent = []
    job = types.SimpleNamespace(id=1, flip=True, prepared=False, v2v={(0, 8): (2, 3)}, bup=[], up=[], bdown=[],
                                down=[(3, 0, 0, 8, T4, 0)], moves=[(0, 8, T4, 0, T5, 2)])
    d.job = job
    d.mailbox = types.SimpleNamespace(bar=None, vlanes={})
    d.external_seats = frozenset({2, 3})
    d.settings = types.SimpleNamespace(background=True)
    assert sc.CascadeSwapDriver._pair_land_cells(d, job), "the premise: a DOWN half of an external seat gives LAND cells"
    monkeypatch.setattr(d, "_send_land", lambda: sent.append(1), raising=False)
    monkeypatch.setattr(d, "_run_bg", lambda f: None, raising=False)
    d._start_stage_up()
    assert sent == []
    job.v2v = {}
    d._start_stage_up()
    assert sent == [1]                                          # a job without a v2v half is landed beside the up staging, as before


def test_a_zero_global_row_in_the_idle_tick_drops_the_job_and_the_swap_goes_on(monkeypatch):
    import time

    d = object.__new__(sc.CascadeSwapDriver)
    d.disabled, d.state, d.job = None, "prepared", types.SimpleNamespace(id=1)
    d.executor = types.SimpleNamespace(tuner=None)
    d.settings = types.SimpleNamespace(seed_round_s=0.01)
    d._last_round_t = time.monotonic() - 100.0
    d.host = types.SimpleNamespace(next_layer=0, lanes=None)
    d.device = torch.device("cpu")
    d.idle_ticks = d.ticks = 0
    d._tick_ev = types.SimpleNamespace(set=lambda: None)
    d.skips = {}
    d._in_commit = False
    calls = []

    def boom():
        raise sc.ZeroGlobalsError("DOWN mailbox job 1 seat3:0: 2 mailbox row word(s) non-finite / zero -- not landed: layer=0 expert=365 gs13")

    d._advance = boom
    monkeypatch.setattr(sc.CascadeSwapDriver, "_down_source_check", lambda self, exc: calls.append("src"))
    monkeypatch.setattr(sc.CascadeSwapDriver, "_nonfinite_drop", lambda self, job, exc, diagnose=True: calls.append("drop") or True)
    monkeypatch.setattr(sc, "_HeldTimer", lambda *a, **k: __import__("contextlib").nullcontext())
    d._disable = lambda exc: calls.append("DISABLE")
    d.idle_tick(running=False, safe=False)
    assert calls == ["src", "drop"]                              # dropped by name, the cascade is not disabled
    # the consecutive limit (or a live-corrupt source) still disables, by name
    calls.clear()
    monkeypatch.setattr(sc.CascadeSwapDriver, "_nonfinite_drop", lambda self, job, exc, diagnose=True: calls.append("drop") or False)
    d.idle_tick(running=False, safe=False)
    assert calls == ["src", "drop", "DISABLE"]


# ------------------------------------------------------------------------------------------------------------------------------- review A3 + the ladder line
def test_a3_a_scale_finding_inside_a_commit_is_never_dropped_by_either_tick(monkeypatch):
    import inspect
    import time

    d = object.__new__(sc.CascadeSwapDriver)
    d.disabled, d.state, d.job = None, d.COMMITTING, types.SimpleNamespace(id=2)
    d.executor = types.SimpleNamespace(tuner=None)
    d.settings = types.SimpleNamespace(seed_round_s=0.01)
    d._last_round_t = time.monotonic() - 100.0
    d.host = types.SimpleNamespace(next_layer=0, lanes=None)
    d.device = torch.device("cpu")
    d.idle_ticks = d.ticks = 0
    d._tick_ev = types.SimpleNamespace(set=lambda: None)
    d.skips = {}
    d._in_commit = False
    calls = []
    d._advance = lambda: (_ for _ in ()).throw(sc.ZeroGlobalsError("x"))
    monkeypatch.setattr(sc.CascadeSwapDriver, "_down_source_check", lambda self, exc: calls.append("src"))
    monkeypatch.setattr(sc.CascadeSwapDriver, "_nonfinite_drop", lambda self, job, exc, diagnose=True: calls.append("drop") or True)
    monkeypatch.setattr(sc, "_HeldTimer", lambda *a, **k: __import__("contextlib").nullcontext())
    d._disable = lambda exc: calls.append("DISABLE")
    d.idle_tick(running=False, safe=False)
    assert calls == ["src", "DISABLE"]                       # COMMITTING: no drop (a torn commit has no way back), disabled by name
    # the busy tick has the same guard (its handler is inline in ``tick``)
    src = inspect.getsource(sc.CascadeSwapDriver.tick)
    # (int11 form: the guard is its own ``if`` and the drop an ``elif`` that also runs the downgate diagnosis AFTER the drop)
    assert "if job is None or self.state == self.COMMITTING or getattr(self, \"_in_commit\", False):" in src
    assert "elif CascadeSwapDriver._nonfinite_drop(self, job, exc, diagnose=False):" in src


def test_the_ladder_line_names_the_moves_it_has():
    txt = sc._ladder_text([(0, 1, 1, 0, 4, 2), (0, 2, 2, 1, 4, 3), (0, 3, 4, 0, 5, 1)])
    assert "peer1 -> peer3 x1, peer2 -> peer3 x1, peer3 -> peer4 x1" in txt          # the relay (3080 -> v100a) AND the shift (v100a -> v100b), not a fixed relay text
    assert "relay" not in txt
    assert sc._ladder_text([]).endswith(": - (makes the home for a lend victim)")


# ------------------------------------------------------------------------------------------------------------------------------- busy tick: the COMMITTING guard through a REAL tick() call
def _busy_tick_driver(monkeypatch, state, calls):
    """the minimal driver ``tick`` walks through: one boundary, ``_advance`` raises the scale finding, the handlers are counted"""
    import threading

    d = object.__new__(sc.CascadeSwapDriver)
    d.ticks, d.backlog, d.recorder, d.disabled = 0, 0, None, None
    d.state, d.job, d._in_commit = state, types.SimpleNamespace(id=1), False
    d._tick_ev = threading.Event()
    d.executor = types.SimpleNamespace(tuner=None)
    d.host = types.SimpleNamespace(next_layer=0)
    d.skips = {}
    d._oom_log_flush = lambda: None
    d._summary = lambda: None
    d._disable = lambda exc: calls.append("DISABLE")
    monkeypatch.setattr(sc.CascadeSwapDriver, "_down_source_check", lambda self, exc: calls.append("src"))
    monkeypatch.setattr(sc.CascadeSwapDriver, "_nonfinite_drop", lambda self, job, exc, diagnose=True: calls.append("drop") or True)

    def boom():
        raise sc.ZeroGlobalsError("DOWN mailbox job 1 seat3:0: 2 mailbox row word(s) non-finite / zero -- not landed: layer=0 expert=365 gs13")

    d._advance = boom
    return d


def test_the_busy_tick_drops_a_scale_finding_outside_a_commit(monkeypatch):
    """review A3 on the busy path, EXECUTED (not source-checked): PREPARED -- the source check runs, the drop releases the job, no DISABLE"""
    calls = []
    d = _busy_tick_driver(monkeypatch, sc.CascadeSwapDriver.PREPARED, calls)
    sc.CascadeSwapDriver.tick(d)
    assert calls == ["src", "drop"]                      # the guard let the drop through; the cascade stays on
    assert d.disabled is None


def test_the_busy_tick_disables_instead_of_dropping_inside_a_commit(monkeypatch):
    """review A3 in COMMITTING: the guard short-circuits BEFORE the drop -- a torn commit has no way back, disable by name"""
    calls = []
    d = _busy_tick_driver(monkeypatch, sc.CascadeSwapDriver.COMMITTING, calls)
    sc.CascadeSwapDriver.tick(d)
    assert calls == ["src", "DISABLE"]                   # _down_source_check first, then straight to disable; no drop
