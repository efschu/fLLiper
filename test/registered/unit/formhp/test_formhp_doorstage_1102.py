"""formhp-winfix-1102: the CPU tier's per-window FIXED cost (TIER-COST cpu 112-131 us) split by the poller's own trace. Pinned: the stage arithmetic
(prep / pub / turn from (seq, t_seen, t_tier0, t_tier1, t_done)), consecutive-seq-only turn, records since the last line only, a restarted epoch, the GRAPHCLOCK
fields, no trace = a named dash, and the default ring size."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import types

from flliper.srt import formhp_graphclock as gc
from flliper.srt.environ import envs


def _recs(n, prep=3_000, tier=40_000, pub=2_000, turn=250_000, start=1):
    out, t = [], 1_000_000
    for k in range(n):
        seen = t
        t0, t1 = seen + prep, seen + prep + tier
        done = t1 + pub
        out.append((start + k, seen, t0, t1, done))
        t = done + turn
    return out


def test_the_stages_are_the_poller_intervals_in_microseconds():
    n, last, prep, pub, turn = gc.door_stage_summary(_recs(100))
    assert n == 100 and last == 100
    assert prep == (3.0, 3.0) and pub == (2.0, 2.0) and turn == (250.0, 250.0)


def test_turn_counts_consecutive_seqs_only_and_a_gap_does_not_pollute_it():
    r = _recs(10)
    r = r[:5] + [(s + 3, a, b, c, d) for s, a, b, c, d in r[5:]]      # seqs 1..5, 9..13: one skipped stretch
    n, last, prep, pub, turn = gc.door_stage_summary(r)
    assert n == 10 and turn == (250.0, 250.0)
    assert gc.door_stage_summary(_recs(1))[4] is None                  # one record has no successor


def test_only_the_records_since_the_last_line_count_and_a_restarted_epoch_starts_over():
    r = _recs(50)
    n, last, *_ = gc.door_stage_summary(r, after_seq=30)
    assert n == 20 and last == 50
    n2, last2, *_ = gc.door_stage_summary(_recs(8), after_seq=500)      # the epoch restarted: seqs begin at 1 again
    assert n2 == 8 and last2 == 8
    assert gc.door_stage_summary([], 7) == (0, 7, None, None, None)


def test_the_graphclock_line_carries_the_stage_fields_and_a_dash_without_a_trace():
    clk = types.SimpleNamespace(door_stats=types.SimpleNamespace(trace=lambda: _recs(64, prep=4_000, turn=300_000)), _door_trace_seq=0)
    s = gc.FormhpGraphClock._door_stage_part(clk)
    assert s == "door_stage_n=64 door_prep_us=4.0/4.0 door_pub_us=2.0/2.0 door_turn_us=300.0/300.0", s
    assert clk._door_trace_seq == 64
    assert gc.FormhpGraphClock._door_stage_part(clk).startswith("door_stage_n=0 ")       # nothing new since the last line
    nope = types.SimpleNamespace(door_stats=lambda: None, _door_trace_seq=0)
    assert gc.FormhpGraphClock._door_stage_part(nope) == "door_stage=-"
    boom = types.SimpleNamespace(door_stats=types.SimpleNamespace(trace=lambda: (_ for _ in ()).throw(RuntimeError("ring off"))), _door_trace_seq=0)
    assert gc.FormhpGraphClock._door_stage_part(boom) == "door_stage=-"


def test_the_poller_trace_ring_is_on_by_default():
    assert int(envs.FLLIPER_FORMHP_DOOR_POLLER_TRACE_CAP.get()) == 4096


def test_the_steal_counters_reach_the_graphclock_reader_and_line():
    st = {"runs": 10, "run_ns": 1, "run_ns_max": 2, "prep_ns": 50_000, "chunks_caller": 3, "chunks_workers": 4, "wait_ns": 5, "protocol_errors": 0,
          "rt_visits": 11, "rt_refused_errno": 0, "rt_duty_skips": 7, "rt_switches": 9}
    tier = types.SimpleNamespace(steal_stats=lambda: st)
    runtime = types.SimpleNamespace(status=lambda i: types.SimpleNamespace(served=5), status_ex=lambda i: types.SimpleNamespace(tier_ns_sum=1, tier_ns_max=2, gaps_gt_1ms=3),
                                    tiers=[types.SimpleNamespace(tier=tier)], poller_trace_array=lambda i, n, buf: (None, buf))
    rd = gc.door_stats_reader(runtime, 0)
    got = rd()
    assert len(got) == 14 and got[11:] == (50_000, 7, 9) and got[10] == 11
    assert rd.trace() is None                                               # ring off: the line says so


def test_the_array_reader_takes_less_than_the_ring_reuses_its_buffer_and_the_vectorised_summary_is_fast(monkeypatch):
    import ctypes
    import time

    import numpy as np

    from flliper.srt.layers.moe import formhp_door_runtime as R

    taken = []

    class _Lib:
        def formhp_pool_poller(self, pool, i):
            return 1

        def formhp_poller_trace_read(self, p, buf, take):
            taken.append((id(buf), take))
            arr = np.frombuffer(buf, dtype=np.uint64, count=take * 5).reshape(take, 5)
            arr[:] = np.asarray(_recs(take), dtype=np.uint64)
            return take

    monkeypatch.setattr(R, "poller_lib", lambda: _Lib())
    me = types.SimpleNamespace(_pool=object(), cfg=types.SimpleNamespace(poller_trace_cap=4096), TRACE_TORN_MARGIN=64)
    a1, buf = R.DoorRuntime.poller_trace_array(me, 0, 1 << 20, None)
    a2, buf2 = R.DoorRuntime.poller_trace_array(me, 0, 1 << 20, buf)
    assert a1.shape == (4096 - 64, 5) and a1.dtype == np.uint64 and buf2 is buf        # never the full ring, one buffer for ever
    assert [t for _i, t in taken] == [4032, 4032] and taken[0][0] == taken[1][0]
    me.cfg.poller_trace_cap = 0
    assert R.DoorRuntime.poller_trace_array(me, 0, 1 << 20, buf)[0] is None            # ring off
    n, last, prep, pub, turn = gc.door_stage_summary(a2)
    assert n == 4032 and prep == (3.0, 3.0) and turn == (250.0, 250.0)
    best = 1e9
    for _ in range(20):
        t0 = time.perf_counter()
        gc.door_stage_summary(a2)
        best = min(best, (time.perf_counter() - t0) * 1e3)
    assert best < 0.6, best                                                            # the order of magnitude: 0.1-0.3 ms, not the 3-6 ms of 4096 tuples
    # a torn / wrapped read (records out of order) is put back in order, never summed wrongly
    shuf = np.asarray(_recs(100), dtype=np.uint64)[::-1].copy()
    assert gc.door_stage_summary(shuf)[4] == (250.0, 250.0)
