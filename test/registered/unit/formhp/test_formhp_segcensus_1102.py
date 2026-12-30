"""FORMHP-SEGCENSUS (formhp-segcensus-1102): names the allocator segments behind a reserved step at a flat allocated (230t: +96/+98/+100 MiB steps on identical 640-row chunks).
Pinned: the creep-step test, the segment diff (new / gone, by stream, pools, active vs free), the line, the baseline-then-step flow, the throttle (10 s, 30 s after a slow snapshot),
rank 0 / chunk windows only, the switch, that an error never escapes, and the cost of the diff on a thousand segments."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import time

import pytest

from flliper.srt import formhp_segcensus as sc

MIB = 1 << 20


def seg(addr, mib, stream=1, active=0, pool=(0, 0)):
    return {"address": addr, "total_size": mib * MIB, "stream": stream, "active_size": active * MIB, "segment_pool_id": pool}


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    sc._ST.update(prev_a=None, prev_r=None, known=None, last_t=-1e18, slow=False, n=0, lines=0, off=None, main_stream=None)
    monkeypatch.delenv("FLLIPER_FORMHP_SEGCENSUS", raising=False)
    yield


def test_creep_step_is_reserved_up_at_flat_allocated():
    f = sc.creep_step
    assert f(39000 * MIB, 41000 * MIB, 39000 * MIB, 41098 * MIB, 40, 30)
    assert not f(39000 * MIB, 41000 * MIB, 39100 * MIB, 41098 * MIB, 40, 30)      # allocated moved: a real growth, not creep
    assert not f(39000 * MIB, 41000 * MIB, 39000 * MIB, 41020 * MIB, 40, 30)      # reserved moved less than the step
    assert not f(None, None, 1, 2, 40, 30)


def test_the_segment_diff_names_new_gone_streams_pools_and_use():
    old = [seg(0x1000, 100, stream=7), seg(0x2000, 20, stream=7), seg(0x3000, 64, stream=9)]
    summ0, known = sc.summarize(old, None, 7)
    assert summ0["baseline"] and summ0["n_new"] == 0 and known == {0x1000: 100 * MIB, 0x2000: 20 * MIB, 0x3000: 64 * MIB}
    cur = [seg(0x1000, 100, stream=7), seg(0x3000, 64, stream=9),            # 0x2000 left (empty_cache)
           seg(0x9000, 98, stream=9, active=10), seg(0xA000, 40, stream=7, active=40), seg(0xB000, 32, stream=7, pool=(1, 3))]
    summ, known2 = sc.summarize(cur, known, 7)
    assert summ["n_new"] == 3 and summ["bytes"] == 170 * MIB and summ["sizes"] == [98 * MIB, 40 * MIB, 32 * MIB]
    assert summ["by_stream"] == {"main": 72 * MIB, "0x9": 98 * MIB}
    assert summ["pools"] == {"default": 138 * MIB, "private": 32 * MIB}
    assert summ["active"] == 50 * MIB and summ["free"] == 120 * MIB
    assert summ["gone_n"] == 1 and summ["gone_bytes"] == 20 * MIB and summ["total"] == 5
    line = sc.format_line(98 * MIB, 0, summ, 3.9)
    assert line.startswith("FORMHP-SEGCENSUS step=+98 MiB alloc=+0 MiB new_segments=3 bytes=170 MiB by_stream={0x9:98,main:72}") and "gone=1/20 MiB" in line and "snap_ms=3.9" in line
    assert sc.summarize(cur, known2, 7)[0]["n_new"] == 0                          # nothing new since


def test_baseline_first_then_a_creep_step_prints_once_per_throttle_window():
    snaps = [[seg(1, 100)], [seg(1, 100), seg(2, 98, stream=5)], [seg(1, 100), seg(2, 98, stream=5), seg(3, 100, stream=5)]]
    it = iter(snaps)
    take = lambda: next(it)   # noqa: E731
    out = []
    log = lambda fmt, line: out.append(line)   # noqa: E731
    assert sc.note(39000 * MIB, 41000 * MIB, "chunk", 0, now=0.0, take=take, log=log) is None      # first window: the baseline snapshot, no line
    l1 = sc.note(39000 * MIB, 41098 * MIB, "chunk", 0, now=1.0, take=take, log=log)
    assert l1 and "new_segments=1" in l1 and "0x5:98" in l1 and out == [l1]
    assert sc.note(39000 * MIB, 41200 * MIB, "chunk", 0, now=5.0, take=take, log=log) is None     # throttled (10 s)
    l2 = sc.note(39000 * MIB, 41300 * MIB, "chunk", 0, now=12.0, take=take, log=log)
    assert l2 and "new_segments=1" in l2 and "step=+100 MiB" in l2                                  # step vs the previous window (41200 -> 41300)
    assert sc.note(39000 * MIB, 41300 * MIB, "chunk", 0, now=30.0, take=take, log=log) is None     # no step: no snapshot, no line


def test_only_rank0_chunk_windows_and_the_switch(monkeypatch):
    take = lambda: [seg(1, 10)]   # noqa: E731
    for args in (("round", 0), ("chunk", 1), ("chunk", "x")):
        assert sc.note(1 * MIB, 2 * MIB, args[0], args[1], now=0.0, take=take) is None
        assert sc._ST["known"] is None                                              # not even a baseline snapshot
    monkeypatch.setenv("FLLIPER_FORMHP_SEGCENSUS", "0")
    assert sc.note(1 * MIB, 2 * MIB, "chunk", 0, now=0.0, take=take) is None and sc._ST["known"] is None


def test_a_slow_snapshot_widens_the_throttle_and_errors_never_escape():
    t = {"ms": 0.0}

    def take():
        time.sleep(t["ms"] / 1e3)
        return [seg(1, 100)]
    log = lambda *a: None   # noqa: E731
    assert sc.note(1000 * MIB, 3000 * MIB, "chunk", 0, now=0.0, take=take, log=log) is None
    t["ms"] = 20.0
    assert sc.note(1000 * MIB, 3100 * MIB, "chunk", 0, now=11.0, take=take, log=log) is not None
    assert sc._ST["slow"] is True
    assert sc.note(1000 * MIB, 3200 * MIB, "chunk", 0, now=25.0, take=take, log=log) is None        # 14 s later: under the 30 s of a slow snapshot
    assert sc.note(1000 * MIB, 3300 * MIB, "chunk", 0, now=45.0, take=take, log=log) is not None

    def boom():
        raise RuntimeError("no allocator")
    sc._ST.update(known={1: 1}, last_t=-1e18, prev_a=1000 * MIB, prev_r=3000 * MIB)
    assert sc.note(1000 * MIB, 3100 * MIB, "chunk", 0, now=100.0, take=boom) is None                # swallowed


def test_the_diff_of_a_thousand_segments_is_cheap():
    segs = [seg(0x1000 * i, 20 + (i % 7), stream=i % 3) for i in range(1, 1201)]
    _s, known = sc.summarize(segs, None, 1)
    segs2 = segs + [seg(0xFFFFFF00, 98, stream=4)]
    best = 1e9
    for _ in range(20):
        t0 = time.perf_counter()
        sc.summarize(segs2, known, 1)
        best = min(best, (time.perf_counter() - t0) * 1e3)
    assert best < 2.0, best


def test_the_hook_is_wired_into_the_window_close():
    import inspect

    from flliper.srt.model_executor import vram_peak_window as vpw

    src = inspect.getsource(vpw._close)
    assert "formhp_segcensus.note(a, r, phase, rank)" in src


def test_v2_the_full_snapshot_never_runs_a_census_and_is_named_once(monkeypatch, caplog):
    import logging

    from flliper.srt import formhp_chunk_fit as cf

    calls = []
    monkeypatch.setattr(cf, "_segments_snapshot", lambda: (calls.append(1), ([seg(1, 10)], "full"))[1])
    monkeypatch.setattr(sc, "_has_fast_snapshot", lambda: True)
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_SNAPSHOT_FAST", "0")
    with caplog.at_level(logging.INFO):
        for k in range(3):
            assert sc.note(1000 * MIB, 3000 * MIB + k * 100 * MIB, "chunk", 0, now=float(k * 20)) is None
    assert calls == [] and sc._ST["off"] and "ROOM_SNAPSHOT_FAST=0" in sc._ST["off"]          # the switch is read BEFORE any snapshot
    assert sum(1 for r in caplog.records if "off for this process" in r.getMessage()) == 1      # said once
    # fast switch on but a torch without the keyword -> off as well, no snapshot taken
    sc._ST.update(off=None, known=None, prev_a=None, prev_r=None)
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_SNAPSHOT_FAST", "1")
    monkeypatch.setattr(sc, "_has_fast_snapshot", lambda: False)
    assert sc.note(1000 * MIB, 3000 * MIB, "chunk", 0, now=0.0) is None and calls == [] and "include_traces" in sc._ST["off"]
    # the snapshot helper answered "full" although fast was expected: off, not a census
    sc._ST.update(off=None, known=None)
    monkeypatch.setattr(sc, "_has_fast_snapshot", lambda: True)
    assert sc.note(1000 * MIB, 3000 * MIB, "chunk", 0, now=0.0) is None and calls == [1] and "full mode" in sc._ST["off"]


def test_v2_segments_of_other_devices_are_not_counted():
    d0 = dict(seg(0x1000, 100), device=0)
    d1 = dict(seg(0x2000, 64), device=1)
    summ, known = sc.summarize([d0, d1], None, None, device=0)
    assert known == {0x1000: 100 * MIB} and summ["total"] == 1
    new0 = dict(seg(0x3000, 98), device=0)
    new1 = dict(seg(0x4000, 98), device=1)
    summ, _k = sc.summarize([d0, d1, new0, new1], known, None, device=0)
    assert summ["n_new"] == 1 and summ["bytes"] == 98 * MIB
    assert sc.summarize([d0, d1], None, None)[0]["total"] == 2                                  # no device given: all (tests, CPU)


def test_v2_a_side_thread_names_its_stream_side_and_the_main_stream_is_remembered(monkeypatch):
    import threading
    import types

    import torch

    cur = {"s": 11}
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: types.SimpleNamespace(cuda_stream=cur["s"]))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    assert sc._streams() == (11, None, 0) and sc._ST["main_stream"] == 11                       # the main thread: remembered
    out = {}

    def side():
        cur["s"] = 22
        out["v"] = sc._streams()
    th = threading.Thread(target=side)
    th.start(); th.join()
    assert out["v"] == (11, 22, 0)                                                               # the side thread: main stays 11, its own is 'side'
    summ, _k = sc.summarize([seg(1, 10, stream=11), seg(2, 20, stream=22), seg(3, 30, stream=33)], {}, 11, 0, 22)
    assert summ["by_stream"] == {"main": 10 * MIB, "side": 20 * MIB, "0x21": 30 * MIB}
