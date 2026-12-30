# SPDX-License-Identifier: Apache-2.0
"""formhp-mapup-fast-1107 (CPU only): the map-up's driver-room check once per change + the FORMHP-MAPUP-DRIVER instrument.

230v7d (boot_..._1107_164333.D.log, 438 map-ups of TP0): map_thread_ms p50 186 / p90 433 / max 1072; per map-up 192 allocations, p50 2364 new 2-MiB handles; the
saver's clocks: SetAccess 64 %, cuMemCreate 13 %, cuMemMap 1 %, and ``room_ms`` (``tms_alloc_info`` + ``cudaMemGetInfo`` before EACH of the 192 set_spans calls) 10 %.
The handle lattice stays (a cuMemMap offset must be 0 and cuMemUnmap takes a whole mapping: a handle over several cells cannot give back one cell).

Pinned:
  (1) ``ArenaRows.apply_plans`` asks the driver-room rule ONCE (the sum of the bytes the change adds) and the ``set_spans`` calls inside skip their own check;
  (2) without growth (a shrink) / a spans object without the batch / a failing sum: the per-call checks as before; the flag never leaks (exception, nesting, other thread);
  (3) the rule itself is unchanged: a shortfall trims torch's cache (once for the batch), enough room does not;
  (4) the set_rows line names ``mapup_drv`` (new / kept / calls per class / us per handle) and kept = ranges - created;
  (5) a committed map-up lands in MAPUP_SAMPLES and FEATURE-EFFECT ``mapup_driver`` books it (p50/p90/max by the record, calls per map-up, shares).
"""
from __future__ import annotations

import os
import sys
import threading
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_roomprice_1103 as rp  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt.pdflip import d_seat_vram as V  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MIB = 1 << 20


class CountingSpans(V.TmsSpans):
    """The REAL ``TmsSpans.set_spans`` / room logic over a fake driver: the native call is a Python stub, ``_make_room`` is counted."""

    def __init__(self, free_mib=10_000):
        self.coalesce = None
        self._stats = None
        self._info = object()
        self.calls = []

        self.fail = {}          # ptr -> number of refusals still to give (a driver that says no: cuMemCreate OOM)
        self.on_call = None     # a consumer that grows beside the map-up: called with the call index before each native call

        def native(ptr, n, lo, hi, now):
            self.calls.append((int(ptr.value), int(n.value), threading.current_thread().name))
            if self.on_call is not None:
                self.on_call(len(self.calls))
            if self.fail.get(int(ptr.value), 0) > 0:
                self.fail[int(ptr.value)] -= 1
                return 2
            return 0

        self._set = native
        self.free = free_mib * MIB
        self.checks = []        # (ptr) of every per-call _make_room that ran
        self.free_reads = 0
        self.trims = 0
        self.trim_at = []

    def info(self, ptr):
        return V.AllocInfo(1 << 30, 0, 0, True)

    def _make_room(self, ptr, spans):
        self.checks.append(int(ptr))
        return super()._make_room(ptr, spans)

    def _driver_free(self):
        self.free_reads += 1
        return self.free

    def _trim_cache(self):
        self.trims += 1
        self.free += 5000 * MIB
        time.sleep(0.002)       # a trim takes time (empty_cache + a device sync)
        self.trim_at.append(len(self.calls))

    def _release_kept_pass_pool(self, grow):
        return 0


def _arena_with(spans, seed=3):
    ar = rp._arena(L=6, seed=seed)
    ar.spans = spans
    return ar


def test_map_up_checks_the_room_once_and_the_calls_inside_skip_theirs():
    sp = CountingSpans()
    ar = _arena_with(sp)
    low = max(ke.MIN_HOST_SLOTS, ar.slots_boot - 12)
    ar.rows_on = ar.slots_boot
    assert ar.apply_plans(low) == 0          # down: no growth -> the per-call path (no batch)
    ar.commit_rows(low)
    sp.checks.clear()
    sp.calls.clear()
    sp.free_reads = 0
    batches0 = getattr(sp, "roomcheck_batches", 0)
    assert ar.apply_plans(ar.slots_boot) == 0    # up: growth -> ONE batch check
    assert getattr(sp, "roomcheck_batches", 0) == batches0 + 1
    assert sp.checks == [], "a set_spans inside the batch ran its own check"
    # enough room: one driver-free read for the whole change + one re-read per 16 calls (review F1), no tms_alloc_info per call
    assert sp.free_reads == 1 + len(sp.calls) // 16, (sp.free_reads, len(sp.calls))
    assert len(sp.calls) > 6


def test_shrink_and_a_spans_without_the_batch_keep_the_per_call_checks():
    sp = CountingSpans()
    ar = _arena_with(sp)
    low = max(ke.MIN_HOST_SLOTS, ar.slots_boot - 12)
    ar.rows_on = ar.slots_boot
    ar.apply_plans(low)                       # takes rows away: grow <= 0
    assert getattr(sp, "roomcheck_batches", 0) == 0
    assert len(sp.checks) == len(sp.calls) > 6   # one per-call check per allocation, as before

    class Plain:                               # a test double with no roomcheck_batch
        available = True

        def __init__(self):
            self.calls = []

        def set_spans(self, ptr, spans, now):
            self.calls.append(ptr)
            return 0

        def info(self, ptr):
            return None

    ar2 = _arena_with(Plain())
    ar2.rows_on = low
    assert ar2.apply_plans(ar2.slots_boot) == 0 and len(ar2.spans.calls) > 6


def test_the_rule_is_unchanged_a_shortfall_trims_once_for_the_batch():
    sp = CountingSpans(free_mib=200)           # far below the grow + the near-OOM room
    ar = _arena_with(sp)
    low = max(ke.MIN_HOST_SLOTS, ar.slots_boot - 12)
    ar.rows_on = low
    assert ar.apply_plans(ar.slots_boot) == 0
    assert sp.trims == 1, sp.trims             # once, before the first allocation (the per-call form could trim again mid-walk)
    assert sp.checks == []
    sp2 = CountingSpans(free_mib=1_000_000)    # plenty: no trim
    ar2 = _arena_with(sp2)
    ar2.rows_on = low
    ar2.apply_plans(ar2.slots_boot)
    assert sp2.trims == 0


def test_the_batch_flag_never_leaks():
    sp = CountingSpans()
    with pytest.raises(RuntimeError):
        with sp.roomcheck_batch(1 * MIB):
            assert V._ROOM_TLS.batched is True
            with sp.roomcheck_batch(1 * MIB):
                assert V._ROOM_TLS.batched is True
            assert V._ROOM_TLS.batched is True    # nesting restores the outer state
            raise RuntimeError("boom")
    assert V._ROOM_TLS.batched is False
    seen = []
    with sp.roomcheck_batch(1 * MIB):
        t = threading.Thread(target=lambda: seen.append(getattr(V._ROOM_TLS, "batched", False)))
        t.start()
        t.join()
    assert seen == [False], "the flag is this thread's only"


def test_set_rows_line_names_the_mapup_driver_part_and_kept_is_ranges_minus_created():
    ar = rp._arena(L=2, seed=1)
    n = {"c": 0}

    def sub():
        n["c"] += 1
        return {"calls": 10.0 * n["c"], "going": 0.0, "unmap_calls": 0.0, "releases": 0.0, "created": 40.0 * n["c"],
                "access_calls": 7.0 * n["c"], "fallbacks": 0.0, "coalesce": 1.0, "unmap_ms": 0.0, "release_ms": 0.0,
                "create_ms": 0.6 * n["c"], "map_ms": 0.05 * n["c"], "access_ms": 2.6 * n["c"], "total_ms": 3.4 * n["c"]}

    ar.spans.sub_stats = sub
    ar.rows_on = ar.rows_on - 8
    assert ar.set_rows(ar.rows_on + 8) == 0
    st = ar.last_stats
    assert st["ranges"] > 0
    ex = type("X", (), {})()
    ex.arena = ar
    txt = ke.HostKvElastic._set_rows_text(ex)
    new = 40
    assert f"mapup_drv=new:{new},kept:{max(0, st['ranges'] - new)},reused_pool:0,create_calls:{new},map_calls:{new},access_calls:7," in txt, txt
    assert "create_us:15.0" in txt and "access_us:65.0" in txt, txt


def test_a_committed_map_up_is_sampled_and_the_effect_books_it():
    from flliper.srt import feature_effect as fe
    from flliper.srt import formhp_side_elastic as se

    ke.MAPUP_SAMPLES.clear()
    ke.MAPUP_SAMPLES_TOTAL[0] = 0
    se._reset_for_tests()
    fe._FEATURES.pop("mapup_driver", None)
    stt = {"calls": 192, "handles": 2364, "spans_ms": 181.0, "room_ms": 15.0, "ranges": 5000,
           "drv": {"created": 2364.0, "access_calls": 192.0, "releases": 0.0, "create_ms": 30.0, "map_ms": 3.0, "access_ms": 119.0, "total_ms": 153.0}}
    ke._record_mapup_sample(186.0, 160.0, stt)
    ke._record_mapup_sample(433.0, 361.0, stt)
    assert len(ke.MAPUP_SAMPLES) == 2 and ke.MAPUP_SAMPLES[0]["kept"] == 5000 - 2364 and ke.MAPUP_SAMPLES[0]["release_calls"] == 0
    se.mapup_driver_effect()
    f = fe._FEATURES["mapup_driver"]
    assert f.counters["n"] == 2 and abs(f.counters["map_ms_sum"] - 619.0) < 1e-6
    assert f.counters["access_calls"] == 384 and f.counters["new"] == 2 * 2364
    verdict, why, extra = f.verdict_fn(f, 60.0)
    assert verdict == "IMPL_GAP" and "target <= 20" in why
    assert "calls_per_mapup=create:2364,map:2364,access:192,release:0" in extra and "handles_reused_pool=0" in extra, extra
    se.mapup_driver_effect()                    # nothing new: books nothing again
    assert f.counters["n"] == 2
    ke._record_mapup_sample(10.0, 9.0, stt)
    se.mapup_driver_effect()
    assert f.counters["n"] == 3
    assert not os.environ.get("FLLIPER_FORMHP_MAPUP_DRIVER_OFF")  # no switch: the instrument is on from the factory


def test_a_consumer_that_grows_mid_batch_is_caught_by_the_16th_call_recheck():
    """Review F1 (ii): the map thread runs beside the rounds -- the pool grows while the batch maps. Free falls 50 MiB per call; the one check at
    the start saw plenty, the re-read at the 16th call sees the shortfall and trims (once, there), as the per-call check would have."""
    sp = CountingSpans(free_mib=V.DRIVER_ROOM_MIB + 100)
    sp.on_call = lambda i: setattr(sp, "free", sp.free - 50 * MIB)
    ar = _arena_with(sp)
    ar.rows_on = max(ke.MIN_HOST_SLOTS, ar.slots_boot - 12)
    assert ar.apply_plans(ar.slots_boot) == 0
    assert len(sp.calls) >= 17
    assert sp.trims >= 1 and sp.trim_at[0] == 15, (sp.trims, sp.trim_at)   # the 16th call's re-read ran before its native call (15 done)
    assert sp.checks == [], "no per-call tms_alloc_info check inside the batch"


def test_a_refused_call_inside_the_batch_runs_its_own_check_and_is_repeated_once():
    """Review F1 (i): cuMemCreate refused (the pool grew since the one check): the per-call rule for THIS allocation (+ trim), then the call again."""
    sp = CountingSpans(free_mib=V.DRIVER_ROOM_MIB + 1)   # the per-call check of that allocation finds a shortfall -> trim
    ar = _arena_with(sp)
    ar.rows_on = max(ke.MIN_HOST_SLOTS, ar.slots_boot - 12)
    # the 3rd native call of the change is refused once (armed from the stub's own call hook, before it reads ``fail``)
    sp.on_call = lambda i: sp.fail.__setitem__(sp.calls[-1][0], 1) if i == 3 else None
    batches = getattr(sp, "roomcheck_batches", 0)
    assert ar.apply_plans(ar.slots_boot) == 0
    assert sp.room_retries == 1
    assert len(sp.checks) == 1                              # the per-call rule ran once: for the refused allocation
    ptrs = [c[0] for c in sp.calls]
    assert ptrs.count(sp.checks[0]) == 2, "the refused call was repeated exactly once"
    assert getattr(sp, "roomcheck_batches", 0) == batches + 1


def test_the_batch_check_time_is_in_room_ms():
    """Review F2: ``room0`` is read before the batch's own check -- a trim there is in ``room_ms`` (last_stats) and the MAPUP sample."""
    sp = CountingSpans(free_mib=10)                          # shortfall at the one check -> trim (2 ms)
    ar = _arena_with(sp)
    ar.rows_on = max(ke.MIN_HOST_SLOTS, ar.slots_boot - 12)
    assert ar.apply_plans(ar.slots_boot) == 0
    ar.commit_rows(ar.slots_boot)
    assert sp.trims == 1
    assert ar.last_stats["room_ms"] >= 2.0, ar.last_stats["room_ms"]


def _bench_module():
    import importlib.util

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "devtools", "vmm_cost_bench.py")
    spec = importlib.util.spec_from_file_location("_vmm_cost_bench_t", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)   # no CUDA at import: libcuda is loaded only after the window guard
    return mod


def test_vmm_cost_bench_touches_no_cuda_before_the_window_guard_and_the_guard_refuses(monkeypatch):
    """Review F3 (never executes the bench's main, no GPU): import loads no libcuda; the guard exits 2 unless the window is running, one card
    is visible in NVML order and that card is in the window; the CUmemAllocationProp layout is 32 bytes (allocFlags 1+1+2+4)."""
    import ctypes
    import io
    import json as _json
    import urllib.request

    b = _bench_module()
    assert b.cu is None and ctypes.sizeof(b.Prop) == 32

    def booking(state, cards):
        class R(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout=5: R(_json.dumps({"state": state, "cards": cards}).encode()))

    def guard(cvd, order="PCI_BUS_ID"):
        for k, v in (("CUDA_VISIBLE_DEVICES", cvd), ("CUDA_DEVICE_ORDER", order)):
            if v is None:
                monkeypatch.delenv(k, raising=False)
            else:
                monkeypatch.setenv(k, v)
        return b.window_guard("w1")

    booking("running", [0, 1])
    assert guard("1") == 1
    for bad in (None, "", "0,1", "GPU-abc"):
        with pytest.raises(SystemExit) as e:
            guard(bad)
        assert e.value.code == 2, bad
    with pytest.raises(SystemExit):
        guard("1", order="FASTEST_FIRST")
    with pytest.raises(SystemExit):
        guard("2")                                  # not one of the window's cards
    booking("pending", [0, 1])
    with pytest.raises(SystemExit):
        guard("1")                                  # not running
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(OSError("down")))
    with pytest.raises(SystemExit):
        guard("1")                                  # unreadable booking = refused
