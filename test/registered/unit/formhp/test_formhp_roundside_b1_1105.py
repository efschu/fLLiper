# SPDX-License-Identifier: Apache-2.0
"""formhp-roundside-B1-1105 (CPU only): memory reads, cache trims and the grow/shrink pendulum off the round path.

The rule 05.11. (design rules §3c): the critical path holds only start round, take result, next round. 230cq: CACHE-TRIM 78x in
2 minutes on the scheduler thread (each empty_cache = cudaFree = device sync), segment snapshots 2-7 ms per decision, and a grow / shrink pendulum
every ~4 s with +-4458 MiB (boot_weg2_dkrnfnvfp4bbar1sw311050759_729175d9e7_1105_075934.D.log).

Pinned:
  (1) the round path reads the side sample (young, no VMM change since) less the allocator's reserved growth -- never more than the driver
      had then; stale / invalidated -> the direct read; a set_spans invalidates;
  (2) the trim leaves the round path: ``trim_general_cache`` only asks (no empty_cache on the caller), the side job trims only when still
      needed; switch off = the trim on the caller as before;
  (3) the round boundary (``boundary`` -> apply_fn) makes no device call -- a sync / empty_cache / mem_get_info there is red;
  (4) "job back in the path" mutants go red (the round path reading mem_get_info / running empty_cache while the side job runs);
  (5) HYSTERESIS: a prefill-done with a long request queued is priced against the queued gaps -- the 230cq pendulum holds; without a queued
      request / without enough queued samples / switch off the decision is the old one (bit-identical).
"""
from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_side_mem as sm  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MIB = 1 << 20


class FakeCuda:
    """torch.cuda as the side job / round path see it: counted calls, settable figures."""

    def __init__(self):
        self.free, self.total = 4000 * MIB, 32000 * MIB
        self.reserved, self.allocated = 20000 * MIB, 18000 * MIB
        self.calls = []
        self.forbid = False

    def _c(self, n):
        if self.forbid:
            raise AssertionError(f"device call {n} on the round boundary")
        self.calls.append(n)

    def mem_get_info(self):
        self._c("mem_get_info")
        return self.free, self.total

    def memory_reserved(self):
        return self.reserved

    def memory_allocated(self):
        return self.allocated

    def empty_cache(self):
        self._c("empty_cache")
        self.free += self.reserved - self.allocated
        self.reserved = self.allocated

    def synchronize(self):
        self._c("synchronize")

    def memory_snapshot(self, include_traces=True):
        self._c("memory_snapshot")
        return [{"device": 0, "total_size": 2 * MIB, "active_size": 0, "blocks": []}]

    def is_available(self):
        return True

    def current_device(self):
        return 0


@pytest.fixture
def fake(monkeypatch):
    sm._reset_for_tests()
    c = FakeCuda()
    t = types.SimpleNamespace(cuda=c)
    monkeypatch.setattr(sm, "_torch", lambda: t)
    monkeypatch.setattr(cf, "_segments_snapshot_direct", lambda: (c.memory_snapshot(), "fast"))
    yield t
    sm._reset_for_tests()


def _local(fake):
    w = sm.LocalSideWorker()
    w.register("mem", sm._mem_tick, sm._mem_apply, 0.0)
    w.register("trim", sm._trim_tick, sm._trim_apply, 0.0)
    sm._W.update({"w": w, "local": True})
    w.running = lambda: True
    # formhp-roundside-B3-1105: the mem job works on demand -- a reader read (and one segment list was asked for) just now
    import time as _time

    sm.LAST.want_t = _time.monotonic()
    sm.LAST.want_snap = True
    return w


# ---------------------------------------------------------------------------------------------------------------------------------------
# (1) reads
# ---------------------------------------------------------------------------------------------------------------------------------------
def test_round_path_reads_the_side_sample_less_the_reserved_growth(fake):
    w = _local(fake)
    w.step()
    w.apply_ready()
    c = fake.cuda
    c.calls.clear()
    assert sm.driver_free(fake) == (4000 * MIB, 32000 * MIB) and not c.calls          # the sample, no driver call
    c.reserved += 300 * MIB                                                           # torch took 300 MiB since the sample
    c.free -= 300 * MIB
    assert sm.driver_free(fake)[0] == 3700 * MIB and not c.calls                       # never above the truth
    sm.invalidate("set_spans")                                                        # a VMM change: the sample is void
    assert sm.driver_free(fake)[0] == c.free and c.calls == ["mem_get_info"]


def test_a_stale_sample_is_not_used(fake, monkeypatch):
    w = _local(fake)
    w.step()
    w.apply_ready()
    t = sm.LAST.sample
    sm.LAST.sample = (t[0] - 1.0,) + t[1:]
    fake.cuda.calls.clear()
    sm.driver_free(fake)
    assert fake.cuda.calls == ["mem_get_info"] and sm.LAST.stats["stale"] == 1


def test_segments_from_the_side_and_a_tighter_age_reads_directly(fake):
    w = _local(fake)
    w.step()
    w.apply_ready()
    fake.cuda.calls.clear()
    segs, how = cf._segments_snapshot()
    assert how == "side" and not fake.cuda.calls
    t = sm.LAST.sample
    sm.LAST.sample = t[:7] + (t[7] - 1.0,)
    segs, how = cf._segments_snapshot(max_age_s=0.5)
    assert how == "fast" and fake.cuda.calls == ["memory_snapshot"]


def test_set_spans_invalidates_the_sample():
    from flliper.srt.pdflip import d_seat_vram as dsv

    class Sym:
        @staticmethod
        def tms_set_spans(*a):
            return 0

        @staticmethod
        def tms_alloc_info(*a):
            return 1

    sp = dsv.TmsSpans(symbol=lambda n: getattr(Sym, n))
    ep = sm.LAST.epoch
    sp.set_spans(1 << 32, [(0, 2 * MIB)], now=True)
    assert sm.LAST.epoch == ep + 2   # formhp-sidemem-events-fix-1108: before the mapping AND once it is in (a read during it is void)


# ---------------------------------------------------------------------------------------------------------------------------------------
# (2) trims
# ---------------------------------------------------------------------------------------------------------------------------------------
def test_trim_is_asked_not_run_on_the_round_path_and_runs_on_the_side_when_needed(fake, monkeypatch):
    w = _local(fake)
    c = fake.cuda
    c.free = 500 * MIB                                                                # under the line
    c.calls.clear()
    free, cache = cf.trim_general_cache(fake, c.free, 2000 * MIB, 2000 * MIB, force=True, min_return_mib=256)
    assert (free, cache) == (500 * MIB, 2000 * MIB) and "empty_cache" not in c.calls   # nothing on the caller
    assert sm._TRIM_ASK[0] is not None
    w.step()                                                                          # the side thread trims
    assert "empty_cache" in c.calls and sm._TRIM_ASK[0] is None
    n0 = int(cf.CACHE_TRIM["n"])
    w.apply_ready()
    assert int(cf.CACHE_TRIM["n"]) == n0 + 1 and sm.LAST.stats["trims"] == 1


def test_a_trim_no_longer_needed_is_skipped(fake):
    w = _local(fake)
    c = fake.cuda
    c.free = 500 * MIB
    cf.trim_general_cache(fake, c.free, 2000 * MIB, 2000 * MIB, force=False)
    c.free = 9000 * MIB                                                               # the card freed itself meanwhile
    c.calls.clear()
    w.step()
    assert "empty_cache" not in c.calls and sm.LAST.stats["trim_skipped"] == 1


def test_trim_switch_off_trims_on_the_caller_as_before(fake, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SIDE_TRIM", "0")
    _local(fake)
    c = fake.cuda
    c.free = 500 * MIB
    monkeypatch.setattr(cf, "CACHE_TRIM", dict(cf.CACHE_TRIM, t=-1e9))
    cf.trim_general_cache(fake, c.free, 2000 * MIB, 2000 * MIB, force=True, min_return_mib=256)
    assert "empty_cache" in c.calls


def test_without_a_running_worker_the_caller_trims(fake, monkeypatch):
    c = fake.cuda
    c.free = 500 * MIB
    monkeypatch.setattr(cf, "CACHE_TRIM", dict(cf.CACHE_TRIM, t=-1e9))
    cf.trim_general_cache(fake, c.free, 2000 * MIB, 2000 * MIB, force=True, min_return_mib=256)
    assert "empty_cache" in c.calls


# ---------------------------------------------------------------------------------------------------------------------------------------
# (3) the boundary makes no device call; (4) job-back-in-the-path mutants
# ---------------------------------------------------------------------------------------------------------------------------------------
def test_the_round_boundary_makes_no_device_call(fake):
    w = _local(fake)
    fake.cuda.free = 500 * MIB
    cf.trim_general_cache(fake, fake.cuda.free, 2000 * MIB, 2000 * MIB, force=True, min_return_mib=256)
    w.step()                                                                          # side: reads + trim (may sync)
    w.step()                                                                          # a fresh sample after the trim's invalidation
    fake.cuda.forbid = True                                                           # from here on any device call raises
    sm.boundary()                                                                     # apply: O(us), no device call
    assert sm.LAST.sample is not None and sm.LAST.stats["trims"] == 1
    sm.driver_free(fake)                                                              # the round path's read: no device call either


def _round_path(fake):
    """What a CHUNK-FIT decision does with the side job running: a driver-free read and a trim request."""
    fake.cuda.calls.clear()
    sm.driver_free(fake)
    cf.trim_general_cache(fake, 500 * MIB, 2000 * MIB, 2000 * MIB, force=True, min_return_mib=256)
    assert not fake.cuda.calls, fake.cuda.calls


def test_mutant_read_back_in_the_path_goes_red(fake, monkeypatch):
    w = _local(fake)
    w.step()
    w.apply_ready()
    _round_path(fake)                                                                 # green
    monkeypatch.setattr(sm, "mem_on", lambda: False)                                  # mutant: the read back on the round path
    with pytest.raises(AssertionError):
        _round_path(fake)


def test_mutant_trim_back_in_the_path_goes_red(fake, monkeypatch):
    w = _local(fake)
    w.step()
    w.apply_ready()
    monkeypatch.setattr(cf, "CACHE_TRIM", dict(cf.CACHE_TRIM, t=-1e9))
    monkeypatch.setattr(sm, "request_trim", lambda *a, **k: False)                   # mutant: the trim back on the round path
    with pytest.raises(AssertionError):
        _round_path(fake)


def test_a_failing_side_job_stops_alone_and_the_round_path_reads_directly(fake):
    w = sm.LocalSideWorker()

    def boom(state):
        raise RuntimeError("side")

    w.register("mem", boom, sm._mem_apply, 0.0)
    sm._W.update({"w": w, "local": True})
    w.step()
    assert "mem" in w.errors
    fake.cuda.calls.clear()
    sm.driver_free(fake)
    assert fake.cuda.calls == ["mem_get_info"]


def test_install_names_the_jobs_on_line(fake, monkeypatch, caplog):
    monkeypatch.setattr(sm, "_a_worker", lambda: None)   # the local stand-in (part A's process-wide worker is not started by a test)
    started = []
    monkeypatch.setattr(sm.LocalSideWorker, "start", lambda self: started.append(1))
    with caplog.at_level("INFO"):
        w = sm.install(None)
    # 05.11.: with part A merged the jobs run on formhp_round_side.SideWorker; the stand-in only without it
    if isinstance(w, sm.LocalSideWorker):
        assert started, "the local stand-in must be started by install()"
    else:
        from flliper.srt import formhp_round_side as _rs
        assert isinstance(w, _rs.SideWorker)
    assert {"mem", "trim"} <= set(w.jobs)
    assert any("FORMHP-SIDE-MEM ON" in r.message for r in caplog.records)


def test_feature_effect_names_the_saved_round_ms(fake, monkeypatch):
    from flliper.srt import feature_effect as fe

    fe.reset_for_tests()
    t = {"now": 0.0}
    monkeypatch.setattr(fe, "_clock", lambda: t["now"])
    w = _local(fake)
    w.step()
    sm.boundary()
    for _ in range(50):
        sm.driver_free(fake)
    sm.boundary()
    t["now"] = 120.0
    lines = [ln for ln in fe.tick() if "name=side_mem" in ln]
    assert lines and "saved_round_ms=" in lines[0] and "reads_side=50" in lines[0], lines
    fe.reset_for_tests()


# ---------------------------------------------------------------------------------------------------------------------------------------
# (5) hysteresis
# ---------------------------------------------------------------------------------------------------------------------------------------
import test_formhp_handback_1027 as HB  # noqa: E402


def _measured(monkeypatch, f, gap_ms, gapq_ms=None, gapsq=0, relend_ms=668.0, cold=0.32):
    """230cq figures: one-shot re-lend 668 ms, decode cold share 0.32 (seed) -> break-even 2088 ms; mixed gap EMA 2469 ms."""
    monkeypatch.setattr(cf, "decode_cold_measured", lambda: True)
    monkeypatch.setattr(cf, "decode_cold_frac", lambda: cold)
    f.room_cost_ms = relend_ms
    f._s_gap_ms, f._s_gaps = gap_ms, 5
    f._s_gapq_ms, f._s_gapsq = gapq_ms, gapsq


def test_repro_230cq_queued_long_request_holds_the_room(monkeypatch):
    f, ex = HB._held(monkeypatch)
    _measured(monkeypatch, f, gap_ms=2469.0, gapq_ms=1000.0, gapsq=3)
    f.room(16384, 0, decode_live=True, long_queued=True)
    assert ex.transient == 2000 * MIB                                                 # held: no give-back, no re-lend 1 s later
    assert int(cf.ROOM_HOLD.get("queued_holds", 0)) >= 1


@pytest.mark.parametrize("case", ["not_queued", "few_queued_samples", "switch_off"])
def test_otherwise_the_old_decision(monkeypatch, case):
    f, ex = HB._held(monkeypatch)
    _measured(monkeypatch, f, gap_ms=2469.0, gapq_ms=1000.0, gapsq=1 if case == "few_queued_samples" else 3)
    if case == "switch_off":
        monkeypatch.setenv("FLLIPER_FORMHP_ROOM_HOLD_QUEUED_GAP", "0")
    f.room(16384, 0, decode_live=True, long_queued=case != "not_queued")
    assert ex.transient < 2000 * MIB                                                  # the mixed EMA 2469 >= 2088: given back, as before


def test_a_queued_gap_closes_into_its_own_ema(monkeypatch):
    f, ex = HB._held(monkeypatch)
    _measured(monkeypatch, f, gap_ms=1200.0, gapq_ms=None, gapsq=0)
    f.room(16384, 0, decode_live=True, long_queued=True)                              # held by the mixed EMA; the gap starts queued
    assert f._s_done_q is True
    f.clock = lambda: f._s_done_t + 0.9
    f._hold_note_need(f.clock())
    assert f._s_gapsq == 1 and f._s_gapq_ms == pytest.approx(900.0)
