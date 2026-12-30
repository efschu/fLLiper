"""formhp-zerofence-1111: a seat pair's queued zero kernels run BEFORE its pages are unmapped.

Boot int12b (3ac2578315) died with Xid 13 (Graphics SM Warp Exception, MMU Fault) on the 5090. GPU core: faulting kernel
``vectorized_elementwise_kernel<FillFunctor<unsigned char>>`` grid (3072,1,1) x (128,1,1) = 6 MiB at 0xe78000000 (the first range of the hot
zone; 216 MiB per pair / 36 layers = 6 MiB per range). Just before: ``FORMHP-SEATS MAP FAILED pairs=[0]: cuMemCreate(host NUMA 24 MiB) ...
OUT_OF_MEMORY`` -- the TRACK zone of the pair failed after the HOT zone was mapped and its zero kernels queued on the map stream
(``StateCacheOps.map_pair``); the except branch unmapped the hot zone at once. ``cuMemUnmap`` is not stream-ordered, the GPU was busy, the fills ran
on unmapped pages. Pinned here: the except branch fences the stream first (nothing is unmapped when the fence fails), a failed job waits for its
stream before it is reported, the capture window's unwind does the same. Mutants: no fence -> unmap with a fill queued.
formhp-sitze2-1111: the pair now maps the host (track) side FIRST, so the incident's order cannot occur; the fence rule is pinned for the remaining
order (hot fails after the track was zeroed).
"""
from __future__ import annotations

import logging
import types

import pytest

from flliper.srt import formhp_seats as FS
from flliper.srt import formhp_statecache as S
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Device:
    """The map stream as a queue: a zero kernel is QUEUED by ``zero``, RUN by the fence; an unmap with a queued kernel is the Xid."""

    def __init__(self):
        self.queue = []
        self.faults = []
        self.log = []

    def zero(self, ptr, nbytes):
        self.queue.append((ptr, nbytes))
        self.log.append("zero_queued")

    def fence(self):
        self.log.append("fence")
        self.queue.clear()
        return True

    def unmap(self, name, pair):
        if self.queue:
            self.faults.append((name, pair, list(self.queue)))   # the fill would run on unmapped pages
        self.log.append(f"unmap_{name}")
        return 6 << 20


def _ops(monkeypatch, dev, track_fails=False, hot_fails=True, fence_ok=True):
    """formhp-sitze2-1111 order: the track (host NUMA) zone maps FIRST, the hot zone second. Defaults model the remaining failure order
    (track in, hot fails); ``track_fails`` models the host-side OOM that now hits before anything is mapped or queued."""
    def zone_map(name, pair, driver=None, zero=None):
        if name == "track" and track_fails:
            raise S.StateCacheError("FORMHP-STATECACHE: cuMemCreate(host NUMA 24 MiB) failed: CUresult 2 CUDA_ERROR_OUT_OF_MEMORY")
        if name == "hot" and hot_fails:
            raise S.StateCacheError("FORMHP-STATECACHE: cuMemCreate(hot 216 MiB) failed: CUresult 2 CUDA_ERROR_OUT_OF_MEMORY")
        zero(0xE78000000, 6 << 20)
        dev.log.append(f"map_{name}")
        return 216 << 20

    monkeypatch.setattr(S, "zone_map", zone_map)
    monkeypatch.setattr(S, "zone_unmap", lambda name, pair, driver=None: dev.unmap(name, pair))
    monkeypatch.setattr(FS, "_fence_zero_stream", (lambda: dev.fence()) if fence_ok else (lambda: False))
    return FS.StateCacheOps(zp=None, driver=None, zero=dev.zero)


def test_the_hot_pair_is_unmapped_only_after_its_zero_kernels_ran(monkeypatch):
    dev = _Device()
    ops = _ops(monkeypatch, dev)                                     # track mapped and zeroed first, hot fails after it
    with pytest.raises(S.StateCacheError, match="OUT_OF_MEMORY"):
        ops.map_pair(0)
    assert dev.faults == []                                          # no fill was queued when the pages went
    assert dev.log == ["zero_queued", "map_track", "fence", "unmap_track"]


def test_a_failed_fence_leaves_the_pages_mapped(monkeypatch):
    dev = _Device()
    ops = _ops(monkeypatch, dev, fence_ok=False)
    with pytest.raises(S.StateCacheError):
        ops.map_pair(0)
    assert "unmap_track" not in dev.log and dev.faults == []         # a sticky error: never unmap under queued kernels


def test_a_successful_pair_is_not_fenced_here(monkeypatch):
    dev = _Device()
    ops = _ops(monkeypatch, dev, hot_fails=False)
    assert ops.map_pair(0) == 432 << 20
    assert "fence" not in dev.log and not any(e.startswith("unmap") for e in dev.log)   # the job's own end (_record_end) fences the success path


def test_a_host_side_failure_costs_no_vram_and_needs_no_fence(monkeypatch):
    dev = _Device()
    # hot_fails=False so a hot-first regression would visibly log the hot side here
    ops = _ops(monkeypatch, dev, track_fails=True, hot_fails=False)  # host NUMA OOM on the zone that maps first
    with pytest.raises(S.StateCacheError, match="OUT_OF_MEMORY"):
        ops.map_pair(0)
    assert "zero_queued" not in dev.log and "map_hot" not in dev.log
    assert "fence" not in dev.log and not any(e.startswith("unmap") for e in dev.log)   # host side first: a host failure costs no VRAM and needs no fence


# ------------------------------------------------------------------------------------------ the fence itself
def test_the_fence_syncs_the_current_stream_and_names_a_failure(monkeypatch, caplog):
    calls = []

    class _Stream:
        def __init__(self, fail=False):
            self.fail = fail

        def synchronize(self):
            calls.append("sync")
            if self.fail:
                raise RuntimeError("CUDA error: an illegal memory access was encountered")

    monkeypatch.setattr(FS, "_cuda", lambda: types.SimpleNamespace(current_stream=lambda: _Stream()))
    assert FS._fence_zero_stream() is True and calls == ["sync"]
    caplog.set_level(logging.ERROR, logger=FS.logger.name)
    monkeypatch.setattr(FS, "_cuda", lambda: types.SimpleNamespace(current_stream=lambda: _Stream(fail=True)))
    assert FS._fence_zero_stream() is False
    assert any("ZERO-FENCE" in r.getMessage() for r in caplog.records)
    monkeypatch.setattr(FS, "_cuda", lambda: None)                   # no CUDA context: nothing queued
    assert FS._fence_zero_stream() is True


# ------------------------------------------------------------------------------------------ a failed job waits for its stream
class _FailingOps(FS.Ops):
    def map_pair(self, pair):
        raise RuntimeError("the second pair of the job failed")


def test_a_failed_map_job_waits_for_its_stream_before_it_is_reported(monkeypatch):
    mapper = FS.SeatMapper(_FailingOps())
    seen = []
    monkeypatch.setattr(mapper, "_record_end", lambda: seen.append(len(mapper.mb._q)))   # how many posted jobs the scheduler could see at that moment
    job = FS.Job("map", [0], 2)
    mapper._run(job)
    assert job.ok is False and isinstance(job.exc, RuntimeError)
    assert seen == [0]                                               # the queued fills ran BEFORE the failure was posted ...
    assert len(mapper.mb._q) == 1                                    # ... and it was posted afterwards


# ------------------------------------------------------------------------------------------ the capture window's unwind
def test_the_capture_window_unwind_fences_before_it_unmaps(monkeypatch):
    dev = _Device()
    z = {"zones": {"hot": {"mapped": [False, False]}}}
    monkeypatch.setattr(S, "zone_state", lambda: z)
    n = {"k": 0}

    def zone_map(name, pair, driver=None, zero=None):
        n["k"] += 1
        if n["k"] == 2:
            raise S.StateCacheError("cuMemCreate failed")
        zero(0xE78000000, 6 << 20)
        dev.log.append(f"map_{name}{pair}")
        return 6 << 20

    monkeypatch.setattr(S, "zone_map", zone_map)
    monkeypatch.setattr(S, "zone_unmap", lambda name, pair, driver=None: dev.unmap(name, pair))
    monkeypatch.setattr(FS, "_fence_zero_stream", lambda: dev.fence())
    monkeypatch.setattr(FS, "armed", lambda *a, **k: True)
    monkeypatch.setattr(FS, "_RT", None)
    monkeypatch.setattr(FS, "_ledger_seat_verify", lambda *a, **k: None)
    monkeypatch.setattr(FS, "_ledger_capture", lambda *a, **k: None)
    with pytest.raises(S.StateCacheError):
        with FS.capture_window(zero=dev.zero):
            pytest.fail("the capture body must not run")
    assert dev.faults == [] and dev.log[-2:] == ["fence", "unmap_hot"]
