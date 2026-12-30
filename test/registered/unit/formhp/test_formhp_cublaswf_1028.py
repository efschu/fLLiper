"""formhp-cublaswf-1028 -- the prefill wavefront's children make their cuBLAS handle before READY, and are kept.

Death formb137 (3 s after READY): ``CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate(handle)`` on a wavefront
child (formhp_pf_overlap._child_main). Wavefront.run spawned K fresh threads per chunk; a fresh thread is a fresh cublasCreate
(cuBLAS's default pool, 32 MiB raw cudaMalloc on the 5090) + torch's workspace (32 MiB cached) INSIDE the prefill, booked nowhere.
Here, on the CPU with the prewarm mocked: each child thread is warmed exactly once per stream, the children are the same threads
from chunk to chunk, the construction warms max_ranges() children on the forward stream, a failed warm is a named fallback
reason (not a dead rank), and the plan books K x (32 + 32) MiB.
"""

from __future__ import annotations

import logging
import threading
import types

import pytest

from flliper.srt import formhp_pf_overlap as pfo
from flliper.srt import formhp_plan as fp
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-test-cpu")


@pytest.fixture
def pool(monkeypatch):
    """A fresh child pool and a recording prewarm (thread ident, device, stream) per call. formhp-greenwf-1101: these tests pin the
    child-THREAD baton (FLLIPER_FORMHP_PF_GREENLET=0, the switch-off); the greenlet baton is test_formhp_greenwf_1101."""
    monkeypatch.setattr(pfo, "greenlet_baton", lambda: False)
    p = pfo.ChildPool()
    monkeypatch.setattr(pfo, "_CHILD_POOL", p)
    calls = []
    lock = threading.Lock()

    def fake_prewarm(device, stream):
        with lock:
            calls.append((threading.get_ident(), device, stream))
        return {"ws_mib": 32.0, "drv_mib": 32.0, "ms": 0.1}

    monkeypatch.setattr(pfo, "_prewarm_thread", fake_prewarm)
    monkeypatch.delenv("FLLIPER_FORMHP_PF_OVERLAP", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF_OVERLAP_RANGES", raising=False)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    monkeypatch.delenv("TORCH_CUBLASLT_UNIFIED_WORKSPACE", raising=False)
    monkeypatch.delenv("CUBLASLT_WORKSPACE_SIZE", raising=False)
    pfo.note_measured_child_mib(None)
    p.calls = calls
    yield p
    pfo.note_measured_child_mib(None)
    for w in list(p._workers):
        w.stop()


def _run_k(k):
    """One wavefront 'chunk' of k ranges whose bodies return the thread they ran on -- the CHILDREN's threads (ranges 1 .. k-1;
    formhp-vramdiff-1028: range 0 runs on the calling thread)."""
    cuts = list(range(2, 2 * k, 2))
    wf = pfo.Wavefront(2 * k, cuts if len(cuts) > 1 else cuts[0])
    got = wf.run(*(threading.get_ident for _ in range(k)))
    assert got[0] == threading.get_ident()
    return got[1:]


def test_each_child_is_warmed_once_on_its_own_thread_and_the_chunks_reuse_those_threads(pool):
    assert pool.warm(3, 0, "S", site="construct") is None
    warmed = [c[0] for c in pool.calls]
    assert len(warmed) == 3 and len(set(warmed)) == 3  # one prewarm per child, each on its own thread
    assert threading.get_ident() not in warmed  # never on the caller (the scheduler thread already has its handle)
    assert all(c[1:] == (0, "S") for c in pool.calls)
    for _ in range(4):  # four chunks of four ranges: the SAME three child threads, no new thread, no new prewarm
        assert set(_run_k(4)) == set(warmed)
    assert pool.started == 3 and pool.warm_calls == 3
    assert set(_run_k(3)) <= set(warmed)  # a three-range chunk takes the first two of them
    assert pool.warm(3, 0, "S", site="late") is None and len(pool.calls) == 3  # already warm: a lookup
    assert pool.warm(4, 0, "S", site="late") is None  # the policy's K + 1 probe: only the new fourth child is warmed
    assert len(pool.calls) == 4 and pool.calls[-1][0] not in warmed and pool.started == 4
    assert pool.warm(2, 0, "T", site="late") is None  # another stream: torch's workspace is per (handle, stream)
    assert len(pool.calls) == 6 and {c[0] for c in pool.calls[-2:]} <= set(warmed)
    # the legacy default stream (cuda_stream 0) arrives as a NEW object per current_stream() call: still one key, warmed once
    assert pool.warm(2, 0, types.SimpleNamespace(cuda_stream=0), site="late") is None
    assert pool.warm(2, 0, types.SimpleNamespace(cuda_stream=0), site="late") is None
    assert len(pool.calls) == 8


def test_a_busy_child_is_replaced_never_queued_behind(pool):
    w0 = pool.workers(2)[0]
    w0.busy = True  # a run that never returned
    w = pool.workers(2)
    assert w[0] is not w0 and pool.started == 3
    w0.busy = False
    assert set(_run_k(3)) == {w[0].thread.ident, w[1].thread.ident}


def test_an_exception_in_a_child_leaves_the_pooled_thread_alive(pool):
    wf = pfo.Wavefront(4, 2)

    def bad():
        raise ValueError("range 0")

    with pytest.raises(ValueError, match="range 0"):
        wf.run(lambda: None, bad)  # range 1 (a pooled child) raises
    ident = pool.workers(1)[0].thread.ident
    assert pool.workers(1)[0].thread.is_alive() and _run_k(2)[0] == ident and pool.started == 1


def test_prepare_children_names_a_failed_prewarm_as_a_fallback_reason(pool, monkeypatch, caplog):
    monkeypatch.setattr(pfo, "_cuda_live", lambda: True)
    monkeypatch.setattr(pfo.torch.cuda, "current_device", lambda: 0)
    stream = types.SimpleNamespace(cuda_stream=0xABC)
    monkeypatch.setattr(pfo.torch.cuda, "current_stream", lambda *a, **k: stream)

    def oom(device, s):
        raise RuntimeError("CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`")

    monkeypatch.setattr(pfo, "_prewarm_thread", oom)
    with caplog.at_level(logging.WARNING):
        assert pfo.prepare_children(3) == "cublas_prewarm:RuntimeError"  # 3 ranges: 2 children
    assert "cublas prewarm FAILED on 2 of 2 children" in caplog.text
    monkeypatch.setattr(pfo, "_prewarm_thread", lambda d, s: {"ws_mib": 32.0, "drv_mib": 32.0, "ms": 1.0})
    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert pfo.prepare_children(3) is None  # retried: late, named
        assert pfo.prepare_children(3) is None  # then a lookup, no second line
    lines = [r.getMessage() for r in caplog.records if "cublas prewarm" in r.getMessage()]
    assert len(lines) == 1 and "threads=2 new=2 ws_mib=64.0 drv_mib=64.0" in lines[0] and "site=late" in lines[0]
    assert "stream=0xabc" in lines[0] and lines[0].endswith("LATE")


@pytest.mark.parametrize("disable_overlap", [False, True])
def test_the_construction_warms_max_ranges_children_on_the_forward_stream(pool, monkeypatch, caplog, disable_overlap):
    monkeypatch.setattr(pfo, "_cuda_live", lambda: True)
    monkeypatch.setattr(pfo.torch.cuda, "current_device", lambda: 0)
    cur = types.SimpleNamespace(cuda_stream=0x1)
    fwd = types.SimpleNamespace(cuda_stream=0x2)
    monkeypatch.setattr(pfo.torch.cuda, "current_stream", lambda *a, **k: cur)
    runner = types.SimpleNamespace(server_args=types.SimpleNamespace(disable_overlap_schedule=disable_overlap),
                                   forward_stream=fwd)
    with caplog.at_level(logging.INFO):
        assert pfo.prewarm_at_construction(runner) is None
    want = cur if disable_overlap else fwd
    # formhp-vramdiff-1028: 4 ranges at most, range 0 on the caller -- 3 children
    assert len(pool.calls) == pfo.max_children() == pfo.max_ranges() - 1 == 3 and all(c[2] is want for c in pool.calls)
    line = next(r.getMessage() for r in caplog.records if "cublas prewarm" in r.getMessage())
    assert line.startswith("FORMHP-PFOVERLAP cublas prewarm threads=3 new=3 ws_mib=96.0 drv_mib=96.0 booked_mib=264 "
                           "site=construct")
    assert "OVER the booking" not in line and not line.endswith("LATE")
    # the first chunk on that stream finds them warm: nothing new
    monkeypatch.setattr(pfo.torch.cuda, "current_stream", lambda *a, **k: want)
    assert pfo.prepare_children(4) is None and len(pool.calls) == 3


def test_the_construction_warms_nothing_with_the_wavefront_off(pool, monkeypatch):
    monkeypatch.setattr(pfo, "_cuda_live", lambda: True)
    monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP", "0")
    assert pfo.prewarm_at_construction(types.SimpleNamespace(server_args=None, forward_stream=None)) is None
    assert pool.calls == [] and pfo.cublas_booking_mib() == 0


def test_the_plan_books_k_children_times_cublas_pool_plus_torch_workspace(pool, monkeypatch):
    # no CUDA in the test: the host card's floor (sm 12: cublasCreate 56 MiB raw -- measured 52.5 on formb139 + head --, torch
    # workspace 32 MiB cached)
    # formhp-vramdiff-1028: 4 ranges at most, range 0 on the calling thread -- 3 children (4 x 88 = 352 before)
    assert pfo.cublas_booking_mib() == 3 * (56 + 32) == 264
    assert fp.host_post_pool_items_mib()[fp.PF_WAVEFRONT_CUBLAS_ITEM] == 264
    monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP_RANGES", "2")  # a hard two ranges: one child
    assert pfo.max_ranges() == 2 and pfo.cublas_booking_mib() == 88
    monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP_RANGES", "1")  # no split, no child
    assert pfo.max_ranges() == 0 and pfo.cublas_booking_mib() == 0
    assert fp.PF_WAVEFRONT_CUBLAS_ITEM not in fp.host_post_pool_items_mib()
    monkeypatch.delenv("FLLIPER_FORMHP_PF_OVERLAP_RANGES")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:2:16:8")  # torch's own parse: 8 MiB + 128 KiB
    assert pfo.cublas_ws_bytes() == 4096 * 1024 * 2 + 16 * 1024 * 8
    assert pfo.cublas_booking_mib() == 3 * 56 + 25  # ceil(3 x 8.125)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG")
    monkeypatch.setenv("TORCH_CUBLASLT_UNIFIED_WORKSPACE", "0")  # cuBLASLt then has its own (1 MiB default) per child
    assert pfo.cublas_booking_mib() == 3 * (56 + 32 + 1)


def _construct(pool, monkeypatch, ws, drv):
    monkeypatch.setattr(pfo, "_cuda_live", lambda: True)
    monkeypatch.setattr(pfo.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(pfo.torch.cuda, "current_stream", lambda *a, **k: types.SimpleNamespace(cuda_stream=0x1))
    monkeypatch.setattr(pfo, "_prewarm_thread", lambda d, s: {"ws_mib": ws, "drv_mib": drv, "ms": 1.0})
    runner = types.SimpleNamespace(server_args=types.SimpleNamespace(disable_overlap_schedule=True), forward_stream=None)
    assert pfo.prewarm_at_construction(runner) is None


def test_formb139_measurement_fits_the_floor_and_warns_nothing(pool, monkeypatch, caplog):
    """formb139 at the metal: threads=4 ws_mib=105.4 drv_mib=210.0 against booked_mib=256 -- 59.4 MiB unbooked. The floor books
    (56 + 32) per child and no OVER line comes; the item stays at the floor (the measurement is lower). formhp-vramdiff-1028: 3
    children (range 0 on the caller), 3 x 88 = 264 against formb139's per-child 78.9."""
    with caplog.at_level(logging.INFO):
        _construct(pool, monkeypatch, ws=105.4 / 4, drv=210.0 / 4)
    line = next(r.getMessage() for r in caplog.records if "cublas prewarm" in r.getMessage())
    assert "ws_mib=79.1 drv_mib=157.5 booked_mib=264" in line and "OVER the booking" not in line
    assert all(r.levelno == logging.INFO for r in caplog.records if "cublas prewarm" in r.getMessage())
    assert pfo.cublas_booking_mib() == 264 and fp.host_post_pool_items_mib()[fp.PF_WAVEFRONT_CUBLAS_ITEM] == 264


def test_a_measurement_above_the_floor_is_warned_and_raises_the_item(pool, monkeypatch, caplog):
    with caplog.at_level(logging.INFO):
        _construct(pool, monkeypatch, ws=30.0, drv=70.0)  # 100 MiB a child: 3 x 100 = 300 > the floor's 264
    line = next(r.getMessage() for r in caplog.records if "cublas prewarm" in r.getMessage())
    assert "booked_mib=264" in line and line.endswith("OVER the booking by 36.0 MiB")
    # every reader after the construction (reports, a re-priced pool) books what the children really cost
    assert pfo.cublas_booking_mib() == 300 and fp.host_post_pool_items_mib()[fp.PF_WAVEFRONT_CUBLAS_ITEM] == 300
    assert pfo.cublas_booking_mib(measured=False) == 264
    pfo.note_measured_child_mib(None)
    assert pfo.cublas_booking_mib() == 264
