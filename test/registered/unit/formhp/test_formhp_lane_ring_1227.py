"""ds41-1227: a card whose process did not register the experts in host RAM (a V100 with FLLIPER_FORMHP_COLD_PIN_V100=0) loads its share of a wide pass on a lane thread of the swap engine, through a small
page-locked ring. Before, the driver took every such copy through a buffer of its own while the call lasted: 3.8 to 4.4 ms an expert instead of 1.8 to 2.5, and the card's thread stood in it.

  * the engine: a staged plan lands the bytes of the plain one, whatever the ring's size; refused by name without a ring, inline, or with anything but flat copies; the caller never waits for a job under way;
  * the partner card: the same bytes, the serving thread waits only where the compute stream needs them; a failed job is copied again; nothing hands the staging buffers on before the last row was read;
  * a registered card, ``FLLIPER_FORMHP_COLD_RING_MIB=0`` or no engine: as before;
  * the CUDA build of the engine compiles (where there is an nvcc); on a card: the bytes and the times of the three ways.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import shutil
import subprocess
import threading
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", ""))

import numpy as np
import pytest
import torch

import test_formhp_pfcold_1028 as cold

from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.srt.layers.moe import formhp_swap_engine as se
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

KEY = ("cpu", -1)


@pytest.fixture(autouse=True)
def _engine(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CPP_ENGINE", "1")
    monkeypatch.delenv(PC.LANE_ENV, raising=False)
    se.reset_for_tests()
    se.prepare(["cpu"], wait=True)
    assert KEY in se._ENGINES, se._FAILED
    yield
    se.reset_for_tests()


def _ring(slot, n):
    L, h, buf, err = se._LIBS["cpu"], se._ENGINES[KEY], np.zeros(slot * n + 64, dtype=np.uint8), ctypes.create_string_buffer(256)
    assert L.formhp_swap_ring(h, buf.ctypes.data, slot, n, err, 256) == 1
    return L, h, buf


def _plan(widths, seed=0):
    src = np.random.default_rng(seed).integers(1, 256, sum(widths) + 16, dtype=np.uint8)
    dst, ops, at = np.zeros_like(src), se.copy_ops(len(widths)), 0
    for i, w in enumerate(widths):
        ops[i] = (dst.ctypes.data + at, src.ctypes.data + at, w, 1, 0, 0, se.COPY, 0)
        at += w
    return src, dst, ops, at


# ---- the engine --------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n", [2, 3, 8])
def test_a_staged_plan_lands_the_same_bytes(n):
    L, h, buf = _ring(4096, n)
    widths = [1, 4095, 4096, 4097, 5 * 4096 + 17, 100, 3 * 4096]
    src, dst, ops, end = _plan(widths, n)
    t, out = ctypes.c_int64(0), (ctypes.c_int64 * len(se.INFO_KEYS))()
    assert L.formhp_swap_submit(h, ops.ctypes.data, len(ops), 0, se.F_STREAM | se.F_STAGED, ctypes.byref(t)) == 1
    assert L.formhp_swap_wait(h, t.value, 0) == 1
    assert np.array_equal(dst[:end], src[:end]) and not dst[end:].any() and not buf[4096 * n:].any()
    assert L.formhp_swap_job_info(h, t.value, out, len(out)) == len(out)
    info = dict(zip(se.INFO_KEYS, out))
    assert info["runs"] == sum(-(-w // 4096) for w in widths) and info["bytes"] == sum(widths) and info["device_ns"] > 0
    L.formhp_swap_release(h, t.value)
    other = np.zeros(1 << 16, dtype=np.uint8)
    assert L.formhp_swap_ring(h, other.ctypes.data, 8192, 4, None, 0) == 1                     # (there is one: it stays)
    src, dst, ops, end = _plan([9000], 9)
    assert L.formhp_swap_submit(h, ops.ctypes.data, 1, 0, se.F_STAGED, ctypes.byref(t)) == 1 and L.formhp_swap_wait(h, t.value, 0) == 1
    assert np.array_equal(dst[:end], src[:end]) and not other.any()


def test_plans_of_several_threads_share_the_ring():
    L, h, _buf = _ring(4096, 4)
    bad = []

    def work(k):
        for i in range(30):
            src, dst, ops, end = _plan([(k * 977 + i * 131) % 20000 + 1 for _ in range(5)], 100 * k + i)
            t = ctypes.c_int64(0)
            if L.formhp_swap_submit(h, ops.ctypes.data, 5, 16 * (k + 1), se.F_STREAM | se.F_STAGED, ctypes.byref(t)) != 1 or L.formhp_swap_wait(h, t.value, 0) != 1:
                bad.append((k, i, "submit"))
            if not np.array_equal(dst[:end], src[:end]):
                bad.append((k, i))
            L.formhp_swap_release(h, t.value)

    ts = [threading.Thread(target=work, args=(k,)) for k in range(6)]
    [t.start() for t in ts], [t.join() for t in ts]
    assert not bad


def test_a_staged_plan_that_cannot_be_is_refused_by_name():
    L, h = se._LIBS["cpu"], se._ENGINES[KEY]
    src, dst, ops, _end = _plan([5000, 6000])
    t, buf = ctypes.c_int64(0), ctypes.create_string_buffer(256)

    def refused(flags):
        assert L.formhp_swap_submit(h, ops.ctypes.data, 2, 0, flags, ctypes.byref(t)) == se.EARG
        L.formhp_swap_error(h, 0, buf, 256)
        return buf.value.decode()

    assert "no ring" in refused(se.F_STAGED)
    _l, _h, _buf = _ring(4096, 2)
    assert "lane's" in refused(se.F_STAGED | se.F_INLINE)
    ops[1]["height"], ops[1]["width"], ops[1]["dpitch"], ops[1]["spitch"] = 2, 100, 200, 200
    assert "flat copies" in refused(se.F_STAGED)
    assert not dst.any()


def test_two_threads_ask_for_the_first_ring_at_once(monkeypatch, caplog):
    """A wide pass and a card's loader. The engine takes the buffer that comes first and says yes to both. RED before: the second one's was written down in its place, the first one's went back to torch, and the engine sent
    experts on through memory that was somebody else's by then."""
    import gc
    import logging
    import weakref

    meet, bufs, empty = threading.Barrier(2), [], torch.empty

    def both_here(*a, **k):
        t = empty(*a, **k)
        bufs.append((weakref.ref(t), int(t.data_ptr())))
        meet.wait(10)                                                                          # (neither has written anything down yet)
        return t

    monkeypatch.setattr(torch, "empty", both_here)
    yes = []
    with caplog.at_level(logging.INFO):
        ts = [threading.Thread(target=lambda: yes.append(se.staged_ring(torch.device("cpu"), 4 << 20))) for _ in range(2)]
        [t.start() for t in ts], [t.join(20) for t in ts]
    monkeypatch.setattr(torch, "empty", empty)
    gc.collect()
    assert yes == [True, True] and len(bufs) == 2
    assert all(r() is not None for r, _p in bufs), "a buffer the engine may read through was let go"
    assert sum("RING on" in r.getMessage() for r in caplog.records) == 1                       # (the log says so once a process)
    src, dst, ops, end = _plan([5 << 20, 4096, 3 << 20], 3)
    h = se.submit_async(torch.device("cpu"), torch.from_numpy(src), ops, "test", staged=True)
    assert h is not None and se.async_wait(h) and np.array_equal(dst[:end], src[:end])
    se.async_release(h)


def test_the_next_plan_is_handed_over_while_one_is_under_way():
    """The caller must not stand behind the ring's lock: the job that has it keeps it until its last source byte is read."""
    L, h, _buf = _ring(1 << 20, 2)
    src, dst, ops, end = _plan([64 << 20, 64 << 20])
    a, b = ctypes.c_int64(0), ctypes.c_int64(0)
    t0 = time.perf_counter()
    assert L.formhp_swap_submit(h, ops.ctypes.data, 2, 16, se.F_STREAM | se.F_STAGED, ctypes.byref(a)) == 1
    assert L.formhp_swap_submit(h, ops.ctypes.data, 2, 16, se.F_STREAM | se.F_STAGED, ctypes.byref(b)) == 1
    handed = time.perf_counter() - t0
    assert L.formhp_swap_wait(h, b.value, 0) == 1
    assert handed < 0.25 * (time.perf_counter() - t0) and np.array_equal(dst[:end], src[:end])


# ---- the partner card --------------------------------------------------------------------------------------------------------------------------
class Stream:
    cuda_stream = 16

    def __init__(self):
        self.seen = []

    def wait_stream(self, _other):
        self.seen.append("wait_stream")

    def wait_event(self, _ev):
        self.seen.append("wait_event")


@pytest.fixture
def partner(monkeypatch):
    """A partner whose process did not register the rows, on the CPU build of the engine; ``log`` = who waited for the lane, and where."""
    log, after = [], se.async_after

    def make(pinned=False):
        ex, sh = cold._executor()
        sh.pinned = pinned
        ex._stream._copy_stream = Stream()
        return ex

    monkeypatch.setattr(torch.cuda, "stream", lambda st: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: type("Compute", (Stream,), {"cuda_stream": 32})())
    monkeypatch.setattr(torch.cuda, "Event", lambda *a, **k: type("Ev", (), {"record": lambda self, st=None: None})())
    monkeypatch.setattr(se, "async_after", lambda handle, stream, what="async": log.append(int(stream)) or after(handle, stream, what))
    make.log = log
    return make


ROWS = [1, 4, 6, 7]


def test_a_card_without_the_rows_registered_loads_them_on_a_lane(partner):
    ref = cold._bytes(partner(pinned=True).stage_copy(0, ROWS))
    assert not partner.log and KEY not in se._RINGS                                            # (registered: the ways of before, no ring)
    ex = partner()
    pend = ex.stage_copy(0, ROWS)
    assert isinstance(pend[8], PC._LaneCopy) and not partner.log and ex.stats["lane"] == 1     # handed over, nobody waited
    staged = ex.stage_finish(pend)
    assert partner.log == [32] and staged.experts == len(ROWS)                                 # the compute stream goes on behind it
    for a, b in zip(cold._bytes(pend)[1:], ref[1:]):
        assert torch.equal(a, b)
    ex.rows_from_host, ex._stream.gate.picks["1"] = True, ""
    assert ex.rows_first is False                                                              # (nothing the lane queues keeps the rows out)


def test_a_job_that_fails_is_copied_again(partner, caplog):
    ex, L, h = partner(), se._LIBS["cpu"], se._ENGINES[KEY]
    assert se.staged_ring(torch.device("cpu"), 4 << 20)
    ref = cold._bytes(partner(pinned=True).stage_copy(0, ROWS))
    L.formhp_swap_inject_fail(h, 1, 0)
    pend = ex.stage_copy(0, ROWS)
    pend[3].fill_(0), pend[4].fill_(0)                                                         # (as if nothing had arrived)
    ex.stage_finish(pend)
    for a, b in zip(cold._bytes(pend)[1:], ref[1:]):
        assert torch.equal(a, b)
    assert se.stats["broken_jobs"] >= 1


def test_a_job_under_way_is_waited_for_although_the_engine_pauses(partner):
    ex = partner()
    pend = ex.stage_copy(0, ROWS)
    se._COOL[KEY] = 100                                                                        # (another job has failed meanwhile)
    assert pend[8].after(Stream()) and se._engine(KEY) is None
    ex.stage_finish(pend)
    ref = cold._bytes(partner(pinned=True).stage_copy(0, ROWS))
    for a, b in zip(cold._bytes(pend)[1:], ref[1:]):
        assert torch.equal(a, b)


def test_a_job_under_way_is_waited_for_although_the_engine_is_off_for_good(partner):
    """One failure too many and the engine takes no job for the rest of the boot. The one a lane is at still writes: who asked for it got "failed" at once, and the buffer went on to its next owner."""
    ex = partner()
    pend = ex.stage_copy(0, ROWS)
    lane = pend[8]
    assert isinstance(lane, PC._LaneCopy)
    h = se._ENGINES[KEY]
    se._JOBFAILS[KEY] = 10 ** 6                                                                 # the next failure ends it
    se._job_failed(KEY, "another job", -3, "made up")
    assert KEY not in se._ENGINES and KEY in se._FAILED and se._GONE == {KEY: h}
    assert lane.after(Stream()) and se.async_wait(lane.handle)                                   # not "failed": it is behind the copies
    se._GONE.clear()
    try:
        assert not lane.after(Stream())                                                         # as it was: an answer without a look at the lane
    finally:
        se._GONE[KEY] = h
    ex.stage_finish(pend)
    ref = cold._bytes(partner(pinned=True).stage_copy(0, ROWS))
    for a, b in zip(cold._bytes(pend)[1:], ref[1:]):
        assert torch.equal(a, b)


@pytest.mark.parametrize("how", ["off", "no engine", "no ring"])
def test_without_a_ring_the_ways_of_before(partner, monkeypatch, how):
    if how == "off":
        monkeypatch.setenv(PC.LANE_ENV, "0")
    elif how == "no engine":
        monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CPP_ENGINE", "0")
    else:
        se._RINGS[KEY] = None
    ex = partner()
    pend = ex.stage_copy(0, ROWS)
    assert not isinstance(pend[8], PC._LaneCopy) and "lane" not in ex.stats
    ref = cold._bytes(partner(pinned=True).stage_copy(0, ROWS))
    for a, b in zip(cold._bytes(pend)[1:], ref[1:]):
        assert torch.equal(a, b)


def test_nobody_gets_the_staging_buffers_before_the_last_row_was_read(partner):
    """Whoever hands them on does so behind the copy stream: a stale prefetch, the round's end (the arena's lent rows), a buffer that goes back."""
    ex = partner()
    held = [ex.stage_copy(0, ROWS) for _ in range(2)]                                          # (a card's allocator keeps what is let go until the copies are through; here it would be free at once)
    ex._next = (0, 5, tuple(ROWS), held[1])
    assert not partner.log
    assert ex.take_prefetched(0, 6, ROWS) is None and partner.log == [Stream.cuda_stream]
    held.append(ex.stage_copy(0, ROWS))
    order = partner.log
    ex.lent = type("Lent", (), {"leave": lambda self, copies: order.append("lent rows"), "vacant": lambda self: True, "cap": 8, "n": {"rounds": 0}, "mine_mib": lambda self: 0.0})()
    order.clear()
    ex.clock.begin(False)
    ex.end_round(1)
    assert order[:2] == [Stream.cuda_stream, "lent rows"]
    assert "lane=windows:3,ring_mib:16" in ex.clock.last_line
    [p[8].synchronize() for p in held]


def test_the_clock_reads_the_lane_s_own_time(partner):
    from flliper.srt.layers.moe.formhp_cold_stream import _Spans

    ex = partner()
    pend = ex.stage_copy(0, ROWS)
    sp = _Spans(True)
    sp.add("h2d", pend[8], pend[8])
    ms = sp.resolve()["h2d"]
    assert ms > 0 and ms == pytest.approx(se.async_info(pend[8].handle)["device_ns"] / 1e6)


# ---- the CUDA build ----------------------------------------------------------------------------------------------------------------------------
@pytest.mark.skipif(shutil.which("nvcc") is None and not os.path.exists("/usr/local/cuda/bin/nvcc"), reason="no nvcc here")
def test_the_cuda_build_compiles(tmp_path):
    so = str(tmp_path / "engine.so")
    r = subprocess.run(["make", "-C", se.CSRC_DIR, f"SWAP_SO={so}", so], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]
    assert ctypes.CDLL(so).formhp_swap_ring


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the times of a card")
def test_the_times_of_a_card():
    """Eight experts of DeepSeek-V4.1 (11.1 MB) out of host memory nobody registered: the driver's own buffer, the ring, and the same memory registered. ``Faden`` = how long the calling thread stood."""
    dev = torch.device("cuda:0")
    se.prepare([dev], wait=True)
    assert se.staged_ring(dev, PC.LANE_MIB << 20), (se._FAILED, se._RINGS)
    gu, dn, n = 7_404_544, 3_702_272, 8
    src = torch.randint(1, 256, (n, gu + dn), dtype=torch.uint8)
    pin = src.clone().pin_memory()
    st = torch.cuda.Stream()
    for name, host in (("Treiberpuffer", src), ("Ring", src), ("angemeldet", pin)):
        dst, ops, ms, stood = torch.empty_like(src, device=dev), se.copy_ops(2 * n), [], []
        for j in range(n):
            a, b = int(dst[j].data_ptr()), int(host[j].data_ptr())
            ops[2 * j], ops[2 * j + 1] = (a, b, gu, 1, 0, 0, se.COPY, 0), (a + gu, b + gu, dn, 1, 0, 0, se.COPY, 0)
        for _ in range(6):
            dst.zero_()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.cuda.stream(st):
                if name == "Ring":
                    got = se.submit_async(dev, host, ops, "test", stream=int(st.cuda_stream), staged=True)
                else:
                    got = se.submit_async(dev, host, ops, "test", stream=int(st.cuda_stream)) if name == "angemeldet" else se.submit_copies(dev, host, ops, "test")
            stood.append((time.perf_counter() - t0) * 1e3)
            if name == "Treiberpuffer":
                assert got
                st.synchronize()
            else:
                assert got is not None and se.async_after(got, int(st.cuda_stream))
                st.synchronize()
                se.async_release(got)
            ms.append((time.perf_counter() - t0) * 1e3)
            assert torch.equal(dst.cpu(), src)
        print(f"ZEIT {name}: {sorted(ms)[2] / n:.2f} ms je Experte, Faden {sorted(stood)[2]:.2f} ms für {n}")
