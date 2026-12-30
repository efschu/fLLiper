# SPDX-License-Identifier: Apache-2.0
"""formhp-h5-1105: FORMHP-CXXLOOP stage 1 RING -- the round's length wait on a mapped word written right
behind the length copy (formhp_round_loop.{h,cpp} formhp_rl_lenwait, speculative/formhp_round_loop.LenRing, FutureMap /
PendingSeqLensCpu wiring). CPU only (host-simulated stream, forked writers for the GIL-held spin).

Pinned here:
  * the library's length-wait ABI and constants match the Python mirrors;
  * the C++ wait: instant / far / spin / nap phases, the prediction (period percentile per key), a key change restarts it, a stale anchor
    and a missing prediction hand back (NOPRED), an early word is seen at most min(earliness, nap_far) late;
  * EVERY call is bounded (A <= far_max, window, nap_window), and a GIL-HELD spin never outlives its 2 ms clamp -- even when the word's
    writer needs the GIL (run in a subprocess: a hang is a failure, not a stuck test run);
  * the GIL-held spin sees a word written by another process (no GIL involved) with the thread already running Python;
  * DANGER DIRECTION (a length read before its bytes landed): over many simulated rounds the lengths read at the word equal the round's
    device values; a word queued BEFORE its copy is caught by the self-test (FAIL, stage off, the event-synced bytes are the result);
  * FutureMap: the word is queued AFTER the copy and BEFORE the event in both reads (deferred = DFLASH, up-front = MTP / EAGLE v2), the
    deferred completion and the up-front read wait on the word and read the same mirror; switch off / no CUDA = the event wait.
"""

from __future__ import annotations

import ctypes
import mmap
import os
import re
import subprocess
import sys
import textwrap
import threading
import time
from types import SimpleNamespace

import pytest
import torch

from flliper.srt.speculative import formhp_round_loop as rl

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=30, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001 -- bare checkout
    pass

MS = 1_000_000


@pytest.fixture(scope="module")
def L():
    return rl.lib()


class Word:
    """One 8-byte aligned u64 the 'device' writes (host memory)."""

    def __init__(self):
        self.buf = (ctypes.c_uint64 * 8)()
        self.addr = ctypes.addressof(self.buf)

    def set(self, v: int) -> None:
        self.buf[0] = v


def _st(**over) -> rl.LenWaitC:
    st = rl.LenWaitC()
    cfg = dict(margin_ns=150_000, spin_ns=400_000, hold_ns=0, nap_ns=20_000, nap_window_ns=2 * MS, nap_far_ns=1 * MS, far_max_ns=250 * MS,
               pct=10, min_periods=4, hold_miss_max=3, hold_pause=64)
    cfg.update(over)
    for k, v in cfg.items():
        setattr(st, k, int(v))
    return st


def _predict(st: rl.LenWaitC, key: int, period_ns: int, last_ns: int, n: int = 8) -> None:
    st.key = key
    for i in range(n):
        st.periods[i] = period_ns
    st.n_periods = n
    st.last_ns = last_ns


def _writer(word: Word, value: int, after_s: float, stamp: list) -> threading.Thread:
    def run():
        time.sleep(after_s)
        word.set(value)
        stamp.append(time.monotonic_ns())

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


# ---------------------------------------------------------------------------------------------------------------------------------
def test_lenwait_abi_and_constants_match(L):
    buf = (ctypes.c_uint64 * 8)()
    assert L.formhp_rl_lenwait_abi(buf, 8) == 8
    assert tuple(buf) == rl.lenwait_abi_expected()
    src = open(rl._sources()[1], encoding="utf-8").read()
    for name, v in (("BEGIN", rl.LW_BEGIN), ("HOLD", rl.LW_HOLD), ("CONT", rl.LW_CONT), ("BAD", rl.LW_BAD), ("ARRIVED", rl.LW_ARRIVED),
                    ("NEAR", rl.LW_NEAR), ("LATE", rl.LW_LATE), ("NOPRED", rl.LW_NOPRED), ("HOLD_MISS", rl.LW_HOLD_MISS)):
        assert re.search(rf"#define FORMHP_RL_LW_{name} {v}\b", src), name
    for v, name in rl.LW_AT.items():
        assert re.search(rf"#define FORMHP_RL_LW_AT_{name.upper()} {v}\b", src), name
    for i, name in enumerate(rl.LW_COUNTERS):
        assert re.search(rf"#define FORMHP_RL_LW_C_{name.upper()} {i}\b", src), name
    assert rl.LW_HOLD_MAX_NS == 2_000_000 and "FORMHP_RL_LW_HOLD_MAX_NS 2000000ull" in src


def test_bad_args_and_the_instant_arrival(L):
    st, w = _st(), Word()
    p = ctypes.pointer(st)
    assert L.formhp_rl_lenwait(p, 0, 1, 1, rl.LW_BEGIN) == rl.LW_BAD
    assert L.formhp_rl_lenwait(p, w.addr + 4, 1, 1, rl.LW_BEGIN) == rl.LW_BAD  # misaligned
    assert L.formhp_rl_lenwait(p, w.addr, 1, 1, 9) == rl.LW_BAD
    w.set(5)
    assert L.formhp_rl_lenwait(p, w.addr, 5, 1, rl.LW_BEGIN) == rl.LW_ARRIVED
    assert rl.LW_AT[st.phase] == "instant" and st.end_ns > 0 and st.last_ns == st.end_ns
    assert L.formhp_rl_lenwait(p, w.addr, 4, 1, rl.LW_BEGIN) == rl.LW_ARRIVED  # a later copy's word covers an earlier want
    assert st.n_periods == 1  # the second arrival made a period


def test_no_prediction_until_min_periods_and_a_key_change_restarts(L):
    st, w = _st(min_periods=3), Word()
    p = ctypes.pointer(st)
    for i in range(4):  # the caller's event waits: each noted arrival extends the key's periods
        assert L.formhp_rl_lenwait(p, w.addr, i + 1, 2, rl.LW_BEGIN) == rl.LW_NOPRED
        L.formhp_rl_lenwait_note(p, 2, time.monotonic_ns())
        time.sleep(0.002)
    assert st.n_periods == 3
    c = {rl.LW_COUNTERS[i]: int(st.c[i]) for i in range(len(rl.LW_COUNTERS))}
    assert c["nopred"] == 4 and c["notes"] == 4  # the 4th BEGIN still had 2 periods only
    assert L.formhp_rl_lenwait(p, w.addr, 9, 3, rl.LW_BEGIN) == rl.LW_NOPRED  # another batch size
    assert st.n_periods == 0 and st.key == 3 and int(st.c[14]) >= 2  # keys counter


def test_the_prediction_is_the_period_percentile_and_the_word_is_seen_in_the_spin(L):
    st, w = _st(margin_ns=3 * MS, spin_ns=40 * MS), Word()
    p = ctypes.pointer(st)
    now = time.monotonic_ns()
    _predict(st, 7, 20 * MS, now, n=8)
    st.periods[3] = 200 * MS  # an outlier (a prefill pass between two rounds) does not move p10
    stamp: list = []
    t = _writer(w, 11, 0.020, stamp)
    r = L.formhp_rl_lenwait(p, w.addr, 11, 7, rl.LW_BEGIN)
    t.join()
    assert r == rl.LW_ARRIVED
    assert st.pred_ns == now + 20 * MS and st.win_ns == now + 17 * MS
    assert rl.LW_AT[st.phase] in ("spin", "far")  # the writer's sleep may undershoot the margin on a loaded host
    assert st.end_ns >= stamp[0] - 50_000  # seen after the store (stamp is taken just after it)
    assert int(st.c[11]) > 0  # spin ns counted


def test_an_early_word_is_seen_at_most_nap_far_late(L):
    st, w = _st(nap_far_ns=1 * MS), Word()
    p = ctypes.pointer(st)
    now = time.monotonic_ns()
    _predict(st, 1, 300 * MS, now)
    stamp: list = []
    t = _writer(w, 3, 0.030, stamp)
    r = L.formhp_rl_lenwait(p, w.addr, 3, 1, rl.LW_BEGIN)
    t.join()
    assert r == rl.LW_ARRIVED and rl.LW_AT[st.phase] == "far"
    late_ms = (st.end_ns - stamp[0]) / 1e6
    assert late_ms < 6.0, f"seen {late_ms:.2f} ms after the store (cap 1 ms + host jitter)"
    assert st.end_ns - now < 200 * MS  # long before the predicted arrival


def test_stale_anchor_is_no_prediction(L):
    st, w = _st(), Word()
    p = ctypes.pointer(st)
    _predict(st, 1, 5 * MS, time.monotonic_ns() - 10_000 * MS)
    t0 = time.monotonic()
    assert L.formhp_rl_lenwait(p, w.addr, 1, 1, rl.LW_BEGIN) == rl.LW_NOPRED
    assert time.monotonic() - t0 < 0.05


def test_hold_misses_pause_the_hold(L):
    st, w = _st(hold_ns=1 * MS, margin_ns=0, nap_window_ns=0, hold_miss_max=3, hold_pause=5), Word()
    p = ctypes.pointer(st)
    for i in range(3):
        _predict(st, 1, 1 * MS, time.monotonic_ns() - MS // 2)  # predicted arrival in 0.5 ms
        assert L.formhp_rl_lenwait(p, w.addr, 1, 1, rl.LW_BEGIN) == rl.LW_NEAR
        assert L.formhp_rl_lenwait(p, w.addr, 1, 1, rl.LW_HOLD) == rl.LW_HOLD_MISS
        assert L.formhp_rl_lenwait(p, w.addr, 1, 1, rl.LW_CONT) == rl.LW_LATE
    _predict(st, 1, 1 * MS, time.monotonic_ns() - MS // 2)
    assert L.formhp_rl_lenwait(p, w.addr, 1, 1, rl.LW_BEGIN) == rl.LW_LATE  # paused: the GIL-free spin, then naps, then LATE
    c = {rl.LW_COUNTERS[i]: int(st.c[i]) for i in range(len(rl.LW_COUNTERS))}
    assert c["hold_miss"] == 3 and c["hold_paused"] == 1 and c["late"] == 4
    st2 = _st(hold_ns=100_000)
    assert L.formhp_rl_lenwait(ctypes.pointer(st2), w.addr, 1, 1, rl.LW_HOLD) == rl.LW_BAD  # HOLD without a prediction


_BOUNDED = textwrap.dedent(r"""
    import ctypes, sys, threading, time
    sys.path.insert(0, "python")
    from flliper.srt.speculative import formhp_round_loop as rl
    L = rl.lib()
    MS = 1_000_000
    def st_(**o):
        s = rl.LenWaitC()
        cfg = dict(margin_ns=150_000, spin_ns=400_000, hold_ns=0, nap_ns=20_000, nap_window_ns=2 * MS, nap_far_ns=1 * MS,
                   far_max_ns=40 * MS, pct=10, min_periods=4, hold_miss_max=3, hold_pause=64)
        cfg.update(o)
        for k, v in cfg.items():
            setattr(s, k, int(v))
        return s
    def predict(s, period, last):
        s.key = 1
        for i in range(8):
            s.periods[i] = period
        s.n_periods = 8
        s.last_ns = last
    w = (ctypes.c_uint64 * 8)()
    a = ctypes.addressof(w)
    # (1) a word that never comes: BEGIN is bounded by A + window + nap window
    s = st_(); predict(s, 5 * MS, time.monotonic_ns() - 4 * MS)
    t0 = time.monotonic(); r = L.formhp_rl_lenwait(ctypes.pointer(s), a, 1, 1, rl.LW_BEGIN); dt = time.monotonic() - t0
    assert r == rl.LW_LATE and dt < 0.5, (r, dt)
    # (2) A is bounded by far_max
    s = st_(); predict(s, 10_000 * MS, time.monotonic_ns())
    t0 = time.monotonic(); r = L.formhp_rl_lenwait(ctypes.pointer(s), a, 1, 1, rl.LW_BEGIN); dt = time.monotonic() - t0
    assert r == rl.LW_LATE and dt < 0.5, (r, dt)
    # (3) CONT is bounded by the nap window
    t0 = time.monotonic(); r = L.formhp_rl_lenwait(ctypes.pointer(s), a, 1, 1, rl.LW_CONT); dt = time.monotonic() - t0
    assert r == rl.LW_LATE and dt < 0.5, (r, dt)
    # (4) a GIL-HELD spin whose word a PYTHON thread writes (it needs the GIL the spin holds): the clamp ends the spin, the GIL-free
    #     naps let the writer run -- never a deadlock, whatever hold_ns says
    held = ctypes.PyDLL(L._name).formhp_rl_lenwait
    held.argtypes = [ctypes.POINTER(rl.LenWaitC), ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int32]
    held.restype = ctypes.c_int
    s = st_(hold_ns=10**12, margin_ns=0, nap_window_ns=500 * MS)
    predict(s, 1 * MS, time.monotonic_ns() - 1 * MS)
    def writer():
        time.sleep(0.001)  # needs the GIL to even start sleeping / to store
        w[0] = 7
    th = threading.Thread(target=writer, daemon=True)
    r = L.formhp_rl_lenwait(ctypes.pointer(s), a, 7, 1, rl.LW_BEGIN)
    assert r == rl.LW_NEAR, r
    th.start()
    t0 = time.monotonic(); r = held(ctypes.pointer(s), a, 7, 1, rl.LW_HOLD); dh = time.monotonic() - t0
    assert r in (rl.LW_HOLD_MISS, rl.LW_ARRIVED) and dh < 0.05, (r, dh)
    if r == rl.LW_HOLD_MISS:
        r = L.formhp_rl_lenwait(ctypes.pointer(s), a, 7, 1, rl.LW_CONT)
    th.join(5)
    assert r == rl.LW_ARRIVED and w[0] == 7, r
    print("BOUNDED-OK", round(dh * 1e3, 3))
""")


def test_every_call_is_bounded_and_a_held_spin_never_deadlocks_the_gil():
    root = os.path.abspath(os.path.join(os.path.dirname(rl.__file__), "..", "..", "..", ".."))
    r = subprocess.run([sys.executable, "-c", _BOUNDED], cwd=root, capture_output=True, text=True, timeout=60,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    assert r.returncode == 0 and "BOUNDED-OK" in r.stdout, (r.stdout[-2000:], r.stderr[-4000:])
    held_ms = float(r.stdout.split("BOUNDED-OK")[1].split()[0])
    assert held_ms < 2.0 + 20.0  # the 2 ms clamp (+ a loaded host's slack)


def test_the_held_spin_sees_a_word_from_another_process_with_python_already_running(L):
    shm = mmap.mmap(-1, 4096)  # MAP_SHARED: the child's store is seen here (no GIL anywhere on the writer's side)
    anchor = ctypes.c_uint64.from_buffer(shm)
    addr = ctypes.addressof(anchor)
    ring = rl.LenRing(writer=lambda s, d, v: 0, mem=SimpleNamespace(ptr=addr, dev_ptr=addr, close=lambda: None), L=L,
                      hold_ns=1_500_000, margin_ns=1_000_000, min_periods=1, selftest_n=0, every=0)
    now = time.monotonic_ns()
    _predict(ring.st, 1, 40 * MS, now)  # predicted arrival at +40 ms, hold window from +39 ms to +40.5 ms
    pid = os.fork()
    if pid == 0:  # child: no Python work beyond the store
        try:
            time.sleep(max(0.0, (now + 39_600_000 - time.monotonic_ns()) / 1e9))
            ctypes.c_uint64.from_buffer(shm).value = 1
        finally:
            os._exit(0)
    try:
        how = ring.wait(1, 1, SimpleNamespace(synchronize=lambda: None))
    finally:
        os.waitpid(pid, 0)
    del anchor
    assert how in ("hold", "spin", "far", "nap")
    if how == "hold":  # the normal case: the word found this thread running Python
        assert ring._win["edge_hold_us"] and ring._win["edge_hold_us"][-1] < 1000.0
        assert int(ring.st.c[12]) > 0  # held ns


# ---------------------------------------------------------------------------------------------------------------------------------
# LenRing on the host-simulated stream: the danger direction
# ---------------------------------------------------------------------------------------------------------------------------------
class SimEvent:
    def __init__(self, drv):
        self.drv = drv
        self.e, self.h = drv.event()
        self.syncs = 0

    def record(self):
        self.drv._record(self.h, None)

    def synchronize(self):
        self.syncs += 1
        assert self.e.wait(10.0)


def _sim_ring(L, drv, **over):
    from flliper.srt.layers.moe.formhp_door_runtime import HostMemory

    over.setdefault("hold_ns", 0)  # the sim stream needs the GIL: a GIL-held spin would only ever miss here
    over.setdefault("every", 0)
    return rl.LenRing(writer=lambda s, d, v: drv._write64(None, d, v, 0), mem=HostMemory(64, backend="mmap"), L=L, **over)


def _round(drv, dev, pinned, ring, ev, values, period_s, word_first=False):
    """One device round: the 'verify' (period_s) publishes `values` into dev, then the D2H copy into the pinned mirror, the word, the
    event -- the FutureMap order; word_first = the order a broken arm would produce."""

    def publish():
        time.sleep(period_s)
        dev.copy_(values)

    drv._launch(drv.register(publish), None)
    want = ring.arm(0) if word_first else 0
    drv._d2h(pinned.data_ptr(), dev.data_ptr(), dev.numel() * dev.element_size(), None)
    if not word_first:
        want = ring.arm(0)
    ev.record()
    return want


def test_lengths_read_at_the_word_are_always_the_rounds_device_values(L):
    drv = rl.HostSimDriver()
    ring = _sim_ring(L, drv, min_periods=3, margin_ns=1 * MS, spin_ns=3 * MS, selftest_n=1000)
    try:
        pool = 12
        dev = torch.zeros(pool, dtype=torch.int64)
        pinned = torch.full((pool,), -1, dtype=torch.int64)
        idx = torch.tensor([2, 5, 7], dtype=torch.int64)
        ev = SimEvent(drv)
        hows = []
        for k in range(30):
            values = torch.arange(pool, dtype=torch.int64) * 7 + 1000 * (k + 1)
            want = _round(drv, dev, pinned, ring, ev, values, 0.006, word_first=False)
            assert want == k + 1
            hows.append(ring.wait(want, 3, ev, pinned, idx))
            assert torch.equal(pinned[idx], values[idx]), (k, hows[-1], pinned[idx].tolist(), values[idx].tolist())
        word = [h for h in hows if not h.startswith("event:")]
        assert hows[0] == "event:nopred" and len(word) >= 15, hows
        assert ring.selftests["fail"] == 0 and ring.selftests["pass"] == len(word)
        assert ring.disabled is None
        line = ring.line()
        assert "stage=ring" in line and "selftest=" in line and "edge_us" in line
    finally:
        drv.close()


def test_a_word_queued_before_its_copy_is_caught_and_the_stage_goes_off(L):
    drv = rl.HostSimDriver(delay_s=0.003)  # every stream item takes 3 ms: the copy lands well after a word queued before it
    ring = _sim_ring(L, drv, min_periods=1, selftest_n=64)
    try:
        dev = torch.zeros(4, dtype=torch.int64)
        pinned = torch.zeros(4, dtype=torch.int64)
        idx = torch.tensor([0, 3])
        ev = SimEvent(drv)
        for k in range(3):  # warm the prediction on the right order
            v = torch.arange(4, dtype=torch.int64) + 10 * (k + 1)
            ring.wait(_round(drv, dev, pinned, ring, ev, v, 0.004), 2, ev, pinned, idx)
            assert torch.equal(pinned[idx], v[idx])
        assert ring.selftests["fail"] == 0
        v = torch.arange(4, dtype=torch.int64) + 999
        want = _round(drv, dev, pinned, ring, ev, v, 0.004, word_first=True)
        how = ring.wait(want, 2, ev, pinned, idx)
        assert ring.selftests["fail"] == 1 and ring.disabled is not None, (how, ring.selftests)
        assert torch.equal(pinned[idx], v[idx])  # the result is the event-synced mirror
        assert ring.arm(0) == 0  # off for the process: every later wait takes the event
    finally:
        drv.close()


def test_a_second_concurrent_wait_takes_the_event(L):
    drv = rl.HostSimDriver()
    ring = _sim_ring(L, drv)
    try:
        ev = SimEvent(drv)
        ring._lock.acquire()
        try:
            assert ring.wait(1, 1, ev) == "event:busy" and ev.syncs == 1
        finally:
            ring._lock.release()
        assert ring.events.get("busy") == 1
    finally:
        drv.close()


def test_feature_effect_verdicts():
    from flliper.srt import feature_effect as fe

    f = fe.Feature(fe.Hypothesis(rl.FE_RING, "edge_us", rl.FE_RING_TARGET_US, rl.FE_RING_PHYSICS_US))
    f.counters.update(waits=100, word=90)
    f.samples.update(metric=[2.0] * 90, spin_us=[150.0] * 100)
    assert rl._fe_ring_verdict(f, 60)[0] == "OK"
    f.samples["metric"] = [300.0] * 90
    assert rl._fe_ring_verdict(f, 60)[0] == "IMPL_GAP"
    f.samples["spin_us"] = [5000.0] * 100
    assert rl._fe_ring_verdict(f, 60)[0] == "HARM"
    f.counters.update(word=10)
    assert rl._fe_ring_verdict(f, 60)[0] == "NO_EFFECT"
    f.counters["selftest_fail"] = 1
    assert rl._fe_ring_verdict(f, 60)[0] == "HARM"


# ---------------------------------------------------------------------------------------------------------------------------------
# wiring: PendingSeqLensCpu and FutureMap
# ---------------------------------------------------------------------------------------------------------------------------------
class _Log(list):
    pass


class _FakeEvent:
    def __init__(self, log, name):
        self.log, self.name = log, name

    def wait(self, stream=None):
        self.log.append((f"{self.name}.wait",))

    def synchronize(self):
        self.log.append((f"{self.name}.synchronize",))

    def record(self, stream=None):
        self.log.append((f"{self.name}.record",))


class _FakeStream:
    cuda_stream = 0x77

    def __init__(self, log):
        self.log = log

    def wait_event(self, ev):
        self.log.append(("d2h.wait_event", ev.name))

    def synchronize(self):
        self.log.append(("d2h.synchronize",))


class _FakeRing:
    disabled = None

    def __init__(self, log, fm=None):
        self.log, self.fm, self.n = log, fm, 0

    def arm(self, stream):
        self.n += 1
        # the copy must have landed in the (CPU) mirror before the word is queued behind it
        mirror = None if self.fm is None else self.fm.new_seq_lens_cpu_pinned.clone()
        self.log.append(("ring.arm", stream, None if mirror is None else bool(torch.equal(mirror, self.fm.new_seq_lens_buf))))
        return self.n

    def wait(self, want, key, event, pinned=None, idx=None):
        self.log.append(("ring.wait", want, key, event.name, None if idx is None else tuple(int(i) for i in idx)))
        return "spin"


def _future_map(log, pool=16):
    from flliper.srt.managers import overlap_utils as ou

    fm = ou.FutureMap.__new__(ou.FutureMap)
    fm.device = torch.device("cpu")
    fm.needs_cpu_seq_lens = True
    fm.req_pool_size = pool
    fm.max_context_len = 1 << 20
    fm._publish_fresh = True
    fm.new_seq_lens_buf = torch.randint(100, 5000, (pool,), generator=torch.Generator().manual_seed(3), dtype=torch.int64)
    fm.new_seq_lens_cpu_pinned = torch.full((pool,), -1, dtype=torch.int64)
    fm.fwd_prepare_d2h_stream = _FakeStream(log)
    fm.publish_ready = _FakeEvent(log, "publish_ready")
    fm._seq_lens_d2h_done = _FakeEvent(log, "d2h_done")
    return fm


def _batch(idx):
    t = torch.tensor(idx, dtype=torch.int64)
    return SimpleNamespace(spec_info=SimpleNamespace(future_indices=t.clone(), nxt_kv_lens_cpu=torch.tensor([9] * len(idx))),
                           req_pool_indices_cpu=t.clone(), seq_lens=None, seq_lens_cpu="SEEDED", seq_lens_sum=-1)


def test_deferred_read_queues_the_word_after_the_copy_and_before_the_event(monkeypatch):
    from flliper.srt.managers import overlap_utils as ou
    from flliper.srt.managers import pdflip_d_hostgap as dg

    monkeypatch.setattr(ou, "_DEBUG_ASSERT", False)
    log = _Log()
    fm = _future_map(log)
    fm._len_ring = _FakeRing(log, fm)
    b = _batch([3, 9])
    pending = fm.resolve_seq_lens_cpu(b, defer=True)
    assert isinstance(pending, dg.PendingSeqLensCpu)
    names = [e[0] for e in log]
    assert names == ["publish_ready.wait", "d2h.wait_event", "ring.arm", "d2h_done.record"], log
    assert log[2] == ("ring.arm", 0x77, True)  # on the D2H stream, the copy already in the mirror
    assert b.seq_lens_cpu is None
    pending.complete(b)
    assert log[-1] == ("ring.wait", 1, 2, "d2h_done", (3, 9))  # the word, the batch size as the key, the event as the fallback
    assert ("d2h_done.synchronize",) not in log
    assert b.seq_lens_cpu.tolist() == fm.new_seq_lens_buf[[3, 9]].tolist()
    assert b.seq_lens_sum == int(fm.new_seq_lens_buf[[3, 9]].sum())
    n = len(log)
    pending.complete(b)  # idempotent: no second wait
    assert len(log) == n


def test_upfront_read_waits_on_the_word_and_debug_asserts_keep_the_stream_sync(monkeypatch):
    from flliper.srt.managers import overlap_utils as ou

    monkeypatch.setattr(ou, "_DEBUG_ASSERT", False)
    log = _Log()
    fm = _future_map(log)
    fm._len_ring = _FakeRing(log, fm)
    b = _batch([1, 4, 6])
    assert fm.resolve_seq_lens_cpu(b) is None
    names = [e[0] for e in log]
    assert names == ["publish_ready.wait", "d2h.wait_event", "ring.arm", "d2h_done.record", "ring.wait"], log
    assert log[-1] == ("ring.wait", 1, 3, "d2h_done", (1, 4, 6)) and ("d2h.synchronize",) not in log
    assert b.seq_lens_cpu.tolist() == fm.new_seq_lens_buf[[1, 4, 6]].tolist()
    # without a ring (switched off / no CUDA) the old stream sync, byte for byte the same result
    log2 = _Log()
    fm2 = _future_map(log2)
    fm2._len_ring = False
    b2 = _batch([1, 4, 6])
    fm2.resolve_seq_lens_cpu(b2)
    assert [e[0] for e in log2] == ["publish_ready.wait", "d2h.wait_event", "d2h.synchronize"]
    assert b2.seq_lens_cpu.tolist() == b.seq_lens_cpu.tolist() and b2.seq_lens_sum == b.seq_lens_sum


def test_pending_without_a_ring_syncs_its_event():
    from flliper.srt.managers import pdflip_d_hostgap as dg

    log = _Log()
    pinned = torch.tensor([5, 6, 7, 8], dtype=torch.int64)
    p = dg.PendingSeqLensCpu(pinned, _FakeEvent(log, "ev"), torch.tensor([1, 3]))
    b = SimpleNamespace(seq_lens_cpu=None, seq_lens_sum=None)
    p.complete(b)
    assert log == [("ev.synchronize",)] and b.seq_lens_cpu.tolist() == [6, 8] and b.seq_lens_sum == 14
    p2 = dg.PendingSeqLensCpu(pinned, _FakeEvent(log, "ev2"), torch.tensor([0]), ring=_FakeRing(log), want=0)
    p2.complete(SimpleNamespace(seq_lens_cpu=None, seq_lens_sum=None))
    assert log[-1] == ("ev2.synchronize",)  # want 0 (the arm failed) = the event


def test_make_len_ring_off_cpu_and_unavailable(monkeypatch, caplog):
    from flliper.srt.managers import overlap_utils as ou

    assert ou._make_len_ring(torch.device("cpu")) is None
    monkeypatch.setattr(ou, "_is_cuda", True)
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_RING", "0")
    assert ou._make_len_ring("cuda:0") is None
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_RING", "1")

    def boom(dev):
        raise rl.RoundLoopUnavailable("no libcuda here")

    monkeypatch.setattr(rl.LenRing, "for_device", classmethod(lambda cls, dev: boom(dev)))
    with caplog.at_level("WARNING"):
        assert ou._make_len_ring("cuda:0") is None
    assert "stage=ring unavailable" in caplog.text
    fm = SimpleNamespace(device="cpu")
    assert ou._len_ring_for(fm) is None and fm._len_ring is False  # decided once per map


def test_switch_defaults_on():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_CXXLOOP_RING.get() is True
    assert float(envs.FLLIPER_FORMHP_CXXLOOP_RING_HOLD_US.get()) == 400.0
    cfg = rl.lenwait_cfg()
    assert cfg["hold_ns"] == 400_000 and cfg["margin_ns"] == 150_000 and cfg["pct"] == 10 and cfg["min_periods"] == 4
