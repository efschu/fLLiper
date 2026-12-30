# SPDX-License-Identifier: Apache-2.0
"""formhp-idleloop-1112: the 3080 peer's idle wait driven by the host's EVENTS (formhp_peerwake) instead of a release timer and a 0.2 ms poll.

The wiring under test (transport itself: test_formhp_peerwake_1112.py):
  * IdleSleeper rings IDLE once when its own ladder leaves the 1 ms rung and BUSY once at the first iteration with work (the host scheduler's idle edge)
  * the control publish rings CTRL after the record is in every inbox
  * the peer: the armed round is released by the IDLE EVENT (IdleSpinWatchdog.release_idle, from the reader thread), no 0.5 s timer while the wake is
    complete; the host idle -> the peer does not arm at all and its classic wait BLOCKS; BUSY arms; CTRL applies and blocks again; the host's EOF = back to
    the old timer and the poll loop, named
Every docstring names the MUTANT that turns the test red.
"""
from __future__ import annotations

import ctypes
import inspect
import os
import threading
import time
import types
import uuid

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_peer_graph as PG  # noqa: E402
from flliper.srt import formhp_peerwake as W  # noqa: E402
from flliper.srt import formhp_worker_forward as FW  # noqa: E402


@pytest.fixture(autouse=True)
def _clean():
    W.reset_for_tests()
    yield
    W.reset_for_tests()


def _until(cond, secs=3.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < secs:
        if cond():
            return True
        time.sleep(0.005)
    return False


class _Rec:
    def __init__(self):
        self.codes = []

    def ring(self, code):
        self.codes.append(code)
        return 1

    def announce(self):
        pass


def _wake(rank=1):
    """A real listener + a real ringer with BOTH edges announced and the host's state IDLE."""
    key = uuid.uuid4().hex[:16]
    W.register_capability(W.CAPS_ALL)
    pw = W.PeerWake(key, rank)
    assert pw.start()
    W._PEER = pw
    rg = W.PeerRinger(key, [rank])
    return pw, rg


# ------------------------------------------------------------------------------------------------------------------------------ host: IdleSleeper
def _sleeper(ring=True):
    from flliper.srt.managers.scheduler_components import idle_sleeper as S

    sl = S.IdleSleeper(sockets=[])
    sl.poller = types.SimpleNamespace(poll=lambda ms: [])   # no real poll: the ladder is a count
    if ring:
        sl.enable_peer_ring()   # what dispatch_event_loop does for the normal / overlap loop
    return S, sl


def test_1_idle_sleeper_rings_idle_once_after_the_ladder_and_busy_once_at_the_next_work(monkeypatch):
    """IDLE exactly once when idle_ticks first exceeds IDLE_RING_AFTER_TICKS, nothing before, nothing again; BUSY exactly once at reset. MUTANT: ring at tick 1 / every tick,
    BUSY at every reset, no IDLE-sent state."""
    rec = _Rec()
    monkeypatch.setattr(W, "_RINGER", rec)
    S, sl = _sleeper()
    for _ in range(S.IDLE_RING_AFTER_TICKS):
        sl.maybe_sleep()
    assert rec.codes == []
    sl.maybe_sleep()
    assert rec.codes == [W.CODE_IDLE]
    for _ in range(50):
        sl.maybe_sleep()
    assert rec.codes == [W.CODE_IDLE]
    sl.reset()
    assert rec.codes == [W.CODE_IDLE, W.CODE_BUSY]
    sl.reset()
    sl.reset()
    assert rec.codes == [W.CODE_IDLE, W.CODE_BUSY]
    for _ in range(S.IDLE_RING_AFTER_TICKS + 1):
        sl.maybe_sleep()
    assert rec.codes == [W.CODE_IDLE, W.CODE_BUSY, W.CODE_IDLE]


def test_2_no_busy_ring_for_a_gap_that_never_reached_the_idle_rung(monkeypatch):
    """A short gap between two batches (ticks below the rung) rings nothing at all. MUTANT: BUSY on every reset."""
    rec = _Rec()
    monkeypatch.setattr(W, "_RINGER", rec)
    S, sl = _sleeper()
    for _ in range(10):
        sl.maybe_sleep()
    sl.reset()
    assert rec.codes == []


def test_3_idle_sleeper_announces_the_idle_edge_capability_only_when_the_loop_enables_it(monkeypatch):
    """Review A1: ``enable_peer_ring`` (the normal / overlap loop's entry) registers CAP_IDLE; a sleeper nobody enabled (PP / disagg / pdmux / multiplex loop) registers
    nothing and rings nothing, whatever its ladder does. MUTANT: registration at construction / rings without the enable."""
    rec = _Rec()
    monkeypatch.setattr(W, "_RINGER", rec)
    S, sl = _sleeper(ring=False)
    assert not W.registered_caps() & W.CAP_IDLE
    for _ in range(S.IDLE_RING_AFTER_TICKS + 5):
        sl.maybe_sleep()
    sl.reset()
    assert rec.codes == []
    sl.enable_peer_ring()
    assert W.registered_caps() & W.CAP_IDLE


def test_3b_the_dispatch_enables_the_ring_only_for_the_plain_loops_and_says_so_in_the_enter_line():
    """Source pin: dispatch_event_loop enables the ring under (NULL disagg, no pdmux, no PP, no mlx overlap) and EVENT-LOOP-ENTER carries peerwake_idle_ring=. MUTANT: the
    condition drops a loop kind / the line lacks the field."""
    from flliper.srt.managers import scheduler as SC

    src = inspect.getsource(SC.dispatch_event_loop)
    cond = src[src.index("_peer_ring = ("): src.index("if _peer_ring:")]
    for tok in ("DisaggregationMode.NULL", "enable_pdmux", "pp_size > 1", "enable_overlap_mlx"):
        assert tok in cond, tok
    assert "enable_peer_ring()" in src and "peerwake_idle_ring=%s" in src
    assert src.index("enable_peer_ring()") < src.index("EVENT-LOOP-ENTER") < src.index("scheduler.event_loop_normal()")


def test_3c_queued_work_without_a_batch_is_an_idle_edge_and_the_next_batch_rings_busy(monkeypatch):
    """Review A3: NOBATCH_RING_AFTER_TICKS consecutive reset(no_batch=True) calls ring IDLE once (and name it once in the log); a short no-batch gap rings nothing; the next
    reset() (a batch runs) rings BUSY. MUTANT: no edge (the armed spin holds for the whole state) / BUSY missing / rings every iteration."""
    rec = _Rec()
    monkeypatch.setattr(W, "_RINGER", rec)
    S, sl = _sleeper()
    for _ in range(S.NOBATCH_RING_AFTER_TICKS):
        sl.reset(no_batch=True)
    assert rec.codes == []
    sl.reset(no_batch=True)
    assert rec.codes == [W.CODE_IDLE]
    for _ in range(100):
        sl.reset(no_batch=True)
    assert rec.codes == [W.CODE_IDLE]
    sl.reset()
    assert rec.codes == [W.CODE_IDLE, W.CODE_BUSY]
    for _ in range(S.NOBATCH_RING_AFTER_TICKS - 1):   # a batch in between restarts the count
        sl.reset(no_batch=True)
    sl.reset()
    sl.reset(no_batch=True)
    assert rec.codes == [W.CODE_IDLE, W.CODE_BUSY]


def test_3d_the_scheduler_reports_queued_work_without_a_batch_to_the_sleeper():
    """Source pin: the not-fully-idle branch of Scheduler.on_idle calls ``idle_sleeper.reset(no_batch=True)``. MUTANT: plain reset() there (the edge never counts)."""
    from flliper.srt.managers import scheduler as SC

    src = inspect.getsource(SC.Scheduler.on_idle)
    assert "idle_sleeper.reset(no_batch=True)" in src


# ------------------------------------------------------------------------------------------------------------------------------ host: control publish
def test_4_the_control_publish_rings_ctrl_after_the_record_is_in_every_inbox(monkeypatch):
    """HostControl.send (``_put_out``) calls ``_ring_ctrl(want)`` AFTER the loop that writes the inbox flag of every peer. MUTANT: the ring before the writes / not called."""
    from flliper.srt.layers.moe import formhp_control as C

    assert "self._put_out(" in inspect.getsource(C.HostControl.send)
    src = inspect.getsource(C.HostControl._put_out)
    i_write = src.index("self.ex._write_flag(peer, lay.inbox_flag, want)")
    i_ring = src.index("_ring_ctrl(want)")
    assert i_ring > i_write
    assert "_announce_ctrl_edge()" in inspect.getsource(C.HostControl.__init__)   # review A2: announced where the publisher is made
    W.reset_for_tests()
    assert not W.registered_caps() & W.CAP_CTRL
    C._announce_ctrl_edge()
    assert W.registered_caps() & W.CAP_CTRL
    rec = _Rec()
    monkeypatch.setattr(W, "_RINGER", rec)
    C._ring_ctrl()
    assert rec.codes == [W.CODE_CTRL]
    monkeypatch.setattr(W, "ring_ctrl", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    C._ring_ctrl()    # swallowed: the publish never fails on a wake


# ------------------------------------------------------------------------------------------------------------------------------ peer: the watchdog's event release
def _wd(started=0):
    mir = (ctypes.c_uint64 * 1)()
    st = (ctypes.c_uint64 * 1)(started)
    wd = PG.IdleSpinWatchdog(ctypes.addressof(mir), ctypes.addressof(st), stuck_s=5.0, start=False)
    return wd, mir, st


def test_5_release_idle_stores_the_soft_idle_word_once_and_only_for_an_unstarted_armed_round():
    """Not armed -> nothing; armed and unstarted -> soft IDLE word, released_by 'bell'; a second call -> False; a STARTED round (started word == want) is never
    released; a new arm re-opens it. MUTANT: store without the started check / without the armed check / twice."""
    wd, mir, st = _wd()
    assert wd.release_idle() is False and mir[0] == 0
    wd.arm(4, 123, 5)
    assert wd.release_idle() is True
    assert mir[0] == PG.soft_word(PG.SOFT_IDLE, 123) and wd.released_by == "bell"
    mir[0] = 0
    assert wd.release_idle() is False and mir[0] == 0
    wd.arm(5, 124, 6)
    st[0] = 6      # layer 0 consumed a request
    assert wd.release_idle() is False and mir[0] == 0
    st[0] = 0
    assert wd.release_idle() is True and mir[0] == PG.soft_word(PG.SOFT_IDLE, 124)


def test_6_the_idle_event_reaches_the_watchdog_through_the_wake_reader():
    """IDLE over the socket -> the reader thread calls the hook the runtime installed in _idle_watchdog() -> the armed spin is released with no tick. MUTANT: the hook
    is not installed / the reader does not call it."""
    pw, rg = _wake()
    wd, mir, st = _wd()
    rt = object.__new__(PG.FormhpPeerGraphRuntime)
    rt.mirror = types.SimpleNamespace(ptr=ctypes.addressof(mir))
    rt.started_ptr = ctypes.addressof(st)
    rt.exchange = types.SimpleNamespace(rank=1)
    got = rt._idle_watchdog()
    assert got is not None and pw.on_idle is not None
    got.close()
    real = got
    real.arm(2, 77, 3)
    rg.ring(W.CODE_IDLE)
    assert _until(lambda: real.released_by == "bell")
    pw.close()


def test_7_the_idle_release_has_no_timer_while_the_wake_is_complete():
    """_idle_release_due: wake complete + watchdog present -> never by time; no wake / wake not complete / no watchdog -> the old rule. MUTANT: the timer stays with a
    complete wake, or the wake is trusted without a watchdog (no event hook = nothing would ever release)."""
    rt = object.__new__(PG.FormhpPeerGraphRuntime)
    rt.idle_release_s = 0.5
    assert rt._idle_release_due(10.0, 0.0) is True                 # no wake at all: the old timer
    assert rt._idle_release_due(0.2, 0.0) is False
    pw, rg = _wake()
    rg.ring(W.CODE_BUSY)
    assert _until(lambda: pw.armed)
    rt._idle_wd = None
    assert rt._idle_release_due(10.0, 0.0) is True                 # armed but no watchdog: the timer stays the only release
    rt._idle_wd = object()
    assert rt._idle_release_due(10.0, 0.0) is False                # armed + watchdog: events only
    pw.close()


def test_8_an_idle_that_came_before_the_arm_is_applied_at_the_arm():
    """IDLE rung while no round is armed finds nothing to release; ``_release_if_idle_signalled`` right after the arm closes that window. MUTANT: not called after the
    arm / ignores the state."""
    pw, rg = _wake()
    rg.ring(W.CODE_IDLE)
    assert _until(lambda: pw.idle_signalled())
    wd, mir, st = _wd()
    rt = object.__new__(PG.FormhpPeerGraphRuntime)
    wd.arm(1, 9, 2)
    rt._release_if_idle_signalled(wd)
    assert wd.released_by == "bell" and mir[0] == PG.soft_word(PG.SOFT_IDLE, 9)
    src = inspect.getsource(PG.FormhpPeerGraphRuntime._run_cpp)
    assert src.index("self._release_if_inflight_done(wd)") < src.index("self._release_if_idle_signalled(wd)")
    pw.close()


def test_9_the_host_idle_means_no_arming_at_all():
    """serve_round_prearmed (C++ driver) returns "classic" without calling _serve_cpp when the host said IDLE and no BUSY since; with BUSY it arms. MUTANT: arms anyway."""
    pw, rg = _wake()
    rt = object.__new__(PG.FormhpPeerGraphRuntime)
    called = []
    rt._serve_cpp = lambda **kw: called.append(kw) or 5
    rt.loop = object()
    rt.prearm_ok = True
    rt.peer = types.SimpleNamespace(_cursor=types.SimpleNamespace(next_layer=0, broken=None, round=3))
    rg.ring(W.CODE_IDLE)
    assert _until(lambda: pw.idle_signalled())
    assert rt.serve_round_prearmed(lambda: False) == "classic" and called == []
    rg.ring(W.CODE_BUSY)
    assert _until(lambda: pw.busy)
    assert rt.serve_round_prearmed(lambda: False) == 5 and len(called) == 1
    pw.close()


# ------------------------------------------------------------------------------------------------------------------------------ peer: the classic wait
class _Ctr:
    def __init__(self):
        self.sleeps = 0
        self.t = time

    def monotonic(self):
        return time.monotonic()

    def sleep(self, s):
        import traceback

        self.sleeps += 1
        self.where = getattr(self, "where", None) or "".join(traceback.format_stack(limit=4)[:-1])
        time.sleep(min(s, 0.001))


def _peer(monkeypatch, graph, pending=lambda: False):
    ctr = _Ctr()
    monkeypatch.setattr(FW, "time", ctr)
    monkeypatch.setattr(FW, "_peer_request_pending", lambda *a, **k: pending())
    monkeypatch.setattr(FW, "_pf2b_detached_round", lambda rt: None)
    rt = object.__new__(FW.FormhpPeerRuntime)
    rt._cursor = types.SimpleNamespace(layers=2, next_layer=0, round=0, broken=None)
    rt.graph = graph
    rt.lanes = None
    rt.cold = None
    rt.control = None
    rt.idle_poll_s = 2e-4
    rt.deadline_s = 10.0
    rt.rounds_served = 0
    rt.exchange = types.SimpleNamespace(rank=1)
    rt.apply_ctrl_calls = 0

    def apply_control():
        rt.apply_ctrl_calls += 1
        return 0

    rt.apply_control = apply_control
    rt._lane_serve = lambda fn, stop: fn()
    rt._serve_rest = lambda L: 42
    return rt, ctr


class _G:
    prearm_ok = True

    def __init__(self, results):
        self.results = list(results)
        self.calls = 0

    def serve_round_prearmed(self, stop):
        self.calls += 1
        return self.results.pop(0) if self.results else "classic"


def _run(rt, stop):
    box = {}

    def go():
        box["r"] = rt.serve_round(stop)

    th = threading.Thread(target=go, daemon=True)
    th.start()
    return th, box


def test_10_idle_host_blocks_the_classic_wait_without_polling_and_busy_arms(monkeypatch):
    """The wake is complete and the host IDLE: after the pre-armed branch answers "classic" the loop BLOCKS (no time.sleep at all); a BUSY brings the pre-armed branch
    back and its served round is returned. MUTANT: the loop keeps sleeping/polling (sleeps > 0), or BUSY does not re-enter the armed branch."""
    pw, rg = _wake()
    g = _G(["classic", 7])
    rt, ctr = _peer(monkeypatch, g)
    rg.ring(W.CODE_IDLE)
    assert _until(lambda: pw.idle_signalled())
    th, box = _run(rt, lambda: False)
    time.sleep(0.4)
    assert th.is_alive() and ctr.sleeps == 0 and g.calls == 1, (ctr.sleeps, g.calls)
    rg.ring(W.CODE_BUSY)
    th.join(3)
    assert not th.is_alive() and box["r"] == 7 and g.calls == 2 and ctr.sleeps == 0
    pw.close()


def test_11_a_control_record_wakes_the_blocked_peer_to_apply_it_and_it_blocks_again(monkeypatch):
    """CTRL: the loop top runs apply_control once more and the peer is blocked again (no sleep). MUTANT: CTRL ignored (apply_control never re-run) or the peer returns."""
    pw, rg = _wake()
    g = _G(["classic"])
    rt, ctr = _peer(monkeypatch, g)
    rg.ring(W.CODE_IDLE)
    assert _until(lambda: pw.idle_signalled())
    flag = [False]
    th, box = _run(rt, lambda: flag[0])
    time.sleep(0.3)
    n0 = rt.apply_ctrl_calls
    rg.ring(W.CODE_CTRL)
    assert _until(lambda: rt.apply_ctrl_calls > n0)
    time.sleep(0.2)
    assert th.is_alive() and ctr.sleeps == 0 and "r" not in box
    flag[0] = True       # end the thread: a lingering one would keep polling through the NEXT test's patched clock (it did: a flaky sleeps count)
    pw.close()
    th.join(3)
    assert not th.is_alive()


def test_12_the_hosts_eof_puts_the_peer_back_on_the_old_poll_loop_and_stop_ends_it(monkeypatch):
    """The ringer's connections close while the peer is blocked: it wakes, armed is False, it falls back to the old short sleep (sleeps > 0) and ends on stop(). MUTANT:
    EOF does not wake the blocked peer (it would never see stop())."""
    pw, rg = _wake()
    g = _G(["classic"])
    rt, ctr = _peer(monkeypatch, g)
    rg.ring(W.CODE_IDLE)
    assert _until(lambda: pw.idle_signalled())
    flag = [False]
    th, box = _run(rt, lambda: flag[0])
    time.sleep(0.3)
    assert th.is_alive() and ctr.sleeps == 0, getattr(ctr, "where", None)
    for s in list(rg._socks.values()):
        s.close()
    assert _until(lambda: ctr.sleeps > 0, 3), "the peer did not wake on the EOF"
    flag[0] = True
    th.join(3)
    assert not th.is_alive() and box["r"] is None
    pw.close()


def test_13_without_a_complete_wake_the_loop_is_the_old_poll_loop(monkeypatch):
    """No wake at all: the request shows up after a few polls; the loop slept (sleeps > 0) and served through _serve_rest. MUTANT: the loop blocks without a wake."""
    n = [0]

    def pending():
        n[0] += 1
        return n[0] > 5

    rt, ctr = _peer(monkeypatch, _G(["classic"]), pending)
    th, box = _run(rt, lambda: False)
    th.join(3)
    assert not th.is_alive() and box["r"] == 42 and ctr.sleeps >= 4


def test_14_the_kick_is_cleared_before_the_checks_and_waited_on_after_them():
    """Source order of the no-lost-wake pattern in serve_round's classic loop: the waiter's own mark < apply_control < _peer_request_pending < stop() < wait_change(mark).
    MUTANT: the mark after the checks (an event in between would be eaten)."""
    src = inspect.getsource(FW.FormhpPeerRuntime.serve_round)
    i = [src.index(x) for x in ("_mark = _pw.mark()", "n_ctrl += _got", "_peer_request_pending(self.exchange", "if stop is not None and stop():", "_pw.wait_change(_mark)")]
    assert i == sorted(i), i


def test_15_serve_forever_binds_the_listener_before_the_first_round(monkeypatch):
    """serve_forever calls ensure_peer(rank) first: a ringer can connect before any round. MUTANT: not bound (the host's first connect is refused)."""
    key = uuid.uuid4().hex[:16]
    monkeypatch.setenv("FLLIPER_FORMHP_SHM_DIR", "/dev/shm/t-" + key)
    monkeypatch.setenv("FLLIPER_BOOT_TAG", key)
    rt = object.__new__(FW.FormhpPeerRuntime)
    rt.pf_cpp = False
    rt.lanes = None
    rt.exchange = types.SimpleNamespace(rank=3)
    rt.serve_round = lambda stop=None: None
    rt.rounds_served = 0
    assert rt.serve_forever(lambda: True) == 0
    pw = W.peer_wake()
    assert pw is not None and pw.rank == 3
    W.register_capability(W.CAPS_ALL)
    rg = W.PeerRinger(W.wake_key(), [3])
    assert rg.ring(W.CODE_IDLE) == 1 and _until(lambda: pw.idle_signalled())
    pw.close()
