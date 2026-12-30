# SPDX-License-Identifier: Apache-2.0
"""formhp-idleloop-1112, step E: the armed round's engine wait has NO PERIOD when the host's wake is complete (``FormhpPeerGraphRuntime._run_cpp_wait_events``).

Before: ``lp.wait(liveness_every_s)`` -- a 2 ms tick that checked liveness, stop(), the ack release, the idle timer, the deadline and the guard. Now, with the wake complete:
  * an idle armed round waits for ever and ends by an EVENT: the request on the device, the host's IDLE (``release_idle``) or EOF (``_wake_closed``) from the wake's reader
    thread, a swap job's completion, the kernel's control event
  * a round with a visible request keeps its two real deadlines as ONE wait on the remainder each (never a period)
  * the IdleSpinWatchdog (a beat + a timed wake) sleeps without a timeout in event mode: its beat is the tick that no longer exists
  * the case the watchdog covered -- the poll thread stuck in a CUDA call while a lane P kernel's LAZY module load waits for the context to drain behind the idle spin --
    is excluded at the source: ``serve_forever`` runs ``warm_gate`` (the prefill library is loaded) BEFORE lane P starts and before the first serving round. What is left after
    that, a first-time lazy load of any OTHER kernel launched beside the armed spin, is no longer released by a beat; it shows only as the host's PeerDeadline.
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


def _wake(rank=1):
    key = uuid.uuid4().hex[:16]
    W.register_capability(W.CAPS_ALL)
    pw = W.PeerWake(key, rank)
    assert pw.start()
    W._PEER = pw
    rg = W.PeerRinger(key, [rank])
    rg.ring(W.CODE_BUSY)
    assert _until(lambda: pw.armed)
    return pw, rg


class _Res:
    status = 2


class _Lp:
    """The engine's wait: scripted results for finite waits; a wait without a period polls the mirror word (a test stand-in for the arm kernel leaving)."""

    def __init__(self, mirror, script=None):
        self.mirror, self.script, self.calls = mirror, list(script or []), []

    def wait(self, t):
        self.calls.append(t)
        if self.script:
            return self.script.pop(0)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 8.0:     # a test net only: a mutant that never releases must not hang the session
            if self.mirror[0] != 0:
                return _Res()
            time.sleep(0.002)
        return _Res()

    def stats(self):
        return {}


def _rt(mir, st):
    rt = object.__new__(PG.FormhpPeerGraphRuntime)
    rt.clock_fn = time.monotonic
    rt.deadline_s = 2.0
    rt.guard_s = 1.0
    rt.mirror = types.SimpleNamespace(ptr=ctypes.addressof(mir))
    rt.started_ptr = ctypes.addressof(st)
    rt.exchange = types.SimpleNamespace(rank=1, geometry=types.SimpleNamespace(host_rank=0))
    rt.layers = 2
    rt.peer = types.SimpleNamespace(lanes=None)
    rt.idle_ctrl_event = (32, 1)
    return rt


def _bufs():
    return (ctypes.c_uint64 * 1)(), (ctypes.c_uint64 * 1)()


def _run(fn):
    box = {}

    def go():
        box["r"] = fn()

    th = threading.Thread(target=go, daemon=True)
    th.start()
    return th, box


def test_1_an_idle_armed_round_waits_without_a_period_and_the_host_idle_ends_it():
    """Exactly ONE lp.wait with the no-period constant, no further wait while idle (the old loop would have called lp.wait every 2 ms); the host's IDLE (reader thread ->
    release_idle) stores the soft IDLE word and the round ends; the watchdog in event mode did NOT fire on its beat. MUTANT: the events method waits with a period; the
    watchdog ignores the event flag and fires after stuck_s."""
    pw, rg = _wake()
    mir, st = _bufs()
    rt = _rt(mir, st)
    wd = PG.IdleSpinWatchdog(ctypes.addressof(mir), ctypes.addressof(st), stuck_s=0.05, start=True)
    rt._idle_wd = wd
    pw.on_idle = lambda: wd.release_idle("bell")
    wd.arm(1, 7, 2, event=True)
    lp = _Lp(mir)
    th, box = _run(lambda: rt._run_cpp_wait_events(lp, 1, time.monotonic(), idle=True, live=None, host=0, seq0=7, want=2))
    time.sleep(0.4)                                   # eight stuck_s: the old beat would have fired long ago
    assert th.is_alive() and lp.calls == [PG.LOOP_WAIT_FOREVER_S] and wd.released_by is None and mir[0] == 0
    rg.ring(W.CODE_IDLE)
    th.join(3)
    assert not th.is_alive() and mir[0] == PG.soft_word(PG.SOFT_IDLE, 7) and wd.released_by == "bell"
    assert lp.calls == [PG.LOOP_WAIT_FOREVER_S] and box["r"][0] is None
    wd.close()
    pw.close()


def test_2_the_hosts_eof_ends_an_idle_armed_round_with_soft_idle_and_names_it():
    """EOF of the wake connection: the reader calls _wake_closed, which stores soft IDLE (nothing consumed) and the round returns with ``gone`` naming the connection.
    MUTANT: the hook is not installed / EOF releases nothing (the wait would never end)."""
    pw, rg = _wake()
    mir, st = _bufs()
    rt = _rt(mir, st)
    rt._idle_wd = None
    rt._cpp_round = (7, 2, True)
    rt._hook_wake_closed()
    assert pw.on_closed is not None
    lp = _Lp(mir)
    th, box = _run(lambda: rt._run_cpp_wait_events(lp, 1, time.monotonic(), idle=True, live=None, host=0, seq0=7, want=2))
    time.sleep(0.2)
    assert th.is_alive()
    for s in list(rg._socks.values()):
        s.close()
    th.join(3)
    assert not th.is_alive() and mir[0] == PG.soft_word(PG.SOFT_IDLE, 7)
    gone, res = box["r"]
    assert gone is None, "a soft release (an idle round that consumed nothing) invents no reason: a clean host exit must end EXITED, not ERROR"
    assert rt._wake_gone == "soft"
    pw.close()


def test_3_the_hosts_eof_in_a_started_round_stores_the_hard_peer_gone_word():
    """Started word == want (layer 0 consumed the request): the in-round waits must leave at once, so EOF stores the hard PEER_GONE word, not a soft one. MUTANT: soft word
    for a started round / no started check."""
    pw, rg = _wake()
    mir, st = _bufs()
    rt = _rt(mir, st)
    rt._idle_wd = None
    rt._cpp_round = (7, 2, True)
    st[0] = 2
    rt._hook_wake_closed()
    lp = _Lp(mir)
    th, box = _run(lambda: rt._run_cpp_wait_events(lp, 1, time.monotonic(), idle=True, live=None, host=0, seq0=7, want=2))
    time.sleep(0.2)
    for s in list(rg._socks.values()):
        s.close()
    th.join(3)
    assert not th.is_alive()
    assert mir[0] == PG.D.abort_word(PG.C["FORMHP_ABORT_PEER_GONE"], PG.C["FORMHP_PARTICIPANT_HOST"], 7)
    assert rt._wake_gone == "hard" and box["r"][0] is not None and "wake connection" in box["r"][0]   # a round cut off in flight is named
    pw.close()


def test_4_a_visible_request_keeps_its_two_deadlines_as_single_waits_on_the_remainder():
    """Not idle: ONE wait on (deadline_s - elapsed); on its timeout and no start the DEADLINE_REQ word and ONE wait of guard_s; started: ONE wait of guard_s, then HOST_RELEASE
    and ONE more; both silent -> FormhpPeerDeadline. Never more than these waits. MUTANT: a periodic wait / the deadline restarts each time / no raise."""
    mir, st = _bufs()
    rt = _rt(mir, st)
    t0 = time.monotonic()
    lp = _Lp(mir, [None, _Res()])
    gone, res = rt._run_cpp_wait_events(lp, 1, t0, idle=False, live=None, host=0, seq0=7, want=2)
    assert len(lp.calls) == 2 and 1.5 < lp.calls[0] <= 2.0 and lp.calls[1] == 1.0
    assert mir[0] == PG.D.abort_word(PG.C["FORMHP_ABORT_DEADLINE_REQ"], PG.C["FORMHP_PARTICIPANT_HOST"], 7)
    mir[0] = 0
    st[0] = 2
    lp = _Lp(mir, [None, None, _Res()])
    rt._run_cpp_wait_events(lp, 1, time.monotonic(), idle=False, live=None, host=0, seq0=7, want=2)
    assert len(lp.calls) == 3 and lp.calls[1] == 1.0 and lp.calls[2] == 1.0
    assert mir[0] == PG.D.abort_word(PG.C["FORMHP_ABORT_HOST_RELEASE"], PG.C["FORMHP_WHO_WATCHDOG"], 7)
    st[0] = 0
    lp = _Lp(mir, [None, None])
    with pytest.raises(PG.FormhpPeerDeadline):
        rt._run_cpp_wait_events(lp, 1, time.monotonic(), idle=False, live=None, host=0, seq0=7, want=2)
    assert len(lp.calls) == 2


def test_5_event_mode_only_with_a_complete_wake_no_lanes_and_the_event_hooks():
    """No wake, a wake that is not armed, a failed lane P, an idle round without a watchdog or without the kernel's control event: the OLD tick loop, each with its NAMED
    reason. All present (lanes included): event mode. MUTANT: a condition dropped (e.g. the failed-lane check -> lane P's failure would wait for ever)."""
    mir, st = _bufs()
    rt = _rt(mir, st)
    wd = object()
    assert rt._event_mode(True, wd) is False                      # no wake at all
    pw, rg = _wake()
    assert rt._event_mode(True, wd) is True and rt._event_mode(False, None) is True
    assert rt._event_mode(True, None) is False                     # idle needs the watchdog hook
    rt.idle_ctrl_event = None
    assert rt._event_mode(True, wd) is False                       # idle needs the kernel's control event (the ack release is then an event)
    assert rt._event_mode(False, None) is True                     # a visible request does not
    rt.idle_ctrl_event = (32, 1)
    rt.peer = types.SimpleNamespace(lanes=types.SimpleNamespace(p_error=None, p_error_hooks={}))   # review: lanes are fine, lane P's failure is an event
    assert rt._event_mode(True, wd) is True and rt._event_mode(False, None) is True
    rt.peer.lanes.p_error = RuntimeError("lane P died")
    assert rt._event_mode_why(True, wd) == "lane P failed or lanes stopping" and rt._event_mode(False, None) is False
    pw.close()


def test_6_the_watchdog_in_event_mode_never_fires_on_a_beat():
    """arm(event=True): check() is False with a stale beat, and the thread has no timed wake; arm(event=False) still fires (the old net, byte-equal). MUTANT: event flag
    ignored."""
    mir, st = _bufs()
    wd = PG.IdleSpinWatchdog(ctypes.addressof(mir), ctypes.addressof(st), stuck_s=0.05, start=True)
    wd.arm(1, 5, 2, event=True)
    time.sleep(0.3)
    assert wd.check() is False and wd.released_by is None and mir[0] == 0
    wd.disarm()
    wd.arm(2, 6, 3)                       # the old mode
    assert _until(lambda: wd.released_by == "watchdog", 3.0)
    assert mir[0] == PG.soft_word(PG.SOFT_IDLE, 6)
    wd.close()


def test_7_warm_gate_runs_before_lane_p_and_before_the_first_round():
    """The watchdog's case (a lazy module load of the prefill library beside the idle spin) is excluded at the source: serve_forever's warm_gate comes BEFORE lanes.start_p and
    before the first serve_round. MUTANT: warm_gate after the lane start / after the first round."""
    src = inspect.getsource(FW.FormhpPeerRuntime.serve_forever)
    i_warm = src.index("warm_gate(")
    assert i_warm < src.index("lanes.start_p(") and i_warm < src.index("self.serve_round(")


def test_8_the_watchdog_is_armed_before_the_hook_target_and_one_state_check_follows():
    """Review (race): ``wd.arm`` (a FRESH released_by) comes BEFORE ``_cpp_round`` -- the hooks' target -- and ONE state check (``_release_if_wake_ended``) follows it; ``_wake_gone``
    is reset in ``_run_cpp`` before the target, not in the events method (the check may have set it). MUTANT: the target set before the arm (an EOF in between meets the
    previous round's stale released_by and stores nothing -> the idle round hangs, the peer stands as an orphan with its spin kernel)."""
    src = inspect.getsource(PG.FormhpPeerGraphRuntime._run_cpp)
    i = [src.index(x) for x in ("self._wake_gone = None", "self._hook_wake_closed()", "wd.arm(round_no, seq0, want, event=ev)", "self._cpp_round = (seq0, want, bool(idle))",
                                "self._release_if_wake_ended()")]
    assert i == sorted(i), i
    assert src.index("finally:") < src.rindex("self._cpp_round = None")
    assert "_wake_gone" not in inspect.getsource(PG.FormhpPeerGraphRuntime._run_cpp_wait_events).split('"""')[2].split("wg = getattr")[0]


def test_9_a_closed_hook_without_a_round_in_flight_does_nothing():
    """_wake_closed with no round: no word stored. MUTANT: stores anyway (a stale word would kill the next round)."""
    mir, st = _bufs()
    rt = _rt(mir, st)
    rt._cpp_round = None
    rt._wake_closed()
    assert mir[0] == 0


def test_10_the_event_wait_has_no_period_in_the_source():
    """The events method contains no liveness_every_s / period / sleep and the old loop is untouched. MUTANT: a period creeps into the events method."""
    import ast
    import textwrap

    fn = ast.parse(textwrap.dedent(inspect.getsource(PG.FormhpPeerGraphRuntime._run_cpp_wait_events))).body[0]
    fn.body = fn.body[1:]                     # the docstring talks about the period; the code must not use one
    code = ast.unparse(fn)
    for tok in ("liveness_every_s", "period", "sleep", "beat_now"):
        assert tok not in code, tok
    old = inspect.getsource(PG.FormhpPeerGraphRuntime._run_cpp_wait)
    assert "lp.wait(period)" in old


def test_11_a_stop_source_ends_an_idle_armed_round_and_turns_event_mode_off():
    """STOP / the held SIGTERM (``stop_pending``, reader thread -> ``_wake_stop``): an idle armed round that consumed nothing is released with soft IDLE, the round returns, and
    ``_event_mode`` is False from then on (the tick loop evaluates stop() and the hold's deadline); a round whose request is already taken is left alone. MUTANT: no hook /
    event mode ignores stop_pending -> the round waits for ever beside a pending stop."""
    pw, rg = _wake()
    mir, st = _bufs()
    rt = _rt(mir, st)
    rt._idle_wd = None
    rt._cpp_round = (7, 2, True)
    rt._hook_wake_closed()
    assert pw.on_stop is not None and rt._event_mode(True, object()) is True
    lp = _Lp(mir)
    th, box = _run(lambda: rt._run_cpp_wait_events(lp, 1, time.monotonic(), idle=True, live=None, host=0, seq0=7, want=2))
    time.sleep(0.2)
    assert th.is_alive()
    W.ring_stop(4, skip=0, key=pw.key)
    th.join(3)
    assert not th.is_alive() and mir[0] == PG.soft_word(PG.SOFT_IDLE, 7) and box["r"][0] is None
    assert pw.stop_pending and rt._event_mode(True, object()) is False and rt._event_mode(False, None) is False
    # a round whose request is taken (started word == want) is not touched
    mir[0] = 0
    st[0] = 2
    rt._wake_stop()
    assert mir[0] == 0
    pw.close()


class _FakeLoop:
    def __init__(self, mirror):
        self.lp = _Lp(mirror)

    def order(self):
        pass

    def submit(self, *a):
        return 0

    def wait(self, t):
        return self.lp.wait(t)

    def take_failed(self):
        return None

    def stats(self):
        return {}


def _run_cpp_rt(mir, st, wd):
    rt = _rt(mir, st)
    rt.loop = _FakeLoop(mir)
    rt._arm_words = lambda: (-1, 0, -1)
    rt.layers = 2
    rt.liveness_every_s = 0.002
    rt._idle_wd = wd
    rt._idle_watchdog = lambda: wd
    rt._release_if_inflight_done = lambda w: None
    rt.exchange = types.SimpleNamespace(rank=1, liveness=None, geometry=types.SimpleNamespace(host_rank=0))
    return rt


def test_12_an_eof_between_the_mode_check_and_the_arm_still_releases_the_idle_round():
    """Review race (reproduced on the test box): the watchdog still says released_by == "bell" from the PREVIOUS round; the host's EOF lands after the mode check and before ``wd.arm``
    (hooks find no round yet). The state check after the arm sees the wake gone and releases with soft IDLE. MUTANT: the old order (target set before the arm, no state check) --
    the stale released_by swallows the release, the round waits for ever."""
    pw, rg = _wake()
    mir, st = _bufs()
    wd = PG.IdleSpinWatchdog(ctypes.addressof(mir), ctypes.addressof(st), stuck_s=0.05, start=True)
    wd.released_by = "bell"          # stale: the previous round's release
    rt = _run_cpp_rt(mir, st, wd)
    real_arm = wd.arm

    def arm_after_eof(*a, **k):
        done = threading.Event()
        pw.hook("closed", "tail", done.set)           # runs AFTER the runtime's hook in the same chain: the hooks have finished when it fires
        for s_ in list(rg._socks.values()):
            s_.close()
        assert done.wait(3)                           # the reader thread ran the hooks (target-less in the new order, stale-blocked in the old one)
        real_arm(*a, **k)

    wd.arm = arm_after_eof
    th, box = _run(lambda: rt._run_cpp(2, 5, time.monotonic(), None, idle=True))
    th.join(5)
    assert not th.is_alive(), "the idle round waits for ever: the EOF was swallowed"
    assert mir[0] == PG.soft_word(PG.SOFT_IDLE, PG.seq_of(5, 0, 2)) and rt._wake_gone == "soft"
    wd.close()
    pw.close()


def test_13_a_stop_before_the_target_is_read_from_the_state_too():
    """The same window for a STOP: stop_pending set between the mode check and the target -> the state check releases the idle round. MUTANT: no state check for stop_pending."""
    pw, rg = _wake()
    mir, st = _bufs()
    wd = PG.IdleSpinWatchdog(ctypes.addressof(mir), ctypes.addressof(st), stuck_s=0.05, start=True)
    wd.released_by = "bell"
    rt = _run_cpp_rt(mir, st, wd)
    real_arm = wd.arm

    def arm_after_stop(*a, **k):
        done = threading.Event()
        pw.hook("stop", "tail", done.set)
        W.ring_stop(4, skip=0, key=pw.key)
        assert done.wait(3)
        real_arm(*a, **k)

    wd.arm = arm_after_stop
    th, box = _run(lambda: rt._run_cpp(2, 5, time.monotonic(), None, idle=True))
    th.join(5)
    assert not th.is_alive() and mir[0] == PG.soft_word(PG.SOFT_IDLE, PG.seq_of(5, 0, 2))
    wd.close()
    pw.close()


def test_14_lane_p_failing_is_an_event_for_the_waiting_round():
    """Lanes in event mode: ``PeerLanes._fire_p_error`` (lane P's thread, after p_error is set) runs the hooks the lane D runtime registered and pokes the wake: the idle armed round
    is released with soft IDLE. MUTANT: no hook registered / not fired -> the round waits beside a dead lane P."""
    from flliper.srt.layers.moe import formhp_lane as L

    pw, rg = _wake()
    mir, st = _bufs()
    rt = _rt(mir, st)
    rt._idle_wd = None
    lanes = types.SimpleNamespace(p_error=None, p_error_hooks={})
    rt.peer = types.SimpleNamespace(lanes=lanes)
    rt._cpp_round = (7, 2, True)
    rt._hook_wake_closed()
    assert id(rt) in lanes.p_error_hooks
    lp = _Lp(mir)
    th, box = _run(lambda: rt._run_cpp_wait_events(lp, 1, time.monotonic(), idle=True, live=None, host=0, seq0=7, want=2))
    time.sleep(0.2)
    assert th.is_alive()
    lanes.p_error = RuntimeError("lane P died")
    L.PeerLanes._fire_p_error(lanes)
    th.join(3)
    assert not th.is_alive() and mir[0] == PG.soft_word(PG.SOFT_IDLE, 7) and pw.stop_pending
    pw.close()


def test_15_two_runtimes_both_get_the_wake_hooks():
    """Lane D's and lane P's runtimes share ONE PeerWake: each registers its own idle / closed / stop hooks (keyed). MUTANT: a single ``if on_closed is None`` slot (the second
    runtime is never released by the host's EOF)."""
    pw, rg = _wake()
    rts = []
    for _ in range(2):
        mir, st = _bufs()
        rt = _rt(mir, st)
        rt._idle_wd = None
        rt._cpp_round = (7, 2, True)
        rt._hook_wake_closed()
        rts.append((rt, mir))
    for s_ in list(rg._socks.values()):
        s_.close()
    assert _until(lambda: all(m[0] == PG.soft_word(PG.SOFT_IDLE, 7) for _, m in rts), 3), [m[0] for _, m in rts]
    pw.close()


def test_16_one_line_per_wait_mode_with_the_reason(caplog):
    """``_note_wait_mode``: a counter per mode and a line at the first round of each (and every 4096th); the tick modes carry their reason. MUTANT: silent / a line per round."""
    import logging

    mir, st = _bufs()
    rt = _rt(mir, st)
    with caplog.at_level(logging.INFO, logger=PG.logger.name):
        for _ in range(3):
            rt._note_wait_mode(True, None, True)
        rt._note_wait_mode(False, "wake incomplete", True)
        rt._note_wait_mode(False, "wake incomplete", True)
    msgs = [r.getMessage() for r in caplog.records if "FORMHP-PEERWAIT" in r.getMessage()]
    assert len(msgs) == 2 and "mode=event" in msgs[0] and "mode=tick: wake incomplete" in msgs[1], msgs
    assert rt._wait_modes == {"event": 3, "tick: wake incomplete": 2}


def test_17_lane_d_ending_before_the_arm_is_read_from_the_state():
    """Review of 7208da870d (B'): ``stop_p`` sets p_stop BEFORE it fires its hooks, so a lane P round that arms in between would wait for ever. ``_release_if_wake_ended`` and
    ``_event_mode_why`` read ``lanes.p_stop`` too. MUTANT: only p_error / stop_pending checked -> the round is not released (mirror word stays 0)."""
    pw, rg = _wake()
    mir, st = _bufs()
    wd = PG.IdleSpinWatchdog(ctypes.addressof(mir), ctypes.addressof(st), stuck_s=0.05, start=True)
    wd.released_by = "bell"
    rt = _run_cpp_rt(mir, st, wd)
    lanes = types.SimpleNamespace(p_error=None, p_error_hooks={}, p_stop_hooks={}, p_stop=threading.Event())
    rt.peer = types.SimpleNamespace(lanes=lanes)
    lanes.p_stop.set()                      # lane D is ending; no hook has run yet (and none will see this round)
    assert rt._event_mode_why(True, wd) == "lane P failed or lanes stopping"
    rt._cpp_round = (PG.seq_of(5, 0, 2), 6, True)
    rt._hook_wake_closed()
    wd.arm(5, PG.seq_of(5, 0, 2), 6, event=True)
    rt._release_if_wake_ended()
    assert mir[0] == PG.soft_word(PG.SOFT_IDLE, PG.seq_of(5, 0, 2))
    wd.close()
    pw.close()


def test_18_fire_p_stop_pokes_the_wake_before_the_hooks():
    """``_fire_p_stop``: the poke (stop_pending, the state a round that arms next reads) comes BEFORE the hooks. MUTANT: hooks first (a round arming between the hooks and the poke
    sees neither)."""
    import inspect

    from flliper.srt.layers.moe import formhp_lane as L

    src = inspect.getsource(L.PeerLanes._fire_p_stop)
    assert src.index("pw0.poke(stop=True)") < src.index("for fn in list(self.p_stop_hooks.values())")
