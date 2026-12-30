# SPDX-License-Identifier: Apache-2.0
"""formhp-idleloop-1112, review of 103f5ccdab (T and W BLOCK): B1, B2, A1-A4 and the hints. CPU only.

  B1  the blocking wait only in the host-IDLE state; BUSY without an armable graph (lane P, the fallback lane D) keeps the old poll; one PeerWake per process is shared by the
      lanes -> every waiter has its OWN wake generation
  B2  every stop source is an EVENT for a blocked peer: the launcher's shutdown request, the host's EXITED / ERROR board state (STOP byte, any process), the held SIGTERM
      (one byte on the reader's wake pipe)
  A1  the ring is enabled by the normal / overlap loop only             (test_formhp_idleloop_wake_1112: 3, 3b)
  A2  the control edge is announced where the publisher is made          (test_formhp_idleloop_wake_1112: 4)
  A3  queued work without a batch is an edge                            (test_formhp_idleloop_wake_1112: 3c, 3d)
  A4  a state byte that hit a full socket is owed and re-sent first
  hints: after "declined" look at once (a count names a defect), CTRL rings only to an IDLE ringer state, one line per peer with the reason while the wake is incomplete
Every docstring names the MUTANT that turns the test red.
"""
from __future__ import annotations

import logging
import os
import socket
import threading
import time
import types
import uuid

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_detach as D  # noqa: E402
from flliper.srt import formhp_peerwake as W  # noqa: E402
from flliper.srt import formhp_worker_forward as FW  # noqa: E402
from test_formhp_idleloop_wake_1112 import _G, _Ctr, _peer, _run, _until, _wake  # noqa: E402,F401


@pytest.fixture(autouse=True)
def _clean():
    W.reset_for_tests()
    D._PEER_TERM.update(at=0.0, n=0, armed=False)
    yield
    W.reset_for_tests()
    D._PEER_TERM.update(at=0.0, n=0, armed=False)


def _end(flag, th, pw):
    flag[0] = True
    pw.poke(stop=True)
    th.join(3)
    pw.close()
    return not th.is_alive()


# ------------------------------------------------------------------------------------------------------------------------------ B1
class _NoPrearm:
    prearm_ok = False

    def serve_round_prearmed(self, stop):  # pragma: no cover - must never run
        raise AssertionError("armed although prearm_ok is False")


@pytest.mark.parametrize("graph", [None, _NoPrearm()], ids=["lane_P_no_graph", "fallback_no_prearm"])
def test_1_busy_without_an_armable_graph_is_polled_not_blocked(monkeypatch, graph):
    """Complete wake, host BUSY, no graph / no pre-arm (lane P, the fallback lane D): a request that becomes visible LATER rings nothing, so the loop must keep the old
    poll and serve it. MUTANT: the loop blocks on BUSY (the pre-fix kick.wait) -> the thread never ends -> red."""
    pw, rg = _wake()
    rg.ring(W.CODE_BUSY)
    assert _until(lambda: pw.armed and pw.busy)
    t0 = time.monotonic()
    rt, ctr = _peer(monkeypatch, graph, lambda: time.monotonic() - t0 > 0.4)
    th, box = _run(rt, lambda: False)
    th.join(4)
    assert not th.is_alive() and box["r"] == 42 and ctr.sleeps > 0, (ctr.sleeps, box)
    pw.close()


def test_2_two_waiters_on_one_peerwake_both_wake_on_one_event(monkeypatch):
    """Lane D and lane P share one PeerWake: a control ring must wake BOTH blocked loops (each has its own generation mark). MUTANT: one shared Event that a waiter clears
    -> one of the two never sees the change -> red."""
    pw, rg = _wake()
    rg.ring(W.CODE_IDLE)
    assert _until(lambda: pw.idle_signalled())
    rts, flags, ths = [], [], []
    for _ in range(2):
        rt, _ctr = _peer(monkeypatch, _G(["classic"]))
        flag = [False]
        th, _box = _run(rt, lambda f=flag: f[0])
        rts.append(rt)
        flags.append(flag)
        ths.append(th)
    time.sleep(0.3)
    n0 = [rt.apply_ctrl_calls for rt in rts]
    rg.ring(W.CODE_CTRL)
    assert _until(lambda: all(rt.apply_ctrl_calls > n for rt, n in zip(rts, n0))), [rt.apply_ctrl_calls for rt in rts]
    for f in flags:
        f[0] = True
    pw.poke(stop=True)
    for th in ths:
        th.join(3)
    assert not any(th.is_alive() for th in ths)
    pw.close()


def test_3_a_declined_arm_is_looked_at_once_without_a_nap(monkeypatch):
    """BUSY + a graph that answers "declined" twice, then serves: the loop re-checks at once (no time.sleep); a request seen on the way ends it. MUTANT: the 0.2 ms nap after
    a declined arm is back -> ctr.sleeps > 0."""
    pw, rg = _wake()
    rg.ring(W.CODE_BUSY)
    assert _until(lambda: pw.armed and pw.busy)
    g = _G(["declined", "declined", 7])
    rt, ctr = _peer(monkeypatch, g)
    th, box = _run(rt, lambda: False)
    th.join(3)
    assert not th.is_alive() and box["r"] == 7 and g.calls == 3 and ctr.sleeps == 0, (g.calls, ctr.sleeps)
    pw.close()


def test_4_a_graph_that_returns_at_once_over_and_over_is_named_and_netted_by_a_count(monkeypatch, caplog):
    """64 pre-armed rounds in a row that consumed nothing: ONE warning (a count, no clock), then the old nap as the net; the round is served once the request shows up.
    MUTANT: no count (a silent hot loop at 100 % CPU) / the warning every round."""
    pw, rg = _wake()
    rg.ring(W.CODE_BUSY)
    assert _until(lambda: pw.armed and pw.busy)
    g = _G([])                                   # "classic" for ever
    rt, ctr = _peer(monkeypatch, g, lambda: g.calls > 80)
    with caplog.at_level(logging.WARNING, logger=FW.logger.name):
        th, box = _run(rt, lambda: False)
        th.join(4)
    assert not th.is_alive() and box["r"] == 42 and ctr.sleeps > 0
    assert len([r for r in caplog.records if "DEFECT" in r.getMessage()]) == 1
    pw.close()


# ------------------------------------------------------------------------------------------------------------------------------ B2
def _blocked_peer(monkeypatch):
    pw, rg = _wake()
    W._PEER = pw
    rg.ring(W.CODE_IDLE)
    assert _until(lambda: pw.idle_signalled())
    rt, ctr = _peer(monkeypatch, _G(["classic"]))
    flag = [False]
    th, box = _run(rt, lambda: flag[0])
    time.sleep(0.3)
    assert th.is_alive() and ctr.sleeps == 0
    return pw, rg, rt, ctr, flag, th, box


def test_5_a_stop_source_wakes_the_blocked_peer_and_ends_it(monkeypatch):
    """IDLE, the peer is blocked; stop() turns true and the stop source pokes: the thread ends (and polls on the way: stop_pending). MUTANT: the stop source does not wake the
    wait (the pre-fix peer blocks for ever on a hung host with an open connection) -> red."""
    pw, rg, rt, ctr, flag, th, box = _blocked_peer(monkeypatch)
    flag[0] = True
    assert th.is_alive()                          # stop() alone changes nothing for a blocked loop
    pw.poke(stop=True)
    th.join(3)
    assert not th.is_alive() and box["r"] is None and pw.stop_pending and not pw.idle_signalled()
    pw.close()


def test_6_any_process_can_ring_stop_to_the_listening_peers(monkeypatch):
    """``ring_stop(world, skip)`` (the launcher's shutdown request, the host's board state): one STOP byte to every listening rank, none to ``skip``, no capability, no state;
    the blocked peer leaves the blocking mode. MUTANT: STOP ignored by the reader / the writer rings its own rank."""
    pw, rg, rt, ctr, flag, th, box = _blocked_peer(monkeypatch)
    assert W.ring_stop(4, skip=1, key=pw.key) == 0           # rank 1 is the skipped one: nobody else listens
    assert pw.stop_pending is False
    assert W.ring_stop(4, skip=0, key=pw.key) == 1
    assert _until(lambda: pw.stop_pending)
    flag[0] = True
    th.join(3)
    assert not th.is_alive() and pw.counters["stop"] == 1
    pw.close()


def test_7_the_board_shutdown_and_the_hosts_exit_states_ring_the_peers(monkeypatch, tmp_path):
    """DetachBoard.request_shutdown and the HOST's set_state(EXITED / ERROR) call ring_stop; set_state(SERVING), a peer's own EXITED / ERROR and an unknown host rank do not.
    MUTANT: a hook dropped -> the blocked peer never evaluates the board; the host-rank guard dropped -> a peer's error rings everybody."""
    key = uuid.uuid4().hex[:16]
    monkeypatch.setenv("FLLIPER_FORMHP_SHM_DIR", "/dev/shm/t-" + key)
    monkeypatch.setenv("FLLIPER_BOOT_TAG", key)
    W.register_capability(W.CAPS_ALL)
    pw = W.PeerWake(W.wake_key(), 1)
    assert pw.start()
    board = D.DetachBoard(str(tmp_path / "board"), 3, create=True)
    board.set_state(0, D.STATE_EXITED, "host rank unknown yet")        # host_rank not set: no ring (nothing known about who the host is)
    time.sleep(0.2)
    assert pw.stop_pending is False
    board.host_rank = 0
    board.set_state(0, D.STATE_SERVING, "x")
    board.set_state(2, D.STATE_ERROR, "a PEER's own error", code=1)      # review 2: a peer's exit must not put every peer on the poll for good
    time.sleep(0.2)
    assert pw.stop_pending is False
    board.set_state(0, D.STATE_EXITED, "host leaves")
    assert _until(lambda: pw.stop_pending)
    pw.stop_pending = False
    board.request_shutdown()
    assert _until(lambda: pw.stop_pending)
    pw.stop_pending = False
    board.set_state(0, D.STATE_ERROR, "boom", code=1)
    assert _until(lambda: pw.stop_pending)
    pw.close()


def test_8_the_held_sigterm_wakes_the_blocked_peer_into_the_poll_that_runs_its_deadline(monkeypatch):
    """The SIGTERM hold's handler writes one byte on the peer's wake pipe: the blocked loop wakes, stop_pending, it POLLS (sleeps > 0) so the hold's checks (host pid, the
    deadline) run as before. MUTANT: the handler does not poke -> the hold never ends while the peer sleeps."""
    pw, rg, rt, ctr, flag, th, box = _blocked_peer(monkeypatch)
    D._PEER_TERM.update(at=0.0, n=0, rank=1, hold_s=8.0)
    D._peer_term_handler(15, None)
    assert _until(lambda: pw.stop_pending and ctr.sleeps > 0, 3), (pw.stop_pending, ctr.sleeps)
    flag[0] = True
    th.join(3)
    assert not th.is_alive()
    pw.close()


def test_9_the_signal_handler_takes_no_lock():
    """``stop_from_signal`` is one send on the wake pipe: no ``with`` block, no Condition. MUTANT: the handler calls poke() (a lock inside a signal handler)."""
    import ast
    import inspect
    import textwrap

    fn = ast.parse(textwrap.dedent(inspect.getsource(W.PeerWake.stop_from_signal)))
    assert not [n for n in ast.walk(fn) if isinstance(n, ast.With)]
    assert "poke" not in inspect.getsource(W.PeerWake.stop_from_signal).replace("the ``poke(stop=True)``", "")


# ------------------------------------------------------------------------------------------------------------------------------ A4 + hints
class _Sock:
    """A stand-in connection: the first ``full`` sends hit a full buffer."""

    def __init__(self, full=0):
        self.full, self.sent = full, []

    def send(self, data, flags=0):
        if self.full > 0:
            self.full -= 1
            raise BlockingIOError()
        self.sent.append(bytes(data))
        return len(data)

    def close(self):
        pass


def test_10_a_state_byte_that_hit_a_full_socket_is_owed_and_goes_out_first():
    """IDLE hits a full socket (EAGAIN): the peer would act on the stale BUSY. The next ring (CTRL) sends the STATE byte first. MUTANT: the byte is dropped for good (the
    pre-fix code) -> the peer never learns IDLE."""
    W.register_capability(W.CAPS_ALL)
    rg = W.PeerRinger("k", [1])
    s = _Sock(full=1)
    rg._socks[1] = s
    assert rg.ring(W.CODE_IDLE) == 1
    assert s.sent == [] and 1 in rg._owed and rg.counters["full"] == 1
    assert rg.ring(W.CODE_CTRL) == 1
    assert s.sent == [bytes([W.CODE_IDLE, W.CODE_CTRL])] and 1 not in rg._owed
    assert rg.ring(W.CODE_CTRL) == 1 and s.sent[-1] == bytes([W.CODE_CTRL])      # settled: no state byte any more


def test_11_a_state_byte_owed_is_also_sent_by_the_next_state_ring_itself():
    """A BUSY after the dropped IDLE is its own state byte: sent alone, the debt is gone. MUTANT: the debt is kept and the stale state re-sent after it."""
    W.register_capability(W.CAPS_ALL)
    rg = W.PeerRinger("k", [1])
    s = _Sock(full=1)
    rg._socks[1] = s
    rg.ring(W.CODE_IDLE)
    rg.ring(W.CODE_BUSY)
    assert s.sent == [bytes([W.CODE_BUSY])] and 1 not in rg._owed


def test_12_ctrl_is_rung_only_to_an_idle_ringer_state():
    """The ringer state BUSY: ``ring(CTRL)`` sends nothing (the armed kernel soft-declines at the record; a BUSY the peer has not read yet wakes it anyway). State IDLE: it
    goes out. MUTANT: CTRL at every publish (a syscall per peer per record for nothing)."""
    W.register_capability(W.CAPS_ALL)
    rg = W.PeerRinger("k", [1])
    s = _Sock()
    rg._socks[1] = s
    assert rg.ring(W.CODE_CTRL) == 0 and s.sent == [] and rg.counters["ctrl_skipped"] == 1
    rg.ring(W.CODE_IDLE)
    assert rg.ring(W.CODE_CTRL) == 1 and s.sent[-1] == bytes([W.CODE_CTRL])


def test_13_one_line_per_change_names_why_the_wake_is_incomplete(caplog):
    """No ringer / only CAP_IDLE announced / complete: one INFO line per CHANGE with the reason (CAP_CTRL named), and one when it turns complete. MUTANT: silent, or a line per
    event."""
    key = uuid.uuid4().hex[:16]
    W.register_capability(W.CAP_IDLE)
    pw = W.PeerWake(key, 1)
    assert pw.start()
    assert "no ringer connected" in pw.incomplete_reason()
    rg = W.PeerRinger(key, [1])
    with caplog.at_level(logging.INFO, logger=W.logger.name):
        rg.ring(W.CODE_BUSY)
        assert _until(lambda: pw.counters["accepted"] == 1 and pw.caps == W.CAP_IDLE)
        time.sleep(0.1)
        rg.ring(W.CODE_IDLE)
        rg.ring(W.CODE_BUSY)
        assert _until(lambda: pw.counters["idle"] == 1 and pw.counters["busy"] >= 2)
        time.sleep(0.1)
        W.register_capability(W.CAP_CTRL)         # announce() pushes the new mask over the open connection
        rg.announce()
        assert _until(lambda: pw.armed)
        time.sleep(0.1)
    msgs = [r.getMessage() for r in caplog.records if "INCOMPLETE" in r.getMessage() or "wake is complete" in r.getMessage()]
    assert len([m for m in msgs if "INCOMPLETE" in m]) == 1 and "CAP_CTRL" in msgs[0], msgs
    assert len([m for m in msgs if "wake is complete" in m]) == 1
    pw.close()


def test_14_the_waiters_use_a_generation_not_a_shared_event():
    """Source pin: no ``kick`` Event in the module; ``mark`` / ``wait_change`` / ``poke`` exist; the wait has no timeout argument. MUTANT: the Event is back (clear() eats
    another waiter's wake) / a timeout creeps into wait_change."""
    import inspect

    src = inspect.getsource(W)
    assert "self.kick" not in src and "threading.Event()" not in src
    import ast
    import textwrap

    fn = ast.parse(textwrap.dedent(inspect.getsource(W.PeerWake.wait_change))).body[0]
    calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "wait"]
    assert len(calls) == 1 and not calls[0].args and not calls[0].keywords, "the wait has an argument (a timeout)"


def test_15_a_closed_wake_is_gone_for_the_loops_and_never_a_hot_loop():
    """After ``close()`` ``peer_wake()`` answers None (the loops are on the old poll) and ``armed`` / ``idle_signalled`` are False; a waiter is released. MUTANT: close leaves
    ``usable`` True -> an armed, idle-signalled closed wake returns from ``wait_change`` at once, for ever (a hot loop)."""
    pw, rg = _wake()
    W._PEER = pw
    rg.ring(W.CODE_IDLE)
    assert _until(lambda: pw.idle_signalled())
    m = pw.mark()
    t = threading.Thread(target=pw.wait_change, args=(m,), daemon=True)
    t.start()
    pw.close()
    t.join(3)
    assert not t.is_alive() and W.peer_wake() is None and not pw.armed and not pw.idle_signalled()


def test_16_an_owed_state_byte_goes_out_even_when_the_ring_is_a_control_ring_in_state_busy():
    """Review 2 (A4): BUSY hits a full socket -> owed; the next ring is CTRL while the ringer state is BUSY: the early return for 'CTRL only to IDLE' must not eat the debt --
    the owed rank gets [BUSY, CTRL], a rank without a debt gets nothing. MUTANT: the early return before the owed check (the peer stays IDLE-blocked while the host computes)."""
    W.register_capability(W.CAPS_ALL)
    rg = W.PeerRinger("k", [1, 2])
    s1, s2 = _Sock(full=1), _Sock()
    rg._socks[1], rg._socks[2] = s1, s2
    rg.ring(W.CODE_IDLE)
    s1.sent.clear()
    s2.sent.clear()
    rg._owed.clear()
    s1.full = 1
    rg.ring(W.CODE_BUSY)                      # rank 1: EAGAIN -> owed; rank 2 got BUSY
    assert 1 in rg._owed and s1.sent == [] and s2.sent == [bytes([W.CODE_BUSY])]
    s2.sent.clear()
    assert rg.ring(W.CODE_CTRL) == 1
    assert s1.sent == [bytes([W.CODE_BUSY, W.CODE_CTRL])] and s2.sent == [] and 1 not in rg._owed
    assert rg.ring(W.CODE_CTRL) == 0          # settled: skipped again


def test_17_the_host_rank_is_set_where_it_is_known():
    """Source pin: ``serve_detached_peer`` (peer) and ``DetachOutcome.host_exit`` (host) set ``board.host_rank`` BEFORE any state write that must ring. MUTANT: not set -> the
    host's EXITED / ERROR never rings the blocked peers."""
    import inspect

    sp = inspect.getsource(D.serve_detached_peer)
    assert "board.host_rank = int(host_rank)" in sp and sp.index("board.host_rank") < sp.index("peer_rt.serve_forever")
    he = inspect.getsource(D.DetachOutcome.host_exit)
    assert he.index("host_rank = int(self.verdict.host_rank)") < he.index("request_shutdown()") < he.index("set_state(")
