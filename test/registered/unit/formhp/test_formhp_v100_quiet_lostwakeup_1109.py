"""v100rest-1109 (re-review 8feadd704, mutant M_q survived all 78 tests): the LOST WAKEUP of a quiet window at the round edge.

The round thread of the V100 peer does, per round: ``_quiet_boundary()`` (grants every queued quiet window) -> arm the next round ->
``_wait_round`` (sets the idle context ``_idle_ctx`` under ``_idle_lk``, then waits armed on the round event). A stage thread asking for a quiet
window does ``_quiet_q.put(window)`` and THEN ``_release_idle_for_quiet()`` -- which releases the armed idle wait softly only when ``_idle_ctx`` is
set. A request that lands BETWEEN ``_quiet_boundary`` and the setting of ``_idle_ctx`` therefore finds nothing to release; the only thing that still
serves it is the check of ``_quiet_q`` in ``_wait_round`` AFTER ``_idle_ctx`` is set. Without that check the armed wait never ends (no further
round is coming in a quiet period; no tick) and the stage waits for ``_QuietWindow.GRANT_S`` (120 s) -- the exact failure of the mutant.

Deterministic: no sleep-timing. The request is injected by an EVENT HOOK on the round thread's first acquisition of ``_idle_lk`` (the setting of the
idle context, i.e. the earliest point after the boundary); the "device" is a round event that completes when the soft word appears in the mirror
word (or after a bounded watchdog, which is what a lost wakeup looks like).
"""

from __future__ import annotations

import os
import queue
import sys
import threading

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_ackfrist_1107 as af  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_peer as P  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

WATCHDOG_S = 6.0      # a lost wakeup shows as the fake round event running into this, NOT as GRANT_S (120 s) expiring


class _HookLock:
    """``_idle_lk`` with a hook on the FIRST acquisition by the round thread (before the underlying lock is taken, so the injected request can use
    the lock itself): the point where ``_wait_round`` is about to publish its idle context."""

    def __init__(self, round_thread_id, on_first):
        self._lk = threading.Lock()
        self._tid, self._on_first, self.fired = round_thread_id, on_first, False

    def __enter__(self):
        if not self.fired and threading.get_ident() == self._tid():
            self.fired = True
            self._on_first()
        self._lk.acquire()
        return self

    def __exit__(self, *exc):
        self._lk.release()
        return False


class _RoundEvent:
    """The device's round event: ``synchronize`` returns when the armed wait was released (the soft word is in the mirror) or at the watchdog."""

    def __init__(self, peer):
        self.peer, self.released_by_word = peer, False

    def synchronize(self):
        stop = threading.Event()
        timer = threading.Timer(WATCHDOG_S, stop.set)
        timer.start()
        try:
            while not stop.is_set():
                if int(self.peer.words_np[0]) != 0:
                    self.released_by_word = True
                    return
                stop.wait(0.0005)       # a poll of the simulated DEVICE on the observable word, not a delay of the code under test
        finally:
            timer.cancel()


def _peer(monkeypatch):
    p = af._v100(None, None)
    monkeypatch.setattr(P.V100Peer, "LIVENESS_S", 30.0)    # the liveness tick must not be what wakes the round
    p._quiet_q = queue.SimpleQueue()
    return p


def _run_lost_wakeup_scenario(monkeypatch):
    """boundary (queue empty) -> request lands -> _wait_round publishes its context. Returns the facts."""
    p = _peer(monkeypatch)
    monkeypatch.setattr(P._QuietWindow, "GRANT_S", 3 * WATCHDOG_S)
    out = {"granted": False, "stage_error": None, "request_in": threading.Event()}
    win = {}
    round_tid = {}

    release_real = P.V100Peer._release_idle_for_quiet

    def release_noting(self=p):
        release_real(p)
        out["request_in"].set()       # the request has queued itself AND tried to release: ctx was still None, so it was a no-op

    p._release_idle_for_quiet = release_noting

    def stage():
        try:
            with P._QuietWindow(p, "ARM build") as w:
                win["w"] = w
                out["granted"] = True
        except Exception as exc:  # noqa: BLE001
            out["stage_error"] = exc

    def inject():
        th = threading.Thread(target=stage, name="stage-quiet")
        out["stage_thread"] = th
        th.start()
        assert out["request_in"].wait(5.0), "the injected request never queued itself"
        assert p._idle_ctx is None, "the request must land BEFORE the idle context is published"

    p._idle_lk = _HookLock(lambda: round_tid["id"], inject)
    ev = _RoundEvent(p)

    def round_thread():
        round_tid["id"] = threading.get_ident()
        P.V100Peer._quiet_boundary(p)            # the round edge: nothing queued yet
        out["gone"] = P.V100Peer._wait_round(p, 0, ev)

    rt = threading.Thread(target=round_thread, name="round")
    rt.start()
    rt.join(3 * WATCHDOG_S)
    assert not rt.is_alive(), "the round thread never left _wait_round"
    P.V100Peer._quiet_boundary(p)                # the next round edge grants whatever is queued
    out["stage_thread"].join(10.0)
    out["released_by_word"] = ev.released_by_word
    out["queue_empty"] = p._quiet_q.empty()
    out["word0"] = int(p.words_np[0])
    out["p"] = p
    return out


def test_a_request_between_the_round_edge_and_the_idle_context_is_served_without_another_round(monkeypatch):
    r = _run_lost_wakeup_scenario(monkeypatch)
    p = r["p"]
    assert r["stage_error"] is None, f"the 120 s emergency brake ran out: {r['stage_error']}"
    assert r["released_by_word"], "the armed idle wait was NOT released by the queue check after the context was set (lost wakeup)"
    assert r["word0"] >> 56 == p.K.soft_reason and (r["word0"] >> 48) & 0xFF == p.K.soft_ctrl      # the SOFT word (CTRL), not stop / gone
    assert r["granted"] and r["queue_empty"]
    assert r["gone"] is None


def test_the_hook_really_injects_before_the_context_and_the_idle_release_alone_cannot_serve_it(monkeypatch):
    """Pins the scenario itself: at the moment of the request ``_idle_ctx`` is None, so ``_release_idle_for_quiet`` is a no-op (the mirror word stays
    0) -- the queue check in ``_wait_round`` is the ONLY thing left that serves the window (the mutant removes exactly it)."""
    p = _peer(monkeypatch)
    p.words_np[:] = 0
    P.V100Peer._release_idle_for_quiet(p)
    assert int(p.words_np[0]) == 0 and p._idle_ctx is None
    import inspect
    src = inspect.getsource(P.V100Peer._wait_round)
    i_ctx, i_q = src.index("self._idle_ctx = (want, seq0)"), src.index("self._release_idle_for_quiet()")
    assert i_ctx < i_q, "the queue check must come AFTER the idle context is published (else a request in between is lost again)"
