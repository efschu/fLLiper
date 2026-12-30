# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode-a1-1112 (boot A1 blocker, review of 1f6ea7f7db): a V100 whose swap job was in flight when the round was armed armed WITHOUT the
kernel's idle-control-event bit (``_arm_want``). The job's EARLY ack (waiter thread, ``_ack_at_completion`` -> ``PeerControl._finish_inflight``) clears
``_inflight``; ``_release_idle_for_done_job`` used to give up at ``inf is None`` -- the COMMIT that follows the LAND then lay in the inbox until the
next request (with ``peer-ack decode is held`` a real standstill). Now the release also fires when ctx is set, ``_inflight`` is None and the ARMED
word ``arm_h[1]`` had no event bit.

The tests run the real order -- arm with a job in flight (the real ``_arm_want``), early ack clears the job, release / wait -- and never replace
``_release_idle_for_done_job`` with a lambda. The mutant pins: a wait armed WITH the bit is never released by it; no release without capability,
with the switch off or under the R2 suppression (a relaunch loop); a stop word / a started layer 0 are respected.
"""
from __future__ import annotations

import os
import sys
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_ackevent_1107 as ae  # noqa: E402
import test_formhp_ackfrist_1107 as af  # noqa: E402

EV_SHIFT = 32


def _running_job():
    return types.SimpleNamespace(done=types.SimpleNamespace(is_set=lambda: False), kind="LAND", job=1, error=None, ms=0.0)


def _armed(inflight):
    """A V100 seat as the serve loop leaves it after arming: arm_h[1] is the REAL ``_arm_want()`` of this state."""
    p = ae._v100(True, inflight=inflight)
    p.arm_h = torch.zeros(4, dtype=torch.int64)
    p.arm_h[1] = p._arm_want()
    return p


def _soft_ctrl_word(p) -> bool:
    w = int(p.words_np[0])
    return (w >> 56) == p.K.soft_reason and ((w >> 48) & 0xFF) == p.K.soft_ctrl


def test_a1_arming_with_a_job_in_flight_carries_no_event_bit():
    p = _armed((1, af.FP, _running_job()))
    assert (int(p.arm_h[1]) >> EV_SHIFT) & 1 == 0, "the premise: a job in flight arms without the bit (_arm_want)"
    assert _armed(None).arm_h[1] >> EV_SHIFT == 1


def test_a1_early_ack_after_arming_releases_the_idle_wait_by_the_swap_thread():
    p = _armed((1, af.FP, _running_job()))
    got = {}

    def run():
        t0 = time.monotonic()
        p._wait_round(0, af._Ev(p, limit_s=1.5))
        got["t"] = time.monotonic() - t0

    th = threading.Thread(target=run)
    th.start()
    time.sleep(0.1)  # the wait is armed (ctx set) and the job still ran at the arm moment
    assert int(p.words_np[0]) == 0 or p._inflight is not None
    p._inflight = None   # the early ack: PeerControl._finish_inflight cleared the job BEFORE the release below (the real order of _swap_done)
    p._release_idle_for_done_job()   # the REAL release, no stand-in
    th.join(3.0)
    assert not th.is_alive()
    assert got["t"] < 1.0 and _soft_ctrl_word(p), "released softly at the job's completion although _inflight is already None"


def test_a1_early_ack_between_arming_and_the_wait_is_caught_by_the_first_check_of_the_wait():
    """The window the review named: arm (~:3786) -> early ack + the swap thread's release finds NO idle ctx -> ``_wait_round`` sets ctx and
    calls the release once itself (:3972): it must free the wait."""
    p = _armed((1, af.FP, _running_job()))
    p._inflight = None
    p._release_idle_for_done_job()   # the swap thread ran before the wait existed: nothing in flight to release
    assert int(p.words_np[0]) == 0
    t0 = time.monotonic()
    p._wait_round(0, af._Ev(p, limit_s=1.5))
    assert time.monotonic() - t0 < 1.0 and _soft_ctrl_word(p)


def test_a1_a_wait_armed_with_the_event_bit_is_not_released_by_this_rule():
    """Mutant guard: the kernel sees the next record itself; a release here would run a boundary for nothing on every idle wait."""
    p = _armed(None)
    p._idle_ctx = (1, 5)
    p._release_idle_for_done_job()
    assert int(p.words_np[0]) == 0
    p._idle_ctx = None


def test_a1_no_release_when_the_next_arm_would_not_carry_the_bit(monkeypatch):
    # (a) library without the event
    p = _armed((1, af.FP, _running_job()))
    p._inflight = None
    p.K.idle_ctrl_event = None
    p._idle_ctx = (1, 5)
    p._release_idle_for_done_job()
    assert int(p.words_np[0]) == 0, "no capability: the tick fallback of _wait_round owns this case"
    # (b) R2 suppression of the wanted record: the re-arm carries no bit, a release would loop
    p = _armed((1, af.FP, _running_job()))
    p._inflight = None
    p._ev_suppress_want = (p.cb + p.n_applied + 1) % af.P.SEQ_MODULUS
    p._idle_ctx = (1, 5)
    p._release_idle_for_done_job()
    assert int(p.words_np[0]) == 0
    # (c) the switch off
    p = _armed((1, af.FP, _running_job()))
    p._inflight = None
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_ACK_RELEASE", "0")
    p._idle_ctx = (1, 5)
    p._release_idle_for_done_job()
    assert int(p.words_np[0]) == 0


def test_a1_release_respects_a_stop_word_and_a_started_layer_zero():
    p = _armed((1, af.FP, _running_job()))
    p._inflight = None
    p._idle_ctx = (1, 5)
    p.words_np[0] = 99
    p._release_idle_for_done_job()
    assert int(p.words_np[0]) == 99
    p.words_np[0] = 0
    p.words_np[1] = 1
    p._release_idle_for_done_job()
    assert int(p.words_np[0]) == 0
    p._idle_ctx = None


def test_a1_another_job_in_flight_still_waits_for_its_own_completion():
    p = _armed((1, af.FP, _running_job()))
    p._idle_ctx = (1, 5)
    p._release_idle_for_done_job()
    assert int(p.words_np[0]) == 0, "the job still runs: only its completion releases"
    p._idle_ctx = None


def test_a1_the_swap_done_hook_releases_after_the_early_ack(monkeypatch):
    """Through the real ``_swap_done`` of the swap thread: ``_ack_at_completion`` (stand-in: the early ack, clears the job) then the release."""
    h = _running_job()
    p = _armed((1, af.FP, h))
    p.dev = torch.device("cpu")
    p._idle_ctx = (1, 5)

    def early_ack(hh, t):
        p._inflight = None   # what PeerControl._finish_inflight does under the ack lock

    p._ack_at_completion = early_ack
    p._swap_done(h, 0.0)
    assert _soft_ctrl_word(p)
    p._idle_ctx = None


def test_a1_through_the_real_ack_waiter_path_of_peercontrol(monkeypatch):
    """Review A1-1: not the swap thread's call by hand but the REAL ``PeerControl._watch_inflight`` -> ``_ack_waiter`` thread -> early ack -> ``inflight_done_hooks`` -> the peer's real
    ``_release_idle_for_done_job``. The only stand-in is ``ack_inflight_now`` (it does what the real one does under the ack lock: the record leaves ``_inflight``)."""
    import contextlib

    from flliper.srt.layers.moe import formhp_control as fc

    handle = _running_job()
    handle.done = threading.Event()
    p = _armed((1, af.FP, handle))
    assert (int(p.arm_h[1]) >> EV_SHIFT) & 1 == 0, "armed while the job ran: no event bit"
    pc = fc.PeerControl.__new__(fc.PeerControl)
    pc._inflight = (1, af.FP, handle)
    pc.n_applied = 0
    pc.inflight_done_hooks = [p._release_idle_for_done_job]
    pc._ackq = None
    pc.seat = 3
    pc._ack_lock = threading.RLock()
    pc.ack_inflight_now = lambda h, lock_timeout_s=None: setattr(pc, "_inflight", None)
    pc._ack_stream_ctx = lambda: contextlib.nullcontext()
    monkeypatch.setattr(fc, "peer_ack_now_on", lambda: True)
    p.__dict__["control"] = pc                      # the peer reads _inflight / n_applied from the real control
    p._idle_ctx = (1, 5)                            # the idle armed wait is in progress
    try:
        pc._watch_inflight()                        # starts the real waiter thread and queues the handle
        assert int(p.words_np[0]) == 0
        handle.done.set()                           # the swap job's completion
        t0 = time.monotonic()
        while int(p.words_np[0]) == 0 and time.monotonic() - t0 < 5.0:
            time.sleep(0.01)
        assert pc._inflight is None, "the early ack cleared the record (the premise of the standstill)"
        assert _soft_ctrl_word(p), "the waiter thread's hook released the idle wait although _inflight was already None"
    finally:
        if pc._ackq is not None:
            pc._ackq.put(None)
        p._idle_ctx = None
