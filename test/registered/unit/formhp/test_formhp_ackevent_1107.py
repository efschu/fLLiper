# SPDX-License-Identifier: Apache-2.0
"""formhp-ackevent-1107: the idle armed layer-0 spin of a peer watches the control inbox ITSELF and leaves softly (SOFT CTRL, request unconsumed)
on a pending COMMIT / LAND -- the ack follows the record's ARRIVAL, not a host tick (everything on the event, no poll / tick).

Kernel side (formhp_xchg_kernels.cu, the host simulation compiles the very kernel body): arm[1] bit FORMHP_PEER_ARM_EVENT_SHIFT arms it; the exit
writes the soft word Python's tick release used and FORMHP_PEER_IDLE_CTRL_MAGIC into the HDR slot of d_state. Python side: both peer families set
the bit (3080: formhp_peer_graph._arm_words, V100: V100Peer._arm_want) and count the exit; the tick release (3080 ``_ack_release_due``, V100
``_wait_round``) is only the fallback of a library WITHOUT the event (``formhp_peer_idle_ctrl_event``).

(1) 3080 stack on the simulated kernels, both drivers (Python pre-arm, C++ loop): a COMMIT published while the peers are armed and idle is acked within
    0.3 s (below the 0.5 s idle release) with no forward, by the kernel exit (``idle_ctrl_events``), the tick poll never asked
(2) a PREPARE pending does NOT leave the spin (kind_holds_rounds); the round serves it with the request
(3) switch FLLIPER_FORMHP_PEER_ACK_RELEASE=0 / a library without the event: no bit, the old behaviour
(4) capability + drift check of ``formhp_peer_idle_ctrl_event``
(5) V100: the arm word carries the bit unless a swap job is in flight / the switch is off / the library has no event; with the event the tick poll in
    ``_wait_round`` stays silent
"""
from __future__ import annotations

import ctypes
import os
import sys
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import test_formhp_ackfrist_1107 as af  # noqa: E402
import test_formhp_ackrel_1028 as ar  # noqa: E402
import test_formhp_construct_wp11b as cw  # noqa: E402
import test_formhp_peerloop_1027 as pl  # noqa: E402
import test_formhp_peerpipe_1026 as pp  # noqa: E402
from flliper.srt import formhp_peer_graph as pg  # noqa: E402
from flliper.srt.layers.moe import formhp_control as fc  # noqa: E402
from test_formhp_peerpipe_1026 import fabric_window_pointers, psim, world  # noqa: E402,F401


def _arm_event(psim, grs):
    ev = pg.idle_ctrl_event_of(psim)
    assert ev == (pg.ARM_EVENT_SHIFT, pg.IDLE_CTRL_MAGIC)
    for gr in grs.values():
        gr.idle_ctrl_event = ev
        assert gr._arm_words()[1] >> pg.ARM_EVENT_SHIFT == 1, gr._arm_words()


def _tick_must_not_be_asked(w):
    def boom(*a, **k):
        raise AssertionError("the host tick asked the control inbox: the kernel's idle exit must be the release")

    for peer in w.world.peers.values():
        peer.control.ack_due = boom
        peer.control.ack_due_nowait = boom


@pytest.mark.parametrize("mode", ["py", "cpp"])
def test_a_commit_published_while_armed_and_idle_is_acked_by_the_kernel_exit(psim, world, fabric_window_pointers, mode):
    w = world(swap_cfg=cw.hot_cfg())
    grs = pp.attach_prearmed(psim, w) if mode == "py" else pl.attach_cpp(psim, w)
    _arm_event(psim, grs)
    _tick_must_not_be_asked(w)
    parts = w.world.host
    w.forward(3)
    w.forward(3)  # every peer is armed for the next round (with the event bit)
    rep = ar._publish_while_armed(w)
    assert rep is not None and rep.programs
    assert ar._acked_within(parts, 0.3), "no ack without a request: the kernel did not leave its idle spin on the record"
    for gr in grs.values():
        assert gr.idle_ctrl_events >= 1 and gr.ack_releases >= 0, (gr.idle_ctrl_events, gr.soft_declines)
        assert gr.soft_declines.get("ctrl", 0) >= 1  # the exit surfaces as the CTRL decline Python's boundary serves
    w.forward(3)  # the next rounds stay exact, the maps agree
    w.forward(3)
    assert parts.control.acked() and cw._maps_equal(w)
    for gr in grs.values():
        assert getattr(gr, "ack_releases", 0) >= 1 and gr.arm_worthwhile()  # an early release is not a ctrl_rate observation
    assert not w.world.errors
    if mode == "cpp":
        pl._stop(w, grs)
    w.close()


def test_a_prepare_pending_does_not_leave_the_idle_spin(psim, world, fabric_window_pointers):
    w = world(swap_cfg=cw.hot_cfg())
    grs = pp.attach_prearmed(psim, w)
    _arm_event(psim, grs)
    parts = w.world.host
    for r, peer in w.world.peers.items():
        peer.control.data = pp._DonePrepare()
    w.forward(3)
    w.forward(3)
    fp = fc.tier_map_digest(w.world.tier_maps["host"])
    parts.control.send(np.zeros((1, fc.CELL_WORDS), dtype=np.int32), fp, kind=fc.KIND_PREPARE, job=7)
    time.sleep(0.2)  # many probe periods: a spin that left on a PREPARE would have released by now
    assert all(getattr(g, "idle_ctrl_events", 0) == 0 for g in grs.values())
    w.forward(3)  # the armed graphs serve the request with the PREPARE pending
    w.forward(3)
    assert not w.world.errors
    for gr in grs.values():
        assert gr.soft_declines.get("ctrl", 0) == 0 and getattr(gr, "idle_ctrl_events", 0) == 0
    assert parts.control.acked()
    w.close()


def test_switch_off_and_a_library_without_the_event_set_no_bit(psim, world, fabric_window_pointers, monkeypatch):
    w = world(swap_cfg=cw.hot_cfg())
    grs = pp.attach_prearmed(psim, w)
    gr = next(iter(grs.values()))
    assert gr._arm_words()[1] >> pg.ARM_EVENT_SHIFT == 0, "no capability recorded: the old arm word"
    gr.idle_ctrl_event = pg.idle_ctrl_event_of(psim)
    assert gr._arm_words()[1] >> pg.ARM_EVENT_SHIFT == 1
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_ACK_RELEASE", "0")
    assert gr._arm_words()[1] >> pg.ARM_EVENT_SHIFT == 0
    monkeypatch.delenv("FLLIPER_FORMHP_PEER_ACK_RELEASE")
    gr.idle_ctrl_event = None  # a library without the event: the tick fallback is asked again
    asked = []
    gr.peer.control.ack_due_nowait = lambda *a, **k: asked.append(1) or False
    assert gr._ack_release_due() is False and asked
    gr.idle_ctrl_event = (pg.ARM_EVENT_SHIFT, pg.IDLE_CTRL_MAGIC)
    asked.clear()
    assert gr._ack_release_due() is False and not asked, "with the kernel event the tick does not ask"
    w.close()


def test_capability_and_drift_check():
    class _Fn:
        def __init__(self, a, b):
            self.vals, self.argtypes, self.restype = (a, b), None, None

        def __call__(self, buf, n):
            buf[0], buf[1] = self.vals
            return 2

    assert pg.idle_ctrl_event_of(types.SimpleNamespace()) is None
    assert pg.idle_ctrl_event_of(types.SimpleNamespace(formhp_peer_idle_ctrl_event=_Fn(pg.ARM_EVENT_SHIFT, pg.IDLE_CTRL_MAGIC))) == \
        (pg.ARM_EVENT_SHIFT, pg.IDLE_CTRL_MAGIC)
    with pytest.raises(pg.FormhpTransportUnavailable, match="drift"):
        pg.idle_ctrl_event_of(types.SimpleNamespace(formhp_peer_idle_ctrl_event=_Fn(31, pg.IDLE_CTRL_MAGIC)))


def test_python_constants_match_the_kernel_source():
    src = open(os.path.join(os.path.dirname(os.path.abspath(pg.__file__)), "layers", "moe", "formhp_csrc", "formhp_xchg_kernels.cu")).read()
    assert f"#define FORMHP_PEER_ARM_EVENT_SHIFT {pg.ARM_EVENT_SHIFT}\n" in src
    assert f"#define FORMHP_PEER_IDLE_CTRL_MAGIC 0x{pg.IDLE_CTRL_MAGIC:X}ull\n" in src
    assert pg.ARM_WORDS == 3  # the event rides in a bit of arm[1]: the arm table of the C++ loop / the graphs is unchanged


# ---------------------------------------------------------------------------------------------------------------- V100
def _v100(kernel_event, kind=None, inflight=None):
    p = af._v100(kind, inflight)
    p.K.idle_ctrl_event = (32, 0xC7A1E7E7C7A1E7E7) if kernel_event else None
    return p


def test_v100_arm_word_carries_the_event_bit(monkeypatch):
    p = _v100(True)
    assert p._arm_want() == 1 | (1 << 32)
    assert _v100(False)._arm_want() == 1, "a library without the event"
    busy = _v100(True, inflight=(1, af.FP, types.SimpleNamespace(done=types.SimpleNamespace(is_set=lambda: False))))
    assert busy._arm_want() == 1, "a swap job in flight"
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_ACK_RELEASE", "0")
    assert _v100(True)._arm_want() == 1, "the switch"


def test_v100_tick_poll_is_only_the_fallback():
    assert af._released(_v100(False, af.P.KIND_COMMIT)), "no kernel event: the 2 ms tick releases (fallback)"
    assert not af._released(_v100(True, af.P.KIND_COMMIT)), "with the kernel event the tick leaves the release to the kernel"


def test_v100_loader_checks_the_event_constants():
    src = open(os.path.join(af.MOE, "formhp_v100_peer.py")).read()
    assert "formhp_peer_idle_ctrl_event" in src and "FORMHP_PEER_ARM_EVENT_SHIFT" in src
    K = af.P.protocol_constants()
    assert K["FORMHP_PEER_ARM_EVENT_SHIFT"] == pg.ARM_EVENT_SHIFT and K["FORMHP_PEER_IDLE_CTRL_MAGIC"] == pg.IDLE_CTRL_MAGIC


# ---------------------------------------------------------------------------------------------------------------- review R1 / R2 / R3
import threading  # noqa: E402

import torch  # noqa: E402


class _AsyncData:
    """A swap data plane whose land_async finishes only when the test says so (the swap thread's completion)."""

    def __init__(self):
        self.handles = []

    def land(self, cells, job):  # pragma: no cover - the async form is taken
        raise AssertionError("sync land")

    def land_async(self, cells, job):
        h = types.SimpleNamespace(done=threading.Event(), error=None, job=job, kind="LAND")
        self.handles.append(h)
        return h


def _inflight_of(w):
    return {r: p.control._inflight for r, p in w.world.peers.items()}


@pytest.mark.parametrize("mode", ["py", "cpp"])
def test_r1_a_finished_async_land_releases_the_idle_spin_by_event_not_by_tick(psim, world, fabric_window_pointers, mode):
    """Review R1: with the event library the tick poll no longer sees a FINISHED asynchronous job (nothing pending in the inbox) -- before the fix the
    ack of a finished LAND waited for the next request (formb168). Now the swap thread's completion releases the armed spin."""
    w = world(swap_cfg=cw.hot_cfg())
    grs = pp.attach_prearmed(psim, w) if mode == "py" else pl.attach_cpp(psim, w)
    _arm_event(psim, grs)
    parts = w.world.host
    planes = {}
    for r, peer in w.world.peers.items():
        planes[r] = peer.control.data = _AsyncData()
    w.forward(3)
    w.forward(3)  # armed, idle
    cells = np.zeros((1, fc.CELL_WORDS), dtype=np.int32)
    fp = fc.tier_map_digest(w.world.tier_maps["host"])
    parts.control.send(cells, fp, kind=fc.KIND_LAND, job=9)
    w.forward(3)  # the request meets the pending LAND: applied at the round start, the job runs on, the next round is armed idle behind it
    assert all(p.control._inflight is not None for p in w.world.peers.values()), "the LAND was not applied with the request"
    assert not parts.control.acked(), "not acked while the job still runs"
    time.sleep(0.05)  # every peer sits in its idle armed spin with the job still running (idle release comes only after 0.5 s)
    for h in [p.handles[-1] for p in planes.values()]:
        h.done.set()  # the swap thread's completion
    t1 = time.monotonic()
    ok = ar._acked_within(parts, 0.3)
    assert ok, "the finished LAND's ack waited (no request, no tick, no event release) -- review R1"
    assert time.monotonic() - t1 < 0.3
    w.forward(3)
    assert not w.world.errors
    if mode == "cpp":
        pl._stop(w, grs)
    w.close()


def test_r1_a_job_finished_before_the_arm_is_released_at_the_arm(psim, world, fabric_window_pointers):
    w = world(swap_cfg=cw.hot_cfg())
    grs = pp.attach_prearmed(psim, w)
    gr = next(iter(grs.values()))
    _arm_event(psim, grs)
    wd = pg.IdleSpinWatchdog(int(gr.mirror.ptr), int(gr.started_ptr), stuck_s=60.0, rank="t", start=False)
    gr.peer.control._inflight = (1, b"\0" * 8, types.SimpleNamespace(done=threading.Event(), error=None, job=1, kind="LAND"))
    wd.arm(0, 7, 1)
    gr._release_if_inflight_done(wd)
    assert wd.released_by is None, "the job has not finished: no release"
    gr.peer.control._inflight[2].done.set()
    gr._release_if_inflight_done(wd)
    assert wd.released_by == "inflight" and gr._ack_released
    assert pg.soft_code(pg._mirror_load(gr.mirror.ptr)) == pg.SOFT_CTRL
    wd.disarm()
    assert wd.release_ctrl() is False, "nothing armed: nothing released"
    gr.peer.control._inflight = None  # a stand-in job: the peer must not ack it with a made-up fingerprint at the world's close
    w.close()


def test_r2_the_same_pending_record_twice_suppresses_the_bit_for_that_record(psim, world, fabric_window_pointers, caplog):
    w = world(swap_cfg=cw.hot_cfg())
    grs = pp.attach_prearmed(psim, w)
    _arm_event(psim, grs)
    gr = next(iter(grs.values()))
    ctl = gr.peer.control
    gr._note_kernel_ctrl_exit()
    assert gr._arm_words()[1] >> pg.ARM_EVENT_SHIFT == 1, "one exit on a record: the bit stays on"
    with caplog.at_level("WARNING"):
        gr._note_kernel_ctrl_exit()  # the boundary applied nothing: next_want is unchanged
    assert "LOOP" in caplog.text and gr._arm_words()[1] >> pg.ARM_EVENT_SHIFT == 0, "the relaunch loop is cut"
    ctl.n_applied += 1  # the record is applied later (request path / classic loop): a new want, the bit is back
    assert gr._arm_words()[1] >> pg.ARM_EVENT_SHIFT == 1
    w.close()


def test_r2_v100_the_same_pending_record_twice_suppresses_the_bit():
    p = _v100(True)
    assert p._arm_want() >> 32 == 1
    p._ev_suppress_want = 1  # what serve_forever sets on the second exit with an unchanged wanted record
    assert p._arm_want() == 1
    p.n_applied += 1
    assert p._arm_want() >> 32 == 1


def test_r1_v100_completion_of_the_swap_job_releases_the_idle_wait_by_event():
    h = types.SimpleNamespace(done=threading.Event(), kind="LAND", job=1, error=None, ms=0.0)
    p = _v100(True, inflight=(1, af.FP, h))
    got = {}

    def run():
        t0 = time.monotonic()
        p._wait_round(0, af._Ev(p, limit_s=1.0))
        got["t"] = time.monotonic() - t0

    th = threading.Thread(target=run)
    th.start()
    time.sleep(0.05)
    assert int(p.words_np[0]) == 0, "the job still runs: the wait is not released"
    h.done.set()
    p._release_idle_for_done_job()  # the swap thread's completion (see the _swap_done test below)
    th.join(2.0)
    assert got["t"] < 0.5 and (int(p.words_np[0]) >> 48) & 0xFF == p.K.soft_ctrl


def test_r1_v100_the_swap_done_hook_calls_the_release_at_completion(monkeypatch):
    """formhp-einecode-s5a-1110: PeerSwapData's ``on_done`` of a V100 seat is ``_swap_done`` (the swap thread, right after ``done``): the completion acks AND releases the idle armed wait."""
    h = types.SimpleNamespace(done=threading.Event(), kind="LAND", job=1, error=None, ms=0.0)
    p = _v100(True, inflight=(1, af.FP, h))
    p.dev = torch.device("cpu")
    p._ack_at_completion = lambda hh, t: None       # the ack itself is tested with the t2events double
    p._idle_ctx = (1, 5)
    h.done.set()
    p._swap_done(h, 0.0)
    assert int(p.words_np[0]) != 0, "the completion must release the idle armed wait"
    p._idle_ctx = None


def test_r1_v100_release_respects_a_stop_word_and_a_started_round():
    h = types.SimpleNamespace(done=threading.Event(), kind="LAND", job=1, error=None)
    h.done.set()
    p = _v100(True, inflight=(1, af.FP, h))
    p._idle_ctx = (1, 5)
    p.words_np[0] = 99  # a stop / gone word is already in the mirror
    p._release_idle_for_done_job()
    assert int(p.words_np[0]) == 99
    p.words_np[0] = 0
    p.words_np[1] = 1  # layer 0 started
    p._release_idle_for_done_job()
    assert int(p.words_np[0]) == 0
    p._idle_ctx = None
    p.words_np[1] = 0
    p._release_idle_for_done_job()
    assert int(p.words_np[0]) == 0, "no idle wait in progress"


def test_r3_the_kernel_exit_is_a_soft_ctrl_verdict_not_an_abort_error(psim, world, fabric_window_pointers):
    """Review R3: the exit stores LAST_CODE = WAIT_ABORTED like every mirror release. Nothing counts that as an error: _verdict reads the abort word
    (soft -> its code) and the magic; LAST_CODE is read only in the V100's error text and by the CPU door (other state)."""
    w = world(swap_cfg=cw.hot_cfg())
    grs = pp.attach_prearmed(psim, w)
    _arm_event(psim, grs)
    gr = next(iter(grs.values()))
    st = torch.zeros_like(gr._h_state)
    st[pg.ST_ABORT] = pg.soft_word(pg.SOFT_CTRL, 123)
    st[pg.ST_HDR] = torch.tensor(pg.IDLE_CTRL_MAGIC - (1 << 64), dtype=torch.int64)
    st[gr.state.C["FORMHP_DSTATE_LAST_CODE"] if hasattr(gr.state, "C") else 2] = 1  # FORMHP_WAIT_ABORTED
    gr._h_state.copy_(st)
    n0 = getattr(gr, "idle_ctrl_events", 0)
    assert gr._verdict(3, 0, None, 0.0) == pg.SOFT_CTRL
    assert gr.idle_ctrl_events == n0 + 1 and gr._ack_released and not gr.errors
    gr._ack_released = False
    st[pg.ST_HDR] = 0  # an ordinary mirror release (the tick's, a request decline's): same verdict, no kernel-exit count
    gr._h_state.copy_(st)
    assert gr._verdict(3, 0, None, 0.0) == pg.SOFT_CTRL and gr.idle_ctrl_events == n0 + 1 and not gr._ack_released
    w.close()
