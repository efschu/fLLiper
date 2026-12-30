# SPDX-License-Identifier: Apache-2.0
"""formhp-idleloop-1112 I3B5 (the software never plays with the cards' clocks; idle current goes down ONLY by removing the idle load): the V100 seats' idle wait
driven by the host's events -- the 3080 peer's step W (formhp_peerwake, I1B2) on the V100 round loop, plus the idle figure FORMHP-IDLEKPI for the V100.

What these tests pin (every docstring names the MUTANT that turns it red):
  * ``_idle_block``: the host said IDLE -> the round thread BLOCKS (no timeout, ~0 CPU) and returns at the next event; work that only its own edge can do (a control record, a finished
    job's boundary, a quiet window, a stage pass) REFUSES the block; the mark is taken BEFORE the checks (an event between check and wait is not lost)
  * the host's IDLE releases the armed spin through the soft CTRL word (only while layer 0 has not started, only into an empty mirror); ``_wait_round`` closes the race of an IDLE that
    came before the wait armed
  * a completion / quiet request wakes a BLOCKED thread but makes no wake step per round (ctx set = the old release path)
  * the real ``_serve_loop`` over a scripted device: IDLE = no graph replay, BUSY = rounds again
  * ``_wake_start``: switch / listener failure are named lines and keep the old armed spin; ``serve_forever`` starts it before the loop; the host's ringer includes the external seats
  * the V100 ceiling of the idle figure: 50 W (a 66 W spinning V100 is OVER, a 40 W quiet one OK); the V100 process' log carries the wake's and the figure's lines
"""
from __future__ import annotations

import os
import sys
import threading
import time
import types
import uuid

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_ackfrist_1107 as af  # noqa: E402
import test_formhp_idleload_v100_1112 as il  # noqa: E402
from flliper.srt import formhp_idle_kpi as K  # noqa: E402
from flliper.srt import formhp_peerwake as PW  # noqa: E402
from flliper.srt import formhp_worker_forward as FW  # noqa: E402
from flliper.srt.layers.moe import formhp_power_probe as PP  # noqa: E402

P = af.P


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    PW.reset_for_tests()
    K.reset_for_tests()
    monkeypatch.setenv("FLLIPER_FORMHP_SHM_DIR", "/nonexistent-" + uuid.uuid4().hex[:8])
    monkeypatch.setenv("FLLIPER_BOOT_TAG", uuid.uuid4().hex[:8])
    for k in ("FLLIPER_FORMHP_PEER_BELL", "FLLIPER_FORMHP_PEERWAKE_V100", "FLLIPER_FORMHP_EXTERNAL_PEERS"):
        monkeypatch.delenv(k, raising=False)
    yield
    pw = PW.peer_wake()
    if pw is not None:
        pw.close()
    K.reset_for_tests()
    PW.reset_for_tests()
    import logging

    for name in ("flliper.formhp.peerwake", "flliper.srt.formhp_idle_kpi"):   # the V100 log bridge must not leak into the other files of the process (caplog users)
        lg = logging.getLogger(name)
        for h in [h for h in lg.handlers if type(h).__name__ == "_WakeLogBridge"]:
            lg.removeHandler(h)
        lg.setLevel(logging.NOTSET)


def _until(cond, secs=5.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < secs:
        if cond():
            return True
        time.sleep(0.005)
    return False


def _wire(rank=3):
    """A REAL PeerWake of this process (the V100's ``ensure_peer``) and a REAL ringer to it, both ends announced -- over real abstract-unix sockets."""
    pw = PW.ensure_peer(rank)
    assert pw is not None
    PW.register_capability(PW.CAPS_ALL)
    rg = PW.configure_ringer(None, [rank])
    assert rg is not None
    return pw, rg


def _peer(wake_on=True):
    """The ackfrist V100 scaffold (real ``_wait_round`` / ``_apply_control`` bookkeeping) plus what ``_idle_block`` reads."""
    import queue

    p = af._v100()
    p._wake_on = wake_on
    p._quiet_q = queue.Queue()
    p.stage_svc = None
    return p


def _soft_ctrl_word(p) -> bool:
    w = int(p.words_np[0])
    return (w >> 56) == p.K.soft_reason and ((w >> 48) & 0xFF) == p.K.soft_ctrl


def _idle_blocked_thread(p):
    out = {}

    def run():
        out["r"] = p._idle_block()

    th = threading.Thread(target=run, name="blocked-edge", daemon=True)
    th.start()
    return th, out


# ------------------------------------------------------------------------------------------------------------------------------ (1) the block
def test_1_the_edge_blocks_on_idle_without_a_timeout_and_returns_at_the_next_event():
    """IDLE (complete ringer) -> the round thread waits; 0.4 s later it is still waiting and its CPU is ~0 (no poll, no sleep loop); BUSY brings it back (True). MUTANT: a
    timed wait / sleep loop -> thread CPU > 0.05 s or it returns on its own; the block never taken -> returns False at once -> red."""
    pw, rg = _wire()
    p = _peer()
    rg.ring(PW.CODE_BUSY)
    assert _until(lambda: pw.armed)
    rg.ring(PW.CODE_IDLE)
    assert _until(pw.idle_signalled)
    th, out = _idle_blocked_thread(p)
    time.sleep(0.2)
    me = str(th.native_id)
    before = K.thread_cpu_ticks()
    time.sleep(0.4)
    after = K.thread_cpu_ticks()
    assert th.is_alive() and "r" not in out, "the edge must wait for the host's next event"
    assert after[me][1] - before[me][1] <= 1, (before[me], after[me])
    rg.ring(PW.CODE_BUSY)
    th.join(3.0)
    assert not th.is_alive() and out["r"] is True
    assert p.stats["idle_blocks"] == 1


def test_2_no_block_while_busy_or_without_the_wake_or_with_the_switch_off():
    """BUSY (no IDLE yet) -> False at once; no PeerWake in the process -> False; ``_wake_on`` False (switch off / listener failed) -> False even with IDLE signalled. MUTANT: the
    ``_wake_on`` / ``idle_signalled`` guard is dropped -> a thread that waits for an IDLE that never comes (the old armed loop is the safe default) -> red."""
    def returns_false(peer) -> bool:
        """``_idle_block`` on a helper thread with a deadline: a mutant that waits where it must not fails the test instead of hanging the run."""
        th, out = _idle_blocked_thread(peer)
        th.join(1.0)
        return (not th.is_alive()) and out.get("r") is False

    p = _peer()
    assert returns_false(p)                              # no wake at all
    pw, rg = _wire()
    rg.ring(PW.CODE_BUSY)
    assert _until(lambda: pw.armed)
    assert returns_false(p)                              # BUSY
    rg.ring(PW.CODE_IDLE)
    assert _until(pw.idle_signalled)
    assert returns_false(_peer(wake_on=False))           # switched off
    rg.ring(PW.CODE_BUSY)                                # release a mutant's blocked helper thread (daemon anyway)


def _refused(p, why):
    pw, rg = _wire()
    rg.ring(PW.CODE_BUSY)
    assert _until(lambda: pw.armed)
    rg.ring(PW.CODE_IDLE)
    assert _until(pw.idle_signalled)
    th, out = _idle_blocked_thread(p)
    th.join(1.0)
    assert (not th.is_alive()) and out.get("r") is False, "work only this edge can do must not wait for an event"
    rg.ring(PW.CODE_BUSY)   # frees a mutant's blocked helper thread
    assert p.stats["idle_block_refused"].get(why) == 1, p.stats


def test_3a_a_pending_control_record_refuses_the_block():
    """A COMMIT in the inbox that the boundary has not applied: refuse (and say so). MUTANT: the pending check is dropped -> the thread waits with a record in the inbox until the
    next ring (the host's ack deadline) -> the call does not return -> red."""
    p = _peer()
    import struct

    p.win.put(af.CTL["inbox_flag"], struct.pack("<I", 1))
    _refused(p, "control record pending")


def test_3b_a_finished_job_whose_boundary_has_not_run_refuses_the_block():
    """A swap job done but ``_inflight`` still set: the boundary closes it, nothing else will. MUTANT: only ``inf is None`` is checked -> red."""
    p = _peer()
    p._inflight = (1, af.FP, types.SimpleNamespace(done=types.SimpleNamespace(is_set=lambda: True)))
    _refused(p, "job done, boundary not run")


def test_3c_a_quiet_window_refuses_the_block():
    """The stage asked a quiet window: this thread grants it at its edge. MUTANT: the queue check dropped -> red."""
    p = _peer()
    p._quiet_q.put(object())
    _refused(p, "quiet window asked")


def test_3e_a_stage_pass_refuses_the_block():
    """A stage pass runs beside the loop: it is not blocked from under it. MUTANT: the stage check dropped -> red."""
    q = _peer()
    q.stage_svc = types.SimpleNamespace(go=[], seat_pass_running=lambda: True)
    _refused(q, "stage pass")


def test_3d_a_job_in_flight_does_not_refuse_it_blocks_until_the_completion_event():
    """An unfinished job is no work for the boundary yet: block; its completion (``_release_idle_for_done_job`` from the swap thread, ctx None) wakes the thread. MUTANT: the
    completion makes no wake step -> the thread sleeps through the boundary of the finished job -> red."""
    pw, rg = _wire()
    p = _peer()
    done = threading.Event()
    p._inflight = (1, af.FP, types.SimpleNamespace(done=done))
    rg.ring(PW.CODE_BUSY)
    assert _until(lambda: pw.armed)
    rg.ring(PW.CODE_IDLE)
    assert _until(pw.idle_signalled)
    th, out = _idle_blocked_thread(p)
    time.sleep(0.3)
    assert th.is_alive()
    done.set()
    p._release_idle_for_done_job()    # the swap thread's completion (no armed wait: ctx None)
    th.join(3.0)
    assert not th.is_alive() and out["r"] is True


def test_4_an_event_between_the_check_and_the_wait_is_not_lost():
    """The mark is taken BEFORE the checks: a BUSY that lands inside ``_wake_refusal`` (after the idle check, before the wait) has moved the generation, the wait returns. MUTANT:
    ``mark()`` taken after the checks -> the thread waits for a change that already happened -> the call hangs (joined with a timeout) -> red."""
    pw, rg = _wire()
    p = _peer()
    rg.ring(PW.CODE_BUSY)
    assert _until(lambda: pw.armed)
    rg.ring(PW.CODE_IDLE)
    assert _until(pw.idle_signalled)
    real = p._wake_refusal

    def racing():
        rg.ring(PW.CODE_BUSY)
        assert _until(lambda: not pw.idle_signalled())   # the reader thread processed it: the generation moved
        return real()

    p._wake_refusal = racing
    th, out = _idle_blocked_thread(p)
    th.join(3.0)
    assert not th.is_alive() and out["r"] is True


# ------------------------------------------------------------------------------------------------------------------------------ (2) the release
def test_5_the_hosts_idle_releases_the_armed_spin_through_the_soft_ctrl_word():
    """IDLE rings the hook: with an armed wait (ctx set, layer 0 not started, empty mirror) the mirror gets the soft CTRL word and ``idle_release`` counts. MUTANT: no hook
    registered / a different soft code (stop would end the serve loop) -> red."""
    pw, rg = _wire()
    p = _peer()
    pw.hook("idle", id(p), p._release_idle_for_wake)
    p._idle_ctx = (1, 5)
    rg.ring(PW.CODE_BUSY)
    assert _until(lambda: pw.armed)
    assert int(p.words_np[0]) == 0
    rg.ring(PW.CODE_IDLE)
    assert _until(lambda: int(p.words_np[0]) != 0)
    assert _soft_ctrl_word(p) and int(p.words_np[0]) & 0xFFFFFFFF == 5
    assert p.stats["idle_release"] == 1


@pytest.mark.parametrize("case", ["no_ctx", "started", "word_present"])
def test_6_the_release_never_touches_a_round_in_progress_or_another_word(case):
    """No armed wait (ctx None), layer 0 already started (words[1] == want: the round is in progress) or another word already in the mirror (stop / gone / earlier release):
    nothing is written. MUTANT: the guards dropped -> an in-round word / a stop word overwritten -> red."""
    p = _peer()
    if case != "no_ctx":
        p._idle_ctx = (1, 5)
    if case == "started":
        p.words_np[1] = 1
    if case == "word_present":
        p.words_np[0] = (p.K.soft_reason << 56) | (p.K.soft_stop << 48) | 5
    before = (int(p.words_np[0]), int(p.words_np[1]))
    p._release_idle_for_wake()
    assert (int(p.words_np[0]), int(p.words_np[1])) == before and p.stats.get("idle_release", 0) == 0


def test_7_an_idle_that_came_before_the_wait_armed_is_caught_by_the_waits_first_check():
    """IDLE signalled BEFORE ``_wait_round`` arms (the hook found no ctx): the wait reads the state once right after setting ctx and releases itself, well before the fake
    device's 1.5 s limit. MUTANT: the state read in ``_wait_round`` removed -> the wait runs to the device's limit -> red."""
    pw, rg = _wire()
    p = _peer()
    p.K.idle_ctrl_event = None
    rg.ring(PW.CODE_BUSY)
    assert _until(lambda: pw.armed)
    rg.ring(PW.CODE_IDLE)
    assert _until(pw.idle_signalled)
    t0 = time.monotonic()
    p._wait_round(0, af._Ev(p, limit_s=1.5))
    assert time.monotonic() - t0 < 1.0 and _soft_ctrl_word(p)
    assert p.stats["idle_release"] == 1


def test_7b_a_busy_host_leaves_the_armed_wait_alone():
    """BUSY (or a switched-off wake): ``_wait_round`` releases nothing on its own state read. MUTANT: the read ignores ``idle_signalled`` -> every armed wait is released at once -> red."""
    pw, rg = _wire()
    p = _peer()
    rg.ring(PW.CODE_BUSY)
    assert _until(lambda: pw.armed)
    p._wait_round(0, af._Ev(p, limit_s=0.3))
    assert int(p.words_np[0]) == 0
    q = _peer(wake_on=False)
    q._wait_round(0, af._Ev(q, limit_s=0.3))
    assert int(q.words_np[0]) == 0


def test_8_a_completion_or_quiet_request_with_an_armed_wait_makes_no_wake_step():
    """With ctx set (``_wait_round`` calls both releases every round) the generation must NOT move: no thread wake per round. MUTANT: the poke without the ``ctx is None`` guard ->
    the generation moves on every round -> red. With ctx None it moves (that is the blocked thread's wake, test 3d)."""
    pw, rg = _wire()
    p = _peer()
    g0 = pw.mark()
    p._idle_ctx = (1, 5)
    p._release_idle_for_done_job()
    p._release_idle_for_quiet()
    assert pw.mark() == g0, "an armed wait is released by the word, never by a wake step"
    p._idle_ctx = None
    p._release_idle_for_quiet()
    assert pw.mark() == g0 + 1


# ------------------------------------------------------------------------------------------------------------------------------ (3) the real loop
def test_9_the_real_serve_loop_does_not_arm_while_the_host_is_idle_and_serves_again_on_busy():
    """The real ``_serve_loop`` over the scripted device (idleload scaffold): with the host IDLE no graph is replayed (no armed spin, the thread blocks); BUSY -> the rounds
    run to the end of the script. MUTANT: the block is not at the loop edge (or only after the arm) -> arm_graphs[8].n > 0 while IDLE -> red."""
    pw, rg = _wire()
    mp = pytest.MonkeyPatch()
    try:
        p = il._peer(mp, [None, None, None], graphs=(8,))
        p._wake_on = True
        import queue

        p._quiet_q = queue.Queue()
        p.stage_svc = None
        p._inflight = None
        p.win = af._Win()
        p.ctl = af.CTL
        rg.ring(PW.CODE_BUSY)
        assert _until(lambda: pw.armed)
        rg.ring(PW.CODE_IDLE)
        assert _until(pw.idle_signalled)
        out = {}
        th = threading.Thread(target=lambda: out.setdefault("r", il.P.V100Peer._serve_loop(p)), name="serve", daemon=True)
        th.start()
        time.sleep(0.5)
        assert th.is_alive() and p.arm_graphs[8].n == 0 and p.graphs[8].n == 0, "armed while the host is idle"
        assert p.stats.get("idle_blocks", 0) >= 1
        rg.ring(PW.CODE_BUSY)
        th.join(5.0)
        assert not th.is_alive() and out["r"] == "script end"
        assert p.stats["rounds"] >= 1
    finally:
        mp.undo()


def test_10_the_loop_edge_order_in_the_source():
    """``_idle_block`` sits after the quiet boundary and BEFORE the stage block (which must fall through to the round) and the arm words; ``serve_forever`` starts the wake before ``_serve_loop``. MUTANT: either moved -> red."""
    src = open(os.path.join(af.MOE, "formhp_v100_peer.py")).read()
    loop = src[src.index("    def _serve_loop(self)"):src.index("    def _serve_cold_round(")]
    assert loop.index("self._quiet_boundary()") < loop.index("self._idle_block()") < loop.index("detached_round_async") < loop.index("# arm words: d_state round/abort")
    fe = src[src.index("    def serve_forever(self)"):src.index("    def _notify_serving(")]
    assert fe.index("self._wake_start()") < fe.index("self._serve_loop()")


# ------------------------------------------------------------------------------------------------------------------------------ (4) the start
def _start_env(monkeypatch, lines, kpi_calls):
    monkeypatch.setattr(P, "log", lambda s: lines.append(s))
    monkeypatch.setattr(K, "start_for_peer", lambda wake, rank, dev, env=None, log=None: kpi_calls.append((wake, rank, dev, log)))


def test_11_wake_start_listens_hooks_idle_starts_the_figure_and_names_itself(monkeypatch):
    """The listener is up (address of this key / rank), the IDLE hook is registered, ``_wake_on`` is True, the idle figure gets THIS process' wake, rank, device and the V100
    log, and one line names the mode. MUTANT: hook / figure start / line missing -> red."""
    lines, calls = [], []
    _start_env(monkeypatch, lines, calls)
    p = _peer(wake_on=False)
    p.rank, p.dev = 3, torch.device("cpu")
    p._wake_start()
    pw = PW.peer_wake()
    assert pw is not None and p._wake_on is True
    assert id(p) in pw._hooks["idle"]
    assert len(calls) == 1 and calls[0][0] is pw and calls[0][1] == 3 and calls[0][2] == p.dev and calls[0][3] is P.log
    assert any("FORMHP-PEERWAKE V100 rank 3: listening" in x for x in lines), lines


def test_12_switch_off_and_listener_failure_are_named_and_keep_the_old_spin(monkeypatch):
    """FLLIPER_FORMHP_PEERWAKE_V100=0 / FLLIPER_FORMHP_PEER_BELL=0 -> no listener, ``_wake_on`` False, a named OFF line; a failing ensure_peer -> a named line, still the old armed
    spin; an exception inside -> a named line (the peer serves). MUTANT: a silent return / an exception out of ``_wake_start`` -> red."""
    for name in ("FLLIPER_FORMHP_PEERWAKE_V100", "FLLIPER_FORMHP_PEER_BELL"):
        lines, calls = [], []
        _start_env(monkeypatch, lines, calls)
        monkeypatch.setenv(name, "0")
        p = _peer(wake_on=False)
        p.rank = 3
        p._wake_start()
        assert p._wake_on is False and PW.peer_wake() is None
        assert len(calls) == 1 and calls[0][0] is None, "no wake: the figure still starts (the TICK line, host=NOWAKE), without an episode wake"
        assert any("OFF" in x and "armed spin stays" in x for x in lines), lines
        monkeypatch.delenv(name)
    lines, calls = [], []
    _start_env(monkeypatch, lines, calls)
    monkeypatch.setattr(PW, "ensure_peer", lambda rank, key=None: None)
    p = _peer(wake_on=False)
    p.rank = 3
    p._wake_start()
    assert p._wake_on is False and any("listener is not up" in x for x in lines), lines
    lines.clear()

    def boom(rank, key=None):
        raise RuntimeError("x")

    monkeypatch.setattr(PW, "ensure_peer", boom)
    p._wake_start()
    assert p._wake_on is False and any("not started (RuntimeError: x)" in x for x in lines), lines


def test_13_the_wake_and_figure_loggers_reach_the_v100_log(monkeypatch):
    """The V100 process has no logging config: the two named loggers are bridged into ``log``. MUTANT: no bridge -> the INFO lines of formhp_peerwake / formhp_idle_kpi vanish -> red."""
    import logging

    lines = []
    monkeypatch.setattr(P, "log", lambda s: lines.append(s))
    P._bridge_wake_logging()
    P._bridge_wake_logging()   # idempotent
    logging.getLogger("flliper.formhp.peerwake").info("hello wake")
    logging.getLogger("flliper.srt.formhp_idle_kpi").info("hello kpi")
    assert lines == ["hello wake", "hello kpi"], lines


def test_14_the_hosts_ringer_includes_the_external_seats_unless_switched_off(monkeypatch):
    """4 peers, 2 external (the V100 seats): the ringer rings all four; FLLIPER_FORMHP_PEERWAKE_V100=0 -> the old rule (TP peers only); no external -> all. MUTANT: the old
    ``peers[:len-ext]`` kept unconditionally -> the V100 never hears IDLE -> red."""
    rt = types.SimpleNamespace(exchange=types.SimpleNamespace(geometry=types.SimpleNamespace(peers=(1, 2, 3, 4))))
    monkeypatch.setenv("FLLIPER_FORMHP_EXTERNAL_PEERS", "2")
    FW.install_formhp_host_runtime(rt)
    assert PW._RINGER is not None and PW._RINGER.ranks == [1, 2, 3, 4]
    PW.reset_for_tests()
    monkeypatch.setenv("FLLIPER_FORMHP_PEERWAKE_V100", "0")
    FW.install_formhp_host_runtime(rt)
    assert PW._RINGER.ranks == [1, 2]
    PW.reset_for_tests()
    monkeypatch.delenv("FLLIPER_FORMHP_PEERWAKE_V100")
    monkeypatch.setenv("FLLIPER_FORMHP_EXTERNAL_PEERS", "0")
    FW.install_formhp_host_runtime(rt)
    assert PW._RINGER.ranks == [1, 2, 3, 4]


def test_15_a_v100_seat_that_is_not_listening_is_only_a_counted_failed_connect():
    """The ringer to a rank with no listener (old-style V100 elsewhere, not yet serving): ring() never raises, counts the failure; the next ring tries again. MUTANT: an
    exception / a blocking connect -> red."""
    rg = PW.PeerRinger(uuid.uuid4().hex[:16], [7])
    rg.ring(PW.CODE_BUSY)
    rg.ring(PW.CODE_IDLE)
    assert rg.counters["failed"] == 2 and rg.counters["connects"] == 0


# ------------------------------------------------------------------------------------------------------------------------------ (5) the V100 figure
def test_16_the_v100_ceiling_separates_the_spinning_card_from_the_quiet_one():
    """06.11.: V100 idle at 100 % / ~66 W spinning vs ~40 W quiet (412). The old 75 W ceiling passed the spinning card. 50 W: 66 W P0 /
    1380 MHz is OVER, 40 W at 135 MHz OK. MUTANT: the ceiling back at 75 -> the spinning card reads OK -> red."""
    assert PP.limits_for("v100")[0] == 50.0 and PP.limits_for("3080")[0] == 60.0
    assert K.card_label("Tesla V100-PCIE-16GB") == "v100" and K.card_label("Tesla V100-SXM2-16GB") == "v100"
    ok_spin, txt = PP.PowerAcceptance(*PP.limits_for("v100")[:2]).evaluate(PP.summarize([{"pstate": 0, "sm_mhz": 1380, "mem_mhz": 877, "watts": 66.0, "util": 100}] * 5))
    assert not ok_spin and "watt 66 > 50" in txt
    ok_quiet, _ = PP.PowerAcceptance(*PP.limits_for("v100")[:2]).evaluate(PP.summarize([{"pstate": 0, "sm_mhz": 135, "mem_mhz": 877, "watts": 40.0, "util": 0}] * 5))
    assert ok_quiet


def test_17_the_idle_figure_runs_for_a_v100_over_a_real_wake_and_logs_into_the_v100_log():
    """An IdleKpi for card 'v100' over a real PeerWake: IDLE -> one FORMHP-IDLEKPI line with card=v100 and the V100 verdict (66 W spinning -> OVER, spin_share_gpu 1.000), routed
    to the ``log`` it was given. MUTANT: the card kind falls to the 3080 ceiling / the line is dropped -> red."""
    pw, rg = _wire(1)
    lines = []

    class Reader:
        notes: list = []

        def read(self):
            return {"pstate": 0, "sm_mhz": 1380, "mem_mhz": 877, "watts": 66.0, "util": 100}

    k = K.IdleKpi(pw, 1, "v100", "0000:11:00.0", lambda: Reader(), settle_s=0.0, window_s=0.25, hz=20.0, log=lines.append)
    rg.ring(PW.CODE_BUSY)
    assert _until(lambda: pw.armed)
    k.start()
    rg.ring(PW.CODE_IDLE)
    assert _until(lambda: len(lines) == 1)
    assert "card=v100" in lines[0] and "verdict=OVER" in lines[0] and "spin_share_gpu=1.000" in lines[0] and "watt<=50" in lines[0], lines[0]
    k.stop()


def test_18_start_for_peer_names_the_ceiling_and_uses_the_given_log(monkeypatch):
    """``start_for_peer(..., log=...)`` (the V100 process has no logging): the arming line goes to that log and names the ceiling of the card (V100: 50 W). MUTANT: the line goes to
    the module logger (invisible in the V100 process) -> red."""
    pw, _rg = _wire(1)
    props = types.SimpleNamespace(name="Tesla V100-PCIE-16GB", pci_domain_id=0, pci_bus_id=0x11, pci_device_id=0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: props)
    lines = []
    k = K.start_for_peer(pw, 3, torch.device("cpu"), env={}, log=lines.append)
    assert k is not None
    assert any("idle measurement armed card=v100 bus=0000:11:00.0" in x and "ceiling=50W/450MHz(v100)" in x for x in lines), lines
    k.stop()
