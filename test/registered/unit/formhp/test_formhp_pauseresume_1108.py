# SPDX-License-Identifier: Apache-2.0
"""formhp-pauseresume-1108: the round-boundary pause of a RUN must never lose its resume.

Boot _1108_115411 (image 230v7n, 2cfdde218): round 4319 waited at its pause for the whole 30 s timeout
(``FORMHP-CXXRUN ... op 0 (run.pause) code -1006 pause: no resume within its timeout``), ADMISSION-WEDGE "NO decode round for
26.2s / 36.2s", RUN off, the batch aborted. The scheduler thread was alive the whole time (it took four new requests)
and the hand-back's fill was waiting for exactly the next round (``fill_wait_ms=30010`` with ``land_ms=3.7``).

Cause: ``RunDriver.request_pause`` reset ``at = 0, resume = 0`` before arming ``req``. An ask right after ``resume_pause(p)`` --
the hand-back's "land busy" re-ask in the next scheduler iteration (``handback_serve`` -> ``_sp_wanted``), a swap commit --
overwrote the resume word before the engine thread (``formhp_rl_host_pause``: 2000 spins, then 20 us naps) had read it. Round p
kept waiting, ``at`` read 0 (``paused_round()`` None: nothing for the scheduler to serve) and ``_ask_pause`` took the armed ``req``
as a pending pause -- nobody resumed round p until the engine's own timeout.

Fix: inside a RUN the resume word is monotone and ``at`` belongs to the engine; the ask writes ``req`` only. No timer, no new work
on the scheduler thread. These tests drive the real ``RunDriver`` pause methods and the real ``_ask_pause`` against (1) an exact
model of the C++ op with a fixed interleaving and (2) the real ``formhp_rl_host_pause`` of the g++-built round-loop library."""

from __future__ import annotations

import ctypes
import threading
import time
import types

import pytest

torch = pytest.importorskip("torch")

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=20, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


def _mods():
    from flliper.srt.speculative import formhp_df_run as dfr
    from flliper.srt.speculative import formhp_round_loop as rl
    from flliper.srt.speculative import formhp_round_run as rr

    return dfr, rl, rr


class _Drv:
    """The pause state of a RunDriver with its real pause methods (no engine, no ring): ``running`` = (pid, first round)."""

    def __init__(self, rr, rl, next_round: int, first: int = 0):
        self.pause = rl.PauseC()
        self.running = (0, int(first))
        self.engine = types.SimpleNamespace(next_round=lambda: self._next)
        self._next = int(next_round)
        self._paused_rounds = {}
        self.pauses = 0
        self._t_ready = None
        self._rr = rr

    def request_pause(self):
        return self._rr.RunDriver.request_pause(self)

    def _first_unfinished_round(self):
        return self._rr.RunDriver._first_unfinished_round(self)

    def paused_round(self):
        return self._rr.RunDriver.paused_round(self)

    def resume_pause(self, r):
        return self._rr.RunDriver.resume_pause(self, r)

    def _pause_clear(self):
        return self._rr.RunDriver._pause_clear(self)


class _EngineModel:
    """formhp_rl_host_pause (formhp_round_loop.cpp) step by step: ``enter`` = the op's head (req test, req = 0, at = round + 1),
    ``released`` = one test of its wait loop (resume >= round + 1)."""

    def __init__(self, p):
        self.p = p

    def enter(self, rnd: int) -> bool:
        req = int(self.p.req)
        if req == 0 or rnd < req:
            return False  # no pause for this round
        self.p.req = 0
        self.p.at = rnd + 1
        return True

    def released(self, rnd: int) -> bool:
        return int(self.p.resume) >= rnd + 1


def test_an_ask_right_after_the_resume_does_not_take_the_resume_back():
    """The fixed interleaving of the boot: pause p served and resumed, the next iteration asks again BEFORE the engine thread read
    the resume. Round p must go on, and the new ask must pause the next round (served normally)."""
    dfr, rl, rr = _mods()
    F = 4313
    drv = _Drv(rr, rl, next_round=4319, first=F)
    eng = _EngineModel(drv.pause)
    dfr._ask_pause(drv)                      # the hand-back asks
    assert int(drv.pause.req) == 4319
    assert eng.enter(4319)                   # round 4319 waits at its pause
    assert not eng.released(4319)
    p = drv.paused_round()
    assert p == 4319                         # the scheduler sees it ...
    drv.resume_pause(p)                      # ... serves the boundary ("land busy") and resumes
    dfr._ask_pause(drv)                      # next iteration: the re-ask, the engine thread still napping
    assert eng.released(4319), "the re-ask took the resume back: round 4319 waits for the 30 s timeout (-1006)"
    assert drv.paused_round() is None        # nothing waits now
    drv._next = 4320
    assert eng.enter(4320)                   # the re-ask pauses the next round ...
    assert drv.paused_round() == 4320        # ... and the scheduler sees that one
    drv.resume_pause(4320)
    assert eng.released(4320)


def test_a_pending_pause_is_still_never_rearmed():
    """§17 kept: an ask while a pause is armed or a round waits at it arms nothing (one pause for every asker)."""
    dfr, rl, rr = _mods()
    drv = _Drv(rr, rl, next_round=20, first=10)
    eng = _EngineModel(drv.pause)
    calls = []
    real = drv.request_pause
    drv.request_pause = lambda: (calls.append(1), real())[1]
    dfr._ask_pause(drv)
    assert calls == [1]
    dfr._ask_pause(drv)                      # armed, not reached
    assert calls == [1]
    assert eng.enter(20)
    dfr._ask_pause(drv)                      # a round waits at it
    assert calls == [1] and drv.paused_round() == 20
    drv.resume_pause(20)
    dfr._ask_pause(drv)                      # resumed: a new pause
    assert calls == [1, 1]
    assert eng.released(20)


def test_a_new_pause_still_waits_after_earlier_resumes():
    """The monotone resume word never lets a later pause through by itself: every later round is > the last resume."""
    dfr, rl, rr = _mods()
    drv = _Drv(rr, rl, next_round=5, first=5)
    eng = _EngineModel(drv.pause)
    for r in (5, 6, 9, 30):
        drv._next = r
        dfr._ask_pause(drv)
        assert eng.enter(r)
        assert not eng.released(r), f"round {r}: a stale resume word released a new pause"
        assert drv.paused_round() == r
        drv.resume_pause(r)
        assert eng.released(r)


def test_the_run_start_and_clear_still_reset_the_words():
    """Between RUNs the words start from zero (``start``); ``_pause_clear`` (finish / end) releases a waiting round at once."""
    dfr, rl, rr = _mods()
    drv = _Drv(rr, rl, next_round=7, first=7)
    eng = _EngineModel(drv.pause)
    dfr._ask_pause(drv)
    assert eng.enter(7)
    drv._pause_clear()
    assert eng.released(7)
    assert int(drv.pause.req) == 0 and int(drv.pause.at) == 0


def _real_lib(rl):
    try:
        L = rl.lib()
    except Exception as exc:  # noqa: BLE001 -- no g++ here: the model tests above carry the case
        pytest.skip(f"round loop library unavailable: {exc}")
    fn = L.formhp_rl_host_pause
    fn.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
    fn.restype = ctypes.c_int
    return fn


def test_the_real_cxx_pause_keeps_its_resume_under_an_immediate_reask():
    """The real ``formhp_rl_host_pause`` on a thread (ctypes releases the GIL), the scheduler's serve + immediate re-ask on this one,
    while the C++ wait is in its nap phase. Every pause must return OK (0); before the fix most trials ended -1006."""
    dfr, rl, rr = _mods()
    fn = _real_lib(rl)
    fails = []
    for i in range(24):
        r0 = 100 + 10 * i
        drv = _Drv(rr, rl, next_round=r0, first=r0)
        drv.pause.timeout_ns = 250_000_000  # 0.25 s: the boot's 30 s net, shortened
        dfr._ask_pause(drv)
        out = {}
        th = threading.Thread(target=lambda: out.__setitem__("rc", fn(ctypes.addressof(drv.pause), 0, r0)), daemon=True)
        th.start()
        t_end = time.monotonic() + 2.0
        while drv.paused_round() != r0:
            assert time.monotonic() < t_end, "the engine never reached its pause"
            time.sleep(0)
        time.sleep(0.002)                    # past the 2000 spins: the wait naps 20 us per test, as in a served boundary
        drv.resume_pause(r0)
        dfr._ask_pause(drv)                  # the re-ask of the next iteration
        th.join(5.0)
        assert not th.is_alive()
        if out.get("rc") != 0:
            fails.append((i, out.get("rc")))
        # the re-ask arms the NEXT round's pause: the real op pauses round r0 + 1 and resumes on its resume
        out2 = {}
        th2 = threading.Thread(target=lambda: out2.__setitem__("rc", fn(ctypes.addressof(drv.pause), 0, r0 + 1)), daemon=True)
        th2.start()
        t_end = time.monotonic() + 2.0
        while drv.paused_round() != r0 + 1:
            if not th2.is_alive():
                break
            assert time.monotonic() < t_end, "the re-ask's pause never arrived"
            time.sleep(0)
        if th2.is_alive():
            drv.resume_pause(r0 + 1)
        th2.join(5.0)
        assert not th2.is_alive()
        if out2.get("rc") != 0:
            fails.append((i, "next", out2.get("rc")))
    assert not fails, f"pauses without their resume (rc -1006 = the 30 s timeout of the boot): {fails}"


# --------------------------------------------------------------------------------------------------------------------------------
# (B) robustness: one pause timeout ends the RUN at that boundary; the engine stays on for the next RUN (230v7p: after the
# -1006 "stage=run OFF by=disabled" and a DEFECT not_in_run for every later round -- the decode on Python rounds for the boot).

def test_a_pause_timeout_ends_the_run_at_its_boundary_and_the_engine_stays_on(caplog):
    import logging

    import test_formhp_cxxrun_s1_1105 as s1

    _dfr, rl, rr = _mods()
    try:
        L = rl.lib()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"round loop library unavailable: {exc}")
    caplog.set_level(logging.INFO)
    rr.reset_for_tests()
    w = s1.World(L)
    try:
        s1._skip_python_rounds(w, 5)
        w.run.install(0, w.body)
        w.run.pause.timeout_ns = 200_000_000           # the 30 s net, shortened (start() keeps timeout_ns)
        assert w.run.start(0, 5, grant=1 << 40)         # no grant end on a loaded host: the engine runs ahead of the consumer
        r = w.run.request_pause()                       # a pause nobody resumes: the engine's timeout fires (-1006)
        end = None
        t_end = time.monotonic() + 30.0
        while end is None:                              # the scheduler's per-iteration call (never finish(): it would clear the pause)
            end = w.run.step()                          # (the end's drain may wait for the last publish on a loaded host: no clock on it)
            if end is None:
                assert time.monotonic() < t_end, "the pause timeout never ended the RUN"
        assert end.error is None, end
        assert end.status == "declined" and end.why == "pause_timeout", end
        assert end.next_round >= r and end.rounds == end.next_round - 5   # the first round >= req waits (one may be in flight)
        assert w.run.disabled is None
        assert int(getattr(w.run, "pause_timeouts", 0)) == 1
        assert any("PAUSE-TIMEOUT n=1" in m for m in caplog.messages)
        # the next RUN starts where the boundary was and its rounds continue the same device state
        assert w.run.start(0, end.next_round, grant=4)
        end2 = w.run.finish()
        assert end2.error is None and end2.why == "grant" and end2.rounds == 4
        s1._check_equal(w, 5, end.rounds + 4)
    finally:
        w.close()
        rr.reset_for_tests()


def test_other_engine_errors_still_turn_the_run_off():
    """Only the op-0 pause timeout is a boundary; any other engine error keeps today's rule (device state of the round unknown)."""
    import test_formhp_cxxrun_s1_1105 as s1

    _dfr, rl, rr = _mods()
    try:
        L = rl.lib()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"round loop library unavailable: {exc}")
    rr.reset_for_tests()
    w = s1.World(L)
    try:
        s1._skip_python_rounds(w, 5)
        fail = s1._NATIVE_T(lambda args, user, rnd, stream: 77 if rnd == 9 else 0)
        body = [rl.Op(rl.OP_NATIVE, a=ctypes.cast(fail, ctypes.c_void_p).value, name="native.probe")] + w.body
        w.run.install(0, body, keep=[fail])
        assert w.run.start(0, 5, grant=10_000)
        end = w.run.finish()
        assert end.status == "error" and "77" in end.error
        assert w.run.disabled
    finally:
        w.close()
        rr.reset_for_tests()


def test_dfrun_end_of_a_pause_timeout_aborts_nothing_and_keeps_the_run_on():
    """The worker's side (formhp_df_run.DfRun.end): the RunEnd the driver now returns for a lost resume (declined / pause_timeout,
    no error) -- no request aborted, ``disabled`` unset, the next offer is a RUN again. Today's rule for a real engine error stays
    (test_formhp_cxxrun_s2b2_1105::test_engine_error_disables_the_run_and_aborts_the_batch_by_name)."""
    import test_formhp_cxxrun_s2b2_1105 as s2

    _dfr, rl, rr = _mods()
    try:
        L = rl.lib()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"round loop library unavailable: {exc}")
    w = s2.World(L)
    try:
        s2._armed(w)
        offer = w.run.offer(w.batch)
        assert not isinstance(offer, str)
        end = rr.RunEnd(status="declined", why="pause_timeout", why_row=0, why_value=0, events=["new_request"], first_round=offer[2],
                        rounds=0, next_round=offer[2], error=None)
        w.run.end(w.batch, end)
        assert not any(getattr(r, "aborted", None) for r in w.reqs)
        assert not getattr(w.run, "disabled", None)
        s2._armed(w)
        assert not isinstance(w.run.offer(w.batch), str)
        w.run.cancel(w.batch)
    finally:
        w.close()


# --------------------------------------------------------------------------------------------------------------------------------
# (B) review M1: a switch's successor program (formhp_df_switch: install(..., pre=[gate_load_op], live=True)) has the pause at op 1.

def _timeout_with_pre(pre_kind: str):
    """A RUN whose program carries ``pre`` ahead of the pause; a pause nobody resumes. Returns (end, driver, world-closer)."""
    import test_formhp_cxxrun_s1_1105 as s1

    _dfr, rl, rr = _mods()
    try:
        L = rl.lib()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"round loop library unavailable: {exc}")
    rr.reset_for_tests()
    w = s1.World(L)
    s1._skip_python_rounds(w, 5)
    if pre_kind == "first_only_host_like":
        pre = [rl.Op(rl.OP_NOP, flags=rl.F_FIRST_ONLY, name="pre.gate_load_stub")]   # the gate load's place: no stream work
    else:
        ex = w.drv.register(lambda: None)
        pre = [rl.Op(rl.OP_GRAPH, a=ex, name="pre.stream_work")]                     # stream work ahead of the pause
    w.run.install(0, w.body, pre=pre)
    w.run.pause.timeout_ns = 200_000_000
    assert w.run.start(0, 5, grant=1 << 40)
    w.run.request_pause()
    end = None
    t_end = time.monotonic() + 30.0
    while end is None:
        end = w.run.step()
        if end is None:
            assert time.monotonic() < t_end, "the pause timeout never ended the RUN"
    return end, w


def test_a_pause_timeout_behind_a_pre_op_is_still_a_boundary_end():
    _dfr, rl, rr = _mods()
    end, w = _timeout_with_pre("first_only_host_like")
    try:
        names = [op.name for op in w.run.engine.programs[0].ops]
        assert names[:2] == ["pre.gate_load_stub", "run.pause"]          # the pause is op 1, as in a switch's successor
        assert end.error is None and end.why == "pause_timeout", end
        assert w.run.disabled is None and int(getattr(w.run, "pause_timeouts", 0)) == 1
        assert w.run.start(0, end.next_round, grant=4)
        end2 = w.run.finish()
        assert end2.error is None and end2.why == "grant"
    finally:
        w.close()
        rr.reset_for_tests()


def test_a_pause_timeout_behind_stream_work_still_turns_the_run_off():
    """Counter-check: ahead of the pause a stream op was queued -- the round's device state is not a clean boundary, today's rule."""
    _dfr, rl, rr = _mods()
    end, w = _timeout_with_pre("stream")
    try:
        assert end.status == "error" and "-1006" in (end.error or ""), end
        assert w.run.disabled
    finally:
        w.close()
        rr.reset_for_tests()
