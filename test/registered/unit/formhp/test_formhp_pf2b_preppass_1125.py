# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-preppass-1125 (222b): while a layer-bound episode is expected or prepared up to the LEND, today's pass takes a SMALL width.

Z1D30 (acb2e08a42): "0ce653 28864+43008", "c1b353 31232+81920" -- two passes of today's path (14 464 + 14 400 rows at ~3.3k tok/s) in front
of the READY, the episode got 43 008 of 72 064 tokens (Z1D24: "14464+57344"). The passes in front only bridge the time until the LEND goes out with a
forward. CPU only, plain pytest, never -n."""
from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402


@pytest.fixture()
def EX(monkeypatch):
    from flliper.srt import formhp_pf2b_exec as ex
    from flliper.srt import formhp_pf2b_gate as gate

    monkeypatch.delenv(ex.PREP_PASS_ROWS_ENV, raising=False)
    monkeypatch.setattr(ex, "_warm_waiting", lambda s: False)
    monkeypatch.setattr(ex, "_sched_alone", lambda s: True)
    monkeypatch.setattr(gate, "force_left", lambda: 0)
    monkeypatch.setattr(gate, "force_min_tokens", lambda: 8192)
    old = dict(ex._EX)
    ex._EX["ex"] = None
    ex._EX.pop("prep_seam", None)
    monkeypatch.setenv(ex.PREP_PASS_MAX_ENV, "1000")       # (222c) the budget has its own test
    ex._PREP_SMALL.update(n=0, rem=-1)
    yield ex
    ex._EX.clear()
    ex._EX.update(old)


def _run(ex, phase):
    ex._EX["ex"] = types.SimpleNamespace(run=types.SimpleNamespace(phase=phase, episode=3))


def test_222b_small_while_the_attempt_stands_before_the_lend_and_not_after(EX):
    for ph, want in (("plan", True), ("book", True), ("swap", True), ("lend", True), ("lendopen", False), ("arm", False), ("ready", False)):
        _run(EX, ph)
        assert EX._prep_expected(57600, None) is want, ph
        EX._EX["prep_seam"] = EX._prep_expected(57600, None)
        assert EX._prep_pass_rows(14400, 57600, None) == (4096 if want else None), ph
        assert EX.attempt_in_prep() is (ph != "ready")                   # (222a)'s room cap stands for the whole preparation
    # an attempt that ENDED is none: the next request's expectation is the forced rule again
    _run(EX, "ended")
    assert EX._prep_expected(57600, None) is False and EX.attempt_in_prep() is False


def test_222b_no_attempt_yet_only_a_forced_episode_is_expected(EX, monkeypatch):
    from flliper.srt import formhp_pf2b_gate as gate

    assert EX._prep_expected(72000, None) is False                       # unforced: the first forward keeps today's width (no verdict yet)
    monkeypatch.setattr(gate, "force_left", lambda: 3)
    assert EX._prep_expected(72000, None) is True and EX._prep_expected(8000, None) is False     # a rest below the forced minimum / a few passes: no
    EX._EX["prep_seam"] = True
    assert EX.attempt_in_prep() is True                                  # the room of that first pass is capped too ((222a))
    assert EX._prep_pass_rows(14464, 72000, None) == 4096 and EX._prep_pass_rows(2048, 72000, None) is None    # never MORE than decided


def test_222b_never_for_a_warm_up_or_a_shared_forward_and_the_switch(EX, monkeypatch):
    _run(EX, "plan")
    monkeypatch.setattr(EX, "_sched_alone", lambda s: False)
    assert EX._prep_expected(57600, None) is False
    monkeypatch.setattr(EX, "_sched_alone", lambda s: True)
    monkeypatch.setattr(EX, "_warm_waiting", lambda s: True)
    assert EX._prep_expected(57600, None) is False
    monkeypatch.setattr(EX, "_warm_waiting", lambda s: False)
    monkeypatch.setenv(EX.PREP_PASS_ROWS_ENV, "8192")                    # read at every seam: the switch file changes it in the running server
    EX._EX["prep_seam"] = EX._prep_expected(57600, None)
    assert EX._prep_pass_rows(14400, 57600, None) == 8192
    monkeypatch.setenv(EX.PREP_PASS_ROWS_ENV, "0")
    assert EX._prep_expected(57600, None) is False and EX.prep_pass_rows() == 0
    EX._EX["prep_seam"] = False
    assert EX._prep_pass_rows(14400, 57600, None) is None


def test_222c_a_request_bridges_with_a_few_small_passes_only_and_the_next_request_starts_anew(EX, monkeypatch):
    """Z1D32 (c5a23000d2): no episode came about (the V100 rooms were not lent), a forced episode stayed due, and every pass of
    the request ran at 4096 rows -- 125k in 60 s where today's path alone takes ~33 s."""
    monkeypatch.setenv(EX.PREP_PASS_MAX_ENV, "3")
    EX._PREP_SMALL.update(n=0, rem=-1)
    EX._EX["prep_seam"] = True
    rem, got = 124800, []
    for _ in range(6):                                  # six seams of ONE request: its rest shrinks by what each pass took
        r = EX._prep_pass_rows(14400, rem, None)
        got.append(r)
        rem -= r if r else 14400
    assert got == [4096, 4096, 4096, None, None, None]
    assert EX._prep_pass_rows(14400, 206000, None) == 4096      # a new request (a rest larger than the last seam's): its own budget
    monkeypatch.delenv(EX.PREP_PASS_MAX_ENV, raising=False)
    assert EX.prep_pass_max() == 4


def test_239_an_ended_run_does_not_hide_the_seams_expectation_from_the_room_cap(EX, monkeypatch):
    """Z1D42 (3a03d184b8): "CHUNK-ROOM host expert slots give 9144 MiB (was 18) for a 16384-row chunk" at the first forward of a request
    whose predecessor's run still stood (ended) -> "READY room=9906 ... resident=26", 125k 41.1 s / 206k 55.3 s."""
    monkeypatch.delenv(EX.SEAM_AFTER_ENDED_ENV, raising=False)
    _run(EX, "ended")
    EX._PREP_SMALL.update(n=1, rem=-1)                                  # the request before bridged with one small pass
    EX._EX["prep_seam"] = True                                           # ... and (222b) expects an episode at this seam
    assert EX.attempt_in_prep() is True                                  # the room of this first pass is capped ((222a))
    EX._EX["prep_seam"] = False
    assert EX.attempt_in_prep() is False                                 # no episode expected at this seam: today's room
    EX._EX["prep_seam"] = True
    EX._PREP_SMALL["n"] = EX.prep_pass_max()                             # (222c) the request's attempts kept being refused: today's room back
    assert EX.attempt_in_prep() is False
    EX._PREP_SMALL["n"] = 0
    monkeypatch.setenv(EX.SEAM_AFTER_ENDED_ENV, "0")
    assert EX.attempt_in_prep() is False                                 # the switch off: an ended run means "no attempt", as before
    monkeypatch.delenv(EX.SEAM_AFTER_ENDED_ENV, raising=False)
    _run(EX, "ready")
    assert EX.attempt_in_prep() is False                                 # a READY episode is (219)'s case, never the cap's


def test_240_the_end_of_a_stage_pass_waits_for_what_came_home_and_measures_it(EX, monkeypatch, caplog):
    """Z1D39 episode 19: turn 1 "0.0000000000000000", the same question from the saved fork node "0.03 s" -- the saved state is right, the
    answer generated out of the live state right behind the episode is not."""
    import time as _t

    monkeypatch.delenv(EX.PASS_END_SYNC_ENV, raising=False)
    EX.PASS_END_SYNC_STATS.update(n=0, ms=0.0, max_ms=0.0, over_5ms=0)
    run = types.SimpleNamespace(episode=19, clock={})
    calls = []
    assert EX._pass_end_sync(run, 1, sync=lambda: calls.append("quick")) < EX.PASS_END_SYNC_SAY_MS       # nothing pending: no line
    with caplog.at_level("INFO"):
        ms = EX._pass_end_sync(run, 2, sync=lambda: (_t.sleep(0.02), calls.append("late"))[1])
    assert ms >= 15.0 and calls == ["quick", "late"]
    assert EX.PASS_END_SYNC_STATS["n"] == 2 and EX.PASS_END_SYNC_STATS["over_5ms"] == 1 and run.clock["end_sync_ms"] >= 15.0
    said = [r.getMessage() for r in caplog.records if "PASS-END SYNC pass=2" in r.getMessage()]
    assert len(said) == 1 and "was still queued" in said[0]
    monkeypatch.setenv(EX.PASS_END_SYNC_ENV, "0")
    assert EX._pass_end_sync(run, 3, sync=lambda: calls.append("never")) == 0.0 and "never" not in calls


def test_240_a_sync_that_cannot_be_made_ends_the_pass_as_before(EX, monkeypatch):
    monkeypatch.delenv(EX.PASS_END_SYNC_ENV, raising=False)

    def boom():
        raise RuntimeError("no device")

    assert EX._pass_end_sync(types.SimpleNamespace(episode=1, clock={}), 0, sync=boom) == 0.0


def test_240_the_pass_calls_it_behind_the_state_and_the_track_that_came_home():
    import inspect

    from flliper.srt import formhp_pf2b_exec as ex

    src = inspect.getsource(ex._PassRunner._execute)
    i, j, k = src.index("self._state_home()"), src.index("self._track_home()"), src.index("_pass_end_sync(self.run")
    assert i < j < k < src.index("return self._logits()")


# ---------------------------------------------------------------------------------------------------------------------------------------------
# formhp-pf2b-seamreq-1126 (244): a new request is seen at the seam, in front of the room decision
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _sched(rid, chunked=False):
    r = types.SimpleNamespace(rid=rid)
    return types.SimpleNamespace(chunked_req=r if chunked else None, waiting_queue=[] if chunked else [r])


def test_244_a_new_request_starts_its_budget_at_the_seam_before_the_room_ask(EX, monkeypatch, caplog):
    """Z1D45 (4920583b35): "ev=pass_start consumer=chunk-room ... grant room 0->12602 (+12602) ... grund=room ceiling 12602 MiB" at the first
    forward of a 124 801-token request whose predecessor had used its four small passes -> "episode=11 ROOM-LAYOUT at the READY: ... room=12602 MiB".."""
    monkeypatch.delenv(EX.SEAM_REQ_ENV, raising=False)
    monkeypatch.delenv(EX.SEAM_AFTER_ENDED_ENV, raising=False)
    monkeypatch.setenv(EX.PREP_PASS_MAX_ENV, "4")
    _run(EX, "ended")
    EX._PREP_REQ.update(rid="req-10", rem=64, new=0)                    # the request before: its tail was the last seam
    EX._PREP_SMALL.update(n=4, rem=112513)                              # ... and it had bridged with its four small passes
    EX._EX["prep_seam"] = True
    assert EX.attempt_in_prep() is False                                # before: the new request's first room ask read this count -> the room ceiling
    with caplog.at_level("INFO"):
        assert EX._prep_request_seen(124801, _sched("req-11")) is True
    assert any("PREP NEW REQUEST at the seam (rest 124801, #1): the 4 small pass(es)" in r.getMessage() for r in caplog.records)
    assert EX._PREP_SMALL["n"] == 0 and EX.attempt_in_prep() is True    # the room of this first pass is capped ((222a) / (239))
    assert EX._prep_request_seen(124801, _sched("req-11")) is False     # (124c) the hook asks twice a forward: the same request
    assert EX._prep_pass_rows(14400, 124801, None) == 4096 and EX._PREP_SMALL["n"] == 1
    assert EX._prep_request_seen(120705, _sched("req-11", chunked=True)) is False and EX._PREP_SMALL["n"] == 1    # its next seam: chunked now


def test_244_a_shorter_prompt_behind_a_longer_one_is_a_new_request_too(EX, monkeypatch):
    """72 066 tokens behind the 124 801: "PREP PASS SMALL ends for this request: 4 small pass(es) bridged" at its FIRST pass."""
    monkeypatch.delenv(EX.SEAM_REQ_ENV, raising=False)
    monkeypatch.setenv(EX.PREP_PASS_MAX_ENV, "4")
    EX._PREP_REQ.update(rid="req-11", rem=108417, new=0)
    EX._PREP_SMALL.update(n=4, rem=112513)
    EX._EX["prep_seam"] = True
    assert EX._prep_request_seen(72066, _sched("req-12")) is True       # the rest is SMALLER than the last seam's: the id says it
    assert EX._prep_pass_rows(14400, 72066, None) == 4096               # before: None -- no small pass, and no room cap, for the whole request
    EX._PREP_REQ.update(rid="req-11", rem=108417, new=0)
    EX._PREP_SMALL.update(n=4, rem=112513)
    monkeypatch.setenv(EX.SEAM_REQ_ENV, "0")                            # the switch off: the rows hook's rule alone, as before
    assert EX._prep_request_seen(72066, _sched("req-12")) is False and EX._PREP_SMALL["n"] == 4
    assert EX._prep_pass_rows(14400, 72066, None) is None


def test_244_without_an_id_a_grown_rest_is_the_new_request(EX, monkeypatch):
    monkeypatch.delenv(EX.SEAM_REQ_ENV, raising=False)
    EX._PREP_REQ.update(rid=None, rem=64, new=0)                        # every seam is noted: a finished request's last one is its tail
    EX._PREP_SMALL.update(n=3, rem=112513)
    assert EX._prep_request_seen(72066, None) is True and EX._PREP_SMALL["n"] == 0
    EX._PREP_SMALL["n"] = 2
    assert EX._prep_request_seen(72066, None) is False                  # the same seam asked again
    assert EX._prep_request_seen(67970, None) is False and EX._PREP_SMALL["n"] == 2
    assert EX._prep_request_seen(None, None) is False and EX._prep_request_seen("x", None) is False


def test_244_the_seam_hook_notes_the_request_in_front_of_the_expectation():
    import inspect

    from flliper.srt import formhp_pf2b_exec as ex

    src = inspect.getsource(ex.ready_before_room)
    assert src.index("_prep_request_seen(first_rem, sched)") < src.index('_EX["prep_seam"] = bool(_prep_expected(first_rem, sched))')


def test_276_a_request_whose_natural_plan_will_be_stages_is_expected_at_its_first_seam(EX, monkeypatch):
    """Every figure of 26.11. was measured with FORCE_FIRST_N=5000: there the seam in front of the plan says "expected". In operation
    (FORCE_FIRST_N=0) it said "not expected": the pass in which the plan arrives ran 10 496 rows wide with today's room."""
    import sys

    from flliper.srt import formhp_pf2b_gain as gain
    from flliper.srt import formhp_pf2b_gate as gate
    from flliper.srt import formhp_pf2b_lbpool as lbp
    from flliper.srt import formhp_pf2b_lbprice as lbpr

    S = EX.PREP_NATURAL_STATS
    for k in S:
        monkeypatch.setitem(S, k, 0)
    monkeypatch.delenv(EX.PREP_NATURAL_ENV, raising=False)
    said = {"v": {"verdict": "stages", "text": "measured: 28.4 s against 34.0 s"}}
    asked = []
    monkeypatch.setattr(lbpr, "plan_verdict", lambda rest, v_today: (asked.append((rest, v_today)), said["v"])[1])
    monkeypatch.setattr(gain, "today_rate_high", lambda n: 3700.0)
    monkeypatch.setattr(lbp, "on", lambda: True)
    monkeypatch.setattr(gate, "switch_on", lambda: True)
    monkeypatch.setattr(gate, "exec_off_now", lambda: False)
    monkeypatch.setitem(gate._STATE, "state", types.SimpleNamespace(active=True))
    cf = types.SimpleNamespace(LONGREST_EP={"on": False}, PF2B_HAUS_EP={"ep": None})
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_chunk_fit", cf)
    # no attempt, no forced episode due, the gate's rule says "stages": expected -- the pass bridges with 4096 rows, the room ask is capped
    assert EX._prep_expected(126243, None) is True and asked == [(126243, 3700.0)]
    EX._EX["prep_seam"] = True
    assert EX._prep_pass_rows(10496, 126243, None) == 4096 and EX.attempt_in_prep() is True
    assert (S["asked"], S["expected"]) == (1, 1)
    # the gate's rule says today's path is faster (below the measured break-even): today's width (nemochonk-1222: a rest above the pending floor,
    # the floor itself has its own test below)
    said["v"] = {"verdict": "today", "text": "measured: 21.2 s against 19.3 s"}
    assert EX._prep_expected(150000, None) is False and S["today"] == 1
    # nothing measured, no seed: the planner's verdict will stand -- for a long rest that is "stages"
    said["v"] = None
    assert EX._prep_expected(126243, None) is True
    # the request's own plan is there and is NOT "stages": the expectation ends at once (no further small pass)
    cf.LONGREST_EP["pf2b"] = types.SimpleNamespace(ended=False, plan_done=True, plan=None, forced=None)
    assert EX._prep_expected(126243, None) is False and S["planned_today"] == 1
    cf.LONGREST_EP["pf2b"] = types.SimpleNamespace(ended=False, plan_done=False, plan=None, forced=None)      # still planning: expected
    assert EX._prep_expected(126243, None) is True
    cf.LONGREST_EP["pf2b"] = types.SimpleNamespace(ended=True, plan_done=True, plan=None, forced=None)        # the request before this one
    assert EX._prep_expected(126243, None) is True
    cf.LONGREST_EP.pop("pf2b")
    # never: a rest below the forced minimum, an executor that is off ((271)), a gate that is off / inactive, the layer-bound form off, the switch
    with monkeypatch.context() as m:   # (222b)'s own floor (a few passes), without the gate's pending floor (nemochonk-1222)
        m.setattr(gate, "min_pending_tokens", lambda: 0)
        assert EX._prep_expected(4 * 4096 + 1, None) is True and EX._prep_expected(4 * 4096, None) is False
    monkeypatch.setattr(gate, "force_min_tokens", lambda: 200000)
    assert EX._prep_expected(126243, None) is False
    monkeypatch.setattr(gate, "force_min_tokens", lambda: 8192)
    for attr, val in (("exec_off_now", lambda: True), ("switch_on", lambda: False)):
        with monkeypatch.context() as m:
            m.setattr(gate, attr, val)
            assert EX._prep_expected(126243, None) is False, attr
    with monkeypatch.context() as m:
        m.setitem(gate._STATE, "state", types.SimpleNamespace(active=False))
        assert EX._prep_expected(126243, None) is False
    with monkeypatch.context() as m:
        m.setitem(gate._STATE, "state", None)
        assert EX._prep_expected(126243, None) is False
    with monkeypatch.context() as m:
        m.setattr(lbp, "on", lambda: False)
        assert EX._prep_expected(126243, None) is False
    monkeypatch.setenv(EX.PREP_NATURAL_ENV, "0")
    assert EX._prep_expected(126243, None) is False
    monkeypatch.delenv(EX.PREP_NATURAL_ENV)
    # a request that is not alone / a boot warm-up request: never (the rule of (222b) in front of it)
    monkeypatch.setattr(EX, "_sched_alone", lambda s: False)
    assert EX._prep_expected(126243, None) is False
    monkeypatch.setattr(EX, "_sched_alone", lambda s: True)
    # an attempt that stands decides by its phase, as before; a rule that raises = today's width
    _run(EX, "lendopen")
    assert EX._prep_expected(126243, None) is False
    _run(EX, "ended")
    assert EX._prep_expected(126243, None) is True

    def boom(rest, v_today):
        raise RuntimeError("no measure")

    monkeypatch.setattr(lbpr, "plan_verdict", boom)
    assert EX._prep_expected(126243, None) is False


def test_290_a_request_whose_one_attempt_has_ended_expects_no_episode_any_more(EX, monkeypatch, caplog):
    """Z1D71: "END reason=break: more than 1 requests in the episode phase=ready went=0", then "PREP PASS SMALL: today's pass
    takes 4096 rows instead of 8384 (rest 50240; attempt episode 15 phase ended) -- an episode is expected" four times, the request 28.0 s
    instead of ~20 s: the executor starts ONE attempt per gate episode, the seam asked the forced / natural rule again."""
    import logging

    from flliper.srt import formhp_pf2b_gate as gate

    monkeypatch.delenv(EX.PREP_ATTEMPT_OVER_ENV, raising=False)
    monkeypatch.setattr(gate, "force_left", lambda: 3)                     # a forced episode stays due (the measured series; the natural rule alike)
    EX._PREP_ATTEMPT.update(episode=-1, rid=None, said=-1)
    EX._PREP_REQ.update(rid=None, rem=-1)
    ep = types.SimpleNamespace(ended=False)
    run = types.SimpleNamespace(phase="lend", episode=15, ep=ep)
    EX._EX["ex"] = types.SimpleNamespace(run=run, ep_source=lambda: ep)
    sched = types.SimpleNamespace(chunked_req=types.SimpleNamespace(rid="long"), waiting_queue=[])
    EX._prep_request_seen(67904, sched)
    assert EX._prep_expected(67904, sched) is True                         # the attempt stands before the LEND: small passes bridge
    run.phase = "ended"                                                    # ... a second request ended it at the READY
    run.last_pass_why = "more than 1 requests in the episode"
    EX._prep_request_seen(50240, sched)
    with caplog.at_level(logging.INFO):
        assert EX._prep_expected(50240, sched) is False                    # THIS request gets no second attempt: today's width
        assert EX._prep_expected(46144, sched) is False
    assert caplog.text.count("PREP: this request's attempt (episode 15) has ended (more than 1 requests") == 1, "named once an attempt"
    EX._EX["prep_seam"] = False
    assert EX.attempt_in_prep() is False and EX._prep_pass_rows(15424, 46144, sched) is None      # ... and today's room ((222a) reads the same note)
    # the NEXT request, the old run still standing (ended) at its first seam ((239)): expected as before
    nxt = types.SimpleNamespace(chunked_req=types.SimpleNamespace(rid="next"), waiting_queue=[])
    EX._prep_request_seen(72064, nxt)
    assert EX._prep_expected(72064, nxt) is True
    # the same request again, but the gate began ANOTHER episode / ended this one: the next forward may start an attempt
    EX._prep_request_seen(50240, sched)
    EX._EX["ex"].ep_source = lambda: types.SimpleNamespace(ended=False)
    assert EX._prep_expected(50240, sched) is True
    ep.ended = True
    EX._EX["ex"].ep_source = lambda: ep
    assert EX._prep_expected(50240, sched) is True
    ep.ended = False
    assert EX._prep_expected(50240, sched) is False
    # a degraded restart is pending: a new attempt will come
    run.degraded_for = ["v100b"]
    assert EX._prep_expected(50240, sched) is True
    run._restarted = True
    assert EX._prep_expected(50240, sched) is False
    # an attempt the seams never saw standing for this request, an unreadable request id, the switch: the rule of before
    run.episode = 16
    assert EX._prep_expected(50240, sched) is True
    run.episode = 15
    EX._PREP_REQ["rid"] = None
    assert EX._prep_expected(50240, sched) is True
    EX._PREP_REQ["rid"] = "long"
    monkeypatch.setenv(EX.PREP_ATTEMPT_OVER_ENV, "0")
    assert EX._prep_expected(50240, sched) is True
    monkeypatch.delenv(EX.PREP_ATTEMPT_OVER_ENV)
    assert EX._prep_expected(50240, sched) is False
    EX._PREP_ATTEMPT.update(episode=-1, rid=None, said=-1)
    EX._PREP_REQ.update(rid=None, rem=-1)


# -- formhp-pf2b-seambegin-1129 (346): the attempt begins in the seam of the request's first pass ---------------------------------------------
class _Run346:
    def __init__(self, ep, episode, to="lendopen"):
        self.ep, self.episode, self.phase, self._to = ep, episode, "plan", to
        self.host_open_due, self.calls, self.wait_note, self.reason = None, [], "", "-"

    def advance(self, mr, fb=None):
        self.calls.append((mr, fb))
        self.phase = self._to
        if self._to == "lendopen":
            self.host_open_due = ("cfg", "lay", "writers", self.episode)
        return False


class _Ex346:
    def __init__(self, to="lendopen", why=None):
        self.run, self.tracked, self._to, self._why, self.n_episodes = None, [], to, why, 8

    def begin_in_seam(self, ep):
        if self._why:
            return self._why
        self.n_episodes += 1
        self.run = _Run346(ep, self.n_episodes, self._to)
        return None

    def _track(self, run):
        self.tracked.append(run)


def _ep346(**kw):
    d = dict(plan_done=True, ready=True, ended=False, verdict="stages")
    d.update(kw)
    return types.SimpleNamespace(**d)


def _arm346(EX, monkeypatch, fake, ep, mr="runner"):
    monkeypatch.delenv(EX.SEAM_BEGIN_ENV, raising=False)
    monkeypatch.setenv(EX.SEAM_PLAN_WAIT_ENV, "20")
    monkeypatch.setattr(EX, "_haus_ep", lambda: ep)
    monkeypatch.setattr(EX, "get", lambda: fake)
    monkeypatch.setattr(EX, "_dual_capture_active", lambda: False)
    monkeypatch.setattr(EX, "_seam_eager_inputs", lambda s: False)
    monkeypatch.setattr(EX, "_gain_activity", lambda run: None)
    EX._EX["ex"] = None
    EX._EX["mr"] = mr
    EX._EX["prep_seam"] = True
    EX.SEAM_BEGIN_STATS.update(asked=0, begun=0, lendopen=0, not_begun=0, plan_wait_ms=0.0, why={})


def test_346_the_attempt_begins_in_the_seam_behind_the_room_decision_and_stands_in_lendopen(EX, monkeypatch, caplog):
    """Z1D99 (53e3bf714a) 29.11.: "PREP PASS SMALL: today's pass takes 4096 rows instead of 15616", "PREP phases ms: plan 13 |
    book 60 | swap 37 | lend 1 | lendopen 2075 | ..." -- the forward the attempt began in ran to its end only to reach the next room ask."""
    ep, fake = _ep346(), _Ex346()
    _arm346(EX, monkeypatch, fake, ep)
    with caplog.at_level("INFO"):
        assert EX.seam_begin(124801, _sched("req-1")) is True
    run = fake.run
    assert run is not None and run.episode == 9 and run.calls == [("runner", None)]          # ONE event, without a forward's batch
    assert run._seam_begun is True and fake.tracked == [run]
    assert EX.SEAM_BEGIN_STATS["begun"] == 1 and EX.SEAM_BEGIN_STATS["lendopen"] == 1 and EX.SEAM_BEGIN_STATS["not_begun"] == 0
    assert any("episode=9 BEGUN IN THE SEAM of the request's pass (rest 124801;" in r.getMessage() for r in caplog.records)
    # the same seam asked again ((124c) / (274) ask up to three times): the attempt stands, nothing is begun twice
    EX._EX["ex"] = fake
    assert EX.seam_begin(124801, _sched("req-1")) is False
    assert fake.n_episodes == 9 and run.calls == [("runner", None)] and EX.SEAM_BEGIN_STATS["asked"] == 1


def test_346_an_attempt_that_does_not_reach_the_lease_in_one_event_leaves_the_bridge_as_before(EX, monkeypatch, caplog):
    ep, fake = _ep346(), _Ex346(to="swap")
    _arm346(EX, monkeypatch, fake, ep)
    with caplog.at_level("INFO"):
        assert EX.seam_begin(72064, _sched("req-2")) is False
    assert fake.run.calls == [("runner", None)] and fake.run.phase == "swap"                  # never a loop of events: the phases count them
    assert EX.SEAM_BEGIN_STATS["begun"] == 1 and EX.SEAM_BEGIN_STATS["lendopen"] == 0
    assert any("begun in the seam, phase swap after" in r.getMessage() for r in caplog.records)


def test_346_never_without_what_the_forward_gave_and_never_for_a_request_that_is_not_alone(EX, monkeypatch, caplog):
    ep = _ep346()
    for name, prep in (("the switch", lambda: monkeypatch.setenv(EX.SEAM_BEGIN_ENV, "0")),
                       ("no episode expected at this seam", lambda: EX._EX.update(prep_seam=False)),
                       ("no gate episode", lambda: monkeypatch.setattr(EX, "_haus_ep", lambda: None)),
                       ("the gate's episode ended", lambda: monkeypatch.setattr(EX, "_haus_ep", lambda: _ep346(ended=True)))):
        fake = _Ex346()
        _arm346(EX, monkeypatch, fake, ep)
        prep()
        assert EX.seam_begin(124801, _sched("req-3")) is False, name
        assert fake.run is None and EX.SEAM_BEGIN_STATS["asked"] == 0, name                    # silent: not this function's case
    for name, prep, text in (
            ("no runner yet", lambda: EX._EX.update(mr=None), "no forward of this boot has handed the executor its runner yet"),
            ("not alone", lambda: monkeypatch.setattr(EX, "_sched_alone", lambda s: False), "the request is not alone in the scheduler"),
            ("a warm-up request", lambda: monkeypatch.setattr(EX, "_warm_waiting", lambda s: True), "the request is not alone in the scheduler"),
            ("an image", lambda: monkeypatch.setattr(EX, "_seam_eager_inputs", lambda s: True), "the request carries multimodal inputs or input embeds"),
            ("no plan in time", lambda: monkeypatch.setattr(EX, "_haus_ep", lambda e=_ep346(plan_done=False, ready=False): e),
             "the gate's plan was not there within 20 ms"),
            ("the plan is today's", lambda: monkeypatch.setattr(EX, "_haus_ep", lambda e=_ep346(ready=False, verdict="pf2a"): e),
             "the gate's plan is no stages plan (verdict pf2a)")):
        fake = _Ex346()
        _arm346(EX, monkeypatch, fake, ep)
        monkeypatch.setattr(EX, "_sched_alone", lambda s: True)
        monkeypatch.setattr(EX, "_warm_waiting", lambda s: False)
        prep()
        caplog.clear()
        with caplog.at_level("INFO"):
            assert EX.seam_begin(124801, _sched("req-4")) is False, name
        assert fake.run is None and EX.SEAM_BEGIN_STATS["not_begun"] == 1, name
        assert any("SEAM BEGIN not here: " + text in r.getMessage() for r in caplog.records), name
    # the executor's own rules say no (an older episode still closes): named with its words
    fake = _Ex346(why="an older episode still closes")
    _arm346(EX, monkeypatch, fake, ep)
    monkeypatch.setattr(EX, "_sched_alone", lambda s: True)
    monkeypatch.setattr(EX, "_warm_waiting", lambda s: False)
    assert EX.seam_begin(124801, _sched("req-5")) is False and EX.SEAM_BEGIN_STATS["why"] == {"an older episode still closes": 1}


def test_346_the_plan_is_awaited_in_the_seam_for_a_moment(EX, monkeypatch):
    import threading
    import time as _t

    ep, fake = _ep346(plan_done=False, ready=False), _Ex346()
    _arm346(EX, monkeypatch, fake, ep)
    monkeypatch.setenv(EX.SEAM_PLAN_WAIT_ENV, "2000")

    def plan():
        _t.sleep(0.03)
        ep.ready = True
        ep.plan_done = True

    th = threading.Thread(target=plan)
    th.start()
    try:
        assert EX.seam_begin(124801, _sched("req-6")) is True
    finally:
        th.join()
    assert 20.0 <= EX.SEAM_BEGIN_STATS["plan_wait_ms"] < 1500.0 and fake.run.phase == "lendopen"


def test_346_the_executors_begin_follows_the_forwards_rules(EX, monkeypatch):
    made, held, closed = [], [], []

    class _Run:
        def __init__(self, ep, env, *, episode):
            self.ep, self.env, self.episode, self.phase = ep, env, episode, "plan"
            made.append(self)

    monkeypatch.setattr(EX, "EpisodeRun", _Run)
    monkeypatch.setattr(EX, "_lb_early_hold", lambda run: held.append(run))
    ending = []
    monkeypatch.setattr(EX, "live_ending_swaps", lambda: list(ending))
    ep, old = _ep346(), _ep346()
    me = types.SimpleNamespace(run=None, closing=[], n_episodes=4, env_factory=lambda: "env", tick=lambda: 0,
                               _close=lambda run, reason=None: closed.append(run))
    begin = EX.HostPassExecutor.begin_in_seam
    assert begin(me, _ep346(ended=True)) == "the gate's episode has ended" and not made
    ending.append("swap")
    assert begin(me, ep) == "the place swap of the previous episode is still writing its experts back" and not made
    ending.clear()
    me.closing = ["older"]
    assert begin(me, ep) == "an older episode still closes" and not made
    me.closing = []
    me.run = types.SimpleNamespace(ep=old, phase="ended")                 # the run of the episode before: closed first, as a forward does
    assert begin(me, ep) is None
    assert closed and closed[0].ep is old and me.run is made[0] and made[0].ep is ep and made[0].episode == 5 and held == [made[0]]
    assert begin(me, ep) == "an attempt of this episode stands already" and len(made) == 1


def test_346_the_hook_begins_behind_the_first_room_decision_and_decides_the_room_again_in_front_of_the_ready():
    import inspect

    from flliper.srt import formhp_scheduler_hooks as hooks

    src = inspect.getsource(hooks)
    a = src.index("_after_room(self, fit)")
    b = src.index('_sb346 = getattr(_pf2b_x0, "seam_begin", None)')
    c = src.index("if _pf2b_x0.ready_before_room(_first_rem, self):", b)
    assert a < b < c
    blk = src[b:c]
    assert "fit.room(chunked_prefill_size, _rem" in blk and "_after_room(self, fit)" in blk and "_grew346" in blk


def test_v100_1222_the_natural_expectation_waits_for_the_gates_pending_floor(EX, monkeypatch):
    """nemochonk-1222 (v100): a NATURAL episode begins only at the gate's pending floor (formhp_pf2b_gate.min_pending_tokens, 100000);
    the forced minimum (8192) is a test's own. Before, the natural branch compared the rest with the forced
    minimum: a 16k-100k request whose plan would say "stages" bridged PREP_PASS_MAX small passes of 4096 rows to an episode the gate never begins
    (below_pending_floor). A forced test episode keeps its own minimum."""
    import sys

    from flliper.srt import formhp_pf2b_gain as gain
    from flliper.srt import formhp_pf2b_gate as gate
    from flliper.srt import formhp_pf2b_lbpool as lbp
    from flliper.srt import formhp_pf2b_lbprice as lbpr

    S = EX.PREP_NATURAL_STATS
    for k in list(S):
        monkeypatch.setitem(S, k, 0)
    monkeypatch.delenv(EX.PREP_NATURAL_ENV, raising=False)
    monkeypatch.delenv(gate.MIN_PENDING_ENV, raising=False)
    monkeypatch.setattr(lbpr, "plan_verdict", lambda rest, v_today: {"verdict": "stages", "text": "stages"})
    monkeypatch.setattr(gain, "today_rate_high", lambda n: 3700.0)
    monkeypatch.setattr(lbp, "on", lambda: True)
    monkeypatch.setattr(gate, "switch_on", lambda: True)
    monkeypatch.setattr(gate, "exec_off_now", lambda: False)
    monkeypatch.setitem(gate._STATE, "state", types.SimpleNamespace(active=True))
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_chunk_fit", types.SimpleNamespace(LONGREST_EP={}, PF2B_HAUS_EP={"ep": None}))
    assert gate.min_pending_tokens() == 100000
    # the cold 59k of the candidate boots (58 872 tokens): NOT expected any more -- MUTANT of the old comparison (forced minimum only): True
    assert EX._prep_expected(58872, None) is False and S["below_floor"] == 1 and S["expected"] == 0
    assert EX._prep_expected(99999, None) is False
    assert EX._prep_expected(100000, None) is True and S["expected"] == 1
    # the floor switched off (0): the forced minimum decides again, as before
    monkeypatch.setenv(gate.MIN_PENDING_ENV, "0")
    assert EX._prep_expected(58872, None) is True
    monkeypatch.delenv(gate.MIN_PENDING_ENV)
    # a FORCED test episode keeps its own minimum (8192): due below the pending floor too
    monkeypatch.setattr(gate, "force_left", lambda: 3)
    assert EX._prep_expected(58872, None) is True
