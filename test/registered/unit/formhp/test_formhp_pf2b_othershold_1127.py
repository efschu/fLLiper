"""formhp-pf2b-othershold-1127 (291): while a PF2b attempt stands for the carried request, the other requests wait.

Z1D72 (c6bd8dd939) (werkzeug kurz_in_lang.py), a 72 067-token request and a 12-token one behind it: arriving INSIDE the stage pass the
short one waits -- 20.3 s the long request, 16.1 s the short one; arriving in the PREPARATION it is seated in the next pass (FORMHP-SHORTFIRST:
"#new-seq: 2"), the READY episode's forward carries two requests, "END reason=break: more than 1 requests in the episode" -- 26.9 s / 24.4 s."""
from __future__ import annotations

import logging
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "python"))

import pytest  # noqa: E402

from flliper.srt import formhp_pf2b_exec as EX  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as HK  # noqa: E402
from flliper.srt import formhp_short_first as SF  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="stage-a-test-cpu")

SRT = os.path.dirname(os.path.abspath(EX.__file__))


@pytest.fixture()
def world(monkeypatch):
    monkeypatch.delenv(EX.OTHERS_HOLD_ENV, raising=False)
    monkeypatch.delenv(EX.OTHERS_HOLD_MAX_ENV, raising=False)
    old = dict(EX._EX)
    EX._OTHERS_HOLD.update(episode=-1, t0=0.0, over=-1, said=-1)
    ep = types.SimpleNamespace(ended=False)
    run = types.SimpleNamespace(phase="lend", episode=7, ep=ep)
    EX._EX["ex"] = types.SimpleNamespace(run=run, ep_source=lambda: ep)
    sched = types.SimpleNamespace(chunked_req=types.SimpleNamespace(rid="long"), waiting_queue=[types.SimpleNamespace(rid="short")],
                                  is_mixed_chunk=False, _formhp_solo=True)
    yield types.SimpleNamespace(ep=ep, run=run, sched=sched)
    EX._EX.clear()
    EX._EX.update(old)
    EX._OTHERS_HOLD.update(episode=-1, t0=0.0, over=-1, said=-1)


def test_291_held_while_an_attempt_stands_for_the_carried_request(world):
    w = world
    for ph in ("plan", "book", "swap", "lend", "lendopen", "arm", "go", "ready"):
        w.run.phase = ph
        got = EX.others_hold(w.sched)
        assert got is not None and got[0] == EX.OTHERS_HOLD_GATE and got[1]["episode"] == 7 and got[1]["phase"] == ph, ph
    for ph in ("", "ended"):                               # no attempt / the attempt is over: admission as before
        w.run.phase = ph
        assert EX.others_hold(w.sched) is None, ph
    w.run.phase = "ready"
    w.sched.chunked_req = None                             # nobody is carried in a chunk: nothing to protect
    assert EX.others_hold(w.sched) is None
    w.sched.chunked_req = types.SimpleNamespace(rid="long")
    w.ep.ended = True                                      # the gate's episode ended / is another one
    assert EX.others_hold(w.sched) is None
    w.ep.ended = False
    EX._EX["ex"].ep_source = lambda: types.SimpleNamespace(ended=False)
    assert EX.others_hold(w.sched) is None
    EX._EX["ex"].ep_source = lambda: w.ep
    assert EX.others_hold(w.sched) is not None
    EX._EX["ex"] = None                                    # no executor (PF2b off): never held
    assert EX.others_hold(w.sched) is None


def test_291_the_switch_and_the_cap(world, monkeypatch, caplog):
    w = world
    monkeypatch.setenv(EX.OTHERS_HOLD_ENV, "0")
    assert EX.others_hold(w.sched) is None
    monkeypatch.delenv(EX.OTHERS_HOLD_ENV)
    clock = [1000.0]
    monkeypatch.setattr(EX.time, "monotonic", lambda: clock[0])
    assert EX.others_hold(w.sched)[1]["held_s"] == 0.0
    clock[0] += 119.0
    assert EX.others_hold(w.sched)[1]["held_s"] == 119.0
    clock[0] += 2.0                                        # an attempt that never ends must not starve the queue
    with caplog.at_level(logging.WARNING):
        assert EX.others_hold(w.sched) is None and EX.others_hold(w.sched) is None
    assert caplog.text.count("OTHERS-HOLD ends: the attempt stands for 121 s") == 1, "named once an episode"
    w.run.episode = 8                                      # the next episode starts its own clock
    assert EX.others_hold(w.sched)[1] == {"episode": 8, "phase": "lend", "held_s": 0.0, "still_s": 0.0}
    monkeypatch.setenv(EX.OTHERS_HOLD_MAX_ENV, "5")
    clock[0] += 6.0
    assert EX.others_hold(w.sched) is None


def test_443_the_bound_counts_from_the_attempts_last_host_forward_event(world, monkeypatch, caplog):
    """Z1E69 01.12.: "episode=8 OTHERS-HOLD ends: the attempt stands for 181 s (phase ready) -- longer than 120 s", a 40-token request
    of another client ended a 1 008 559-token episode after 3 passes: 459.3 s instead of ~290 s."""
    w = world
    monkeypatch.delenv(EX.OTHERS_HOLD_PROGRESS_ENV, raising=False)
    monkeypatch.delenv(EX.OTHERS_HOLD_TOTAL_ENV, raising=False)
    clock = [5000.0]
    monkeypatch.setattr(EX.time, "monotonic", lambda: clock[0])
    w.run.phase, w.run.adv_events = "ready", 1
    assert EX.others_hold(w.sched)[1]["held_s"] == 0.0
    for k in range(5):                                     # a pass every 60 s, host forward events in each: the episode moves
        clock[0] += 60.0
        w.run.adv_events += 36
        got = EX.others_hold(w.sched)
        assert got is not None and got[1]["held_s"] == 60.0 * (k + 1) and got[1]["still_s"] == 0.0, k
    clock[0] += 119.0                                      # it stops moving: held for 120 s more ...
    assert EX.others_hold(w.sched)[1]["still_s"] == 119.0
    clock[0] += 2.0                                        # ... then the queue is let through, named once
    with caplog.at_level(logging.WARNING):
        assert EX.others_hold(w.sched) is None and EX.others_hold(w.sched) is None
    assert caplog.text.count("OTHERS-HOLD ends: the attempt stands for 421 s, 121 s of them without a host forward event") == 1
    assert EX.others_hold_over(181.0, 2.0) is False and EX.others_hold_over(181.0, 121.0) is True


def test_445_an_attempt_that_is_not_ready_keeps_the_bound_from_its_start(world, monkeypatch, caplog):
    """Z1E72 01.12.: "phase=lendopen held_s=302.6 still_s=0.0" -- the host's forwards of today's path counted as the
    attempt's progress, a 23-token request waited 243 s behind an attempt that never ran."""
    w = world
    monkeypatch.delenv(EX.OTHERS_HOLD_PROGRESS_ENV, raising=False)
    clock = [7000.0]
    monkeypatch.setattr(EX.time, "monotonic", lambda: clock[0])
    w.run.phase, w.run.adv_events = "lendopen", 1
    assert EX.others_hold(w.sched) is not None
    clock[0] += 119.0
    w.run.adv_events += 60                                 # today's path's forwards go on beside the standing attempt
    assert EX.others_hold(w.sched) is not None
    clock[0] += 2.0
    w.run.adv_events += 1
    with caplog.at_level(logging.WARNING):
        assert EX.others_hold(w.sched) is None             # 121 s from its start: the queue is let through, however many forwards there were
    assert "OTHERS-HOLD ends" in caplog.text and "phase lendopen" in caplog.text
    for ph in ("plan", "book", "swap", "lend", "lendopen", "mapwait", "arm", "go"):
        assert EX.others_hold_over(121.0, 0.0, ph) is True and EX.others_hold_over(119.0, 0.0, ph) is False, ph
    assert EX.others_hold_over(121.0, 0.0, "ready") is False


def test_443_the_whole_hold_has_an_end_and_the_switch_gives_the_old_bound(world, monkeypatch):
    w = world
    monkeypatch.delenv(EX.OTHERS_HOLD_PROGRESS_ENV, raising=False)
    monkeypatch.setenv(EX.OTHERS_HOLD_TOTAL_ENV, "300")
    clock = [9000.0]
    monkeypatch.setattr(EX.time, "monotonic", lambda: clock[0])
    w.run.phase, w.run.adv_events = "ready", 1
    assert EX.others_hold(w.sched) is not None
    for _ in range(5):
        clock[0] += 60.0
        w.run.adv_events += 1
        assert EX.others_hold(w.sched) is not None
    clock[0] += 1.0                                        # 301 s in all, although it still moves
    w.run.adv_events += 1
    assert EX.others_hold(w.sched) is None
    assert EX.others_hold_total_s() == 300.0
    monkeypatch.setenv(EX.OTHERS_HOLD_PROGRESS_ENV, "0")   # the bound of before: from the attempt's start
    assert EX.others_hold_over(121.0, 0.0) is True and EX.others_hold_over(119.0, 119.0) is False
    monkeypatch.delenv(EX.OTHERS_HOLD_PROGRESS_ENV)
    assert EX.others_hold_over(121.0, 0.0) is False


def test_291_the_forward_is_the_episodes_alone_and_no_rows_are_held_back(world, monkeypatch):
    w = world
    assert EX._sched_alone(w.sched) is True, "the other request waits: the pass is the episode's request alone"
    w.run.phase = "ended"
    assert EX._sched_alone(w.sched) is False, "no attempt: two requests stand, as (180)"
    w.run.phase = "ready"
    w.sched.waiting_queue = []
    assert EX._sched_alone(w.sched) is True
    # FORMHP-SHORTFIRST holds no rows back for a short prompt while the attempt stands
    w.sched.waiting_queue = [types.SimpleNamespace(rid="short")]
    monkeypatch.setattr(SF, "on", lambda: True)
    assert SF._eligible(w.sched) is None
    w.run.phase = "ended"
    assert SF._eligible(w.sched) is w.sched.chunked_req
    # the scheduler's hook
    w.run.phase = "arm"
    assert HK.pf2b_others_hold(w.sched)[0] == "pf2b_episode"
    w.run.phase = "ended"
    assert HK.pf2b_others_hold(w.sched) is None


def test_291_one_line_an_episode_when_a_request_really_waited(world, caplog):
    w = world
    assert EX.others_hold(w.sched) is not None
    with caplog.at_level(logging.INFO):
        HK.pf2b_others_hold_note(w.sched, 2)
        HK.pf2b_others_hold_note(w.sched, 3)
    assert caplog.text.count("episode=7 OTHERS-HOLD: 2 request(s) wait while the attempt stands (phase lend)") == 1
    assert "OTHERS-HOLD: 3 request(s)" not in caplog.text


def test_291_the_admission_loop_defers_without_a_room_hold():
    src = open(os.path.join(SRT, "managers", "scheduler.py"), encoding="utf-8").read()
    i_begin = src.index("_pf2b_hold = _formhp_hooks.pf2b_others_hold(self) if self._formhp_solo is True else None")
    i_sv = src.index("elif _sv_hold is not None:")
    i_pf = src.index("elif _pf2b_hold is not None:")
    i_add = src.index("res = adder.add_one_req(")
    assert i_begin < i_sv < i_pf < i_add, "decided once a pass; the deferral stands in front of the adder"
    blk = src[i_pf:i_add]
    assert "_pf2b_held = True" in blk and "res = AddReqResult.OTHER" in blk and "_d_admit_refusal.stamp(adder, req, _pf2b_hold[0], res, _pf2b_hold[1])" in blk
    assert src.count("res = adder.add_one_req(") == 1, "the one place a waiting request enters a pass"
    assert "if self._formhp_solo is True and not _lbinflight:" in src, "P1-B's guard as it was: the PF2b deferral is kept out in the hook"
    i_skip = src.index("                if _pf2b_held:\n                    # formhp-pf2b-othershold-1127 (291): a deferral, not a stop")
    assert i_add < i_skip and "_note_skip(_pf2b_hold[0], req.rid)\n                    continue" in src[i_skip:i_skip + 400], "a deferral, not a stop"


def test_290b_the_ended_attempts_line_names_its_reason_and_only_an_attempt_without_a_pass(world, caplog, monkeypatch):
    """Z1D72: "PREP: this request's attempt (episode 12) has ended (<bound method EpisodeRun.end_reason of <...EpisodeRun object at"
    -- and the line stood behind every episode."""
    w = world
    monkeypatch.delenv(EX.PREP_ATTEMPT_OVER_ENV, raising=False)
    EX._PREP_ATTEMPT.update(episode=7, rid="long", said=-1)
    EX._PREP_REQ.update(rid="long", rem=50000)
    w.run.phase = "ended"
    w.run.end_reason = lambda: "break: more than 1 requests in the episode"
    w.run.clock = {"passes": 0}
    with caplog.at_level(logging.INFO):
        assert EX._prep_attempt_over(EX._EX["ex"], w.run, "ended") is True
    assert "attempt (episode 7) has ended (break: more than 1 requests in the episode) -- one attempt a request" in caplog.text
    assert "bound method" not in caplog.text
    caplog.clear()
    EX._PREP_ATTEMPT["said"] = -1
    w.run.clock = {"passes": 1}                            # a ran episode: its tail's seam is no news
    with caplog.at_level(logging.INFO):
        assert EX._prep_attempt_over(EX._EX["ex"], w.run, "ended") is True
    assert "has ended" not in caplog.text
    EX._PREP_ATTEMPT.update(episode=-1, rid=None, said=-1)
    EX._PREP_REQ.update(rid=None, rem=-1)


def test_291_a_pf2b_deferral_lays_no_room_hold_and_releases_no_pass_price(monkeypatch):
    from flliper.srt import formhp_room_gate as RG
    from flliper.srt.pdflip import d_admit_refusal as DAR

    noted, released = [], []
    monkeypatch.setattr(RG, "note_refused", lambda s, req, res, adder=None: noted.append(req.rid))
    monkeypatch.setattr(HK, "_release_pass_price_on_refusal", lambda s, adder: released.append(1))
    adder, sched = types.SimpleNamespace(), types.SimpleNamespace()
    short, other = types.SimpleNamespace(rid="short"), types.SimpleNamespace(rid="other")
    DAR.stamp(adder, short, EX.OTHERS_HOLD_GATE, None, {"episode": 7})
    assert HK.pf2b_deferred(adder, short) is True and HK.pf2b_deferred(adder, other) is False
    HK.note_admit_refused(sched, short, None, adder=adder)
    assert noted == [] and released == [], "it only waits for the episode's end"
    HK.note_admit_refused(sched, other, None, adder=adder)         # another request, refused by the adder itself: as before
    assert noted == ["other"] and released == [1]
    DAR.stamp(adder, short, "kv_budget", None, {})                 # the same request, refused for another reason: as before
    HK.note_admit_refused(sched, short, None, adder=adder)
    assert noted == ["other", "short"] and released == [1, 1]
    assert HK.pf2b_deferred(None, short) is False and HK.pf2b_deferred(adder, None) is False
