# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-factsfresh-1202 (472): a scheduler record older than the gate trusts is READ AGAIN at the episode's begin, not thrown away.

Device, 02.12., the first long request of a boot in 3 of 6 boots (hand-set chain and derived cut alike): Z1E91 (e21b28c637, g25zr38ks),
Z1E92 (404e78f581), Z1E93 (7cf29133c1) "FORMHP-PF2B-QSA episode=1 v100_qsa=None reason=mm-unknown (scheduler facts stale)
v100_layers=v100a:0/v100b:0" -> "V100 check: plan uses no V100", "READY: stages=5090:[0,32),3080b:[32,40),3080a:[40,48)". The request was plain
text; nothing about it was unknown -- the record of it was 2 s old.

What the age rule of 1109 protects stays: the facts of ANOTHER request set never decide an episode. Read again means the lists as they stand at the
begin -- an image request that has come to the head since makes the episode run without V100 QSA. Mutants: the old record with a new timestamp
(the image request unseen), a re-read that trusts a scheduler that is gone, a re-read behind the switch's back. CPU only.
Fremdprojekte: none -- the scheduler's own lists are read by the function that read them before."""
import gc
import logging
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_pf2b_qsa as Q  # noqa: E402

MIN_ROWS = 6144


class Req:
    def __init__(self, mm=None, prefix=0, rows=523695, rid="r"):
        self.multimodal_inputs, self.prefix, self.rows, self.rid = mm, prefix, rows, rid


class Sched:
    def __init__(self, reqs, chunked=None):
        self.waiting_queue, self.chunked_req = list(reqs), chunked


def fc_of(sched):
    return [(r.prefix, r.rows) for r in ([sched.chunked_req] if sched.chunked_req is not None else []) + sched.waiting_queue]


def note(sched, rest=523695, seats=8):
    Q.note_scheduler(sched, rest, forecast=fc_of, seats=lambda s: seats, min_rows=MIN_ROWS)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(Q.FACTS_REFRESH_ENV, raising=False)
    monkeypatch.delenv(Q.FACT_MAX_AGE_ENV, raising=False)
    monkeypatch.setattr(Q, "_others_wait", lambda: False)
    monkeypatch.setattr(Q, "_episode_running", lambda: False)
    Q.reset_for_tests()
    yield
    Q.reset_for_tests()


def later(monkeypatch, s=3.0):
    """The begin comes ``s`` seconds behind the hook's record (the lend of the first room decision of a boot)."""
    monkeypatch.setattr(Q.time, "monotonic", lambda t=Q.time.monotonic, d=float(s): t() + d)


# ---- the device's case ------------------------------------------------------------------------------------------------------------------------------------
def check_the_first_long_request_of_a_boot_keeps_its_v100_qsa(monkeypatch):
    s = Sched([], chunked=Req(prefix=0))
    note(s)
    later(monkeypatch)
    f = Q.begin_episode()
    assert f.text_only is True and f.why == "" and f.src == "scheduler", f
    assert Q.FACTS_STATS == {"reread": 1, "stale": 0}


def test_472_a_stale_record_is_read_again_and_the_text_request_keeps_its_v100_qsa(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=Q.__name__)
    check_the_first_long_request_of_a_boot_keeps_its_v100_qsa(monkeypatch)
    line = [r.getMessage() for r in caplog.records if "facts read again" in r.getMessage()]
    assert len(line) == 1 and "the record was 3.0 s old" in line[0] and Q.FACTS_REFRESH_ENV in line[0]


def test_mutant_472_the_rule_of_1109_is_the_three_card_episode_of_the_device(monkeypatch):
    monkeypatch.setenv(Q.FACTS_REFRESH_ENV, "0")
    s = Sched([], chunked=Req(prefix=0))
    note(s)
    later(monkeypatch)
    f = Q.begin_episode()
    assert f.text_only is None and f.why == "mm-unknown (scheduler facts stale)" and Q.FACTS_STATS == {"reread": 0, "stale": 1}
    with pytest.raises(AssertionError):
        check_the_first_long_request_of_a_boot_keeps_its_v100_qsa(monkeypatch)


def test_472_a_young_record_is_not_read_again(monkeypatch):
    s = Sched([], chunked=Req(prefix=4096))
    note(s)
    s.chunked_req = Req(mm=object())                                       # what the lists say now is not asked: the record of this pass stands
    f = Q.begin_episode()
    assert f.text_only is True and f.prefix0 == 4096 and Q.FACTS_STATS == {"reread": 0, "stale": 0}


# ---- what the age rule protects ---------------------------------------------------------------------------------------------------------------------------
def check_an_image_request_at_the_head_now_decides(monkeypatch):
    s = Sched([], chunked=Req(prefix=0))
    note(s)
    s.chunked_req = Req(mm=object(), prefix=0)                             # another request stands at the begin: an image request
    later(monkeypatch)
    f = Q.begin_episode()
    assert f.text_only is False and f.why == "image", f


def test_472_read_again_means_the_lists_as_they_stand_at_the_begin(monkeypatch):
    check_an_image_request_at_the_head_now_decides(monkeypatch)


def test_mutant_472_the_old_record_with_a_new_timestamp_is_red(monkeypatch):
    import dataclasses

    monkeypatch.setattr(Q, "_reread", lambda: dataclasses.replace(Q._STATE["facts"], t=Q.time.monotonic()))   # "it was only old"
    with pytest.raises(AssertionError):
        check_an_image_request_at_the_head_now_decides(monkeypatch)


def test_472_prefix_and_count_come_from_the_lists_at_the_begin(monkeypatch):
    s = Sched([Req(prefix=1000)])
    note(s)
    s.waiting_queue = [Req(prefix=262144), Req(prefix=3000)]
    later(monkeypatch)
    f = Q.begin_episode()
    assert (f.prefix0, f.requests, f.text_only) == (262144, 2, True)
    g = Q.begin_episode(prefix0=7777, v100_qsa=False, requests=3)          # explicit arguments still win
    assert (g.prefix0, g.requests, g.text_only) == (7777, 3, False)


# ---- nobody to ask: the rule of 1109 ----------------------------------------------------------------------------------------------------------------------
def check_a_scheduler_that_is_gone_is_not_trusted(monkeypatch):
    s = Sched([], chunked=Req(prefix=0))
    note(s)
    del s
    gc.collect()
    later(monkeypatch)
    f = Q.begin_episode()
    assert f.text_only is None and "stale" in f.why and Q.FACTS_STATS == {"reread": 0, "stale": 1}


def test_472_a_scheduler_that_is_gone_leaves_the_rule_of_1109(monkeypatch):
    check_a_scheduler_that_is_gone_is_not_trusted(monkeypatch)


def test_mutant_472_trusting_the_old_record_when_nobody_answers_is_red(monkeypatch):
    real = Q._reread
    monkeypatch.setattr(Q, "_reread", lambda: real() or Q._STATE["facts"])
    with pytest.raises(AssertionError):
        check_a_scheduler_that_is_gone_is_not_trusted(monkeypatch)


def test_472_lists_that_do_not_read_leave_the_rule_of_1109_and_say_so_once(monkeypatch, caplog):
    caplog.set_level(logging.WARNING, logger=Q.__name__)
    s = Sched([], chunked=Req(prefix=0))
    note(s)
    monkeypatch.setitem(Q._SRC, "forecast", lambda sched: (_ for _ in ()).throw(RuntimeError("boom")))
    later(monkeypatch)
    for _ in range(2):
        f = Q.begin_episode()
        assert f.text_only is None and "stale" in f.why
    assert sum("stale facts not readable again" in r.getMessage() for r in caplog.records) == 1


def test_472_no_hook_call_yet_is_no_facts_as_before(monkeypatch):
    later(monkeypatch)
    f = Q.begin_episode()
    assert f.text_only is None and f.src == "none" and Q.FACTS_STATS == {"reread": 0, "stale": 0}


# ---- the hook remembers whom to ask, at every call --------------------------------------------------------------------------------------------------------
def test_472_the_hook_remembers_the_scheduler_before_its_short_returns(monkeypatch):
    a, b = Sched([], chunked=Req(prefix=0)), Sched([], chunked=Req(mm=object()))
    note(a)
    monkeypatch.setattr(Q, "_episode_running", lambda: True)
    note(b)                                                                # O(1): the record of ``a`` stands ...
    assert Q.peek().text_only is True and Q._SRC["sched"]() is b           # ... and ``b`` is whom a late begin asks
    note(object())                                                         # an object that takes no weak reference: never raises
    assert Q._SRC["sched"]() is not None


def test_472_a_warm_up_request_stays_a_warm_up_request(monkeypatch):
    s = Sched([], chunked=Req(prefix=0, rid=Q.WARM_RID_PREFIX + "rec-1"))
    note(s)
    later(monkeypatch)
    assert Q.begin_episode().warm is True


# ---- the age limit is a switch (the device shows the re-read on every episode of one boot) ----------------------------------------------------------------
def test_472_the_age_limit_is_read_at_every_begin(monkeypatch):
    assert Q.fact_max_age_s() == Q.FACT_MAX_AGE_S == 2.0
    for text in ("", "nonsense", "-1"):
        monkeypatch.setenv(Q.FACT_MAX_AGE_ENV, text)
        assert Q.fact_max_age_s() == 2.0, text
    monkeypatch.setenv(Q.FACT_MAX_AGE_ENV, "0")
    s = Sched([], chunked=Req(prefix=0))
    note(s)
    f = Q.begin_episode()                                                  # no second has passed: 0 = every begin asks again
    assert f.text_only is True and Q.FACTS_STATS == {"reread": 1, "stale": 0}
    monkeypatch.setenv(Q.FACTS_REFRESH_ENV, "0")
    g = Q.begin_episode()                                                  # the two switches together: every begin is the device's three-card episode
    assert g.text_only is None and "stale" in g.why and Q.FACTS_STATS == {"reread": 1, "stale": 1}
