"""(plan 4 (b)): the first token of a request whose prompt ended in a pass goes out BEFORE the next prefill pass.

Device 787479362f: three short requests beside a cold 59k were each in D's next pass, and their first tokens still came after three
passes (1.49-1.79 s at 0.57 s a pass): the overlap loop processes a result behind the next launch, and a prefill launch holds the host for the whole
pass. Pinned on the REAL Scheduler.event_loop_overlap and is_disable_overlap_for_batch (the stub scheduler of test_pdflip_skip_result_now_1001):
the pass that finished a prompt is processed before the next prefill runs; a long prompt's middle chunks and decode rounds keep their overlap;
every result once, in launch order. Mutant (the switch off = the rule gone): the order of the device."""

from __future__ import annotations

import os
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pdflip"))
import test_pdflip_skip_result_now_1001 as SK  # noqa: E402  (the stub scheduler around the real loop)

from flliper.srt import formhp_prefill_first as PFF  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

LONG = types.SimpleNamespace(rid="long")
SPEC = types.SimpleNamespace(is_none=lambda: False)


def _r(rid):
    return types.SimpleNamespace(rid=rid)


class Pass(SK._Batch):
    """A pass: ``reqs`` in it, ``open_`` = its unfinished long prompt (the batch's chunked_req)."""

    def __init__(self, tag, reqs, open_=None, mode="EXTEND"):
        super().__init__(tag, mode)
        self.reqs, self.chunked_req, self.spec_algorithm, self.has_grammar, self.extend_num_tokens = list(reqs), open_, SPEC, False, 7359


def _run(monkeypatch, script, solo=True, at_once="0"):
    """``at_once`` = FLLIPER_FORMHP_FIRST_TOKEN_AT_ONCE (qwen-1224); the cases of 22.12. are about the older rule alone."""
    from flliper.srt.managers import scheduler as sch

    monkeypatch.setenv(PFF.FTA_ENV, at_once)
    real_now = PFF.first_token_at_once

    def now(s, batch, result):
        s._formhp_solo, s.chunked_req = solo, getattr(batch, "chunked_req", None)          # (as below: only for the rule)
        try:
            return real_now(s, batch, result)
        finally:
            s._formhp_solo = False

    monkeypatch.setattr(PFF, "first_token_at_once", now)

    real_loop, real_rule = sch.Scheduler.event_loop_overlap, sch.Scheduler.is_disable_overlap_for_batch

    def loop(s):
        s.require_mlp_sync, s.chunked_req, s.result_queue = False, None, None

        def rule(batch, last_batch=None):
            s._formhp_solo = solo                                             # only for the rule: the loop's other Form B hooks stay out
            s.chunked_req = getattr(batch, "chunked_req", None)
            try:
                return real_rule(s, batch, last_batch)
            finally:
                s._formhp_solo = False

        s.is_disable_overlap_for_batch = rule
        real_loop(s)

    monkeypatch.setattr(sch.Scheduler, "event_loop_overlap", loop)
    monkeypatch.setitem(PFF._FTN, "n", 0)
    return SK._drive(monkeypatch, script)


def _device_script():
    """The long prompt's chunks, a short request riding in the second, the third behind it."""
    return [Pass("p1", [LONG], LONG), Pass("p2", [LONG, _r("short")], LONG), Pass("p3", [LONG], LONG), Pass("p4", [LONG]), Pass("D1", [LONG], mode="DECODE")]


def test_the_short_requests_first_token_goes_out_before_the_next_pass(monkeypatch):
    monkeypatch.delenv(PFF.FTN_ENV, raising=False)                            # the default: on
    ev = _run(monkeypatch, _device_script())
    assert ev.index("process:p2") < ev.index("run:p3"), ev                     # its token: right after its own pass
    assert ev.index("process:p1") > ev.index("run:p2"), ev                     # a middle chunk alone keeps the overlap
    assert ev.index("process:p3") > ev.index("run:p4"), ev
    assert ev.index("process:p4") > ev.index("run:D1"), ev                     # a decode round follows: as before
    assert [e for e in ev if e.startswith("process:")] == [f"process:{t}" for t in ("p1", "p2", "p3", "p4", "D1")], ev


@pytest.mark.parametrize("why", ["switch off", "a group"])
def test_mutant_without_the_rule_the_token_waits_for_the_next_pass(monkeypatch, why):
    if why == "switch off":
        monkeypatch.setenv(PFF.FTN_ENV, "0")
    ev = _run(monkeypatch, _device_script(), solo=why != "a group")
    assert ev.index("process:p2") > ev.index("run:p3"), ev                     # the device's order: one pass late


def test_a_long_prompts_last_chunk_before_another_prompt_is_a_first_token_too(monkeypatch):
    monkeypatch.delenv(PFF.FTN_ENV, raising=False)
    other = _r("next")
    ev = _run(monkeypatch, [Pass("a1", [LONG], LONG), Pass("a2", [LONG]), Pass("b1", [other], other), Pass("b2", [other])])
    assert ev.index("process:a2") < ev.index("run:b1") and ev.index("process:b1") > ev.index("run:b2"), ev


def test_the_scheduler_filtered_the_open_prompt_out_already(monkeypatch):
    """get_next_batch_to_run takes the open prompt out of the last batch before the rule reads it: an empty last batch waits for nobody."""
    s = types.SimpleNamespace(_formhp_solo=True, result_queue=[1], chunked_req=LONG)
    monkeypatch.delenv(PFF.FTN_ENV, raising=False)
    assert PFF.first_token_waits(s, Pass("n", [LONG], LONG), Pass("l", [], LONG)) is False
    assert PFF.first_token_waits(s, Pass("n", [LONG], LONG), Pass("l", [_r("short")], LONG)) is True
    s.result_queue = []
    assert PFF.first_token_waits(s, Pass("n", [LONG], LONG), Pass("l", [_r("short")], LONG)) is False      # nothing queued: no pop
    assert PFF.first_token_waits(s, None, Pass("l", [_r("short")])) is False


# ---- qwen-1224: before the next planning, whatever comes next ------------------------------------------------------------------------------------------------------------------------------------------
def test_a_question_alone_has_its_token_before_the_next_iteration(monkeypatch):
    """The device's case (24.12.): one question, its pass, then its decode rounds. The token left behind the next planning (``recv`` marks where an iteration begins); now it leaves in front of it."""
    script = lambda: [Pass("p1", [_r("frage")]), Pass("D1", [], mode="DECODE"), Pass("D2", [], mode="DECODE")]  # noqa: E731
    ev = _run(monkeypatch, script(), at_once="1")
    assert ev[:4] == ["recv", "run:p1", "process:p1", "recv"], ev
    assert ev.index("process:D1") > ev.index("run:D2"), ev                     # the rounds keep their overlap
    assert [e for e in ev if e.startswith("process:")] == ["process:p1", "process:D1", "process:D2"], ev


def test_the_middle_of_a_long_prompt_keeps_its_overlap_and_its_end_does_not_wait(monkeypatch):
    ev = _run(monkeypatch, _device_script(), at_once="1")
    assert ev.index("process:p1") > ev.index("run:p2") and ev.index("process:p3") > ev.index("run:p4"), ev                # nobody's token is in them
    for t in ("p2", "p4"):                                                     # a short one rode along; the long one's last piece
        assert ev[ev.index(f"run:{t}") + 1] in (f"process:{t}", "process:p1", "process:p3"), ev
    assert ev.index("process:p2") < ev.index("run:p3") and ev.index("process:p4") < ev.index("run:D1"), ev
    assert [e for e in ev if e.startswith("process:")] == [f"process:{t}" for t in ("p1", "p2", "p3", "p4", "D1")], ev   # each once, in launch order


@pytest.mark.parametrize("why", ["switch off", "a group", "sampled later"])
def test_mutants_the_token_stands_behind_the_planning(monkeypatch, why):
    if why == "sampled later":
        s = types.SimpleNamespace(_formhp_solo=True, chunked_req=None)
        monkeypatch.setenv(PFF.FTA_ENV, "1")
        p = Pass("p", [_r("frage")])
        assert PFF.first_token_at_once(s, p, types.SimpleNamespace(delay_sample_func=None)) is True
        assert PFF.first_token_at_once(s, p, types.SimpleNamespace(delay_sample_func=lambda: 0)) is False                 # its token is not drawn yet: nothing to hand over
        assert PFF.first_token_at_once(s, Pass("d", [_r("frage")], mode="DECODE"), types.SimpleNamespace(delay_sample_func=None)) is False
        assert PFF.first_token_at_once(s, p, None) is False and PFF.first_token_at_once(s, None, None) is False
        return
    ev = _run(monkeypatch, [Pass("p1", [_r("frage")]), Pass("D1", [], mode="DECODE")], solo=why != "a group", at_once="0" if why == "switch off" else "1")
    assert ev.index("process:p1") > ev.index("run:D1"), ev


def test_it_is_a_switch_of_the_file_and_on_by_default(monkeypatch):
    from flliper.srt.environ import envs
    from flliper.srt.formhp_pf2b_switches import NAMES

    monkeypatch.delenv(PFF.FTA_ENV, raising=False)
    assert PFF.FTA_ENV in NAMES and envs.FLLIPER_FORMHP_FIRST_TOKEN_AT_ONCE.get() is True and PFF._raw_on(PFF.FTA_ENV)
