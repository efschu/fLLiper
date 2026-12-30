# SPDX-License-Identifier: Apache-2.0
"""PDFLIP-D-TWIN-PASS, what was missing around the rule (qwen-1224; a pair of requests on 6924688ea7).

Two requests at once with the same beginning. "PDFLIP-D-TWIN-PASS rid=... prefix=0 shared=7799 ... waits one pass and matches them from the tree" -- and then "matched=0 ... lost=7168", 7 995 tokens
computed again: the overlapped loop had planned its pass before the result of the first one, with its pages and states, was in the tree.

Real are the loop (``Scheduler.event_loop_overlap``), the rule, the hybrid tree (pages and recurrent states) and its matcher; a small planner stands in for the scheduler's: it asks the tree and the rule for everybody
who waits, as the adder does. ``RED`` is the server before: the switch off."""
from __future__ import annotations

import importlib.util
import logging
import os
import re
import sys
import types
from array import array

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_pdflip_skip_result_now_1001 as SK  # noqa: E402  (the stub scheduler around the real loop)

from flliper.srt.managers.schedule_batch import Range  # noqa: E402
from flliper.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams  # noqa: E402
from flliper.srt.mem_cache.radix_cache import RadixKey  # noqa: E402
from flliper.srt.pdflip import d_twin_pass as tw  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

_spec = importlib.util.spec_from_file_location("_t_build_twin_first", os.path.join(HERE, "..", "mem_cache", "_hybrid_tree_builder.py"))
TREE = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(TREE)

#: the pair in small: 148 tokens in common, a state every 64
SHARED = 148


class Args:
    """The server's arguments as the tree's builder set them, with the page of the device (the builder's tree has pages of one token)."""

    page_size = mamba_cache_chunk_size = 64
    mamba_checkpoint_interval = None

    def __init__(self, real):
        self.real = real

    def enable_mamba_extra_buffer(self):
        return True

    def enable_mamba_extra_buffer_lazy(self):
        return False

    def __getattr__(self, name):
        return getattr(self.real(), name)


@pytest.fixture(autouse=True)
def _form_b(monkeypatch):
    import flliper.srt.runtime_context as rc
    from flliper.srt import formhp_detach
    from flliper.srt.pdflip import turn_anchor as ta

    monkeypatch.setattr(formhp_detach, "host_is_detached", lambda: True)        # (the Form B host plans alone when the first prompt comes)
    for k in (tw.ENV, tw.ENV_MIN_TOKENS, tw.ENV_BRANCH, tw.ENV_RESULT_FIRST, tw.ENV_RUNNING):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D")
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv(tw.ENV_BRANCH_MIN, "64")
    monkeypatch.setattr(ta, "d_split_only_rank", lambda: False)
    monkeypatch.setattr(tw, "AFTER", {"first": 0, "taken": 0, "missed": 0, "tokens": 0})
    real = rc.get_server_args
    monkeypatch.setattr(rc, "get_server_args", lambda: Args(real))


def req(rid, own, n=20, shared=SHARED):
    ids = array("q", list(range(1, shared + 1)) + list(range(own, own + n)))
    return types.SimpleNamespace(rid=rid, extra_key=None, origin_input_ids=ids, full_untruncated_fill_ids=ids, output_ids=[], extend_range=None, mamba_branching_seqlen=None)


class Tree:
    """The hybrid tree: a prompt's states go in first, each as its own node, then the whole text (``cache_unfinished_req``)."""

    def __init__(self):
        self.cache, self.pool, self.kv = TREE._build()

    def matched(self, ids) -> int:
        return len(self.cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", ids)))).device_indices)

    def put(self, ids, states):
        for at in sorted(states):
            self.cache.insert(InsertParams(key=RadixKey(array("q", ids[:at])), value=self.kv.alloc(at), mamba_value=self.pool.mamba_allocator.alloc(1).reshape(1)))


class Batch(SK._Batch):
    def __init__(self, tag, mode, reqs=(), chunked=None):
        super().__init__(tag, mode)
        self.reqs, self.chunked_req = list(reqs), chunked


class Loop:
    """The real loop over a planner that takes prompts first; ``chunk`` = the rows of one pass."""

    def __init__(self, monkeypatch, *queue, chunk=4096, rounds=3, lays=True, delayed=False, comes=()):
        from flliper.srt.managers import scheduler as sch

        self.tree, self.ev, self.took, self.rounds, self.chunk, self.lays, self.n, self.mp = Tree(), [], {}, rounds, chunk, lays, 0, monkeypatch
        self.delayed = delayed
        real = sch.Scheduler.event_loop_overlap

        def loop(s):
            self.s = s
            s.waiting_queue, s.chunked_req, s.require_mlp_sync = list(queue), None, False
            self.comes = list(comes)                                           # who comes with the turns of the loop behind the first
            s.request_receiver = types.SimpleNamespace(recv_requests=lambda: self.ev.append("recv") or (self.comes.pop(0) if self.comes else []))
            s.process_input_requests = lambda reqs: [(setattr(r, "prefix_indices", range(self.tree.matched(r.origin_input_ids[:-1]))), s.waiting_queue.append(r)) for r in reqs]
            s.get_next_batch_to_run = self.plan
            s.run_batch = lambda b: self.ev.append(f"run:{b.tag}") or types.SimpleNamespace(delay_sample_func=(lambda: None) if delayed and b.forward_mode.is_extend() else None, tag=b.tag)
            s.process_batch_result = self.result
            s.launch_batch_sample_if_needed = self.sample
            real(s)

        monkeypatch.setattr(sch.Scheduler, "event_loop_overlap", loop)
        SK._drive(monkeypatch, [])

    def sample(self, result, batch):
        if result is not None and result.delay_sample_func is not None:
            self.ev.append(f"sample:{batch.tag}")
            result.delay_sample_func = None

    def plan(self, running_batch=None, last_batch=None):
        s, run, room = self.s, [], self.chunk
        cr, s.chunked_req = s.chunked_req, None
        if cr is not None:                                                      # its piece goes into the tree here, not with a result
            self.tree.put(cr.origin_input_ids, {cr.extend_range.end})
            cr.extend_range = Range(cr.extend_range.end, min(cr.extend_range.end + room, len(cr.origin_input_ids)))
            run.append(cr)
        for r in list(s.waiting_queue):
            at = self.tree.matched(r.origin_input_ids[:-1])
            if tw.waits(r, at, run):
                continue
            used = sum(x.extend_range.end - x.extend_range.start for x in run)
            if used >= room:
                break
            r.extend_range = Range(at, min(at + room - used, len(r.origin_input_ids)))
            self.took.setdefault(r.rid, []).append(at)
            s.waiting_queue.remove(r), run.append(r)
        if run:
            self.n += 1
            s.chunked_req = next((r for r in run if r.extend_range.end < len(r.origin_input_ids)), None)
            return types.SimpleNamespace(running_batch=None, batch_to_run=Batch("P%d(%s)" % (self.n, "+".join(r.rid for r in run)), "EXTEND", run, s.chunked_req))
        if self.rounds:
            self.rounds -= 1
            return types.SimpleNamespace(running_batch=None, batch_to_run=Batch(f"D{self.rounds}", "DECODE"))
        s.gracefully_exit = True
        return types.SimpleNamespace(running_batch=None, batch_to_run=None)

    def result(self, batch, _result):
        assert _result.delay_sample_func is None, "its tokens were never sampled"
        self.ev.append(f"result:{batch.tag}")
        for r in batch.reqs if batch.forward_mode.is_extend() else ():
            if r is batch.chunked_req:
                continue
            n = len(r.origin_input_ids)
            branch = {int(r.mamba_branching_seqlen)} if r.mamba_branching_seqlen and self.lays else set()
            branch |= {t for t in getattr(r, "tracks", ()) if self.lays}
            self.tree.put(r.origin_input_ids, branch | {n})


def untimed(line):
    """A line without how long the wait took (it is there: ``.. pass(es), 812 ms)``)."""
    assert re.search(r"pass\(es\), \d+ ms\)", line.getMessage()), line.getMessage()
    return re.sub(r", \d+ ms\)", ")", line.getMessage())


def lines(caplog, what):
    return [r for r in caplog.records if f"{tw.MARK} {what}" in r.getMessage()]


def test_the_one_that_waited_matches_what_it_waited_for(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    a, b = req("a", 1000), req("b", 2000)
    lo = Loop(monkeypatch, a, b)
    assert lo.took == {"a": [0], "b": [128]}, "the state of the twin's step at the end of the common beginning (148, on the grid of 64)"
    assert lo.ev[:5] == ["recv", "run:P1(a)", "result:P1(a)", "recv", "run:P2(b)"], lo.ev
    line, = lines(caplog, "TAKEN")
    assert "rid=b twin=a matched=128 (before it waited 0; shared to 148; 1 pass(es)): it computes 40 tokens, 128 are not computed twice" in untimed(line)
    assert len(lines(caplog, "RESULT FIRST")) == 1 and not lines(caplog, "MISSED")
    results = [e for e in lo.ev if e.startswith("result:")]
    assert results == ["result:P1(a)", "result:P2(b)", "result:D2", "result:D1", "result:D0"], "every result once, in the order of the launches"


def test_RED_planned_beside_its_twin_it_matched_nothing_and_now_it_says_so(monkeypatch, caplog):
    """And the line that would have shown it."""
    caplog.set_level(logging.INFO)
    monkeypatch.setenv(tw.ENV_RESULT_FIRST, "0")
    lo = Loop(monkeypatch, req("a", 1000), req("b", 2000))
    assert lo.took == {"a": [0], "b": [0]}
    assert lo.ev.index("run:P2(b)") < lo.ev.index("result:P1(a)")
    line, = lines(caplog, "MISSED")
    assert line.levelno == logging.WARNING and "rid=b twin=a matched=0 (before it waited 0; shared to 148; the twin's step laid a state for it at 128; 1 pass(es)): it waited for nothing" in untimed(line)
    assert "computes 168 tokens itself" in line.getMessage() and not lines(caplog, "TAKEN")


def test_a_state_that_was_not_laid_is_named(monkeypatch, caplog):
    """The pages are there, the recurrent state is not: a hybrid model starts from the last state."""
    caplog.set_level(logging.INFO)
    lo = Loop(monkeypatch, req("a", 1000), req("b", 2000), lays=False)
    assert lo.took["b"] == [0]
    line, = lines(caplog, "MISSED")
    assert "laid a state for it at 128" in line.getMessage()


def test_less_than_it_waited_for_is_named_too(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    b = req("b", 2000)
    a = req("a", 1000)
    a.extend_range = Range(0, 168)
    assert tw.waits(b, 0, [a]) is True and a.mamba_branching_seqlen == 128
    assert tw.waits(b, 64, []) is False
    line, = lines(caplog, "MISSED")
    assert "matched=64" in line.getMessage() and "for less than it was put back for" in line.getMessage()
    assert tw.waits(b, 64, []) is False and len(lines(caplog, "MISSED")) == 1, "judged once"


def test_a_long_prompts_piece_keeps_the_overlap(monkeypatch, caplog):
    """Its pieces are in the tree with the next plan: the loop goes on beside the card, and only its last pass is waited for."""
    caplog.set_level(logging.INFO)
    lo = Loop(monkeypatch, req("a", 1000, n=20, shared=300), req("b", 2000, n=20, shared=300), chunk=128)
    assert lo.took["b"][0] >= 256 and lo.took["a"] == [0]
    runs = [e for e in lo.ev if e.startswith("run:P")]
    assert runs[:3] == ["run:P1(a)", "run:P2(a)", "run:P3(a+b)"], lo.ev
    assert lo.ev.index("result:P1(a)") > lo.ev.index("run:P2(a)") and lo.ev.index("result:P2(a)") > lo.ev.index("run:P3(a+b)"), lo.ev
    assert not lines(caplog, "RESULT FIRST") and not lines(caplog, "MISSED")
    line, = lines(caplog, "TAKEN")
    assert "matched=256 (before it waited 0" in line.getMessage() and "2 pass(es)" in line.getMessage()


def test_whoever_does_not_wait_costs_nobody_the_overlap(monkeypatch):
    lo = Loop(monkeypatch, req("a", 1000), req("b", 2000, shared=0), chunk=168)
    assert lo.took == {"a": [0], "b": [0]}
    assert lo.ev.index("result:P1(a)") > lo.ev.index("run:P2(b)"), lo.ev


def test_a_delayed_sample_goes_first(monkeypatch):
    """A constrained request without a draft: its token is sampled behind the last result; the pass is taken in only then."""
    lo = Loop(monkeypatch, req("a", 1000), req("b", 2000), delayed=True)
    assert lo.took["b"] == [128]
    assert lo.ev[:6] == ["recv", "run:P1(a)", "sample:P1(a)", "result:P1(a)", "recv", "run:P2(b)"], lo.ev


def test_a_pass_from_the_side_thread_is_taken_in_first_too(monkeypatch):
    """``_formhp_side_poll`` hands over a pass that ran beside the seats: it is the last batch of this turn, and planning would come before its result."""
    from flliper.srt.managers import scheduler as sch

    a, b = req("a", 1000), req("b", 2000)
    a.extend_range = Range(0, 168)
    assert tw.waits(b, 0, [a])
    side = [(Batch("S(a)", "EXTEND", [a]), types.SimpleNamespace(delay_sample_func=None, tag="S(a)"))]
    monkeypatch.setattr(sch, "_formhp_side_poll", lambda s: side.pop() if side else None)
    real = SK._Stub.__getattr__
    seen = {}

    def stub(self, name):
        seen.setdefault(name, 0)
        return real(self, name)

    monkeypatch.setattr(SK._Stub, "__getattr__", stub)
    old = sch.Scheduler.event_loop_overlap

    def loop(s):
        s._formhp_pdconc_side = object()
        old(s)

    monkeypatch.setattr(sch.Scheduler, "event_loop_overlap", loop)
    lo = Loop(monkeypatch, b)
    assert lo.took["b"] == [128], lo.ev
    assert lo.ev.index("result:S(a)") < lo.ev.index("run:P1(b)")


def test_what_it_is_asked_with():
    a, b, c = req("a", 1000), req("b", 2000), req("c", 3000)
    a.extend_range = Range(0, 168)
    assert tw.waits(b, 0, [a])
    batch, s = Batch("P", "EXTEND", [a]), types.SimpleNamespace(waiting_queue=[c, b], chunked_req=None)
    assert tw.result_first(s, batch) is True
    assert tw.result_first(s, Batch("D", "DECODE", [a])) is False, "a round of the seats brings no prompt into the tree"
    assert tw.result_first(s, Batch("P", "EXTEND", [c])) is False, "another one's pass"
    assert tw.result_first(s, None) is False
    s.chunked_req = a
    assert tw.result_first(s, batch) is False, "its prompt goes on"
    s.chunked_req, s.waiting_queue = None, [c]
    assert tw.result_first(s, batch) is False, "nobody waits for it any more"
    s.waiting_queue = []
    assert tw.result_first(s, batch) is False


def test_waiting_twice_keeps_the_first_match(caplog):
    caplog.set_level(logging.INFO)
    a, c, b = req("a", 1000), req("c", 3000), req("b", 2000)
    a.extend_range, c.extend_range = Range(0, 168), Range(64, 168)
    assert tw.waits(b, 0, [a]) and tw.waits(b, 64, [c])
    assert tw.waits(b, 128, []) is False
    line, = lines(caplog, "TAKEN")
    assert "twin=c matched=128 (before it waited 0" in line.getMessage() and "2 pass(es)" in line.getMessage()


def test_a_question_that_fails_leaves_the_overlap_and_is_named_once(caplog):
    s = types.SimpleNamespace(waiting_queue=[types.SimpleNamespace(**{tw.WAIT_ATTR: {"twin": "a"}})], chunked_req=None)
    bad = types.SimpleNamespace(forward_mode=None, reqs=[])
    assert tw.result_first(s, bad) is False and tw.result_first(s, bad) is False
    assert len([r for r in caplog.records if "could not be judged" in r.getMessage()]) == 1


# ---- who comes while the pass is on the card (R2z of the scheduler's rules) ----------------------------------------------------------------------------
def _on_the_card(at=(128,)):
    """The first of the pair, its step laying states of its own at ``at`` (the turn track: the start of its last message)."""
    from flliper.srt.pdflip import turn_anchor as ta

    a = req("a", 1000)
    a.tracks = at
    if at:
        setattr(a, ta.PENDING_ATTR, (at[0], object(), None, 0, 168))
    return a


@pytest.mark.parametrize("on", [False, True])
def test_who_comes_while_its_beginning_is_computed(monkeypatch, caplog, on):
    """/ 55Z: the second request of the pair comes when the first one's pass is on the card."""
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(tw, "RUNNING_MIN", 64)
    if not on:
        monkeypatch.setenv(tw.ENV_RUNNING, "0")
    b = req("b", 2000)
    lo = Loop(monkeypatch, _on_the_card(), comes=[[], [b]])
    assert lo.took == {"a": [0], "b": [128 if on else 0]}
    assert (lo.ev.index("result:P1(a)") < lo.ev.index("run:P2(b)")) is on
    assert len(lines(caplog, "RUNNING")) == int(on) == len(lines(caplog, "TAKEN")) and not lines(caplog, "MISSED")


@pytest.mark.parametrize("why", ["no state inside the common beginning", "too little in common", "another beginning", "a round of the seats", "its prompt goes on", "it wrote before", "it matches as deep", "the rule is off"])
def test_nobody_waits_for_nothing(monkeypatch, why):
    monkeypatch.setattr(tw, "RUNNING_MIN", 64)
    a, b = _on_the_card(), req("b", 2000)
    a.extend_range, a.prefix_indices, b.prefix_indices = Range(0, 168), range(0), range(0)
    batch, s = Batch("P", "EXTEND", [a]), types.SimpleNamespace(waiting_queue=[b], chunked_req=None)
    s.result_queue = [(batch, None)]
    if why == "no state inside the common beginning":
        a = _on_the_card(at=()); a.extend_range, a.mamba_last_track_seqlen = Range(0, 168), 160; batch.reqs = [a]
    elif why == "too little in common":
        monkeypatch.setattr(tw, "RUNNING_MIN", 149)
    elif why == "another beginning":
        b.origin_input_ids = b.full_untruncated_fill_ids = array("q", range(5000, 5168))
    elif why == "a round of the seats":
        s.result_queue = [(Batch("D", "DECODE", [a]), None)]
    elif why == "its prompt goes on":
        s.chunked_req = a
    elif why == "it wrote before":
        b.output_ids = [5]
    elif why == "it matches as deep":
        b.prefix_indices = range(100)
    else:
        monkeypatch.setenv(tw.ENV, "0")
    assert tw.running_first(s) is False and getattr(b, tw.WAIT_ATTR, None) is None and tw.step_aside(s) == []


@pytest.mark.parametrize("n,end,counts", [(168, 128, True), (168, 138, False), (192, 192, False), (193, 192, True)])
def test_which_state_at_the_first_ones_end_counts(monkeypatch, n, end, counts):
    """The one the tree can file: at a page's end, and a token of the prompt behind it."""
    monkeypatch.setattr(tw, "RUNNING_MIN", 64)
    a, b = _on_the_card(at=()), req("b", 9000, n=300, shared=n)
    a.origin_input_ids = a.full_untruncated_fill_ids = b.origin_input_ids[:n]
    a.extend_range, a.mamba_last_track_seqlen, b.prefix_indices = Range(0, n), end, range(0)
    s = types.SimpleNamespace(waiting_queue=[b], chunked_req=None, result_queue=[(Batch("P", "EXTEND", [a]), None)])
    assert tw.running_first(s) is counts and (getattr(b, tw.WAIT_ATTR, None) or {"at": None})["at"] == (end if counts else None)


@pytest.mark.parametrize("page,n,reach", [(64, 3392, 3328), (64, 3393, 3328), (64, 3394, 3392), (64, 3457, 3392), (64, 3458, 3456), (64, 1, 0), (1, 3392, 3390)])
def test_how_deep_a_request_can_match_itself(monkeypatch, page, n, reach):
    """On the metal: of 3 393 tokens asked again 3 328 came out of the tree, the first one's state lay at 3 392. All but the last token, a pair of tokens for the last unit, whole pages."""
    monkeypatch.setattr(Args, "page_size", page)
    assert tw._reach(req("b", 9000, n=n, shared=0)) == reach


def test_what_is_waited_for_when_it_is_worth_it(monkeypatch):
    monkeypatch.setattr(tw, "RUNNING_MIN", 64)
    a, b = _on_the_card(), req("b", 2000)
    a.extend_range, b.prefix_indices, a.mamba_last_track_seqlen = Range(0, 168), range(0), 160
    s = types.SimpleNamespace(waiting_queue=[b], chunked_req=None, result_queue=[(Batch("P", "EXTEND", [a]), None)])
    assert tw.running_first(s) is True and getattr(b, tw.WAIT_ATTR)["at"] == 128, "the state inside the common beginning, not the one at the twin's end"
    assert tw.running_first(s) is False, "one wait"


# ---- by the clock: who waits for whom, and how long -------------------------------------------------------------------------------------------------
class Clock(Loop):
    """The same loop with a card and a clock: a pass keeps the card busy for 100 ms and 0.2 a row (the prompt of the pair in large, 7 600 rows, 1.6 s), the thread needs 5 ms to plan and 20 to launch, and whoever
    wants a pass's result waits for its end. Requests come at their time. The plan goes through ``Scheduler.get_new_batch_prefill`` itself."""

    PLAN, LAUNCH, FIX, ROW = 5.0, 20.0, 100.0, 0.2

    def __init__(self, monkeypatch, at, seats=0, chunk=100_000, lays=True):
        self.now, self.free, self.at, self.end, self.start, self.first, self.seats, self.done = 0.0, 0.0, sorted(at, key=lambda x: x[0]), {}, {}, {}, seats, False
        self.at_ = [t for t, _r in self.at]
        super().__init__(monkeypatch, chunk=chunk, rounds=0, lays=lays)

    def _come(self):
        self.done = self.s.gracefully_exit = not self.at and len(self.first) == self.asked
        got = [r for t, r in self.at if t <= self.now]
        self.at = [x for x in self.at if x[0] > self.now]
        for stop in [r for r in got if callable(r)]:                             # somebody pressed stop: what the scheduler does with a request whose pass is on the card (``_abort_request_now``)
            stop()
        return [r for r in got if not callable(r)]

    def plan(self, running_batch=None, last_batch=None):
        from flliper.srt.managers import scheduler as sch

        s = self.s
        self.turns = getattr(self, "turns", 0) + 1
        assert self.turns < 3000, f"somebody never gets his turn: {sorted(self.first)} answered, {[r.rid for r in s.waiting_queue]} in the queue"
        if not hasattr(self, "asked"):
            self.mp.setattr(tw, "time", types.SimpleNamespace(monotonic=lambda: self.now / 1e3))      # (the line says how long somebody waited: by this clock)
            self.asked = sum(not callable(r) for _t, r in self.at)
            s.request_receiver = types.SimpleNamespace(recv_requests=self._come)
            s.prefill_delayer = s.tree_cache = None
            s.pdflip_dormant = s._pdflip_vision_rank_stage = s._pdflip_vision_follower_gate = False
            s._get_new_batch_prefill_raw = lambda prefill_delayer_single_pass, running_batch: (self._prompts(), running_batch)
            s.run_batch = self._run
        self.now += self.PLAN
        got = sch.Scheduler.get_new_batch_prefill(s, None).batch_to_run
        if got is None and self.seats:
            got = Batch("D", "DECODE")
        if got is None and not s.result_queue:
            self.now = max(self.now, self.at[0][0] if self.at else self.now)     # nothing to do: until somebody comes
        return types.SimpleNamespace(running_batch=None, batch_to_run=got)

    def _prompts(self):
        out, over = super().plan().batch_to_run, self.done                    # (the small planner ends the loop when it has nothing; here the clock does)
        self.s.gracefully_exit = over
        return out

    def _run(self, b):
        self.ev.append(f"run:{b.tag}")
        self.now += self.LAUNCH
        ext = b.forward_mode.is_extend()
        rows = sum(r.extend_range.end - r.extend_range.start for r in b.reqs) if ext else 0
        begin = max(self.now, self.free)
        self.free = begin + (self.FIX + self.ROW * rows if ext else 15.0)
        for r in b.reqs if ext else ():
            self.start.setdefault(r.rid, begin)
            self.end[r.rid] = self.free
        over = self.free
        return types.SimpleNamespace(delay_sample_func=None, tag=b.tag, over=over, copy_done=types.SimpleNamespace(query=lambda: self.now >= over))

    def result(self, batch, result):
        self.now = max(self.now, result.over)
        super().result(batch, result)
        for r in batch.reqs if batch.forward_mode.is_extend() else ():
            self.first.setdefault(r.rid, self.now)


#: a client's pair: two requests of 7 616 tokens with 7 360 in common, a state just behind them; the second one 14 ms behind the first
BIG = 7360


def _big(rid, own, n=256, shared=BIG, states=(BIG,)):
    from flliper.srt.pdflip import turn_anchor as ta

    r = req(rid, own, n=n - 1, shared=shared + 1)                                 # (the token their last messages start with is common as well: the state lies in front of it)
    if states:
        r.tracks = states
        setattr(r, ta.PENDING_ATTR, (states[0], object(), None, 0, len(r.origin_input_ids)))
    return r


def _other(rid, n=300, base=500_000):
    r = req(rid, base, n=n, shared=0)
    return r


@pytest.fixture
def rooms(monkeypatch):
    """The bench's tree with room for prompts of 7 616 tokens: their pages are only counted here."""
    class Big(Tree):
        def __init__(self):
            self.texts = []

        def matched(self, ids):
            return max((t for text, states in self.texts for t in states if t <= len(ids) and text[:t] == ids[:t]), default=0)

        def put(self, ids, states):
            self.texts.append((ids, sorted(states)))

    monkeypatch.setattr(sys.modules[__name__], "Tree", Big)


def _both(monkeypatch, at, **kw):
    """The same arrivals with the rule and without it. -> (with, without)"""
    out = []
    for on in ("1", "0"):
        with monkeypatch.context() as m:
            m.setenv(tw.ENV_RUNNING, on)
            out.append(Clock(m, [(t, make()) for t, make in at], **kw))
    return out


@pytest.mark.parametrize("seats", [0, 1])
@pytest.mark.parametrize("behind", [14.0, 3.0, 24.0, 60.0, 900.0])
def test_the_second_of_a_pair_comes_14_ms_later(monkeypatch, caplog, rooms, behind, seats):
    """As a client sends such a pair, wherever the loop stands when the first one comes. With the rule the second one computes its own 256 tokens behind the first one's pass; without it all of its 7 616 as soon as
    it is not in the same plan and the pass is not over yet -- on a server at rest always."""
    caplog.set_level(logging.INFO)
    twice = 0
    for t0 in (1000.0 + 4.0 * k for k in range(10)):
        caplog.clear()
        on, off = _both(monkeypatch, [(t0, lambda: _big("a", 600_000)), (t0 + behind, lambda: _big("b", 700_000))], seats=seats)
        assert on.took == {"a": [0], "b": [BIG]} and off.took["a"] == [0]
        assert abs(on.first["a"] - off.first["a"]) < 1.0 and on.first["b"] <= off.first["b"] + 1.0, "the first one does not notice, the second one never loses"
        assert 0.0 <= on.start["b"] - on.end["a"] < 45.0, "at once when the first one has read the beginning"
        if off.took["b"] == [0]:
            twice += 1
            assert off.first["b"] - on.first["b"] > 0.9 * BIG * Clock.ROW
            said, = lines(caplog, "TAKEN")
            assert len(lines(caplog, "RUNNING")) == 1 and "it computes 256 tokens, 7360 are not computed twice" in untimed(said)
            waited = int(re.search(r", (\d+) ms\)", said.getMessage())[1])
            assert 0.0 <= on.start["b"] - on.at_[1] - waited < 60.0, "from its coming (the loop takes it up a turn later) to its plan"
        assert not lines(caplog, "MISSED")
    assert (twice == 10) if behind == 14.0 and not seats else (twice > 0) if behind < 60.0 else True, twice


@pytest.mark.parametrize("seats", [0, 1])
def test_a_short_one_with_another_beginning_does_not_wait(monkeypatch, caplog, rooms, seats):
    """The counter-check of the rule: 14 ms behind the first, nothing in common. Planned beside the pass as ever, to the millisecond."""
    caplog.set_level(logging.INFO)
    on, off = _both(monkeypatch, [(1000.0, lambda: _big("a", 600_000)), (1014.0, lambda: _other("c"))], seats=seats)
    assert (on.start, on.end, on.first) == (off.start, off.end, off.first) and not lines(caplog, "RUNNING")
    assert on.ev.index("run:P2(c)") < on.ev.index("result:P1(a)"), "planned and launched while the first one's pass computes"


@pytest.mark.parametrize("order", ["bc", "cb"])
def test_beside_the_newcomer_the_others_go_on(monkeypatch, caplog, rooms, order):
    """Both at once: the twin waits, the other one is planned beside the running pass and finds its place without the twin's 7 616 tokens in front of it."""
    caplog.set_level(logging.INFO)
    make = {"b": lambda: _big("b", 700_000), "c": lambda: _other("c")}
    on, off = _both(monkeypatch, [(1000.0, lambda: _big("a", 600_000))] + [(1014.0, make[x]) for x in order])
    assert on.took == {"a": [0], "b": [BIG], "c": [0]} and off.took["b"] == [0]
    assert on.start["c"] <= off.start["c"] and on.first["c"] < off.first["c"] and on.first["b"] < off.first["b"]
    assert on.ev.index("run:P2(c)") < on.ev.index("result:P1(a)"), "the other one is planned and launched while the first one's pass computes"


def test_nobody_waits_for_a_free_card(monkeypatch, rooms):
    """The pass is over, its result is not fetched yet: it is, at once, and everybody is planned from the tree -- also beside somebody else."""
    a, b, c = _big("a", 600_000), _big("b", 700_000), _other("c")
    a.extend_range, a.prefix_indices, b.prefix_indices, c.prefix_indices = Range(0, 7616), range(0), range(0), range(0)
    for done, first in ((True, True), (False, False)):
        for r in (b, c):
            r.__dict__.pop(tw.WAIT_ATTR, None)
        s = types.SimpleNamespace(waiting_queue=[b, c], chunked_req=None, result_queue=[(Batch("P", "EXTEND", [a]), types.SimpleNamespace(copy_done=types.SimpleNamespace(query=lambda: done)))])
        assert tw.running_first(s) is first
        held = tw.step_aside(s)
        assert ([r for _i, r in held], s.waiting_queue) == (([], [b, c]) if first else ([b], [c]))
        tw.step_back(s, held)
        assert s.waiting_queue == [b, c], "back in its place"


def test_the_ranks_of_a_group_do_not_ask_their_cards(monkeypatch, rooms):
    """Several ranks that plan the same pass, each for itself: one card is through, the next is not yet. They decide without asking."""
    from flliper.srt import formhp_detach

    monkeypatch.setattr(formhp_detach, "host_is_detached", lambda: False)
    said = []
    for done in (True, False):
        a, b, c = _big("a", 600_000), _big("b", 700_000), _other("c")
        a.extend_range, a.prefix_indices, b.prefix_indices, c.prefix_indices = Range(0, 7616), range(0), range(0), range(0)
        s = types.SimpleNamespace(waiting_queue=[b, c], chunked_req=None, result_queue=[(Batch("P", "EXTEND", [a]), types.SimpleNamespace(copy_done=types.SimpleNamespace(query=lambda: done)))])
        said.append((tw.running_first(s), [(i, r.rid) for i, r in tw.step_aside(s)]))
    assert said == [(False, [(0, "b")])] * 2


def test_who_steps_aside_does_so_for_one_plan(monkeypatch, rooms):
    a, b, c = _big("a", 600_000), _big("b", 700_000), _other("c")
    a.extend_range, a.prefix_indices, b.prefix_indices, c.prefix_indices = Range(0, 7616), range(0), range(0), range(0)
    s = types.SimpleNamespace(waiting_queue=[c, b], chunked_req=None, result_queue=[(Batch("P", "EXTEND", [a]), None)])
    assert tw.running_first(s) is False
    s.result_queue = [(Batch("D", "DECODE"), None)]                                # no plan was asked for, and the pass is through meanwhile
    assert tw.step_aside(s) == [] and s.waiting_queue == [c, b]
    s.result_queue = [(Batch("P", "EXTEND", [a]), None)]
    assert tw.running_first(s) is False and tw.step_aside(s) == [], "it has waited once"


# ---- the first one is given up, and three at once ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("left", ["its states", "nothing"])
@pytest.mark.parametrize("when", [1.0, 14.0, 20.0, 700.0])
def test_the_first_one_is_given_up_while_the_second_one_waits_for_it(monkeypatch, caplog, rooms, when, left):
    """Stop is pressed on the first one before, with or behind the second one's coming. Its pass is on the card and runs to its end either way; the result of an aborted prompt puts its text and the states inside it
    into the tree like any other (``release_kv_cache`` -> ``cache_finished_req``, the second tracks in front of it). The second one is planned at that pass's end, whatever became of the first -- also where
    nothing of it reached the tree: then it computes its prompt itself, and the line says that it waited for nothing."""
    caplog.set_level(logging.INFO)
    a = _big("a", 600_000)
    stop = lambda: setattr(a, "to_finish", object())                                                                           # noqa: E731
    lo = Clock(monkeypatch, [(1000.0, a), (1000.0 + when, stop), (1014.0, _big("b", 700_000))], lays=left != "nothing")
    assert a.to_finish is not None and lo.took == {"a": [0], "b": [BIG if left != "nothing" else 0]}, "once planned, once computed"
    assert 0.0 <= lo.start["b"] - lo.end["a"] < 45.0, "the card was busy until then"
    assert len(lines(caplog, "RUNNING")) == 1 and [len(lines(caplog, x)) for x in ("TAKEN", "MISSED")] == ([1, 0] if left != "nothing" else [0, 1])


@pytest.mark.parametrize("behind", [(14.0, 28.0), (14.0, 14.0), (0.0, 14.0), (14.0, 900.0)])
@pytest.mark.parametrize("seats", [0, 1])
def test_three_with_the_same_beginning(monkeypatch, caplog, rooms, behind, seats):
    """The beginning is computed once, the other two compute their own ends. Who comes with the second one goes with it; who comes while the loop waits for the first one's result is received behind that and planned
    beside the second one's pass: the next one."""
    caplog.set_level(logging.INFO)
    at = [(1000.0, lambda: _big("a", 600_000)), (1000.0 + behind[0], lambda: _big("b", 700_000)), (1000.0 + behind[1], lambda: _big("c", 800_000))]
    with monkeypatch.context() as m:
        on = Clock(m, [(t, make()) for t, make in at], seats=seats)
    assert on.took == {"a": [0], "b": [BIG], "c": [BIG]} and not lines(caplog, "MISSED")
    together = behind in ((14.0, 14.0), (0.0, 14.0))                             # (0, 14): the second one was put back in the first one's plan, the third one is received in front of the next
    assert 0.0 <= on.start["b"] - on.end["a"] < 45.0 and on.start["c"] == (on.start["b"] if together else on.end["b"])
    assert on.ev.count("recv") > 0 and [e for e in on.ev if e.startswith("run:P")] == (["run:P1(a)", "run:P2(b+c)"] if together else ["run:P1(a)", "run:P2(b)", "run:P3(c)"])
    _on, off = _both(monkeypatch, at, seats=seats)
    assert on.first["a"] <= off.first["a"] + 1.0 and on.first["b"] <= off.first["b"] + 1.0 and on.first["c"] <= off.first["c"] + 1.0


def test_three_two_of_them_alike_to_the_end(monkeypatch, caplog, rooms):
    """The second and the third share more than the first has: the third waits for the second as well, one pass, by the rule in the adder."""
    caplog.set_level(logging.INFO)
    lo = Clock(monkeypatch, [(1000.0, _big("a", 600_000)), (1014.0, _big("b", 700_000, n=2000, states=(BIG + 1984,))), (1014.0, _big("c", 700_000, n=2040, states=()))])
    assert lo.took["a"] == [0] and lo.took["b"] == [BIG] and lo.took["c"][0] >= BIG and not lines(caplog, "MISSED")
