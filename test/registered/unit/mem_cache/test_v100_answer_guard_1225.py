# SPDX-License-Identifier: Apache-2.0
"""v100-1225 FORMHP-WRONG-READ: an answer that was computed without one of its experts, or with numbers that are none, ends with an error before a token of it is used, and nothing of it is found again in a cache.

Real: the guard and its words, the round's copies (GraphStats), the experts' map, the request table and the state slots, the prefix tree with the operation's settings, the requests, both result functions, the
streamer, the way requests are ended and their nodes taken out (formhp_nan_purge), the lend and its rows. Of the scheduler there is what those ask of it. CPU only."""
from __future__ import annotations

import logging
import os
import sys
import types
from array import array

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "formhp"), os.path.join(os.path.dirname(HERE), "models")]

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_output_first_1223 as OF  # noqa: E402
import test_v100_row_guard_1225 as RGT  # noqa: E402
from test_v100_row_guard_1225 import card  # noqa: E402,F401
from flliper.srt import formhp_answer_guard as AG  # noqa: E402
from flliper.srt import formhp_graph_window as gw  # noqa: E402
from flliper.srt import formhp_lend_rows as LR  # noqa: E402
from flliper.srt import formhp_wrong_sum as WS  # noqa: E402
from flliper.srt.layers.moe import formhp_nan_purge as P  # noqa: E402
from flliper.srt.layers.moe import formhp_nan_response as NR  # noqa: E402
from flliper.srt.layers.moe import formhp_tier_map as tm  # noqa: E402
from flliper.srt.managers.schedule_batch import FINISH_ABORT  # noqa: E402
from flliper.srt.model_executor.forward_batch_info import ForwardMode  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

L, E, H = 3, 16, 32
NAN, INF = float("nan"), float("inf")


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv(AG.ENV, raising=False)
    monkeypatch.setitem(LR._INSTALLED, "lend", None)
    NR._reset_for_tests()
    WS.reset_for_tests()
    yield
    AG._GUARD = None
    NR._reset_for_tests()
    WS.reset_for_tests()                                                            # (how often the disk has stood in this start)


def _guard():
    m = tm.ExpertTierMap(torch.zeros((L, E), dtype=torch.uint8), torch.arange(E, dtype=torch.int16).repeat(L, 1), torch.full((L, E), -1, dtype=torch.int32), device="cpu")
    stats = gw.GraphStats(L, E, gw.GraphState("cpu"), heat=False)
    stats.rguard_src = m.readguard_hits
    stats._h_rguard = stats.watch(m.readguard_hits)
    g = AG.attach(m, stats)
    g.keep = m, stats
    return g


def _pass(rids, slots, lens=None, pre=None, w=4):
    """What the model's forward has of a pass (``lens``: a prompt's) or of a round of ``w`` rows a request."""
    n = len(rids)
    return types.SimpleNamespace(forward_mode=ForwardMode.DECODE if lens is None else ForwardMode.EXTEND, rids=list(rids), req_pool_indices=torch.tensor(slots), req_pool_indices_cpu=torch.tensor(slots),
                                 extend_seq_lens=None if lens is None else torch.tensor(lens, dtype=torch.int32), extend_prefix_lens_cpu=None if lens is None else list(pre or [0] * n))


def _rows(n, *bad):
    x = torch.randn(n, H, dtype=torch.float32).to(torch.bfloat16)
    for row, value in bad:
        x[row, 7] = value
    return x


def _said(g):
    return sorted(int(i) for i in np.flatnonzero(np.isnan(g.v_flags)))


# -- on the card ------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("value", [NAN, INF, -INF])
def test_the_word_of_exactly_that_request_is_set(value):
    g = _guard()
    g.rows(_rows(13), _pass(["a", "b", "c"], [5, 2, 7], [6, 3, 4]))
    assert _said(g) == []
    g.rows(_rows(13, (8, value)), _pass(["a", "b", "c"], [5, 2, 7], [6, 3, 4]))      # row 8 is the last one of the second request
    assert _said(g) == [2]
    g.rows(_rows(8, (3, value)), _pass(["a", "c"], [5, 7]))                          # a round of four rows each: the first one's last
    assert _said(g) == [2, 5]
    g.rows(_rows(1200, (0, value)), _pass(["d"], [1], [1200]))
    assert _said(g) == [1, 2, 5]


def test_every_row_of_a_pass_belongs_to_its_request():
    """Three prompts of 6, 3 and 4 rows in one pass, slots 5, 2 and 7."""
    for row, slot in ((0, 5), (5, 5), (6, 2), (8, 2), (9, 7), (12, 7)):
        g = _guard()
        g.rows(_rows(13, (row, NAN)), _pass(["a", "b", "c"], [5, 2, 7], [6, 3, 4]))
        assert _said(g) == [slot], row


def test_a_slots_word_belongs_to_its_request_from_the_first_pass_on():
    """What the one before left there is gone, whenever it came; the request's own word stays through its pieces."""
    g = _guard()
    g.rows(_rows(4, (1, NAN)), _pass(["old"], [3]))
    g.rows(_rows(6), _pass(["new"], [3], [6], [640]))
    assert _said(g) == [] and g.first["new"] == 640
    g.rows(_rows(6, (5, NAN)), _pass(["new"], [3], [6], [646]))
    g.rows(_rows(6), _pass(["new"], [3], [6], [652]))
    assert _said(g) == [3] and g.first["new"] == 640, "the next piece of the same prompt wiped it"
    g.rows(_rows(6), _pass(["other"], [3], [6], [64]))
    g.rows(_rows(6, (2, NAN)), _pass(["x"], [4], [6]))
    g.rows(_rows(6), _pass(["new"], [4], [6], [128]))                               # it was sent back to the queue and got another slot
    assert _said(g) == [] and g.first["new"] == 128
    g.rows(_rows(6), _pass(["new"], [3], [6], [652]))
    assert g.first["new"] == 128, "what it computed itself begins where it first began"


def test_a_request_that_gets_another_slot_takes_its_word_along():
    """Between two rounds, when the slots move together (formhp_seat_compact): it goes on in slot 3, where an ended request left its NaN."""
    g = _guard()
    g.rows(_rows(6, (1, NAN)), _pass(["gone"], [3], [6]))
    g.rows(_rows(12), _pass(["a", "b"], [7, 1], [6, 6]))
    AG.moved(7, 3)
    assert _said(g) == [] and not bool(torch.isnan(g.flags).any()) and g.owner == {3: "a", 1: "b"}
    g.rows(_rows(8, (2, NAN)), _pass(["a", "b"], [3, 1]))
    AG.moved(3, 5)
    assert _said(g) == [3, 5] and bool(torch.isnan(g.flags[5])) and g.owner == {5: "a", 1: "b"}, "its own word stays behind"
    AG._GUARD = None
    AG.moved(5, 6)                                                                  # (a server without the guard)


def test_the_round_is_recorded_with_the_sum_and_copies_nothing(monkeypatch):
    """The copies of a recorded round are the launcher's; a server that starts with 0 records none of it."""
    g = _guard()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    g.rows(_rows(4, (1, NAN)), _pass(["a"], [3]))
    assert _said(g) == [] and bool(torch.isnan(g.flags[3])), "the host's copy is not this call's"
    assert [d for h, d in g.stats.more if h is g.h_flags][0] is g.flags and g.sizes == {1}
    monkeypatch.setenv(AG.ENV, "0")
    g = _guard()
    g.rows(_rows(4, (1, NAN)), _pass(["a"], [3]))
    assert not g.recorded and not bool(torch.isnan(g.flags).any()) and not g.sizes


# -- the way of a result ----------------------------------------------------------------------------------------------------------------------
class Sched:
    """What the end of a request and the purge ask of the scheduler."""

    def __init__(self, w):
        self.tree_cache, self.w = w.cache, w
        self.running_batch, self.last_batch, self.chunked_req, self.waiting_queue = types.SimpleNamespace(reqs=[]), None, None, []
        self.aborts, self.pending = [], None

    def abort_request(self, recv):
        self.aborts.append(recv)
        if self.chunked_req is not None and self.chunked_req.rid.startswith(recv.rid):
            self.pending = (self.chunked_req, recv.finished_reason)
        for r in self.running_batch.reqs:
            if not r.finished() and r.rid.startswith(recv.rid):
                r.to_finish = FINISH_ABORT()


class World(OF.World):
    def __init__(self, monkeypatch):
        super().__init__(monkeypatch)
        self.g = _guard()
        self.s = self.proc.metrics_reporter.scheduler = Sched(self)

    def ask(self, *a, **k):
        r = super().ask(*a, **k)
        self.s.running_batch.reqs.append(r)
        return r

    def compute(self, r, bad=(), first=False):
        """The pass or round behind ``r``'s next result: its rows go through the guard as the model's forward hands them over."""
        b = _pass([r.rid], [r.req_pool_idx], [8] if first else None, [len(r.prefix_indices)])
        self.g.rows(_rows(8 if first else 4, *bad), b)

    def tick(self):
        """Between two rounds."""
        self.s.running_batch.reqs = [r for r in self.s.running_batch.reqs if not r.finished()]
        if P.pending():
            P.scheduler_tick(self.s)


PROMPT = OF.PROMPT


def _reached(w, rid, prompt):
    """Where a question with this text would resume."""
    q = OF.World.ask(w, rid, prompt)
    n = len(q.prefix_indices)
    w.cache.dec_lock_ref(q.last_node)
    q.prefix_indices, q.cache_protected_len = q.prefix_indices[:0], 0
    w.pool.free_mamba_cache(q)
    w.pool.free(q)
    return n


def _ended(r):
    return r.finished() and isinstance(r.finished_reason, FINISH_ABORT) and int(r.finished_reason.status_code) == 503 and "FORMHP-WRONG-READ" in r.finished_reason.message and "ask again" in r.finished_reason.message


def test_a_round_with_a_number_that_is_none_ends_its_request_and_leaves_nothing(monkeypatch, caplog):
    w = World(monkeypatch)
    r = w.ask("a", PROMPT)
    w.compute(r, first=True)
    w.prefill(r, 9000, 37)
    w.compute(r)
    w.round(r, [9001, 9002, 9003], 42)
    assert not r.finished() and not w.s.aborts and w.g.hits == 0
    w.compute(r, bad=[(2, NAN)])
    with caplog.at_level(logging.ERROR):
        w.round(r, [1, 2, 3], 45)
    assert _ended(r) and w.sent[-1].done == [True] and w.sent[-1].ids == [[]], "tokens of that round were handed over"
    assert [t for s in w.sent for t in s.ids[0]] == [9000, 9001, 9002, 9003]
    assert NR.kv_l3_blocked(), "a page of his could still go to the disk"
    w.tick()
    assert _reached(w, "q", PROMPT + [9000, 9001, 9002, 9003, 1, 2, 3, 4]) == 0, "it is found again in the tree"
    said = [x.getMessage() for x in caplog.records if x.getMessage().startswith("FORMHP-WRONG-READ")]
    assert "NOT FINITE" in said[0] and "a (slot" in said[0] and "ended with an error: a from position 0" in said[1] and "The server goes on" in said[1]
    assert not NR.kv_l3_blocked() and w.g.hits == 1 and w.all_back(), "the disk stands while his nodes are there, and no longer"


def test_a_prompts_pass_with_one_ends_before_the_first_token(monkeypatch):
    w = World(monkeypatch)
    r = w.ask("a", PROMPT)
    w.compute(r, bad=[(0, INF)], first=True)
    w.prefill(r, 9000, 37)
    assert _ended(r) and [t for s in w.sent for t in s.ids[0]] == [] and w.sent[-1].done == [True]
    w.tick()
    assert _reached(w, "q", PROMPT + [9000]) == 0 and w.all_back()


def test_a_piece_of_a_prompt_with_one_goes_the_schedulers_way_for_pieces(monkeypatch):
    w = World(monkeypatch)
    r = w.ask("a", PROMPT)
    r.inflight_middle_chunks, w.s.chunked_req = 1, r
    w.compute(r, bad=[(3, NAN)], first=True)
    w.prefill(r, 9000, 37)
    assert w.s.pending[0] is r and int(w.s.pending[1]["status_code"]) == 503 and r.skip_radix_cache_insert and not r.finished() and len(r.output_ids) == 0


def test_of_two_in_a_round_the_one_with_the_broken_number_ends(monkeypatch):
    w = World(monkeypatch)
    a, b = w.ask("a", PROMPT), w.ask("b", list(range(900, 930)))
    for r, t in ((a, 9000), (b, 9500)):
        w.compute(r, first=True)
        w.prefill(r, t, len(r.origin_input_ids) - 3)
    w.g.rows(_rows(8, (5, NAN)), _pass(["a", "b"], [a.req_pool_idx, b.req_pool_idx]))
    assert w.g.look(w.proc, types.SimpleNamespace(reqs=[a, b])) == 1
    assert [x.rid for x in w.s.aborts] == ["b"] and isinstance(b.to_finish, FINISH_ABORT) and a.to_finish is None


def test_what_it_read_from_the_cache_stays_the_first_time_and_goes_the_second(monkeypatch):
    """The follow-up resumes at 46. Its own rows are gone behind the hit, the conversation before is not. The same again within the hour: what it resumes from may be the reason."""
    w = World(monkeypatch)
    r = w.ask("a", PROMPT)
    w.compute(r, first=True)
    w.answer(r, 9000, [[9001, 9002, 9003], [9004, 9005, 9006, 9007]], tracks=(37, 42, 46))
    w.tick()
    said = PROMPT + [9000 + i for i in range(8)]
    more = said + [5, 6, 7, 8, 9, 10]
    assert _reached(w, "p", more) == 46
    for rid, left in (("b", 46), ("c", 0)):
        q = w.ask(rid, more)
        assert len(q.prefix_indices) == 46
        w.compute(q, first=True)
        w.prefill(q, 9100, 50)
        assert not q.finished(), "ended for the word of another slot"
        w.compute(q, bad=[(1, NAN)])
        w.round(q, [9101, 9102], 53)
        assert _ended(q)
        w.tick()
        assert _reached(w, "p" + rid, more + [9100, 9101]) == left, rid
        assert NR.kv_l3_blocked() == (left == 0), "the disk closes for good with the second one"
    assert w.all_back()


def test_an_expert_that_was_not_there_ends_everybody_on_the_card(monkeypatch, caplog):
    """The kernels' count names a layer and no request. Whatever lends rows is told: the 5090's lend and the partner cards'."""
    w, told = World(monkeypatch), []
    for name in AG.LENDS:
        lend = types.SimpleNamespace(guard=None, stop=lambda why, name=name: told.append((name.rsplit(".", 1)[1], why)))
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(installed=lambda lend=lend: lend))
    a, b = w.ask("a", PROMPT), w.ask("b", list(range(900, 930)))
    waits = types.SimpleNamespace(rid="w", req_pool_idx=None, finished=lambda: False, output_ids=[], origin_input_ids=[7, 8], to_finish=None, finished_len=None, skip_radix_cache_insert=False)
    w.s.waiting_queue.append(waits)
    for r, t in ((a, 9000), (b, 9500)):
        w.compute(r, first=True)
        w.prefill(r, t, len(r.origin_input_ids) - 3)
    m, stats = w.g.keep
    m.host_slot_rows[1] = 4
    slots, _w = RGT.wp.readguard_slots(m, 1, torch.tensor([[1, 9, 5]], dtype=torch.int32), torch.ones(1, 3))
    assert slots.tolist() == [[1, -1, -1]]
    stats.snapshot_async()
    with caplog.at_level(logging.ERROR):
        w.round(a, [9001, 9002], 40)
    assert _ended(a) and w.sent[-1].ids == [[]] and [x.rid for x in w.s.aborts] == ["a", "b"] and isinstance(b.to_finish, FINISH_ABORT) and int(b.to_finish.status_code) == 503
    assert "REFUSED: the kernels left out 2 lookup(s)" in caplog.text and "layer 1: 2" in caplog.text and "the lent rows go back and stay empty. The server goes on" in caplog.text
    assert told == [("formhp_lend_rows", "FORMHP-WRONG-READ #1"), ("formhp_partner_lend", "FORMHP-WRONG-READ #1")]
    w.round(b, [9501], 30)
    assert _ended(b) and w.sent[-1].ids == [[]] and len(w.s.aborts) == 2 and w.g.hits == 1, "one hit is one hit"
    w.tick()
    assert _reached(w, "q", PROMPT + [9000, 9001]) == 0 and _reached(w, "q2", list(range(900, 930)) + [9500]) == 0 and w.all_back()


def test_nobody_answers_for_the_one_who_had_the_slot_before(monkeypatch):
    """The round launched ahead of a request's end comes out broken after it has ended; its slot has a new owner by then, whose first pass was launched, too."""
    w = World(monkeypatch)
    r = w.ask("a", PROMPT, new=1)
    w.compute(r, first=True)
    slot = r.req_pool_idx
    w.prefill(r, 9000, 37)
    assert r.finished() and r.req_pool_idx is None
    w.g.rows(_rows(4, (0, NAN)), _pass(["a"], [slot]))                              # (launched ahead)
    q = w.ask("b", list(range(900, 930)))
    q.req_pool_idx, other = slot, q.req_pool_idx
    assert _said(w.g) == [slot] and w.g.look(w.proc, types.SimpleNamespace(reqs=[r])) == 0
    w.compute(q, first=True)
    q.req_pool_idx = other
    assert _said(w.g) == [] and w.g.look(w.proc, types.SimpleNamespace(reqs=[r, q])) == 0 and not w.s.aborts


def test_a_look_without_a_finding_changes_nothing_and_a_hit_is_said_once(monkeypatch):
    w = World(monkeypatch)
    r = w.ask("a", PROMPT)
    w.compute(r, first=True)
    b = types.SimpleNamespace(reqs=[r])
    for _ in range(200):
        assert w.g.look(w.proc, b) == 0
    assert w.g.n == 200 and w.g.ns > 0 and not P._ST["suspect"] and not P.pending() and not NR.kv_l3_blocked()
    w.compute(r, bad=[(0, NAN)])
    assert w.g.look(w.proc, b) == 1 and w.g.look(w.proc, b) == 0 and w.g.hits == 1 and len(w.s.aborts) == 1


def test_the_switch_file_turns_it_off_and_on(monkeypatch, caplog):
    w = World(monkeypatch)
    r = w.ask("a", PROMPT)
    b = types.SimpleNamespace(reqs=[r])
    w.compute(r, first=True)
    monkeypatch.setenv(AG.ENV, "0")
    with caplog.at_level(logging.INFO):
        for _ in range(65):
            w.g.look(w.proc, b)
        m, stats = w.g.keep
        m.readguard_hits[2] += 5
        stats.snapshot_async()
        assert w.g.look(w.proc, b) == 0 and not w.g.open and "off from now on" in caplog.text
        x = torch.tensor([[NAN, 1.0]])
        AG.clean(x)
        assert bool(torch.isnan(x).any())
        monkeypatch.setenv(AG.ENV, "1")
        for _ in range(65):
            assert w.g.look(w.proc, b) == 0, "what came while nobody looked is held against nobody"
    assert w.g.open and "ON from now on" in caplog.text and "recorded without the sum" not in caplog.text
    m.readguard_hits[2] += 1
    stats.snapshot_async()
    assert w.g.look(w.proc, b) == 1
    from flliper.srt.formhp_pf2b_switches import NAMES

    assert AG.ENV in NAMES


def test_a_start_with_zero_says_so_and_later_what_it_cannot_see(monkeypatch, caplog):
    monkeypatch.setenv(AG.ENV, "0")
    with caplog.at_level(logging.INFO):
        g = _guard()
        assert AG.current() is g and "FORMHP-WRONG-READ off (FLLIPER_FORMHP_ANSWER_GUARD=0)" in caplog.text
        monkeypatch.setenv(AG.ENV, "1")
        assert g.look(None, types.SimpleNamespace(reqs=[])) == 0
    assert "recorded without the sum" in caplog.text


def test_a_token_of_an_ended_request_enters_no_grammar(monkeypatch):
    """The automaton would refuse it, and "Aborted" would take the place of the reason."""
    w = World(monkeypatch)
    r = w.ask("a", PROMPT)
    r.grammar = types.SimpleNamespace(accept_token=lambda t: (_ for _ in ()).throw(ValueError("not in the grammar")), is_terminated=lambda: False)
    assert w.proc._accept_grammar_tokens(r, [5]) == [] and r.to_finish.message == "Aborted"
    r.to_finish = None
    w.compute(r, bad=[(0, NAN)], first=True)
    assert w.g.look(w.proc, types.SimpleNamespace(reqs=[r])) == 1 and w.proc._accept_grammar_tokens(r, [5, 6]) == [5, 6] and "WRONG-READ" in r.to_finish.message


def test_the_barrier_that_feeds_the_automaton_ahead_looks_first(monkeypatch):
    """A queued result's tokens go through the grammar beside the next round (advance_grammar_fsm), ahead of its processing."""
    from flliper.srt import formhp_round_accept, formhp_table_gate

    monkeypatch.setattr(formhp_round_accept, "accept", lambda result: None)
    monkeypatch.setattr(formhp_table_gate, "accept", lambda result: None)
    for bad, fed in (((), [7, 8]), ([(0, NAN)], [])):
        w, took = World(monkeypatch), []
        r = w.ask("a", PROMPT)
        r.grammar = types.SimpleNamespace(accept_token=took.append, is_terminated=lambda: False)
        w.compute(r, first=True)
        w.compute(r, bad=bad)
        b = types.SimpleNamespace(reqs=[r], has_grammar=True, forward_mode=ForwardMode.DECODE)
        res = types.SimpleNamespace(grammar_retained_tokens=None, copy_done=None, accept_lens=torch.tensor([2]), speculative_num_draft_tokens=4, next_token_ids=torch.tensor([7, 8, 9, 9]))
        w.proc.advance_grammar_fsm(res, b)
        assert took == fed and bool(r.to_finish) == bool(bad)


def test_the_draw_of_a_first_token_survives_a_row_without_numbers(monkeypatch):
    from flliper.srt.layers.sampler import Sampler

    _guard_ = _guard()
    x = torch.randn(3, 50)
    x[1], x[2, 4] = NAN, INF
    whole = x[0].clone()
    y = Sampler._preprocess_logits(types.SimpleNamespace(), x, types.SimpleNamespace(has_custom_logit_processor=False))
    assert bool(torch.isfinite(y).all()) and torch.equal(y[0], whole) and torch.multinomial(torch.softmax(y / 0.7, -1), 1).tolist()[2] == [4]
    del _guard_


# -- the lend ---------------------------------------------------------------------------------------------------------------------------------
def test_behind_a_hit_the_lend_goes_back_stays_off_and_the_expert_comes_home(card, monkeypatch, caplog):  # noqa: F811
    """An expert the table has in a row without memory, one in a row whose scales are broken: both go onto the RAM rows that hold their bytes; a third, who has none there, is named."""
    c = card
    monkeypatch.setattr(LR, "held", lambda now=None: False)
    monkeypatch.setattr(LR, "driver_free_mib", lambda: 0.0)
    c.lend.grow(5)
    RGT._put(c, 0, 20, 12)
    RGT._put(c, 1, 21, 9)
    scales = {0: torch.ones(16, 4), 1: torch.ones(14, 4)}
    scales[1][3, 2] = NAN
    scales[1][9] = NAN                                                               # (a row without memory has none to look at)
    c.lend.guard.modules = [(l, torch.nn.ParameterDict({"w13_suh": torch.nn.Parameter(x, requires_grad=False)})) for l, x in scales.items()]
    c.arena.set_rows(10)
    flips = []

    def flip(moves):
        flips.append(list(moves))
        for l, e, _st, _sa, dt, da in moves:
            RGT._put(c, l, e, 0, tier=dt)
        return True

    c.drv._bufswap, c.drv.bufswap_flip = types.SimpleNamespace(_demote_target=lambda l, e, t: None if e == 21 else 100 + e), flip
    w = World(monkeypatch)
    r = w.ask("a", PROMPT)
    w.compute(r, first=True)
    m, stats = w.g.keep
    m.readguard_hits[0] += 3
    stats.snapshot_async()
    with caplog.at_level(logging.ERROR):
        w.round(r, [1], 30) if len(r.output_ids) else w.prefill(r, 9000, 37)
        assert _ended(r) and c.lend.stopped and c.lend.disabled and c.lend.broken == [(1, 3, 3)] and "layer 0 expert 20 row 12 (of 10; " in caplog.text
        c.drv.job = types.SimpleNamespace(id=1, moves=[])
        LR.tick(c.drv, prefill_waits=False)
        assert flips == []                                                           # the driver is busy: asked again
        c.drv.job = None
        for _ in range(3):
            LR.tick(c.drv, prefill_waits=False)
    assert flips == [[(0, 20, 0, 12, 3, 120), (1, 3, 0, 3, 3, 103)]] and [x[:2] for x in c.lend.guard.still_named()] == [(1, 21)] * 2 and c.lend.guard.stats["home"] == 2
    assert caplog.text.count("layer 1 expert 21 is named in 5090 row 9") == 1 and "FORMHP-LEND-ROWS OFF until the next start" in caplog.text
    assert c.lend.grow(5) == 0 and c.arena.rows_on == 10, "rows came back behind a hit"


def test_the_next_prompt_waits_until_the_expert_is_home(card, monkeypatch):  # noqa: F811
    """Between the hit and the next tick a prompt may launch: it asks for the same expert. The exchange is busy at first, and it takes the switch over at a look of its own."""
    c, looks, flips = card, [], []
    monkeypatch.setattr(LR, "held", lambda now=None: False)
    monkeypatch.setattr(LR, "driver_free_mib", lambda: None)
    c.lend.grow(4)
    c.lend.pass_post_mib = 1e6
    assert c.lend.keep_levels(10.0) == c.lend.levels_lendable() >= 4                 # (there is room for them beside this prompt)
    RGT._put(c, 0, 20, 13)                                                           # a lent row that stands, the scales broken
    scales = {0: torch.ones(16, 4), 1: torch.ones(14, 4)}
    scales[0][13] = scales[1][3] = NAN                                               # (the second has no row in the RAM: he is named once, and nobody waits for him)
    c.lend.guard.modules = [(l, torch.nn.ParameterDict({"w13_suh": torch.nn.Parameter(x, requires_grad=False)})) for l, x in scales.items()]
    c.drv._bufswap = types.SimpleNamespace(_demote_target=lambda l, e, t: None if (l, e) == (1, 3) else 100 + e)
    c.drv.bufswap_flip = lambda moves: flips.append(list(moves)) or setattr(c.drv, "job", types.SimpleNamespace(id=7, moves=[])) or True

    def poll():
        looks.append(len(flips))
        if len(looks) == 3:
            c.drv.job = None                                                         # the job before it is through
        if len(looks) == 6:                                                          # the switch is taken over
            for l, e, _st, _sa, dt, da in flips[0]:
                RGT._put(c, l, e, 0, tier=dt)
            c.drv.job = None

    c.lend.stop("FORMHP-WRONG-READ #1")
    assert c.lend.broken == [(0, 13, 20), (1, 3, 3)] and c.lend.guard.owed(c.lend.broken) == {(0, 20): 13, (1, 3): 3}
    c.drv.job = types.SimpleNamespace(id=6, moves=[])
    LR.before_prefill(c.drv, wait_s=5.0, poll=poll, need_mib=10.0)
    assert flips == [[(0, 20, 0, 13, 3, 120)]] and len(looks) >= 6 and c.lend.guard.owed(c.lend.broken) == {}, "the prompt ran while the table still named the broken row"
    assert c.lend.lent_levels() == 0, "a level of a lend that was stopped stayed under the prompt"
    n = len(looks)
    LR.before_prefill(c.drv, wait_s=5.0, poll=poll, need_mib=10.0)
    assert len(looks) == n, "nobody is on the way any more, and the prompt waited"


def test_the_levels_that_stand_go_back_behind_a_hit(card, monkeypatch):  # noqa: F811
    c = card
    monkeypatch.setattr(LR, "held", lambda now=None: False)
    c.lend.grow(4)
    assert c.lend.lent_levels() == 4
    c.lend.stop("FORMHP-WRONG-READ #1")
    for _ in range(3):
        LR.tick(c.drv, prefill_waits=False)
    assert c.lend.lent_levels() == 0 and c.now() == [10, 8]


# -- every start shows it ---------------------------------------------------------------------------------------------------------------------
def _serve(w, copies=lambda k: True, round_=lambda k: None, seen=None):
    """The boot's side of the wire: a prompt's pass, then recorded rounds of two tokens to the answer's end. What stands on the card comes to the host with the copies behind a round and in no other way."""
    def ask(js, seconds):
        r = w.ask(js["rid"], PROMPT, new=60)
        w.compute(r, first=True)
        w.prefill(r, 9000, 37)
        k = 0
        while not r.finished():
            k += 1
            round_(k)
            if copies(k):
                w.g.keep[1].snapshot_async()
            w.round(r, [9000 + 2 * k, 9001 + 2 * k], 40 + 2 * k)
        w.tick()
        if seen is not None:
            seen.append((js["rid"], k))
        return (503, {}, r.finished_reason.message) if isinstance(r.finished_reason, FINISH_ABORT) else (200, {"text": "1, 2, 3"}, "")

    return ask


def test_every_start_shows_that_the_words_come_to_the_host(monkeypatch, caplog):
    w, seen, told = World(monkeypatch), [], []
    monkeypatch.setitem(sys.modules, AG.LENDS[0], types.SimpleNamespace(installed=lambda: types.SimpleNamespace(guard=None, stop=told.append)))
    with caplog.at_level(logging.INFO):
        assert AG.prove(_serve(w, seen=seen)) is True
    assert [(rid.rsplit("-", 1)[0] + "-", k) for rid, k in seen] == [(AG.NUMBER, 3), (AG.EXPERT, 3)]       # made up at the third look (the prompt's and two rounds'), there with the next round
    assert w.g.hits == 0 and not NR.kv_l3_blocked() and not told and not P.pending() and w.g.last_hit is None, "the boot's own proof was taken for a finding"
    said = [x.getMessage() for x in caplog.records if x.getMessage().startswith(AG.MARK)]
    assert len(said) == 3 and all(x.startswith("FORMHP-WRONG-READ ON") for x in said) and "1 look(s) later" in said[0] and said[2].startswith("FORMHP-WRONG-READ ON, shown at this start in ")
    n = _serve(w, seen=seen)({"rid": "somebody"}, 1.0)
    assert n[0] == 200 and not w.g.proof, "a sound answer behind the proof"
    assert _serve(w, seen=seen)({"rid": AG.EXPERT + "2"}, 1.0)[0] == 200 and _serve(w, seen=seen)({"rid": AG.NUMBER + "2"}, 1.0)[0] == 200, "a rid from outside made up a fault"
    assert w.all_back()


def test_a_count_that_stays_on_the_card_is_named_at_the_start(monkeypatch, caplog):
    """The reader's guard counted like that for two months."""
    w = World(monkeypatch)
    with caplog.at_level(logging.INFO):
        assert AG.prove(_serve(w, copies=lambda k: False)) is False
    line = next(x for x in caplog.records if "BLIND" in x.getMessage())
    assert line.levelno == logging.ERROR and "a number that is none, made up" not in line.getMessage() and "a number that is none: HTTP 200 '1, 2, 3'" in line.getMessage() and "an expert that was not there: HTTP 200" in line.getMessage()
    assert AG.prove(lambda js, seconds: (503, {}, "the server is busy")) is False, "another refusal was taken for the guard's"
    monkeypatch.setenv(AG.ENV, "0")
    assert AG.prove(lambda *a: 1 / 0) is None


def test_a_word_that_was_lost_is_written_again_and_a_count_that_comes_late_is_no_finding(monkeypatch):
    """A round's own addition may read the word before the made-up one lands and write it back behind it. The copies of a stalled card come all at once."""
    w, seen = World(monkeypatch), []
    ask = _serve(w, round_=lambda k: w.g.flags.zero_() if k == 3 else None, seen=seen)
    assert ask({"rid": AG.NUMBER + "1"}, 1.0)[0] == 503 and seen == [(AG.NUMBER + "1", 11)]
    ask = _serve(w, copies=lambda k: k > 14, seen=seen)
    assert ask({"rid": AG.EXPERT + "1"}, 1.0)[0] == 503 and seen[-1] == (AG.EXPERT + "1", 15) and w.g.made == 0 and w.g.hits == 0 and not NR.kv_l3_blocked()
    m = w.g.keep[0]
    m.readguard_hits[0] += 1                                                         # from now on one is one
    assert _serve(w)({"rid": "formhp-cxxwarm-other-1"}, 1.0)[0] == 503 and w.g.hits == 1


def test_where_the_proof_stands_in_the_boot(monkeypatch):
    import inspect

    from flliper.srt import formhp_cxxwarm as cw
    from flliper.srt.entrypoints import http_server as hs

    assert cw.is_warm_rid(AG.NUMBER + "1") and cw.is_warm_rid(AG.EXPERT + "1") and AG.PROOF.startswith(AG.OF_THE_BOOT)          # the hold lets them through
    src = inspect.getsource(hs._wait_and_warmup)
    assert src.index("_formhp_cxxwarm_standalone(server_args)") < src.index(" and _formhp_answer_proof(server_args)") < src.index("boot_hold_end(")
    args, sent = types.SimpleNamespace(api_key="k", url=lambda: "http://x", ssl_verify=lambda: True), []
    monkeypatch.setattr(cw, "enabled", lambda: True), monkeypatch.setattr(cw, "drafter_kind", lambda a: "mtp"), monkeypatch.setattr(cw, "warming", lambda: True)
    monkeypatch.setattr(hs.requests, "post", lambda url, json, headers, timeout, verify: sent.append((url, headers["Authorization"], json["rid"])) or types.SimpleNamespace(status_code=503, text=f"{AG.MARK}: x", json=lambda: 1 / 0))
    monkeypatch.setattr(hs, "get_exception_traceback", lambda: "")
    assert hs._formhp_answer_proof(args) is True and len(sent) == 1                  # (it could not be run to its end: the boot goes on)
    monkeypatch.setattr(hs.requests, "post", lambda url, json, headers, timeout, verify: sent.append((url, headers["Authorization"], json["rid"])) or types.SimpleNamespace(status_code=503, text=f"{AG.MARK}: x", json=dict))
    assert hs._formhp_answer_proof(args) is True and len(sent) == 3 and {x[:2] for x in sent} == {("http://x/generate", "Bearer k")} and sent[1][2].startswith(AG.NUMBER) and sent[2][2].startswith(AG.EXPERT)
    monkeypatch.setattr(cw, "warming", lambda: False)                                # no hold: somebody may be in
    assert hs._formhp_answer_proof(args) is True and len(sent) == 3


# -- the whole way, with the model ------------------------------------------------------------------------------------------------------------
def test_the_models_batch_names_its_slots_on_the_host_and_is_still_cut_in_two(monkeypatch):
    """Without them no slot's word is wiped for its next owner. (A field the cut of a pass does not know takes the whole pass off the two ranges.)"""
    import test_v100_wavefront_fields_1222 as F

    b = F._operating_batch(monkeypatch)
    assert b.req_pool_indices_cpu.tolist() == b.req_pool_indices.tolist() == [3] and F.pfo.batch_refusal(b) is None


def test_the_models_own_forward_hands_every_row_over(monkeypatch):
    """A small Mistral Large 5 on the server's own classes (worker, runner, batch, logits): one broken number of one expert's answer, in the middle of the prompt."""
    import test_ml5_conversation_1224 as C

    monkeypatch.setattr(C.formhp_detach, "_HOST_DETACHED", True)
    monkeypatch.setattr(C.SR, "_RUN", {"launched": False, "off": None})
    monkeypatch.setattr(C.SR, "COST", types.SimpleNamespace(of=lambda way: 0.0, known=lambda way: True, pass_is_quicker=lambda way, rows, fits: False, note=lambda *a: None, least=lambda *a: None))
    monkeypatch.setenv(C.SR.WAY_ENV, "wide")
    box = {"row": None}

    def routed(self, latent, ids, w, **k):
        y = latent * w.sum(-1, keepdim=True).to(latent.dtype)
        if box["row"] is not None:
            y = y.clone()
            y[box["row"], 3] = NAN
        return y

    monkeypatch.setattr(C.W.M.LatentShortcutMoE, "routed_formb", routed)
    e = C.W.build(C.CTX, extra=True, pattern="M-*EME", latent=64, seats=8)
    t = C.Talk(e, monkeypatch, types.SimpleNamespace(max_rows=32, capture_mark=lambda s: None, before_replay=lambda: None, after_replay=lambda: None))
    g = _guard()
    s = t.proc.metrics_reporter.scheduler = Sched(t)
    text = [(7 * k + 3) % 97 for k in range(C.CTX)]
    a = t.ask("a", text[:70], new=8)
    s.running_batch.reqs.append(a)
    begun, begin = [], g.begin
    monkeypatch.setattr(g, "begin", lambda rids, slots, on_card, pre: (begun.append((list(rids), None if slots is None else slots.tolist())), begin(rids, slots, on_card, pre)))
    t.prompt(a)
    assert g.n >= 1 and g.hits == 0 and not a.finished() and g.first["a"] == 0 and len(a.output_ids) == 1, "a sound prompt was held up"
    assert begun == [(["a"], [a.req_pool_idx])] * 2, "the scheduler's batch and the model's both name the slot, so either is enough"
    said = text[:70] + t.answer(a, (3, 4))                                        # (rounds: nothing of them is computed here)
    assert a.finished() and g.hits == 0
    s.running_batch.reqs.remove(a)
    c = t.ask("c", said + text[70:115], new=8)
    g.flags[c.req_pool_idx] = NAN                                                 # what a round launched ahead left in this slot
    s.running_batch.reqs.append(c)
    _cached, _new, launched = t.prompt(c)
    assert launched and g.hits == 0 and not c.finished() and g.first["c"] == 64, "a short rest, read in recorded rounds, was held for its slot's last owner"
    box["row"] = 11
    b = t.ask("b", [(5 * k + 1) % 89 for k in range(60)], new=8)
    s.running_batch.reqs.append(b)
    n = len(t.sent)
    t.prompt(b)
    assert g.hits == 1 and _ended(b) and not c.finished() and c.to_finish is None and [x for y in t.sent[n:] for x in y.ids[0]] == []
