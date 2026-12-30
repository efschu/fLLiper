# SPDX-License-Identifier: Apache-2.0
"""v100-1226 FORMHP-WRONG-SUM: an answer in which an expert counted twice or not at all ends with an error, and nothing of it is found again.

Real: both tallies (their kernel's own source, the thread that adds up, the server's window behind the pass), the book of who is in which round, the prefix tree, the requests, both result functions, the way requests are
ended and their nodes taken out, the list of what was written to the disk. Of the scheduler there is what those ask of it. CPU only."""
from __future__ import annotations

import hashlib
import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "formhp"), os.path.join(os.path.dirname(HERE), "models")]

import pytest  # noqa: E402
import torch  # noqa: E402

import formhp_wp11_kit as kit  # noqa: E402
import test_v100_pass_tally_1225 as PT  # noqa: E402
import test_v100_round_tally_1225 as RT  # noqa: E402
import test_formhp_l3d_and_the_rebuild_1224 as L3T  # noqa: E402
from test_v100_answer_guard_1225 import PROMPT, World, _fresh, _reached  # noqa: E402, F401
from test_formhp_l3d_1221 import _no_tier_left_behind  # noqa: E402, F401
from test_v100_pass_tally_1225 import counted, rig  # noqa: E402, F401
from test_v100_round_tally_1225 import _env, lib  # noqa: E402, F401
from flliper.srt import formhp_answer_guard as AG  # noqa: E402
from flliper.srt import formhp_pool_rebuild as RB  # noqa: E402
from flliper.srt import formhp_table_gate as TG  # noqa: E402
from flliper.srt import formhp_wrong_sum as WS  # noqa: E402
from flliper.srt.layers.moe import formhp_nan_purge as P  # noqa: E402
from flliper.srt.layers.moe import formhp_nan_response as NR  # noqa: E402
from flliper.srt.managers.schedule_batch import FINISH_ABORT  # noqa: E402
from flliper.srt.model_executor.forward_batch_info import ForwardMode  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

OTHER = list(range(900, 930))


@pytest.fixture(autouse=True)
def _book(monkeypatch):
    """The host's count of the rounds is the test's; the guard that looks for refused lookups is off, as it is for the model whose wrong sums started this."""
    monkeypatch.delenv(WS.ENV, raising=False)
    monkeypatch.setenv(AG.ENV, "0")
    WS.reset_for_tests()
    RB.reset_for_tests()
    count = [100]
    TG.install(types.SimpleNamespace(), lambda: count[0])
    yield count
    TG.reset_for_tests()
    WS.reset_for_tests()
    RB.reset_for_tests()
    P._reset_for_tests()


def _launch(*reqs, lens=None):
    WS.launching(types.SimpleNamespace(forward_mode=ForwardMode.DECODE if lens is None else ForwardMode.EXTEND, reqs=list(reqs), extend_lens=lens, prefix_lens=[len(r.prefix_indices) for r in reqs]))


def _prompt(w, count, rid, text, token):
    """A request behind its prompt's pass, which was one round."""
    r = w.ask(rid, text)
    _launch(r, lens=[len(text) - len(r.prefix_indices)])
    w.prefill(r, token, len(text) - 3)
    count[0] += 1
    return r


def _ended(r, status=503):
    return r.finished() and isinstance(r.finished_reason, FINISH_ABORT) and int(r.finished_reason.status_code) == status and WS.MARK in r.finished_reason.message and "ask again" in r.finished_reason.message


def _spoiled(cards, row, layer=1):
    """A table of the 5090 that leaves out the row's lookup."""
    j = int(torch.nonzero(cards.slots["own"][layer, row] >= 0)[0])
    cards.slots["own"][layer, row, j] = -1


# -- each tally, with a sum that is wrong on purpose ------------------------------------------------------------------------------------------
def test_a_wrong_round_ends_the_answer_and_leaves_nothing(monkeypatch, lib, _book, caplog):  # noqa: F811
    w, cards = World(monkeypatch), RT.Cards(lib, rows=4)
    cards.look()
    r = _prompt(w, _book, "a", PROMPT, 9000)
    n = _book[0]
    WS.run_round(n, types.SimpleNamespace(reqs=[r]), 4)
    cards.round(n)
    assert cards.look() == (1, 0, 0) and not WS.pending()
    WS.run_round(n, types.SimpleNamespace(reqs=[r]), 4)
    w.round(r, [9001, 9002, 9003], 42)
    _spoiled(cards, 2)
    cards.round(n + 1)
    WS.run_round(n + 1, types.SimpleNamespace(reqs=[r]), 4)
    w.round(r, [9004], 43)                                                          # the round's own tokens are out: the sum is known behind it
    assert cards.look() == (1, 1, 0) and WS.pending() and not r.finished()
    WS.run_round(n + 2, types.SimpleNamespace(reqs=[r]), 4)
    with caplog.at_level(logging.ERROR):
        w.round(r, [9005, 9006], 45)
    assert _ended(r) and "FORMHP-ROUND-TALLY" in r.finished_reason.message and w.sent[-1].done == [True] and w.sent[-1].ids == [[]], "tokens behind the finding were handed over"
    assert AG.ended(r) and not AG.ended(types.SimpleNamespace(rid="somebody")), "its grammar would refuse the tokens and take the reason's place"
    assert [t for s in w.sent for t in s.ids[0]] == [9000, 9001, 9002, 9003, 9004]
    assert NR.kv_l3_blocked(), "a page of his could still go to the disk"
    w.tick()
    assert _reached(w, "q", PROMPT + [9000, 9001, 9002, 9003, 9004, 9005]) == 0, "it is found again in the tree"
    assert not NR.kv_l3_blocked() and w.all_back()
    said = RT.said(caplog, WS.MARK)
    assert f"round {n + 1} of 4 rows (FORMHP-ROUND-TALLY): 1 of 1 request(s) in it end with an error: a from position 0" in said[0] and "The server goes on" in said[0]
    assert len(said) == 2 and "the disk: 0 file(s)" in said[1] and "takes pages again" in said[1]


@pytest.mark.parametrize("late", [False, True])
def test_a_wrong_pass_of_a_prompt_ends_the_answer(monkeypatch, rig, counted, _book, late):  # noqa: F811
    """The server's own window with two partners; one of them is handed a place that is none. ``late``: the prompt's first token is out before the sum is known."""
    w = World(monkeypatch)
    r = w.ask("a", PROMPT)
    _launch(r, lens=[PT.ROWS])                                                      # (the count of the launches, 100, is not the window's, 0: the pass has its page of the book with it)
    ids, _w = kit.make_route(rig.host.round_no, 2, PT.ROWS)
    where = rig.tmap.host_tables()[0][2].numpy()
    row, lookup = next((i, j) for i in range(8) for j in range(ids.shape[1]) if where[int(ids[i, j])] == PT.TIER_PEER1)
    rig.peers[1].experts = PT.faulty(rig.peers[1].experts, 2, row, lookup, -1)
    if late:
        w.prefill(r, 9000, 37)
        assert not r.finished() and w.sent[-1].ids == [[9000]]
    rig.forward(PT.ROWS, check=False)
    _book[0] += 1
    _launch(w.ask("b", OTHER))
    assert counted()[1] and WS.pending() and not r.finished()
    w.round(r, [9001, 9002], 40) if late else w.prefill(r, 9000, 37)
    assert _ended(r) and "FORMHP-PASS-TALLY" in r.finished_reason.message and [t for s in w.sent for t in s.ids[0]] == [9000] * late
    assert [x.rid for x in w.s.aborts] == ["a"]
    w.tick()
    assert _reached(w, "q", PROMPT + [9000, 9001]) == 0 and not NR.kv_l3_blocked()


# -- who it ends --------------------------------------------------------------------------------------------------------------------------------
def test_of_two_in_a_round_the_one_whose_row_is_wrong_ends(monkeypatch, lib, _book):  # noqa: F811
    w, cards = World(monkeypatch), RT.Cards(lib, rows=8)
    cards.look()
    a, b = _prompt(w, _book, "a", PROMPT, 9000), _prompt(w, _book, "b", OTHER, 9500)
    both = types.SimpleNamespace(reqs=[a, b])
    WS.run_round(_book[0], both, 4)
    _spoiled(cards, 6)
    cards.round(_book[0])
    cards.look()
    WS.run_round(_book[0], both, 4)
    assert WS.take(w.s) == 1 and [x.rid for x in w.s.aborts] == ["b"] and a.to_finish is None and not WS.ended("a") and WS.ended("b")


def test_every_wrong_round_counts_also_those_the_log_leaves_out(monkeypatch, lib, _book, caplog):  # noqa: F811
    w, cards = World(monkeypatch), RT.Cards(lib, rows=4)
    cards.look()
    a, b = _prompt(w, _book, "a", PROMPT, 9000), _prompt(w, _book, "b", OTHER, 9500)
    for r in (a, b):
        _launch(r)
        cards.new()
        _spoiled(cards, 1)
        cards.round(_book[0])
        cards.look()
        _book[0] += 1
    assert len(RT.said(caplog, RT.WRONG)) == 1, "(ten seconds have to pass until the next one is written)"
    assert WS.take(w.s) == 2 and [x.rid for x in w.s.aborts] == ["a", "b"]


def test_cards_that_counted_different_numbers_of_rows_end_everybody_in_the_round(monkeypatch, lib, _book):  # noqa: F811
    w, cards = World(monkeypatch), RT.Cards(lib, rows=8)
    cards.look()
    a, b = _prompt(w, _book, "a", PROMPT, 9000), _prompt(w, _book, "b", OTHER, 9500)
    WS.run_round(_book[0], types.SimpleNamespace(reqs=[a, b]), 4)
    cards.round(_book[0], only=(0, 1))
    cards.slots["r2.own"] = cards.slots["r2.own"][:, :4].contiguous()
    cards.weights["r2.own"] = cards.weights["r2.own"][:, :4].contiguous()
    cards.round(_book[0], only=(2,))
    cards.look()
    assert WS.take(w.s) == 2 and [x.rid for x in w.s.aborts] == ["a", "b"]


@pytest.mark.parametrize("lens,rows,bad,hit", [([6, 3, 4], 13, [0], "a"), ([6, 3, 4], 13, [5, 6], "ab"), ([6, 3, 4], 13, [8], "b"), ([6, 3, 4], 13, [12], "c"), ([6, 3, 4], 13, None, "abc"), ([6, 3, 4], 14, [0], "abc")])
def test_a_row_belongs_to_the_request_whose_rows_the_pass_has_there(lens, rows, bad, hit):
    """The rows of three prompts in one pass; where they do not add up to the pass's, or nobody knows the row, all of them."""
    reqs = [types.SimpleNamespace(rid=c, origin_input_ids=[1], output_ids=[], finished=lambda: False) for c in "abc"]
    each = [_Req(q) for q in reqs]
    WS._note(5, each, tuple(lens), 0)
    assert "".join(x.rid for x in WS._of_rows(WS._who(5), rows, bad)) == hit


class _Req:
    """(a request can be referred to weakly, a SimpleNamespace of the same content, too -- this one has the fields of the book alone)"""

    def __init__(self, q):
        self.rid, self.origin_input_ids, self.output_ids = q.rid, q.origin_input_ids, q.output_ids

    def finished(self):
        return False


def test_the_book_knows_who_was_in_a_round_whatever_came_behind(_book):
    a, b, c = (_Req(types.SimpleNamespace(rid=x, origin_input_ids=[1], output_ids=[])) for x in "abc")
    who = lambda n: "".join(x.rid for x in WS._who(n).who)  # noqa: E731
    dec = lambda *r: WS.launching(types.SimpleNamespace(forward_mode=ForwardMode.DECODE, reqs=list(r), extend_lens=None, prefix_lens=None))  # noqa: E731
    for n in (100, 101, 102):
        _book[0] = n
        dec(a, b)
    assert len(WS._BOOK) == 1, "the same requests are one entry"
    _book[0] = 103
    WS.launching(types.SimpleNamespace(forward_mode=ForwardMode.EXTEND, reqs=[c], extend_lens=[200], prefix_lens=[64]))
    _book[0] = 106                                                                  # (that prompt went out in pieces of a round each)
    dec(a, b, c)
    WS.run_round(110, types.SimpleNamespace(reqs=[a, b, c]), 8)
    WS.run_round(117, types.SimpleNamespace(reqs=[a, c]), 8)                        # b has left the RUN
    assert [who(n) for n in (100, 102, 103, 105, 106, 109, 110, 116, 117, 400)] == ["ab", "ab", "c", "c", "abc", "abc", "abc", "abc", "ac", "ac"]
    assert WS._who(99) is None and WS._FIRST == {"c": 64}
    WS.launching(types.SimpleNamespace(forward_mode=ForwardMode.EXTEND, reqs=[c], extend_lens=[8], prefix_lens=[264]))
    assert WS._FIRST["c"] == 64, "what it computed itself begins where it first began"


@pytest.mark.parametrize("run", [False, True])
def test_a_book_that_cannot_be_written_stops_no_launch_and_says_nobody_rather_than_somebody_else(monkeypatch, _book, caplog, run):
    w = World(monkeypatch)
    a = _prompt(w, _book, "a", PROMPT, 9000)
    _launch(a)
    odd = types.SimpleNamespace(rid="odd")                                          # (a request without the lists of its text)
    for _ in range(3):
        WS.run_round(_book[0] + 1, types.SimpleNamespace(reqs=[odd]), 8) if run else WS.launching(types.SimpleNamespace(forward_mode=ForwardMode.DECODE, reqs=[odd]))
    assert WS._who(_book[0]) is None and len(RT.said(caplog, "failed, named once")) == 1
    WS._ST["upto"] = None
    WS.found("FORMHP-ROUND-TALLY", _book[0], 8, {1})
    assert WS.take(w.s) == 1 and [x.rid for x in w.s.aborts] == ["a"], "everybody who runs"


def test_the_book_keeps_no_request_alive(_book):
    import gc
    import weakref

    a = _Req(types.SimpleNamespace(rid="a", origin_input_ids=[1, 2], output_ids=[3]))
    seen = weakref.ref(a)
    WS._note(5, [a], None, 8)
    w = WS._who(5).who[0]
    assert w.now() is a
    del a
    gc.collect()
    assert seen() is None and w.now().finished() and (w.now().origin_input_ids, w.now().output_ids) == ([1, 2], [3])


def test_the_book_forgets_who_was_there_half_a_minute_ago(monkeypatch, _book):
    """The texts of these requests stay in memory as long as the book names them."""
    now = [1000.0]
    monkeypatch.setattr(WS.time, "monotonic", lambda: now[0])
    reqs = [_Req(types.SimpleNamespace(rid=str(i), origin_input_ids=[1], output_ids=[])) for i in range(6)]
    for i, r in enumerate(reqs):
        now[0] = 1000.0 + 10 * i
        WS._note(i, [r], None, 8)
    assert [e.at for e in WS._BOOK] == [1, 2, 3, 4, 5] and WS._who(1).who[0].rid == "1", "it was on the cards until 30 s ago"
    now[0] += 500
    WS._note(6, reqs[:2], None, 8)
    assert [e.at for e in WS._BOOK] == [5, 6]                                       # (5 was there until this moment)


# -- when ----------------------------------------------------------------------------------------------------------------------------------------
def test_an_answer_that_is_over_goes_from_the_cache_and_so_does_who_stands_on_it(monkeypatch, _book, caplog):
    """The sum is known when the answer has ended and the next question of the conversation runs on its cells."""
    w = World(monkeypatch)
    r = _prompt(w, _book, "a", PROMPT, 9000)
    _launch(r)
    bad = _book[0]
    w.round(r, [9001, 9002, 9003], 42)
    _book[0] += 1
    _launch(r)
    w.round(r, [9004, 9005, 9006, 9007], 46)
    _book[0] += 1
    assert r.finished()
    said = PROMPT + [9000 + i for i in range(8)]
    q = w.ask("b", said + [5, 6, 7])
    assert len(q.prefix_indices) == 46
    _launch(q, lens=[5])
    w.prefill(q, 9100, 49)
    with caplog.at_level(logging.ERROR):
        WS.found("FORMHP-ROUND-TALLY", bad, 4, {1})
        assert WS.take(w.s) == 0
    assert "0 of 1 request(s) in it end with an error, 1 had ended already: a from position 0" in caplog.text
    w.tick()
    assert [x.rid for x in w.s.aborts] == ["b"] and isinstance(q.to_finish, FINISH_ABORT) and int(q.to_finish.status_code) == 503
    w.round(q, [9101], 50)
    w.tick()
    assert _reached(w, "p", said + [5, 6, 7]) == 0 and w.all_back()


def test_what_it_read_from_the_cache_stays_the_first_time_and_goes_the_second(monkeypatch, _book):
    w = World(monkeypatch)
    r = _prompt(w, _book, "a", PROMPT, 9000)
    w.round(r, [9001, 9002, 9003], 42)
    w.round(r, [9004, 9005, 9006, 9007], 46)
    w.tick()
    more = PROMPT + [9000 + i for i in range(8)] + [5, 6, 7, 8, 9, 10]
    for rid, left in (("b", 46), ("c", 0)):
        q = _prompt(w, _book, rid, more, 9100)
        assert len(q.prefix_indices) == 46 or q.cache_protected_len >= 46
        _launch(q)
        WS.found("FORMHP-ROUND-TALLY", _book[0], 4, {0})
        _book[0] += 1
        w.round(q, [9101, 9102], 53)
        assert _ended(q)
        w.tick()
        assert _reached(w, "p" + rid, more + [9100, 9101]) == left, rid
    assert w.all_back()


def test_a_round_nobody_has_consumed_is_waited_for(monkeypatch, _book):
    """The tally may be quicker than the scheduler: somebody may have left or joined in that round."""
    w = World(monkeypatch)
    a, b = _prompt(w, _book, "a", PROMPT, 9000), _prompt(w, _book, "b", OTHER, 9500)
    WS.run_round(200, types.SimpleNamespace(reqs=[a, b]), 4)
    WS.found("FORMHP-ROUND-TALLY", 201, 4, {1})
    WS.run_round(200, types.SimpleNamespace(reqs=[a, b]), 4)
    assert WS.take(w.s) == 0 and WS.pending() and not w.s.aborts
    WS.run_round(201, types.SimpleNamespace(reqs=[b]), 4)                           # a had left in front of it
    assert WS.take(w.s) == 1 and not WS.pending() and [x.rid for x in w.s.aborts] == ["b"]
    WS.found("FORMHP-ROUND-TALLY", 300, 4, {1})
    assert WS.take(w.s) == 0 and WS.pending()
    monkeypatch.setattr(WS, "LATE_S", 0.0)                                          # .. but not for ever
    assert WS.take(w.s) == 0 and not WS.pending(), "b was ended already: one answer ends once"
    assert len(w.s.aborts) == 1


def test_a_round_the_book_does_not_know_ends_everybody_who_runs(monkeypatch, _book):
    w = World(monkeypatch)
    a, b = w.ask("a", PROMPT), w.ask("b", OTHER)
    waits = types.SimpleNamespace(rid="w", req_pool_idx=None)
    w.s.waiting_queue.append(waits)
    WS.found("FORMHP-ROUND-TALLY", 3, 8, {1})
    assert WS.take(w.s) == 2 and sorted(x.rid for x in w.s.aborts) == ["a", "b"]


# -- the disk ----------------------------------------------------------------------------------------------------------------------------------
class Store:
    def __init__(self):
        self.gone, self.writing = [], []

    def in_flight(self):
        return list(self.writing)

    def drop_named(self, names, lock=False):
        assert not lock and len(names) <= RB.FILES
        self.gone += names
        return list(names), []


def _clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(RB.time, "monotonic", lambda: now[0])                       # (one clock: all these modules read ``time``)
    return now


def test_what_was_written_since_that_pass_began_leaves_the_disk(monkeypatch, _book, caplog):
    now = _clock(monkeypatch)
    w, s = World(monkeypatch), Store()
    RB.note_written(s, "before")
    now[0] += 5
    r = _prompt(w, _book, "a", PROMPT, 9000)
    for i in range(70):
        RB.note_written(s, f"page{i}")
    RB.note_written(s, "failed", written=False)
    RB.note_clean("pages"), RB.note_clean("states")                                 # the idle look at the lists forgets them: this one does not
    s.writing = ["under-way"]
    now[0] += 3
    assert not NR.kv_l3_blocked()
    WS.found("FORMHP-PASS-TALLY", _book[0] - 1, 40, {3})
    assert s.gone == [f"page{i}" for i in range(70)] and NR.kv_l3_blocked(), "at once, not when the scheduler comes by"
    assert RB.note_written(s, "under-way") == "drop"
    s.writing, s.gone = [], []
    now[0] += 0.5
    assert RB.note_written(s, "by-a-job-that-had-begun") == ""                      # (its next batch of pages, read from the tree before that)
    w.round(r, [9001, 9002], 40)
    assert _ended(r) and NR.kv_l3_blocked() and not s.gone
    w.tick()
    assert s.gone == ["by-a-job-that-had-begun"] and not NR.kv_l3_blocked(), "the nodes are gone: the disk takes the pages of the others again"
    assert "the disk: 71 file(s) written since that pass began are off it, it stood for 0.50 s and takes pages again" in caplog.text


def test_a_decodes_pages_are_as_old_as_the_round_not_as_its_first_one(monkeypatch, _book):
    now = _clock(monkeypatch)
    w, s = World(monkeypatch), Store()
    r = _prompt(w, _book, "a", PROMPT, 9000)
    _launch(r)                                                                      # (always the same requests: one entry of the book)
    RB.note_written(s, "his prompt's")
    now[0] += 100
    RB.note_written(s, "old")
    now[0] += WS.DISK_S - 1
    RB.note_written(s, "new")
    WS.found("FORMHP-ROUND-TALLY", _book[0] + 60, 4, {0})
    assert s.gone == ["old", "new"]


def _wrong(w, count, rid, text, token):
    """A request with a wrong sum, taken out again. -> what the log said of the disk"""
    r = _prompt(w, count, rid, text, token)
    _launch(r)
    WS.found("FORMHP-ROUND-TALLY", count[0], 4, {0})
    w.round(r, [token + 1], len(text) + 1)
    w.tick()
    return r


def test_the_second_one_closes_the_disk_and_says_it_loudly(monkeypatch, _book, caplog):
    w = World(monkeypatch)
    _wrong(w, _book, "a", PROMPT, 9000)
    assert not NR.kv_l3_blocked() and "STAYS CLOSED" not in caplog.text
    _book[0] += 1
    _wrong(w, _book, "b", OTHER, 9500)
    assert NR.kv_l3_blocked()
    (said,) = [m for m in caplog.records if "STAYS CLOSED UNTIL THE NEXT START (the second time in this start)" in m.getMessage()]
    assert said.levelno == logging.ERROR and "no conversation is stored any more, those that are there are still read" in said.getMessage()
    w.tick()
    assert NR.kv_l3_blocked()


def test_two_wrong_rounds_of_the_same_answer_are_one_time(monkeypatch, _book, caplog):
    """The second one is found before the first has ended it."""
    w = World(monkeypatch)
    r = _prompt(w, _book, "a", PROMPT, 9000)
    _launch(r)
    for i in (0, 1):
        WS.found("FORMHP-ROUND-TALLY", _book[0] + i, 4, {0})
    w.round(r, [9001], 40)
    assert NR.kv_l3_blocked()                                                       # (the second hold went at once, the first one stands until its nodes are gone)
    w.tick()
    assert not NR.kv_l3_blocked() and "STAYS CLOSED" not in caplog.text and WS._ST["disk"] == 1
    WS.found("FORMHP-ROUND-TALLY", _book[0], 4, {0})                                # .. and one that comes when all that is over
    assert NR.kv_l3_blocked() and WS.take(w.s) == 0 and not NR.kv_l3_blocked() and WS._ST["disk"] == 1


@pytest.mark.parametrize("why", ["nobody takes nodes out", "a node is held for good", "a file stays", "the scheduler cannot end it"])
def test_where_something_wrong_may_be_left_the_disk_stays_closed_the_first_time(monkeypatch, _book, caplog, why):
    w = World(monkeypatch)
    if why == "nobody takes nodes out":
        monkeypatch.setenv("FLLIPER_FORMHP_NAN_PURGE", "0")
    elif why == "a node is held for good":
        monkeypatch.setattr(P, "max_s", lambda: -1.0)
        monkeypatch.setattr(P, "drop", lambda tree, marked: (0, 1, {"locked": 1}))
    elif why == "the scheduler cannot end it":
        monkeypatch.setattr(P, "queue_external", lambda *a, **k: 1 // 0)
    else:
        s = Store()
        s.drop_named = lambda names, lock=False: (_ for _ in ()).throw(OSError("read-only file system"))
        RB.note_written(s, "page")
        RB._RECENT[-1] = (RB.time.monotonic() + 1.0, id(s), "page")
    r = _wrong(w, _book, "a", PROMPT, 9000)
    assert _ended(r) and NR.kv_l3_blocked() and "STAYS CLOSED UNTIL THE NEXT START" in caplog.text
    assert ("1 file(s) did not leave it" if why == "a file stays" else "not every node left the caches") in caplog.text
    assert ("its answers could not be ended: ZeroDivisionError" in caplog.text) == (why == "the scheduler cannot end it")


def test_who_asks_again_under_the_same_name_is_somebody_new(monkeypatch, _book):
    """The error asks to ask again, and a client may keep its request's name: its tokens go into its grammar again, and a wrong sum ends it again."""
    w = World(monkeypatch)
    _wrong(w, _book, "a", PROMPT, 9000)
    assert WS.ended("a")
    _book[0] += 1
    r = _prompt(w, _book, "a", OTHER, 9500)
    assert not WS.ended("a")
    _launch(r)
    WS.found("FORMHP-ROUND-TALLY", _book[0], 4, {0})
    w.round(r, [9501], len(OTHER) + 1)
    assert _ended(r) and WS.ended("a")


def test_the_direct_store_gives_back_what_it_wrote_and_takes_nothing_meanwhile(monkeypatch, tmp_path):
    """The other models' store (FORMHP-L3D): its own files, its own write thread's work."""
    root = L3T._root(tmp_path)
    one, prompt, out, _states = L3T._session(monkeypatch, root)
    before = L3T._files(root)

    def turn(rid, talk):
        r = one.req(rid, talk)
        one.finish(r, talk, L3T.ANSWER, (len(talk) + len(L3T.ANSWER)) // 64 * 64)
        one.write_states()
        one.drain_persist()
        return talk + L3T.ANSWER + L3T.MORE

    t0 = RB.time.monotonic()
    talk = turn("b", list(prompt) + list(out) + L3T.MORE)
    assert before and set(before) < set(L3T._files(root))
    disk = WS.Disk(t0)
    assert L3T._files(root) == before, "what was there before it stays, byte for byte"
    talk = turn("c", talk)
    assert L3T._files(root) == before
    disk(True)
    turn("d", talk)
    assert set(before) < set(L3T._files(root))


def test_a_list_too_short_to_reach_back_closes_the_disk(monkeypatch, _book, caplog):
    """What was written before its oldest entry is nowhere: nobody can take it back."""
    now = _clock(monkeypatch)
    monkeypatch.setattr(RB, "_RECENT", type(RB._RECENT)(maxlen=4))
    s = Store()
    for i in range(6):
        now[0] += 1
        RB.note_written(s, f"page{i}")
    assert RB.take_back(now[0] - 1.5) == (2, 0) and s.gone == ["page4", "page5"]
    assert RB.take_back(now[0] - 4.5)[1] == 1                                        # page1 was written since then, too, and is not on the list any more
    w = World(monkeypatch)
    _wrong(w, _book, "a", PROMPT, 9000)
    assert NR.kv_l3_blocked() and "1 file(s) did not leave it" in caplog.text


def test_the_mark_on_a_write_that_ends_meanwhile_does_not_stay_for_the_next_page_of_its_name(monkeypatch):
    s, looks = Store(), [["ends", "goes-on"], ["goes-on"]]
    s.in_flight = lambda: looks.pop(0)
    RB.note_written(s, "ends")
    assert RB.take_back(0.0) == (1, 0) and s.gone == ["ends"]
    assert RB.note_written(s, "ends") == "" and RB.note_written(s, "goes-on") == "drop"


def test_while_the_lists_are_being_mended_nothing_is_deleted(monkeypatch):
    """FORMHP-POOL-REBUILD without a count that was right once: the files are locked, not deleted, whoever asks for them."""
    s = Store()
    s.drop_named = lambda names, lock=False: (s.gone.extend((n, lock) for n in names), (list(names), []))[1]
    s.writing = ["under-way"]
    RB.note_written(s, "page")
    monkeypatch.setitem(RB._ST, "files", "lock")
    assert RB.take_back(0.0) == (1, 0) and s.gone == [("page", True)] and RB.note_written(s, "under-way") == "lock"


# -- the host cache of the models that have one ------------------------------------------------------------------------------------------------
@pytest.fixture
def arena(tmp_path):
    """A real arena, the real store over it: four pages of a conversation, whole, held by nobody."""
    import importlib.util
    import pathlib
    import shutil

    if shutil.which("gcc") is None:
        pytest.skip("needs gcc")
    path = pathlib.Path(HERE).parent / "pdflip" / "test_pdflip_s36_kv_passthrough_1018.py"
    spec = importlib.util.spec_from_file_location("_wrong_sum_s36", path)
    S = sys.modules["_wrong_sum_s36"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    from flliper.srt.mem_cache import l3_write_behind as gate

    gate._reset_for_tests()
    a = S.ShmArena(str(tmp_path / "kv.bin"), S.TOTAL, S.SLOTS)
    be = S._backend(tmp_path, a)
    be._arena_dir = lambda: str(tmp_path)
    names, held = [hashlib.sha256(b"page%d" % i).hexdigest() for i in range(4)], [S._page_bytes(i) for i in range(4)]
    for h, x in zip(names, held):
        assert a.write([be._get_suffixed_key(h)], [S.TOTAL], [((0, S.TOTAL),)], [x.data_ptr()]) == [1]
    yield types.SimpleNamespace(a=a, be=be, names=names, slot=lambda h: a.find_slots([be._get_suffixed_key(h)])[0][0], there=lambda: be._arena_kv_present_prefix(names), pool=lambda: S._pool(a))
    gate._reset_for_tests()


def test_a_page_that_was_wrong_is_nobodys_in_the_host_cache(arena):
    """A dropped node gives its reference back; the page stayed there whole, under its name: found for the next question, and written to the disk."""
    assert arena.there() == 4
    assert arena.be.forget_pages(arena.names[1:]) == []
    assert arena.there() == 1
    got = arena.be.l3_write_behind_pass()
    assert got["written"] == 1 and got["complete"] == 1, "the pages that were forgotten went to the disk"
    assert arena.be.forget_pages(arena.names[1:]) == [] and arena.be.forget_pages([]) == []


def test_no_page_goes_to_the_disk_before_its_sums_are_known(monkeypatch, arena):
    """The writer waits for the tallies: they look at a pass some milliseconds behind it, and the server may end in between. What they find wrong closes the disk in front of the first byte."""
    monkeypatch.setattr(WS, "judged", lambda: False)
    got = arena.be.l3_write_behind_pass()
    assert got["written"] == 0 and got["paused"] == "not_added_up"
    monkeypatch.setattr(WS, "judged", lambda: NR.hold_disk(1) or True)
    assert arena.be.l3_write_behind_pass()["written"] == 0
    NR.hold_disk(-1), monkeypatch.setattr(WS, "judged", lambda: True)
    assert arena.be.l3_write_behind_pass()["written"] == arena.there()


def test_a_page_somebody_still_reads_is_asked_for_again(arena):
    slot = arena.slot(arena.names[2])
    assert arena.a.ref_slots([slot], +1) == 1
    assert arena.be.forget_pages(arena.names[1:]) == [arena.names[2]]
    assert arena.there() == 1 and arena.slot(arena.names[2]) == slot
    arena.a.ref_slots([slot], -1)
    assert arena.be.forget_pages([arena.names[2]]) == [] and arena.slot(arena.names[2]) == -1


def test_with_a_page_go_its_index_its_state_and_the_drafts(monkeypatch, tmp_path, arena):
    """They lie in arenas of their own under the page's name with an ending."""
    from flliper.srt.mem_cache import hicache_storage as HS

    tails, more = (HS._QSA_TAIL, HS._MAMBA_TAIL, ".draft-x"), []
    monkeypatch.setattr(arena.be, "draft_config_suffix", arena.be.kv_config_suffix, raising=False)
    monkeypatch.setattr(arena.be, "_draft_config_suffix_is_group_wide", True, raising=False)
    for i, tail in enumerate(tails):
        more.append(type(arena.a)(str(tmp_path / f"more{i}.bin"), 4096, 4))
        page = torch.zeros(4096, dtype=torch.uint8)
        assert more[i].write([arena.be._get_suffixed_key(h + tail) for h in arena.names], [4096] * 4, [((0, 4096),)] * 4, [page.data_ptr()] * 4) == [1] * 4
    window, own = arena.be._canonical_window, arena.be._arena_for
    monkeypatch.setattr(arena.be, "_canonical_window", lambda key: next((types.SimpleNamespace(total_bytes=-1 - i) for i, t in enumerate(tails) if key.endswith(t)), None) or window(key))
    monkeypatch.setattr(arena.be, "_arena_for", lambda n: more[-1 - n] if n < 0 else own(n))
    assert arena.be.forget_pages(arena.names[1:], "draft-x") == []
    assert [a.find_states([arena.be._get_suffixed_key(h + t) for h in arena.names]) for a, t in zip(more, tails)] == [[2, 0, 0, 0]] * 3
    more[1].ref_slots([more[1].find_slots([arena.be._get_suffixed_key(arena.names[0] + tails[1])])[0][0]], +1)
    assert arena.be.forget_pages(arena.names[:1], "draft-x") == arena.names[:1], "somebody reads its state"


def test_a_slot_that_changes_hands_meanwhile_is_left_alone(monkeypatch, arena):
    """Between the look for the name and the question the slot is given to another page. It is whole, nobody holds it, and it is not the one that was meant."""
    gens, slot, theirs = arena.a.slot_gens_np, arena.slot(arena.names[2]), arena.be._get_suffixed_key("0" * 64)

    def taken(slots):
        monkeypatch.undo()
        arena.a.free_slots([slot], reason="test")
        (got, status, gen), = arena.a.claim_slots([theirs], [int(arena.a.slot_bytes)])
        assert (got, status) == (slot, 0) and arena.a.complete_slots([got], [gen], [(0, int(arena.a.slot_bytes))]) == [1]
        return gens(slots)

    monkeypatch.setattr(arena.a, "slot_gens_np", taken)
    assert arena.be.forget_pages(arena.names[1:]) == []
    assert arena.a.find_slots([theirs]) == [(slot, 2)] and arena.there() == 1


def test_the_disk_waits_until_the_pages_are_out_of_the_host_cache_too(monkeypatch, _book, caplog):
    """The purge asks the store for the pages of every node it has dropped, again and again, and says it is through when the last one is gone."""
    w, asked, busy = World(monkeypatch), [], {"p1"}
    r = _prompt(w, _book, "a", PROMPT, 9000)
    nodes = [n for n, _s, _e in P.path_nodes(w.cache, r)]
    assert nodes
    for i, n in enumerate(nodes):
        n.hash_value = [f"p{2 * i}", f"p{2 * i + 1}"]
    store = types.SimpleNamespace(forget_pages=lambda hashes, draft: asked.append((sorted(hashes), draft)) or [h for h in hashes if h in busy])
    monkeypatch.setattr(w.cache, "cache_controller", types.SimpleNamespace(storage_backend=store, _draft_component_name=lambda: "draft-x"), raising=False)
    _launch(r)
    WS.found("FORMHP-ROUND-TALLY", _book[0], 4, {0})
    w.round(r, [9001], 40)
    w.tick()
    (every, draft), = asked
    assert {h for n in nodes for h in n.hash_value} <= set(every) and draft == "draft-x" and P.pending() and NR.kv_l3_blocked(), "somebody still reads p1"
    w.tick()
    assert asked[1:] == [(["p1"], "draft-x")] and NR.kv_l3_blocked()
    busy.clear()
    w.tick()
    assert asked[2:] == [(["p1"], "draft-x")] and not P.pending() and not NR.kv_l3_blocked()
    assert f"{len(every)} page(s) asked out of the host cache" in caplog.text


def test_a_request_that_lost_its_text_as_it_ended_is_found_in_the_tree_all_the_same(monkeypatch, _book):
    from array import array

    w = World(monkeypatch)
    r = _prompt(w, _book, "a", PROMPT, 9000)
    assert _reached(w, "p", PROMPT + [9000]) > 0
    _launch(r)
    WS.found("FORMHP-ROUND-TALLY", _book[0], 4, {0})
    w.round(r, [9001], 40)
    assert _ended(r)
    r.origin_input_ids, r.full_untruncated_fill_ids = array("q", [0]), None         # (what the scheduler puts in the place of a prompt it refuses)
    w.tick()
    assert _reached(w, "q", PROMPT + [9000]) == 0


# -- the switch, and where it hangs ------------------------------------------------------------------------------------------------------------
def test_switched_off_it_is_said_and_the_answer_goes_on(monkeypatch, lib, _book, caplog):  # noqa: F811
    from flliper.srt import formhp_model_switches as MS
    from flliper.srt import formhp_pf2b_switches as SW

    assert WS.ENV in SW.NAMES and WS.on()
    monkeypatch.setenv(WS.ENV, "0")
    w, cards = World(monkeypatch), RT.Cards(lib, rows=4)
    cards.look()
    r = _prompt(w, _book, "a", PROMPT, 9000)
    _launch(r)
    _spoiled(cards, 1)
    cards.round(_book[0])
    assert cards.look() == (0, 1, 0) and RT.said(caplog, RT.WRONG) and not WS.pending() and not NR.kv_l3_blocked()
    w.round(r, [9001], 40)
    assert not r.finished() and w.sent[-1].ids == [[9001]]
    assert not [m for m in vars(MS).values() if isinstance(m, dict) and WS.ENV in m], "no model's table switches it off"


def test_where_no_host_counts_rounds_a_finding_is_said_and_nothing_is_kept(_book):
    """(a tally without a scheduler behind it: the next one would take it for its own)"""
    TG.reset_for_tests()
    WS.found("FORMHP-ROUND-TALLY", 3, 8, {1})
    assert not WS.pending() and not WS._FOUND and not NR.kv_l3_blocked()


def test_where_it_hangs():
    import inspect

    from flliper.srt import formhp_scheduler_hooks as H
    from flliper.srt.managers.scheduler import Scheduler
    from flliper.srt.speculative import formhp_df_run as DR

    run = inspect.getsource(Scheduler.run_batch)
    assert run.index("_formhp_wrong_sum.launching(batch)") < run.index("self._run_batch_forward(batch, pp_proxy_tensors)")
    tick = inspect.getsource(H.round_tick)
    assert tick.index("_sums.take(self)") < tick.index("_nanp.scheduler_tick(self)")
    assert 'return "wrong_sum"' in inspect.getsource(H.round_tick_pending)
    src = inspect.getsource(DR)
    assert src.index("_wrong_sum.run_round(plan_base + F, batch, block)") > 0
    assert src.index("self._activate(cur, og, int(out.round)) ") < src.index("_wrong_sum.run_round(int(out.round) + cur.plan_base, cur.batch, cur.block)")


def test_a_finding_ends_its_answer_also_when_nothing_runs_any_more(monkeypatch, _book):
    """The idle loop is not let to sleep on it, and the tick takes it up in front of the purge, which takes the nodes in the same one."""
    from flliper.srt import formhp_scheduler_hooks as H

    w = World(monkeypatch)
    r = _prompt(w, _book, "a", PROMPT, 9000)
    w.round(r, [9001, 9002, 9003], 42)
    w.round(r, [9004, 9005, 9006, 9007], 46)
    w.s.running_batch.reqs = []
    WS.found("FORMHP-PASS-TALLY", _book[0] - 1, 40, {3})
    assert H.round_tick_pending(w.s) == "wrong_sum"
    WS.take(w.s)
    assert H.round_tick_pending(w.s) == "nan_purge"
    P.scheduler_tick(w.s)
    assert _reached(w, "q", PROMPT + [9000 + i for i in range(8)]) == 0
