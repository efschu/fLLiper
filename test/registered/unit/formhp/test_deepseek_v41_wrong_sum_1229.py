# SPDX-License-Identifier: Apache-2.0
"""DS41 and FORMHP-WRONG-SUM: what a pass has computed wrong is found by nobody again, not in host RAM, not on the disk, not behind a restart, and taking it out comes to an end.

The worlds of test_deepseek_v41_disk_1228 (one place, the disk) and test_deepseek_v41_places_1228 (several): the real model code, keeper, tree, store, book of the passes and purge. A pass that goes wrong is one whose blocks
are all half as strong again (``strength``): its rows, its windows and the places to go on from are off, and everything stands in the tree under the plain text. Every answer behind it, and every row and window it goes on from,
is judged by the sequence form that read the same text from its first token on: it is the answer of a server that has just started."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

import logging
import threading
import time
import types

import numpy as np
import pytest
from test_deepseek_v41_ahead_1227 import text_of
from test_deepseek_v41_disk_1228 import many, serve, talk, toy, world  # noqa: F401 -- (the fixtures)
from test_deepseek_v41_disk_rounds_1229 import answered, behind
from test_deepseek_v41_step_1227 import first_of_equals, torch_forms  # noqa: F401

from flliper.srt import formhp_pass_tally as PT
from flliper.srt import formhp_pool_rebuild as RB
from flliper.srt import formhp_round_tally as RT
from flliper.srt import formhp_table_gate as TG
from flliper.srt import formhp_wrong_sum as WS
from flliper.srt.layers.moe import formhp_nan_purge as PURGE
from flliper.srt.layers.moe import formhp_nan_response as NR
from flliper.srt.managers.schedule_batch import FINISH_ABORT, FINISH_LENGTH
from flliper.srt.mem_cache import common as C
from flliper.srt.mem_cache.state_radix_cache import _array
from flliper.srt.model_executor.forward_batch_info import ForwardMode

WRONG = 0.5


@pytest.fixture(autouse=True)
def rounds():
    """The host's count of the rounds is the test's."""
    WS.reset_for_tests(), RB.reset_for_tests(), NR._reset_for_tests()
    count = [100]
    TG.install(types.SimpleNamespace(), lambda: count[0])
    yield count
    TG.reset_for_tests(), WS.reset_for_tests(), RB.reset_for_tests(), NR._reset_for_tests()


def whole(n):
    return n // 2 * 2


def known(x, ids):
    """So many tokens of ``ids`` are found in the tree."""
    return len(x.tree._path(_array(np.array(ids, np.int64)), None)[0]) * 2


class Tree:
    """The tree as the scheduler's two ways into it see it (mem_cache.common): they ask for the marks before they put anything in."""

    def __init__(self, tree):
        self.tree = tree

    def __getattr__(self, name):
        return getattr(self.tree, name)

    def cache_unfinished_req(self, req, **kw):
        type(self.tree).cache_unfinished_req(self.tree, req, **kw)

    def over(self, req, is_insert=True):
        """(release_kv_cache)"""
        goes_in = is_insert and not getattr(req, "skip_radix_cache_insert", False) and not C._nan_mark_on_path(req, self.tree, int(req.kv_committed_len or 0))
        type(self.tree).cache_finished_req(self.tree, req, is_insert=goes_in)


def booked(x, rounds):
    """Every pass of ``x`` is in the book of who is on the cards, and the scheduler can end a request and empty the cache."""
    read, x.sched.emptied, x.sched.ended, x.entries, tree = x._read, 0, [], {}, Tree(x.tree)
    x.tree.cache_unfinished_req, x.tree.cache_finished_req = (lambda req, **kw: C.maybe_cache_unfinished_req(req, tree, **kw)), tree.over

    def reads(req, first, n, all_of_it):
        WS.launching(types.SimpleNamespace(forward_mode=ForwardMode.EXTEND, reqs=[req], extend_lens=[n], prefix_lens=[first]))
        x.entries[req.rid] = WS.latest()
        rounds[0] += 1
        return read(req, first, n, all_of_it)

    def flush():
        x.tree.reset(), x.pool.clear(), x.alloc.clear()
        x.sched.emptied += 1
        return True

    def abort(a):
        x.sched.ended.append(a.rid)
        for r in [r for r in x.sched.waiting_queue if r.rid == a.rid]:
            x.sched.waiting_queue.remove(r)
            r.finished_reason = FINISH_ABORT("ended")
        for r in [r for r in getattr(x.sched.running_batch, "reqs", ()) if r.rid == a.rid]:
            r.to_finish = FINISH_ABORT("ended")

    x._read, x.sched.flush_cache, x.sched.abort_request, x.sched.tree_cache = reads, flush, abort, x.tree
    x.sched.is_fully_idle = lambda: not x.sched.waiting_queue and not getattr(x.sched.running_batch, "reqs", ())
    return x


def wrong(x, ids, n=9, write=True, **kw):
    """The answer to ``ids`` out of a pass that went wrong. -> (from where on it computed itself, the text behind it)"""
    cached, text = talk(x, ids, n, write, strength=WRONG, judged=False, **kw)
    x.strength, x.req.finished_reason, x.wrong = 0.0, FINISH_LENGTH(n), x.req
    return cached, text


def found(x, req=None):
    """The sum of the pass that went wrong is known: its tally says so, on a thread of its own."""
    e = x.entries[(req or x.wrong).rid]
    WS.found(PT.MARK, e.at, sum(e.lens), {0}, e)


def said(x, ticks=1):
    """.. and the scheduler hears of it."""
    found(x)
    for _ in range(ticks):
        tick(x)


def tick(x):
    if WS.pending():
        WS.take(x.sched)
    if PURGE.pending():
        PURGE.scheduler_tick(x.sched)


# ---- it is found by nobody ------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("again", ["the same", "goes on", "another end"])
@pytest.mark.parametrize("restart", [False, True])
def test_who_asks_again_is_read_anew_from_the_first_wrong_place_on(serve, rounds, again, restart):  # noqa: F811
    """Without and with a restart in between. What the conversation had in front of that place stays, and so does what others have."""
    x = booked(serve(), rounds)
    other = talk(x, text_of(70, 9))[1]
    _c, text = talk(x, text_of(80, 1))
    ids = text + text_of(12, 2)
    good, after = wrong(x, ids)
    assert good == whole(len(text) - 1) and len(x.files()) > 0
    said(x, 2)
    assert not PURGE.pending() and not NR.kv_l3_blocked(), "it does not come to an end"
    y = booked(serve(), rounds) if restart else x
    cached, _t = talk(y, {"the same": ids, "goes on": after + text_of(5, 3), "another end": ids[:-1] + text_of(9, 4)}[again])
    assert cached == good and (not restart or y.restored[-1] == good)
    assert talk(y, other + text_of(6, 5))[0] == whole(len(other) - 1)


def test_who_has_gone_on_from_it_meanwhile_is_read_anew_too(serve, rounds):  # noqa: F811
    """A second conversation that begins with the same text stood on the wrong rows before anybody knew: its own go with them."""
    x = booked(serve(), rounds)
    _c, text = talk(x, text_of(80, 1))
    ids = text + text_of(12, 2)
    good, _after = wrong(x, ids)
    stood, second = talk(x, ids + text_of(20, 3), judged=False)
    assert stood >= len(ids) - 1 > good
    said(x, 2)
    assert not PURGE.pending() and known(x, second) == good
    assert talk(x, second + text_of(4, 4))[0] == good


def test_it_is_not_found_while_it_waits_to_go(serve, rounds, monkeypatch):  # noqa: F811
    """The marks alone do it: nobody has to have taken anything out."""
    x = booked(serve(), rounds)
    _c, text = talk(x, text_of(80, 1))
    good, after = wrong(x, text + text_of(12, 2))
    monkeypatch.setattr(PURGE, "drop", lambda _tree, marked: (0, len(marked), {"locked": len(marked)}))
    said(x)
    assert PURGE.pending() and x.tree._nan_marks_live > 0 and WS.status()["disk"] == "stands"
    assert known(x, after) == good and talk(x, after + text_of(5, 3))[0] == good


def test_the_right_beginning_of_a_node_stays(serve, rounds):  # noqa: F811
    """Whoever goes on takes the rows in front of the first wrong one, also where both lie in one node of the tree."""
    x = booked(serve(), rounds)
    ids = text_of(96, 1)
    talk(x, ids)
    n = sum(1 for _ in x.tree.root_node.children)
    assert n == 1
    r = types.SimpleNamespace(rid="late", origin_input_ids=ids, output_ids=[], extra_key=None, full_untruncated_fill_ids=None, last_node=None, finished=lambda: True)
    PURGE.queue_external({"late": 41}, "a test", "wrong-read", reqs=[r])
    tick(x)
    assert not PURGE.pending() and known(x, ids) == 40


# ---- the disk ------------------------------------------------------------------------------------------------------------------------------------------------
def test_what_waits_to_be_written_is_not(serve, rounds):  # noqa: F811
    x = booked(serve(), rounds)
    _c, text = talk(x, text_of(80, 1))
    there = x.files()
    good, after = wrong(x, text + text_of(40, 2), write=False)
    assert x.disk.persist_q, "nothing is on its way to the disk"
    said(x, 3)
    x.settle()
    assert x.files() == there and not NR.kv_l3_blocked()
    y = serve()
    assert talk(y, after + text_of(5, 3))[0] == good == y.restored[-1]


def test_a_state_told_of_before_does_not_go_there_with_the_right_text(serve, rounds):  # noqa: F811
    """The disk's list has the states' tensors with it. The same text is read once more, and right: the wrong state of its end must not be the one that is written."""
    x = booked(serve(), rounds)
    ids = text_of(90, 1)
    look, x.disk._look = x.disk._look, lambda ends=False: None
    wrong(x, ids, write=False)
    assert x.disk.told
    said(x, 2)
    x.disk._look = look
    _c, after = talk(x, ids)
    for new, cached in ((ids + text_of(9, 4), whole(len(ids))), (after + text_of(5, 3), whole(len(after) - 1))):
        y = serve()
        assert talk(y, new)[0] == cached == y.restored[-1]


@pytest.mark.parametrize("bad", [True, False])
def test_nothing_is_written_before_the_sums_of_its_rows_are_known(serve, rounds, monkeypatch, bad):  # noqa: F811
    """The tallies look at a pass some milliseconds behind it. The disk's writer waits for them, so what stands on the disk has been found right -- wherever the server ends."""
    x = booked(serve(), rounds)
    _c, text = talk(x, text_of(80, 1))
    there = x.files()
    seen = threading.Event()
    monkeypatch.setattr(PT, "up_to_here", lambda: seen.is_set)
    ids = text + text_of(40, 2)
    (wrong if bad else talk)(x, ids, 9, False)
    job = x.disk.persist_q.popleft()
    t = threading.Thread(target=x.disk._run_persist, args=(job,))
    t.start()
    time.sleep(0.15)
    assert t.is_alive() and x.files() == there, "it was written before anybody had looked"
    if bad:
        found(x)
    seen.set()
    t.join(20)
    assert not t.is_alive() and (x.files() == there) == bad and x.disk.stats["persist_void"] == int(bad)


def test_what_nobody_can_say_is_not_written(serve, rounds, monkeypatch, caplog):  # noqa: F811
    x = booked(serve(), rounds)
    monkeypatch.setattr(RT, "up_to_here", lambda: lambda: False)
    monkeypatch.setattr(WS.judged, "__defaults__", (0.05,))
    with caplog.at_level(logging.WARNING):
        talk(x, text_of(80, 1))
    assert not x.files() and x.disk.stats["persist_unjudged"] == x.disk.stats["persist_void"] > 0 and "added up" in caplog.text


def test_the_tallies_say_when_they_have_seen_everything(monkeypatch):
    monkeypatch.setattr(PT, "_STATE", {})
    assert PT.up_to_here()()
    PT._STATE["ended"] = 2
    over = PT.up_to_here()
    PT._STATE.update(through=1, ended=3)
    assert not over()
    PT._STATE["through"] = 2
    assert over() and not PT.up_to_here()()
    w = RT.Watch(None, None, ())                                    # (made as the server makes it, so it has every field there is)
    w.begun, w.ended, w.n = 5, 4, 1
    over = w.up_to_here()
    assert not over() and w.asks.is_set(), "nobody looks before the next tenth of a second"
    w.ended = 5                                                     # (the look that was under way: it may have begun before the round ended)
    assert not over()
    w.waiting = [(time.monotonic() + 0.01, 3, 7)]
    w._take = lambda: None
    w.look()
    assert not over(), "a partner's counts are still to come"
    w.waiting = [(time.monotonic() + 5, 4, 8)]                      # (a later round's are no concern)
    assert over()


# ---- it comes to an end ----------------------------------------------------------------------------------------------------------------------------------
def test_where_taking_out_fails_the_whole_cache_goes_once(serve, rounds, monkeypatch, caplog):  # noqa: F811
    x = booked(serve(), rounds)
    _c, text = talk(x, text_of(80, 1))
    good, after = wrong(x, text + text_of(12, 2))

    def breaks(_node):
        raise AttributeError("no such thing")

    monkeypatch.setattr(x.tree, "drop_leaf", breaks)
    with caplog.at_level(logging.ERROR):
        said(x, 40)
    errors = [r.getMessage() for r in caplog.records if r.getMessage().startswith(PURGE.MARK)]
    assert x.sched.emptied == 1 and not PURGE.pending() and [("FAILED" in e, "whole cache is empty" in e) for e in errors] == [(True, False), (False, True)], errors
    assert NR.kv_l3_blocked(), "nobody knows what is on the disk"
    assert WS.status() == {"on": True, "found": 1, "restart_server": False, "why": "", "disk": "closed"}
    assert talk(x, after + text_of(5, 3), write=False)[0] == good == x.restored[-1], "what was on the disk before is right, and comes from there"


def test_while_somebody_computes_the_cache_is_not_emptied_but_nothing_in_it_is_found(serve, rounds, monkeypatch):  # noqa: F811
    x = booked(serve(), rounds)
    _c, text = talk(x, text_of(80, 1))
    _good, after = wrong(x, text + text_of(12, 2))
    monkeypatch.setattr(PURGE, "_apply", lambda *_a: 1 / 0)
    idle, x.sched.is_fully_idle = x.sched.is_fully_idle, lambda: False
    said(x, 5)
    assert PURGE.pending() and not x.sched.emptied
    assert talk(x, after + text_of(5, 3), write=False)[0] == 0
    _good, more = wrong(x, text_of(60, 6), write=False)             # (another one meanwhile, of a text nobody had)
    assert known(x, more) == whole(len(more) - 1)
    said(x)
    assert known(x, more) == 0 and not x.sched.emptied
    x.sched.is_fully_idle = idle
    tick(x)
    assert x.sched.emptied == 1 and not PURGE.pending() and x.tree._nan_marks_live == 0
    _c, text = talk(x, text_of(50, 7), write=False)
    assert talk(x, text + text_of(5, 8), write=False)[0] == whole(len(text) - 1)


def test_a_cache_that_cannot_be_emptied_is_said_and_no_more_tried(serve, rounds, monkeypatch, caplog):  # noqa: F811
    x = booked(serve(), rounds)
    _good, after = wrong(x, text_of(80, 1))
    x.sched.flush_cache = lambda: 1 / 0
    with caplog.at_level(logging.ERROR), monkeypatch.context() as m:
        m.setattr(PURGE, "_apply", lambda *_a: 1 / 0)
        said(x, 40)
    assert not PURGE.pending() and sum("RESTART THE SERVER" in r.getMessage() for r in caplog.records) == 1 and len([r for r in caplog.records if r.getMessage().startswith(PURGE.MARK)]) == 2
    assert WS.status()["restart_server"] and "ZeroDivisionError" in WS.status()["why"]
    wrong(x, text_of(60, 5), write=False)                           # (the next one, that goes as it should, brings nothing of it back)
    said(x, 3)
    assert not PURGE.pending() and x.tree._nan_marks_live > 0 and known(x, after) == 0


def test_a_node_somebody_holds_is_asked_for_less_and_less_often(serve, rounds, monkeypatch):  # noqa: F811
    x = booked(serve(), rounds)
    _good, after = wrong(x, text_of(80, 1))
    node = x.tree.end_of(np.array(after), None)
    x.tree.inc_lock_ref(node)
    real, tries = PURGE.drop, []
    monkeypatch.setattr(PURGE, "drop", lambda *a: (tries.append(1), real(*a))[1])
    said(x)
    t0 = time.monotonic()
    for i in range(3000):                                           # (half a minute of rounds)
        PURGE.scheduler_tick(x.sched, now=t0 + i * 0.01)
    assert PURGE.pending() and PURGE.ROUNDS < len(tries) < PURGE.ROUNDS + 45, len(tries)
    PURGE._ST["records"][0]["tries"] = 5000
    PURGE.scheduler_tick(x.sched, now=t0 + 50)
    assert PURGE._ST["empty"] is None and PURGE._ST["records"], "it broke off over its own count"
    x.tree.dec_lock_ref(node)
    PURGE.scheduler_tick(x.sched, now=t0 + 60)
    assert not PURGE.pending() and not x.tree.root_node.children


# ---- beside others ---------------------------------------------------------------------------------------------------------------------------------------------
def test_beside_the_answers_of_others(many, serve, rounds, monkeypatch, tmp_path):  # noqa: F811
    """Three at once. One was computed wrong, one goes on from the first one's text, the third has nothing to do with them."""
    x = many()
    behind(x, monkeypatch, tmp_path / "l3" / "ds41")
    booked(x, rounds)
    over = x._over
    x._over = lambda r: (over(r), setattr(r, "finished_reason", r.finished_reason or FINISH_LENGTH(len(r.output_ids))))
    first = x.asks(text_of(60, 1), 8)
    x.until(lambda: first in x.sched.running_batch.reqs)
    beside = x.asks(text_of(44, 2), 90)
    x.until(lambda: first not in x.sched.running_batch.reqs and beside in x.sched.running_batch.reqs)
    stands = x.asks(list(first.origin_input_ids) + list(first.output_ids) + text_of(3, 3), 90)
    x.until(lambda: stands in x.sched.running_batch.reqs)
    assert stands.cached and beside in x.sched.running_batch.reqs
    found(x, first)
    tick(x)
    assert x.sched.ended == [stands.rid] and beside.to_finish is None, "whoever stands on it ends, nobody else"
    for _ in range(400):
        if not PURGE.pending():
            break
        x.turn()
        tick(x)
    assert not PURGE.pending() and beside in x.sched.running_batch.reqs, "it waits for somebody who has nothing to do with it"
    answered(x)
    assert len(beside.output_ids) == 90
    a, b = x.asks(list(first.origin_input_ids) + text_of(5, 4), 5), x.asks(list(beside.origin_input_ids) + list(beside.output_ids) + text_of(5, 5), 5)
    answered(x)
    assert a.cached == 0 and b.cached == whole(len(beside.origin_input_ids) + 89)


def test_an_answer_that_waits_and_stands_on_it_ends_too(serve, rounds):  # noqa: F811
    """Its first part is out, and came from the wrong rows."""
    x = booked(serve(), rounds)
    _good, after = wrong(x, text_of(80, 1))
    node = x.tree.end_of(np.array(after), None)
    x.tree.inc_lock_ref(node)
    rests = types.SimpleNamespace(rid="rests", last_node=None, finished=lambda: False, to_finish=None)
    fresh = types.SimpleNamespace(rid="fresh", last_node=None, finished=lambda: False, to_finish=None)
    x.sched.waiting_queue[:] = [rests, fresh]
    x.keeper.paused.append([rests, node])
    said(x)
    assert x.sched.ended == ["rests"] and x.sched.waiting_queue == [fresh]
    x.sched.waiting_queue.clear()
    x.keeper.tick(x.sched)
    tick(x)
    assert not PURGE.pending() and not x.keeper.paused
