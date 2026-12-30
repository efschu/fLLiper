# SPDX-License-Identifier: Apache-2.0
"""FORMHP-MATCH-AGAIN (qwen-1224): two requests at once with the same beginning, the short one comes before the beginning is in the tree. Its loan and its width are decided by
what the tree holds when its turn has come -- in both directions, and for whoever waits behind it.

Real are the tree (``RadixCache``), the matcher of the admission, the whole hook of the pass (``chunk_fit_width``) and the server's own queue method; the fit is a stand-in that writes down what it is asked for."""
from __future__ import annotations

import logging
import os
import types
from array import array

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_chunk_fit as cf
from flliper.srt import formhp_scheduler_hooks as H
from flliper.srt.managers.schedule_policy import match_prefix_for_req
from flliper.srt.mem_cache.base_prefix_cache import InsertParams
from flliper.srt.mem_cache.radix_cache import RadixCache, RadixKey
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

#: the figures of one such pair: the large prompt, and the short one behind the same beginning
SHARED, BIG, SHORT = 7488, 7563, 7728


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(H.AGAIN_ENV, raising=False)
    old = dict(H.HEAD_MATCH)
    H.HEAD_MATCH.clear(), H.HEAD_MATCH.update(made=0, ms=0.0, failed=0, said=False)
    yield
    H.HEAD_MATCH.clear(), H.HEAD_MATCH.update(old)


class Fit:
    cap, page = 16384, 64

    def __init__(self):
        self.rooms, self.firsts, self.last_room_grow = [], [], False

    def decide(self, forward_ct, first_rem=None, more_waiting=False):
        self.firsts.append(first_rem)
        return 640

    def room(self, rows_fit, remaining, decoding=False, **_facts):
        self.rooms.append(remaining)


class Req:
    def __init__(self, tokens, rid="r"):
        self.rid, self.origin_input_ids, self.output_ids, self.extra_key = rid, tokens, array("q"), None
        self.prefix_indices = torch.empty((0,), dtype=torch.int64)
        self.last_node = self.last_host_node = self.best_match_node = self.mamba_branching_seqlen = None
        self.host_hit_length = self.num_matched_prefix_tokens = 0

    def _compute_max_prefix_len(self, n):
        return max(0, int(n) - 1)


def text(n, own):
    """``n`` tokens, the first SHARED of them everybody's."""
    return array("q", list(range(1, SHARED + 1)) + list(range(own, own + n - SHARED)))


class Server:
    def __init__(self, queue=(), seats=4):
        self.s = types.SimpleNamespace(_formhp_chunk_fit=Fit(), forward_ct=7, chunked_req=None, waiting_queue=[], page_size=64, running_batch=types.SimpleNamespace(reqs=[object()]), tree_cache=RadixCache.create_simulated())
        self.s.get_num_allocatable_reqs = lambda bs: seats
        for r in queue:
            self.comes(r)

    def comes(self, req):
        """What the queue does: the match of the arrival, and its time beside it."""
        req._formhp_matched_at = H.match_stamp(self.s)
        match_prefix_for_req(self.s.tree_cache, req, include_req=True)
        self.s.waiting_queue.append(req)
        return req

    def reads(self, req):
        """Another request's pass: its text is in the tree."""
        n = len(req.origin_input_ids)
        self.s.tree_cache.insert(InsertParams(key=RadixKey(token_ids=req.origin_input_ids, extra_key=None), value=torch.arange(n, dtype=torch.int64)))
        self.s.forward_ct += 1

    def next_pass(self):
        H.chunk_fit_width(self.s, 16384)
        return self.s._formhp_chunk_fit.firsts[-1], self.s._formhp_chunk_fit.rooms[-1]


def test_the_short_one_borrows_for_what_it_has_to_read(caplog):
    srv = Server()
    short = srv.comes(Req(text(SHORT, 500000), "short"))
    assert cf.uncached_rows(short) == SHORT
    srv.reads(Req(text(BIG, 900000)))
    with caplog.at_level(logging.INFO, logger=H.logger.name):
        first, room = srv.next_pass()
    assert (first, room) == (SHORT - SHARED, SHORT - SHARED) == (240, 240)
    line, = [r.getMessage() for r in caplog.records if "FORMHP-MATCH-AGAIN" in r.getMessage()]
    assert "240 rows to read, by the match of its arrival 7728" in line and "brought the beginning into the tree" in line


def test_as_it_was_it_borrowed_for_the_whole_text(monkeypatch):
    """"for a 7744-row chunk (fits 640, remaining 7728)", computed 240."""
    monkeypatch.setenv(H.AGAIN_ENV, "0")
    srv = Server([Req(text(SHORT, 500000))])
    srv.reads(Req(text(BIG, 900000)))
    assert srv.next_pass() == (SHORT, SHORT)


def test_a_beginning_that_has_left_the_tree_is_borrowed_for(caplog):
    srv = Server()
    srv.reads(Req(text(BIG, 900000)))
    short = srv.comes(Req(text(SHORT, 500000)))
    assert cf.uncached_rows(short) == SHORT - SHARED
    srv.s.tree_cache.reset()
    srv.s.forward_ct += 1
    with caplog.at_level(logging.INFO, logger=H.logger.name):
        assert srv.next_pass() == (SHORT, SHORT)
    assert "part of the beginning has left the tree since" in caplog.text


def test_everybody_who_can_be_seated_is_looked_at_and_nobody_else():
    waiting = [Req(text(SHARED + 100 * k, 500000 + 10000 * k)) for k in (1, 2, 3)]
    srv = Server(waiting, seats=2)
    srv.reads(Req(text(BIG, 900000)))
    first, room = srv.next_pass()
    assert first == 100 and [cf.uncached_rows(r) for r in waiting] == [100, 200, SHARED + 300]
    assert room <= 100 + 200


def test_a_request_never_matched_is_matched_behind_the_head_too():
    srv = Server([Req(text(SHORT, 500000))])
    behind = Req(text(SHORT, 600000))
    srv.s.waiting_queue.append(behind)                                      # (a server without the cache's storage: the queue makes no match)
    srv.reads(Req(text(BIG, 900000)))
    srv.next_pass()
    assert cf.uncached_rows(behind) == SHORT - SHARED


def test_nothing_is_done_twice():
    srv = Server([Req(text(SHORT, 500000))])
    looks = []
    real = srv.s.tree_cache.match_prefix
    srv.s.tree_cache.match_prefix = lambda *a, **k: looks.append(1) or real(*a, **k)
    srv.next_pass()
    assert not looks, "nothing ran since it came: its match is of now"
    srv.reads(Req(text(BIG, 900000)))
    srv.next_pass(), srv.next_pass()
    assert len(looks) == 1
    fresh = Server()
    fresh.s.tree_cache.match_prefix = lambda *a, **k: looks.append(2) or real(*a, **k)
    fresh.s.waiting_queue.append(Req(text(SHORT, 500000)))
    fresh.next_pass()
    assert looks.count(2) == 1, "the head that never had a match gets one, not two"


def test_rounds_of_the_decode_run_count_like_a_forward():
    srv = Server()
    srv.s._cxxrun = types.SimpleNamespace(rounds=100)
    short = srv.comes(Req(text(SHORT, 500000)))
    srv.s.tree_cache.insert(InsertParams(key=RadixKey(token_ids=text(BIG, 900000), extra_key=None), value=torch.arange(BIG, dtype=torch.int64)))
    srv.s._cxxrun.rounds = 101                                              # (a request ended inside the RUN: no forward of the scheduler's own)
    assert srv.next_pass()[0] == 240 == cf.uncached_rows(short)


def test_who_came_while_the_pass_ran_that_reads_its_beginning():
    """R2z's own case: the pass had been launched when it came, so no forward runs between its match and its plan -- the pass's result was taken in, that is all. All 14 pairs of 25.12. were sized for the whole
    text ("CHUNK-EVEN rest=7988", 760 MiB of experts lent on top) and read 64 to 251 tokens."""
    srv = Server()
    big = Req(text(BIG, 900000))
    srv.s.result_queue = [("the pass that reads big", None)]
    short = srv.comes(Req(text(SHORT, 500000)))
    assert cf.uncached_rows(short) == SHORT
    srv.s.result_queue.clear()
    srv.reads(big)
    srv.s.forward_ct -= 1                                                   # (it was launched, and counted, before the short one came)
    assert srv.next_pass() == (SHORT - SHARED, SHORT - SHARED)


def test_who_came_while_a_piece_of_a_long_prompt_was_read():
    """The piece enters the tree in front of the next plan, its result may still be under way: what is in the tree of the half-read prompt has grown."""
    srv = Server()
    long = Req(text(3 * SHARED, 900000), "long")
    srv.s.chunked_req, srv.s.result_queue = long, [("its piece", None)]
    short = srv.comes(Req(text(SHORT, 500000)))
    srv.s.tree_cache.insert(InsertParams(key=RadixKey(token_ids=long.origin_input_ids[:SHARED + 512], extra_key=None), value=torch.arange(SHARED + 512, dtype=torch.int64)))
    long.prefix_indices = torch.arange(SHARED + 512, dtype=torch.int64)
    assert H.match_again(srv.s) == 1 and cf.uncached_rows(short) == SHORT - SHARED
    assert H.match_again(srv.s) == 0


SPAN = {"_prefetch_span_tokens": 4096, "_prefetch_registered_prefix_len": 0}            # stamped at the arrival, never taken back


def _read(hit):
    """A read in the tree's own register, ``hit`` = what the store said it holds (None: it has not answered)."""
    from flliper.srt.mem_cache.unified_radix_cache import _OngoingPrefetch

    return _OngoingPrefetch(**{f: types.SimpleNamespace(probed_hit_tokens=hit) if f == "operation" else None for f in _OngoingPrefetch._fields})


@pytest.mark.parametrize("on_its_way, reads", [(SPAN, {"r": _read(None)}), (SPAN, {"r": _read(4096)}), ({**SPAN, "prefetch_deferred": object()}, {}), ({"_prefetch_owed": True}, {}), ({"_l3d_depth": 4096}, {})])
def test_a_beginning_on_its_way_from_the_disk_is_left_alone(on_its_way, reads):
    srv = Server()
    srv.s.tree_cache.ongoing_prefetch = reads
    short = srv.comes(Req(text(SHORT, 500000)))
    for k, v in on_its_way.items():
        setattr(short, k, v)
    srv.reads(Req(text(BIG, 900000)))
    H.match_again(srv.s)
    assert short.last_node is not None and len(short.prefix_indices) == 0


@pytest.mark.parametrize("reads", [{}, {"another": _read(4096)}, {"r": _read(0)}], ids=["over", "another one's", "the store has nothing of it"])
def test_a_read_that_brings_nothing_more_holds_nobody(reads):
    """With a store behind the cache every request asks it at its arrival. The first question of a conversation hears "nothing there" -- and is matched again like any other when its turn comes."""
    srv = Server()
    srv.s.tree_cache.ongoing_prefetch = reads
    short = srv.comes(Req(text(SHORT, 500000)))
    for k, v in SPAN.items():
        setattr(short, k, v)
    srv.reads(Req(text(BIG, 900000)))
    assert H.match_again(srv.s) == 1 and len(short.prefix_indices) == SHARED


def test_a_tree_that_fails_leaves_the_old_figure_and_says_so_once(caplog):
    srv = Server([Req(text(SHORT, 500000)), Req(text(SHORT, 600000))])
    srv.s.forward_ct += 1
    srv.s.tree_cache = types.SimpleNamespace(match_prefix=lambda *a, **k: 1 / 0, swa_reprefill_tail_tokens=lambda: 0)
    with caplog.at_level(logging.WARNING, logger=H.logger.name):
        assert srv.next_pass() == (SHORT, 2 * SHORT) or srv.next_pass()[0] == SHORT
        srv.next_pass()
    assert len([r for r in caplog.records if "FORMHP-MATCH-AGAIN failed" in r.getMessage()]) == 1


def test_the_queue_notes_when_it_matched():
    """The scheduler's own method: the note stands before the arrival's match, a tree that knows itself whether anything has changed is asked for it; a request that comes back into the queue has none."""
    from flliper.srt.managers import scheduler as S

    class Stop(Exception):
        pass

    class Sched:
        _formhp_solo, forward_ct, chunked_req, result_queue = True, 41, None, ("a pass under way",)
        def __init__(self, tree): self.tree_cache = tree
        def _set_or_validate_priority(self, req): return True
        def __getattr__(self, name): raise Stop(name)

    counts, says = types.SimpleNamespace(), types.SimpleNamespace(changed=lambda: ("the tree", 7))
    for tree, back, want in ((counts, False, (41, 0, 1, 0)), (says, False, ("the tree", 7)), (counts, True, None), (says, True, None)):
        req = types.SimpleNamespace(rid="x", _formhp_matched_at="old", origin_input_ids=[1])
        with pytest.raises(Exception):
            S.Scheduler._add_request_to_queue(Sched(tree), req, is_retracted=back)
        assert req._formhp_matched_at == want
