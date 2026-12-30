# SPDX-License-Identifier: Apache-2.0
"""FORMHP-TWIN-ROOM (qwen-1224): room is lent for what a pass can take in, not for a prompt that waits behind it.

Two prompts of 7 808 and 7 995 rows with the same 7 799 at the beginning, both in the queue: PDFLIP-D-TWIN-PASS put the second one back, and the room was lent for both ("rest for the sum: 15803 rows", 6 080 MiB,
2 304 experts to the CPU, 785 ms). The other way round, two that DO ride together have room for both. Real are the tree, the admission's matcher, the whole hook of the pass and the rule itself; the fit is a
stand-in that writes down what it is asked."""
from __future__ import annotations

import logging
import os
import random
import sys
import types
from array import array

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_formhp_match_again_1224 as M  # noqa: E402  (the server around the real hook)

from flliper.srt import formhp_room_gate as RG  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as H  # noqa: E402
from flliper.srt.managers.schedule_batch import Range  # noqa: E402
from flliper.srt.pdflip import d_twin_pass as tw  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

#: the pair on the device
SHARED, FIRST, SECOND = 7799, 7808, 7995


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D")
    for k in (H.TWIN_ROOM_ENV, H.AGAIN_ENV, tw.ENV, tw.ENV_MIN_TOKENS):
        monkeypatch.delenv(k, raising=False)
    old = dict(H.TWIN_ROOM)
    H.TWIN_ROOM.clear(), H.TWIN_ROOM.update(n=0, rows=0)
    yield
    H.TWIN_ROOM.clear(), H.TWIN_ROOM.update(old)


class Fit(M.Fit):
    """What the pass is asked for: the longest rest, the sum, whether somebody rides behind the first."""

    def __init__(self):
        super().__init__()
        self.sums, self.more = [], []

    def decide(self, forward_ct, first_rem=None, more_waiting=False):
        self.more.append(bool(more_waiting))
        return super().decide(forward_ct, first_rem=first_rem, more_waiting=more_waiting)

    def room(self, rows_fit, remaining, decoding=False, **facts):
        self.sums.append(facts["long_rest"])
        super().room(rows_fit, remaining, decoding=decoding, **facts)


def text(n, own, shared=SHARED):
    return array("q", list(range(1, shared + 1)) + list(range(own, own + n - shared)))


def server(*queue, seats=4, chunked=None):
    srv = M.Server((), seats=seats)
    srv.s._formhp_chunk_fit = Fit()
    srv.s.chunked_req, srv.s.max_prefill_tokens = chunked, 16384
    for r in queue:
        srv.comes(r)
    return srv


def asked(srv):
    """(the first one's rows, somebody rides behind it, the rest the room is asked for) of the coming pass."""
    srv.next_pass()
    f, cr = srv.s._formhp_chunk_fit, srv.s.chunked_req
    longest = max([H_rows(r) for r in srv.s.waiting_queue] + ([len(cr.origin_input_ids) - len(cr.prefix_indices)] if cr is not None else []))
    assert f.rooms[-1] == max(longest, min(f.sums[-1], 16384)), "the pass's own room: the sum, as far as one pass takes it"
    return f.firsts[-1], f.more[-1], f.sums[-1]


def test_two_prompts_with_the_same_beginning_borrow_for_one(caplog):
    srv = server(M.Req(text(FIRST, 500000), "first"), M.Req(text(SECOND, 600000), "second"))
    with caplog.at_level(logging.INFO, logger=H.logger.name):
        first, more, rest = asked(srv)
    assert (first, more) == (FIRST, False)
    assert rest == SECOND, "enough for either of the two alone, not for both"
    assert "rest for the sum" not in caplog.text
    line, = [r.getMessage() for r in caplog.records if "FORMHP-TWIN-ROOM" in r.getMessage()]
    assert "rid=second waits behind rid=first" in line and "7995 rows beside that one's 7808" in line


def test_as_it_was_it_borrowed_for_both(monkeypatch, caplog):
    """"rest for the sum: 15803 rows"."""
    monkeypatch.setenv(H.TWIN_ROOM_ENV, "0")
    with caplog.at_level(logging.INFO, logger=H.logger.name):
        assert asked(server(M.Req(text(FIRST, 500000)), M.Req(text(SECOND, 600000)))) == (FIRST, True, 15803)
    assert "rest for the sum: 15803 rows" in caplog.text


@pytest.mark.parametrize("why", ["another beginning", "its beginning is in the tree", "less than a page in common", "the rule is off", "another group"])
def test_two_that_ride_together_have_room_for_both(monkeypatch, why):
    a, b = M.Req(text(FIRST, 500000), "a"), M.Req(text(SECOND, 600000), "b")
    want = FIRST + SECOND
    srv = server()
    if why == "another beginning":
        b.origin_input_ids = array("q", range(700000, 700000 + SECOND))
    elif why == "less than a page in common":
        b.origin_input_ids = text(SECOND, 600000, shared=63)
    elif why == "the rule is off":
        monkeypatch.setenv(tw.ENV, "0")
    elif why == "another group":
        monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "P")
    else:
        srv.reads(M.Req(text(SHARED + 1, 900000)))
        want = (FIRST - SHARED) + (SECOND - SHARED)
    srv.comes(a), srv.comes(b)
    first, more, rest = asked(srv)
    assert more is True and rest == want
    if why in ("another beginning", "its beginning is in the tree", "less than a page in common"):         # the rule itself says so
        start = FIRST - first
        a.extend_range = Range(start, FIRST)
        assert tw.waits(b, SECOND - H_rows(b), [a]) is False


def H_rows(req):
    from flliper.srt.formhp_chunk_fit import uncached_rows

    return uncached_rows(req)


def test_a_third_with_a_beginning_of_its_own_counts_beside_the_two():
    c = M.Req(array("q", range(700000, 701000)), "c")
    srv = server(M.Req(text(FIRST, 500000)), M.Req(text(SECOND, 600000)), c)
    assert asked(srv) == (FIRST, True, SECOND + 1000)
    assert H.pass_more_rows(srv.s) == [SECOND, 1000] and H.pass_more_rows(srv.s, H.twins_behind(srv.s)) == [1000]
    assert asked(server(M.Req(text(FIRST, 500000)), M.Req(text(SECOND, 600000)), c, seats=2)) == (FIRST, False, SECOND)
    three = server(*[M.Req(text(SECOND, 500000 + 10000 * k)) for k in range(3)], seats=2)
    assert len(H.twins_behind(three.s)) == 1, "nobody speaks of one no seat is free for"


@pytest.mark.parametrize("own, waits", [(6400, True), (4096, True), (4064, False), (2048, False)])
def test_behind_a_long_prompts_piece(own, waits):
    """The long prompt goes on at 4 096: who shares what it reads now waits, who parted from it before rides."""
    long_ids = array("q", range(1, 60001))
    long_ = M.Req(long_ids, "long")
    long_.prefix_indices = torch.arange(4096)
    other = M.Req(array("q", list(range(1, own + 65)) + list(range(800000, 803000))), "other")
    srv = server(other, chunked=long_)
    first, more, rest = asked(srv)
    assert first == 60000 - 4096 and more is (not waits)
    n = len(other.origin_input_ids)
    long_.extend_range = Range(4096, 4096 + 64)
    assert tw.waits(other, 0, [long_]) is waits
    assert rest == (60000 - 4096) + (0 if waits else n)


def test_one_kept_out_by_the_gate_leaves_the_other_whole(monkeypatch):
    """The first of the two will not be admitted (the gate knows): the second is read in its place, and a third beside it."""
    a, b, c = M.Req(text(FIRST, 500000), "a"), M.Req(text(SECOND, 600000), "b"), M.Req(array("q", range(700000, 701000)), "c")
    srv = server(a, b, c)
    monkeypatch.setattr(RG, "blocks", lambda gate, sched, req, count=True: "memo" if req is a else None)
    monkeypatch.setattr(RG, "pass_begin", lambda sched: types.SimpleNamespace(n_short=0))
    monkeypatch.setattr(RG, "note_grow", lambda *a: None)
    assert asked(srv)[2] == SECOND + 1000


def test_a_request_that_was_written_to_before_counts_whole():
    b = M.Req(text(SECOND, 600000), "b")
    b.output_ids = array("q", [5, 6])
    assert asked(server(M.Req(text(FIRST, 500000)), b)) == (FIRST, True, FIRST + SECOND + 2)          # (and what was written is read with it)


def test_it_never_leaves_out_one_the_adder_takes():
    """Whatever the queue, the matches and the width: whom the forecast leaves out, the rule puts back -- and nearly everybody the rule puts back is left out."""
    rng, left_out, put_back = random.Random(1224), 0, 0
    for _ in range(3000):
        shared = rng.choice((0, 40, 64, 100, 640, 1500))
        ids_a = list(range(shared)) + [10_000 + i for i in range(rng.choice((1, 64, 700)))]
        ids_b = list(range(shared)) + [20_000 + i for i in range(rng.choice((1, 64, 700)))]
        a = types.SimpleNamespace(rid="a", extra_key=None, full_untruncated_fill_ids=ids_a, output_ids=[])
        b = types.SimpleNamespace(rid="b", extra_key=rng.choice((None, None, None, "img")), full_untruncated_fill_ids=ids_b, output_ids=[])
        at_a = min(rng.choice((0, 0, 64, 640)), len(ids_a) - 1)
        at_b = min(rng.choice((0, at_a, 64, 640)), len(ids_b) - 1)
        i = tw.put_back_for_sure(b, at_b, [(a, at_a, len(ids_a) - at_a)], 64)
        verdicts = []
        for width in (64, 128, 640, 8192):
            a.extend_range, a.mamba_branching_seqlen = Range(at_a, at_a + min(width, len(ids_a) - at_a)), 1
            verdicts.append(tw.waits(b, at_b, [a]))
        left_out += i is not None
        put_back += all(verdicts)
        assert i is None or all(verdicts), (shared, at_a, at_b, len(ids_a), len(ids_b))
    assert left_out > 300 and left_out >= 0.8 * put_back, (left_out, put_back)


def test_many_with_one_beginning_are_compared_once_each(monkeypatch):
    """Eight sessions with the same 100 000 tokens: one compare per waiting request, not a search."""
    calls = []
    monkeypatch.setattr(tw, "_same", lambda a, b, n, real=tw._same: calls.append(n) or real(a, b, n))
    srv = server(*[M.Req(text(100_500, 500000 + 1000 * k, shared=100_000), f"r{k}") for k in range(8)], seats=8)
    assert len(H.twins_behind(srv.s)) == 7 and calls == [64] * 7


def test_a_failure_counts_everybody_whole_and_is_named_once(monkeypatch, caplog):
    monkeypatch.setattr(tw, "put_back_for_sure", lambda *a: 1 / 0)
    srv = server(M.Req(text(FIRST, 500000)), M.Req(text(SECOND, 600000)))
    with caplog.at_level(logging.WARNING, logger=H.logger.name):
        assert asked(srv) == (FIRST, True, 15803)
        asked(srv)
    assert len([r for r in caplog.records if "FORMHP-TWIN-ROOM failed" in r.getMessage()]) == 1
