# SPDX-License-Identifier: Apache-2.0
"""main-1224 (FORMHP-MATCH-AGAIN, the lend's side): what the lent expert rows give back for a prompt that waits is priced by what the prompt has to READ. The round tick asks for that price in front of the pass's
width, where a request that has just come has no match with the tree yet and one that waited behind another's pass has an old one.

Real are the lend (``LendRows``, its tick and its give-back), the tree, the matcher and the hooks; the exchange's driver and the price per row are stand-ins (one MiB for 64 rows)."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
from test_formhp_k48_lend_partial_1221 import MIB, _Drv, lend  # noqa: F401 -- 32 lent levels of 2 MiB in a post of 64, an expert on each
from test_formhp_match_again_1224 import BIG, SHARED, SHORT, Req, Server, text

from flliper.srt import formhp_chunk_fit as cf
from flliper.srt import formhp_lend_rows as LR
from flliper.srt import formhp_scheduler_hooks as H
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

NEW = SHORT - SHARED                     # 240 rows, 256 in whole pages
PRICE = 256 / 64
KEEPS = int((64 - PRICE) // 2)           # what the post carries beside such a pass


@pytest.fixture
def srv(monkeypatch):
    monkeypatch.setattr(cf, "effective_need_bytes", lambda rows, sample, mib_per_row=None, fit=None: int(rows) * MIB // 64)
    monkeypatch.delenv(H.AGAIN_ENV, raising=False)
    old = dict(H.HEAD_MATCH)
    H.HEAD_MATCH.clear(), H.HEAD_MATCH.update(made=0, ms=0.0, failed=0, said=False)
    s = Server(seats=1)
    f = s.s._formhp_chunk_fit
    f.cap, f.sample, f.demand_mib_per_row, f.demand_fit, f.run_need = 4096, None, None, lambda: None, lambda rows, eff, first, hull: (eff, "")
    s.s.max_running_requests = 2
    s.drv = _Drv()
    monkeypatch.setattr(H, "_armed_exchange_driver", lambda: s.drv)
    s.looks, real = [], s.s.tree_cache.match_prefix
    s.s.tree_cache.match_prefix = lambda *a, **k: s.looks.append(1) or real(*a, **k)
    yield s
    H.HEAD_MATCH.clear(), H.HEAD_MATCH.update(old)


def test_a_follow_up_takes_back_what_its_new_tokens_need(srv, lend):
    """A server that matches nobody at arrival (no storage behind the tree): the tick is the first to ask."""
    srv.reads(Req(text(BIG, 900000)))
    follow = Req(text(SHORT, 500000))
    srv.s.waiting_queue.append(follow)
    H._lend_tick(True, srv.s)
    assert cf.uncached_rows(follow) == NEW and lend.keep_target == KEEPS == 30
    assert [m[1] for m in srv.drv.flips[-1]] == [130, 131], "the experts of the two levels above it"


def test_one_that_waited_while_its_beginning_was_read(srv, lend):
    waited = srv.comes(Req(text(SHORT, 500000)))
    srv.reads(Req(text(BIG, 900000)))
    H._lend_tick(True, srv.s)
    assert cf.uncached_rows(waited) == NEW and len(srv.drv.flips[-1]) == 2


def test_as_it_was_every_level_went_back(srv, lend, monkeypatch):
    monkeypatch.setenv(H.AGAIN_ENV, "0")
    srv.reads(Req(text(BIG, 900000)))
    srv.s.waiting_queue.append(Req(text(SHORT, 500000)))
    H._lend_tick(True, srv.s)
    assert not srv.looks and len(srv.drv.flips[-1]) == 32, "4 096 rows, 64 MiB: the whole post"


def test_a_prompt_that_is_new_still_gets_its_room(srv, lend):
    srv.reads(Req(text(BIG, 900000)))
    srv.s.waiting_queue.append(Req(text(SHORT, 500000)[::-1]))
    H._lend_tick(True, srv.s)
    assert len(srv.drv.flips[-1]) == 32


def test_without_a_free_seat_the_first_in_the_queue_is_looked_at_once(srv, lend):
    """The tick comes every round while a third conversation waits for one of two seats."""
    srv.s.get_num_allocatable_reqs = lambda bs: 0
    srv.reads(Req(text(BIG, 900000)))
    srv.s.waiting_queue.append(Req(text(SHORT, 500000)))
    for _ in range(5):
        srv.s.forward_ct += 1
        H._lend_tick(True, srv.s)
    assert len(srv.looks) == 1 and lend.keep_target == KEEPS


def test_nothing_is_looked_up_where_nothing_waits_or_nothing_is_lent(srv, lend):
    srv.reads(Req(text(BIG, 900000)))
    H._lend_tick(False, srv.s)
    LR.reset_for_tests()
    srv.s.waiting_queue.append(Req(text(SHORT, 500000)))
    H._lend_tick(True, srv.s)
    assert not srv.looks
