# SPDX-License-Identifier: Apache-2.0
"""formhp-roomseat-1027: the chunk room is lent only for a request the adder can seat in this pass.

formb117 (61fcd98d1e): a queued prompt with 18276 rows to prefill (rid f4493c7c, admitted only
 by "PDFLIP X-GATE ... verdict=admit") made every prefill pass lend the room -- "give 3940 MiB (was 572) for a
16384-row chunk (fits 576, remaining 18276)", grow 133->103 slots/layer, 1344 experts demoted (~250 ms) -- while the adder
took the shorter cached turns ahead of it in priority order into the one free seat (#new-token 576 / 512 / 1203 / 1531);
the round tick then gave the room back (shrink + fill 1392 experts, ~350 ms). 70 grow/shrink/fill per minute, 7.7 s of
the scheduler's minute at bs6.

Pinned here (CPU only, one file, plain pytest):
  (1) a long request behind the seated ones lends no room; at the head it does;
  (2) no free seat: no room for the queue; the running chunk still counts;
  (3) switch off / unreadable seat count: every waiting request counts (the earlier behaviour);
  (4) defaults on.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import types

import pytest

from flliper.srt import formhp_scheduler_hooks as H
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_ROOM_SEATED", raising=False)


class _Fit:
    cap, page = 16384, 64

    def __init__(self):
        self.asked = []
        self.last_room_grow = False

    def decide(self, forward_ct: int, first_rem=None, more_waiting=False) -> int:
        return 576

    def room(self, rows_fit: int, remaining: int, decoding: bool = False, **_facts) -> None:
        self.asked.append(remaining)


def _req(new: int, cached: int = 0):
    return types.SimpleNamespace(origin_input_ids=list(range(cached + new)), prefix_indices=list(range(cached)))


def _sched(queue, seats: int, running: int = 5, chunked=None):
    s = types.SimpleNamespace(_formhp_chunk_fit=_Fit(), forward_ct=7, chunked_req=chunked, waiting_queue=queue,
                              page_size=64, running_batch=types.SimpleNamespace(reqs=[object()] * running))
    s.get_num_allocatable_reqs = lambda bs: seats
    return s


def test_formb117_a_long_prompt_behind_the_seated_turn_lends_no_room():
    # one free seat, the cached 576-row turn first in priority order, the 18276-row prompt second
    s = _sched([_req(576, 34176), _req(18276, 18880)], seats=1)
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked == [576]
    # it reaches the head: the room is lent for it
    s = _sched([_req(18276, 18880), _req(576, 34176)], seats=1)
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked == [18276]


def test_no_free_seat_no_room_for_the_queue_the_running_chunk_counts():
    s = _sched([_req(18276)], seats=0)
    assert H.room_seats(s) == 0
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked == [0]
    s = _sched([_req(18276)], seats=0, chunked=_req(9000, 9000))
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked == [9000]


def test_switch_off_and_unreadable_count_every_waiting_request(monkeypatch):
    q = [_req(576), _req(18276)]
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_SEATED", "0")
    assert H.room_seats(_sched(q, seats=1)) == 2
    monkeypatch.delenv("FLLIPER_FORMHP_ROOM_SEATED")
    s = _sched(q, seats=1)
    del s.get_num_allocatable_reqs
    assert H.room_seats(s) == 2
    assert H.room_seats(_sched(q, seats=9)) == 2  # never more than the queue


def test_defaults_on():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_ROOM_SEATED.get()
