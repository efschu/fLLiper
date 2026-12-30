# SPDX-License-Identifier: Apache-2.0
"""formhp-pfjoin-1106 (item 13a): while ONE request's chunk continuation fills the whole width, the small requests waiting for a
free seat get their rows reserved out of that width and run in the same pass. 81.5 % of the agents' wait (090735) sat on the pass phases of one request's series
with a decode seat free; reqs=1 in 76-89 % of the passes."""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "managers"))

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as CF  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as H  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

WIDTH = 16384
A_MS, B_MS_PER_ROW = 744.0, 0.121   # the ChunkFit line of formb154: a = 744 ms, 121 ms per 1k rows -> small = a / b = 6149 rows


def _req(new: int, cached: int = 0, rid=None):
    return types.SimpleNamespace(origin_input_ids=list(range(cached + new)), prefix_indices=list(range(cached)), rid=rid or f"r{new}")


def _sched(queue, rest=100_000, seats=1, detached=True):
    cr = _req(rest, cached=0, rid="big")
    s = types.SimpleNamespace(waiting_queue=queue, chunked_req=cr, page_size=64, _formhp_chunk_fit=object(),
                              running_batch=types.SimpleNamespace(reqs=[object()] * 5))
    s.get_num_allocatable_reqs = lambda bs: seats
    return s


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PF_JOIN", raising=False)
    monkeypatch.setattr(CF, "chunk_line", lambda points=None: (A_MS, B_MS_PER_ROW))
    monkeypatch.setattr(H, "host_is_detached", lambda: True)
    monkeypatch.setattr(CF, "uncached_rows", lambda r: len(r.origin_input_ids) - len(r.prefix_indices))
    H.PF_JOIN.update({"passes": 0, "reserved_rows": 0, "reserved_reqs": 0, "joined_reqs": 0, "joined_passes": 0, "unused_passes": 0,
                      "skipped": {}, "t": -1e9, "armed": 0})


def test_the_small_request_waiting_for_the_free_seat_gets_its_rows_reserved():
    s = _sched([_req(211, cached=85_000)])           # the 230dy agent pass: 211 tokens on an 85k prefix
    r = H.pass_join_reserve(s, WIDTH)
    assert r == 256 and r % 64 == 0                  # page-ceiled
    assert H.PF_JOIN["passes"] == 1 and H.PF_JOIN["reserved_reqs"] == 1


def test_only_the_seatable_prefix_of_small_requests_counts_and_a_big_one_ends_it():
    q = [_req(300, 1000), _req(400, 1000), _req(9000, 0), _req(100, 0)]
    assert H.pass_join_reserve(_sched(q, seats=3), WIDTH) == 320 + 448      # the two small ones; the 9000-row one ends the prefix
    assert H.pass_join_reserve(_sched(q, seats=1), WIDTH) == 320            # one free seat: one request
    assert H.pass_join_reserve(_sched([_req(9000, 0), _req(100, 0)], seats=3), WIDTH) == 0


def test_no_reserve_when_nothing_to_reserve_for_or_the_rest_fits_or_unmeasured_or_off(monkeypatch):
    assert H.pass_join_reserve(_sched([]), WIDTH) == 0
    assert H.pass_join_reserve(_sched([_req(200)], rest=5000), WIDTH) == 0           # the continuation's rest fits: room is left anyway
    assert H.pass_join_reserve(_sched([_req(200)], seats=0), WIDTH) == 0
    monkeypatch.setattr(CF, "chunk_line", lambda points=None: None)
    assert H.pass_join_reserve(_sched([_req(200)]), WIDTH) == 0                       # fixed cost unmeasured
    monkeypatch.setattr(CF, "chunk_line", lambda points=None: (A_MS, B_MS_PER_ROW))
    monkeypatch.setenv("FLLIPER_FORMHP_PF_JOIN", "0")
    assert H.pass_join_reserve(_sched([_req(200)]), WIDTH) == 0
    assert {"rest_fits", "no_seat", "fixed_cost_unmeasured"} <= set(H.PF_JOIN["skipped"])


def test_not_outside_a_world_of_one(monkeypatch):
    monkeypatch.setattr(H, "host_is_detached", lambda: False)
    assert H.pass_join_reserve(_sched([_req(200)]), WIDTH) == 0


def test_the_reserve_is_bounded_by_the_measured_fixed_cost_and_half_the_width():
    q = [_req(2000, 0), _req(2000, 0), _req(2000, 0), _req(2000, 0)]                  # 4 x 2048 pages > a/b = 6149 rows
    assert H.pass_join_reserve(_sched(q, seats=6), WIDTH) == 2048 * 3                 # the fourth would pass the fixed-cost rows (6144 + 2048 > 6149)
    assert H.pass_join_reserve(_sched([_req(2000, 0)], seats=6), 2048) <= 1024        # never more than half a narrow width


def _server_args():
    from flliper.srt.server_args import ServerArgs, set_global_server_args_for_scheduler

    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))


def test_the_adder_cuts_the_continuation_by_the_reserve_and_leaves_it_to_the_newcomers():
    import test_nf_form_a_chunk_width_follow_h105f as T

    _server_args()

    adder_a, req_a = T._plan(T.HOST_FUNDABLE)
    base = (req_a.extend_range.start, req_a.extend_range.end)
    adder_b = T._adder(T.HOST_FUNDABLE)
    adder_b.join_reserve = 512
    req_b = T._chunked_req()
    adder_b.add_chunked_req(req_b)
    assert (req_b.extend_range.start, req_b.extend_range.end) == (base[0], base[1] - 512)
    assert int(adder_b.rem_chunk_tokens) == int(adder_a.rem_chunk_tokens) + 512       # the reserved rows stay in the pass's budget
    adder_c = T._adder(T.HOST_FUNDABLE)
    adder_c.join_reserve = 10 ** 9                                                    # a reserve that would leave no page: ignored
    req_c = T._chunked_req()
    adder_c.add_chunked_req(req_c)
    assert (req_c.extend_range.start, req_c.extend_range.end) == base


def test_danger_a_reserve_the_adder_ignores_goes_red():
    """Mutant: the adder drops join_reserve -> the continuation takes the whole width and the newcomers get nothing."""
    import test_nf_form_a_chunk_width_follow_h105f as T

    _server_args()
    adder = T._adder(T.HOST_FUNDABLE)
    adder.join_reserve = 0                                                            # what the mutant makes of any reserve
    req = T._chunked_req()
    adder.add_chunked_req(req)
    with pytest.raises(AssertionError):
        assert req.extend_range.end == T.CHUNK_START + T.REM_CHUNK - 512


def test_the_standing_line_counts_joined_and_unused_passes(caplog):
    import logging

    H.PF_JOIN["armed"] = 1
    H.PF_JOIN["passes"] = 2
    with caplog.at_level(logging.INFO, logger=H.logger.name):
        H.pf_join_pass_done(3, 16000, now=1000.0)           # a reserved pass that carried 3 requests: 2 joined the continuation
        H.PF_JOIN["armed"] = 1
        H.pf_join_pass_done(1, 16000, now=1100.0)           # a reserved pass nobody joined
    txt = " ".join(r.getMessage() for r in caplog.records)
    assert "FORMHP-PF-JOIN passes_with_reserve=2" in txt and "joined_reqs=2 joined_passes=1 unused_passes=1" in txt
