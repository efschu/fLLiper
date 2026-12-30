# SPDX-License-Identifier: Apache-2.0
"""formhp-lever5-1102: the serial host collect resolves its per-call geometry ONCE per chunk, not once per seat.

Source: row 5 + -- dense host Python between the MoE windows is
on the critical chain under concurrent bs6 seats (other_ms 636 -> 1040 per ~8.9k chunk). HEAD on this boot's line: the serial
collect_chunk loop re-ran ``sorted(g.peers)``, ``g.partial_dtype``, ``g.peer_part_consumed_flag`` INSIDE the per-seat loop
(measured counts per collect on HEAD: partial_dtype 2, peer_part_consumed_flag 2 for two seats). The edit computes them once
per call before the loop (pull-only lookups stay lazy in the branch) and caches the seat order. Bit-identical by construction:
same slice view, same dtypes, same seat order, same adds, same consumed-flag writes -- pinned below by comparing the collected
total against the sequential reference add and against HEAD's counts (HEAD: 2/2, edit: 1/1).
"""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_exchange_1025 as wp4  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=6, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001 -- plain pytest run outside the CI harness
    pass


def _counted_geo():
    cnt = {"pd": 0, "ipf": 0, "cf": 0}
    g = wp4._geo()
    gg = types.SimpleNamespace()
    for n in dir(g):
        if not n.startswith("_"):
            setattr(gg, n, getattr(g, n))

    def wrap_factory(key, name):
        orig = getattr(g, name)

        def wrap(*a, **k):
            cnt[key] += 1
            return orig(*a, **k)

        return wrap

    for key, name in (("pd", "partial_dtype"), ("ipf", "is_prefill_window"), ("cf", "peer_part_consumed_flag")):
        setattr(gg, name, wrap_factory(key, name))
    return gg, cnt


def _one_collect():
    """One decode window, two seats, one chunk: returns (counts, total, expected)."""
    gg, cnt = _counted_geo()
    _fabric, _transports, ex = wp4._make(gg, "put")
    h, ids, w = wp4._request()
    ex[wp4.HOST].send_request(h, ids, w, 7, 11, deadline_s=10.0)
    partials = {}
    for peer in (wp4.P1, wp4.P2):
        hr, ir, wr, n = ex[peer].await_request(7, 11, 0, deadline_s=10.0)
        partials[peer] = hr.to(torch.float32) * (0.5 * peer)
        assert ex[peer].send_partial(partials[peer], 7, 11, 0, 1, deadline_s=10.0) is None
    cnt.update(pd=0, ipf=0, cf=0)  # count the COLLECT only
    host_partial = torch.full((wp4.ROWS, wp4.HIDDEN), 0.25, dtype=torch.float32)
    total = ex[wp4.HOST].collect_partials(7, 11, host_partial, 1, deadline_s=10.0)
    expected = host_partial + partials[wp4.P1] + partials[wp4.P2]
    return cnt, total, expected


import torch  # noqa: E402


def test_geometry_helpers_resolve_once_per_chunk_not_per_seat():
    cnt, total, expected = _one_collect()
    assert torch.equal(total, expected)  # bit-identical accumulation (seat order kept)
    # TWO seats share ONE chunk: every per-call helper is read once for the chunk. HEAD read them per seat (pd 2 / cf 2).
    assert cnt["pd"] == 1
    assert cnt["cf"] == 1
    assert cnt["ipf"] == 1  # HEAD also called this once for the push path (short-circuits): pinned, not improved


def test_seat_order_is_cached_and_ascending():
    gg, _cnt = _counted_geo()
    _fabric, _transports, ex = wp4._make(gg, "put")
    host = ex[wp4.HOST]
    first = host._seat_order()
    second = host._seat_order()
    assert first is second  # one sorted() for the life of the exchange (membership unchanged)
    assert first == sorted(gg.peers)
