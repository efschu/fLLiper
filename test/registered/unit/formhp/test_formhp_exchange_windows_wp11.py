"""WP11 fix of WP4: the per-slot use counter must be monotone ACROSS windows.

WP4's first cut used ``use = counter_start + chunk // depth + 1``: chunk 0 of
every (round, layer) window carried the same flag value, so a peer that began
waiting for window w+1 while the flag still held window w's value woke on the
STALE flag. The WP4 tests used a fresh exchange per round trip and could not
see it; the flag-driven worker loop (consecutive windows on one exchange) does.
"""

from __future__ import annotations

import os
import threading
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt.layers.moe.formhp_exchange import (
    SEQ_MODULUS,
    FormhpShapeMismatch,
)
from flliper.test.ci.ci_register import register_cpu_ci

import test_formhp_exchange_1025 as wp4  # noqa: E402  (same directory)

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

HOST, P1, P2 = wp4.HOST, wp4.P1, wp4.P2


def test_slot_use_is_strictly_monotone_per_slot_across_windows():
    geo = wp4._geo(layers_per_round=4)
    last = {0: 0, 1: 0}  # last fill use per physical slot
    cycle = (1, 2, 5, 3)
    n = 0
    for rnd in range(3):
        for layer in range(4):
            n_chunks = cycle[n % len(cycle)]
            n += 1
            for k in range(n_chunks):
                slot = k % geo.buffer_depth
                use = geo.slot_use(rnd, layer, k)
                assert use > last[slot], (rnd, layer, k, use, last)
                last[slot] = use


def test_a_window_may_not_overrun_its_counter_block():
    geo = wp4._geo(max_uses_per_window=2, buffer_depth=2)
    geo.slot_use(0, 0, 3)  # use index 1 of 2: fine
    with pytest.raises(FormhpShapeMismatch, match="max_uses_per_window"):
        geo.slot_use(0, 0, 4)


@pytest.mark.parametrize("mode", ["put", "in_band"])
@pytest.mark.parametrize("counter_start", [0, SEQ_MODULUS - 70])
def test_consecutive_windows_on_one_exchange_pair(mode, counter_start):
    """Several rounds x layers back to back on ONE set of exchanges, including
    the 2**32 wrap of the counters."""
    geo = wp4._geo(layers_per_round=3)
    _f, _t, ex = wp4._make(geo, mode, counter_start=counter_start)
    for rnd in range(3):
        for layer in range(3):
            h, ids, w = wp4._request(seed=rnd * 3 + layer)
            ex[HOST].send_request(h, ids, w, rnd, layer, deadline_s=5.0)
            for peer in (P1, P2):
                hr, ir, wr, n = ex[peer].await_request(rnd, layer, 0, deadline_s=5.0)
                assert torch.equal(hr, h) and torch.equal(ir, ids) and n == 1
                ex[peer].send_partial(hr.float() * peer, rnd, layer, 0, 1, deadline_s=5.0)
            tot = ex[HOST].collect_partials(
                rnd, layer, torch.zeros(h.shape[0], wp4.HIDDEN), 1, deadline_s=5.0
            )
            assert torch.equal(tot, h.float() * (P1 + P2))


def test_a_peer_waiting_for_the_next_window_does_not_wake_on_the_old_flag():
    """The bug itself: window (0,0) done, the peer already waits for (0,1)
    while the host is slow. Before the fix the peer woke at once on window
    (0,0)'s flag and died on a header mismatch (or read a torn payload)."""
    geo = wp4._geo(layers_per_round=2)
    _f, _t, ex = wp4._make(geo, "put")
    h0, ids0, w0 = wp4._request(seed=1)
    ex[HOST].send_request(h0, ids0, w0, 0, 0, deadline_s=5.0)
    for peer in (P1, P2):
        ex[peer].await_request(0, 0, 0, deadline_s=5.0)
        ex[peer].send_partial(torch.zeros(h0.shape[0], wp4.HIDDEN), 0, 0, 0, 1, deadline_s=5.0)
    ex[HOST].collect_partials(0, 0, torch.zeros(h0.shape[0], wp4.HIDDEN), 1, deadline_s=5.0)

    h1, ids1, w1 = wp4._request(seed=2)
    got, err = {}, []

    def peer_waits():
        try:
            got["p1"] = ex[P1].await_request(0, 1, 0, deadline_s=5.0)
        except Exception as exc:  # noqa: BLE001
            err.append(exc)

    t = threading.Thread(target=peer_waits)
    t.start()
    time.sleep(0.05)  # the host is late
    assert t.is_alive(), "the peer woke on the stale flag of the previous window"
    ex[HOST].send_request(h1, ids1, w1, 0, 1, deadline_s=5.0)
    t.join(5.0)
    assert not err, err
    hr, ir, wr, n = got["p1"]
    assert torch.equal(hr, h1) and torch.equal(ir, ids1) and torch.equal(wr, w1)
    assert ex[P1].stats["stale"] >= 1
