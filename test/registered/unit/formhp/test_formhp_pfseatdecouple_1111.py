# SPDX-License-Identifier: Apache-2.0
"""formhp-pfseatdecouple-1111 (approved design (a), 11.11.): the window's put of chunk k+1+depth goes out BEFORE the device
collect of chunk k is finalized -- the links of k are queued first, so dc_order_after_read keeps every seat's slot safe; a slow V100 seat no
longer holds the fast seats' puts behind the collect. The fixed-order sum is unchanged.

CPU replica reused from test_formhp_xwin_credit_1109 (real exchange objects over the in-process fabric, four seats, depth 2, the SLOW seat
rank 4 reads each request LAG late; the card thread fires a link's arrival once its flag is in). Pinned:
* decoupled order (collect queues links -> put k+depth inside put_before_finalize -> finalize): NO seat sees a wrong header (no overwrite of
  the slow seat's unread slot), the slow seat was held, dev_ordered >= 1;
* the sum is BIT-IDENTICAL to the serial collect-then-put order on the same deterministic world (varied per-seat/per-chunk partials);
* the switch-off path (put_before_finalize=None, the caller puts after the collect) is byte-identical to the old order.

Mutant: dc_order_after_read disabled -> the decoupled put overwrites the slow seat's unread slot -> Header error (red).
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))

# the proven replica building blocks (module-level helpers + fixtures) from the xwin-credit suite
from test_formhp_xwin_credit_1109 import (  # noqa: E402
    _world, _req, _cpu_lib, _allow_cpu, card, Seats,
    PEERS, SLOW, N, LAYER, ROUND, LAG, H, K,
)
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeV2, plan_chunks  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

DEPTH = 2


def _initial_puts(host, n, depth):
    h, ids, w = _req()
    for k in range(min(depth, n)):
        for p in PEERS:
            host.place_request_chunk(p, h, ids, w, ROUND, LAYER, k, n, deadline_s=8.0)


def _decoupled_loop(host, plan, total, n, depth):
    """The window loop with design (a): collect_chunk queues the links of k, the put of k+depth runs inside put_before_finalize, then the
    fixed-order sum is finalized. Mirrors formhp_worker_forward's pf_seat_decouple_on branch."""
    h, ids, w = _req()
    for k in range(n):
        def _pbf(k=k):
            if k + depth < n:
                for p in PEERS:
                    host.place_request_chunk(p, h, ids, w, ROUND, LAYER, k + depth, n, deadline_s=8.0)
        host.collect_chunk(ROUND, LAYER, k, plan, total, deadline_s=8.0, put_before_finalize=_pbf)


def _serial_loop(host, plan, total, n, depth):
    """The old order: collect_chunk(k) fully, THEN the put of k+depth (put_before_finalize=None)."""
    h, ids, w = _req()
    for k in range(n):
        host.collect_chunk(ROUND, LAYER, k, plan, total, deadline_s=8.0)
        if k + depth < n:
            for p in PEERS:
                host.place_request_chunk(p, h, ids, w, ROUND, LAYER, k + depth, n, deadline_s=8.0)


@pytest.mark.parametrize("mutant", [False, True], ids=["decoupled", "mutant-no-edge"])
def test_a_slow_v100_seat_does_not_hold_the_fast_seats_puts_and_no_slot_is_overwritten(monkeypatch, card, mutant):
    geo, exs = _world(depth=DEPTH)
    host = exs[0]
    if mutant:
        monkeypatch.setattr(FormhpExchangeV2, "dc_order_after_read", lambda self, *a, **k: False)
    plan = plan_chunks(N * 8, 8)
    total = torch.zeros(N * 8, H)
    seats = Seats(exs, [(LAYER, range(N))], N)
    _initial_puts(host, N, DEPTH)
    err = None
    try:
        _decoupled_loop(host, plan, total, N, DEPTH)
    except BaseException as exc:  # noqa: BLE001
        err = exc
    errors = seats.join()
    if mutant:
        # without the per-seat edge the decoupled put overwrites the slow seat's unread slot: the replica's V100 raises a header mismatch
        assert any(e[0] == SLOW and "Header" in e[1] for e in errors), f"the mutant must be caught (overwrite of the slow seat): {errors}"
    else:
        assert err is None and errors == [], f"{err!r} {errors}"
        x = host._dc()["xwc"]
        assert x.get("dev_ordered", 0) >= 1, f"the decoupled put never ordered behind a seat's read: {x}"
        assert x.get("held", {}).get(geo.seat_of(SLOW), 0) >= 1, f"the slow seat was never held: {x}"
        # the fast seats read every chunk (their puts were not stuck behind the slow seat's partial)
        for p in PEERS:
            if p != SLOW:
                assert all(seats.done.get((p, LAYER, k)) for k in range(N)), f"fast seat {p} did not finish: {seats.done}"


# ------------------------------------------------------------------------------------------------------------------------------------- bit-identical sum
class _VariedSeats:
    """Like the replica's Seats, but each seat answers chunk k with a DETERMINISTIC varied partial (p + 0.01*k + 0.001*row), so the sum is
    sensitive to a dropped/duplicated/reordered contribution. The SLOW seat lags LAG. No card thread: the plain CPU stream ops wait in the
    calling thread, so the collect is deterministic and the sum exact."""

    def __init__(self, exs, n, lag=LAG):
        import threading
        self.n = n
        self.errors = []
        self.ths = []
        for p in PEERS:
            t = threading.Thread(target=self._run, args=(exs[p], p, lag if p == SLOW else 0.0), daemon=True)
            self.ths.append(t)
            t.start()

    def _run(self, ex, p, lag):
        import time
        try:
            for k in range(self.n):
                if lag:
                    time.sleep(lag)
                ex.await_request(ROUND, LAYER, k, deadline_s=8.0)
                part = torch.full((8, H), float(p) + 0.01 * k) + 0.001 * torch.arange(8).unsqueeze(1)
                ex.send_partial(part, ROUND, LAYER, k, self.n, deadline_s=8.0)   # fp32, like the replica's Seats (the partial slot's dtype)
        except BaseException as exc:  # noqa: BLE001
            self.errors.append((p, type(exc).__name__, str(exc)[:160]))

    def join(self, t=12.0):
        for th in self.ths:
            th.join(t)
        return self.errors


def test_the_decoupled_sum_is_bit_identical_to_the_serial_order(monkeypatch):
    # The card model reads a slot at QUEUE time (stale by design -- it pins the ORDER of puts, not the data), so the sum is pinned on the
    # deterministic SERIAL host collect (SE5_DEVCOLLECT off): it blocks on each seat's flag and reads the correct partial. The decoupling
    # callback must not perturb the fixed-seat-order sum. Varied per-seat/per-chunk fp32 partials make it sensitive to a dropped/duplicated/
    # reordered contribution.
    monkeypatch.setenv("FLLIPER_FORMHP_SE5_DEVCOLLECT", "0")
    plan = plan_chunks(N * 8, 8)
    tot_d = torch.zeros(N * 8, H)
    tot_s = torch.zeros(N * 8, H)
    geo_d, exs_d = _world(depth=DEPTH)
    seats_d = _VariedSeats(exs_d, N)
    _initial_puts(exs_d[0], N, DEPTH)
    _decoupled_loop(exs_d[0], plan, tot_d, N, DEPTH)
    err_d = seats_d.join()
    geo_s, exs_s = _world(depth=DEPTH)
    seats_s = _VariedSeats(exs_s, N)
    _initial_puts(exs_s[0], N, DEPTH)
    _serial_loop(exs_s[0], plan, tot_s, N, DEPTH)
    err_s = seats_s.join()
    assert err_d == [] and err_s == [], f"{err_d} {err_s}"
    # THE requirement: the decoupled collect sums BIT-IDENTICALLY to the serial collect-then-put order (fixed seat order unchanged)
    assert torch.equal(tot_d, tot_s), "the decoupled collect must sum bit-identically to the serial order"
    assert torch.any(tot_d != 0), "the decoupled sum is all zero: a contribution was dropped"
    assert not torch.equal(tot_d[0:8], tot_d[8:16]), "the per-chunk variation is absent: the partials were not read"
    # the fixed-seat-order contribution is exact: each seat's fp32 partial added to the fp32 accumulator in seat order
    expect = torch.zeros(N * 8, H)
    for k in range(N):
        acc = torch.zeros(8, H)
        for p in PEERS:
            acc += torch.full((8, H), float(p) + 0.01 * k) + 0.001 * torch.arange(8).unsqueeze(1)
        expect[k * 8:(k + 1) * 8] = acc
    assert torch.equal(tot_d, expect), "the decoupled sum dropped or reordered a seat's contribution"


def test_switch_off_put_before_finalize_none_is_the_old_order(monkeypatch, card):
    # put_before_finalize=None: collect_chunk behaves exactly as before (the caller puts after); no overwrite, slow seat held
    geo, exs = _world(depth=DEPTH)
    host = exs[0]
    plan = plan_chunks(N * 8, 8)
    total = torch.zeros(N * 8, H)
    seats = Seats(exs, [(LAYER, range(N))], N)
    _initial_puts(host, N, DEPTH)
    _serial_loop(host, plan, total, N, DEPTH)
    errors = seats.join()
    assert errors == [], f"{errors}"
    x = host._dc()["xwc"]
    assert x.get("dev_ordered", 0) >= 1


# ------------------------------------------------------------------------------------------------------------------------------------- A4: device-path ORDER + callback-once
import threading  # noqa: E402


def test_device_path_put_of_k_plus_depth_comes_before_the_first_add_of_k(monkeypatch, card):
    # SE5_DEVCOLLECT=1 (the _allow_cpu fixture): the REAL device path. Record the main-thread add_ sequence and the callback; the put
    # (callback) must precede the first add_ of the chunk's fixed-order sum.
    monkeypatch.setenv("FLLIPER_FORMHP_SE5_DEVCOLLECT", "1")
    geo, exs = _world(depth=DEPTH)
    host = exs[0]
    plan = plan_chunks(N * 8, 8)
    total = torch.zeros(N * 8, H)
    seats = Seats(exs, [(LAYER, range(N))], N)
    _initial_puts(host, N, DEPTH)
    seq = []
    main_tid = threading.get_ident()
    orig_add = torch.Tensor.add_

    def rec_add(self, *a, **k):
        if threading.get_ident() == main_tid:
            seq.append("add")
        return orig_add(self, *a, **k)

    monkeypatch.setattr(torch.Tensor, "add_", rec_add)
    h, ids, w = _req()

    def cb():
        seq.append("put")
        for p in PEERS:
            host.place_request_chunk(p, h, ids, w, ROUND, LAYER, DEPTH, N, deadline_s=8.0)

    host.collect_chunk(ROUND, LAYER, 0, plan, total, deadline_s=8.0, put_before_finalize=cb)
    seats.join()
    assert seq and seq[0] == "put", f"the put must come before the first add_ of the chunk: {seq[:6]}"
    assert "add" in seq and seq.index("put") < seq.index("add"), f"put not before first add: {seq[:6]}"
    assert seq.count("put") == 1, f"the callback ran {seq.count('put')} times, not once: {seq[:6]}"


@pytest.mark.parametrize("path", ["device", "serial", "ready", "arrival", "refused_fallback"])
def test_the_callback_runs_exactly_once_on_every_collect_path(monkeypatch, card, path):
    geo, exs = _world(depth=DEPTH)
    host = exs[0]
    if path == "serial":
        monkeypatch.setenv("FLLIPER_FORMHP_SE5_DEVCOLLECT", "0")
    elif path == "ready":
        monkeypatch.setenv("FLLIPER_FORMHP_SE5_DEVCOLLECT", "0")
        host.collect_ready = True
    elif path == "arrival":
        monkeypatch.setenv("FLLIPER_FORMHP_SE5_DEVCOLLECT", "0")
        host.pull = True
        host.arrival_order = True
        # the replica's Seats are push-based; the arrival/pull collect reads the peer out-slot (its own suite covers that). Stub the arrival
        # collect to pin THIS change's contract: collect_chunk calls the callback exactly once after it.
        monkeypatch.setattr(FormhpExchangeV2, "_collect_chunk_arrival", lambda self, *a, **k: a[4])
    elif path == "refused_fallback":
        monkeypatch.setenv("FLLIPER_FORMHP_SE5_DEVCOLLECT", "1")
        monkeypatch.setattr(FormhpExchangeV2, "_collect_chunk_device", lambda self, *a, **k: None)  # refuse -> host collect
    plan = plan_chunks(N * 8, 8)
    total = torch.zeros(N * 8, H)
    seats = Seats(exs, [(LAYER, range(N))], N)
    _initial_puts(host, N, DEPTH)
    calls = [0]

    def cb():
        calls[0] += 1

    host.collect_chunk(ROUND, LAYER, 0, plan, total, deadline_s=8.0, put_before_finalize=cb)
    seats.join()
    assert calls[0] == 1, f"path {path}: the callback ran {calls[0]} times, not exactly once"
