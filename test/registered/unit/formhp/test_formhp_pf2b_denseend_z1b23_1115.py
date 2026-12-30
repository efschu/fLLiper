# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-z1b23-1115: a failed dense copy ends the episode at once, and a zero-byte dense tensor is no copy.

Boot Z1B22 (ef5cc24672, D log boot_..._ef5cc24672_1116_010904.D.log): Z.41605 ``place swap step raised ... DirectAddressRefused: direct lanes: raw_write: BAR1 destination: address 0x77ee0a0dd0fe length 0 is no
range`` (traceback: formhp_pf2b_xfer.py:863 ``self.lanes.raw_write(dense_addr(...), b[: d.nbytes])``, the put's ``nbytes`` was 0), then ``ENDING place swap step raised ... (0 ... 486 consecutive steps without progress)``:
the swap held its 5090 rows (Z.52660 ``PF2b place swap holds 5090 rows: the room stays 1518 MiB (grant 8382 -> 1518)``), the prefill ran 64-row chunks (queue_ms=176601), the card filled up.

  D1  a copy that RAISED is over: ``_copy_done`` consumes its ticket, raises once; the abort / end that follows finds no copy running and reaches ``idle`` (the old code re-raised the same exception at every step)
  D2  a dense put of 0 bytes is skipped by ``start_dense`` (no ``raw_write``, no refusal); the others are written; the peer read of a zero-byte tensor copies nothing
  D3  the whole chain: a refusal at the dense copy -> request_end -> every committed cell is back and the swap is idle within a few steps

MUTANTS (each must fail on its own): the ticket kept after an exception, the empty put not skipped."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_pf2b_xfer_1108 as T  # noqa: E402

from flliper.srt import formhp_pf2b_xfer as X  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

CAUGHT = (AssertionError, pytest.fail.Exception, AttributeError, RuntimeError)
_N = [0]


def _mutant(old, new, tag):
    p = pathlib.Path(X.__file__)
    src = p.read_text()
    assert src.count(old) == 1, old
    _N[0] += 1
    m = types.ModuleType(f"_mut_z1b23_{tag}_{_N[0]}")
    m.__file__ = str(p)
    sys.modules[m.__name__] = m
    exec(compile(src.replace(old, new), str(p), "exec"), m.__dict__)
    return m


class _Boom(RuntimeError):
    pass


class DenseFails(T.FakeOps):
    """the dense copy raises at ``done`` -- every time ``done`` is asked about THAT ticket (a future's ``result()`` re-raises forever)"""

    def start_dense(self, puts, srcs):
        t = super().start_dense(puts, srcs)
        self.bad = t
        return t

    def done(self, t):
        if getattr(self, "bad", None) == t:
            raise _Boom("direct lanes: raw_write: BAR1 destination: address 0x77ee0a0dd0fe length 0 is no range")
        return super().done(t)


def scenario_end_after_a_failed_copy(mod=X):
    arenas, heat, mem, cells, fields = T._setup(3)
    before = {k: v.clone() for k, v in mem.items()}
    cells0 = dict(cells)
    need = {1: [("a/w", 300)], 2: [("d/w", 200)]}
    plan = mod.plan_xfer(arenas, heat, need, {l: list(range(100, 120)) for l in range(T.L)}, host_tier=T.HOST, align=16)
    ops = DenseFails(mem, cells, fields)
    sw = mod.PlaceSwap(plan, ops)
    sw.request_begin({k: torch.full((n,), 7, dtype=torch.uint8) for cc in need for k, n in need[cc]})
    raised = 0
    for _ in range(64):
        try:
            sw.step()
        except _Boom:
            raised += 1
            break
    assert raised == 1, "the copy's failure reaches the step once"
    sw.request_end()
    for i in range(32):
        if not sw.step():
            break
    else:
        pytest.fail(f"the end did not finish in 32 steps (state {sw.state})")
    assert sw.state == "idle" and cells == cells0 and T._expert_rows_equal(mem, before, cells0, fields)


def test_d1_d3_a_failed_dense_copy_ends_the_swap_in_a_few_steps_and_restores_everything():
    scenario_end_after_a_failed_copy()


def test_mutant_d1_the_ticket_kept_after_the_exception_is_caught():
    mut = _mutant("            self.ticket = None\n            raise\n", "            raise\n", "d1")
    with pytest.raises(CAUGHT):
        scenario_end_after_a_failed_copy(mut)


def _ops(written):
    ops = object.__new__(X.DeviceXferOps)
    ops._submit = lambda fn: fn()
    ops.seat_of = {1: 0}
    ops.lanes = types.SimpleNamespace(raw_write=lambda addr, b: written.append((int(addr), int(b.numel()))),
                                      ptr=lambda seat, layer, field, k: 0x10000)
    return ops


def scenario_zero_byte_put(mod=X, monkeypatch=None):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    written = []
    ops = _ops(written)
    ops.__class__ = mod.DeviceXferOps
    puts = [mod.DensePut(1, "a/zero", 0, "w13", 4096, 0, 0), mod.DensePut(1, "a/w", 0, "w13", 8192, 64, 0)]
    srcs = {"a/zero": torch.zeros(0, dtype=torch.uint8), "a/w": torch.full((64,), 5, dtype=torch.uint8)}
    mod.DeviceXferOps.start_dense(ops, puts, srcs)
    assert written == [(0x10000 + 8192, 64)], written


def test_d2_a_zero_byte_dense_put_is_skipped_the_others_are_written(monkeypatch):
    scenario_zero_byte_put(monkeypatch=monkeypatch)


def test_mutant_d2_the_empty_put_not_skipped_is_caught(monkeypatch):
    mut = _mutant("                if int(d.nbytes) <= 0:", "                if False:", "d2")
    with pytest.raises(CAUGHT):
        scenario_zero_byte_put(mut, monkeypatch)


def test_d2_the_peer_read_of_a_zero_byte_tensor_copies_nothing():
    ops = _ops([])
    put = X.DensePut(1, "a/zero", 0, "w13", 4096, 0, 0)
    read = X.DeviceXferOps.dense_peer_read(ops, put)
    read(torch.zeros(0, dtype=torch.uint8))          # no alias of a zero range, no copy, no raise
