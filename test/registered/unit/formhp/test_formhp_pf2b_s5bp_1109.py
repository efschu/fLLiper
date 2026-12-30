# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-runner-1108 REAL_RUNNER step 4: the place swap's "lend" / "unlend" steps on formhp_peer_rows (S5b-P) -- formhp_pf2b_xfer
.RowsLender / DeviceXferOps.

Pinned (CPU, a fake rows API answering like formhp_peer_rows.host_send / host_result):
  * lend_rows: rows KEPT = slots - freed tail, the dense rows of each lent layer travel in cell word four, one entry per card (tier);
  * the machine sends one ROWS record per card (the channel's one-record rule; a busy channel is a named wait, never a block);
  * every card lent -> the swap is ready; the end RETURNs every card (a RETURN NACK "still holds" is asked again) and restores;
  * a LEND NACK of the second card RETURNs the first before the swap aborts -- no lent row is left behind;
  * switch off / a card marked not lendable: refused at once (the episode does not run), nothing sent.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import importlib
import os
import sys
import types

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
TX = importlib.import_module("test_formhp_pf2b_xfer_1108")

from flliper.srt import formhp_pf2b_xfer as X  # noqa: E402


class FakeRows:
    OP_LEND, OP_RETURN = 1, 2

    def __init__(self, answers=None, on=True):
        self.ans = dict(answers or {})       # (card, op) -> list of answers (None pending, True, False)
        self.sent = []
        self.HOST_NOT_LENDABLE = {}
        self.on = on
        self.busy = False

    def enabled(self):
        return self.on

    def host_send(self, control, live_map, tier, rows, op, *, driver=None, dense_rows_by_layer=None):
        if self.busy:
            return "the previous record is not acked yet", -1
        self.sent.append((tier, op, dict(rows), dict(dense_rows_by_layer or {})))
        return None, len(self.sent)

    def host_result(self, control, job, tier, op, *, driver=None, card=None):
        q = self.ans.get((card, op))
        return q.pop(0) if q else True


class RowsOps(TX.FakeOps):
    def __init__(self, plan, arenas, api, *a):
        super().__init__(*a)
        self.lender = X.RowsLender(control=None, live_map=None, plan=plan, arenas=arenas, ready=lambda: None, rows_api=api)
        self.lend, self.lend_result = self.lender.lend, self.lender.lend_result
        self.unlend, self.unlend_result = self.lender.unlend, self.lender.unlend_result


def _plan():
    arenas, heat, mem, cells, fields = TX._setup(5)
    need = {1: [("a/w", 150)], 2: [("d/w", 90)]}
    plan = X.plan_xfer(arenas, heat, need, {l: list(range(100, 120)) for l in range(TX.L)}, host_tier=TX.HOST, align=16)
    src = {k: torch.full((n,), 5, dtype=torch.uint8) for c in need for k, n in need[c]}
    return arenas, mem, cells, fields, plan, src


def _drive(sw, n=40):
    for _ in range(n):
        if not sw.step() or sw.ready:
            break


def test_lend_rows_arithmetic():
    arenas, mem, cells, fields, plan, src = _plan()
    lr = X.lend_rows(plan, arenas)
    assert set(lr) == {c for (c, _l), k in plan.freed.items() if k > 0}
    dense = plan.dense_rows(arenas)
    for (c, l), k in plan.freed.items():
        if k > 0:
            tier, kept, dn = lr[c]
            assert tier == plan.tiers[c] and kept[l] == TX.S - k and dn[l] == dense.get((c, l), 0)


def test_every_card_lent_then_returned():
    arenas, mem, cells, fields, plan, src = _plan()
    before, cells0 = {k: v.clone() for k, v in mem.items()}, dict(cells)
    api = FakeRows({(1, 1): [None, True], (2, 2): [False, None, True]})
    ops = RowsOps(plan, arenas, api, mem, cells, fields)
    sw = X.PlaceSwap(plan, ops)
    sw.request_begin(src)
    _drive(sw)
    assert sw.ready and sw.committed["lent"] and [s[1] for s in api.sent] == [1, 1]
    assert {s[0] for s in api.sent} == {plan.tiers[1], plan.tiers[2]}
    sw.request_end()
    for _ in range(40):
        if not sw.step():
            break
    assert sw.state == "idle" and [s[1] for s in api.sent] == [1, 1, 2, 2, 2] and cells == cells0   # card 2's RETURN asked again
    assert TX._expert_rows_equal(mem, before, cells0, fields)


def test_second_card_nack_returns_the_first_then_aborts():
    arenas, mem, cells, fields, plan, src = _plan()
    before, cells0 = {k: v.clone() for k, v in mem.items()}, dict(cells)
    api = FakeRows({(2, 1): [False]})
    ops = RowsOps(plan, arenas, api, mem, cells, fields)
    sw = X.PlaceSwap(plan, ops)
    sw.request_begin(src)
    for _ in range(40):
        if not sw.step():
            break
    assert sw.state == "idle" and not sw.ready and sw.clock.get("lend_nack") == 1
    assert [(s[1]) for s in api.sent] == [1, 1, 2] and api.sent[2][0] == plan.tiers[1]   # card 1 came back before the abort
    assert cells == cells0 and TX._expert_rows_equal(mem, before, cells0, fields)


def test_busy_channel_waits_and_refusals_send_nothing():
    arenas, mem, cells, fields, plan, src = _plan()
    api = FakeRows()
    api.busy = True
    ops = RowsOps(plan, arenas, api, mem, cells, fields)
    sw = X.PlaceSwap(plan, ops)
    sw.request_begin(src)
    _drive(sw, 10)
    assert sw.state == "lend" and api.sent == [] and sw.clock["commit_waits"] >= 1
    api.busy = False
    _drive(sw)
    assert sw.ready
    for api2 in (FakeRows(on=False), FakeRows()):
        if api2.on:
            api2.HOST_NOT_LENDABLE[1] = "refused at boot"
        arenas, mem, cells, fields, plan, src = _plan()
        sw2 = X.PlaceSwap(plan, RowsOps(plan, arenas, api2, mem, cells, fields))
        sw2.request_begin(src)
        for _ in range(40):
            if not sw2.step():
                break
        assert sw2.state == "idle" and api2.sent == [] and sw2.clock.get("lend_nack") == 1


def test_device_ops_carry_the_lender():
    arenas, mem, cells, fields, plan, src = _plan()
    ops = X.DeviceXferOps(lanes=None, control=types.SimpleNamespace(acked=lambda: True), live_map=None, seat_of={1: 0, 2: 1},
                          host_blocks={}, scratch_rows={}, at_boundary=lambda: True, cascade_idle=lambda: True, plan=plan, arenas=arenas,
                          rows_api=FakeRows())
    assert ops.lend() is None and ops.lend_result() is None        # card 1 sent, card 2 next
    assert ops.lend_result() is True
    no = X.DeviceXferOps(lanes=None, control=None, live_map=None, seat_of={}, host_blocks={}, scratch_rows={}, at_boundary=lambda: True,
                         cascade_idle=lambda: True)
    assert no.lend() is None and no.lend_result() is True and no.unlend_result() is True
    ops.pool.shutdown()
    no.pool.shutdown()
