# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1221 (k48 S3/S4, CPU only): the lent rows' cycle -- grow in an idle decode, the fill's standby book, the give-back's zero-copy switch
onto the standby rows before a prefill, the unmap only once no lent expert is referenced (formhp_lend_rows).

The invariants under test:
  * a 5090 expert in a LENT row always has a 3080 row that still holds its bytes (its standby), and that row is no spare (reserved);
  * a lent expert is never the exchange rule's victim (it leaves its lent row only by the give-back's switch);
  * the lent levels are never unmapped while a lent expert is referenced (``give_back_finish`` refuses, -2);
  * while a give-back drains, the exchange's bound is the boot rows (no new expert into a row about to go).
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import types

import numpy as np
import pytest

from flliper.srt import formhp_lend_rows as LR

MIB = 1 << 20
HOST, P1, P2 = 0, 1, 2


class _Arena:
    """An ArenaRows stand-in: 2 layers, boot rows 10 / 8 (uniform depth: +levels a layer), 6 virtual rows behind them."""

    def __init__(self):
        self.slots_boot, self.k_max, self.rows_on, self.k_cap, self.plan_gen = 10, 16, 10, 10, 0
        self.elastic = True
        self.layer_rows = {0: 10, 1: 8}
        self.layer_va = {0: 6, 1: 6}
        self.tensors = [types.SimpleNamespace(elastic=True, layer=l, geom=types.SimpleNamespace(row_bytes=MIB)) for l in (0, 1)]
        self.calls = []
        self.rc = 0

    def rows_of(self, l, k):
        return self.layer_rows[l] + max(0, int(k) - self.slots_boot)

    def mapped_rows(self, l):
        return self.rows_of(l, self.rows_on)

    def set_k_cap(self, k):
        self.k_cap = int(k)
        return self.k_cap

    def set_rows(self, k):
        self.calls.append(int(k))
        if self.rc:
            return self.rc
        self.rows_on = int(k)
        self.plan_gen += 1
        return 0


class _Driver:
    IDLE = "idle"

    def __init__(self, slot_of):
        self.state, self.job, self.next_job = "idle", None, 7
        self.executor = types.SimpleNamespace(tables=types.SimpleNamespace(slot_of=slot_of))
        self.flipped = []

    def bufswap_flip(self, moves):
        self.flipped.append(list(moves))
        self.job = types.SimpleNamespace(id=self.next_job, moves=list(moves))
        self.next_job += 1
        return True

    def commit(self):
        """The switch's COMMIT went out and every card acked: the driver's commit bookkeeping hands the moves to the lend."""
        LR.note_moves(self.job.moves)
        self.job = None


@pytest.fixture
def lend(monkeypatch):
    from flliper.srt import formhp_vram_ledger as V

    held = {}
    monkeypatch.setattr(V, "hold", lambda name, mib, lent=False, opportunistic=False, reserved=False: held.__setitem__(name, (mib, lent)))
    monkeypatch.setattr(LR, "_kept_pool_mib", lambda: 0.0)
    LR.reset_for_tests()
    lend = LR.build(_Arena(), pass_post_mib=5.0)      # one level = 2 MiB -> the post carries 2 levels
    lend.held = held
    yield lend
    LR.reset_for_tests()


def test_grow_maps_the_levels_the_pass_post_carries_and_books_them_inside_it(lend):
    assert lend.levels_lendable() == 2
    assert LR.tick(_Driver(np.zeros((2, 4), np.int64)), prefill_waits=False) == "grow"
    assert lend.lent_levels() == 2 and lend.arena.rows_on == 12 and lend.held[LR.LEDGER_NAME] == (4.0, True)
    assert lend.bound(0) == 12 and lend.bound(1) == 10                   # rows a layer + 2: the exchange sees the lent rows as free places


def test_no_grow_while_a_kept_pass_pool_holds_the_post_or_a_prefill_waits(lend, monkeypatch):
    monkeypatch.setattr(LR, "_kept_pool_mib", lambda: 2068.0)
    assert LR.tick(_Driver(np.zeros((2, 4), np.int64)), prefill_waits=False) is None and lend.lent_levels() == 0
    monkeypatch.setattr(LR, "_kept_pool_mib", lambda: 0.0)
    assert LR.tick(_Driver(np.zeros((2, 4), np.int64)), prefill_waits=True) is None and lend.lent_levels() == 0


def test_the_fill_keeps_the_3080_row_as_standby_and_a_base_row_move_does_not(lend):
    lend.grow(2)
    LR.note_moves([(0, 5, P1, 33, HOST, 11)])            # into a lent row (layer 0: boot rows 10) from 3080a row 33
    LR.note_moves([(1, 2, P2, 40, HOST, 3)])             # into a BOOT row: no standby (the plain exchange)
    assert lend.standby == {0: {5: (P1, 33)}}
    assert LR.standby_rows() == {(P1, 0): {33}}          # the exchange's reserved rows: no other expert is placed there
    LR.note_moves([(0, 5, HOST, 11, P2, 7)])             # the lent expert went elsewhere: its standby is dropped
    assert lend.standby == {0: {}} and LR.standby_rows() == {}


def test_the_give_back_switches_every_lent_expert_onto_its_standby_then_unmaps(lend):
    slot_of = np.full((2, 8), -1, np.int64)
    lend.grow(2)
    LR.note_moves([(0, 5, P1, 33, HOST, 11), (1, 3, P2, 40, HOST, 9)])
    slot_of[0, 5], slot_of[1, 3] = 11, 9
    drv = _Driver(slot_of)
    assert LR.tick(drv, prefill_waits=True) == "back_start"
    assert drv.flipped == [[(0, 5, HOST, 11, P1, 33), (1, 3, HOST, 9, P2, 40)]]
    assert lend.draining and lend.bound(0) == 10 and lend.bound(1) == 8  # draining: no new fill into a row about to go
    assert lend.give_back_finish() == -2 and lend.arena.rows_on == 12    # MUTANT guard: never unmapped while a lent expert is referenced
    drv.commit()
    assert LR.tick(drv, prefill_waits=True) == "back_done"
    assert lend.lent_levels() == 0 and lend.arena.rows_on == 10 and lend.held[LR.LEDGER_NAME] == (0.0, True) and not lend.draining


def test_before_prefill_waits_for_the_switch_bounded_and_a_busy_driver_is_named(lend, caplog):
    slot_of = np.full((2, 8), -1, np.int64)
    lend.grow(1)
    LR.note_moves([(0, 6, P1, 21, HOST, 10)])
    slot_of[0, 6] = 10
    drv = _Driver(slot_of)
    polls = []
    assert LR.before_prefill(drv, wait_s=1.0, poll=lambda: (polls.append(1), drv.commit() if drv.job is not None else None)) == "back_done"
    assert polls and lend.lent_levels() == 0
    lend.grow(1)
    LR.note_moves([(0, 6, P1, 21, HOST, 10)])
    busy = _Driver(slot_of)
    busy.state = "staging"
    assert LR.before_prefill(busy, wait_s=0.01) == "busy" and lend.lent_levels() == 1   # named, the lent levels stay mapped (never unmapped under an expert)


def test_a_refused_grow_maps_nothing_and_is_counted(lend):
    lend.arena.rc = 2                                     # CUDA_ERROR_OUT_OF_MEMORY of the map
    assert lend.grow(2) == 2 and lend.lent_levels() == 0 and lend.stats["refused"] == 1 and lend.arena.k_cap == 10


def test_the_exchange_reserves_the_standby_rows(lend):
    """formhp_bufswap_exec.BufSwapHost.reserved: the flights' rows AND the lend's standby rows."""
    from flliper.srt.layers.moe import formhp_bufswap_exec as BX

    lend.grow(2)
    LR.note_moves([(1, 4, P2, 50, HOST, 9)])
    bx = BX.BufSwapHost.__new__(BX.BufSwapHost)
    bx.flights, bx.switched, bx.drv = [], [], types.SimpleNamespace(executor=None)
    assert bx.reserved() == {(P2, 1): {50}}


def test_the_scheduler_hooks_reach_the_lend(lend, monkeypatch):
    from flliper.srt import formhp_scheduler_hooks as H

    drv = _Driver(np.zeros((2, 8), np.int64))
    monkeypatch.setattr(H, "_armed_exchange_driver", lambda: drv)
    H._lend_tick(False)
    assert lend.lent_levels() == 2                        # an idle decode grew
    H._lend_before_prefill()                              # no lent expert yet: nothing to switch, the levels go at once
    assert lend.lent_levels() == 0
