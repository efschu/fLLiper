"""nemochonk-422b-1222: lent 5090 rows take experts out of RAM; the CPU row is the way back and nobody else's while it is."""
from types import SimpleNamespace as NS

import numpy as np

from flliper.srt import formhp_lend_rows as LR

C, H = LR.TIER_CPU, LR.TIER_HOST


class Arena:
    def __init__(self, boot=4, va=3, layers=2):
        self.slots_boot = self.rows_on = self.k_cap = boot
        self.k_max, self.layer_va, self.layer_rows = boot + va, {l: va for l in range(layers)}, {l: boot for l in range(layers)}
        self.tensors = [NS(elastic=True, layer=l, geom=NS(row_bytes=1 << 20)) for l in range(layers)]
        self.elastic, self.plan_gen = True, 0

    def rows_of(self, l, k):
        return self.layer_rows[l] + max(0, min(k - self.slots_boot, self.layer_va[l]))

    def mapped_rows(self, l):
        return self.rows_of(l, self.rows_on)

    def set_k_cap(self, k):
        self.k_cap = k

    def set_rows(self, k):
        self.rows_on = k
        return 0


def test_a_cpu_expert_in_a_lent_row_goes_back_onto_its_cpu_row(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_LEND_GROW_ASYNC", "0")
    z = LR.LendRows(Arena(), pass_post_mib=100.0)
    assert z.grow(2, "t") == 0 and z.lent_levels() == 2
    z.note_moves([(0, 7, C, 21, H, 4), (1, 8, 1, 3, H, 5)])
    assert z.standby == {0: {7: (C, 21)}, 1: {8: (1, 3)}} and not z.unbacked_any()
    assert z.standby_rows() == {(C, 0): {21}, (1, 1): {3}}
    assert sorted(z.back_moves()) == [(0, 7, H, 4, C, 21), (1, 8, H, 5, 1, 3)]
    sent = []
    drv = NS(job=None, state="idle", IDLE="idle", next_job=5, executor=None, bufswap_flip=lambda mv: sent.append(list(mv)) or True)
    assert z.give_back_start(drv, "t") and len(sent[0]) == 2
    z.note_moves(sent[0])
    z.back_job = None
    assert not z.standby_any() and z.give_back_finish("t") == 0 and z.lent_levels() == 0


def test_a_host_source_is_still_no_way_back():
    z = LR.LendRows(Arena(), pass_post_mib=100.0)
    z.arena.set_rows(6)
    z.note_moves([(0, 7, H, 1, H, 4)])
    assert z.unbacked_any() == 1 and not z.standby_any()


def test_the_room_is_what_the_card_has_free_never_less_than_the_post(monkeypatch):
    z = LR.LendRows(Arena(boot=4, va=40), pass_post_mib=2.0)
    assert z.levels_lendable() == 1                                            # two layers of 1 MiB rows a level
    assert z.measure_room(1024 + 256 + 30) == 30 and z.levels_lendable() == 15
    assert z.measure_room(1024 + 256 + 10) == 30                               # a later dip takes nothing back: the give-back does
    assert z.keep_levels(20.0, 0.0) == 5                                       # a pass of 20 MiB leaves 10
    monkeypatch.setenv(LR.MEASURED_ENV, "0")
    y = LR.LendRows(Arena(), pass_post_mib=2.0)
    assert y.measure_room(9999) == 2.0


def test_the_chunk_decision_counts_the_lent_rows_as_free(monkeypatch):
    from flliper.srt import formhp_chunk_fit as CF

    z = LR.LendRows(Arena(), pass_post_mib=100.0)
    monkeypatch.setitem(LR._INSTALLED, "lend", None)
    assert CF._lend_returnable() == 0
    monkeypatch.setitem(LR._INSTALLED, "lend", z)
    z.arena.set_rows(6)
    assert CF._lend_returnable() == 2 * 2 * LR.MIB                             # 2 levels, 2 layers, 1 MiB rows
    z.note_moves([(0, 7, H, 1, H, 4)])                                         # an expert without a way back: nothing is promised
    assert CF._lend_returnable() == 0
