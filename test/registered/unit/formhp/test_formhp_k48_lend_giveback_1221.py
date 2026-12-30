# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1221 (k48, CPU only): the lend's give-back onto the 3080 homes -- the sequence of 20c16fc6a9 (boot 1221_194432) replayed.

Device: FORMHP-LEND-ROWS GROW 0 -> 34, the exchange filled 882 lent rows from the 3080s, then at the first prefill "GIVE-BACK launched: 882 lent
experts onto their standby rows" and BOTH 3080s died in that COMMIT: "COMMIT job 902: expert (0, 231) enters slot 30 of this peer but no DOWN slot
carries its bytes [shadow(l,e)=None shadow_at(l,slot)=None book=0 ...]". The bytes were there (no landing on slot 30 since the boot -- every landing notes its
home in ``_shadow_at``); the card's book did not say so: only FILL jobs booked shadows. Basalt (basalt-v010 src/core/expert_cache.cpp:286-321) shrinks without
moving a byte -- the cache rows are COPIES, the home keeps the expert. ``PeerSwapData._shadow_keep_left`` books the home an expert leaves for the 5090 as its
shadow; the give-back's COMMIT then flips without a copy.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import os
import types
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt import formhp_lend_rows as LR
from flliper.srt.layers.moe import formhp_bufswap_peer as BP
from flliper.srt.layers.moe import formhp_swap_cascade as SC
from flliper.srt.layers.moe.formhp_control import FormhpControlError

HOST, PEER, CPU = 0, 1, 3


@pytest.fixture(autouse=True)
def _host_boot_rows(monkeypatch):
    """The process boot plan every rank holds: the 5090's arena was born with 512 rows a layer -- rows 512 and up are the lend's."""
    import flliper.srt.formhp_construct as fc

    monkeypatch.setattr(fc, "get_process_boot", lambda: (SimpleNamespace(rows_of=lambda role, l: 512), "peer1"))


def _peer():
    """The REAL PeerSwapData of a 3080 (a Marlin card: no arena hook of its own) over a table of 2 layers x 512 experts; the DOWN mailbox answers ``where``."""
    where = {}
    mb = types.SimpleNamespace(index=lambda seat, direction, job: dict(where), bar=None, codec=SimpleNamespace())
    tm = types.SimpleNamespace(tier_of=torch.zeros((2, 512), dtype=torch.int8), slot_of=torch.zeros((2, 512), dtype=torch.int16))
    data = SC.PeerSwapData(mb, types.SimpleNamespace(blocks={l: SimpleNamespace(gs13=torch.zeros(4), gs2=torch.zeros(4)) for l in range(2)}), PEER, 0, tm,
                           arena_io=types.SimpleNamespace())
    copies = []
    data._copy_in = lambda todo, btodo, job: (copies.append((sorted(t[1:] for t in todo), list(btodo))) or (0, None))
    return data, tm, where, copies


def _apply(tm, cells):
    """The caller's table switch after a COMMIT (``apply_cells``): every cell's expert now lives in its tier / slot."""
    for l, e, t, s, _r in cells:
        tm.tier_of[l, e] = t
        tm.slot_of[l, e] = s


def _commit(data, tm, cells, job):
    c = np.asarray(cells, np.int64).reshape(-1, 5)
    data.commit(c, job=job)
    _apply(tm, c.tolist())


def _fill(data, layer, expert, row, seq=1):
    """The buffer-swap loader of the 3080 lands a copy into a buffer row: claim (the row's old shadow ends) -> copy -> book (formhp_bufswap_peer)."""
    BP.shadow_claim(data, layer, expert, row)
    BP.shadow_book(data, SimpleNamespace(layer=layer, expert=expert, dst_row=row, seq=seq))


def _device_sequence(data, tm, where):
    """The boot's homes, the exchange before the lend, the lend's fill, the exchange under the lend. -> the give-back's cells."""
    # the exchange before the lend: expert 231 landed at row 44 (DOWN copy), later re-homed to row 30 (DOWN copy) -- row 44 still names it in _shadow_at
    where.update({(0, 231): 0})
    _commit(data, tm, [[0, 231, PEER, 44, -1]], job=870)
    _commit(data, tm, [[0, 231, PEER, 30, -1]], job=871)
    where.clear()
    tm.tier_of[0, 0], tm.slot_of[0, 0] = PEER, 64                       # expert 0 of layer 0 booted at row 64
    # GROW 0 -> 34, then the exchange fills lent rows from this card: 231 (row 30) and 0 (row 64) go to the 5090's lent rows 600 / 601
    _commit(data, tm, [[0, 231, HOST, 600, -1], [0, 0, HOST, 601, -1]], job=900)
    # the exchange runs on: the loader lands expert 77 into the buffer row 44 and the switch flips it in
    _fill(data, 0, 77, 44)
    _commit(data, tm, [[0, 77, PEER, 44, -1]], job=901)
    return [[0, 231, PEER, 30, -1], [0, 0, PEER, 64, -1]]


def test_the_give_back_flips_the_lent_experts_onto_their_3080_homes_without_a_copy():
    data, tm, where, copies = _peer()
    back = _device_sequence(data, tm, where)
    assert data.shadow_slots() == {(0, 231): 30, (0, 0): 64}           # the homes the lend left are booked: the bytes are there
    copies.clear()
    _commit(data, tm, back, job=902)                                    # 20c16fc6a9 died HERE (both cards)
    assert copies == [([], [])] and data.stats["flipped"] >= 2          # no byte moved: a switch
    assert data.shadow_slots() == {} and int(tm.tier_of[0, 231]) == PEER and int(tm.slot_of[0, 231]) == 30


def test_mutant_without_the_kept_homes_the_give_back_dies_as_on_the_device(monkeypatch):
    """MUTANT (the card's book before k48: shadows from FILL jobs only) -> exactly the device's error."""
    monkeypatch.setattr(SC.PeerSwapData, "_shadow_keep_left", lambda self, leaving, homes: 0)
    data, tm, where, _copies = _peer()
    back = _device_sequence(data, tm, where)
    with pytest.raises(FormhpControlError, match=r"expert \(0, 231\) enters slot 30 of this peer but no DOWN slot carries its bytes"):
        _commit(data, tm, back, job=902)


def test_mutant_the_old_invalidation_drops_a_shadow_that_sits_elsewhere(monkeypatch):
    """MUTANT (``_shadow_invalidate`` before k48: a landing on row 44 dropped EVERY shadow of the expert row 44 once carried) -> 231's shadow on row 30 is
    lost although nothing touched row 30."""
    def old(self, items):
        for item in items:
            layer, expert, home = int(item[1]), int(item[2]), int(item[3])
            held = self._shadow_at.get((layer, home))
            if held is not None and held != expert:
                self._shadow.pop((layer, held), None)
            self._shadow_at[(layer, home)] = expert

    monkeypatch.setattr(SC.PeerSwapData, "_shadow_invalidate", old)
    data, tm, where, _copies = _peer()
    back = _device_sequence(data, tm, where)
    with pytest.raises(FormhpControlError, match="no DOWN slot carries its bytes"):
        _commit(data, tm, back, job=902)


def test_a_landing_on_a_kept_home_ends_its_shadow_and_a_swap_on_the_same_home_books_none():
    data, tm, where, _copies = _peer()
    _device_sequence(data, tm, where)
    _fill(data, 0, 99, 30)                                              # an overwrite of 231's home (the host never plans it: the home is reserved)
    assert (0, 231) not in data.shadow_slots() and data.shadow_slots()[(0, 99)] == 30
    # a promotion whose home takes the incoming expert in the SAME record keeps no shadow (the bytes are the newcomer's)
    tm.tier_of[1, 5], tm.slot_of[1, 5] = PEER, 7
    where.update({(1, 6): 0})
    _commit(data, tm, [[1, 5, HOST, 603, -1], [1, 6, PEER, 7, -1]], job=950)
    assert (1, 5) not in data.shadow_slots()


def test_only_a_move_into_a_lent_row_keeps_its_home(monkeypatch):
    """The exchange's own swaps into the 5090's BOOT rows leave the book as before (k46e pins it empty after a mixed flip job); a move into a row at or
    above the host's boot rows of the layer (the process boot plan's rows_of('host', l)) is the lend's and keeps its home."""
    import flliper.srt.formhp_construct as fc

    data, tm, _where, _copies = _peer()
    tm.tier_of[0, 5], tm.slot_of[0, 5] = PEER, 7
    tm.tier_of[0, 6], tm.slot_of[0, 6] = PEER, 8
    _commit(data, tm, [[0, 5, HOST, 100, -1], [0, 6, HOST, 515, -1]], job=970)
    assert data.shadow_slots() == {(0, 6): 8}
    monkeypatch.setattr(fc, "get_process_boot", lambda: None)          # no plan, no lend: the book as before
    tm.tier_of[0, 9], tm.slot_of[0, 9] = PEER, 9
    _commit(data, tm, [[0, 9, HOST, 516, -1]], job=971)
    assert (0, 9) not in data.shadow_slots()


def test_a_v100_card_with_its_own_arena_hook_keeps_the_old_book():
    data, tm, where, _copies = _peer()
    data.io = types.SimpleNamespace(discard=lambda l, e: True)          # the 1Cat arena hook owns its rows
    tm.tier_of[0, 8], tm.slot_of[0, 8] = PEER, 12
    _commit(data, tm, [[0, 8, HOST, 600, -1]], job=960)
    assert data.shadow_slots() == {}


def test_every_committed_job_feeds_the_lend_book_once():
    """MUTANT (S3: only the flip path noted its moves) -- an expert a COPYING job put into a lent row was unknown to the give-back, which then unmapped
    under it. Both commit paths end in ``_commit_finish``; the book is fed there, once."""
    import inspect

    fin = inspect.getsource(SC.CascadeSwapDriver._commit_finish)
    assert "_lr.note_moves(job.moves)" in fin
    assert "note_moves" not in inspect.getsource(SC.CascadeSwapDriver._commit_flip_after)
    assert "self._commit_finish(job)" in inspect.getsource(SC.CascadeSwapDriver._commit_flip_after)
    assert "self._commit_finish(job)" in inspect.getsource(SC.CascadeSwapDriver._commit_part)


# --- the host's book (formhp_lend_rows) ---------------------------------------------------------------------------------------------------
class _Arena:
    def __init__(self, boot=10, h=4, layers=2):
        self.elastic = True
        self.slots_boot = boot
        self.k_max = boot + h
        self.rows_on = boot
        self.plan_gen = 0
        self.layer_va = {l: h for l in range(layers)}
        self.tensors = [types.SimpleNamespace(elastic=True, layer=l, geom=types.SimpleNamespace(row_bytes=1 << 20)) for l in range(layers)]
        self.calls = []

    def rows_of(self, l, k):
        return self.slots_boot + max(0, min(int(k), self.k_max) - self.slots_boot)

    def mapped_rows(self, l):
        return self.rows_on

    def set_k_cap(self, k):
        return 0

    def set_rows(self, k):
        self.calls.append(int(k))
        self.rows_on = int(k)
        return 0


@pytest.fixture
def lend(monkeypatch, tmp_path):
    LR.reset_for_tests()
    monkeypatch.setenv(LR.HOLD_ENV, str(tmp_path / "lend.hold"))
    z = LR.LendRows(_Arena(), pass_post_mib=64.0)
    LR._INSTALLED["lend"] = z
    assert z.grow(4) == 0 and z.lent_levels() == 4
    yield z
    LR.reset_for_tests()


def test_a_move_onto_a_standby_drops_it_and_the_unmap_waits_for_the_expert(lend):
    lend.note_moves([(0, 231, PEER, 30, HOST, 10), (0, 0, PEER, 64, HOST, 11)])
    assert lend.standby[0] == {231: (PEER, 30), 0: (PEER, 64)}
    lend.note_moves([(0, 99, CPU, 5, PEER, 30)])                        # something lands on 231's home: its bytes are gone
    assert lend.standby[0] == {0: (PEER, 64)} and lend.unbacked[0] == {231: 10} and lend.stats["standby_overwritten"] == 1
    assert [m[1] for m in lend.back_moves()] == [0]                     # only the intact standby is switched back
    lend.note_moves([(0, 0, HOST, 11, PEER, 64)])                       # the give-back of expert 0
    assert lend.give_back_finish("test") == -3 and lend.arena.rows_on == 14   # never unmapped under 231
    lend.note_moves([(0, 231, HOST, 10, CPU, 8)])                       # the exchange moves 231 out (a copy)
    assert lend.give_back_finish("test") == 0 and lend.arena.rows_on == 10


def test_a_cpu_expert_in_a_lent_row_goes_back_onto_its_cpu_row_a_host_source_has_no_standby(lend):
    """nemochonk-422b-1222: where experts live in RAM the CPU row IS the standby; only a host source leaves an expert without a way back."""
    lend.note_moves([(1, 7, CPU, 3, HOST, 12)])
    assert lend.standby[1] == {7: (CPU, 3)} and not lend.unbacked.get(1) and lend.stats["no_standby"] == 0
    lend.note_moves([(1, 8, HOST, 2, HOST, 11)])
    assert 8 not in lend.standby[1] and lend.unbacked[1] == {8: 11} and lend.stats["no_standby"] == 1
    lend.standby[1].clear()
    assert lend.give_back_finish("test") == -3


def test_the_hold_file_stops_the_growth_and_gives_the_levels_back(lend, tmp_path, monkeypatch):
    monkeypatch.setattr(LR, "GROW_QUIET_S", 0.0)
    flips = []
    drv = types.SimpleNamespace(job=None, state="idle", IDLE="idle", next_job=5, executor=None, bufswap_flip=lambda mv: flips.append(list(mv)) or True)
    lend.note_moves([(0, 231, PEER, 30, HOST, 10)])
    open(tmp_path / "lend.hold", "w").close()
    assert LR.tick(drv, prefill_waits=False) == "back_start" and flips and flips[0][0][1] == 231
    lend.note_moves([(0, 231, HOST, 10, PEER, 30)])                     # the switch committed
    LR._HOLD["t"] = 0.0
    assert LR.tick(drv, prefill_waits=False) == "back_done" and lend.lent_levels() == 0
    assert LR.tick(drv, prefill_waits=False) is None and lend.lent_levels() == 0      # held: no growth
    os.remove(tmp_path / "lend.hold")
    LR._HOLD["t"] = 0.0
    assert LR.tick(drv, prefill_waits=False) == "grow" and lend.lent_levels() == 4
