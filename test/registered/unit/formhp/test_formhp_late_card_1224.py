# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1223 (CPU only; found by the Qwen line 24.12.): a load on a V100 overtakes the older table record about the same expert. The card gave the fresh copy back, kept
its shadow-book entry, and the switch routed the expert to a row without its bytes: missing from every sum, nobody said so. The REAL PeerSwapData and commit hooks."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pytest
import torch

import test_formhp_einecode_la12_swaps_1113 as LA
from flliper.srt.layers.moe import formhp_control as FC
from flliper.srt.layers.moe import formhp_onecat_tier as OT
from flliper.srt.layers.moe.formhp_swap_cascade import PeerSwapData

TIER, HOST, CPU, E = 4, 0, 3, 7


def _card(where=HOST):
    """A V100 (tier 4) that holds 10, 11, 12 and one free row; expert 7 lives on tier ``where``."""
    ing = LA._Ing([10, 11, 12, -1])
    tm = LA._TMap([[TIER if e in (10, 11, 12) else (where if e == E else 1) for e in range(16)]])
    io = types.SimpleNamespace(ing=ing)
    data = PeerSwapData(types.SimpleNamespace(index=lambda *a: {}, bar=None), None, TIER, 2, tm, arena_io=io)
    h = OT.OneCatCommitHooks(data, OT.OneCatTierExperts(LA._Lib([4]), decode_max_tokens=8), tm, TIER)

    def load(row=3):                                          # what V100PayloadLoader leaves: the bytes LANDED, the book entry
        ing.owner[0][row], ing.state[0][row] = E, 1
        data._shadow[(0, E)], data._shadow_at[(0, row)] = row, E

    def record(seq, *cells):
        cells = LA._cells(*cells)
        nack = h.pre_commit(seq, cells, seq)
        if nack is None:
            FC.apply_cells(tm, cells)
            h.post_cells(seq, cells, seq)
        return nack

    return types.SimpleNamespace(ing=ing, tm=tm, data=data, h=h, load=load, record=record)


def test_the_older_record_does_not_take_the_fresh_copy_away():
    """MUTANT (as it was): the second record passes, expert 7 is routed here, no row holds it."""
    c = _card()
    c.load()                                                  # the host's load of 7, ahead of ...
    assert c.record(1, (0, E, CPU, -1, 5)) is None            # ... the record that took it from the 5090 into RAM
    assert c.ing.local_of(0, E) == 3 and c.data._shadow == {(0, E): 3}
    assert c.record(2, (0, E, TIER, 3, -1)) is None           # the switch
    assert c.ing.local_of(0, E) == 3 and int(c.tm.tier_of[0, E]) == TIER and c.h.adapter._id_table[0].tolist()[3] == E


def test_a_book_entry_without_bytes_is_refused_by_name():
    c = _card(CPU)
    c.load()
    c.ing.owner[0][3], c.ing.state[0][3] = -1, 0              # the copy went, the entry stayed
    nack = c.record(1, (0, E, TIER, 3, -1))
    assert nack is not None and "carries its bytes" in nack[0] and int(c.tm.tier_of[0, E]) == CPU and c.h.stats["stale_copies"] == 1


def test_a_route_to_a_row_without_bytes_never_goes_on_silently():
    c = _card(CPU)
    c.data.commit = lambda cells, job: None                   # a commit that says yes and brings nothing
    with pytest.raises(OT.OneCatTierError, match="without their bytes"):
        c.record(1, (0, E, TIER, 3, -1))


# --- the host does not let it come to that ------------------------------------------------------------------------------------------------------
def _host(lazy=(2, 3)):
    c = FC.HostControl.__new__(FC.HostControl)
    acks = {s: 0 for s in range(4)}
    c.ex = types.SimpleNamespace(_try_read_u32=lambda off, budget: acks[off])
    c.layout = types.SimpleNamespace(ack_flag=lambda s: s, n_peers=4)
    c.lazy_seats, c.counter_base, c.n_sent = frozenset(lazy), 0, 0
    return c, acks


def test_a_load_waits_for_the_record_that_moved_its_expert_and_for_no_other():
    c, acks = _host()
    cells = lambda *es: np.asarray([(0, e, CPU, -1, 1) for e in es], np.int32)  # noqa: E731
    c.n_sent = 1
    c._note_late_cells(cells(7, 8))
    c.n_sent = 2
    c._note_late_cells(cells(9))
    acks.update({0: 2, 1: 2})                                 # the 3080s are through
    assert c.late_expert_open(2, 0, 7) and c.late_expert_open(3, 0, 9)
    assert not c.late_expert_open(2, 0, 6) and not c.late_expert_open(2, 1, 7)          # another expert, another layer: no wait
    assert not c.late_expert_open(0, 0, 7)                    # a seat that acks before the round's result
    acks[2] = 1
    assert not c.late_expert_open(2, 0, 7) and c.late_expert_open(3, 0, 7) and c.late_expert_open(2, 0, 9)
    acks[3] = 2
    acks[2] = 2
    assert not c.late_expert_open(3, 0, 9) and not c._late_cells          # the book empties
    acks[2] = None                                            # a word that could not be read in time is no ack
    c.n_sent = 3
    c._note_late_cells(cells(7))
    assert c.late_expert_open(2, 0, 7)
    c, _ = _host(lazy=())
    c.n_sent = 1
    c._note_late_cells(cells(7))
    assert "_late_cells" not in c.__dict__ and not c.late_expert_open(2, 0, 7)          # a boot without V100s: nothing kept


def _every_record(c, seat, layers, experts):
    """The question as it was asked before: every record that is not taken over yet, searched for every expert."""
    key = (np.asarray(layers, np.int64) << 32) | np.asarray(experts, np.int64)
    out = np.zeros(key.size, np.bool_)
    if seat in c.lazy_seats:
        for n, keys in c._late_cells:
            if c.ex._try_read_u32(seat, 0) is None or not FC.seq_not_older(c.ex._try_read_u32(seat, 0), n % FC.SEQ_MODULUS):
                out |= np.isin(key, keys)
    return out


def test_the_last_record_of_an_expert_answers_for_all_of_them():
    """qwen-1224: the same answers as a search through every open record, in any order of records, questions and acks -- and without a search: a V100 takes records over between two passes of a prompt only, with sixty of
    them open one question cost 4 to 6 ms on the scheduler thread."""
    rng = np.random.default_rng(1224)
    seen = {True: 0, False: 0}
    for _case in range(40):
        c, acks = _host()
        for _step in range(60):
            what = rng.integers(0, 4)
            if what == 0 or not c.n_sent:
                c.n_sent += 1
                n = int(rng.integers(1, 6))
                c._note_late_cells(np.asarray([(int(rng.integers(0, 3)), int(rng.integers(0, 12)), CPU, -1, 1) for _ in range(n)], np.int32))
            elif what == 1:
                s = int(rng.integers(2, 4))
                acks[s] = int(rng.integers(acks[s] or 0, c.n_sent + 1))                       # a card takes them over in order
            else:
                s = int(rng.integers(0, 4))
                ls, es = rng.integers(0, 3, 5), rng.integers(0, 12, 5)
                want = _every_record(c, s, ls, es)
                got = c.late_experts_open(s, ls, es)
                assert got.tolist() == want.tolist()
                assert [c.late_expert_open(s, int(l), int(e)) for l, e in zip(ls, es)] == want.tolist()
                for w in want.tolist():
                    seen[w] += 1
                assert set(c._late_last) == {k for _n, keys in c._late_cells for k in keys.tolist()}     # nothing is kept beyond its records
    assert min(seen.values()) > 300, seen


def test_an_expert_no_record_moves_is_answered_without_a_look_at_a_card_or_a_search(monkeypatch):
    c, _acks = _host()
    for r in range(60):
        c.n_sent += 1
        c._note_late_cells(np.asarray([(0, e, CPU, -1, 1) for e in range(16)], np.int32))
    c.ex = None                                                                               # a read of the control block would raise
    monkeypatch.setattr(FC.np, "isin", lambda *a, **k: (_ for _ in ()).throw(AssertionError("searched")))
    assert not c.late_expert_open(2, 1, 3) and not c.late_experts_open(3, [2] * 4, [1, 2, 3, 4]).any()


def test_every_commit_is_noted_before_its_first_put_and_every_launch_asks():
    import inspect

    from flliper.srt.layers.moe import formhp_bufswap_exec as BX

    src = inspect.getsource(FC.HostControl.send)
    assert "return self._put_out(cells, fp_after, n," in src and "_put_payload(" not in src         # (``send`` counts the record and hands it on: nothing goes out before)
    src = inspect.getsource(FC.HostControl._put_out)
    assert src.index("self._note_late_cells(cells)") < src.index("_put_payload(")
    src = inspect.getsource(BX.BufSwapHost._launch)
    assert src.index("late(int(s_), int(m.layer), int(m.expert))") < src.index("self.board.free_slots(s)")
