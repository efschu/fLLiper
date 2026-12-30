# SPDX-License-Identifier: Apache-2.0
"""A pass that comes while experts are on their way into a partner card's lent rows (formhp_partner_lend), and the passes behind it.

9e40ed63da, the second prompt of the start, 64 rows behind one of 4 096: the lent rows were being filled again. The boards of the 3080s still said "a ring of 36, the rows are my own", the host handed them up to
27 experts a window; the cards saw experts that had landed there and staged all of it in 536 MiB of free memory: 432 MiB of buffers, 35 allocations refused. The round's memory went into the price of the card,
and from then on every pass of every prompt was ONE row wide.

  * the host knows whom it has sent: a card that will not stage in its rows gets its small ring, whatever its board says;
  * what the rows hold beyond the ring is no memory of the pass;
  * a round in the free memory is no measure of the passes that stage in the rows;
  * and no price cuts a pass to where nothing is saved (test_v100_short_rows_1226)."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from types import SimpleNamespace as NS

import numpy as np
import pytest
from test_formhp_exl3_onematrix_1222 import ckpt  # noqa: F401
from test_formhp_lent_stage_1225 import OWN, RING, SEAT as SEAT1, _card
from test_formhp_partner_lend_1225 import FULL, P1, P2, SEAT, V2, Clock, E_, Lent, _decode, _late, _lookups
from test_formhp_peer_ring_line_1225 import MIB, one_pass
from test_formhp_peer_ring_line_1225 import world as ram  # noqa: F401
from test_formhp_peerroom_1104 import HARD, HIDDEN, KNEE, Cuda
from test_formhp_peerroom_1104 import board as plain_board

from flliper.srt import formhp_partner_lend as PL
from flliper.srt import formhp_peer_vram as PV
from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

#: a 3080 of 9e40ed63da: 536 MiB free, 42 to give back, 74 lent rows of 7.9 MiB, a ring of 36, two buffers a row
CARD = dict(free=536.0, ret=42.0, ring=36, rows_mib=585.0, sblob=15.83, phys=0.0234)


@pytest.fixture
def world(monkeypatch):
    for k in (PL.ENV_FILL, PL.ENV_ROWS, PL.ENV_RING, PL.ENV, "FLLIPER_FORMHP_PEER_SHORT_HALF"):
        monkeypatch.delenv(k, raising=False)
    w = Lent(monkeypatch)
    Clock(monkeypatch)
    monkeypatch.setitem(PV._H, "share", NS(stats=w.stats))
    monkeypatch.setitem(PV._H, "ratio", {c: 1.0 for c in range(5)})
    monkeypatch.setattr(PV, "nvml_free_mib", lambda card: None)
    monkeypatch.setattr(PV, "plan_line_mib", lambda: 1024)
    monkeypatch.setattr(PV, "hard_line_mib", lambda: 400)
    for c in w.on_card.values():
        c.row[[PC.ST_PV_FREE, PC.ST_PV_RET, PC.ST_PV_A, PC.ST_PV_AMAX, PC.ST_PV_B, PC.ST_PV_SUB, PC.ST_PV_SBLOB, PC.ST_PV_PHYS]] = CARD["free"], CARD["ret"], 0.0, 2.0, CARD["phys"], 2048, CARD["sblob"], CARD["phys"]

        def say(c=c):
            c.row[PC.ST_PV_LENT_N] = c.n["rounds"]
            c.row[PC.ST_CAP], c.row[PC.ST_PV_POOL] = (CARD["ring"], CARD["rows_mib"]) if c.vacant() else (PC.SMALL_RING, 0.0)

        c.publish = say
        say()
    w.rings = lambda: {t: int(PC.RateModel(NS(stats=w.stats), n_cards=5).table()[1 + SEAT[t], PC.ST_CAP]) for t in w.on_card}
    return w


def _pass(w, rows):
    """The hooks' calls in front of a pass, the host's split, the cards' first window. -> {tier: (experts the host may hand it a window, does it stage in its lent rows)}"""
    PL.tick(True, lambda: rows, False)
    PL.before_prefill(rows, w.boundary)
    out = {}
    for t, ring in w.rings().items():
        c = w.on_card[t]
        c.apply()                                                   # (the records published before the pass, at its start)
        out[t] = (ring, c.enter())
        c.leave()
    return out


def test_the_sequence_of_the_start(world, monkeypatch):
    w, rng = world, np.random.default_rng(1)
    for _ in range(6):                                              # the start's long prompt: every pass stages in the rows
        assert set(_pass(w, 4096).values()) == {(CARD["ring"], True)}
    w.round(_lookups(rng, np.arange(24, 44)))                       # one round of its answer: the fill has gone out
    assert w.lend.flying()
    lying = [t for t, c in w.on_card.items() if c.row[PC.ST_CAP] == CARD["ring"] and w.lend._coming(t)]
    assert lying, "the board of a card where somebody has landed still says that the rows are its own"
    with monkeypatch.context() as m:                                # as it was: the board alone
        m.setattr(PL, "small_rings", dict)
        assert all(w.rings()[t] == CARD["ring"] and w.on_card[t]._why_not() for t in lying)
    got = _pass(w, 64)                                              # the short prompt
    assert all(got[t] == (PC.SMALL_RING, False) for t in lying), got
    assert PV.cap_rows(4600, 1) == (4600, "", None)                 # the prompt of the test plan, planned before the rows are home
    assert set(_pass(w, 4600).values()) == {(CARD["ring"], True)} and w.lend.experts() == 0
    assert PL.small_rings() == {}


def test_a_short_pass_is_planned_and_run_on_the_small_ring(world):
    """What the host prices is what the card then takes: no room of rows that are not its own, no staging of a ring it does not get."""
    w, rng = world, np.random.default_rng(2)
    w.round(_lookups(rng, np.arange(24, 44)))
    t = next(t for t in w.on_card if w.lend._coming(t) and w.on_card[t].vacant())
    v = PV._as_of_the_pass(1 + SEAT[t], PV.view(1 + SEAT[t]), 64)
    assert (v["cap"], v["pool"]) == (PC.SMALL_RING, 0.0)
    v = PV._as_of_the_pass(1 + SEAT[t], PV.view(1 + SEAT[t]), 4096)      # a wide one runs behind the give-back
    assert v["cap"] == CARD["ring"] and v["pool"] == pytest.approx(CARD["ring"] * CARD["sblob"]) and v["pool"] < CARD["rows_mib"]
    assert PL.of_pass(1 + SEAT[P1] + 40, 64) is None


@pytest.mark.parametrize("seed", [3, 4, 5])
def test_the_host_never_hands_a_full_ring_to_a_card_that_stages_in_its_free_memory(world, monkeypatch, seed):
    """Answers, prompts of every length in the middle of a fill, a card that answers late: 60 passes. The other way round (a small ring for a card whose rows are free) costs time, not memory."""
    w, rng = world, np.random.default_rng(seed)
    monkeypatch.setattr(PL, "WAIT_S", 0.01)
    full = small = given_away = 0
    for _ in range(60):
        lo = int(rng.integers(0, E_ - 20))
        _decode(w, rng, np.arange(lo, lo + 20), int(rng.integers(0, 4)))
        _late(w, bool(rng.integers(0, 2)))
        for t, (ring, there) in _pass(w, int(rng.choice([1, 64, 399, 500, 4096]))).items():
            assert there or ring <= PC.SMALL_RING, (t, ring, w.on_card[t].why)
            full, small, given_away = full + (there and ring > PC.SMALL_RING), small + (not there), given_away + (there and ring <= PC.SMALL_RING)
        PL._ST["lend"].prompt = False
    assert full > 30 and small > 30 and given_away < 20, (full, small, given_away)


def test_an_open_job_into_a_lent_row_is_somebody_on_his_way(world):
    """No group flies for him, no book has him before the commit."""
    w = world
    assert set(_pass(w, 64).values()) == {(CARD["ring"], True)}
    (t, l), rows = next((c, r) for c, r in w.lend.rows.items() if c[0] == P1)
    w.d.job = NS(id=99, moves=[(l, 40, 3, 0, t, rows.start)], ring_cells=[])
    w.lend.note_pass()
    assert not w.lend.flying() and w.rings()[P1] == PC.SMALL_RING and w.rings()[P2] == CARD["ring"]
    w.d.job = NS(id=99, moves=[(l, 40, 3, 0, t, 0)], ring_cells=[])      # into a place of the card's own: nothing to it
    w.lend.note_pass()
    assert w.rings()[P1] == CARD["ring"]
    w.d.job = None


def test_a_card_whose_board_has_no_rows_gets_the_small_ring(world):
    """The host's book knows of nobody there, the card's board says that somebody is (its map is its own): the card's word counts."""
    w = world
    assert set(_pass(w, 64).values()) == {(CARD["ring"], True)}
    w.on_card[P1].row[PC.ST_PV_POOL] = 0.0
    w.lend.note_pass()
    assert P1 in w.lend.open and w.rings()[P1] == PC.SMALL_RING and w.rings()[P2] == CARD["ring"]


def test_an_error_of_the_book_hands_every_such_card_one_expert_a_window(world, monkeypatch, caplog):
    w, rng = world, np.random.default_rng(6)
    w.round(_lookups(rng, np.arange(24, 44)))
    monkeypatch.setattr(PL.PartnerLend, "note_pass", lambda self: 1 / 0)
    with caplog.at_level("WARNING"):
        PL.before_prefill(64, w.boundary)
    assert set(w.rings().values()) == {1} and "one expert a window" in caplog.text


def test_the_host_reckons_the_small_ring_as_the_card_does(monkeypatch):
    monkeypatch.setattr(PV, "_P", dict(PV._P))
    monkeypatch.setattr(PV, "_H", dict(PV._H))
    monkeypatch.setattr(PV, "nvml_free_mib", lambda card: None)
    c, brd = Cuda(free=600, reserved=100, allocated=90), plain_board()
    PV.MEM["cuda"] = c
    PV.attach_peer(brd, 1, "cpu")
    PV.set_room_geometry(KNEE, CARD["sblob"], HIDDEN)
    PV.attach_host(brd)
    seen = set()
    try:
        for line in (None, (0.0, 0.0391, 0.0), (9.0, 0.0391, 35.0)):
            PV._P["line"] = line
            brd.stats[1, [PC.ST_PV_A, PC.ST_PV_B, PC.ST_PV_AMAX]] = (0.0, 0.0, 0.0) if line is None else line
            for free in range(380, 1400, 7):
                PV._P["last_free"], PV._P["last_ret"] = free, 20
                brd.stats[1, [PC.ST_PV_FREE, PC.ST_PV_RET]] = free, 20
                mine = PV.ring_cap(PC.SMALL_RING, brd, air=0)
                assert PV.small_ring(1) == mine, (line, free)
                seen.add(mine)
        assert seen == {1, 2, 3, 4}
        assert PV.small_ring(2) == 1                                # a card that has said nothing
    finally:
        PV.detach_peer()
        PV.detach_host()
        PV.MEM["cuda"] = None


def test_a_card_beside_a_landed_expert_takes_no_buffer_of_the_full_ring(ram):  # noqa: F811
    """Its board says the full ring: the rows were its own at the last round. The switch of the one who has landed comes with the next record."""
    ex, st, _mods, _ctl = _card(ram)
    row = ram.share.stats[1 + SEAT1]
    PV._P.update(last_free=600, last_ret=0)
    ex.publish_room()
    assert row[PC.ST_CAP] == RING and st.vacant()
    st.data._shadow[(0, 7)] = OWN + 2
    one_pass(ex, 3, PC.SMALL_RING)
    assert "waits there for his switch" in st.why and st.n["small"] == 1 and row[PC.ST_CAP] == RING
    assert ex.clock.stage_mib == pytest.approx(PC.SMALL_RING * 2 * ram.share.expert_bytes_max / MIB) and ex.clock.sample is False
    st.data._shadow.clear()
    one_pass(ex, 4)
    assert st.n["rounds"] == 1 and ex.clock.sample is True
    plain = _card(ram, tails={})[0]
    one_pass(plain, 4)
    assert plain.clock.sample is True                               # a card without lent rows: every round is one


def test_the_clock_hands_the_word_on(ram, monkeypatch):  # noqa: F811
    ex, st, _mods, _ctl = _card(ram)
    got = []
    monkeypatch.setattr(PV, "prefill_end", lambda tokens, **kw: got.append(kw["sample"]))
    monkeypatch.setattr(ex.clock.spans, "cuda", False)
    for shadow in ({}, {(0, 7): OWN + 2}):
        st.data._shadow.clear()
        st.data._shadow.update(shadow)
        end = ex.clock.end

        def closing():
            ex.clock.spans.cuda = True                              # (the branch of a card, on none)
            try:
                return end()
            finally:
                ex.clock.spans.cuda = False

        with monkeypatch.context() as m:
            m.setattr(ex.clock, "end", closing)
            m.setattr(ex.clock.spans, "resolve", lambda: {k: 0.0 for k in ("h2d", "convert", "compute", "resident", "wait_copy", "wait")})
            m.setattr(PC, "_pfclock_stream_sync", lambda: False)
            m.setattr(PC.torch.cuda, "synchronize", lambda *a: None)
            one_pass(ex, 3, PC.SMALL_RING)
    assert got == [True, False]


@pytest.mark.parametrize("sample, width", [(False, 4096), (True, None)])
def test_one_round_in_the_free_memory_leaves_the_price_as_it_was(monkeypatch, sample, width):
    """The nine rounds of the start: eight take 13 MiB beside the rows, the ninth 264 beside a ring of one. ``sample=True`` = as it was: 248 MiB more for every pass."""
    monkeypatch.setattr(PV, "_P", dict(PV._P, samples=type(PV._P["samples"])(maxlen=getattr(PV._P["samples"], "maxlen", None))))
    monkeypatch.setattr(PV, "nvml_free_mib", lambda card: None)
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_SHORT_HALF", "0")       # (the price alone)
    monkeypatch.setattr(PV, "plan_line_mib", lambda: 1024)
    c, brd = Cuda(free=536, reserved=100, allocated=90), plain_board()
    PV.MEM["cuda"] = c
    PV.attach_peer(brd, 1, "cpu")
    PV.set_room_geometry(KNEE, CARD["sblob"], int(CARD["phys"] * MIB / 16) + 1)
    PV.attach_host(brd)
    try:
        for n, took, staged in [(683, 13, 0.0)] * 8 + [(64, 264, CARD["sblob"])]:
            PV.prefill_begin()
            c.peak = c.allocated + took * MIB
            assert PV.prefill_end(n, stage_mib=staged, sample=sample or n > 64) == pytest.approx(took)
        a, amax = brd.stats[1, PC.ST_PV_A], brd.stats[1, PC.ST_PV_AMAX]
        assert bool(amax > 200.0) == sample and a < 5.0, (a, amax)
        brd.stats[1, [PC.ST_PV_FREE, PC.ST_PV_RET, PC.ST_CAP, PC.ST_PV_RING]] = CARD["free"], CARD["ret"], CARD["ring"], 64
        monkeypatch.setitem(PL._ST, "lend", NS(of_pass=lambda card, rows: (float(CARD["ring"]), CARD["rows_mib"])))
        rows, note, _b = PV.cap_rows(4096, 1)
        assert rows == (width or 64), note
        assert HARD == 400.0
    finally:
        PV.detach_peer()
        PV.detach_host()
        PV.MEM["cuda"] = None


def test_the_rows_beyond_the_ring_are_no_memory_of_the_pass(world):
    """74 rows, a ring of 36 at two a piece: 15 MiB nobody can allocate."""
    w = world
    for c in w.on_card.values():
        c.row[PC.ST_PV_FREE], c.row[PC.ST_PV_RET] = 400.0 + 1.5 * 48 + 1.0, 0.0
        c.row[PC.ST_PV_POOL] = 5000.0
    v = PV._as_of_the_pass(1 + SEAT[P1], PV.view(1 + SEAT[P1]), 4096)
    assert v["pool"] == pytest.approx(CARD["ring"] * CARD["sblob"])


def test_the_neighbours_say_the_same(world):
    assert FULL and {P1, P2, V2} == set(world.on_card)
