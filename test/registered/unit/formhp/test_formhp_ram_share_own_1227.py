"""FORMHP-RAM-SHARE, the first card takes experts in host RAM, too: its kernel against the twin, what a layer costs when it does, and that every lookup is computed once -- by the processor, by the partner the
request names, or by the first card. CPU only (Triton interpreter)."""
from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt.layers.moe import formhp_ram_share as RS  # noqa: E402
from test_formhp_ram_share_1225 import _board, _host, _Rows  # noqa: E402


def _own(sh, z=2, fn=None, K=6, rows=8):
    return RS.OwnShare(sh, device="cpu", layers=sh.L, hidden=8, top_k=K, max_rows=rows, z=z, base=_Rows(sh, fn))


@pytest.mark.parametrize("z", [1, 2, 3])
def test_the_kernel_is_its_twin(z):
    g, sh = np.random.default_rng(3), _board()
    own, rnd = _own(sh, z), torch.zeros(1, dtype=torch.int64)
    some = 0
    for i in range(24):
        s = np.where(g.random((1 + i % 8, 6)) < 0.6, g.choice(g.integers(0, sh.R, 6), (1 + i % 8, 6)), -1).astype(np.int32)
        ok, take, l = (g.random(sh.R) < 0.7).astype(np.int8), g.integers(0, z + 1, RS.MOST + 1).astype(np.int32), int(g.integers(sh.L))
        rnd.fill_(70 + i)
        left, mine = own.split(l, torch.from_numpy(s), torch.from_numpy(ok), rnd, torch.from_numpy(take))
        want = RS.own_reference(s, ok, take, z, 70 + i)
        assert np.array_equal(left.numpy(), want[0]) and np.array_equal(mine.numpy(), want[1]) and int(own.words_h[(70 + i) % RS.RING, l]) == want[2]
        assert int(own.taken(70 + i)[l]) == len(np.unique(want[1][want[1] >= 0]))
        some += int((want[1] >= 0).any())
    assert some > 5 and not own.taken(5).any()


def test_a_layer_ends_first_when_both_work():
    c = RS.Costs(2, 4)
    for m in range(1, 9):
        for _ in range(4):
            c.cpu.add(m, 110.0 + 400.0 * m)
    assert [c.rest(m)[1] for m in range(5)] == [0, 0, 0, 0, 0] and c.rest(3)[0] == pytest.approx(1310.0, rel=1e-3)         # nobody has measured the first card
    c.first, c.own_most = (600.0, 450.0), 2
    assert [c.rest(m)[1] for m in range(6)] == [0, 0, 1, 1, 2, 2]
    assert c.rest(2)[0] == pytest.approx(600.0, rel=1e-2) and c.rest(5)[0] == pytest.approx(1310.0, rel=1e-2)
    c.floor.y, c.floor.n = 200.0 * 10, 10.0                                                                                 # and a partner's table counts on it
    c.own, c.each = [100.0, 100.0], [600.0, 600.0]
    t = c.layers_us(0, 4)
    assert t[2, 0] == pytest.approx(600.0, rel=1e-2) and t[4, 1] == pytest.approx(max(700.0, c.rest(3)[0]), rel=1e-2)


def test_the_first_cards_price_is_what_the_rounds_say():
    """Start 29: 1 021 us at the start, 4 to 5 ms while the exchange used the same link. MUTANT (the start's figure for good): the card goes on taking them."""
    c = RS.Costs(2, 4)
    for m in range(1, 9):
        for _ in range(4):
            c.cpu.add(m, 110.0 + 800.0 * m)
    c.first, c.own_most = (1000.0, 350.0), 2
    assert c.rest(2)[1] >= 1 and c.own_us(2) == 1350.0
    for _ in range(3):
        c.note_first([0, 1, 1], [90.0, 4500.0, 4700.0])
    assert c.own_us(1) == pytest.approx(4600.0, rel=0.02) and c.own_us(2) == pytest.approx(4600.0 * 1.35, rel=0.02) and c.own_us(3) == float("inf")
    assert [c.rest(m)[1] for m in range(1, 5)] == [0, 0, 0, 0]
    for n in range(200):                                    # nobody takes any: the figure grows old and the start's is tried again
        c.note_first([0, 0, 0], [90.0, 90.0, 90.0])
        if c.rest(2)[1]:
            break
    assert 5 < n < 80
    for _ in range(12):
        c.note_first([2, 1], [1500.0, 1100.0])
    assert c.own_us(1) < 2000.0 and c.rest(3)[1] >= 1


def test_every_lookup_is_computed_once():
    g, sh, E = np.random.default_rng(11), _board(), 32
    tiers = torch.from_numpy(g.integers(0, 4, (sh.L, E)).astype(np.uint8))
    rnd = torch.zeros(1, dtype=torch.int64)
    h = _host(sh, tier=tiers, round_word=rnd)
    assert h.own_slots(0, torch.zeros((1, 6), dtype=torch.int32)) is None
    h.ok.fill_(1), h.take.fill_(1), h.seat.copy_(torch.tensor([0, 1, 0]))
    seen = []
    h.own = _own(sh, 2, lambda l, x, mine, w: seen.append(mine.clone()) or torch.full((int(mine.shape[0]), 8), 2.0))
    h.own.take.fill_(2)
    for i in range(20):
        rnd.fill_(i + 1)
        l, T = i % sh.L, 1 + i % 8
        s = torch.from_numpy(np.where(g.random((T, 6)) < 0.6, g.integers(0, 9, (T, 6)), -1).astype(np.int32))
        ids, w = torch.from_numpy(g.integers(0, E, (T, 6))), torch.from_numpy(g.random((T, 6), dtype=np.float32))
        door, out = h.deal(l, ids, w, s)
        left, mine = h.own_slots(l, door)
        partner = (out.view(torch.int32) < 0) & (s >= 0)
        assert torch.equal(partner.int() + (left >= 0).int() + (mine >= 0).int(), (s >= 0).int())
        total = torch.zeros((T, 8))
        h.compute(l, torch.zeros((T, 8)), mine, w), h.add(l, None, mine, w, total)
        assert torch.equal(seen[-1], mine) and float(total.min()) == 2.0 and not h.own._part


def test_the_books_of_a_round_know_who_took_what():
    sh = _board()
    now = [1]
    h = _host(sh, cursor=lambda: now[0])
    h.own = _own(sh, 2)
    h.check()
    for r in range(1, 5):
        for l in range(sh.L):
            h.given[r % RS.RING, l] = RS.word(r, 5, -1, 0, 0, 0)
            h.own.words_h[r % RS.RING, l] = RS.word(r, 5, -1, 2, 0, 0)
    now[0] = 6
    h.check()
    c = h.count
    assert (c["rounds"], c["ram"], c["own"], c["cpu"], c["wrong"]) == (4, 60, 24, 36, 0) and "first=6.0" in h.line()


def test_it_is_built_before_the_store_is_laid_out_and_takes_some_once_it_is(caplog, monkeypatch):
    import logging
    import types

    caplog.set_level(logging.INFO)
    sh = _board()
    h, geo = _host(sh), types.SimpleNamespace(hidden_size=8, top_k=6)
    monkeypatch.setenv("FLLIPER_FORMHP_RAM_SHARE_OWN", "0")
    RS._attach_own(h, sh, device="cpu", geometry=geo, max_rows=8)
    assert h.own is None
    monkeypatch.setenv("FLLIPER_FORMHP_RAM_SHARE_OWN", "2")
    rows = _Rows(sh)
    rows.warm_fmt = lambda tokens=(): (True, "warm")
    monkeypatch.setattr(RS, "_partner_base", lambda: lambda *a, **k: rows)
    sh.active = False
    RS._attach_own(h, sh, device="cpu", geometry=geo, max_rows=8)
    assert h.own is not None and h.own.off is None and not h.own.take.any()
    for m in range(1, 9):
        for _ in range(4):
            h.costs.cpu.add(m, 110.0 + 400.0 * m)
    h.tick()
    assert h.own.off is None and not h.own.take.any()                          # nothing before the store is there
    sh.active = True
    monkeypatch.setattr(RS.OwnShare, "test_rows", lambda self, ok: "fine")
    monkeypatch.setattr(RS.OwnShare, "measure", lambda self: (600.0, 450.0))
    h.tick()
    assert h.own.off == "" and h.own.take[:, :6].tolist() == [[0, 0, 1, 1, 2, 2]] * 2 and h.ok.all()
    monkeypatch.setenv(RS.ENV, "0")
    h.tick()
    assert not h.own.take.any()


def test_rows_that_are_wrong_leave_the_table_empty(caplog, monkeypatch):
    sh = _board()
    h = _host(sh)
    h.own = _own(sh)
    monkeypatch.setattr(RS.OwnShare, "test_rows", lambda self, ok: (_ for _ in ()).throw(RuntimeError("the sum is off")))
    h.tick()
    assert "the sum is off" in h.own.off and "takes none itself" in caplog.text and not h.own.take.any() and h.costs.first is None
    h.tick()                                                                   # asked once
