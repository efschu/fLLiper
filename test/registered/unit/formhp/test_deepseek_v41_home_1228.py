# SPDX-License-Identifier: Apache-2.0
"""DS41 HOME: rows between eight tables on the card and as many planes in host RAM (models/deepseek_v41_home). Every byte at its place, in as few copies as the places allow."""
import types

import numpy as np
import pytest
import torch

from flliper.srt.formhp_talks_ram import Store, pinned
from flliper.srt.models import deepseek_v41_home as H

DEV = "cuda" if torch.cuda.is_available() else "cpu"
WIDTHS = (288, 128, 288, 128, 288, 128, 576, 256)               # bytes a page of two tokens has in each table


def home(pages=4000, places=9000):
    g = torch.Generator().manual_seed(1)
    tables = [torch.randint(0, 255, (pages, w), dtype=torch.uint8, generator=g).to(DEV) for w in WIDTHS]
    return H.Home(tables, Store(places, WIDTHS, driver=pinned(0) if DEV == "cuda" else None))


def back_and_forth(h, at, to):
    """The pages leave, their places on the card are written over, they come back."""
    want = [t.clone() for t in h.tables]
    h.out(at, to)
    here = torch.from_numpy(np.asarray(at)).to(DEV)
    for t, w, r in zip(h.tables, want, h.store.rows):
        assert np.array_equal(r[to], w[here].cpu().numpy())
        t[here] = 255
    h.into(to, at)
    assert all(torch.equal(t, w) for t, w in zip(h.tables, want))


def test_what_follows_one_another_is_one_copy_a_table():
    h = home()
    back_and_forth(h, np.arange(3000), h.store.take(3000))
    assert h.there[:1] + h.there[2:] == h.back[:1] + h.back[2:] == [3000, 8] and h.width == 2080 and not h._bounce
    assert "into host RAM 6 MB in" in h.said() and ", 8 copies), back 6 MB in" in h.said()


def test_a_few_long_stretches_are_a_few_copies(monkeypatch):
    monkeypatch.setattr(H, "RUN", 100)
    h = home()
    a, b, c = (h.store.take(n) for n in (400, 50, 900))
    h.store.back(b)
    at = np.concatenate([np.arange(100, 500), np.arange(1500, 2400)])
    back_and_forth(h, at, np.concatenate([a, c]))
    assert h.back[2] == 16 and not h._bounce


@pytest.mark.parametrize("n,piece", [(1000, 300), (900, 300), (299, 300), (300, 300), (301, 300), (7, 3)])
def test_scattered_places_go_by_way_of_two_buffers(monkeypatch, n, piece):
    monkeypatch.setattr(H, "PIECE", piece)
    h, some = home(), np.random.default_rng(n)
    places = h.store.take(9000)
    to = some.permutation(places)[:n]
    back_and_forth(h, np.arange(500, 500 + n), to)
    assert len(h._bounce) == 2 and h.back[2] == 8 * -(-n // piece)          # on the card they follow one another
    back_and_forth(h, np.sort(some.permutation(4000)[:n]), some.permutation(places)[:n])


def test_nothing_and_what_does_not_fit_together():
    h = home()
    assert h.out(np.zeros(0, np.int64), np.zeros(0, np.int64)) < 1 and h.there[0] == h.there[2] == 0
    with pytest.raises(ValueError, match="3 pages on the card and 2"):
        h.out(np.arange(3), h.store.take(2))


def test_the_card_does_what_has_to_be_over_first():
    """The copies wait for the events they are given, on their own stream; the host waits for none of them."""
    h, seen = home(), []
    h.stream = types.SimpleNamespace(wait_event=lambda e: seen.append(e), record_event=lambda: types.SimpleNamespace(synchronize=lambda: seen.append("over")))
    real, torch.cuda.stream = torch.cuda.stream, lambda s: real(None)
    try:
        h.into(h.store.take(10), np.arange(10), ["a round", "the drafter"])
    finally:
        torch.cuda.stream = real
    assert seen == ["a round", "the drafter", "over"]


def test_a_driver_that_page_locks_nothing_more_costs_a_copy_and_not_the_server(monkeypatch):
    """A 5090 had 123 GiB registered and refused 25 MB. The way's own buffers are ordinary memory then, every byte still finds its place. MUTANT (``torch.empty(..., pin_memory=True)``): the keeper's thread, or the pass that waits for a
    load, ends with "CUDA error: out of memory"."""
    import contextlib

    from flliper.srt import formhp_pin_fallback as F

    whole, asked = torch.empty, []

    def empty(*a, pin_memory=False, **k):
        if pin_memory:
            asked.append(a)
            raise RuntimeError("CUDA error: out of memory")
        return whole(*a, **k)

    h = home()
    if h.stream is None:
        done = types.SimpleNamespace(synchronize=lambda: None)
        h.stream = types.SimpleNamespace(record_event=lambda: done, wait_event=lambda _e: None)
        monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())
    before = int(F.PIN_FALLBACK["n"])
    monkeypatch.setattr(torch, "empty", empty)
    some = np.random.default_rng(3).permutation(h.store.take(9000))[:700]
    back_and_forth(h, np.arange(500, 1200), some)
    assert len(h._bounce) == 2 and len(asked) == 2 * len(WIDTHS)
    got = h.rings([h.tables[0][:40], h.tables[3][5:9]])
    assert torch.equal(got[0], h.tables[0][:40].cpu()) and torch.equal(got[1], h.tables[3][5:9].cpu())
    assert F.PIN_FALLBACK["n"] - before == len(asked) == 2 * len(WIDTHS) + 2


@pytest.mark.parametrize("n,piece", [(3000, 1000), (3001, 1000), (40, 1000), (1000, 1000)])
def test_out_of_ordinary_memory_everything_goes_by_way_of_the_two_buffers(monkeypatch, n, piece):
    """No page of the store is page-locked: a copy from there would be the driver's own, 2 GB/s and behind all the card has to do. Pages that follow one another are one stretch in the host's half, too. MUTANT (the way by the runs alone):
    no buffer is made."""
    monkeypatch.setattr(H, "PIECE", piece)
    h = home()
    assert h.store.direct is (DEV == "cuda")
    h.direct = False
    places, takes, take = h.store.take(9000), [], np.take
    monkeypatch.setattr(H.np, "take", lambda *a, **k: takes.append(1) or take(*a, **k))
    back_and_forth(h, np.arange(500, 500 + n), places[2000: 2000 + n])
    assert len(h._bounce) == 2 and h.back[2] == h.there[2] == 8 * -(-n // piece) and not takes
    two = np.concatenate([places[100: 100 + n // 2], places[5000: 5000 + n - n // 2]])
    back_and_forth(h, np.arange(100, 100 + n), two)
    back_and_forth(h, np.arange(100, 100 + n), np.random.default_rng(n).permutation(places)[:n])
    assert takes


def test_the_rows_in_host_ram_are_ordinary_memory_unless_somebody_asks(monkeypatch):
    """MUTANT (the driver's pages, as before): 10 GB of conversations take the place of as many experts in what the driver page-locks for a card."""
    from flliper.srt.models import deepseek_v41_keep as K

    monkeypatch.delenv(K.ENV_PINNED, raising=False)
    assert not K.page_locked() and Store(64, WIDTHS).direct is False
    monkeypatch.setenv(K.ENV_PINNED, "1")
    assert K.page_locked()
