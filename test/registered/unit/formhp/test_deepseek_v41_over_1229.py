# SPDX-License-Identifier: Apache-2.0
"""A prompt's table rows on their way to the card through page-locked memory (models/deepseek_v41_over): what arrives is what was sent, whenever the card reads it; the host stands only where the ring is full; the Engram blocks'
rows and the embedding's go that way; and the pipeline names the time they take by itself."""
from __future__ import annotations

import logging
import random

import numpy as np
import pytest
import torch
from test_deepseek_v41_embed_1227 import folder, table  # noqa: F401
from test_deepseek_v41_engram_1227 import BLOCKS, _bulk_or_skip, _idle, _text, engram  # noqa: F401
from test_deepseek_v41_rows_1228 import CUT, pieces_of, through

from flliper.srt.models import deepseek_v41_embed as E
from flliper.srt.models import deepseek_v41_over as O
from flliper.srt.models import deepseek_v41_pd as PD
from flliper.srt.models import deepseek_v41_rows as R

KINDS = (torch.uint8, torch.int16, torch.int32, torch.float32, torch.bfloat16, torch.int64)


class Late(O.Over):
    """A card that computes only when somebody waits for it, or when it is told to: what it reads then is what stands in the ring by then."""

    def __init__(self, nbytes, part):
        super().__init__("cpu", nbytes, part)
        self.todo, self.through, self.waits = [], 0, 0

    def _launch(self, a, out):
        self.todo.append(lambda: O.Over._launch(self, a, out))

    def _event(self):
        me, n = self, len(self.todo)

        class Event:
            def query(self):
                return me.through >= n

            def synchronize(self):
                me.waits += 1
                me.run(n)

        return Event()

    def run(self, n=None):
        n = len(self.todo) if n is None else n
        while self.through < n:
            self.todo[self.through]()
            self.through += 1


def _some(rng, most):
    kind = rng.choice(KINDS)
    shape = [rng.randint(1, 40) for _ in range(rng.randint(1, 3))]
    shape[0] = rng.randint(1, max(1, most // (int(np.prod(shape[1:])) * torch.empty(0, dtype=kind).element_size())))
    return torch.randint(0, 100, shape, generator=torch.Generator().manual_seed(rng.randrange(1 << 30))).to(kind)


@pytest.mark.parametrize("seed", range(6))
def test_what_arrives_is_what_was_sent_whenever_the_card_reads_it(seed):
    rng, over, sent = random.Random(seed), Late(1 << 14, 1 << 12), []
    for _ in range(120):
        t = _some(rng, 30000)                                # (some of them are longer than the ring)
        was = t.clone()
        sent.append((was, over(t)))
        t.zero_()                                            # (it may change as soon as the call is over)
        if rng.random() < 0.2:
            over.run(rng.randint(over.through, len(over.todo)))
    over.run()
    assert all(torch.equal(a, b) and a.dtype == b.dtype and a.shape == b.shape for a, b in sent)
    assert over.waits > 10 and over.count["bytes"] == sum(a.numel() * a.element_size() for a, _b in sent) and over.count["full ms"] > 0


def test_nobody_stands_while_there_is_room():
    over = Late(1 << 16, 1 << 14)
    for _ in range(4):
        over(torch.ones(1 << 14, dtype=torch.uint8))
    assert over.waits == 0 and len(over.out) == 4
    over(torch.ones(100, dtype=torch.uint8))
    assert over.waits == 1 and over.through == 1             # (for the oldest, and for no other)
    over.run()
    over(torch.ones(1 << 14, dtype=torch.uint8))
    assert over.waits == 1


def test_the_switch_and_what_cannot_be_had(monkeypatch, caplog):
    over, t = Late(1 << 14, 1 << 12), torch.arange(10)
    assert torch.equal(O.send(None, t, "cpu"), t) and torch.equal(O.send(over, t[:0], "cpu"), t[:0]) and not over.todo
    monkeypatch.setenv(O.ENV, "0")
    assert torch.equal(O.send(over, t, "cpu"), t) and not over.todo and O.of("cpu") is None
    monkeypatch.delenv(O.ENV)
    O.send(over, t, "cpu"), O.send(over, t, "meta")
    with pytest.raises(NotImplementedError):                 # (torch's own word: it was asked)
        O.send(over, torch.empty(3, device="meta"), "cpu")
    assert len(over.todo) == 1                               # (neither another card's rows come this way nor what is no ordinary memory)
    from flliper.srt import formhp_registered

    assert O.of("cpu").count["bytes"] == 0
    with monkeypatch.context() as wrong, caplog.at_level(logging.WARNING):
        wrong.setattr(O.Over, "_launch", lambda self, a, out: out.zero_())
        assert O.of("cpu") is None and "other bytes" in caplog.text
    with monkeypatch.context() as wrong:                     # (a card that keeps what it has read once)
        kept = {}
        wrong.setattr(O.Over, "_launch", lambda self, a, out: out.copy_(kept.setdefault(a, self.card[a: a + int(out.numel())].clone())))
        assert O.of("cpu") is None and len(kept) == 2
    monkeypatch.setattr(O, "Over", lambda device: (_ for _ in ()).throw(RuntimeError("no such memory"))), monkeypatch.setitem(formhp_registered._STATE, "refused", [])
    with caplog.at_level(logging.WARNING):
        assert O.of("cpu") is None and "no such memory" in caplog.text and formhp_registered._STATE["refused"] == [("a prompt's table rows", O.BYTES)]
    with pytest.raises(ValueError):
        Late(1 << 10, 1 << 12)


def test_the_engram_rows_of_a_prompt_go_that_way(engram, caplog):  # noqa: F811
    _bulk_or_skip(engram)
    over = O.Over("cpu", 1 << 20, 1 << 16)
    for t in engram.table.values():
        t.over = over
    text, pieces = _text(6100, 11), pieces_of(6100, 6)
    need = R.needs(CUT, 6, BLOCKS)
    rows = R.Rows(engram, text.numpy(), pieces, need)
    through(engram, rows, text, pieces, need)
    read = rows.count["read"]
    with caplog.at_level(logging.INFO, logger=R.logger.name):
        rows.close()
    _idle()
    assert over.count["bytes"] == read * sum(w for _fd, _at, w, _dt in engram.table[BLOCKS[0]].part) + 4 * rows.count["rows"] + 12 * 4 * 256       # (every distinct row once, whose they are, and the scales' values)
    assert "at 12 blocks the card's host stood" in caplog.text


@pytest.mark.parametrize("hidden", [64, 5120])
def test_the_embedding_s_rows_go_that_way(folder, hidden):  # noqa: F811
    t = table(200, hidden)
    f = E.open_table(t, "")
    ids = torch.randint(0, 200, (700,), generator=torch.Generator().manual_seed(3))
    plain = f.on(ids, "cpu")
    f.over = O.Over("cpu", 1 << 18, 1 << 16)
    assert torch.equal(f.on(ids, "cpu"), plain) and torch.equal(plain, t[ids]) and f.over.count["bytes"] == 2 * hidden * len(ids.unique()) + 8 * 700


def test_the_pipeline_names_the_rows_time_by_itself(engram):  # noqa: F811
    """``PD.timed``: what the one card's pieces and the pipeline's segments both count by."""
    class Clock:
        def __init__(self):
            self.names = []

        def over(self, thing, call, name):
            self.names.append((name, call))
            return lambda: self.names.remove((name, call))

    class Text:
        pass

    clock, text = Clock(), Text()
    text.engram = engram
    backs = PD.timed(clock, text)
    assert clock.names.count(("Engram's rows", "load")) == len(BLOCKS) and {n for n, _c in clock.names} <= set(PD.DENSE) | {"search"}
    for back in backs:
        back()
    text.engram = None
    assert not clock.names and len(PD.timed(clock, text)) == len(PD.TIMED)
