# SPDX-License-Identifier: Apache-2.0
"""The Engram rows of a whole prompt for the pipeline (models/deepseek_v41_rows.Rows), out of two small tables in files: every token gets its own rows, they are read in the order the host's card needs them, every one once a
portion, a few portions ahead, and nothing stays behind a prompt that breaks off."""
from __future__ import annotations

import threading
import time
import types

import numpy as np
import pytest
import torch
from test_deepseek_v41_engram_1227 import BLOCKS, HEADS, VOCAB, _bulk_or_skip, _Drive, _idle, _text, engram  # noqa: F401

from flliper.srt.formhp_pd_tools import cut_of
from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_rows as R

CUT = cut_of("0:3 3:1 1:4 0:1 4:1 2:4 0:6")


def pieces_of(n, k):
    at = [n * i // k for i in range(k + 1)]
    return [(a, b - a, 0) for a, b in zip(at, at[1:])]


def plain(eng, text, first, n):
    """[tokens, blocks, 24]: the numbers of the rows, by a plain look at the tokens."""
    st = types.SimpleNamespace(ngram=None)
    if first:
        eng.hashes(text[:first], st)
    return eng.hashes(text[first: first + n], st), st.ngram


def through(eng, rows, text, pieces, need, check=lambda k, l: None):
    """The card's way through the prompt: it takes a piece when it begins it, and loads the rows of a block when it is there."""
    names = {}
    for k, l in need:
        if l == BLOCKS[0]:
            names[k], gram = rows.take(k)
            assert torch.equal(gram, plain(eng, text, *pieces[k][:2])[1])
        i, n = BLOCKS.index(l), pieces[k][1]
        check(k, l)
        got = eng.table[l].load(names[k][i], "cpu")
        h = plain(eng, text, *pieces[k][:2])[0]
        assert torch.equal(torch.cat([got(a, min(a + 300, n)) for a in range(0, n, 300)]), eng.table[l].read(h[:, i])), (k, l)


def test_the_order_is_the_cards_own():
    need = R.needs(CUT, 6, (1, 14))
    assert need[:7] == [(0, 1), (1, 1), (2, 1), (3, 1), (0, 14), (4, 1), (1, 14)] and len(need) == 12
    assert R.needs(cut_of("0:3 3:2 4:3 0:1 2:4 0:2 1:3 0:2"), 7, (1, 14), lag=7).index((0, 14)) > need.index((0, 14))


@pytest.mark.parametrize("n, k", [(6100, 6), (2300, 9), (1000, 1)])
def test_every_token_gets_its_rows_and_the_drive_is_asked_once(engram, monkeypatch, n, k):  # noqa: F811
    _bulk_or_skip(engram)
    text, pieces = _text(n, 11), pieces_of(n, k)
    need, drive = R.needs(CUT, k, BLOCKS), _Drive(monkeypatch)
    rows = R.Rows(engram, text.numpy(), pieces, need)
    through(engram, rows, text, pieces, need)
    distinct = sum(2 * len(np.unique(plain(engram, text, *p[:2])[0][:, i])) for p in pieces for i in range(2))
    rows.close()
    _idle()
    assert drive.take() == distinct and rows.count["rows"] == n * 2 * 3 * HEADS and 2 * rows.count["read"] == distinct
    assert not any(t.under_way for t in engram.table.values()) and not rows.thread.is_alive() and not rows.come


def test_what_is_needed_first_is_read_first_and_not_too_far_ahead(engram, monkeypatch):  # noqa: F811
    _bulk_or_skip(engram)
    text, pieces = _text(6000, 12), pieces_of(6000, 12)
    need, seen, fetch = R.needs(CUT, 12, BLOCKS), [], D._Fp8Table._fetch
    of = {id(t): l for l, t in engram.table.items()}
    monkeypatch.setattr(D._Fp8Table, "_fetch", lambda t, part, some, came: (seen.append((of[id(t)], part)), fetch(t, part, some, came))[1])
    rows = R.Rows(engram, text.numpy(), pieces, need)
    end = time.monotonic() + 20
    while len(seen) < 2 * (R.BESIDE + 1) and time.monotonic() < end:
        time.sleep(0.01)
    time.sleep(0.2)
    _idle()
    assert [l for l, part in seen if part == 0] == [l for _k, l in need[: R.BESIDE + 1]] and len(seen) == 2 * (R.BESIDE + 1)          # (the card has not begun: so many portions and no more)
    ahead = []

    def check(k, l):
        ahead.append(len(seen) // 2 - need.index((k, l)))

    through(engram, rows, text, pieces, need, check)
    rows.close()
    assert max(ahead) <= R.BESIDE + 2 and [l for l, part in seen if part == 1] == [l for _k, l in need]


def test_all_that_is_needed_before_the_next_piece_begins_is_read(engram, monkeypatch):  # noqa: F811
    """A cut may have the card come to block 14 long after it has begun the last piece: more portions stand out then than are read ahead as a rule, and nobody begins a piece any more to say that the reading may go on."""
    _bulk_or_skip(engram)
    monkeypatch.setattr(R, "BESIDE", 2)
    text, pieces = _text(2700, 17), pieces_of(2700, 9)
    need = [(k, 1) for k in range(9)] + [(k, 14) for k in range(9)]
    rows = R.Rows(engram, text.numpy(), pieces, need)
    assert rows.beside == 10
    done = threading.Event()
    threading.Thread(target=lambda: (through(engram, rows, text, pieces, need), done.set()), daemon=True).start()
    assert done.wait(60), "the card waits for rows nobody reads"
    rows.close()
    for cut, lag in (("0:3 3:1 1:4 0:1 4:1 2:4 0:6", 0), ("0:3 3:2 4:3 0:1 2:4 0:2 1:3 0:2", 7), ("0:3 3:2 4:2 0:2 2:3 0:3 1:3 0:2", 7)):
        need = R.needs(cut_of(cut), 13, (1, 14), lag=lag)
        begins = [i for i, (_k, l) in enumerate(need) if l == 1]
        assert max(b - a for a, b in zip(begins, [*begins[1:], len(need)])) <= 9


def test_what_was_read_for_the_beginning_is_not_read_again(engram, monkeypatch):  # noqa: F811
    _bulk_or_skip(engram)
    text, pieces = _text(3000, 13), pieces_of(3000, 2)
    ahead = D.Ahead.of(engram, text[:900], None)
    _idle()
    need, drive = R.needs(CUT, 2, BLOCKS), _Drive(monkeypatch)
    rows = R.Rows(engram, text.numpy(), pieces, need, ahead)
    through(engram, rows, text, pieces, need)
    rows.close()
    h = [plain(engram, text, *p[:2])[0].numpy() for p in pieces]
    there = sum(2 * len(np.unique(h[0][:900, i])) for i in range(2))
    assert ahead.over and drive.take() == sum(2 * len(np.unique(x[:, i])) for x in h for i in range(2)) - there


def test_an_error_is_raised_where_the_card_asks(engram, monkeypatch):  # noqa: F811
    _bulk_or_skip(engram)
    text, pieces, gather = _text(2000, 14), pieces_of(2000, 4), D._Fp8Table._gather
    need, calls = R.needs(CUT, 4, BLOCKS), []

    def some(t, reader, at, w, rows, out=None):
        calls.append(1)
        if len(calls) > 6:
            raise OSError(5, "Engram table read")
        return gather(t, reader, at, w, rows, out)

    monkeypatch.setattr(D._Fp8Table, "_gather", some)
    rows = R.Rows(engram, text.numpy(), pieces, need)
    with pytest.raises(OSError, match="Engram table read"):
        through(engram, rows, text, pieces, need)
    rows.close()
    assert not any(t.under_way for t in engram.table.values()) and not rows.thread.is_alive()


@pytest.mark.parametrize("after", [0, 1, 5])
def test_a_prompt_that_breaks_off_leaves_nothing(engram, monkeypatch, after):  # noqa: F811
    """Whoever still reads stops, whoever waits for a row hears of it, and the tables know no name of that prompt any more. The next one reads as ever."""
    _bulk_or_skip(engram)
    monkeypatch.setattr(R, "LOOK_ROWS", 256)
    text, pieces, go, fetch = _text(6000, 15), pieces_of(6000, 8), threading.Event(), D._Fp8Table._fetch
    monkeypatch.setattr(D._Fp8Table, "_fetch", lambda t, part, some, came: (go.wait(10), fetch(t, part, some, came))[1])
    need = R.needs(CUT, 8, BLOCKS)
    if after:
        go.set()
    rows = R.Rows(engram, text.numpy(), pieces, need)
    through(engram, rows, text, pieces, need[:after])
    names, _gram = rows.take(next(k for k, l in need[after:] if l == BLOCKS[0]))
    waits = rows.come[need[-1]].parts[0]
    threading.Timer(0.1, go.set).start()
    rows.close()
    _idle()
    assert not any(t.under_way for t in engram.table.values()) and not rows.thread.is_alive() and not rows.come and len(names) == 2
    with pytest.raises(RuntimeError, match="nobody reads"):
        waits.result(1.0)
    again = R.Rows(engram, text.numpy(), pieces[:2], R.needs(CUT, 2, BLOCKS))
    through(engram, again, text, pieces[:2], R.needs(CUT, 2, BLOCKS))
    again.close()


def test_portions_that_do_not_fit_the_prompt_are_refused(engram):  # noqa: F811
    with pytest.raises(ValueError, match="portions"):
        R.Rows(engram, _text(100, 1).numpy(), pieces_of(100, 2), [(0, 1), (1, 1)])
    assert VOCAB
