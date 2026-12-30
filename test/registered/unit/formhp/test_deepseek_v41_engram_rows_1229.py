# SPDX-License-Identifier: Apache-2.0
"""The Engram rows of a round of DeepSeek-V4.1 by one call of C++ (models/deepseek_v41_engram_rows), on small tables in real files:

  * they are the rows ``Engram.hashes`` and ``_Fp8Table.read`` give, for a text's beginning, behind an image, for the last row of a table and one that lies on two pages, past the page cache and through it, from RAM or not;
  * several conversations' in one call: each behind its own tokens, each where it was told, and nothing else is written;
  * by the library's own thread: the gate's word comes behind the last row, and never if one could not be had;
  * the rounds of one conversation and of several, launched one behind the other, say what they say row by row, and the rows of the drafts are asked for in front of the launch that waits for them."""

from __future__ import annotations

import json
import os
import struct
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

import test_deepseek_v41_ahead_1227 as AH
import test_deepseek_v41_together_1228 as TO
from test_deepseek_v41_ahead_1227 import DEV, _nobody_owes_the_next_test_a_row, text_of  # noqa: F401
from test_deepseek_v41_step_1227 import first_of_equals, torch_forms  # noqa: F401

from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_engram_rows as R

played = AH.played
VOCAB = AH.VOCAB


def written(folder, blocks, rows, dim):
    """The two tables in a file each, as the checkpoint has them; every row is another one. The head's length puts rows across the pages' edges."""
    names = {}
    for l, n in zip(blocks, rows):
        base, file = f"model.layers.{l}.engram.embedding.", f"part-{l}.safetensors"
        x = torch.sin(torch.arange(n * dim).double() * (0.37 + 0.01 * l)).float()
        codes = x.to(torch.float8_e4m3fn).view(torch.uint8).numpy()
        scales = np.random.default_rng(l).integers(126, 129, size=n * dim // 32, dtype=np.uint8)
        head = json.dumps({base + "weight": {"dtype": "F8_E4M3", "shape": [n, dim], "data_offsets": [0, codes.size]},
                           base + "scale": {"dtype": "F8_E8M0", "shape": [n, dim // 32], "data_offsets": [codes.size, codes.size + scales.size]}}).encode()
        (folder / file).write_bytes(struct.pack("<Q", len(head)) + head + codes.tobytes() + scales.tobytes())
        names |= {base + "weight": file, base + "scale": file}
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": names}))


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    """The small model with its Engram rows in files, and who reads a round's."""
    folder, real, mp = tmp_path_factory.mktemp("engram"), D._Fp8Table, pytest.MonkeyPatch()
    e = dict(engram_max_ngram_size=4, engram_n_heads=AH.HEADS, engram_vocab_size=40)
    written(folder, AH.BLOCKS, AH.buckets(e), AH.DIM)
    mp.setattr(AH, "Table", lambda _path, layer, dim: real(str(folder), layer, dim))
    try:
        got = AH.make_toy()
    finally:
        mp.undo()
    got[0].engram.rounds = R.of(got[0].engram)
    assert got[0].engram.rounds is not None
    return got


@pytest.fixture(autouse=True)
def _the_reader_s_thread_needs_nobody(monkeypatch):
    """The card may be at the gate before the rows are, with the host waiting for the round already: the thread that reads them opens it."""
    monkeypatch.setattr(AH.Card, "patience", 20.0)


@pytest.fixture()
def engram(toy):
    return toy[0].engram


def _same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b))


def _before(e, seed):
    return None if seed is None else e.behind(text_of(9, seed), 9)


@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("keep", [0, 64, 4096])
def test_the_rows_are_those_of_the_way_before(engram, paged, keep):
    rows, seen = R.Rows(engram, keep, paged), [set(), set()]
    for k in range(120):
        before, tokens = _before(engram, None if k % 7 == 0 else 100 + k), torch.tensor(text_of(1 + k % 6, k))
        if k % 11 == 5:
            tokens[k % len(tokens)] = VOCAB + 3                                    # an image's
        h = rows.hashes(before, tokens)
        assert torch.equal(h, engram.hashes(tokens, types.SimpleNamespace(ngram=before)))
        for i in range(2):
            seen[i] |= set(h[:, i].flatten().tolist())
        assert _same(rows.read(before, tokens), R.plain(engram, before, tokens)), k
        assert _same(rows.read(before, tokens), R.plain(engram, before, tokens)), k
    for s, t in zip(seen, engram.table.values()):
        fd, at, w, _dt = t.part[0]
        assert max(s) == int(os.fstat(fd).st_size - at) // (w + w // 32) - 1       # the last row of the table was among them
        assert any((at + r * w) % 4096 + w > 4096 for r in s)                      # and one on two pages
    calls, asked, kept, reads, _ns, _out, _wait, cached, *_early = rows.stats()
    assert calls == 240 and (kept == 0) == (keep == 0) and reads == 2 * (asked - kept)
    if not paged and not rows.apart:
        assert cached == 0
    elif keep == 0:
        assert cached == 240
    if keep == 4096:
        assert kept > asked / 2                                                    # (every lookup came twice)
    rows.close()


@pytest.mark.parametrize("by_itself", [False, True])
def test_several_texts_in_one_call_each_to_its_own_place(engram, by_itself):
    rows, e = engram.rounds, engram
    for k in range(40):
        texts = [(_before(e, None if (k + j) % 5 == 0 else 7 * k + j), torch.tensor(text_of(1 + (k + j) % 4, 31 * k + j))) for j in range(1 + k % 4)]
        out, at, places = np.full((24, *rows.shape), 7.5, np.float32), 1, []
        for _before_it, tokens in texts:
            places.append(at)
            at += len(tokens) + 1                                                  # a place between two of them is nobody's
        parts = [(rows.text(b, t), p) for (b, t), p in zip(texts, places)]
        word = np.zeros(1, np.int64)
        asked = rows.start(parts, out, word.ctypes.data, 5 + k)
        if by_itself:                                                              # .. and the word alone says it
            t0 = time.monotonic()
            while word[0] != 5 + k:
                assert time.monotonic() - t0 < 30
        else:
            asked.end()
            assert word[0] == 5 + k
        mine = np.zeros(len(out), bool)
        for (b, t), p in zip(texts, places):
            assert _same([torch.from_numpy(out[p: p + len(t), i].copy()) for i in range(2)], R.plain(e, b, t))
            mine[p: p + len(t)] = True
        assert (out[~mine] == 7.5).all()
        asked.end()


def test_rows_that_are_only_likely_are_in_ram_when_they_are_wanted(engram):
    rows = R.Rows(engram)
    before, tokens = _before(engram, 5), torch.tensor(text_of(6, 8))
    seq = rows.text(before, tokens)
    rows.start([(seq[:6], 0), (seq[3:], 0)], None).end()                           # the first three, the last three
    assert rows.stats()[:4] == [0, 0, 0, 0] and rows.stats()[8] == 1 and rows.stats()[9] > 0
    assert _same(rows.read(before, tokens), R.plain(engram, before, tokens))
    calls, asked, kept, reads = rows.stats()[:4]
    assert calls == 1 and kept == asked and reads == 0
    with pytest.raises(ValueError):
        rows.start([(seq[:3], 0)], None)
    rows.close()


def test_what_does_not_fit_is_refused(engram):
    rows, seq = engram.rounds, engram.rounds.text(None, [1, 2, 3])
    good = np.zeros((4, *rows.shape), np.float32)
    for parts, out in (([(seq, 2)], good), ([(seq, -1)], good), ([(seq[:3], 0)], good), ([(seq, 0)], good.astype(np.float64)), ([(seq, 0)], good[:, ::-1]), ([(seq, 0)], good[..., :-1])):
        with pytest.raises(ValueError):
            rows.start(parts, out)
    rows.start([(seq, 1)], good).end()


def test_a_row_that_cannot_be_had_opens_nothing(engram, tmp_path):
    """The file ends too early: the caller hears of it, the word does not come; the next ones are served."""
    folder = tmp_path / "short"
    folder.mkdir()
    n = [int(p.sum()) for p in engram.primes]
    written(folder, AH.BLOCKS, n, AH.DIM)
    short = types.SimpleNamespace(**{k: getattr(engram, k) for k in ("n", "pad", "heads", "dim", "mult", "primes", "offs", "mapped")}, table={l: D._Fp8Table(str(folder), l, AH.DIM) for l in AH.BLOCKS})
    rows, tokens = R.Rows(short, 0), torch.tensor(text_of(4, 3))
    path = folder / f"part-{AH.BLOCKS[1]}.safetensors"
    whole, size = path.read_bytes(), path.stat().st_size
    os.truncate(path, size // 2)
    word, out = np.zeros(1, np.int64), np.zeros((4, *rows.shape), np.float32)
    asked = rows.start([(rows.text(None, tokens), 0)], out, word.ctypes.data, 9)
    with pytest.raises(OSError, match="Engram rows of a round"):
        asked.end()
    with pytest.raises(OSError):
        rows.read(None, tokens)
    assert word[0] == 0
    with open(path, "r+b") as f:                                                   # (the same file: the reader has it open)
        f.write(whole)
    assert _same(rows.read(None, tokens), R.plain(engram, None, tokens))
    rows.start([(rows.text(None, tokens), 0)], out, word.ctypes.data, 10).end()
    assert word[0] == 10
    rows.close()


def test_another_table_s_rows_are_not_taken(engram, monkeypatch, caplog):
    """The check at the start; and the switch."""
    plain = R.plain
    monkeypatch.setattr(R, "plain", lambda *a: [t + 1 for t in plain(*a)])
    assert R.of(engram) is None and "NOT IN USE" in caplog.text
    monkeypatch.setattr(R, "plain", plain)
    monkeypatch.setenv(R.ENV, "0")
    assert R.of(engram) is None
    monkeypatch.delenv(R.ENV)
    assert R.of(engram) is not None


class Watched:
    """What the reader was asked for in front of each launch, or while it was on its way."""

    def __init__(self, x):
        rows, self.seen = x.text.engram.rounds, []
        self.rows, asked, start, launch = rows, [], rows.start, x.launch

        def begun(parts, out, word=0, number=0):
            if out is x.ahead._rows:
                asked.append(sum(len(seq) - 3 for seq, _at in parts))
            return start(parts, out, word, number)

        def launched(rung, *a, **k):
            n, got = rung % getattr(AH.S, "RUNG", 16), launch(rung, *a, **k)
            self.seen.append((n - AH.S.APART if n > AH.S.APART else n, sum(asked)))
            asked.clear()
            return got

        rows.start, x.launch = begun, launched

    def off(self):
        del self.rows.start


@played
@pytest.mark.parametrize("on", [True, False])
@pytest.mark.parametrize("prompt,right,gate,filed", [(1, 0.8, True, False), (17, 0.95, True, True), (40, 0.0, True, False), (33, 0.8, False, False)])
def test_the_rounds_of_one_conversation(toy, monkeypatch, on, prompt, right, gate, filed):
    monkeypatch.setenv(R.ENV, str(int(on)))
    x = AH.Served(toy, prompt, right, False, gate, filed)
    before, w = toy[0].engram.rounds.stats()[0], Watched(x)
    try:
        ids = text_of(prompt, prompt)
        x.answer(ids, 70)
        st, token = x.prompt(ids)
        judge = AH.Judge(x, ids + [token])
        x.ahead.begin(st, x)
        for i in range(69):
            token = x.ahead.token(prompt + i, token)
            judge.says(token)
            x.card.idle()
        x.ahead.land()
    finally:
        w.off()
    calls = toy[0].engram.rounds.stats()[0] - before
    if not on:
        assert calls == 0 and all(asked == 0 for _n, asked in w.seen)
        return
    assert calls >= x.launched
    assert all(asked == n - 1 for n, asked in w.seen) and any(n > 1 for n, _ in w.seen)


@played
@pytest.mark.parametrize("who,right", [((0, 2), 0.9), ((3, 1), 0.6), ((1, 2, 3), 0.9), ((2, 0, 3, 1), 0.8)])
def test_the_rounds_of_several(toy, who, right):
    x = TO.Several(toy, len(who), right, False, open_=who, filed=right > 0.75)
    before, w = toy[0].engram.rounds.stats()[0], Watched(x)
    try:
        for k in who:
            x.comes(k, text_of(9 + 17 * k, k))
        first = True
        while min(len(x.said[k]) for k in who) < 40:
            x.decode(who, first)
            first = False
        x.ahead.land()
    finally:
        w.off()
    assert all(asked < n for n, asked in w.seen) and any(asked > 1 for _n, asked in w.seen)
    assert toy[0].engram.rounds.stats()[0] - before <= 2 * x.launched + 4 * len(who)            # one call for all of them, not one each


def test_what_the_log_says(engram):
    rows = R.Rows(engram)
    assert rows.said() == ""
    rows.read(None, torch.tensor([3, 4])), rows.read(None, torch.tensor([3, 4]))
    line = rows.said()
    assert "2 lookups of 2.0 tokens" in line and "RAM" in line and rows.said() == ""
    rows.close()


@played
def test_a_launch_that_failed_lays_nothing_into_the_next_round(toy, monkeypatch):
    """Its rows come late, and the next round begins from another token meanwhile: that one has its own rows and no word of the last one's."""
    x = AH.Served(toy, 9, 1.0, filed=True)
    ids = text_of(21, 9)
    x.answer(ids, 40)
    st, token = x.prompt(ids)
    x.ahead.begin(st, x)
    rows, launch, late = toy[0].engram.rounds, x.launch, []
    start, take = rows.start, x.s.trunk.embed.take
    try:
        rows.start = lambda *a: (late.append(1), start(*a))[1]

        def fails(*a, **k):
            raise RuntimeError("no launch")

        x.launch = fails
        x.s.trunk.embed.take = lambda t: (time.sleep(0.3), take(t))[1]
        x.s.trunk.embed.at.clear()
        with pytest.raises(RuntimeError, match="no launch"):
            x.ahead.token(21, token)
        assert x.ahead._laying and late
        x.card.run()                                                               # (the words of the round that did not go out)
    finally:
        del rows.start
    x.launch, x.prepared = launch, 0
    x.s.trunk.embed.take = take
    judge = AH.Judge(x, ids + [token])
    for i in range(30):
        token = x.ahead.token(21 + i, token)
        judge.says(token)
        x.card.idle()
    x.ahead.land()


class Copies:
    """The text's own proposals (deepseek_v41_repeat.Texts), told by the answer."""

    def __init__(self, x, at):
        self.x, self.at, self.seen, self.used = x, at, {}, 0

    def begin(self, talk, *_a):
        pass

    over = stood = heard = goes_on = begin

    def look(self, talk, known, most):
        a = self.x.ahead.who[0].at
        self.seen[talk] = [self.x.oracle.answer[a + i] for i in range(1, most + 1) if a + i in self.x.oracle.answer] if a % 3 else []
        return self.seen[talk]

    def choose(self, talk, known, ids, sure, most, worth):
        got = self.seen[talk]
        self.used += bool(got)
        return (got, [0.99] * len(got), 0, 40) if got else (ids, sure, len(ids), 0)


@played
def test_the_rows_of_the_text_s_own_proposals_are_read_beside_the_drafter(toy):
    x = AH.Served(toy, 4, 0.3)
    x.conversation = lambda i=0: ()
    x.ahead.texts = c = Copies(x, None)
    ids = text_of(15, 4)
    x.answer(ids, 90)
    st, token = x.prompt(ids)
    judge = AH.Judge(x, ids + [token])
    early = toy[0].engram.rounds.stats()[8]
    x.ahead.begin(st, x)
    for i in range(80):
        token = x.ahead.token(15 + i, token)
        judge.says(token)
        x.card.idle()
    x.ahead.land()
    assert c.used > 5 and toy[0].engram.rounds.stats()[8] - early >= c.used


@pytest.mark.parametrize("match,early", [(3, False), (7, False), (8, True), (20, True)])
def test_a_short_repeat_is_not_read_ahead(monkeypatch, match, early):
    from flliper.srt.models import deepseek_v41_repeat as T
    from flliper.srt.speculative import formhp_text_repeat as TR

    monkeypatch.delenv(TR.ENV, raising=False)
    texts = object.__new__(T.Texts)
    held = T.Held(types.SimpleNamespace(follow=lambda more, want: ([5, 6, 7][:want], match)))
    texts.on, texts.held, texts._there = TR.on, {0: held}, lambda h: True
    assert texts.look(0, 4, 7) == ([5, 6, 7] if early else []) and held.seen == (4, [5, 6, 7], match) and texts.look(1, 4, 7) == []


def _asked_for(toy, monkeypatch, fails=0):
    """A conversation whose reader says when it is waited for: the count of launches, and whether one is being made. ``fails``: the so many-th rows of a round's drafts cannot be had."""
    x = AH.Served(toy, 6, 0.95, filed=True)
    log, state, rows, launch = [], {"in": False, "n": 0, "asked": 0}, toy[0].engram.rounds, x.launch
    start = rows.start

    def begun(parts, out, word=0, number=0):
        got, end = start(parts, out, word, number), None
        if word:
            state["asked"] += 1
            mine = state["asked"]
            end = got.end

            def ended():
                log.append((mine, state["in"], state["n"]))
                end()
                if mine == fails:
                    raise OSError(5, "Engram rows of a round: played")

            got = types.SimpleNamespace(end=ended)
        return got

    def launched(*a, **k):
        state["in"], state["n"] = True, state["n"] + 1
        try:
            return launch(*a, **k)
        finally:
            state["in"] = False

    monkeypatch.setattr(rows, "start", begun, raising=False)
    x.launch = launched
    ids = text_of(18, 6)
    x.answer(ids, 60)
    st, token = x.prompt(ids)
    x.ahead.begin(st, x)
    return x, ids, token, log, state


@played
def test_nobody_waits_for_the_rows_behind_a_launch(toy, monkeypatch):
    """The thread that reads them opens the gate by itself: the host asks whether all went well when the round is over, once for each, and in front of the next one's."""
    x, ids, token, log, state = _asked_for(toy, monkeypatch)
    judge = AH.Judge(x, ids + [token])
    for i in range(50):
        token = x.ahead.token(18 + i, token)
        judge.says(token)
        x.card.idle()
    x.ahead.land()
    assert state["asked"] > 10 and len(log) >= state["asked"] - 1 and [mine for mine, _in, _n in log] == list(range(1, len(log) + 1))
    assert not any(inside for _mine, inside, _n in log)


@played
def test_rows_that_could_not_be_had_are_said_with_their_reason(toy, monkeypatch):
    x, _ids, token, log, state = _asked_for(toy, monkeypatch, fails=4)
    with pytest.raises(OSError, match="played"):
        for i in range(50):
            token = x.ahead.token(18 + i, token)
    assert log[-1][0] == 4 and state["asked"] == 4                                   # (no further round was launched behind it)
