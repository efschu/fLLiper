# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD for DeepSeek-V4.1 (models/deepseek_v41_pd): a prompt's middle in wide pieces on the home card, driven by the keep test's toy server, tree and requests. What stands behind it is held against the
sequence form that read the prompt from its first token on, and so is every token of the answer."""
import logging
import random
import subprocess
import sys
import threading
import time
import types
import weakref

import pytest
import torch
from test_deepseek_v41_ahead_1227 import make_toy, text_of
from test_deepseek_v41_keep_1227 import Chat, chat, like, toy  # noqa: F401
from test_deepseek_v41_step_1227 import HID, first_of_equals, torch_forms  # noqa: F401
from test_formhp_pd_card_1228 import books, stand_in
from test_formhp_pd_supply_1228 import Toy

from flliper.srt import formhp_pd_plan as PLAN
from flliper.srt.formhp_pd_supply import CARD, OWN, RAM, THERE, Source
from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_pd as PD


class Store(Toy):
    """The toy model's six experts, the same ones in every block, some here and some there."""

    def __init__(self, c, seed):
        super().__init__(max(c.kv_sources), c.experts, seed)
        ex = torch.randn((c.experts, HID, HID), generator=torch.Generator().manual_seed(3)) / HID ** 0.5
        self.w = {(b, e): ex[e] for b, e in self.w}

    def shuffled(self):
        """Somebody has moved experts between two pieces."""
        for k in self.way:
            self.way[k] = self.rng.choice((OWN, RAM, "card", "push"))


@pytest.fixture
def wide(chat, monkeypatch):
    monkeypatch.setenv(PD.ENV, "2"), monkeypatch.setenv(PD.ENV_HELP, "1")
    monkeypatch.setenv(PD.ENV_RING, "4")
    for name, v in (("LEAST", 8), ("MOST", 120), ("STEP", 2), ("RING", 4), ("WAVE", 2), ("RANGE", 18)):
        monkeypatch.setattr(PD, name, v)

    def make(rows=48, end=True, **kw):
        monkeypatch.setenv(PD.ENV_ROWS, str(rows)), monkeypatch.setenv(PD.ENV_END, str(int(end)))
        x = chat(**kw)
        s, store = x.s, Store(x.text.cfg, kw.get("seed", 0))
        kernel = lambda *a: store.kernel(*a)   # noqa: E731
        s.middle = x.middle = PD.Middle(x.text, lambda: store, lambda: kernel, None)
        s._no_pass, x.store, x.theirs, x.upper, rest = (lambda: None), store, [], [], x.text.rest
        rows_, run = x.text.rows, s.middle.run
        monkeypatch.setattr(x.text, "rest", lambda own, shared, st: (x.upper.append((st.pos, int(own[0].shape[0]))), rest(own, shared, st))[1])

        def way(is_wide, fn):
            def seen(ids, st, *a, **k):
                x.theirs.append((st.pos, len(ids), is_wide))
                if is_wide:
                    store.shuffled()
                return fn(ids, st, *a, **k)
            return seen

        s.middle.run = way(True, run)
        monkeypatch.setattr(x.text, "rows", way(False, rows_))
        return x

    return make


def by_way(x):
    return [(a, n) for a, n, w in x.theirs if w], [(a, n) for a, n, w in x.theirs if not w and n > 1]


def helped(x, monkeypatch, kernel=None, places=256):
    """The experts of the way CARD stand on two cards that compute them for the wide pieces (formhp_pd_help, a thread each)."""
    from test_formhp_pd_help_1228 import adds, cards_of

    store, blocks, shuffled = x.store, max(x.text.cfg.kv_sources), x.store.shuffled
    store.seats, store.home, sources = (0, 1), {}, store.sources

    def moved():
        shuffled()
        store.home.clear()
        for b in range(blocks):
            n = [0, 0]
            for e in range(store.experts):
                if store.way[(b, e)] == CARD:
                    s = (b + e) % 2
                    store.home[(b, e)], n[s] = (s, n[s]), n[s] + 1

    store.shuffled = moved
    store.sources = lambda b: [Source(CARD, (b, *store.home[(b, e)])) if s.way == CARD else s for e, s in enumerate(sources(b))]
    store.block = lambda seat, b: torch.stack([store.w[(b, e)] for _s, e in sorted((slot, e) for (y, e), (s, slot) in store.home.items() if y == b and s == seat)])
    help, parts, told = cards_of(store, blocks, store.experts, x.text.cfg.top_k, rows=places, kernel=kernel or adds, hidden=HID)
    x.middle.helpers = lambda: help
    return help, parts, told


@pytest.mark.parametrize("n,pieces,rows,end,places", [(150, (), 80, True, 256), (260, (64, 64), 72, True, 40), (200, (30,) * 4, 48, False, 256), (230, (90,), 110, True, 64)])
def test_other_cards_compute_what_they_hold(wide, monkeypatch, n, pieces, rows, end, places):
    """The answer and the state are the sequence form's (:meth:`Chat.ask` holds them against it) when a part of every block's experts is computed where it stands, a piece in one go or, with fewer places at the
    cards than it has rows, in two."""
    x = wide(rows, end)
    help, _parts, told = helped(x, monkeypatch, places=places)
    try:
        ids = text_of(n, n + 1)
        x.learn(ids, 10)
        _c, said = x.ask(ids, 10, pieces=pieces)
        total, k = x.middle.supply.total, x.middle.count["pieces"]
        assert len(said) == 10 and k and total[THERE] > 0 and total[CARD] == 0 and not x.middle.count["given up"] and told == {0: ["in", "out"] * k, 1: ["in", "out"] * k}
        assert help.total["blocks"] > 0 and not help.off and x.middle.supply.help is help
        monkeypatch.setenv(PD.ENV_HELP, "0")
        x.learn(ids, 3)
        x.ask(text_of(n, n + 2), 3, pieces=pieces, judged=False)
        assert total[CARD] > 0 and len(told[0]) == 2 * k
    finally:
        help.close()


def test_a_card_that_fails_costs_a_piece_no_more(wide, monkeypatch, caplog):
    """The piece is computed once more with its experts brought over, and so is every one behind it."""
    from test_formhp_pd_help_1228 import adds

    x, n = wide(80), [0]

    def kernel(*a):
        n[0] += 1
        if n[0] == 6:
            raise torch.OutOfMemoryError("CUDA out of memory")
        adds(*a)

    help, _parts, _told = helped(x, monkeypatch, kernel)
    try:
        ids = text_of(230, 17)
        x.learn(ids, 8)
        with caplog.at_level(logging.WARNING):
            _c, said = x.ask(ids, 8, pieces=(90,))
        assert len(said) == 8 and "out of memory" in help.off and not x.middle.off and not x.middle.count["given up"] and x.middle.count["pieces"] == 3 and x.middle.supply.total[CARD] > 0
        assert sum("HELP OFF" in r.getMessage() for r in caplog.records) == 1 and x.store.ring is None and x.middle.supply.thread is None
    finally:
        help.close()


@pytest.mark.parametrize("nth", [1, 4])
def test_a_card_that_stands_until_its_next_round_gets_it(wide, monkeypatch, caplog, nth):
    """Start 54, 28.12.: both 3080s stood in a call of the driver's that waits for the card to be idle, on which their next round waited already. The host waited 50 s for their answers and then computed
    four pieces alone, 20 s, before it sent that round. Now the round is the next thing that goes out; the card comes back with it, leaves its places, and the prompt comes to its end, its other pieces wide."""
    from test_formhp_pd_help_1228 import adds

    from flliper.srt import formhp_pd_help as H

    monkeypatch.setattr(H, "ANSWER_S", 0.4), monkeypatch.setattr(H, "LEAVE_S", 0.1)
    x, n, round_ = wide(60), [0], threading.Event()

    def kernel(*a):
        n[0] += 1
        if n[0] == nth:
            assert round_.wait(20)
        adds(*a)

    help, parts, told = helped(x, monkeypatch, kernel)
    experts, at, run, rows = x.text.experts, [], x.middle.run, x.text.rows
    x.middle.run = lambda ids, *a, **k: at.append(("wide", time.monotonic())) or run(ids, *a, **k)
    try:
        ids = text_of(230, 23)
        x.learn(ids, 8)
        monkeypatch.setattr(x.text, "rows", lambda ids, *a, **k: at.append(("round", time.monotonic())) or rows(ids, *a, **k))
        monkeypatch.setattr(x.text, "experts", lambda *a: round_.set() or experts(*a))
        with caplog.at_level(logging.WARNING):
            _c, said = x.ask(ids, 8, pieces=(50, 50))                                           # (every row, window and token of it is held against the sequence form)
        ways = [w for w, _t in at]
        k = ways.index("round")
        assert len(said) == 8 and k and at[k][1] - at[k - 1][1] < 2.5 and "wide" in ways[k + 1:], ways
        assert "has not answered" in help.off and not help.owed and not x.middle.off and not x.middle.count["given up"] and x.middle.supply.total[CARD] > 0
        until = time.monotonic() + 5
        while any(p.inside for p in parts):
            assert time.monotonic() < until
            time.sleep(1e-3)
        assert all(t.count("in") == t.count("out") for t in told.values()) and sum("HELP OFF" in r.getMessage() for r in caplog.records) == 1
    finally:
        round_.set()
        help.close()


@pytest.mark.parametrize("n,pieces,rows", [(150, (), 80), (200, (30,) * 4, 120), (201, (16,) * 9, 90), (260, (64, 64), 72), (300, (100,), 100), (173, (7, 9, 31), 70)])
def test_the_whole_prompt(wide, n, pieces, rows):
    """However the runtime cuts it: the prompt runs through the lower blocks in wide pieces to its last token, and the last piece's rows go on through the upper ones, once. The runtime's last pass finds its
    row. (:meth:`Chat.ask` holds every row, window and token of it against the sequence form.)"""
    x = wide(rows)
    ids = text_of(n, n)
    x.learn(ids, 12)
    x.theirs.clear()
    _c, said = x.ask(ids, 12, pieces=pieces)
    mine, rest = by_way(x)
    assert mine[0][0] == 0 and all(a + k == b for (a, k), (b, _k) in zip(mine, mine[1:])) and sum(mine[-1]) == n and all(k <= rows for _a, k in mine)
    assert set(rest) <= {(0, n)}                                                                # (the sequence form it is held against)
    assert x.upper == [(n, x.text.owed(max(x.text.cfg.kv_sources)))] and x.middle.tail is None and mine[-1][1] >= 69
    assert len(said) == 12 and x.middle.count["pieces"] == len(mine) and not x.middle.count["given up"] and not x.middle.off
    assert x.store.ring is None and x.middle.supply.thread is None


@pytest.mark.parametrize("n,pieces,rows", [(150, (), 48), (200, (30,) * 4, 48), (201, (16,) * 9, 40), (260, (64, 64), 30), (300, (100,), 48), (173, (7, 9, 31), 12)])
def test_the_middle_and_the_end(wide, n, pieces, rows):
    """(FLLIPER_FORMHP_PD_END=0) However the runtime cuts the prompt: the middle runs in wide pieces up to the prompt's last tokens, those go the other way, nothing is computed twice."""
    x = wide(rows, end=False)
    ids = text_of(n, n)
    x.learn(ids, 12)
    x.theirs.clear()
    _c, said = x.ask(ids, 12, pieces=pieces)
    mine, rest = by_way(x)
    end = n - x.text.owed(max(x.text.cfg.kv_sources))
    assert mine[0][0] == 0 and all(a + k == b for (a, k), (b, _k) in zip(mine, mine[1:])) and end - 1 <= sum(mine[-1]) <= end and all(k <= rows for _a, k in mine)
    assert len(said) == 12 and x.middle.count["pieces"] == len(mine) and not x.middle.count["given up"] and not x.middle.off
    at = sum(mine[-1])
    for a, k in [r for r in rest if r[0] >= at][: 1]:
        assert a == at
    assert x.store.ring is None and x.middle.supply.thread is None


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("end", [True, False])
def test_the_state_is_the_other_ways(wide, monkeypatch, seed, end):
    """Row for row, to the bit but where the sum of an expert's few rows was rounded another way: the compressed rows and their keys behind the whole prompt, by both ways."""
    ids, got = text_of(260, 20 + seed), []
    for way in ("2", "0"):
        x = wide((96, 80, 70, 120)[seed] if end else (48, 30, 22, 48)[seed], end, seed=seed)
        monkeypatch.setenv(PD.ENV, way)
        x.ask(ids, 1, pieces=((64, 64), (), (31, 90), (200,))[seed], judged=False)
        assert bool(x.middle.count["pieces"]) == (way == "2")
        got.append([t[: 260 // x.text.cfg.ratios[s]].float().clone() if t.dtype != torch.uint8 else D.unpack_rows(t[: 260 // x.text.cfg.ratios[s]])
                    for table in (x.s.fixed.rows, x.s.fixed.keys) for s, t in sorted(table.items())])
    for a, b in zip(*got):
        same = (a == b).all(-1).float().mean()
        assert same > 0.75 and float((a - b).norm(dim=-1).div(b.norm(dim=-1).clamp_min(1e-9)).max()) < 0.8, float(same)


def test_a_short_prompt_goes_as_ever(wide, monkeypatch):
    for end, least in ((False, 8), (True, 71)):
        monkeypatch.setattr(PD, "LEAST", least)
        x = wide(end=end)
        ids = text_of(70, 1)
        x.learn(ids, 5)
        x.ask(ids, 5)
        assert x.middle.count["pieces"] == 0 and x.middle.supply is None and not x.upper


def told_to_the_prices(x):
    """What every pass of the runtime from here on adds to ``PD.OTHER_PASSES``: [(its tokens, those left to it, how often it was told)]."""
    each, pieces = [], x.s._wide_pieces

    def seen(first, slots, lens, whole, reqs):
        was = PD.OTHER_PASSES["n"]
        left = pieces(first, slots, lens, whole, reqs)
        each.append((sum(lens), left, PD.OTHER_PASSES["n"] - was))
        return left

    x.s._wide_pieces = seen
    return each


def test_a_pass_of_a_prompt_in_wide_pieces_is_told_to_the_prices(wide, monkeypatch):
    """formhp_chunk_fit learns what a pass of so many rows takes: neither a pass in front of which wide pieces ran, nor one that found its tokens computed, is such a pass. The next prompt, which goes as ever, is, although the last
    one's name still stands. MUTANTS: only a piece counts (the passes behind it "take nothing"); the end of the old prompt counts for the new one's first pass."""
    x = wide(80)
    each = told_to_the_prices(x)
    x.ask(text_of(300, 9), 2, pieces=(30,) * 9, judged=False)
    assert len(each) >= 9 > x.middle.count["pieces"] > 0 and all(left == 0 and told > 0 for _n, left, told in each)
    each.clear()
    monkeypatch.setattr(PD, "LEAST", 10 ** 6)
    x.ask(text_of(90, 4), 2, pieces=(40,), judged=False)
    assert len(each) == 2 and all(left == n and told == 0 for n, left, told in each)


def test_pieces_too_narrow_for_the_end_leave_it(wide):
    """The upper blocks read the prompt's last 69 tokens, out of one piece: where the card has no room for one that wide they go through all blocks as ever."""
    x = wide(48)
    ids = text_of(200, 77)
    x.learn(ids, 5)
    x.ask(ids, 5)
    mine, rest = by_way(x)
    assert not x.upper and 130 <= sum(mine[-1]) <= 131 and [r for r in rest if r[0]] == [(sum(mine[-1]), 200 - sum(mine[-1]))]


def test_what_a_piece_leaves(wide, monkeypatch):
    """Behind every piece stand either enough tokens for the upper blocks or none, and it is never wider than the card allows, however the room changes from one to the next."""
    m, rng, ends = wide(120).middle, random.Random(5), set()
    owed = m.text.owed(m.last)
    assert owed == 69
    for whole in (70, 137, 138, 139, 200, 333, 1000):
        for first in (0, 40, 66):
            for most in (30, 68, 70, 76, 100, 120, None):
                at, n = first, 1
                while at < whole and n:
                    room = most or rng.choice((40, 70, 90, 120))
                    monkeypatch.setenv(PD.ENV_ROWS, str(room))
                    n = m.next_piece(at, whole)
                    assert 0 <= n <= room and ((at + n) % 2 == 0 or at + n == whole)
                    at += n
                assert at == whole or whole - at >= min(owed, whole - first), (whole, first, most, at)
                assert at == whole or most is None or most < owed or 0 < whole - first < owed and first, (whole, first, most, at)
                ends.add(at == whole)
    assert ends == {True, False}


@pytest.mark.parametrize("seed", range(3))
def test_the_rows_the_upper_blocks_get(wide, monkeypatch, seed):
    """The prompt's last 69 rows behind the last lower block, out of the last wide piece, against the sequence form's over the whole prompt."""
    x, got, want = wide((96, 70, 120)[seed], seed=seed), [], {}
    rest, ids = x.text.rest, text_of((250, 141, 120)[seed], 90 + seed)
    monkeypatch.setattr(x.text, "rest", lambda own, shared, st: (got.extend(t.clone() for t in own), rest(own, shared, st))[1])
    x.ask(ids, 1, pieces=(40, 60), judged=False)
    last = max(x.text.cfg.kv_sources)
    monkeypatch.setattr(x.text, "tap", lambda what, l, t: want.__setitem__(l, t.clone()) if what == "h" else None)
    x.text.rows(torch.tensor(ids), D.V41State.new(x.text.cfg), x.s.trunk.embed[torch.tensor(ids)])
    h, pre = got
    owed = x.text.owed(last)
    ref = want[last - 1][-owed:]
    off = (h - ref).flatten(1).norm(dim=1) / ref.flatten(1).norm(dim=1)
    assert h.shape[0] == pre.shape[0] == owed == 69 and like(h, ref) and float(off.median()) < 1e-3


def test_what_is_kept_of_a_prompt_is_what_the_other_way_keeps(wide, monkeypatch):
    """The place to go on from behind the prompt's last token, and what the next questions find: the same with wide pieces to the prompt's end, with the end left out, and without any."""
    said = []
    for way, end in (("0", True), ("2", False), ("2", True)):
        x = wide(100, end, right=0.9)
        monkeypatch.setenv(PD.ENV, way)
        ids, found, whole = text_of(130, 31), [], []
        for turn in range(3):
            x.learn(ids, 8)
            cached, answer = x.ask(ids, 8, pieces=(64, 64))
            found.append(cached)
            whole.append(sorted(a.at for a in x.keeper.held if a.whole))
            ids = ids + answer + text_of(75, 50 + turn)
        assert bool(x.middle.count["pieces"]) == (way == "2") and bool(x.upper) == (way == "2" and end)
        said.append((found, whole, answer))
    assert said[0] == said[1] == said[2] and said[0][0][1] > 120 and said[0][1][0]


def test_one_piece_is_the_whole_prompt(wide):
    """A prompt of one pass and one piece: that pass's own answer is the row the upper blocks have just computed. One of fewer tokens than those blocks read has them all in its tail."""
    x = wide(100)
    for n in (100, 40, 11):
        ids = text_of(n, 60 + n)
        x.learn(ids, 6)
        x.upper.clear()
        x.ask(ids, 6)
        assert x.upper == [(n, min(n, x.text.owed(max(x.text.cfg.kv_sources))))]


def test_nothing_stands_between_two_passes(wide, monkeypatch):
    """What the pieces of a pass took of the card goes back before the runtime decides on the next one, also in the midst of a middle; the middle goes on where it is."""
    x, seen = wide(24), []
    real = x.s._wide_pieces

    def looked(first, *a):
        assert x.store.ring is None
        left = real(first, *a)
        seen.append((first, x.store.ring is None, x.middle.st is not None and x.middle.st.pos))
        return left

    monkeypatch.setattr(x.s, "_wide_pieces", looked)
    x.ask(text_of(300, 4), 2, pieces=(30,) * 8)
    assert all(free for _f, free, _p in seen) and len({p for _f, _r, p in seen if p}) > 3


def test_a_conversation_goes_on(wide):
    """What is kept of a prompt that was read in wide pieces is taken up by the next question, and its new middle runs in wide pieces again."""
    x = wide(40, right=0.9)
    ids = text_of(110, 3)
    for turn in range(3):
        x.learn(ids, 8)
        cached, said = x.ask(ids, 8, pieces=(50, 40))
        assert (cached > 0) == (turn > 0)
        ids = ids + said + text_of(84, 40 + turn)
    assert x.middle.count["pieces"] >= 3 and x.middle.count["prompts"] == 3


@pytest.mark.parametrize("leaves,end", [(1, True), (2, True), (3, True), (5, True), (2, False)])
def test_the_client_goes_while_the_middle_is_ahead(wide, leaves, end):
    """The runtime has seen 20 tokens of the prompt, or 40, the model has computed more: what is kept is what the runtime knows of, and both the same beginning and another prompt are right behind it."""
    x = wide(80 if end else 48, end)
    ids = text_of(220, 7)
    x.ask(ids, 4, pieces=(50,) * 4 if leaves == 5 else (20,) * 6, leaves=min(4, leaves), judged=False)
    assert x.middle.req is None and x.store.ring is None and x.middle.supply.thread is None and x.middle.tail is None and x.middle.row is None
    assert not (leaves == 5) or x.upper == [(220, x.text.owed(max(x.text.cfg.kv_sources)))]      # (it goes when the whole prompt has been computed and the runtime does not know it yet)
    other = text_of(180, 8)
    for text in (ids, other, ids):
        x.learn(text, 6)
        x.ask(text, 6, pieces=(60, 60))
    assert not x.middle.off


def test_the_card_has_no_room(wide, caplog):
    """An allocation the card refuses in the middle of a piece: the state is what it was, the prompt goes on the other way, the next one tries narrower pieces."""
    x = wide(48)
    ids, real, n = text_of(220, 9), x.store.kernel, [0]

    def kernel(*a):
        n[0] += 1
        if n[0] == 25:
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 320.00 MiB")
        real(*a)

    x.store.kernel, tokens = kernel, x.middle.token_bytes
    x.learn(ids, 6)
    with caplog.at_level(logging.WARNING):
        x.ask(ids, 6, pieces=(80, 60))
    assert x.middle.count["given up"] == 1 and not x.middle.off and x.middle.token_bytes > tokens and any("GIVEN UP" in r.getMessage() for r in caplog.records)
    pieces = x.middle.count["pieces"]
    more = text_of(200, 10)
    x.learn(more, 6)
    x.ask(more, 6)
    assert x.middle.count["pieces"] > pieces


def test_memory_that_is_refused_behind_a_piece_leaves_the_state_as_it_was(wide, monkeypatch, caplog):
    """The blocks are through, the state moves out of the piece's memory and the last rows are copied for the blocks above: every single allocation of that is refused once. The state is what it was to the bit, its
    standing windows and open groups with it -- they are all a caller has to go back to. RED before: they held the new rows already, and the prompt went on over them without a word."""
    x = wide(140)
    m, ids, embed = x.middle, torch.tensor(text_of(201, 31)), x.s.trunk.embed
    piece = lambda st, a, e: m.run(ids[a:e], st, lambda: embed[ids[a:e]], None, e == 201)   # noqa: E731
    st = x.s.fixed.state()
    assert piece(st, 0, 81) and st.place is not None and any(o is not None for o in st.open.values())
    st.tapped = {l: torch.full((3, HID), 1.0 + l) for l in x.text.taps}                                                 # (somebody else's, from before)

    def stands():
        t = [*st.window, *(p for o in st.open.values() for p in (o or (None,))), *(st.tapped[l] for l in sorted(st.tapped)), st.ngram, st.place[0], *(p for s in sorted(st.place[1]) for p in st.place[1][s]),
             *(table[s][: st.pos // x.text.cfg.ratios[s]] for table in (st.rows, st.keys) for s in sorted(table))]
        return st.pos, sorted(st.tapped), [None if v is None else v.clone() for v in t]

    real, through, left = torch.Tensor.clone, m._through, [-1]

    def clone(t, *a, **k):
        if left[0] >= 0:
            left[0] -= 1
            if left[0] < 0:
                raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 200.00 MiB")
        return real(t, *a, **k)

    refs, held, back = [], [], m.give_back

    def armed(*a, **k):
        out = through(*a, **k)
        refs[:] = [weakref.ref(t) for t in (*out[0], *out[1].values())]
        left[0] = n
        return out

    monkeypatch.setattr(torch.Tensor, "clone", clone), monkeypatch.setattr(m, "_through", armed)
    monkeypatch.setattr(m, "give_back", lambda: (held.append(sum(r() is not None for r in refs)), back())[1])
    before, refused = stands(), 0
    for n in range(60):
        done, left[0] = piece(st, 81, 201), -1
        if done:
            break
        refused, m.count["given up"], m.tail, now = refused + 1, 0, None, stands()
        assert held == [0], "what the piece had for the blocks above is still held when its memory goes back"
        held.clear()
        assert now[:2] == before[:2] and all((a is None and b is None) or torch.equal(a, b) for a, b in zip(now[2], before[2], strict=True)), n
    assert done and refused == len(x.text.taps) + 2 + len(m.tail[1]), "the drafter's rows, the streams and what they are mixed with, the picks"
    other = x.s.fixed.state()
    monkeypatch.undo()
    assert not caplog.records or all("GIVEN UP" in r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING and r.name == PD.__name__)
    assert st.pos == 201 and other.pos == 0


@pytest.mark.parametrize("cut", [60, 100, 102, 104, 120, 201])
def test_the_blocks_above_fail_and_the_pass_is_run_again(wide, monkeypatch, cut):
    """The last piece is through, its state stands, and the blocks above have no memory. Nobody may go back to the beginning of the piece then, for its windows are written over (RED before: the keeper still offered it),
    and the runtime, which asks for the same pass again, gets the right answer or none, with a reason."""
    x = wide(120)
    ids, real, read, n, said = text_of(201, 33), x.text.rest, x._read, [0], None

    def fails(*a):
        n[0] += 1
        k, st = x.keeper, x.middle.st
        back = k.was is not None and k.was[0] is st
        assert not back and st.pos == len(ids), "the keeper would set the conversation back over the windows of the last piece"
        if n[0] == 1:
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 200.00 MiB")
        return real(*a)

    def again(*a):
        try:
            return read(*a)
        except torch.OutOfMemoryError:
            return read(*a)

    x.learn(ids, 6)
    monkeypatch.setattr(x.text, "rest", fails), monkeypatch.setattr(x, "_read", again)
    try:
        _c, said = x.ask(ids, 6, pieces=(cut,))
    except RuntimeError as exc:
        assert any(why in str(exc) for why in ("nobody has its last row", "nothing is kept there", "continues at position")), exc
    assert n[0] >= 1 and x.middle.count["pieces"] >= 2 and (said is None or len(said) == 6)


def test_what_the_last_piece_leaves_is_booked(wide):
    """RED before: 200 MiB for the blocks above, copied while all of the piece still stood, were in no book."""
    x = wide(140)
    m, ids, embed = x.middle, torch.tensor(text_of(201, 32)), x.s.trunk.embed
    st, booked = x.s.fixed.state(), []
    assert m.run(ids[:81], st, lambda: embed[ids[:81]], None)
    m.card, book = None, m._book
    m._book = lambda n: (booked.append(m._whatever_it_is(m.slots)), book(n))[1]
    assert m.run(ids[81:], st, lambda: embed[ids[81:]], None, True)
    took = sum(t.numel() * t.element_size() for t in (*m.tail[0], *m.tail[1].values()))
    assert took <= m._left_bytes() <= 1.5 * took and booked and min(booked) >= m._left_bytes()
    c = types.SimpleNamespace(hc=4, hidden=5120, index_topk=512, window=128, layers=40, kv_sources=(20,))
    text = types.SimpleNamespace(cfg=c, owed=lambda l: D.V41Text.owed(types.SimpleNamespace(cfg=c, back=8), l))
    assert 200 << 20 <= PD.Middle._left_bytes(types.SimpleNamespace(cfg=c, text=text, last=20)) <= 215 << 20          # (the checkpoint's: 2 549 rows)


@pytest.mark.parametrize("what", ["an expert does not come", "an expert is left out"])
def test_a_defect_computes_no_answer(wide, what, caplog):
    """... and ends the wide pieces for good: what they had computed is thrown away."""
    x = wide(48)
    ids = text_of(220, 11)
    if what == "an expert does not come":
        def fails(c):
            if c.block == 2:
                raise OSError("read error")

        x.store.fails = fails
        x.store.shuffled = lambda: x.store.way.update({k: RAM for k in x.store.way})
    else:
        whole = x.store.sources
        x.store.sources = lambda b: [s for e, s in enumerate(whole(b)) if b != 1 or e != 4]
        x.store.ahead = lambda coming: setattr(x.store, "said", list(coming))
    x.learn(ids, 6)
    with caplog.at_level(logging.ERROR):
        x.ask(ids, 6, pieces=(80, 60))
    assert x.middle.off and x.middle.count["pieces"] == 0 and any(r.levelno == logging.ERROR and "GIVEN UP" in r.getMessage() for r in caplog.records)
    x.learn(ids, 3)
    x.ask(text_of(200, 12), 3, judged=False)
    assert x.middle.count["given up"] == 1


def test_off_and_the_times_decide(wide, monkeypatch):
    x = wide(48)
    m = x.middle
    monkeypatch.setenv(PD.ENV, "0")
    assert m.next_piece(0, 300) == 0
    monkeypatch.setenv(PD.ENV, "1")
    m.paces.scale = m.paces.end = 1e-3                                                          # (this model's experts are there at once)
    assert m.next_piece(0, 300) > 0                                                             # (by the times it starts with)
    for i in range(60):
        m.paces.took(8192 + 100 * i, 8192 * (i % 3), 1e-6 * (8192 + 100 * i), ends=i % 2 == 1)
    assert m.paces.ever(8192, 0, 8192) < 0.15
    m.paces.scale = 1.0
    monkeypatch.setattr(m, "widest", lambda: pytest.fail("the card was emptied for a piece that does not come"))
    assert m.next_piece(0, 300) == 0 and "as fast" in m.why
    monkeypatch.delattr(m, "widest")
    m.paces.scale = m.paces.end = 1e-9
    assert m.next_piece(0, 300) > 0
    monkeypatch.setenv(PD.ENV_END, "0")
    assert m.next_piece(0, 40) == 0 and m.next_piece(1, 300) == 0                               # nothing in the middle; a place inside a group


def test_the_way_of_a_prompt_is_said_once(wide, monkeypatch, caplog):
    """FLLIPER_FORMHP_PD=1: a line a prompt with what both ways were thought to take. A short one behind a long beginning that is known goes on there, either way."""
    x = wide(100, right=0.9)
    monkeypatch.setenv(PD.ENV, "1")
    ids = text_of(130, 41)
    for turn, (scale, way) in enumerate(((1e-5, "wide pieces"), (1e3, "the partner cards are as fast"), (1e-5, "wide pieces"))):
        x.middle.paces.scale, x.middle.paces.end, before = scale, scale, x.middle.count["pieces"]
        x.learn(ids, 6)
        caplog.clear()
        with caplog.at_level(logging.INFO):
            cached, said = x.ask(ids, 6, pieces=(40, 30))
        lines = [m for m in (r.getMessage() for r in caplog.records) if " way: " in m and " -> " in m]            # (the choice: times that were far off, and a way that was asked again, have lines of their own)
        assert len(lines) == 1 and f"-> {way} " in lines[0] and f"behind {cached}:" in lines[0] and " s with the partner cards" in lines[0], lines
        assert (x.middle.count["pieces"] > before) == (way == "wide pieces") and (cached > 100) == (turn > 0)
        ids = ids + said + text_of(78, 60 + turn)


def test_the_other_way_is_timed_too(wide, monkeypatch):
    """The passes of a prompt that goes with the partner cards say what that way takes, the last one too; behind wide pieces only the upper blocks do. Of the pieces they say nothing but how fast this machine is: a fifth of the way from
    what the server began with to what that would be here (``Paces.passed_over``, ``_began``)."""
    x = wide(48)
    monkeypatch.setenv(PD.ENV, "0")
    monkeypatch.setattr(PD, "LEAST", 8)
    p, said = x.middle.paces, []
    monkeypatch.setattr(p, "took", lambda n, before, s, ends=False, begins=False: said.append((before, n, ends, begins)) or type(p).took(p, n, before, s, ends, begins))
    was, scale = p.seen.copy(), p.scale
    x.ask(text_of(200, 1), 1, pieces=(40, 40, 40, 40), judged=False)
    assert said == [(0, 40, False, True), (40, 40, False, False), (80, 40, False, False), (120, 40, False, False), (160, 40, True, False)] and (p.seen != was).any()
    _opens, here, end, load = p._began()
    gone = lambda first, now: first - (1.0 - p.FADE) * max(0.0, first - now)  # noqa: E731
    assert not p.offs["pieces"] and p.left["pieces"].gap == 1 and p.here < 1.0, "nobody has timed a piece, and this small model's passes are quicker than the real one's"
    assert [p.scale, p.end, p.load] == pytest.approx([gone(scale, here), gone(p.END, end), gone(p.experts.load, load)])
    monkeypatch.setenv(PD.ENV, "2"), monkeypatch.setenv(PD.ENV_ROWS, "90")
    was = p.seen.copy()
    x.ask(text_of(200, 2), 1, pieces=(50, 50, 50), judged=False)
    assert len(said) == 5 and (p.seen == was).all() and x.middle.count["pieces"] and p.offs["pieces"] and p.left["pieces"].was is None and p.left["cards"].gap == 1


@pytest.mark.parametrize("fails", [False, True])
def test_the_kernels_buffers_stand_as_long_as_the_ring(wide, fails):
    x, said = wide(48), []

    class Kernel:
        bytes = 5

        def __call__(self, *a):
            said.append("asked")
            if fails and said.count("asked") == 5:
                raise RuntimeError("torch.OutOfMemoryError: CUDA out of memory")
            x.store.kernel(*a)

        def open(self):
            assert x.store.ring is not None
            said.append("open")

        def close(self):
            assert x.store.ring is None
            said.append("closed")

    x.middle._make = (lambda: x.store), Kernel
    x.ask(text_of(300, 5), 2)
    assert said[-1] == "closed" and x.middle.count["given up"] == int(fails)
    x.ask(text_of(300, 6), 2, judged=False)
    assert x.store.ring is None
    seq = [s for s in said if s != "asked"]
    assert seq[0] == "open" and said[-1] == "closed" and x.middle.count["given up"] == int(fails) and x.middle.count["pieces"] > 1
    assert all(b == "closed" for a, b in zip(seq, seq[1:]) if a == "open")                      # (never opened twice without having been closed)


def test_the_cards_books(wide, monkeypatch, tmp_path):
    """A middle's second piece stands in memory its first one has taken: a booking that asks the card for all of it once more (``hold``) is refused, and the whole middle was given up with it."""
    from flliper.srt import formhp_chunk_fit as cf
    from flliper.srt import formhp_vram_ledger as L
    from flliper.srt import formhp_vram_mapper as vm

    led, free = books(L, tmp_path / "books.json"), [6000.0]
    monkeypatch.setitem(L._CARD, "ledger", led)
    monkeypatch.setattr(vm, "frei", lambda card=0, why="": free[0])
    for name in ("general_cache_bytes", "pool_book_bytes"):
        monkeypatch.setattr(cf, name, lambda *a, **k: 0)
    m = wide(48).middle
    m.card = "cuda:0"
    m._book(5000 << 20)
    free[0] -= 5000.0                                                                           # the first piece has taken it
    with pytest.raises(L.ScopeOverFreeError):
        L.hold("asked again", 5000.0)
    m._book(5000 << 20)
    assert list(led.scopes.values()) == [5000.0] and PD.MARK in next(iter(led.scopes))
    m._book(0)
    assert not led.scopes


def test_the_card_is_never_booked_over_its_total(wide, monkeypatch, tmp_path, caplog):
    """Start 49, 27.12.: "OVERBOOKED: booked 35472 MiB > NVML total 32607 MiB by 2865 MiB (a hold of 'a prompt's middle' made it so". The plan's post of a prompt pass pays the middle, and the pass the
    runtime has decided on, which waits meanwhile, is counted once with it."""
    from flliper.srt import formhp_vram_ledger as L

    led, chunk = books(L, tmp_path / "books.json"), "prefill chunk (FORMHP-CHUNK-FIT need)"
    monkeypatch.setitem(L._CARD, "ledger", led)
    for name, mib, phase in (("experts, dense, drafter ...", 32282 - 4200 - 1044, "load"), ("allocator cache", 1044, "serve"), (L.PASS_POST_NAME, 4200, "serve")):
        led.book(name, mib, phase)
    led.post("lend rows VMM: replacement page + granule rounding (FORMHP-LEND-VMM)", 221), led.post("zc format stage", 21)
    led.hold(chunk, 4318, lent=True)
    m = wide(48).middle
    m.card = "cuda:0"
    most = led.room_for_lent(PD.BOOKED)
    assert led.scopes.keys() == {chunk, "zc format stage", "lend rows VMM: replacement page + granule rounding (FORMHP-LEND-VMM)"} and 4200 + 1044 + 80 <= most <= 4200 + 1044 + 84
    with caplog.at_level(logging.WARNING):
        for mib in (2946, 5195, int(most)):
            m._book(mib << 20)
            assert led.booked_mib("serve") <= 32607
        m._book(0)                                                                              # (what the pieces of a pass took goes back in front of the runtime's next decision)
        led.hold(chunk, 0), led.hold(chunk, 1963, lent=True)
        m._book(int(most) << 20)
    assert not [r for r in caplog.records if "OVERBOOKED" in r.getMessage()] and led.booked_mib("serve") <= 32607
    m._book(0)
    with caplog.at_level(logging.WARNING):
        led.hold(PD.BOOKED, most + 200, lent=True)
    assert [r for r in caplog.records if "OVERBOOKED" in r.getMessage()]                        # (one that asks for more is told so: the books are read right)


def test_what_the_user_keeps_free(wide, monkeypatch):
    """The user's reserve (``reserve MiB`` a card) stays free beside a middle: a piece is that much narrower."""
    from flliper.srt import formhp_chunk_fit as cf

    m = wide(48).middle
    monkeypatch.setitem(cf._USER_RESERVE, "bytes", 0)
    m._open()
    m.card, m.store.bytes, m.token_bytes = "cuda:0", (1 << 20, 0), 1 << 20
    monkeypatch.setattr(PD, "MOST", 10 ** 6), monkeypatch.delenv(PD.ENV_ROWS)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None: (8 << 30, 32 << 30)), monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    bare, wide_, dense = m._stays_free(), m.widest(), PD.RANGE // 8 * 8 * PD.RANGE_BYTES
    assert bare >= 656 << 20 and wide_ == (((8 << 30) - bare - dense - (m.slots << 20) - m._left_bytes()) >> 20) // PD.STEP * PD.STEP
    m.kernel = type("K", (), {"bytes": 246 << 20})()
    assert m.widest() == wide_ - 246
    wide_ -= 246
    monkeypatch.setitem(cf._USER_RESERVE, "bytes", 1 << 30)
    assert m._stays_free() == bare + (1 << 30) and m.widest() == wide_ - 1024


def test_the_ring_takes_what_a_piece_leaves(wide, monkeypatch):
    """A longer ring keeps the bus busy while a block's dense part is computed. It never costs a piece its width, and is never longer than the room."""
    from flliper.srt import formhp_chunk_fit as cf

    m, free = wide(48).middle, [0]
    monkeypatch.setitem(cf._USER_RESERVE, "bytes", 0), monkeypatch.delenv(PD.ENV_RING), monkeypatch.delenv(PD.ENV_ROWS)
    for name, v in (("RING", 64), ("RING_MOST", 192), ("WAVE", 32), ("RANGE", 8192), ("MOST", 24576), ("STEP", 512), ("TOKEN_BYTES", 118 << 10)):
        monkeypatch.setattr(PD, name, v)
    m.token_bytes = PD.TOKEN_BYTES
    m._open()
    m.card, m.store.bytes = "cuda:0", (8 << 20, 3 << 20)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None: (free[0], 32 << 30)), monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    seen = set()
    for free[0] in range(3 << 30, 9 << 30, 101 << 20):
        n = m.widest()
        if n < 4096:
            continue
        for rows in (n, n * 3 // 4):
            ring = m._ring_beside(rows)
            assert ring % 32 == 0 and 64 <= ring <= 192 and m._whatever_it_is(ring) + rows * m.token_bytes + m._stays_free() <= free[0]
            seen.add(ring)
    assert {64, 96, 128, 160, 192} <= seen
    monkeypatch.setenv(PD.ENV_RING, "70")
    assert m._ring_beside(4096) == 64


def test_the_ranges_of_a_piece():
    for n in range(1, 260):
        at = PD.edges(n, 2, 24, 15)
        assert at[0] == 0 and at[-1] == n and (n - at[-2] >= min(n, 15)) and max(e - a for a, e in zip(at, at[1:])) <= 24 + 14
    for group in (1, 2, 3, 4):
        for n in range(1, 260):
            at = PD.edges(n, group, 24)
            wide = [e - a for a, e in zip(at, at[1:])]
            assert at[0] == 0 and at[-1] == n and all(0 < w <= 24 for w in wide) and all(a % group == 0 for a in at[:-1])
            assert len(wide) <= -(-n // 24) and wide[-1] >= wide[0] - (group + 1) * len(wide)


CHECKPOINT = types.SimpleNamespace(kv_sources=(2, 8, 14, 20), ratios=(0, 0) + (2,) * 38, experts=384, top_k=6)


def test_a_short_prompt_is_not_worth_its_experts():
    """A piece takes as long as its experts take to come, however few tokens it has; the longer the pieces, the less of it a token pays."""
    p = PD.Paces(CHECKPOINT)
    better = [n for n in range(1024, 32768, 512) if p.piece(n, 192, 0) + p.end < p.ever(n, 0, 15000)]
    assert better[0] in range(17000, 27000) and len(better) > 0.6 * len(range(better[0], 32768, 512))
    assert p.piece(6000, 192, 0) > 0.98 * p.piece(12000, 192, 0) and p.piece(32000, 96, 0) < 1.7 * p.piece(16000, 192, 0)
    assert 4 * p.piece(25241, 192, 50000) + p.end < 0.9 * p.ever(100962, 0, 15000)


@pytest.mark.parametrize("n,before,width,took", [(100962, 0, 14832, 27.3), (100962, 0, 11752, 29.9), (11970, 0, 16384, 4.0)])
def test_the_ordinary_way_starts_as_measured(n, before, width, took):
    """Starts 53 and 54, 28.12."""
    assert abs(PD.Paces(CHECKPOINT).ever(n, before, width) / took - 1) < 0.1


def test_the_timeline_is_the_measured_pieces():
    """Start 52, 28.12.: 19 684 tokens, 426 of the experts there, 7 254 in 4 280 ms of copies."""
    p = PD.Paces(CHECKPOINT)
    p.split, p.load, p.scale = [(21, 363)] * 20, 4280 / 7254, 1.0
    assert abs(p.piece(19684, 128, 0) - 5.03) < 0.35 and abs(p.piece(19682, 160, 19684) - 4.88) < 0.35


def test_a_ring_that_lasts_through_the_dense_part():
    """Start 55, 28.12.: 25 240 tokens with 192 places in 4.73 to 4.79 s, 0.3 to 0.39 s of them spent waiting for experts. (The dense part by its measured ms: the attention's kernel is another one than the
    probe's.)"""
    took = lambda ring: PLAN.piece_seconds([114.0] * 20, [19] * 20, [365] * 20, 0.278, 0.6, 32, ring)   # noqa: E731
    assert abs(took(192) - 4.76) < 0.06 and took(192) - took(PD.RING_MOST) > 0.25 and abs(took(PD.RING_MOST) - took(384)) < 0.01


def test_the_cut_of_a_long_prompt(wide, monkeypatch):
    """100 962 tokens with the sizes as they are: in the room of start 55 (7 452 MiB by the books, 117 KiB a token) three pieces of 33 654 with a ring that lasts through a block's dense part, not four of 25 241;
    a card with less room gets more, narrower ones, each with a ring."""
    real = {name: getattr(PD, name) for name in ("RING_MOST", "MOST")}
    x = wide(120)
    m = x.middle
    for name, v in (("RING", 64), ("WAVE", 32), ("RANGE", 4096), ("STEP", 512), ("LEAST", 4096), ("MOST", 49152)):
        monkeypatch.setattr(PD, name, v)
    assert real["RING_MOST"] == 256
    monkeypatch.delenv(PD.ENV_RING), monkeypatch.delenv(PD.ENV_ROWS)
    m._open()
    m.paces = PD.Paces(CHECKPOINT)
    m.paces.split = [(19, 365)] * 20
    m.card, m.store.bytes, m.token_bytes = "cuda:0", (7 << 20, 3730000), 117 << 10
    room = [0]
    monkeypatch.setattr(m, "_room", lambda: room[0] << 20)
    cuts = {}
    for room[0] in (*range(2200, 7400, 100), 7452):
        most = max(0, (room[0] << 20) - m._whatever_it_is(64)) // m.token_bytes // 512 * 512
        if most < 4096:
            continue
        n, ring, s = m._cut(100962, 0, min(most, 49152))
        assert 4096 <= n <= most and ring in range(64, 257, 32) and m._whatever_it_is(ring) + n * m.token_bytes <= room[0] << 20
        cuts[room[0]] = (-(-100962 // n), ring, s)
    assert cuts[7452][:2] == (3, 256) and cuts[5000][0] in (4, 5) and cuts[2600][0] > 6, cuts
    took = [cuts[r][2] for r in sorted(cuts)]
    assert all(b <= a * 1.02 for a, b in zip(took, took[1:]))                                    # (more room is never slower)


def test_how_far_the_first_wide_piece_reaches(wide, monkeypatch):
    """Said in front of the pass, by the last prompt's pieces: as far as the first one of the next prompt goes. Nothing where no wide piece comes."""
    x, ids = wide(100), text_of(260, 3)
    m, group = x.middle, max(x.text.cfg.ratios)
    assert m.wide == PD.WIDE and m.reach(0, 100) == 100                                         # (a prompt shorter than any piece)
    x.learn(ids, 12)
    x.theirs.clear()
    x.ask(ids, 12)
    mine, _rest = by_way(x)
    assert len(mine) > 1 and mine[0][0] == 0 and mine[0][1] - group <= m.reach(0, 260) <= mine[0][1] and m.reach(0, 80) == 80   # (the pieces are alike but for a group)
    assert m.reach(group, 260) == group + m.wide and m.reach(1, 260) == 0 and m.reach(0, PD.LEAST - 1) == 0
    monkeypatch.setenv(PD.ENV, "0")
    assert m.reach(0, 260) == 0


def test_the_paces_learn():
    p = PD.Paces(CHECKPOINT)
    was = p.seen.copy()
    p.took(100, 0, 1.0)                                                                         # a handful of tokens says nothing
    assert (p.seen == was).all()
    true = lambda n, ends: 0.4 + 1.5 * n / 1e4 + 0.6 * ends   # noqa: E731
    for i in range(80):
        n = 9000 + 1000 * (i % 7)
        p.took(n, 0, true(n, i % 7 == 6) + p._deeper(n, 0), ends=i % 7 == 6)
    for n in (9000, 15000):
        assert abs(p.ever(n, 0, 16384) - true(n, True)) < 0.2 and abs(p.ever(4 * n, 0, n, False) - 4 * true(n, False)) < 0.4
    alike = PD.Paces(CHECKPOINT)
    for i in range(60):
        alike.took(14832, 14832 * (i % 5), 3.0)
    assert abs(alike.ever(5 * 14832, 0, 14832, False) - 15.0) < 0.5                             # (what such passes take is known, however it splits)
    alike.took(14832, 0, 300.0)                                                                 # one that stood for a reason of its own
    assert alike.ever(14832, 0, 14832, False) < 4.0
    for _ in range(30):
        p.took_piece(20000, 160, 0, 3.0, 7254, 3200.0)
    assert abs(p.piece(20000, 160, 0) - 3.0) < 0.05 and abs(p.load - 3200 / 7254) < 1e-3


def test_the_parts_of_a_piece_have_names(wide, monkeypatch):
    """Every launch of a piece stands under the name of its part (``PD.TIMED``, ``PD.DENSE``), and behind it the text is what it was."""
    from flliper.srt.formhp_pd_supply import CardClock

    x, names = wide(80), []
    monkeypatch.setattr(CardClock, "mark", lambda self, name: names.append((name, tuple(self.inside))))
    before, ids = dict(vars(x.text)), text_of(200, 3)
    x.ask(ids, 3, judged=False)
    assert x.middle.count["pieces"] and {"beginning", "streams", "tables", "search", "shared expert", "projection", "router", "experts"} <= {n for n, _i in names}
    assert all(i[0] == "dense" and len(i) <= 3 for _n, i in names) and names[-1][1] == ("dense",)
    assert {k: v for k, v in vars(x.text).items() if k in dict(PD.TIMED)} == {k: v for k, v in before.items() if k in dict(PD.TIMED)}


def test_what_the_card_tests_put_in_the_models_place(monkeypatch):
    """test_formhp_pd_card_1228 runs its pieces on a card with the model's own text and rows of its own: here one on the CPU, so that a name a piece has come to ask for is not missed on the card first."""
    toy = Toy(3, 8, 1)
    text, x = stand_in(monkeypatch, torch.device("cpu"), 16, 32, 8, 3, 3), torch.randn((40, 16), generator=torch.Generator().manual_seed(4))
    monkeypatch.setenv(PD.ENV_RING, "4"), monkeypatch.setattr(PD, "WAVE", 2)
    m, st = PD.Middle(text, lambda: toy, lambda: lambda out, h, *a: toy.kernel(out, h.float(), *a), None), D.V41State(window=[], rows={}, keys={}, open={})
    assert m.run(torch.arange(40), st, lambda: x) and st.pos == 40 and m.count["pieces"] == 1 and not m.off
    for l, h, got in text.seen:
        ids, w = text.route(l, h)
        assert torch.allclose(got, torch.stack([sum((h[t].float() @ toy.w[(l, int(e))]) * w[t, i] for i, e in enumerate(ids[t])) for t in range(40)]), atol=1e-3)
    assert len(text.seen) == 3


def test_what_holds_where_nobody_has_said_otherwise(monkeypatch):
    """Since start 56: wide pieces where the measured times say so, without the partner cards' part."""
    for name in (PD.ENV, PD.ENV_HELP):
        monkeypatch.delenv(name, raising=False)
    assert PD.level() == 1 and not PD.helped()
    for said, level, helped in (("", 1, False), ("0", 0, False), ("1", 1, True), ("2", 2, True), (" 0 ", 0, False), ("nein", 1, True)):
        monkeypatch.setenv(PD.ENV, said), monkeypatch.setenv(PD.ENV_HELP, said)
        assert (PD.level(), PD.helped()) == (level, helped), said


def test_a_model_without_wide_pieces_has_nothing_of_them():
    """No other model loads these files, the partner cards' warm-up least of all: it asks one word, says nothing, launches nothing."""
    code = """
import logging, sys
lines = []
class H(logging.Handler):
    def emit(self, r): lines.append(r.getMessage())
logging.getLogger().addHandler(H()), logging.getLogger().setLevel(0)
import flliper.srt.models.mistral_large_5, flliper.srt.models.qwen4_exp, flliper.srt.formhp_worker_forward, flliper.srt.formhp_scheduler_hooks, flliper.srt.formhp_peer_warm
import flliper.srt.layers.moe.formhp_bufswap_peer, flliper.srt.layers.moe.formhp_lent_stage, flliper.srt.layers.moe.formhp_card_paths
ours = lambda: sorted(m for m in sys.modules if ".formhp_pd_" in m or ".models.deepseek_v41" in m)
print("LOADED", ours())
from flliper.srt import formhp_pd_here as H
del lines[:]
print("REHEARSED", H.rehearse(), lines, [m for m in ours() if not m.endswith("formhp_pd_here")], H._PARTS, H._HERE["stream"])
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    said = [l for l in r.stdout.splitlines() if l.startswith(("LOADED", "REHEARSED"))]
    assert said == ["LOADED []", "REHEARSED None [] [] {} None"], (said, r.stderr[-2000:])
