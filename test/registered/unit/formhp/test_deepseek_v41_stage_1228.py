# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1's prompt pipeline, a card's stage (models/deepseek_v41_stage), on a small random model on the CPU: a prompt's pieces run through the lower blocks cut into segments of several cards, several pieces
under way at once, and what the state and the prompt's end are then is held against the way one card goes alone, and so are the tokens that follow.

Three steps, each as sharp as it can be. A cut changes nothing: to the bit what the same stage gives with all blocks on one card. That one, with its streams in fp32, is to the bit what a wide piece is today
(models/deepseek_v41_pd.Piece, V41Text.rest). And streams in fp16 are as far from it as the small model is from itself when its embeddings are off by fp16's rounding (it rounds rows to three bits: a value that falls
the other way is a row that is off by a fifth, or another expert).

The cards are played: every one has a text model, a supply and tables of its own; what goes from one to the next lies in a place that is spoilt as soon as the next one has handed on."""
import functools
import json
import random
import types
from typing import NamedTuple

import pytest
import test_deepseek_v41_ahead_1227 as AH
import torch
from test_deepseek_v41_ahead_1227 import make_toy, text_of
from test_deepseek_v41_step_1227 import HID, first_of_equals, small, torch_forms  # noqa: F401
from test_formhp_pd_supply_1228 import Toy
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from flliper.srt.formhp_pd_plan import Segment, runs
from flliper.srt.formhp_pd_supply import Supply
from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_pd as PD
from flliper.srt.models import deepseek_v41_stage as ST
from flliper.srt.models.deepseek_v41_step import Fixed

BACK, LAST = 8, 11
#: like the checkpoint: two window blocks, three sources with readers behind them (groups of two), then the last source, and the upper blocks; Engram rows in front of a window block and of a source
SHAPE = dict(layers=15, ratios=(0, 0) + (2,) * 9 + (1,) * 4, kv_sources=(2, 5, 8, 11), index_sources=(2, 5, 8, 11, 13), candidate_layer=11)
#: a block (4) that searches a source's keys without being one, and a last source with groups of its own
OTHER = dict(SHAPE, index_sources=(2, 4, 5, 8, 11, 13), ratios=(0, 0) + (2,) * 13)


class Packet(NamedTuple):
    piece: int
    segment: int
    first: int
    n: int
    tail: int


def model(shape, monkeypatch):
    monkeypatch.setattr(AH, "small", lambda kw: small({**shape, **kw}))
    text, emb, _w = make_toy((1, 8))
    text.back = BACK
    monkeypatch.setattr(D, "MIN_ROWS", 8), monkeypatch.setattr(PD, "RANGE", 16)
    return text, emb


class Card:
    """A card's own text model (the weights are the same ones), experts, supply and stage."""

    def __init__(self, text, rank, wide=False, rows=None):
        c = text.cfg
        self.store = Toy(LAST, c.experts, 5)                 # (the same ways on every card: an order of a sum's additions is a block's, not a card's)
        ex = torch.randn((c.experts, HID, HID), generator=torch.Generator().manual_seed(3)) / HID ** 0.5
        self.store.w = {k: ex[k[1]] for k in self.store.w}
        self.store.open_ring(4)
        self.supply = Supply(self.store, self.store.kernel, lambda _b: c.experts, 4, 2)
        if rank == 0:
            self.stage = ST.Home(text)
        else:
            def bring(blocks, device, _place):
                own = D.V41Text(c, text.lin, functools.partial(self.asks, set(blocks), text.get), ST._nobody, "cpu", None)
                own.back = text.back                         # (as ``Dense.text`` makes it: nothing is kept for a drafter there)
                return own

            self.stage = ST.Stage(c, bring)
        self.stage.wide = wide

    @staticmethod
    def asks(blocks, get, name):
        l = int(name.split(".")[1])
        assert l in blocks or l == LAST and LAST - 1 in blocks and ("compressor" in name or "indexer" in name or "attn_norm" in name), f"{name} is not on this card"
        return get(name)


def cut_of(owner):
    assert len(owner) == LAST
    return runs([int(o) for o in owner])


def cuts(first, whole, width, owed=None):
    """(first, n, tail) of the pieces."""
    out = []
    while first < whole:
        n = min(width, whole - first)
        if owed and 0 < whole - first - n < owed:            # (the last piece holds every row the upper blocks read)
            n = (whole - first - owed) // 2 * 2 or n
        out.append((first, n, min(n, owed) if owed and first + n == whole else 0))
        first += n
    return out


def alone(text, emb, ids, st, pieces):
    """One card, piece by piece, as ``deepseek_v41_pd.Middle._through`` does it."""
    card, left = Card(text, 0), None
    for first, n, tail in pieces:
        some = torch.tensor(ids[first: first + n])
        card.supply.begin(range(LAST))
        p = PD.Piece(text, card.supply, some, st, lambda: emb[some], None, tail)
        for l in range(LAST):
            p.block(l)
        p.sources(LAST)
        left = p.end()
        card.supply.end()
        for l in range(LAST, text.cfg.layers):
            st.window[l] = None
        st.keep()
    return left


class Line:
    """The pieces through the cut: a step computes one segment of one piece. ``rng`` = any order the pieces' and the segments' own allow, None = beat by beat."""

    def __init__(self, text, emb, ids, st, cut, pieces, wide=(), rng=None):
        self.text, self.emb, self.ids, self.st, self.cut, self.pieces, self.rng = text, emb, ids, st, cut, pieces, rng
        self.cards = {r: Card(text, r, r in wide) for r in {s.rank for s in cut} | {0}}
        self.home, self.left, self.said = self.cards[0].stage, None, []
        self.home.begin(st, cut)
        for r, card in self.cards.items():
            if r:
                self.open(r, card)
        self.lie, self.done, self.over = {}, [0] * len(cut), 0

    def open(self, r, card):
        """With tables as long as the prompt in a place of their own, or (card 2) with tables that grow."""
        blocks = [b for s in self.cut if s.rank == r for b in range(s.first, s.end)]
        whole = sum(n for _f, n, _t in self.pieces) + self.pieces[0][0]
        need = card.stage.bytes(blocks, self.pieces[0][1], whole)["tables"]
        self.room = getattr(self, "room", {})
        self.room[r] = {"tables": torch.full((need,), 77, dtype=torch.uint8)}
        card.stage.open(blocks, "cpu", *((self.room[r], whole) if r != 2 else ()))

    def _may(self):
        return [(k, i) for i, k in enumerate(self.done) if k < len(self.pieces) and (i == 0 or self.done[i - 1] > k)]

    def step(self):
        may = self._may()
        if not may:
            return False
        k, i = min(may, key=lambda t: (t[0] + t[1], t[1])) if self.rng is None else self.rng.choice(may)
        first, n, tail = self.pieces[k]
        p, seg = Packet(k, i, first, n, tail), self.cut[i]
        card = self.cards[seg.rank]
        if i == 0:
            some = torch.tensor(self.ids[first: first + n])
            self.lie[k, 0] = self.wire(self.home.feed(p, some, lambda: self.emb[some]), 0, 0 if seg.rank else 1)
        parts = self.lie.pop((k, i))
        card.supply.begin(range(seg.first, seg.end))
        try:
            on, home = card.stage.run(seg, p, parts, card.supply)
        finally:
            card.supply.end()
        self.said.append((k, i, on))
        self.lie[k, i + 1] = self.wire(on, seg.rank, 0)
        if seg.rank:
            home = self.wire(home, seg.rank, 0)
            self.home.arrived(k, home)
            self.spoil(home)
        self.spoil(parts)
        self.done[i] += 1
        while self.over < min(self.done):
            f, m, t = self.pieces[self.over]
            on = self.lie.pop((self.over, len(self.cut)))
            assert bool(on) == bool(t)
            self.left = self.home.tail(on) if t else None
            self.spoil(on)
            self.home.commit(self.st, Packet(self.over, 0, f, m, t))
            self.over += 1
        return True

    @staticmethod
    def wire(parts, _a, _b):
        assert all(t.dtype in (torch.float16, torch.float32, torch.int32, torch.uint8) or _b for t in parts.values()), {k: t.dtype for k, t in parts.items()}
        return {k: t.clone() for k, t in parts.items()}

    @staticmethod
    def spoil(parts):
        for t in parts.values():
            t.fill_(float("nan") if t.is_floating_point() else 77)

    def run(self):
        while self.step():
            pass
        assert self.over == len(self.pieces) and not self.lie and not self.home.came and not self.home.asked
        for r, card in self.cards.items():
            card.stage.close()
        return self.left


def off(a, b):
    """How far the rows of ``a`` are from those of ``b``, each against its own length."""
    a, b = a.float().flatten(1), b.float().flatten(1)
    return (a - b).norm(dim=1) / b.norm(dim=1).clamp_min(1e-9)


def everything(c, st, left=None):
    """All that a prompt leaves, by name."""
    out = {f"rows.{s}": D.unpack_rows(st.rows[s][: st.pos // c.ratios[s]]) for s in c.kv_sources}
    out.update((f"keys.{s}", st.keys[s][: st.pos // c.ratios[s]].float()) for s in c.kv_sources)
    out.update((f"open.{s}.{i}", t) for s in c.kv_sources for i, t in enumerate(st.open[s] or ()))
    out.update((f"window.{l}", w) for l, w in enumerate(st.window) if w is not None)
    out.update((f"tapped.{l}", t) for l, t in st.tapped.items())
    out["at"] = torch.tensor([[float(st.pos), *map(float, st.ngram.tolist())]])
    if left is not None:
        out.update(h=left[0][0], pre=left[0][1])             # (what the blocks share is no use to one that searches itself; what is said shows it)
    return {k: t.clone() for k, t in out.items()}


def exact(a, b):
    assert a.keys() == b.keys(), a.keys() ^ b.keys()
    for k in a:
        assert a[k].shape == b[k].shape and torch.equal(a[k], b[k]), (k, a[k].shape, b[k].shape, float(off(a[k], b[k]).max()) if a[k].shape == b[k].shape else None)


def near(a, b, noisy):
    """``a`` is ``b`` but for rounding: no further off than ``noisy`` is."""
    assert a.keys() == b.keys() == noisy.keys()
    d, n = (torch.stack([off(x[k], b[k]).mean() for k in b if len(b[k]) and x[k].shape == b[k].shape]) for x in (a, noisy))
    assert len(d) >= len(b) - 2 and torch.equal(a["at"], b["at"]) and float(d.mean()) < 1.3 * float(n.mean()) + 0.01, (float(d.mean()), float(n.mean()))


def follow(text, emb, ids, st):
    """The tokens behind the prompt, one after the other."""
    return torch.cat([text.rows(torch.tensor([t]), st, emb[torch.tensor([t])]) for t in ids])


#: the plan of the pipeline's beginning, in small: sources, Engram and the end at home, readers away; then a card with two segments; sources away with their search; everything away but the Engram blocks; a last
#: block away, with the last source's rows and the prompt's end; and nothing away
HOMELY, TWICE, SOURCES, AWAY, ENDS, ALONE = "00012034000", "00011011022", "00122233044", "10123123023", "00012001022", "00000000000"


class Prompt:
    def __init__(self, monkeypatch, whole, width, seed=0, first=0, shape=SHAPE, end=True):
        self.text, self.emb = model(shape, monkeypatch)
        self.c, self.whole, self.first = self.text.cfg, whole, first
        self.ids, self.pieces = text_of(whole + 6, seed), cuts(first, whole, width, self.text.owed(LAST) if end else None)

    def state(self):
        st = D.V41State.new(self.c)
        if self.first:
            some = torch.tensor(self.ids[: self.first])
            self.text.rows(some, st, self.emb[some], after=self.whole - self.first)
        return st

    def line(self, owner, wide=(), rng=None, st=None, pieces=None):
        return Line(self.text, self.emb, self.ids, st or self.state(), cut_of(owner), pieces or self.pieces, wide, rng)

    def behind(self, st, left):
        """What stands behind the lower blocks, behind the whole prompt, and what is said then."""
        out = everything(self.c, st, left)
        if left is not None:
            row = self.text.rest([t.clone() for t in left[0]], dict(left[1]), st)
            out.update((f"end.{k}", v) for k, v in everything(self.c, st).items())
            out["said"] = torch.cat([row, follow(self.text, self.emb, self.ids[self.whole:], st)])
        return out

    def through(self, owner, **kw):
        line = self.line(owner, **kw)
        return self.behind(line.st, line.run())

    def today(self, emb=None):
        st = self.state()
        return self.behind(st, alone(self.text, self.emb if emb is None else emb, self.ids, st, self.pieces))


@pytest.fixture
def both(monkeypatch):
    """The prompt by the cut and by the same stage with all blocks at home: the same."""
    def run(owner, whole, width, rng=None, **kw):
        p = Prompt(monkeypatch, whole, width, **kw)
        exact(p.through(owner, rng=rng), p.through(ALONE))
        return p

    return run


@pytest.mark.parametrize("owner", [HOMELY, TWICE, SOURCES, ENDS, AWAY])
@pytest.mark.parametrize("shape", [SHAPE, OTHER])
def test_the_cards_together_are_one(both, owner, shape):
    assert len(both(owner, 280, 64, seed=1, shape=shape).pieces) >= 4


@pytest.mark.parametrize("owner,first", [(HOMELY, 90), (TWICE, 90), (SOURCES, 90), (ENDS, 60), (AWAY, 40)])
def test_a_prompt_that_goes_on_behind_known_tokens(both, owner, first):
    """The other cards get the windows, the tables and the open groups of what was read before."""
    both(owner, 300, 64, seed=2, first=first)


@pytest.mark.parametrize("seed", range(6))
def test_whoever_is_first(both, seed):
    """In any order the pieces and the segments allow, a card with two segments computes one of them pieces ahead of the other."""
    rng = random.Random(seed)
    both((TWICE, SOURCES, HOMELY)[seed % 3], 230 + 7 * seed, (48, 64, 96)[seed % 3], rng=rng, seed=10 + seed, first=(0, 40)[seed % 2], shape=(SHAPE, OTHER)[seed // 3])


@pytest.mark.parametrize("first", [0, 60])
def test_one_card_is_what_there_is_today(monkeypatch, first):
    p = Prompt(monkeypatch, 300, 64, seed=4, first=first)
    exact(p.through(ALONE, wide=(0,)), p.today())


@pytest.mark.parametrize("wide", [(), (0,), (0, 1, 2, 3, 4)])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_streams_in_fp16_are_as_good(monkeypatch, wide, seed):
    p = Prompt(monkeypatch, 300, 64, seed=seed)
    noisy = p.emb * (1 + 2.0 ** -12 * torch.randn(p.emb.shape, generator=torch.Generator().manual_seed(seed)))
    near(p.through(HOMELY, wide=wide), p.today(), p.today(noisy))


@pytest.mark.parametrize("n", [7, 24, 33])
def test_prompts_of_an_odd_length(both, n):
    both(SOURCES, 200 + n, 50, seed=n, shape=OTHER)


@pytest.mark.parametrize("owner", [HOMELY, TWICE, SOURCES])
@pytest.mark.parametrize("steps", [3, 9, 14, 20])
def test_given_up_in_the_middle(monkeypatch, owner, steps):
    """The pipeline ends after any step: the state stands behind the last piece that was through, and the prompt goes on alone from there."""
    p = Prompt(monkeypatch, 250, 50, seed=30 + steps, end=False)
    line = p.line(owner)
    for _ in range(steps):
        assert line.step()
    line.home.drop()
    got, over = line.st, line.over
    assert got.pos == sum(n for _f, n, _t in p.pieces[:over]) and over < len(p.pieces) and line.home.state is None
    want = p.state()
    if over:
        p.line(ALONE, st=want, pieces=p.pieces[:over]).run()
    for st in (got, want):
        alone(p.text, p.emb, p.ids, st, p.pieces[over:])
    exact(everything(p.c, got), everything(p.c, want))
    # ... and the cards take the next prompt
    again = Line(p.text, p.emb, p.ids, p.state(), line.cut, p.pieces)
    for r, card in line.cards.items():
        if r:
            line.open(r, card)
            card.supply.rows.clear()                         # (the experts come in the order of the rows they had last: sums are added up in another one, right to the last bit but one)
            again.cards[r] = card
            card.supply.rows.clear()                         # (whoever had the most rows the last time is added first: the same sum in another order, with other last bits)
    again.run()
    whole = p.line(ALONE)
    whole.run()
    exact(everything(p.c, again.st), everything(p.c, whole.st))


def test_what_cannot_begin(monkeypatch):
    text, emb = model(SHAPE, monkeypatch)
    home, st, one = Card(text, 0).stage, D.V41State.new(text.cfg), torch.tensor(text_of(3, 1))
    with pytest.raises(ValueError, match="are not the blocks 0..10"):
        home.begin(st, cut_of(HOMELY)[:-1])
    text.rows(one, st, emb[one])
    with pytest.raises(ValueError, match="at 3, in the middle of a group"):
        home.begin(st, cut_of(HOMELY))


class NoMemory(TorchDispatchMode):
    """The ``at``-th tensor that asks for memory of its own inside does not get any."""

    def __init__(self, at):
        super().__init__()
        self.at, self.asked = at, 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        given = {t.untyped_storage()._cdata for t in tree_leaves((args, kwargs)) if isinstance(t, torch.Tensor)}
        out = func(*args, **(kwargs or {}))
        if any(isinstance(t, torch.Tensor) and t.numel() and t.untyped_storage()._cdata not in given for t in tree_leaves(out)):
            self.asked += 1
            if self.asked > self.at:
                raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 200.00 MiB")
        return out


def remembered(st):
    """The state as ``deepseek_v41_keep.Keeper.before`` and ``deepseek_v41_pd.Middle.run`` remember it: what it refers to, not what is in there."""
    return dict(vars(st), window=list(st.window), open=dict(st.open), tapped=dict(st.tapped))


def test_what_a_drafter_reads_stays_at_home(monkeypatch):
    """The checkpoint's drafter reads blocks behind a pipeline's last one. Where one of these lay on another card nothing would be kept of a prompt's end for it: such a cut is refused."""
    p = Prompt(monkeypatch, 251, 80, seed=5)
    monkeypatch.setattr(p.text, "taps", (2, 9, 13))
    p.line(HOMELY).home.drop()
    monkeypatch.setattr(p.text, "taps", (2, 3, 7, 13))
    with pytest.raises(ValueError, match=r"the drafter reads blocks \[3, 7\]"):
        p.line(HOMELY)


@pytest.mark.parametrize("owner, taps, fixed, shape", [(HOMELY, (2, 9), True, SHAPE), (SOURCES, (0, 8), True, OTHER), (SOURCES, (1, 8), False, SHAPE)])
def test_a_piece_ends_whole_or_not_at_all(monkeypatch, owner, taps, fixed, shape):
    """Memory that ends at any place while a piece's end is written into the state, one after the other: state, tables and places are what they were, to the bit, also for who remembered them; and then it does end, and is
    what it is where nothing has failed. The windows stand in places of their own (``fixed``) as on the server, a drafter reads two of the lower blocks."""
    p = Prompt(monkeypatch, 251, 80, seed=5, first=20, shape=shape)
    monkeypatch.setattr(p.text, "taps", taps)
    there = []

    def begin():
        if not fixed:
            return p.state()
        st, some = Fixed(p.text, 512).state(), torch.tensor(p.ids[: p.first])
        p.text.rows(some, st, p.emb[some], after=p.whole - p.first)
        st.keep()
        return st

    whole = p.line(ALONE, st=begin())
    commit = whole.home.commit
    whole.home.commit = lambda st, q: (commit(st, q), there.append(everything(p.c, st)))
    whole.run()
    line, failed = p.line(owner, st=begin()), []
    ends, before = line.home.commit, [everything(p.c, line.st)]

    def fails(st, q):
        for at in range(1000):
            was = remembered(st)
            try:
                with NoMemory(at):
                    ends(st, q)
                break
            except torch.OutOfMemoryError:
                failed.append((q.piece, at))
            exact(everything(p.c, st), before[-1])
            st.__dict__.clear(), st.__dict__.update(was)
            exact(everything(p.c, st), before[-1])
        before.append(everything(p.c, st))
        exact(before[-1], there[q.piece])

    line.home.commit = fails
    line.run()
    assert len(before) == len(p.pieces) + 1 and len(failed) >= (2 if fixed else 20), failed


@pytest.mark.parametrize("seed", range(10))
def test_memory_that_ends_in_the_middle(monkeypatch, seed):
    """... in anything a card does for a piece: the pieces under way count for nothing, the state stands to the bit behind the last one that was through, and the prompt goes on alone from there."""
    rng = random.Random(seed)
    p = Prompt(monkeypatch, 240, 48, seed=50 + seed, shape=(SHAPE, OTHER)[seed % 2], end=False)
    place = lambda: Fixed(p.text, 512).state()   # noqa: E731
    line, whole = p.line((SOURCES, HOMELY, TWICE)[seed % 3], st=place()), p.line(ALONE, st=place())
    for _ in range(rng.randrange(len(line.cut) * 4)):
        line.step()
    line.home.arrived = types.MethodType(ST.Home.arrived, line.home)
    with pytest.raises(torch.OutOfMemoryError), NoMemory(rng.choice((0, 3, 40, 400, 4000))):
        while line.step():
            pass
    line.home.drop()
    for _ in range(line.over):
        whole.step()
    assert line.st.pos == whole.st.pos == sum(n for _f, n, _t in p.pieces[: line.over]) and line.over < len(p.pieces)
    exact(everything(p.c, line.st), everything(p.c, whole.st)) if line.over else None
    whole.home.drop()
    for st in (line.st, whole.st):
        alone(p.text, p.emb, p.ids, st, p.pieces[line.over:])
    exact(everything(p.c, line.st), everything(p.c, whole.st))


def test_rows_that_come_home_write_over_nothing_that_counts(monkeypatch):
    """A prompt's first piece brings a source's rows from the first token on, to a home card that has them: those behind which the state stands are not written again."""
    text, emb = model(SHAPE, monkeypatch)
    ids, st = text_of(140, 9), D.V41State.new(text.cfg)
    text.rows(torch.tensor(ids[:40]), st, emb[torch.tensor(ids[:40])], after=100)
    was = {s: t[: 40 // text.cfg.ratios[s]].clone() for s, t in st.rows.items()}
    line = Line(text, emb, ids, st, cut_of("00010011000"), [(40, 50, 0), (90, 50, 0)])                                       # (block 4 reads source 2 at home, behind block 3 away)
    take = line.home._take
    line.home._take = lambda seg, p, parts: take(seg, p, {k: torch.cat([torch.full_like(t[: 40 // text.cfg.ratios[int(k[5:])]], 9), t[40 // text.cfg.ratios[int(k[5:])]:]]) if k.startswith("rows.") and p.piece == 0 else t
                                                 for k, t in parts.items()})
    line.run()
    assert all(torch.equal(st.rows[s][: len(t)], t) for s, t in was.items())


def test_a_piece_that_lacks_something_does_not_end(monkeypatch):
    text, emb = model(SHAPE, monkeypatch)
    ids, st = text_of(100, 5), D.V41State.new(text.cfg)
    line = Line(text, emb, ids, st, cut_of(HOMELY), [(0, 50, 0), (50, 50, 0)])
    line.home.arrived = lambda piece, home: None
    with pytest.raises(RuntimeError, match="not here: window.3"):
        while line.step():
            pass
    assert st.pos == 0 and st.window[0] is None and st.ngram is None


def test_pieces_end_one_behind_the_other(monkeypatch):
    p = Prompt(monkeypatch, 150, 50, end=False)
    line = p.line(HOMELY)
    commit, line.home.commit = line.home.commit, lambda _st, _p: None
    while line.step():
        pass
    turns = [Packet(k, 0, *piece) for k, piece in enumerate(p.pieces)]
    with pytest.raises(RuntimeError, match="piece 1 at 50 cannot end: the state is at 0"):
        commit(line.st, turns[1])
    for t in turns:
        commit(line.st, t)
    whole = p.line(ALONE)
    whole.run()
    exact(everything(p.c, line.st), everything(p.c, whole.st))


def test_what_a_piece_weighs(monkeypatch):
    """The bytes the plan and the books are told are those that go."""
    text, emb = model(SHAPE, monkeypatch)
    c, ids = text.cfg, text_of(300, 6)
    pieces = cuts(0, 300, 60)
    line = Line(text, emb, ids, D.V41State.new(c), cut_of(HOMELY), pieces)
    line.run()
    size = lambda parts: sum(t.numel() * t.element_size() for t in parts.values())   # noqa: E731
    for k, i, on in line.said:
        if i + 1 < len(line.cut):
            n, to = pieces[k][1], line.cut[i + 1]
            need = ST.reads(c, to.first, LAST)
            room = line.cards[1].stage.bytes(range(to.first, to.end), n, 300)
            assert size(on) == room["link"] == n * (ST.token_bytes(c, need.pick) + sum(ST.row_bytes(c, s) for s in need.rows)), (k, i, {n: tuple(t.shape) for n, t in on.items()})
    assert line.cards[1].stage.bytes((3, 4), 60, 300)["tables"] == -(-150 * D.row_bytes(c.head_dim) // 256) * 256
    assert "pick" in line.said[0][2] and "rows.2" in line.said[0][2] and ST.carry(c, 3, 100) == 50 * D.row_bytes(c.head_dim) and ST.carry(c, 5, 100) == 0
    twice = line.cards[1].stage.bytes((3, 4, 9), 60, 300)
    assert twice["link"] == line.cards[1].stage.bytes((9,), 60, 300)["link"] and twice["tables"] == 2 * line.cards[1].stage.bytes((9,), 60, 300)["tables"]
    assert line.home.bytes((0, 1, 2, 5), 60)["work"] - line.home.bytes((0, 1), 60)["work"] >= 60 * 8 * c.index_topk
    b = ST.blocks_of(c)
    assert [x.kind for x in b[:4]] == ["window", "window", "source", "reads"] and [i for i, x in enumerate(b) if x.only] == [1, 2, 5, 8]
    assert [x.only for x in ST.blocks_of(c, sources_at_home=False)].count((0,)) == 2


def test_the_rehearsal(monkeypatch):
    """Every run of blocks a stage names for it computes a sample."""
    text, _emb = model(OTHER, monkeypatch)
    for blocks in ((3, 4), (5, 6, 7), (9, 10), (2, 3, 4, 5, 6, 7)):
        card = Card(text, 1)
        card.stage.open(blocks, "cpu", tokens=40)
        probes = card.stage.probes()
        assert all(a in blocks and e == a + 1 for a, e in probes) and {ST.kind(text.cfg, a) for a, _e in probes} == {ST.kind(text.cfg, b) for b in blocks}
        for a, e in probes:
            seg = Segment(1, a, e)
            card.supply.begin(range(a, e))
            on, home = card.stage.run(seg, Packet(0, 0, 0, 40, 0), card.stage.sample(seg, 40, "cpu"), card.supply)
            card.supply.end()
            assert f"window.{a}" in home and (e == LAST or all(torch.isfinite(t.float()).all() for t in on.values()))


def checkpoint(path, c):
    """A checkpoint's dense tensors of all blocks in two files, small, every one its own numbers; an expert's and what nobody reads beside them."""
    from safetensors.torch import save_file

    g, files, names = torch.Generator().manual_seed(4), [{}, {}], {}
    packed = lambda k, n: {"trellis": torch.randint(-9999, 9999, (k // 16, n // 16, 48), dtype=torch.int16, generator=g), "suh": torch.randn(k, generator=g).half(), "svh": torch.randn(n, generator=g).half(),
                           "mul1": torch.tensor(1, dtype=torch.int32)}   # noqa: E731
    for l in range(c.layers):
        t, p = files[l % 2], f"layers.{l}."
        lin = {"attn.wq_a": (64, 32), "attn.wq_b": (32, 128), "attn.wkv": (64, 32), "attn.wo_b": (32, 64), **{f"attn.wo_a.slice.{i}": (64, 16) for i in range(c.groups)},
               "ffn.shared_experts.w1": (64, 32), "ffn.shared_experts.w2": (32, 64), "ffn.shared_experts.w3": (64, 32), "ffn.experts.0.w1": (64, 32)}
        if l in c.index_sources:
            lin["attn.indexer.wq_b"] = (32, 64)
        for name, (k, n) in lin.items():
            t.update((f"{p}{name}.{part}", v) for part, v in packed(k, n).items())
        plain = {"attn_norm.weight": (64,), "ffn_norm.weight": (64,), "attn.attn_sink": (4,), "attn.q_norm.weight": (32,), "attn.kv_norm.weight": (32,), "ffn.gate.weight": (6, 64), "ffn.gate.bias": (6,), "ffn.gate.bias_vl": (6,),
                 **{f"hc_{s}_{n}": k for s in ("attn", "ffn") for n, k in (("fn", (24, 256)), ("base", (24,)), ("scale", (3,)))}}
        if l in c.kv_sources:
            plain.update({"attn.compressor.wkv.weight": (32, 64), "attn.compressor.wgate.weight": (32, 64), "attn.compressor.norm.weight": (32,), "attn.compressor.ape": (2, 32), "attn.indexer.wk.weight": (32, 32),
                          "attn.indexer.k_norm.weight": (32,)})
        if l in c.index_sources:
            plain["attn.indexer.weights_proj.weight"] = (2, 64)
        t.update((p + n, torch.randn(k, generator=g).to(torch.bfloat16 if "norm" in n else torch.float32 if "hc_" in n else torch.float16)) for n, k in plain.items())
    for i, t in enumerate(files):
        save_file(t, str(path / f"model-{i}.safetensors"))
        names.update(dict.fromkeys(t, f"model-{i}.safetensors"))
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": names}))
    return {k: v for t in files for k, v in t.items()}


def test_the_dense_weights_come_from_the_checkpoint(monkeypatch, tmp_path):
    """Those of the card's blocks and no others, in as many bytes as were asked for, the small ones in fp32; anew for every prompt, for between two of them their place is somebody else's."""
    c = small(SHAPE)
    there = checkpoint(tmp_path, c)
    dense = ST.Dense(c, str(tmp_path), back=5)
    dense.ready("cpu")
    stage = ST.Stage(c, dense=dense)
    for blocks in ((3, 4), (9, 10), (5, 6, 7), (3, 4)):
        need = stage.bytes(blocks, 64, 300)
        room = {"weights": torch.full((need["weights"],), 99, dtype=torch.uint8), "tables": torch.empty(need["tables"], dtype=torch.uint8)}
        stage.open(blocks, "cpu", room, 300)
        text, trunk = stage.text, types.SimpleNamespace(packed=dense.packed.packed, plain=dense.plain)
        assert text.back == 5 and text.engram is None and text.device.type == "cpu"
        for l in (*blocks, *((LAST,) if LAST - 1 in blocks else ())):
            mine = {n: t for n, t in there.items() if n.startswith(f"layers.{l}.") and ".experts." not in n.replace("shared_experts", "") and not n.endswith((".mul1", ".bias_vl", ".ape"))}
            if l == LAST:
                mine = {n: t for n, t in mine.items() if any(k in n for k in ("attn_norm", "compressor", "indexer.wk", "indexer.k_norm"))}
            for n, t in mine.items():
                base, _, part = n.rpartition(".")
                got = trunk.packed[base][part] if part in ("trellis", "suh", "svh") else text.get(n)
                assert torch.equal(got, t) if part in ("trellis", "suh", "svh") else torch.equal(got, t.float()) and got.dtype == torch.float32, n
                assert room["weights"].data_ptr() <= got.data_ptr() < room["weights"].data_ptr() + need["weights"]
        have = {int(n.split(".")[1]) for n in (*trunk.packed, *trunk.plain)}
        assert have == set(blocks) | ({LAST} if LAST - 1 in blocks else set()) and not any(n.startswith(f"layers.{LAST}.") for n in trunk.packed)
        assert dense.packed.one is not None and 2 * (dense.packed.one.numel() + dense.packed.set.numel()) == dense.scratch_bytes()
        assert sum(t.numel() * t.element_size() for t in (*trunk.plain.values(), *(v for p in trunk.packed.values() for v in p.values()))) <= need["weights"]
        stage.close()
        assert stage.text is None and dense.packed is None and not dense.plain and stage.state is None
        room["weights"].fill_(7)                             # (experts live there again)
    with pytest.raises(RuntimeError, match="dense weights for blocks"):
        stage.open((3, 4), "cpu", {"weights": torch.empty(1000, dtype=torch.uint8)})
    with pytest.raises(RuntimeError, match="do not fit into"):
        stage.open((3, 4), "cpu", {"tables": torch.empty(1000, dtype=torch.uint8)}, 300)


def test_the_rehearsal_asks_for_the_projection(monkeypatch):
    """Where the server may be asked for it, a sample brings a strength (0: the rows stay what they are), so directions and launch are there before the first prompt that wants it; and the card's launch is held against
    the plain formula, for as many rows as a range has."""
    from flliper.srt import projection
    from flliper.srt.projection import kernel

    text, _emb = model(OTHER, monkeypatch)
    card, seg, seen, rows = Card(text, 1), Segment(1, 3, 4), [], []
    card.stage.open((3,), "cpu", tokens=40)
    plain = card.stage.sample(seg, 40, "cpu")
    assert "strength" not in plain
    monkeypatch.setattr(projection, "manifest", lambda: "a manifest")
    parts, unit = card.stage.sample(seg, 40, "cpu"), torch.nn.functional.normalize(torch.ones(HID), dim=0)
    assert set(parts) == {*plain, "strength"} and parts["strength"].tolist() == [0.0]

    class Dirs(dict):
        def get(self, at):
            seen.append(at)
            return unit, 0.9

    card.stage.dense = types.SimpleNamespace(directions=lambda: Dirs())
    card.stage.text.projected = card.stage._projected
    got = []
    for some in (plain, parts):
        card.supply.begin((3,))
        on, _home = card.stage.run(seg, Packet(0, 0, 0, 40, 0), {k: t.clone() for k, t in some.items()}, card.supply)
        card.supply.end()
        got.append(on["h"].clone())
    assert set(seen) == {(3, "mixer"), (3, "ffn")} and torch.equal(*got)
    dense, real = ST.Dense(text.cfg, ""), kernel.project_rows_
    monkeypatch.setattr(dense, "names", dict)
    monkeypatch.setattr(kernel, "project_rows_", lambda y, *a: rows.append(len(y)) or real(y, *a))
    dense.ready("cpu")
    assert rows == [1024]
    monkeypatch.setattr(kernel, "project_rows_", lambda y, d, s, gain, n: real(y, d, s, 1.1 * gain, n))
    with pytest.raises(RuntimeError, match="off its formula"):
        dense.ready("cpu")


@pytest.fixture
def others_defaults():
    """What torch takes where nobody says a type or a device: while a server loads a model that is the model's own type, bfloat16."""
    yield lambda dtype=torch.bfloat16, device=None: (torch.set_default_dtype(dtype), torch.set_default_device(device))
    torch.set_default_dtype(torch.float32), torch.set_default_device(None)


def test_the_start_of_a_card_goes_by_nobodys_defaults(monkeypatch, others_defaults):
    """The look at the projection's launch, the sample of the rehearsal and its way through a stage, a piece as the home card feeds it: types and values are the same whatever torch's defaults are. (The kernels' own looks at
    themselves have this test each: test_deepseek_v41_streams_1228, .._prompt_attn_1228, .._index_fp4_1228, .._topk_1228, test_exl3_sm70_1228.) RED before: the projection refused bfloat16, and with it the card."""
    from flliper.srt import projection

    text, emb = model(OTHER, monkeypatch)
    card, seg, home, cut = Card(text, 1), Segment(1, 3, 5), Card(text, 0).stage, cut_of("00011000000")
    card.stage.open((3, 4), "cpu", tokens=40)
    ids, dense, unit, got = torch.tensor(text_of(40, 3)), ST.Dense(text.cfg, ""), torch.nn.functional.normalize(torch.ones(HID), dim=0), []
    monkeypatch.setattr(dense, "names", dict), monkeypatch.setattr(projection, "manifest", lambda: "a manifest")
    card.stage.dense = types.SimpleNamespace(directions=lambda: {(l, site): (unit, 0.9) for l in (3, 4) for site in ("mixer", "ffn")})
    card.stage.text.projected = card.stage._projected
    for dtype in (torch.float32, torch.bfloat16):
        others_defaults(dtype)
        dense.ready("cpu")
        parts, st = card.stage.sample(seg, 40, "cpu"), D.V41State.new(text.cfg)
        kept = {k: t.clone() for k, t in parts.items()}
        card.supply.begin((3, 4))
        on, back = card.stage.run(seg, Packet(0, 0, 0, 40, 0), parts, card.supply)
        card.supply.end()
        home.begin(st, cut)
        fed = home.feed(Packet(0, 0, 0, 40, 0), ids, lambda: emb[ids])
        got.append({f"{w}.{k}": t.clone() for w, some in (("sample", kept), ("on", on), ("home", back), ("fed", fed)) for k, t in some.items()})
    others_defaults(torch.float32)
    a, b = got
    assert a.keys() == b.keys() and {t.dtype for t in b.values()} <= {torch.float16, torch.float32, torch.int32, torch.uint8} and "sample.strength" in a
    assert all(x.dtype == b[k].dtype and torch.equal(x, b[k]) for k, x in a.items()), [k for k, x in a.items() if x.dtype != b[k].dtype or not torch.equal(x, b[k])]
    others_defaults(torch.float32, "meta")
    dense.ready("cpu")
    assert all(t.device.type == "cpu" for t in card.stage.sample(seg, 40, "cpu").values())


def test_blocks_with_engram_rows_stay_at_home(monkeypatch):
    text, _emb = model(SHAPE, monkeypatch)
    with pytest.raises(ValueError, match=r"blocks \[8\]"):
        Card(text, 1).stage.open((7, 8), "cpu")


def test_the_streams_in_half_the_bytes():
    """Rows of any size, largest values far beyond fp16's, empty ones: eleven bits of the largest."""
    g = torch.Generator().manual_seed(1)
    h = torch.randn((70, 4, 64), generator=g) * 10.0 ** torch.randint(-12, 13, (70, 4, 1), generator=g).float()
    h[3], h[5, 2] = 0.0, 0.0
    want, some = h.clone(), h.clone()
    x, s = ST.packed(some, 16)
    assert x.dtype == torch.float16 and x.data_ptr() == some.data_ptr() and torch.isfinite(x).all()
    back = ST.widened(x, s)
    assert float(((back - want).abs().amax(-1) / want.abs().amax(-1).clamp_min(1e-30)).max()) < 2.0 ** -11 and not back[3].any()
    m = torch.log2(s)
    assert torch.equal(m, m.round())


def test_a_projection_reaches_every_card(monkeypatch):
    """The request's strength goes with the piece, on through every card, to whoever has the directions but not the runtime; without one nothing goes."""
    from flliper.srt import projection
    from flliper.srt.projection.kernel import project_rows_reference

    p = Prompt(monkeypatch, 200, 50, seed=8, end=False)
    g = torch.Generator().manual_seed(2)
    dirs = {(l, site): (torch.nn.functional.normalize(torch.randn(HID, generator=g), dim=0), 0.75) for l in range(p.c.layers) for site in ("mixer", "ffn")}

    def apply(y, layer, fb, site):
        s = projection.scale_of(fb.reqs[0]) if fb is not None else 0.0
        return y if not s else project_rows_reference(y, dirs[(layer, site)][0], torch.ones(1), dirs[(layer, site)][1] * s, projection.ALL_ROWS)

    monkeypatch.setattr(projection, "runtime", lambda: types.SimpleNamespace(layers=dirs, apply=apply))
    out = {}
    for scale in (0.0, 0.5):
        monkeypatch.setattr(p.text, "batch", types.SimpleNamespace(reqs=[types.SimpleNamespace(projection_scale=scale)]))
        line, one = p.line(TWICE), p.line(ALONE)
        for r, card in line.cards.items():
            if r:                                            # (a partner card's process has no such runtime: its text asks the stage)
                card.stage.dense = types.SimpleNamespace(directions=lambda: dirs)
                card.stage.text.projected = card.stage._projected
        line.run(), one.run()
        out[scale] = everything(p.c, line.st)
        exact(out[scale], everything(p.c, one.st))
        assert all(("strength" in on) == bool(scale) for _k, i, on in line.said if i + 1 < len(line.cut))
    assert float(off(out[0.0]["window.9"], out[0.5]["window.9"]).median()) > 0.1


def test_a_range_waits_for_its_own_rows(monkeypatch):
    """A piece may be computed from its first rows on while the others are still on their way: whoever reads rows waits for the copy that brings them, and nobody waits twice."""
    waited = []
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: types.SimpleNamespace(wait_event=waited.append))
    p = object.__new__(ST.Part)
    p.h, p.scale, p.comes, p.here = torch.ones((64, 2, 4), dtype=torch.float16), torch.full((64, 2), 2.0), [(16, "a"), (40, "b"), (48, None), (64, "c")], 0
    assert float(p.wide(0, 8).sum()) == 2.0 * 8 * 8 and waited == ["a"]
    p.wide(8, 16)
    assert waited == ["a"]
    p.wide(16, 48)
    assert waited == ["a", "b"]
    p.wide(48, 64), p.wide(0, 64)
    assert waited == ["a", "b", "c"] and p.comes == []


@pytest.mark.parametrize("n", [20194, 13462, 25088, 4100, 2050])
def test_the_prompts_end_makes_no_range_wider(monkeypatch, n):
    """What a card computes at once is what its working memory was booked for (:meth:`Stage.bytes`), of the piece that ends the prompt, too: 2 549 of its rows go on behind the lower blocks, more than a range of 2 048."""
    monkeypatch.setattr(ST.dataclasses, "replace", lambda _st, pos: pos)
    text = types.SimpleNamespace(cfg=types.SimpleNamespace(ratios=(2, 1)))
    p = ST.Part(text, None, None, 80000, 2549, torch.zeros((n, 1, 1), dtype=torch.float16), torch.ones((n, 1)), torch.zeros((n, 1)), None, None, ST.RANGE)
    assert p.at[0] == 0 and p.at[-1] == n and max(b - a for a, b in zip(p.at, p.at[1:])) <= ST.RANGE and all(a % 2 == 0 for a in p.at[:-1]) and p.views == [80000 + a for a in p.at[:-1]]
