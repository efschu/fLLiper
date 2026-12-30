# SPDX-License-Identifier: Apache-2.0
"""A round of several tokens of DeepSeek-V4.1 (models/deepseek_v41_step) computes for each of them what a round of that token alone computes, on the small random model of the ahead test, on the CPU.

With sums in fp32 that cannot be seen: a product of six rows adds up in another order than six products of one, the last bit falls the other way, and where such a value lies at the edge of one of the model's own roundings
(its K/V rows have 3 bits, the compressed ones and their keys 1) a whole row is another one from there on, another expert or another compressed row is picked, and now and then another token is the likeliest (how often, and
how far off: test_deepseek_v41_ahead_1227, TIES and GAP). So the sums are made in fp64 here, and all of the model's roundings stay. A last bit of 1e-16 meets no edge: every row, expert and pick has to be the same, and what
is left between the logits is that last bit. An error of a round's own -- a row in the wrong place, a token that sees too much, something left of a dropped draft -- does not get smaller by it."""
import random

import pytest
import torch
from test_deepseek_v41_ahead_1227 import CTX, VOCAB, WIDE, make_toy, text_of
from test_deepseek_v41_step_1227 import DEV, HID, _spoil, first_of_equals, torch_forms  # noqa: F401

from flliper.srt.models.deepseek_v41_step import Fixed

pytestmark = pytest.mark.skipif(DEV != "cpu", reason="sums in fp64 through the torch forms")


class Rounds:
    """The toy with sums in fp64, and what its rounds have looked at. ``monkeypatch``: ``Tensor.float`` is fp64 for the test."""

    def __init__(self, monkeypatch):
        monkeypatch.setattr(torch.Tensor, "float", lambda t: t.double())
        text, emb, w = make_toy()
        self.text, self.emb, self.head, get = text, emb.double(), w.get("head").double(), text.get
        ex = (torch.randn((text.cfg.experts, HID, HID), generator=torch.Generator().manual_seed(3)) / HID ** 0.5).double()
        text.get = text.raw = lambda n: get(n).double()
        text.lin = lambda n, x: x.double() @ w.get(n).double()
        text.many, text.each = (lambda names, x: [text.lin(n, x) for n in names]), (lambda names, xs: [text.lin(n, x) for n, x in zip(names, xs)])
        text.experts = lambda l, x, ids, p: torch.einsum("tkh,tk->th", torch.einsum("th,tkho->tko", x, ex[ids]), p)
        text.mixture = lambda l, x, ids, p, shared: (self.now.__setitem__(("experts", l), ids.sort(-1).values.tolist()), text.experts(l, x, ids, p) + shared())[1]
        for r in text.rope.values():
            r.freq = r.freq.double()
        self.fx = fx = Fixed(text, CTX, wide=WIDE)
        fx.window, fx.between, fx.engram = fx.window.double(), fx.between.double(), fx.engram.double()
        fx.open, fx.half = {s: [t.double() for t in v] for s, v in fx.open.items()}, {s: tuple(t.double() for t in v) for s, v in fx.half.items()}
        fx._each = [fx._mine()]                              # (a round reads and writes the buffers of all conversations there may be: the same memory)
        fx._all = {name: t[None] for name, t in fx._each[0].items()}
        select = fx._select

        def seen(l, x, qr, cs, seen_, n, shared):
            got = select(l, x, qr, cs, seen_, n, shared)
            self.now["picks", l] = [sorted(r for r in row if r < s) for row, s in zip(got.tolist(), seen_.tolist())]
            return got

        fx._select, self.now = seen, {}

    def start(self, ids):
        self.st = self.fx.state()
        self.text.rows(torch.tensor(ids), self.st, self.emb[ids])
        self.st.keep()

    def round(self, tokens, stand):
        """The first ``stand`` of ``tokens`` stand, 0 = the round was launched behind drafts that did not. -> of every token that stands: its logits, what it picked, its K/V rows."""
        fx, st, at, was = self.fx, self.st, self.st.pos, (self.st.pos, self.st.ngram)
        self.now = {}
        fx.feed(st, torch.tensor(tokens))
        out = fx.step(self.emb[tokens], torch.arange(at, at + len(tokens)), next(r for r in (64, 128, 256, CTX) if at + len(tokens) <= r)) @ self.head
        if not stand:
            st.pos, st.ngram = was
            return []
        fx.stood(st, stand)
        return [(out[i], {k: v[i] for k, v in self.now.items()}, fx.window[:, (at + i) % fx.window.shape[1]].clone()) for i in range(stand)]

    def answer(self, ids, said, cut, rng=None):
        """``said`` behind ``ids`` in rounds as ``cut()`` says; ``rng``: with wrong drafts behind the tokens that stand, and now and then a whole round behind such drafts."""
        self.start(ids)
        out = []
        while len(out) < len(said):
            some = said[len(out): len(out) + cut()]
            wrong = [] if rng is None else [rng.randrange(VOCAB) for _ in range(WIDE - len(some))]
            out += self.round(some + wrong, len(some))
            if rng is not None and rng.random() < 0.5:
                pos, self.st.pos = self.st.pos, self.st.pos + rng.randrange(WIDE - 1)
                self.round([rng.randrange(VOCAB) for _ in range(WIDE)], 0)
                self.st.pos = pos
        return out


def far(one, many):
    """The most the logits of a token are apart; the picks and K/V rows have to be the same."""
    assert len(one) == len(many)
    for i, ((_x, a, kv), (_y, b, kw)) in enumerate(zip(one, many)):
        other = [k for k in a if a[k] != b[k]] + [("K/V", l) for l in range(len(kv)) if not torch.equal(kv[l], kw[l])]
        assert not other, f"token {i} has others in (what, block): {other}"
    return max(float((x - y).norm() / x.norm()) for (x, *_a), (y, *_b) in zip(one, many))


@pytest.mark.parametrize("seed, n", enumerate((33, 5, 90, 17)))
def test_a_round_of_several_is_its_tokens_one_by_one(monkeypatch, seed, n):
    with torch.inference_mode():
        x, ids, said, rng = Rounds(monkeypatch), text_of(n, seed), text_of(60, 100 + seed), random.Random(seed)
        one = x.answer(ids, said, lambda: 1)
        for cut in (2, 3, WIDE):
            assert far(one, x.answer(ids, said, lambda: cut)) < 1e-12
        assert far(one, x.answer(ids, said, lambda: rng.randint(1, WIDE), rng)) < 1e-12


def spoilt(x, how):
    """An error of rounds of several tokens."""
    fx, step, feed, at = x.fx, x.fx.step, x.fx.feed, x.text.rope[True].at
    several = lambda pos: len(pos) > 1   # noqa: E731

    def lost(e, pos, width):
        out = step(e, pos, width)
        if several(pos):
            fx.window[3, pos[0] % fx.window.shape[1]] = 0.0
        return out

    def half(e, pos, width):
        if several(pos):
            for v, _score in fx.open.values():
                v[(pos[0] - 1) % len(v)] = 0.0
        return step(e, pos, width)

    def shifted(st, tokens, rows=None):
        feed(st, tokens, rows)
        fx.engram[1: len(tokens)] = fx.engram[: len(tokens) - 1].clone()

    if how == "a raw row of one block is lost":
        fx.step = lost
    if how == "the token before is lost to its group":
        fx.step = half
    if how == "a draft reads the Engram rows of the token before it":
        fx.feed = shifted
    if how == "a draft is turned by its neighbour's angle":
        x.text.rope[True].at = lambda pos: at(torch.cat([pos[:1], pos[1:] - 1]) if 1 < len(pos) <= WIDE else pos)


@pytest.mark.parametrize("how", ["a raw row of one block is lost", "the token before is lost to its group", "a draft reads the Engram rows of the token before it", "a draft is turned by its neighbour's angle"])
def test_an_error_of_a_round_is_seen(monkeypatch, how):
    with torch.inference_mode():
        x, ids, said = Rounds(monkeypatch), text_of(17, 3), text_of(24, 103)
        one = x.answer(ids, said, lambda: 1)
        spoilt(x, how)
        with pytest.raises(AssertionError, match=r"token \d+ has others in"):
            far(one, x.answer(ids, said, lambda: 3))


@torch.inference_mode()
def test_a_round_of_several_conversations_is_a_round_of_each(monkeypatch):
    """Three conversations at places of their own, in rounds together with one to six tokens each, some of them drafts that do not stand: of every token that stands the logits, the experts, the rows it picked and its K/V
    rows are those of its conversation alone."""
    from test_deepseek_v41_seats_1228 import TALKS, Room

    x, places, rng = Rounds(monkeypatch), (2, 0, 3), random.Random(5)
    texts = {k: text_of(75, 20 + k) for k in places}
    starts, alone = {2: 23, 0: 9, 3: 31}, {}
    for k in places:                                                   # every token by itself, in the buffers of one conversation
        said = texts[k][starts[k]: starts[k] + 40]
        alone[k] = x.answer(texts[k][: starts[k]], said, lambda: 1)
    small = x.fx
    fx = Fixed(x.text, CTX, wide=WIDE, most=8)
    fx.window, fx.engram = fx.window.double(), fx.engram.double()
    fx.between, fx.half = small.between, small.half
    fx.open = {s: [t.double() for t in v] for s, v in fx.open.items()}
    room = Room(fx._mine(), places)
    fx.share(TALKS, room.all)
    x.fx, states, said, select = fx, {}, {k: 0 for k in places}, fx._select

    def seen(l, y, qr, cs, seen_, n, shared):
        got = select(l, y, qr, cs, seen_, n, shared)
        x.now["picks", l] = [sorted(r for r in row if r < s) for row, s in zip(got.tolist(), seen_.tolist())]
        return got

    fx._select = seen
    for k in places:
        fx.lies(None)
        fx.turn_to(k)
        x.start(texts[k][: starts[k]])
        states[k] = x.st
        fx.lies(x.st)
    most = 0.0
    while min(said.values()) < 34:
        who = [k for k in places if rng.random() < 0.8] or [places[0]]
        left, parts = 8, []
        for i, k in enumerate(who):
            n = rng.randint(1, min(WIDE, left - (len(who) - i - 1)))
            stand = rng.randint(1, n)
            left -= n
            tokens = texts[k][starts[k] + said[k]: starts[k] + said[k] + stand]
            stand = len(tokens)
            parts.append((k, stand, tokens + [rng.randrange(VOCAB) for _ in range(n - stand)] if stand else []))
        parts = [p for p in parts if p[1] and said[p[0]] + p[1] <= 40]
        if not parts:
            break
        rows, pos, talk, engram, x.now = [], [], [], [], {}
        for k, _stand, tokens in parts:
            fx.turn_to(k)
            fx.enter(states[k])
            at = starts[k] + said[k]
            assert states[k].pos == at
            engram.append(torch.stack(fx.look_up(states[k].ngram, torch.tensor(tokens)), 1).double())
            rows += tokens
            pos += range(at, at + len(tokens))
            talk += [k] * len(tokens)
        fx.come([(k, starts[k] + said[k], len(t)) for k, _s, t in parts])
        fx.engram[: len(rows)] = torch.cat(engram)
        out = fx.step(x.emb[rows], torch.tensor(pos), next(r for r in (64, 128, 256, CTX) if max(pos) < r), torch.tensor(talk)) @ x.head
        row = 0
        for k, stand, tokens in parts:
            g = fx.gram(states[k].ngram, torch.tensor(tokens))
            for i in range(stand):
                logits, looked, kept = alone[k][said[k] + i]
                most = max(most, float((out[row + i] - logits).abs().max() / logits.abs().max()))
                assert {key: v[row + i] for key, v in x.now.items()} == looked, (k, said[k] + i)
                ring = fx._each[k]["window"]
                assert float((ring[:, (starts[k] + said[k] + i) % ring.shape[1]] - kept).abs().max()) <= 1e-12, (k, said[k] + i)
            states[k].pos, states[k].ngram = states[k].pos + stand, g[stand: stand + x.text.engram.n - 1].clone()
            said[k] += stand
            row += len(tokens)
    assert most < 1e-12 and min(said.values()) >= 20 and room.untouched(*places), (most, said)


class Crowd:
    """Eight places whose conversations come and go, in rounds of some of them, in any order, with drafts that do not stand. (In fp32: a round is held against itself.)"""

    def __init__(self, monkeypatch):
        import test_deepseek_v41_seats_1228 as seats

        monkeypatch.setattr(seats, "TALKS", 8)
        self.text, self.emb, _w = make_toy()
        self.fx, self.rng, self.here, self.seen = Fixed(self.text, CTX, wide=WIDE, most=24), random.Random(8), {}, set()
        self.room = seats.Room(self.fx._mine(), range(8))
        self.fx.share(8, self.room.all)

    def comes(self, k):
        fx, ids, n = self.fx, text_of(120, self.rng.randrange(10 ** 6)), self.rng.randint(1, 50)
        fx.lies(None)
        fx.turn_to(k)
        st = fx.state()
        self.text.rows(torch.tensor(ids[:n]), st, self.emb[ids[:n]])
        st.keep()
        fx.lies(st)
        self.here[k] = st, ids

    def goes(self, k):
        self.fx.over(k)
        del self.here[k]

    def parts(self, r):
        """Who is in round ``r``: [(place, its tokens, how many of them stand)]."""
        rng, here, most = self.rng, self.here, 2 + r % 7
        for k in [k for k, (st, _ids) in here.items() if st.pos > 100 or rng.random() < 0.15]:
            self.goes(k)                                                       # (what it leaves behind stays where it is: the next one here finds it)
        while len(here) < most:
            self.comes(rng.choice([k for k in range(8) if k not in here]))
        out = []
        for k in rng.sample(sorted(here), most):
            st, ids = here[k]
            n = rng.randint(1, min(WIDE, 24 // most))
            stand = rng.randint(1, n)
            out.append((k, ids[st.pos: st.pos + stand] + [rng.randrange(VOCAB) for _ in range(n - stand)], stand))
        return out

    def round(self, r):
        fx, room, rows, pos, talk, grams = self.fx, self.room, [], [], [], []
        parts = self.parts(r)
        for k, tokens, _stand in parts:
            st = self.here[k][0]
            fx.turn_to(k)
            fx.enter(st)
            grams.append(torch.stack(fx.look_up(st.ngram, torch.tensor(tokens)), 1))
            rows, pos, talk = rows + tokens, [*pos, *range(st.pos, st.pos + len(tokens))], talk + [k] * len(tokens)
        fx.come([(k, self.here[k][0].pos, len(tokens)) for k, tokens, _stand in parts])
        fx.engram[: len(rows)] = torch.cat(grams)
        step = lambda: fx.step(self.emb[rows], torch.tensor(pos), next(w for w in (64, 128, 256) if max(pos) < w), torch.tensor(talk)).clone()  # noqa: E731
        before, out = room.bytes.clone(), step()
        after, piece = room.bytes.clone(), lambda t, k: t[k * room.step: (k + 1) * room.step]  # noqa: E731
        assert all(torch.equal(piece(before, k), piece(after, k)) for k in range(8) if k not in talk), "a round wrote to somebody who is not in it"
        for k, _tokens, _stand in parts:
            mine, at = torch.tensor(talk) == k, self.here[k][0].pos

            def again(how):
                room.bytes.copy_(before)
                for other in set(range(8)) - {k}:
                    if how == "NaN":
                        piece(room.bytes, other).fill_(255)
                    else:
                        fx.turn_to(other)
                        _spoil(fx, 0)
                if how != "NaN":                                               # (and what the one before it at this place and dropped drafts have left)
                    fx.turn_to(k)
                    _spoil(fx, at, one_too_many=how == "one too many")
                return step()[mine]

            assert torch.equal(again("NaN"), out[mine]) and torch.equal(piece(room.bytes, k), piece(after, k)), f"round {r}: conversation {k} of {talk} reads what is not its own (NaN)"
            assert torch.equal(again("numbers"), out[mine]), f"round {r}: conversation {k} of {talk} reads what is not its own"
            assert not torch.equal(again("one too many"), out[mine]), "a row it does read was spoilt, and nothing shows"
        room.bytes.copy_(after)
        for k, tokens, stand in parts:
            st = self.here[k][0]
            gram = fx.gram(st.ngram, torch.tensor(tokens))
            st.pos, st.ngram = st.pos + stand, gram[stand: stand + self.text.engram.n - 1].clone()
        self.seen.add(len(parts))


@torch.inference_mode()
def test_a_round_reads_no_row_of_another_conversation(monkeypatch):
    """To the bit the same rows of a conversation with something else in everything of the seven other places, whether they are in the round or not, and in what its own place has left from before."""
    crowd = Crowd(monkeypatch)
    for r in range(42):
        crowd.round(r)
    assert crowd.seen == {2, 3, 4, 5, 6, 7, 8}


@pytest.mark.parametrize("what", ["raw rows", "picked rows", "keys"])
@torch.inference_mode()
def test_a_row_of_another_conversation_is_seen(monkeypatch, what):
    """A token gets those of the token before it in the round."""
    from flliper.srt.models import deepseek_v41_index as index
    from flliper.srt.models import deepseek_v41_step as step

    crowd, before = Crowd(monkeypatch), lambda talk: talk.roll(1)
    if what == "raw rows":
        monkeypatch.setattr(step, "attend", lambda t, p, q, near, *a, _f=step.attend, **kw: _f(t, p, q, near.roll(1, 0) if near.dim() == 3 else near, *a, **kw))
    if what == "picked rows":
        monkeypatch.setattr(step.Places, "got", lambda me, all, at: all[before(me.talk).repeat_interleave(len(at) // len(me.pos)), at])
    if what == "keys":
        monkeypatch.setattr(index, "_each_its_own", lambda f, talk, keys, _f=index._each_its_own: _f(f, before(talk), keys))
    with pytest.raises(AssertionError, match="reads what is not its own"):
        for r in range(7):
            crowd.round(r)
