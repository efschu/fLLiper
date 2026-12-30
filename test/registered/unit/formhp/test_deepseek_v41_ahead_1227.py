# SPDX-License-Identifier: Apache-2.0
"""The rounds of DeepSeek-V4.1 launched one behind the other (models/deepseek_v41_ahead) against the text model token by token, on a small random model with Engram tables, on the CPU.

The card is played (:class:`Card`): what is launched happens later, in the order of the launches, when the host waits for it or when the card feels like it. A copy reads the host's buffer when it
runs, not when it is queued; the card stands at a gate until the host has laid the rows it waits for there; and what a round leaves behind is spoilt as soon as it has been read. So a round that
computed with the words, the rows, the logits or the proposals of another one answers differently, or with numbers that are none. ``filed`` = the embedding is a file (deepseek_v41_embed): a round's
rows of it and the drafter's one come through gates of their own.

Every token is held against the sequence form run over the very tokens in front of it (:class:`Judge`): its likeliest, but for a tie the two forms' rounding decides differently.

Where there is a card (``test_on_the_card``, and nothing else of this file then): the rounds, the names and the proposals recorded, the model's own streams and events, against rounds of one token each
that the host waits for."""
from __future__ import annotations

import ctypes
import functools
import os
import random
import sys
import threading
import time
import types
import zlib
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402
from test_deepseek_v41_step_1227 import DEV, HID, VOCAB, Weights, first_of_equals, small, torch_forms  # noqa: E402,F401

from flliper.srt.models import deepseek_v41 as D  # noqa: E402
from flliper.srt.models import deepseek_v41_ahead as A  # noqa: E402
from flliper.srt.models import deepseek_v41_server as S  # noqa: E402
from flliper.srt.models import deepseek_v41_step as ST  # noqa: E402
from flliper.srt.models.deepseek_v41_embed import EmbedFile  # noqa: E402
from flliper.srt.models.deepseek_v41_server import DeepseekV41ForCausalLM as M  # noqa: E402
from flliper.srt.models.deepseek_v41_step import Fixed  # noqa: E402

BLOCKS, HEADS, DIM, WIDE, CTX = (1, 4), 2, 32, 6, 320
played = pytest.mark.skipif(DEV != "cpu", reason="the card is played on the CPU")


@pytest.fixture(autouse=True)
def _nobody_owes_the_next_test_a_row():
    """(an answer that was broken off has not taken its word back)"""
    from flliper.srt import formhp_blocking_sync

    yield
    formhp_blocking_sync.owe(None)


class Table:
    """An Engram table without a file: every row its own numbers."""

    def __init__(self, path, layer, dim):
        self.layer, self.dim = layer, dim

    def ask(self, rows, came=None):
        pass

    def _open_bulk(self):
        return False                                                               # no native reader: nothing is read ahead

    def read(self, rows):
        return torch.sin(rows.double()[..., None] * (1.0 + 0.1 * torch.arange(self.dim)) * (0.37 + 0.01 * self.layer)).float()

    def load(self, rows, device):
        whole = self.read(rows).to(device)
        return lambda a, e: whole[a:e]


class Words(Weights):
    """The step test's weights, and what the Engram blocks, the head and the drafter read besides; the same ones whichever test asks for them first."""

    def get(self, name):
        if name not in self:
            self.g.manual_seed(zlib.crc32(name.encode()))
        return super().get(name)

    def make(self, name):
        n, more = self.c.hc, {"engram.wkv.weight": ((self.c.hc + 1) * HID, 3 * HEADS * DIM), "engram.q_weight": (self.c.hc, HID), "engram.k_weight": (self.c.hc, HID), "head": (HID, VOCAB),
                              "main_proj": (3 * HID, HID), "main_norm.weight": (HID,), "norm.weight": (HID,), "markov_head.markov_w1.weight": (VOCAB, 16), "markov_head.markov_w2.weight": (VOCAB, 16),
                              "confidence_head.proj.weight": (1, HID + 16)}
        shape = more.get(name.split(".", 2)[-1] if "." in name and name != "norm.weight" else name)
        if name == "norm.weight" or shape is None:
            return super().make(name)
        t = torch.randn(shape, generator=self.g)
        return 1 + 0.1 * t if "norm" in name else t if "_weight" in name else t / shape[-1] ** 0.5


def buckets(e, blocks=BLOCKS):
    seen, out = set(), []
    for _ in blocks:
        total = 0
        for _ in range(e["engram_max_ngram_size"] - 1):
            cur = e["engram_vocab_size"] - 1
            for _ in range(e["engram_n_heads"]):
                cur += 1
                while cur in seen or not D._is_prime(cur):
                    cur += 1
                seen.add(cur)
                total += cur
        out.append(total)
    return out


@pytest.fixture(scope="module")
def toy():
    return make_toy()


def make_toy(blocks=BLOCKS):
    """The model with Engram rows in front of ``blocks``."""
    e = dict(engram_max_ngram_size=4, engram_n_heads=HEADS, engram_head_dim=DIM, engram_pad_token_id=0, engram_vocab_size=40, engram_compressed_vocab_size=VOCAB)
    e["engram_num_embeddings"] = buckets(e, blocks)
    c = small(dict(engram_layers=blocks, engram=e))
    w, was = Words(c), D._Fp8Table
    D._Fp8Table = Table
    try:
        table = D.Engram(c, [(7 * i + 3) % VOCAB for i in range(VOCAB)], "", DEV)
    finally:
        D._Fp8Table = was
    ex = (torch.randn((c.experts, HID, HID), generator=torch.Generator().manual_seed(3)) / HID ** 0.5).to(DEV)
    text = D.V41Text(c, lambda n, x: x.float() @ w.get(n), w.get, lambda l, x, ids, p: torch.einsum("tkh,tk->th", torch.einsum("th,tkho->tko", x, ex[ids]), p), DEV, table)
    text.mixture = lambda l, x, ids, p, shared: text.experts(l, x, ids, p) + shared()
    text.many, text.each = (lambda names, x: [text.lin(n, x) for n in names]), (lambda names, xs: [text.lin(n, x) for n, x in zip(names, xs)])
    return text, torch.randn((VOCAB, HID), generator=torch.Generator().manual_seed(5)).to(DEV), w


class Stand(Exception):
    """The card is at a gate the host has not opened yet."""


class Card:
    def __init__(self, seed):
        #: ``passed``: the gates behind which the job at the head stands (it is begun anew when the next one is open)
        self.todo, self.rng, self.passed, self.stood = deque(), random.Random(seed), set(), 0

    def put(self, fn):
        self.todo.append(fn)

    def run(self, n=None):
        """So many jobs, or all; False = it stands at a gate."""
        while self.todo and (n is None or n > 0):
            try:
                self.todo[0]()
            except Stand:
                self.stood += 1
                return False
            self.todo.popleft(), self.passed.clear()
            n = None if n is None else n - 1
        return True

    def event(self):
        e = types.SimpleNamespace(done=False)
        self.put(lambda: setattr(e, "done", True))
        e.query, e.synchronize = lambda: e.done, lambda: self._until(e)
        return e

    #: seconds the card stands at a gate that a thread opens which needs nobody (test_deepseek_v41_engram_rows_1229)
    patience = 0.0

    def _until(self, e):
        since = time.monotonic()
        while not e.done:
            if not self.run(1):
                assert time.monotonic() - since < self.patience, "the host waits for the card, and the card for the host"
                time.sleep(0.0005)

    def idle(self):
        self.run(self.rng.choice((0, 0, 1, 3, 6, 30)))


class Oracle:
    """A drafter that knows the answer and tells it wrong now and then; how sure it is has nothing to do with that. ``embed``: it looks at the embedding rows it starts from, too."""
    block, targets, noise, embed = 5, (5, 6, 7), torch.full((4,), 1), None

    def __init__(self, right, seed):
        self.right, self.g, self.answer, self.rows = right, random.Random(seed), {}, []

    def read(self, tapped, pos, talk=None):
        pass

    def turn_to(self, talk):
        pass

    def propose(self, token, pos, talk=None):
        p = int(pos)
        if self.embed is not None:
            ids = torch.cat([token, self.noise])
            self.rows.append(torch.equal(self.embed(ids).float(), self.table[ids].float()))
        return (torch.tensor([self.answer[p + i] if p + i in self.answer and self.g.random() < self.right else self.g.randrange(VOCAB) for i in range(1, 6)]),
                torch.tensor([self.g.random() ** 0.3 for _ in range(5)]))

    def propose_for(self, token, pos, talk):
        ids, sure = self.propose(token, pos)
        return ids[None], sure[None]

    def learn(self, at, tokens):
        self.answer = {at + i: t for i, t in enumerate(tokens)}


NOISE = (torch.randn((CTX + 16, VOCAB), generator=torch.Generator().manual_seed(77)) * 0.7).to(DEV)


class Drive:
    """The native reader's one call, over a table in memory."""

    def __init__(self, table, part):
        self.raw, self.part, self.calls = table.view(torch.int16).numpy().tobytes(), part, 0

    def gather(self, base, keys, dst):
        self.calls += 1
        for k, d in zip(keys, dst):
            ctypes.memmove(base + d * self.part, self.raw[k: k + self.part] if k >= 0 else bytes(self.part), self.part)
        return 0


def filed_table(emb, kept):
    """``emb`` as a table in a file that keeps ``kept`` rows in memory."""
    t = emb.to(torch.bfloat16).cpu()
    return EmbedFile("a file", *t.shape, kept=kept * 2 * HID, reader=Drive(t, 2 * HID))


class Server:
    """The model as the server holds it, and a request's hooks; ``hot`` = tokens are drawn (each place has its own draw), not the likeliest taken."""

    def __init__(self, toy, oracle, hot=False, gate=True, filed=False):
        text, emb, self.w = toy
        emb = emb.to(torch.bfloat16) if filed else emb
        s = self.s = object.__new__(M)
        torch.nn.Module.__init__(s)
        s.home, s.cfg, s.text, s.host = torch.device(DEV), text.cfg, text, True
        s.trunk = types.SimpleNamespace(embed=filed_table(emb, 7) if filed else emb, lin=text.lin)
        s.fixed, s._states, s._round, s._rung = Fixed(text, CTX, wide=WIDE), {}, None, 0
        self.oracle, self.hot, self.emb, self.text, self.launched, self.stop, self.prepared, self.left = oracle, hot, emb, text, 0, set(), 0, []
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(S, "ENGRAM_GATE", gate)
            s._round_buffers(), s._take_drafter(oracle)
        assert (s.fixed.gate is not None) == gate and (s.embeds is not None) == (s.draft_embeds is not None) == filed
        if filed:
            oracle.embed, oracle.table = s._draft_rows, emb

    # -- the hooks
    def prepare(self):
        self.prepared += 1

    def draw(self, rows):
        return torch.argmax(rows + NOISE[self.s.round_pos[: rows.shape[0]]] if self.hot else rows, -1)

    def rows(self, whose):
        assert set(whose) == {0}

    def ends(self, tokens, at):
        return not self.stop.isdisjoint(tokens) or at >= CTX

    def late(self, left):
        self.left.append(left)

    def prompt(self, ids):
        """The prompt's pass; -> its state, the first token (drawn by the scheduler's sampler)."""
        st = self.s.fixed.state()
        self.s._round = None
        x = self.text.rows(torch.tensor(ids), st, self.emb[ids])[-1:] @ self.w.get("head")
        st.keep()
        return st, int((x + NOISE[len(ids) - 1] if self.hot else x).argmax())


class Served(Server):
    """... its card played."""

    def __init__(self, toy, seed=0, right=0.8, hot=False, gate=True, filed=False):
        super().__init__(toy, Oracle(right, seed), hot, gate, filed)
        s, self.card = self.s, Card(seed)
        self.ahead, self.stuck, self.hasty = A.Ahead(s), False, False
        s.rounds_ahead = self.ahead
        for g in (s.fixed.gate, s.embeds, s.draft_embeds):
            if g is not None:
                g.wait = functools.partial(self._at_the_gate, g, g.wait)
        send, propose, late = self.ahead._send, s.propose, s.late_words
        self.ahead._send = lambda n: self.card.put(lambda: self._copied(send, n))
        of, late.wait = late.of, functools.partial(self._at_the_words, late, late.wait)
        late.of = lambda k: self.card.put(lambda: of(k))
        s.propose = lambda token, at: (self._rests(), propose(token, at), self.card.passed.clear())[1]
        s.behind_round = self._behind

    def _rests(self):
        assert not self.card.todo, "drafted while a round was on the card"

    def _copied(self, send, n):
        send(n)
        self.ahead._words[:] = -7                                # the host's copies: written anew for every round, or this is seen
        if self.s.fixed.gate is None:
            self.ahead._rows[:] = float("nan")

    def _at_the_words(self, late, wait):
        """The round's words come from the host once, however often this round is begun anew; what lies there afterwards is nobody's."""
        if late not in self.card.passed:
            comes = int(late.late) == int(late.card[-1])
            if comes and int(late._word[0]) < int(late.late):        # the card was quicker than the host
                raise Stand
            wait()
            if comes:
                late.rows[:-1] = -7
            self.card.passed.add(late)

    def _at_the_gate(self, gate, wait, T):
        if gate not in self.card.passed:
            if int(gate._word[0]) < int(gate.expect):            # the card was quicker than the host
                if not (self.hasty and gate is self.s.draft_embeds):
                    raise Stand
                gate.count[1] += 1                               # ... and its time is up: on with the rows that stand there, as the kernel does it
                return gate.card[:T]
            wait(T)
            self.card.passed.add(gate)
            gate.rows[:] = 0x7FC0 if gate.rows.dtype == "int16" else float("nan")                  # (either way no number)
        return gate.card[:T]

    def _behind(self, n, draw=None, parts=0):
        s, put = self.s, self.card.put
        put(lambda: s.round_best[:n].copy_(draw(s.round_logits[:n])))
        put(s._name_parts if parts else s._name), put(lambda: s._named_host.copy_(s._named))
        named = self.card.event()
        put((lambda: s._draft_for(0, 1)) if parts else s._draft), put(lambda: s._told_host.copy_(s._told))
        put(lambda: (s.round_logits.fill_(float("nan")), s.round_tapped.fill_(float("nan")), s.round_best.fill_(-1)))
        return named, self.card.event()

    #: rounds whose words came behind their launch
    firsts = 0

    def launch(self, rung, launched, posted, begun, out=None):
        assert self.prepared == 1 and begun is None, "a launch without its own preparation"
        self.prepared, self.launched = 0, self.launched + 1
        self.card.put(lambda: self.s._round_step(rung, None))
        if out is not None:
            self.firsts += 1
            out()
        for _ in range(5000 if self.stuck else 0):               # a launch that comes back when the card has passed the gates
            if self.card.run():
                break
            time.sleep(0.001)
        self.card.run(self.card.rng.choice((0, 0, 1, 2)))
        launched(), posted()
        return self.launched

    # -- the same tokens one by one, by the sequence form
    def answer(self, ids, n):
        """The ``n`` tokens behind ``ids``; the drafter learns them."""
        st, out = D.V41State.new(self.text.cfg), []
        x = self.text.rows(torch.tensor(ids), st, self.emb[ids])[-1:]
        for _ in range(n):
            row = x @ self.w.get("head")
            out.append(int((row + NOISE[len(ids) + len(out) - 1] if self.hot else row).argmax()))
            x = self.text.rows(torch.tensor(out[-1:]), st, self.emb[out[-1:]])
        self.oracle.learn(len(ids), out)
        return out


class Judge:
    """The sequence form over the tokens as they were said."""

    def __init__(self, x, ids):
        self.x, self.st, self.n, self.ties = x, D.V41State.new(x.text.cfg), 0, 0
        self._read(ids)

    def _read(self, ids):
        x = self.x
        self.row = x.text.rows(torch.tensor(ids), self.st, x.emb[ids])[-1] @ x.w.get("head")
        if x.hot:
            self.row = self.row + NOISE[self.st.pos - 1]

    def says(self, token):
        gap = float((self.row.max() - self.row[token]) / self.row.std())
        self.n, self.ties = self.n + 1, self.ties + (gap > 0)
        # What rounding alone does here, counted over rounds of drawn lengths with wrong drafts among them, in the forms this test runs (sums in fp32): 1 400 texts of 70 tokens, 96 617 rows, 107 other tokens
        # than the sequence form's, the widest 0.77, 0.74, 0.44 and 0.36 behind it, four at the most in one text. With their rounds held fast the two widest came again to the bit, on the code before the round's new
        # launches, too, and with sums in fp64 rounds and sequence form agree. The first of them begins with one value of 768 that lies 2e-8 beside the edge of an e4m3 step; this small model makes a row 31 % off of it. A
        # token taken at random lies some 2 behind.
        # The limits: 0.5 and 2 + n // 8 were red for rounding alone in two of 1 387 of these texts, these in none, and of four errors of a round's own (test_deepseek_v41_rounds_1228) they see each in as many of 60 texts or
        # more: 32 for 14, 59 for 55, 60, 60.
        assert gap < GAP, (self.st.pos, token, int(self.row.argmax()), gap)
        assert self.ties <= 4 + self.n // 32, (self.ties, self.n)
        self._read([token])


def text_of(n, seed):
    return torch.randint(0, VOCAB, (n,), generator=torch.Generator().manual_seed(seed)).tolist()


@played
@pytest.mark.parametrize("prompt,right,hot", [(1, 0.8, False), (3, 0.0, False), (17, 0.95, False), (40, 1.0, False), (71, 0.6, False), (33, 0.8, True), (2, 0.95, True)])
def test_the_answer_is_the_one_token_by_token(toy, prompt, right, hot):
    for seed, (gate, filed) in enumerate(((True, True), (False, prompt % 2 == 0)) if prompt < 40 else ((True, False), (False, True))):
        x = Served(toy, seed, right, hot, gate, filed)
        ids = text_of(prompt, seed)
        x.answer(ids, 90)
        st, token = x.prompt(ids)
        judge = Judge(x, ids)
        judge.says(token)
        x.ahead.begin(st, x)
        for i in range(89):
            token = x.ahead.token(prompt + i, token)
            judge.says(token)
            x.card.idle()
        r = x.s.stats
        assert r["rounds"] <= x.launched and x.ahead.dropped == 0 and (right < 0.9 or r["tokens"] / r["rounds"] > 1.5)
        x.ahead.land()
        assert not x.card.todo and x.ahead.now is None and (x.card.stood > 0 if gate else filed or not x.card.stood), x.card.stood      # (the embedding's rows may be there before the card is)
        if filed:
            assert x.oracle.rows and all(x.oracle.rows) and x.s.draft_lost == 0 and x.s.trunk.embed.count["read"] and x.s.trunk.embed.count["kept"]      # some at hand, some read behind the launch


@played
def test_one_round_ahead_and_never_two(toy):
    x = Served(toy, 1, 0.9)
    ids = text_of(20, 1)
    x.answer(ids, 60)
    st, token = x.prompt(ids)
    x.ahead.begin(st, x)
    for i in range(59):
        token = x.ahead.token(20 + i, token)
        a = x.ahead
        assert a.out is not None and a.out.at == a.now.at + len(a.now.said) and a.out.tokens[0] == a.now.said[-1]          # launched from the token the card named ...
        assert x.launched == x.s.stats["rounds"] + 2 and a.end == x.launched - 1                                            # ... one behind the one that is handed over, no more
    assert x.s.stats["again"] == 1                                              # drafted while the card waited: behind the prompt alone


@played
@pytest.mark.parametrize("hot", [False, True])
def test_going_on_from_another_token_drops_the_round_ahead(toy, hot):
    """A place within the round that is handed over, or right behind it, and another token there: everything behind that place is computed anew, with a round of dropped tokens already written behind it."""
    g = random.Random(4)
    for seed in range(3):
        x = Served(toy, seed, 0.9, hot, gate=seed != 1, filed=seed > 0)
        ids = text_of(18 + seed, seed)
        x.answer(ids, 40)
        st, token = x.prompt(ids)
        x.ahead.begin(st, x)
        n, said, drops, judge = len(ids), [token], 0, Judge(x, ids + [token])
        while len(said) < 70:
            token = x.ahead.token(n + len(said) - 1, said[-1])
            judge.says(token)
            said.append(token)
            x.card.idle()
            if g.random() < 0.12:
                r = x.ahead.now
                at = r.at + g.randint(1, len(r.said))                           # (its first token is the one the round was given)
                said = said[: at - n]                                           # (or behind all of them: the round knows more than it has been asked for)
                said.append((r.said[n + len(said) - r.at - 1] + g.randint(1, VOCAB - 1)) % VOCAB)
                x.answer(ids + said, 45)
                judge = Judge(x, ids + said)
                drops += 1
        assert drops >= 3 and x.ahead.dropped >= drops - 1                      # (behind the last one nothing was asked)


@played
def test_an_answer_that_seemed_to_end_goes_on(toy):
    """No round goes out behind tokens that end the answer; asked for all the same, it goes out then."""
    x = Served(toy, 2, 0.9)
    ids = text_of(25, 2)
    want = x.answer(ids, 60)
    x.stop = set(want[7:20:4])
    st, token = x.prompt(ids)
    x.ahead.begin(st, x)
    waited, judge = 0, Judge(x, ids + [token])
    for i in range(59):
        token = x.ahead.token(25 + i, token)
        judge.says(token)
        waited += x.ahead.out is None
        assert (x.ahead.out is None) == (not x.stop.isdisjoint(x.ahead.now.said))
    assert waited


@played
def test_the_next_conversation_finds_the_card_at_rest_and_nothing_of_the_last_one(toy, monkeypatch, tmp_path):
    monkeypatch.setattr(A, "EVERY", 7)
    x = Served(toy, 3, 0.9, filed=True)
    x.s.trunk.embed.path = str(tmp_path / "t")
    for seed, (n, steps) in enumerate(((30, 13), (9, 21), (64, 1), (2, 40))):
        ids = text_of(n, 10 + seed)
        x.answer(ids, steps + 1)
        st, token = x.prompt(ids)
        x.ahead.begin(st, x)
        judge = Judge(x, ids + [token])
        for i in range(steps):
            token = x.ahead.token(n + i, token)
            judge.says(token)
        assert x.card.todo                                                      # a round nobody will ask for
        x.ahead.land()
        assert not x.card.todo and x.ahead.now is None and x.ahead.out is None and x.ahead.dropped == seed + 1
    x.ahead.reads.shutdown()
    assert (tmp_path / "t.used").stat().st_size == 4 * 7                       # (with every line: which rows are kept, for the next start)


@played
@pytest.mark.parametrize("stop", [1, 2, 5, 16])
def test_the_state_left_behind_is_the_sequence_forms(toy, stop):
    """What stands in the static buffers when the rounds end, with a dropped one behind it, is what a prompt's piece can go on from."""
    x = Served(toy, 5, 0.9)
    ids = text_of(23, 5)
    x.answer(ids, 60)
    st, token = x.prompt(ids)
    x.ahead.begin(st, x)
    said = [token]
    for i in range(stop):
        said.append(x.ahead.token(23 + i, said[-1]))
    said += x.ahead.now.said[len(said) - (x.ahead.now.at + 1 - 23):]            # what the round names beyond the last one asked for
    x.ahead.land()
    whole, n = ids + said + text_of(12, 6), st.pos
    assert n == 23 + len(said) - 1
    x.s.fixed.leave()
    ref = D.V41State.new(x.text.cfg)
    x.text.rows(torch.tensor(whole[:n]), ref, x.emb[whole[:n]])
    a, b = (x.text.rows(torch.tensor(whole[n:n + 12]), s, x.emb[whole[n:n + 12]]) for s in (ref, st))
    assert torch.equal(ref.ngram, st.ngram) and float((a - b).norm() / a.norm()) < 5e-2


@played
@pytest.mark.parametrize("right,gate,filed", [(0.0, True, True), (0.9, False, False), (0.9, True, True)])
def test_the_scheduler_s_own_way_answers_the_same(toy, right, gate, filed):
    """The path every other request takes: the logits of a round handed out row by row, the next one launched when the scheduler asks."""
    x = Served(toy, 6, right, gate=gate, filed=filed)
    s = x.s
    ids = text_of(37, 6)
    x.answer(ids, 70)
    st, token = x.prompt(ids)
    s._states[0], judge = st, Judge(x, ids + [token])
    for i in range(69):
        fb = types.SimpleNamespace(req_pool_indices=torch.tensor([0]), positions=torch.tensor([37 + i]), input_ids=torch.tensor([token]))
        have = s.decode_answer(fb)
        if have is None:
            s.before_decode_replay(fb)
            have = s._round_step(s.decode_graph_rung_for(fb), None)
            x.card.passed.clear()
        token = int(have.next_token_logits.argmax())
        judge.says(token)
    assert s.stats["rounds"] and (right < 0.5 or s.stats["tokens"] / s.stats["rounds"] > 1.5)


@played
def test_the_drafter_sees_nothing_of_a_dropped_round(toy):
    """The checkpoint's own drafter on toy weights: its proposals behind a place are the same whether or not a round and a half of dropped rows stand behind that place."""
    from flliper.srt.models.deepseek_v41_dspark import Drafter

    text, emb, w = toy
    set_ = dict(dspark_block_size=5, num_nextn_predict_layers=2, dspark_num_experts_per_tok=2, dspark_target_layer_ids=[5, 6, 7], dspark_noise_token_id=1)
    ex = torch.randn((text.cfg.experts, HID, HID), generator=torch.Generator().manual_seed(8)) / HID ** 0.5
    routed = lambda i, x, ids, p: torch.einsum("tkh,tk->th", torch.einsum("th,tkho->tko", x.float(), ex[ids]), p)  # noqa: E731
    g = torch.Generator().manual_seed(9)
    rows = torch.randn((90, 3 * HID), generator=g)
    clean, used = (Drafter(text, set_, routed, lambda ids: emb[ids], WIDE) for _ in range(2))
    for at in range(0, 84, 7):
        clean.read(rows[at: at + 7], torch.arange(at, at + 7)), used.read(rows[at: at + 7], torch.arange(at, at + 7))
        p = at + 7
        for ahead in (p, p + WIDE - 1):                                        # the round's own dropped rows, then a round launched behind all of them
            used.read(torch.randn((WIDE, 3 * HID), generator=g), torch.arange(ahead, ahead + WIDE))
        a, b = (d.propose(torch.tensor([at % VOCAB]), torch.tensor([p])) for d in (clean, used))
        assert torch.equal(a[0], b[0]) and torch.allclose(a[1], b[1], atol=1e-5), at


@played
def test_a_launch_that_waits_for_the_card_gets_its_rows_first(toy, monkeypatch, caplog):
    """If a launch does not come back while the card stands at the gate: the rows are laid all the same, no token is wrong, and from then on they are laid in front of the launch."""
    monkeypatch.setattr(A.Ahead, "STUCK", 0.05)
    x = Served(toy, 8, 1.0, filed=True)
    x.stuck, ids = True, text_of(19, 8)
    x.answer(ids, 40)
    st, token = x.prompt(ids)
    x.ahead.begin(st, x)
    judge = Judge(x, ids + [token])
    with caplog.at_level("WARNING"):
        for i in range(39):
            token = x.ahead.token(19 + i, token)
            judge.says(token)
    assert not x.ahead.late_rows and not x.ahead.proved and sum("came back only when" in r.message for r in caplog.records) == 1 and "rows" in x.ahead.clock.GAP


def without_its_row(toy, caplog):
    """A drafter whose time at its gate is up whenever the host has not been there first; -> every round with whether the proposals it was launched behind were made from the right row, and whether they were
    dropped; what was said. (Asked where the host takes the proposals: the card goes on to the next ones only behind the launch.)"""
    x = Served(toy, 11, 1.0, filed=True)
    x.hasty, ids, rounds, last, launch = True, text_of(22, 11), [], [None], x.ahead._launch

    def proposals(told, parts):
        got = M.proposals_for(x.s, told, parts)
        last[0] = x.oracle.rows[-1], not got[0][0]
        return got

    def launched(*a):
        r = launch(*a)
        rounds.append((r, *last[0]))
        return r

    x.s.proposals_for, x.ahead._launch = proposals, launched
    x.answer(ids, 70)
    st, token = x.prompt(ids)
    x.ahead.begin(st, x)
    judge = Judge(x, ids + [token])
    with caplog.at_level("WARNING"):
        for i in range(69):
            token = x.ahead.token(22 + i, token)
            judge.says(token)
            x.card.idle()
    return x, rounds, [r.message for r in caplog.records if "did not come in time" in r.message]


@played
def test_a_drafter_that_did_not_get_its_row_proposes_nothing(toy, caplog, monkeypatch):
    """What it says then was computed from the last token's row. The round names it, no draft of it goes out, the answer is right; with the check taken out such drafts do go out."""
    x, rounds, said = without_its_row(toy, caplog)
    wrong, dropped = [r for r, right, _d in rounds if not right], [r for r, _right, d in rounds if d]
    assert len(wrong) >= 5 and len(said) == len(dropped) == x.s.draft_lost and all(d for _r, right, d in rounds if not right)      # (the row that stood there may be the right one by chance: dropped as well)
    assert int(x.s.draft_embeds.count[1]) - x.s.draft_lost in (0, 1)                                           # (the last one's nobody has heard)
    assert all(len(r.tokens) == 1 for r in dropped) and any(len(r.tokens) > 1 for r, _right, d in rounds if not d)
    behind = [rounds[i + 1] for i, (_r, _right, d) in enumerate(rounds[:-1]) if d]
    assert any(right and not d and len(r.tokens) > 1 for r, right, d in behind)                                # (one token, and the round behind it is as any other)
    monkeypatch.setattr(M, "proposals_for", lambda self, told, parts: [([int(t) for t in told[:5]], told[5:10].tolist())])
    _x, rounds, _said = without_its_row(toy, caplog)
    assert any(len(r.tokens) > 1 for r, right, _d in rounds if not right)


def test_the_drafter_s_gate_gives_up_sooner_than_a_round_s(monkeypatch):
    """Half a second against some four: a net under the drafter alone. What a round computes without its rows is worth nothing, so a round goes on waiting."""
    from flliper.srt.models import deepseek_v41_step as ST
    from flliper.srt.models import qwen4_exp_ple_decode_pread as P

    looks = []
    monkeypatch.setattr(P, "_ple_stage_gate_kernel", {(1,): lambda *a, MAX_SPINS, num_warps: looks.append(MAX_SPINS)})
    x = Server(make_toy(), Oracle(1.0, 1), filed=True)
    for g in (x.s.fixed.gate, x.s.embeds, x.s.draft_embeds):
        ST.Gate.hold(g)
    assert looks == [4_000_000, 4_000_000, ST.DRAFT_LOOKS] and 5 * 38.3 < 1e3 * ST.DRAFT_LOOKS * 3.63 / 4e6 < 600


class Asked:
    """An event of the played card behind all it has to do by now: every look at it lets the card go on a little."""

    def __init__(self, card):
        self.card, self.e = card, None

    def record(self, stream):
        self.e = self.card.event()

    def query(self):
        self.card.run(2)
        return self.e.done


@played
def test_the_drafter_has_its_row_while_the_host_waits_for_the_card(toy, monkeypatch, caplog):
    """The scheduler's thread sends the card a word between two rounds, or behind a launch, and waits until it is through (formhp_row_guard, the exchange): the drafter behind the round stands on the card and
    waits for that same thread. It gets its row from there, once, no proposal is lost and every token is right. Without it the two wait for each other; and nothing is owed any more behind the answer."""
    from flliper.srt import formhp_blocking_sync as BS

    def play(owing, seed=3):
        x = Served(toy, seed, 1.0, filed=True)
        waits, fed, feed, launch, rng = [0], [], x.ahead._feed, x.launch, random.Random(seed)
        monkeypatch.setattr(BS, "_event_for", lambda stream: Asked(x.card)), monkeypatch.setattr(BS, "OWED_AFTER_S", 0.0)

        def wait():
            waits[0] += 1
            BS.wait_stream(types.SimpleNamespace(synchronize=lambda: x.card._until(x.card.event())), blocking=False)

        x.ahead._feed = lambda: (fed.append(x.s.fixed.number), feed())[1]
        x.launch = lambda *a: (launch(*a), wait() if rng.random() < 0.3 else None)[0]
        ids = text_of(22, seed)
        x.answer(ids, 60)
        st, token = x.prompt(ids)
        x.ahead.begin(st, x)
        if not owing:
            BS.owe(None)
        judge = Judge(x, ids + [token])
        for i in range(59):
            token = x.ahead.token(22 + i, token)
            judge.says(token)
            if rng.random() < 0.5:
                wait()
        x.ahead.land()
        return x, waits[0], fed

    x, waits, fed = play(True)
    assert waits > 20 and fed == sorted(set(fed)) and len(fed) == x.launched and x.s.draft_lost == int(x.s.draft_embeds.count[1]) == 0
    assert BS._OWED[0] is None and "did not come in time" not in caplog.text
    n = sum(x.ahead.handed.values())                                                      # (counted by whoever waited: here this file's own function)
    assert 5 < n <= waits and list(x.ahead.handed) == [__name__.rsplit(".", 1)[-1]] and x.ahead.said().endswith(f"while the scheduler's thread waited for it: {n} ({__name__.rsplit('.', 1)[-1]} {n})")
    with pytest.raises(AssertionError, match="the host waits for the card, and the card for the host"):
        play(False)


@played
def test_memory_goes_back_to_the_driver_when_no_drafter_waits(toy, monkeypatch):
    """``empty_cache`` returns when the card is empty. The scheduler's thread lets the prompts' pool go between two rounds of an answer (formhp_lend_rows): the drafter behind the round under way has its row
    before that, and nothing is lost by it. Without it the thread and the card wait for each other."""
    from flliper.srt import formhp_blocking_sync as BS
    from flliper.srt import formhp_lend_rows as LR
    from flliper.srt import formhp_pfpool as PP

    monkeypatch.setattr(BS, "OWED_WAIT_S", 60.0)                                            # (a busy machine is no reason to give up)

    def play(seed=5):
        x = Served(toy, seed, 1.0, filed=True)
        rng, gone, there = random.Random(seed), [], x.ahead._there
        x.ahead._there = lambda e: (x.card.run(2), there(e))[1]                                 # (the card goes on while the host looks)
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: gone.append(x.card._until(x.card.event())))
        monkeypatch.setattr(PP, "active", lambda: False, raising=False), monkeypatch.setattr(PP, "release", lambda why: 0), monkeypatch.setattr(LR, "_kept_pool_mib", lambda: 0.0)
        ids = text_of(22, seed)
        x.answer(ids, 60)
        st, token = x.prompt(ids)
        x.ahead.begin(st, x)
        judge = Judge(x, ids + [token])
        for i in range(59):
            token = x.ahead.token(22 + i, token)
            judge.says(token)
            if rng.random() < 0.5:
                assert LR._drop_kept_pool(3000.0) == 0.0
        x.ahead.land()
        assert LR._drop_kept_pool(3000.0) == 0.0
        return x, len(gone)

    x, gone = play()
    assert gone > 20 and x.s.draft_lost == int(x.s.draft_embeds.count[1]) == 0 and set(x.ahead.handed) == {"empty_cache"} and 10 < x.ahead.handed["empty_cache"] <= gone
    said = []
    monkeypatch.setattr(BS, "nothing_owed", lambda: True), monkeypatch.setitem(LR._DROPS, "said", 0), monkeypatch.setattr(LR.logger, "warning", lambda text, *a: said.append(text % a))
    with pytest.raises(AssertionError):
        play()
    assert "the host waits for the card, and the card for the host" in said[0]                  # (it says so once and keeps the pool)


@played
def test_no_call_that_waits_for_an_empty_card_stands_against_the_drafter(toy, monkeypatch):
    """Whoever makes it on the scheduler's thread, and wherever: between two rounds or behind a launch. Each of the three kinds is made while the drafter's row is due, however the threads of the machine run: until each
    has met it, one follows every launch, and it is one that has not."""
    from flliper.srt import formhp_blocking_sync as BS
    from flliper.srt import formhp_capture_gate as CG

    monkeypatch.setattr(BS, "OWED_WAIT_S", 60.0)                                            # (a busy machine is no reason to give up; what is handed over ends the wait at once)
    CG.uninstall_foreign_guard()
    at = []
    rt = types.SimpleNamespace(cudaHostRegister=lambda *a: 0, cudaHostUnregister=lambda *a: at[0].card._until(at[0].card.event()))
    for name in ("synchronize", "empty_cache"):
        monkeypatch.setattr(torch.cuda, name, lambda *a: at[0].card._until(at[0].card.event()))
    monkeypatch.setattr(torch.cuda, "cudart", lambda: rt)

    def play(seed=7):
        x = Served(toy, seed, 1.0, filed=True)
        at[:] = [x]
        rng, made, there, launch = random.Random(seed), [], x.ahead._there, x.launch
        x.ahead._there = lambda e: (x.card.run(2), there(e))[1]

        left = lambda: [k for k, name in enumerate(("synchronize", "empty_cache", "cudaHostUnregister")) if name not in x.ahead.handed]  # noqa: E731

        def one():
            made.append(left()[0] if left() and x.ahead.feed_open() else rng.randrange(3))
            (torch.cuda.synchronize, torch.cuda.empty_cache, lambda: rt.cudaHostUnregister(0))[made[-1]]()

        x.launch = lambda *a: (launch(*a), one() if rng.random() < 0.2 or left() else None)[0]
        ids = text_of(22, seed)
        x.answer(ids, 60)
        st, token = x.prompt(ids)
        x.ahead.begin(st, x)
        judge = Judge(x, ids + [token])
        for i in range(59):
            token = x.ahead.token(22 + i, token)
            judge.says(token)
            if rng.random() < 0.4:
                one()
        x.ahead.land()
        return x, made

    try:
        x, made = play()
        assert len(made) > 20 and set(made) == {0, 1, 2} and x.s.draft_lost == int(x.s.draft_embeds.count[1]) == 0
        assert set(x.ahead.handed) == {"synchronize", "empty_cache", "cudaHostUnregister"} and sum(x.ahead.handed.values()) <= len(made)      # (by the call's own name)
        CG.uninstall_foreign_guard()
        monkeypatch.setenv(CG.ENV, "0")
        with pytest.raises(AssertionError, match="the host waits for the card, and the card for the host"):
            play()
    finally:
        CG.uninstall_foreign_guard()


def test_who_lets_memory_go_waits_for_the_moment_and_not_for_ever(monkeypatch):
    """The thread that owes a word hands it over; another one waits until it is; whoever does not get there within the time leaves the call for later. The kept pool then stands until the next tick."""
    import threading
    import time as time_

    from flliper.srt import formhp_blocking_sync as BS
    from flliper.srt import formhp_lend_rows as LR
    from flliper.srt import formhp_pfpool as PP

    assert BS.nothing_owed(0.0)
    left, freed = [3], []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: freed.append(left[0])), monkeypatch.setattr(PP, "active", lambda: False, raising=False)
    monkeypatch.setattr(PP, "release", lambda why: 0), monkeypatch.setattr(LR, "_kept_pool_mib", lambda: 0.0)

    def hand_over():
        left[0] = max(0, left[0] - 1)
        return not left[0]

    def aside(wait_s):
        got = []
        t = threading.Thread(target=lambda: got.append(BS.nothing_owed(wait_s)))
        t.start(), t.join(5.0)
        return got

    BS.owe(hand_over, lambda: left[0] > 0)
    try:
        assert aside(0.02) == [False] and left == [3]                                          # (never by another thread's hand)
        assert LR._drop_kept_pool(3000.0) == 0.0 and freed == [0] and aside(0.0) == [True]
        left[0] = 1
        threading.Timer(0.05, lambda: left.__setitem__(0, 0)).start()
        t0 = time_.perf_counter()
        assert aside(2.0) == [True] and time_.perf_counter() - t0 < 1.0
        BS.owe(lambda: False), monkeypatch.setattr(BS, "OWED_WAIT_S", 0.01)
        later = LR._DROPS.get("later", 0)
        assert LR._drop_kept_pool(3000.0) == 3000.0 and freed == [0] and LR._DROPS["later"] == later + 1
    finally:
        BS.owe(None)
    assert LR._drop_kept_pool(3000.0) == 0.0 and len(freed) == 2


def test_a_wait_of_another_thread_or_with_nothing_owed_is_the_stream_s_own(monkeypatch):
    import threading

    from flliper.srt import formhp_blocking_sync as BS

    calls = []
    stream = types.SimpleNamespace(synchronize=lambda: calls.append("stream"))
    monkeypatch.setattr(BS, "_event_for", lambda s: types.SimpleNamespace(record=lambda s: calls.append("event"), query=lambda: True))
    BS.wait_stream(stream, blocking=False)
    BS.owe(lambda: calls.append("owed"))
    try:
        t = threading.Thread(target=lambda: BS.wait_stream(stream, blocking=False))
        t.start(), t.join()
        assert calls == ["stream", "stream"]
        BS.wait_stream(stream, blocking=False)
        assert calls == ["stream", "stream", "event"]                                    # (there at the first look: nobody is asked for anything)
        del calls[:]
        monkeypatch.setattr(BS, "OWED_AFTER_S", 0.0)
        monkeypatch.setattr(BS, "_event_for", lambda s: types.SimpleNamespace(record=lambda s: None, query=lambda: False))
        BS.owe(lambda: (calls.append("owed"), len(calls) == 3)[1])
        BS.wait_stream(stream, blocking=False)
        assert calls == ["owed"] * 3 + ["stream"]                                         # (handed over: from there on the stream's own wait)
    finally:
        BS.owe(None)


@played
def test_lent_rows_go_back_in_the_middle_of_an_answer_and_nobody_stands(toy, monkeypatch, caplog):
    """The give-back itself, between the rounds of an answer: the lend unmaps levels (formhp_lend_rows), its arena waits for the whole card first (formhp_lend_vmm), and behind the last round the drafter waits on the
    card for the row this very thread lays. It has the row before that: the levels are gone, every token is right, no proposal is lost. Without the guard the two wait for each other."""
    from flliper.srt import formhp_blocking_sync as BS
    from flliper.srt import formhp_capture_gate as CG
    from flliper.srt import formhp_lend_rows as LR
    from flliper.srt import formhp_lend_vmm as LV

    monkeypatch.setattr(BS, "OWED_WAIT_S", 60.0)                                            # (a busy machine is no reason to give up)
    CG.uninstall_foreign_guard()
    at = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: at[0].card._until(at[0].card.event()))
    monkeypatch.setattr(torch.cuda, "cudart", lambda: types.SimpleNamespace())

    def play(seed=11):
        x = Served(toy, seed, 1.0, filed=True)
        at[:] = [x]
        rng, there, backed = random.Random(seed), x.ahead._there, [0]
        x.ahead._there = lambda e: (x.card.run(2), there(e))[1]                                 # (the card goes on while the host looks)
        memory = types.SimpleNamespace(claim=lambda f, lo, hi: backed.__setitem__(0, backed[0] + hi - lo), release_many=lambda spans, fence=None: backed.__setitem__(0, backed[0] - sum(hi - lo for _f, lo, hi in spans)),
                                       committed_bytes=lambda: backed[0], experts_bytes=lambda: backed[0], close=lambda: None)
        lend = LR.LendRows(LV.VmmLendArena(memory, [0, 1], {0: 10, 1: 8}, {0: 6, 1: 6}, {"w13": 4}, {"w13": {0: 0, 1: 64}}, ptrs={"w13": {0: 1000, 1: 2000}}))

        def give_back():
            assert lend.arena.set_rows(lend.k_boot + 3) == 0 and lend.lent_levels() == 3 and backed[0] == 24
            with monkeypatch.context() as mp:
                mp.setattr(torch.cuda, "is_available", lambda: True)
                return lend._unmap_to(1, "decode, no prefill waiting")

        ids = text_of(22, seed)
        x.answer(ids, 60)
        st, token = x.prompt(ids)
        x.ahead.begin(st, x)
        judge, backs = Judge(x, ids + [token]), 0
        for i in range(59):
            token = x.ahead.token(22 + i, token)
            judge.says(token)
            if rng.random() < 0.4:
                if give_back():
                    return x, lend, backs
                assert lend.lent_levels() == 1 and backed[0] == 8
                assert lend.arena.set_rows(lend.k_boot) == 0
                backs += 1
        x.ahead.land()
        return x, lend, backs

    try:
        x, lend, backs = play()
        assert backs > 15 and lend.stats["backs"] == backs and lend.disabled is None and x.s.draft_lost == int(x.s.draft_embeds.count[1]) == 0 and "did not come in time" not in caplog.text
        assert set(x.ahead.handed) == {"synchronize"} and 5 < x.ahead.handed["synchronize"] <= backs                   # (as often it would have stood)
        CG.uninstall_foreign_guard()
        monkeypatch.setenv(CG.ENV, "0")
        _x, lend, backs = play()
        assert backs < 15 and "the host waits for the card, and the card for the host" in lend.disabled
    finally:
        CG.uninstall_foreign_guard()


def test_who_waited_is_read_from_the_stack():
    """Nobody has to say it: the first caller outside of the waiting itself."""
    from flliper.srt.models import deepseek_v41_ahead as A

    def called_from(*names):
        f = A._who_waits
        for n in names:                                                                   # (the innermost first)
            ns = {"f": f}
            exec(compile("def g():\n    return f()", f"/x/{n}.py", "exec"), ns)
            f = ns["g"]
        return (lambda: f())()

    assert called_from("deepseek_v41_ahead", "formhp_blocking_sync", "formhp_row_guard", "formhp_lend_vmm") == "lending"
    assert called_from("deepseek_v41_ahead", "formhp_blocking_sync", "formhp_swap_engine") == "formhp_swap_engine"
    assert called_from("deepseek_v41_ahead", "formhp_blocking_sync", "formhp_lend_rows") == "empty_cache"


def test_the_drafter_s_gate_gives_up_sooner_than_a_round_s(monkeypatch):
    """Half a second against some four: a net under the drafter alone. What a round computes without its rows is worth nothing, so a round goes on waiting."""
    from flliper.srt.models import deepseek_v41_step as ST
    from flliper.srt.models import qwen4_exp_ple_decode_pread as P

    looks = []
    monkeypatch.setattr(P, "_ple_stage_gate_kernel", {(1,): lambda *a, MAX_SPINS, num_warps: looks.append(MAX_SPINS)})
    x = Server(make_toy(), Oracle(1.0, 1), filed=True)
    for g in (x.s.fixed.gate, x.s.embeds, x.s.draft_embeds):
        ST.Gate.hold(g)
    assert looks == [4_000_000, 4_000_000, ST.DRAFT_LOOKS] and 5 * 38.3 < 1e3 * ST.DRAFT_LOOKS * 3.63 / 4e6 < 600


@played
def test_a_round_that_did_not_get_its_rows_says_so(toy):
    for gate in ("engram", "embedding"):
        x = Served(toy, 7, 1.0, filed=True)
        ids = text_of(21, 7)
        x.answer(ids, 40)
        st, token = x.prompt(ids)
        x.ahead.begin(st, x)
        for i in range(6):
            token = x.ahead.token(21 + i, token)
        while not x.card.run():
            x.s.feed_drafter(int(x.s._named_host[-3]))
        (x.s.fixed.gate if gate == "engram" else x.s.embeds).count[1] += 1     # what the kernel writes when its time is up
        x.s._name(), x.s._named_host.copy_(x.s._named)
        with pytest.raises(RuntimeError, match="gave up waiting for its rows"):
            for i in range(6, 14):
                token = x.ahead.token(21 + i, token)


@played
@pytest.mark.parametrize("when", ["before", "between", "behind"])
@pytest.mark.parametrize("which", ["the Engram tables", "the embedding"])
def test_rows_of_a_later_round_are_not_taken_for_this_one_s(toy, which, when, monkeypatch):
    """The host lays a later round's rows where the card still has this round's to read: before it begins, while it reads, or right behind it and before anybody has looked. What such a round names is given to nobody."""
    x = Served(toy, 7, 1.0, filed=True)
    ids = text_of(21, 7)
    x.answer(ids, 40)
    st, token = x.prompt(ids)
    judge = Judge(x, ids + [token])
    x.ahead.begin(st, x)
    for i in range(6):
        token = x.ahead.token(21 + i, token)
        judge.says(token)
    g, add, whose = x.s.fixed.gate if which == "the Engram tables" else x.s.embeds, torch.add, ST.Gate.whose
    n, late = x.s.fixed.number, []

    def next_round():
        if not late:
            late.append(1), g.begin(n + 2), g.lay(0, g.rows[1:2].copy()), g.open(n + 2)

    def reads(a, *more, **kw):
        if a.shape[1:] == g.card.shape[1:] and when != "behind" and int(g.expect) == n + 1:
            half = 0 if when == "before" else 1
            add(a[:half], *more, out=kw["out"][:half]), next_round()
            return add(a[half:], *more, out=kw["out"][half:])
        return add(a, *more, **kw)

    def looks(self):
        if self is g and when == "behind" and int(g.expect) == n + 1:
            next_round()
        whose(self)

    monkeypatch.setattr(ST, "torch", types.SimpleNamespace(**{**vars(torch), "add": reads})), monkeypatch.setattr(ST.Gate, "whose", looks)
    with pytest.raises(RuntimeError, match=f"a later round's rows of {which} before the card"):
        for i in range(6, 30):
            token = x.ahead.token(21 + i, token)
            judge.says(token)
    assert late and g.count.tolist()[1:] == [1, 1]


@played
def test_a_later_row_costs_the_drafter_its_proposals(toy, caplog):
    x = Served(toy, 9, 1.0, filed=True)
    ids, s = text_of(12, 9), x.s
    x.answer(ids, 60)
    st, token = x.prompt(ids)
    judge, spoilt, feed = Judge(x, ids + [token]), [], s.feed_drafter

    def fed(t):
        feed(t)
        if s.stats["rounds"] == 4 and not spoilt:
            spoilt.append(1), s.draft_embeds.begin(s.fixed.number + 1)

    s.feed_drafter = fed
    x.ahead.begin(st, x)
    with caplog.at_level("WARNING"):
        for i in range(50):
            token = x.ahead.token(12 + i, token)
            judge.says(token)
    assert spoilt and s.draft_lost == 1 and "a later one lay there (1 so far)" in caplog.text


@played
def test_the_scheduler_s_own_way_hears_of_a_round_without_its_rows(toy):
    x = Served(toy, 9, 1.0, filed=True)
    s, ids = x.s, text_of(12, 9)
    x.answer(ids, 9)
    st, token = x.prompt(ids)
    s.fixed.feed(st, torch.tensor([token]))
    s.embeds.begin(s.fixed.number), s.embeds.lay(0, s.trunk.embed.take([token])), s.embeds.open(s.fixed.number)
    s.round_ids[:1], s.round_pos[:], s.round_n[:], s.round_words[-1:] = token, s._ahead + 12, 1, s.fixed.number
    x.card.put(lambda: s._round_step(s.rung_of(12, 1), None))
    s.fixed.gate.begin(s.fixed.number + 1)
    with pytest.raises(RuntimeError, match="a later round's rows of the Engram tables"):
        s._look_ahead(x._behind(1, x.draw), 12, 1, s.fixed._gram)


@played
def test_the_drafter_s_row_is_laid_between_the_round_and_the_proposals(toy):
    """The path of every other request: a thread waits for the round, lays the row of the token it names and only then waits for the drafter, which stands there."""
    x = Served(toy, 9, 1.0, filed=True)
    s, said = x.s, []
    ids = text_of(12, 9)
    x.answer(ids, 9)
    st, token = x.prompt(ids)
    s.fixed.feed(st, torch.tensor([token]))
    s.embeds.begin(s.fixed.number), s.embeds.lay(0, s.trunk.embed.take([token])), s.embeds.open(s.fixed.number)
    s.round_ids[:1], s.round_pos[:], s.round_n[:], s.round_words[-1:] = token, s._ahead + 12, 1, s.fixed.number
    x.card.put(lambda: s._round_step(s.rung_of(12, 1), None))
    heard = x._behind(1, x.draw)
    got = s._look_ahead(heard, 12, 1, s.fixed._gram)
    assert got["at"] == 13 and got["token"] == int(s._named_host[-3]) and x.oracle.rows[-1] and len(got["ids"]) == 5 and x.card.stood == 0


@played
def test_the_gate_s_kernel_reads_the_host_s_word(monkeypatch):
    """The kernel itself, through triton's interpreter: it waits for this round's word, lets it through when it comes, and says so when it does not."""
    import threading

    from triton.runtime.interpreter import InterpretedFunction

    from flliper.srt.models import qwen4_exp_ple_decode_pread as P
    from flliper.srt.models.deepseek_v41_step import Gate, abreast

    run = InterpretedFunction(P._ple_stage_gate_kernel.fn)
    monkeypatch.setattr(P, "_ple_stage_gate_kernel", run)
    words = torch.zeros(3, dtype=torch.int64)
    g = Gate(torch.zeros((WIDE, 2, 6, DIM)), words[2:])
    monkeypatch.setattr(Gate, "LOOKS", 40)
    g.hold()
    assert g.count.tolist() == [1, 0, 0]                                          # nobody has launched anything yet: a warm-up passes
    words[2] = 1
    g.hold()
    assert g.count.tolist() == [1, 1, 0] and int(g.go) == 0                       # not there: it gives up and counts it
    monkeypatch.setattr(Gate, "LOOKS", 1 << 30)
    rows = [torch.randn((2, 6, DIM)), torch.randn((2, 6, DIM))]
    t = threading.Thread(target=lambda: (time.sleep(0.2), g.begin(1), g.lay(1, abreast(rows)), g.open(1)))
    t.start()
    g.hold()
    t.join()
    assert torch.equal(g.wait(4), g.card[:4])
    assert g.count.tolist() == [2, 1, 0] and torch.equal(g.card[1:3, 0], rows[0]) and torch.equal(g.card[1:3, 1], rows[1]) and not g.card[3:].any()
    half = Gate(torch.zeros((3, HID), dtype=torch.bfloat16), words[2:])        # two-byte rows go over as their bits
    row = torch.randn((2, HID)).to(torch.bfloat16)
    half.begin(1), half.lay(1, row.view(torch.int16).numpy()), half.open(1)
    assert torch.equal(half.wait(3)[1:], row) and not half.card[0].any()
    with pytest.raises(RuntimeError, match="the rows of round 5 are not there"):
        words[2] = 5
        g.wait(1)
    with pytest.raises(RuntimeError, match="round 7 are said to be there, those begun last are round 1's"):
        g.open(7)


@played
def test_the_kernel_that_looks_for_a_later_round(monkeypatch):
    from triton.runtime.interpreter import InterpretedFunction

    from flliper.srt.models import deepseek_v41_kernels as K
    from flliper.srt.models.deepseek_v41_step import Gate

    was = K._later_kernel()
    monkeypatch.setattr(K, "_LATER", was if isinstance(was, InterpretedFunction) else InterpretedFunction(was.fn))
    expect = torch.tensor([4])
    g = Gate(torch.zeros((2, 3)), expect)
    for begun, count in ((3, [0, 0, 0]), (4, [0, 0, 0]), (5, [0, 1, 1]), (9, [0, 2, 2])):          # (an earlier one: the round has been given up already, and counted)
        g.begin(begun)
        K.later(g.expect, g.at, g.count)
        assert g.count.tolist() == count, begun


def test_how_long_a_round_still_runs():
    """By what rounds of its length have taken lately: a new topic makes all of them longer within a few rounds, the line over all rounds follows over hundreds."""
    p = S.Pace([1, 2, 3, 4, 6])
    for i in range(300):
        p.took(1 + i % 4, 25.0 + 8.0 * (1 + i % 4))
    assert all(abs(p.lately(n) / (25.0 + 8.0 * n) - 1.0) < 0.05 for n in (1, 3, 6))
    for i in range(10):
        p.took(1 + i % 4, 1.6 * (25.0 + 8.0 * (1 + i % 4)))
    assert p.ms(3) < 1.15 * 49.0 and all(0.9 < p.lately(n) / (1.6 * (25.0 + 8.0 * n)) < 1.1 for n in (1, 3, 6))
    p.took(3, 5000.0)                                                          # one that waited for a disk
    assert p.lately(3) < 2.0 * 1.6 * 49.0


@played
def test_the_look_beside_a_round_hears_how_long_it_runs_on(toy, monkeypatch):
    now = [50.0]
    monkeypatch.setattr(A.time, "perf_counter", lambda: now[0])
    x = Served(toy, 12, 1.0)
    monkeypatch.setattr(x.s.pace, "lately", lambda n: 40.0 + 10.0 * n)
    ids, launch = text_of(20, 12), x.launch
    x.launch = lambda *a: (launch(*a), now.__setitem__(0, now[0] + 0.020))[0]  # (what the host does beside the round)
    x.answer(ids, 40)
    st, token = x.prompt(ids)
    x.ahead.begin(st, x)
    for i in range(39):
        token = x.ahead.token(20 + i, token)
    assert len(x.left) >= 5 and all(round(1e3 * left) in (27, 37, 47, 57, 77) for left in x.left), x.left           # (40 + 10 n, less 3 between two rounds, less 20)


def test_the_clock_adds_up():
    now = [0.0]
    c = A.Clock(lambda: now[0])
    line = None
    c.mark("scheduler")
    for i in range(A.EVERY + 1):
        assert line is None
        now[0] += 0.020
        c.mark("round")
        line = c.round(late=i % 4 == 0)
        if line:
            break
        c.stood(9.0 if i % 4 == 0 else 3.0, late=i % 4 == 0)
        for k, ms in (("window", 0.3), ("known", 0.4), ("drafter", 1.2), ("rows", 0.5), ("words", 0.1), ("launch", 0.2), ("behind", 5.0), ("scheduler", 2.3)):
            now[0] += ms / 1e3
            c.mark(k)
    assert line and "256 rounds of 30.0 ms" in line.replace("29.9", "30.0") and "to the next launch 2.69 ms" in line and "drafter 1.20" in line and "late to 64" in line, line
    assert "own clock 4.51 ms between two rounds (median 3.00, most 9.0; 9.00 behind the 64 the host came late to)" in line, line
    now[0] += 40.0                                                             # a pause between two answers is nobody's time
    c.mark("scheduler")
    assert not c.sums


def test_the_clock_says_what_its_parts_consist_of():
    """By the clocks of those who do the work: a part's part counts where its part ran, and by itself in front of the rounds the host came late to."""
    now, did = [0.0], {("behind", "tick"): 0.0, ("behind", "scan"): 0.0, ("scan", "decides"): 0.0, ("scheduler", "plans"): 0.0}
    c, line = A.Clock(lambda: now[0], within=lambda: dict(did)), None
    c.mark("scheduler")
    for i in range(A.EVERY):
        slow = i % 4 == 3
        did["scheduler", "plans"] += 100.0                                     # (somebody's work in front of the launch: nobody asked for it)
        now[0] += 0.001
        c.mark("launch")
        for k, ms in ((("behind", "tick"), 1.0), (("behind", "scan"), 9.0 if slow else 5.0), (("scan", "decides"), 8.0 if slow else 4.0)):
            did[k] += ms
        now[0] += 0.012
        c.mark("behind")
        did["scheduler", "plans"] += 3.0 if slow else 1.0
        now[0] += 0.003
        c.mark("scheduler")
        now[0] += 0.004
        c.mark("round")
        line = c.round(late=slow)
        assert (line is None) == (i < A.EVERY - 1)
    assert "within: behind = tick 1.00 (most 1.0), scan 6.00 (most 9.0) [of the scan: decides 5.00 (most 8.0)]; scheduler = plans 1.50 (most 3.0)" in line, line
    assert "|| in front of the 64 it came late to: behind = tick 1.00, scan 9.00 [of the scan: decides 8.00]; scheduler = plans 3.00" in line, line
    assert not c.parts


def test_the_clocks_it_reads_are_there(monkeypatch):
    """Their names are written down here and kept elsewhere: one that has another name there would read as nothing done."""
    import importlib

    for part, module, name, keys, _ms in A.WITHIN:
        of = getattr(importlib.import_module(module), name)
        for k in keys.values():
            assert k in of if isinstance(of, dict) and part != "scan" else isinstance(of, dict) or hasattr(of, k), (module, name, k)
    src = open(os.path.join(os.path.dirname(A.__file__), "..", "layers", "moe", "formhp_bufswap_exec.py")).read()
    assert all(f'STATS["{k}"]' in src for k in A.WITHIN[1][3].values())
    assert {p for p, _k in A._within()} == {"behind", "scan", "scheduler"}


@pytest.mark.parametrize("beside", [False, True])
def test_the_clock_says_what_was_computed_and_who_ran_meanwhile(beside, monkeypatch):
    """A part of 50 ms of which this thread computes 20: the other 30 are named, and beside them the threads that ran, in rounds that are looked at; a look costs no part anything."""
    now, cpu, gc_ms, looks = [0.0], [0.0], [0.0], [0]
    me, book = threading.get_native_id(), {"audit": 0.0, "copier": 0.0, "quiet": 0.0}

    def ran():
        looks[0] += 1
        now[0] += 0.004                                                        # (what a look takes)
        cpu[0] += 0.004
        return {**{(k, me + 1 + i): (v, 0.0) for i, (k, v) in enumerate(book.items())}, ("main", me): (1e3 * cpu[0], 2.0 * looks[0])}

    c, line = A.Clock(lambda: now[0], beside, lambda: cpu[0], ran, lambda: gc_ms[0]), None
    c.mark("scheduler")
    order = [("window", 1, 1), ("known", 1, 1), ("drafter", 1, 0), ("words", 1, 1), ("launch", 1, 1)] + [("rows", 2, 2)]
    order = order if beside else order[:3] + order[5:] + order[3:5]
    for i in range(A.EVERY):
        late = i % 8 == 0                                                      # (a search that takes 40 ms more, and its round is over)
        for k, wall, own in order + [("behind", 90 if late else 50, 20), ("scheduler", 3, 3), ("look", 2, 1)]:
            now[0], cpu[0] = now[0] + wall / 1e3, cpu[0] + own / 1e3
            if k == "behind":
                book["audit"] += 12.0
                book["copier"] += 5.0
                gc_ms[0] += 8.0
            elif k == "scheduler":
                book["audit"] += 100.0                                         # (not beside the part that is looked at)
            c.mark(k)
        now[0] += 0.0 if late else 0.010
        c.mark("round")
        line = c.round(late=late)
        assert (line is None) == (i < A.EVERY - 1)
    assert looks[0] == 2 * (A.EVERY // A.LOOK)
    assert "256 rounds of 75.8 ms" in line and "behind 55.00, scheduler 3.00, look 2.00, round 8.75" in line, line
    assert "came late to 32: beside those " + ("rows 2.00, " if beside else "") + "behind 90.00, scheduler 3.00, look 2.00 (" in line, line
    assert ("computed 4.00 in the gap, rows 2.00, behind 20.00" if beside else "computed 6.00 in the gap, behind 20.00") + ", scheduler 3.00, look 1.00, round 0.00" in line, line
    assert "8.00 for the garbage collector or in it, 2.00 in the queue for a processor, and beside it ran audit 12.00, copier 5.00 (16 rounds looked at)" in line, line
    assert not (c.own or c.others or c.looks or c.gc or c.queue or c.lates or c.this)
    # the threads as they are: this one has been on a processor
    assert A._ran()[threading.current_thread().name, me][0] > 0.0


#: What rounding alone does to the tokens of this small model on a card: how far behind the likeliest one a token may be that rounds of several name instead (in spreads of the row), and how many of the 396 judged ones may be
#: such. Measured on the CPU with the card's roundings to fp16 between its kernels: 132 texts of 100 tokens, 13 068 rows, 262 other tokens (3 texts of 4 have one), the widest 0.80, then 0.79, 0.73 and 0.63; any four of
#: these texts have 8, and 21 at the most in 999 draws of 1 000. With sums in fp64 none at all, the logits 8e-16 apart: it is the last bit of the sums, met by the model's own roundings, not a token computed another way.
#: A token taken at random lies some 2 behind. Rounds whose drafts read the Engram rows of the token before them name some 180 others in four texts, rounds whose drafts are turned by a neighbour's angle some 95. A smaller
#: error can hide in here (one raw row lost a round: some 20); test_deepseek_v41_rounds_1228 sees each of them.
GAP, TIES = 1.2, 30


class Known:
    """A drafter a recording can hold: the answer in a table on the card, wrong and unsure at fixed places. ``wrong`` counts the embedding rows that were not its tokens'."""
    block, targets, embed = 5, (5, 6, 7), None

    def __init__(self):
        self.noise, self.wrong = torch.full((4,), 1, device=DEV), torch.zeros(1, dtype=torch.int64, device=DEV)
        self.answer, self.next = torch.zeros(CTX + 16, dtype=torch.int64, device=DEV), torch.arange(1, 6, device=DEV)

    def read(self, tapped, pos, talk=None):
        pass

    def turn_to(self, talk):
        pass

    def propose(self, token, pos, talk=None):
        if self.embed is not None:
            ids = torch.cat([token, self.noise])
            self.wrong += (self.embed(ids).float() != self.table[ids].float()).any()
        at = pos + self.next
        t, odd = self.answer.index_select(0, at.clamp_max(CTX + 15)), at * 7919 % 10
        return torch.where(odd < 2, (t + 1) % VOCAB, t), torch.where(odd < 3, 0.3, 0.97).float()

    def learn(self, at, tokens):
        self.answer[at: at + len(tokens)] = torch.tensor(tokens, device=DEV)


class OnCard(Server):
    def __init__(self, toy, hot, filed):
        super().__init__(toy, Known(), hot, filed=filed)
        s, self.graphs = self.s, {}
        with torch.no_grad():
            for rung in sorted(s.decode_graph_rungs(), reverse=True):
                for _ in range(2):
                    s._round_step(rung, None)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    s._round_step(rung, None)
                self.graphs[rung] = g
        s.decode_graphs_captured()
        self.oracle.wrong.zero_()                                                  # (the drafter's two runs in front of its recording read a row nobody has laid: they are nobody's text)
        self.ahead = s.rounds_ahead

    def launch(self, rung, launched, posted, begun, out=None):
        self.launched += 1
        begun.record()
        if out is not None:
            out()
        self.graphs[rung].replay()
        launched(), posted()
        return self.launched

    def one_by_one(self, ids, n, said=None):
        """``n`` tokens by rounds of one, each waited for; -> them, and the row each was taken from. ``said`` = the rows behind these very tokens, whatever they name."""
        s = self.s
        st, token = self.prompt(ids)
        out, rows = [token], [None]
        for at in range(len(ids), len(ids) + n - 1):
            s.fixed.feed(st, torch.tensor(out[-1:]))
            if s.embeds is not None:
                s.embeds.begin(s.fixed.number), s.embeds.lay(0, s.trunk.embed.take(out[-1:])), s.embeds.open(s.fixed.number)
            s.round_ids[:1].fill_(out[-1]), s.round_pos.copy_(s._ahead + at), s.round_n.fill_(1), s.round_words[-1:].fill_(s.fixed.number)
            self.graphs[s.rung_of(at, 1)].replay()
            torch.cuda.synchronize()                         # (the next round's rows go where this one reads its own)
            row = s.round_logits[0] + (NOISE[at] if self.hot else 0)
            s.fixed.stood(st, 1)
            rows.append(row.clone())
            # Read whether it is wanted or not: the host waits for the round with it. The next one's rows are laid into the same places, and a gate lets a round pass whose number has been reached, by a later one
            # too: without the wait the card reads the rows of a token further on.
            best = int(row.argmax())
            out.append(best if said is None else said[len(out)])
        s.fixed.owner = None
        self.oracle.learn(len(ids), out)
        return out, rows


@pytest.mark.skipif(DEV == "cpu", reason="needs a card")
@pytest.mark.parametrize("hot,filed", [(False, True), (True, False), (True, True)])
def test_on_the_card(toy, hot, filed):
    """Every token against the row that rounds of one compute behind the very tokens in front of it: its likeliest, or one that rounding puts in its place (:data:`GAP`, :data:`TIES`)."""
    x, ties, judged = OnCard(toy, hot, filed), [], 0
    for seed, n in enumerate((33, 5, 90, 17)):
        ids = text_of(n, seed)
        want, _rows = x.one_by_one(ids, 100)
        st, token = x.prompt(ids)
        assert token == want[0]
        x.ahead.begin(st, x)
        t0, said = time.perf_counter(), [token]
        for i in range(1, 100):
            said.append(x.ahead.token(n + i - 1, said[-1]))
        ms = (time.perf_counter() - t0) * 1e3 / 99
        gaps = [g for g, _late in x.ahead.clock.card]
        assert gaps and all(0.0 < g < 1000.0 for g in gaps)
        r = x.s.stats
        print(f"ZEIT {seed}: {ms:.2f} ms a token, {r['tokens'] / max(1, r['rounds']):.2f} tokens a round, {x.ahead.dropped} rounds dropped, {sum(gaps) / len(gaps):.2f} ms between two")
        if seed == 1 and x.ahead.now.said is not None:                          # and from another token once
            other = (x.ahead.now.said[0] + 1) % VOCAB
            x.ahead.token(x.ahead.now.at + 1, other)
        x.ahead.land()
        assert x.ahead.now is None
        for i, row in enumerate(x.one_by_one(ids, 100, said)[1][1:], 1):
            gap, judged = float((row.max() - row[said[i]]) / row.std()), judged + 1
            if gap > 0:
                ties.append((round(gap, 3), seed, i, said[i], int(row.argmax())))
    print(f"TIES {len(ties)} of {judged}: {sorted(ties, reverse=True)}")
    assert judged == 396 and max(ties, default=(0,))[0] < GAP and len(ties) <= TIES, sorted(ties, reverse=True)
    assert all(int(g.count[1]) == 0 for g in (x.s.fixed.gate, x.s.embeds, x.s.draft_embeds) if g is not None) and int(x.oracle.wrong) == 0
