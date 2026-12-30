# SPDX-License-Identifier: Apache-2.0
"""An image among a prompt's tokens, on every way DeepSeek-V4.1 reads one (models/deepseek_v41: AN IMAGE): its tokens carry a number behind the vocabulary, their rows come with the request, a router picks their
experts by a bias of its own, and no n-gram reaches into them.

The two rules are held against a restatement of the checkpoint's own code (inference/model.py ``Gate``, engram.py ``NgramHash``; MIT, DeepSeek), which was itself run beside this model on small random weights. Every other
way -- pieces, a wavefront, wide pieces with and without the partner cards, a conversation that goes on behind an image, the pipeline -- is held against the sequence form that read the prompt from its first token on."""
import types

import numpy as np
import pytest
import test_deepseek_v41_ahead_1227 as AH
import torch
from test_deepseek_v41_ahead_1227 import text_of
from test_deepseek_v41_keep_1227 import chat, toy  # noqa: F401
from test_deepseek_v41_lead_1228 import CUT, SHAPE, piped, same  # noqa: F401
from test_deepseek_v41_pd_1228 import helped, wide  # noqa: F401
from test_deepseek_v41_step_1227 import HID, VOCAB, first_of_equals, small, torch_forms  # noqa: F401

from flliper.srt import formhp_pd_tools as TOOLS
from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_kernels as K
from flliper.srt.models import deepseek_v41_stage as ST

PAD = 1_000_000


class Picture:
    """An image as the model gets it: so many tokens of one number, and their rows."""

    def __init__(self, seed, n):
        self.id, self.n = PAD + 7919 * seed, n
        self.rows = torch.randn((n, HID), generator=torch.Generator().manual_seed(1000 + seed))

    @property
    def tokens(self):
        return [self.id] * self.n


class Rows:
    """The rows of a whole prompt's tokens: an image's in the order its tokens come."""

    def __init__(self, emb, pictures):
        self.emb, self.pictures = emb, {p.id: p for p in pictures}

    def __getitem__(self, ids):
        ids = torch.as_tensor(ids)
        x = self.emb[ids.clamp(max=VOCAB - 1)].clone()
        for i, p in self.pictures.items():
            at = (ids == i).nonzero()[:, 0]
            if len(at):
                assert len(at) % p.n == 0, "a part of an image, and nobody says which"
                x[at] = p.rows.repeat(len(at) // p.n, 1).to(x.dtype)
        return x


def items_of(ids, pictures):
    """The request's image inputs: every image once, with the places it takes (the last one counts in, as in the runtime)."""
    items = []
    for p in pictures:
        at, places = 0, []
        while p.id in ids[at:]:
            a = ids.index(p.id, at)
            places.append((a, a + p.n - 1))
            at = a + p.n
        if places:
            items.append(types.SimpleNamespace(offsets=places, precomputed_embeddings=torch.cat([p.rows] * len(places))))
    return types.SimpleNamespace(mm_items=items)


def shows(x, *pictures):
    """``x`` (a toy server) knows the images' rows where it judges, and a request brings them where it is served."""
    x.emb = Rows(x.emb.emb if isinstance(x.emb, Rows) else x.emb, pictures)
    ask = x.ask

    def asked(ids, n, *a, admitted=None, **k):
        def then(y):
            y.req.multimodal_inputs = items_of(ids, pictures)
            if admitted is not None:
                admitted(y)

        return ask(ids, n, *a, admitted=then, **k)

    x.ask = asked
    return x


def routes(x, monkeypatch):
    """What every block's router picked, a tensor [tokens, k] a call, in the tokens' order."""
    got = {}
    for at in {id(t): t for t in (x.text,)}.values():
        route = at.route

        def seen(l, h, image=None, _route=route):
            ids, w = _route(l, h, image)
            got.setdefault(l, []).append(ids.sort(-1).values)
            return ids, w

        monkeypatch.setattr(at, "route", seen)
    return got


def sequence(x, ids, monkeypatch):
    """The picks of the sequence form that reads ``ids`` in one go, {block: [tokens, k]}."""
    with monkeypatch.context() as mp:
        got = routes(x, mp)
        x.text.rows(torch.tensor(ids), D.V41State.new(x.text.cfg), x.emb[ids])
    return {l: torch.cat(v) for l, v in got.items()}


def apart(got, want, ids):
    """(image tokens, text tokens) of which a block picked other experts than the sequence form, a share of all; a block reads the prompt's last tokens, some all of them."""
    image, off = torch.tensor(ids) >= VOCAB, {True: [0, 0], False: [0, 0]}
    for l, parts in got.items():
        picks = torch.cat(parts)[: len(ids)]
        other, kind = (picks != want[l][len(ids) - len(picks):]).any(-1), image[len(ids) - len(picks):]
        for k in (True, False):
            off[k][0], off[k][1] = off[k][0] + int(other[kind == k].sum()), off[k][1] + int((kind == k).sum())
    return tuple(a / max(1, n) for a, n in (off[True], off[False]))


# ---- the two rules -----------------------------------------------------------------------------------------------------------------------------
def test_an_image_token_is_routed_by_its_own_bias(chat):
    """inference/model.py, Gate.forward: scores + (bias_vl where image_mask, bias elsewhere) pick; what weighs the picked is the score without either."""
    x = chat()
    text, c = x.text, x.text.cfg
    ids = torch.tensor(text_of(9, 1) + [PAD + 5] * 8 + text_of(5, 2))
    h = torch.randn((len(ids), HID), generator=torch.Generator().manual_seed(4))
    image, changed = text.pictured(ids), 0
    assert image.tolist() == [False] * 9 + [True] * 8 + [False] * 5 and text.pictured(ids[:9]) is None
    for l in range(c.layers):
        p = f"layers.{l}.ffn.gate."
        got, w = text.route(l, h, image)
        for t in range(len(ids)):
            score = torch.nn.functional.softplus(h[t] @ text.get(p + "weight").T).sqrt()
            pick = (score + text.get(p + ("bias_vl" if ids[t] >= VOCAB else "bias"))).topk(c.top_k).indices
            assert pick.tolist() == got[t].tolist() and torch.allclose(w[t], score[pick] / score[pick].sum() * c.route_scale)
        changed += int((got != text.route(l, h)[0]).any(-1).sum())
        assert torch.equal(got[~image], text.route(l, h)[0][~image])
    assert changed > c.layers


@pytest.mark.parametrize("cuts", [(), (4,), (5,), (6, 9, 10, 11), (1, 2, 3, 12, 13, 14, 15, 16)])
def test_a_gram_ends_at_an_image(chat, cuts):
    """inference/engram.py, NgramHash.forward: the look-back stops at a token that is not text, what lies behind that is the pad id -- over the edges of the pieces, too."""
    x = chat()
    e = x.text.engram
    ids = [7, 8, 9, 10, PAD, PAD, PAD, PAD, 7, 8, 9, 10, PAD + 3, 7, PAD + 3, 11, 12, 13, 14, 15]
    normal = [e.map.tolist()[t] if t < VOCAB else None for t in ids]
    want = []
    for t in range(len(ids)):
        gram, dead = [], False
        for s in range(e.n):
            back = normal[t - s] if t >= s else e.pad
            dead = dead or back is None
            gram.append(e.pad if dead else back)
        rows = []
        for mult, primes, offs in zip(e.mult, e.primes, e.offs):
            block = []
            for n in range(2, e.n + 1):                       # (a gram of n words: the first n products, one xor the other)
                h = 0
                for word, m in zip(gram[:n], mult.tolist()):
                    h ^= word * m
                block.append(h)
            rows.append(block)
        want.append(rows)
    st, got = types.SimpleNamespace(ngram=None), []
    edges = [0, *cuts, len(ids)]
    for a, b in zip(edges, edges[1:]):
        got.append(e.hashes(torch.tensor(ids[a:b]), st))
        assert torch.equal(e.behind(ids, b), st.ngram)       # (what a conversation is taken up again with)
    got = torch.cat(got)
    for t in range(len(ids)):
        for i, (primes, offs) in enumerate(zip(e.primes, e.offs)):
            p, o = np.asarray(primes).reshape(e.n - 1, -1), np.asarray(offs).reshape(e.n - 1, -1)
            assert got[t, i].tolist() == [want[t][i][n] % int(p[n, k]) + int(o[n, k]) for n in range(e.n - 1) for k in range(p.shape[1])], (t, i)


def test_an_image_token_gets_no_engram_row(chat):
    """... and where the model asks for one its gate is shut: the streams stay as they are, to the bit."""
    x = chat()
    e, c = x.text.engram, x.text.cfg
    ids = torch.tensor(text_of(5, 3) + [PAD] * 6 + text_of(4, 4))
    h = torch.randn((len(ids), c.hc, HID), generator=torch.Generator().manual_seed(8))
    for i, l in enumerate(c.engram_layers):
        rows = e.ask(e.hashes(ids, types.SimpleNamespace(ngram=None)))[i]
        got = e.add(x.text, l, h.clone(), rows, x.text.pictured(ids))
        assert torch.equal(got[5:11], h[5:11]) and not torch.equal(got[:5], h[:5]) and torch.equal(e.add(x.text, l, h.clone(), rows)[:5], got[:5])


# ---- every way ---------------------------------------------------------------------------------------------------------------------------------
A, B, E = Picture(1, 26), Picture(2, 26), Picture(3, 41)
PROMPTS = {"one": lambda: text_of(37, 1) + A.tokens + text_of(60, 2), "first": lambda: A.tokens + text_of(70, 3), "last": lambda: text_of(90, 4) + E.tokens + text_of(2, 5),
           "two": lambda: text_of(20, 6) + A.tokens + text_of(1, 7) + E.tokens + text_of(45, 8), "again": lambda: text_of(12, 9) + A.tokens + text_of(30, 10) + B.tokens + text_of(3, 11) + A.tokens + text_of(24, 12)}


@pytest.mark.parametrize("name", sorted(PROMPTS))
@pytest.mark.parametrize("way", ["whole", "pieces", "wave", "wide", "wide, end below", "helped"])
def test_every_way_reads_it_as_the_sequence_form_does(chat, wide, monkeypatch, way, name):
    ids = PROMPTS[name]()
    x = shows(wide(48, way != "wide, end below") if way in ("wide", "wide, end below", "helped") else chat(), A, B, E)
    want, waves = sequence(x, ids, monkeypatch), [True]
    x.learn(ids, 9)
    help = helped(x, monkeypatch)[0] if way == "helped" else None
    if way == "wave":                                          # (the prompt's own pass: ranges of it one after the other a block; the sequence form it is held against reads in one go)
        monkeypatch.setattr(x.text, "wave", lambda n: types.SimpleNamespace(bounds=[0, n // 3 // 2 * 2, 2 * n // 3 // 2 * 2, n], run=lambda *fs: [f() for f in fs]) if waves and waves.pop() else None)
    try:
        with monkeypatch.context() as mp:
            got = routes(x, mp)
            cached, said = x.ask(ids, 9, pieces={"whole": (), "wave": ()}.get(way, (33, 18, 7)))      # (every row, window and token of it is held against the sequence form)
        assert cached == 0 and len(said) == 9 and (way != "wave" or not waves)
        if "wide" in way or way == "helped":
            assert x.middle.count["pieces"] and not x.middle.count["given up"] and not x.middle.off
        if way == "helped":
            assert help.total["blocks"] > 0 and not help.off
        image, text = apart({l: v for l, v in got.items() if l < max(x.text.cfg.kv_sources)}, want, ids)
        assert image < 0.05 and text < 0.05, (image, text)
    finally:
        if help is not None:
            help.close()


@pytest.mark.parametrize("way", ["pieces", "wide"])
def test_the_comparison_sees_a_way_that_forgets_the_bias(chat, wide, monkeypatch, way):
    ids = PROMPTS["two"]()
    x = shows(wide(48) if way == "wide" else chat(), A, B, E)
    want = sequence(x, ids, monkeypatch)
    x.learn(ids, 3)
    with monkeypatch.context() as mp:
        mp.setattr(x.text, "bias", lambda l, image: x.text.get(f"layers.{l}.ffn.gate.bias"))
        got = routes(x, mp)
        x.ask(ids, 3, pieces=(33, 18), judged=False)
    assert apart({l: v for l, v in got.items() if l < max(x.text.cfg.kv_sources)}, want, ids)[0] > 0.2


# ---- a conversation ----------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("is_wide", [False, True])
def test_a_conversation_goes_on_behind_an_image(chat, wide, is_wide):
    """The image stands in the prefix, only the new text is read; what follows it at once looks back into it."""
    x = shows(wide(48) if is_wide else chat(), A, B, E)
    ids = text_of(31, 1) + E.tokens + text_of(2, 2)
    x.learn(ids, 6)
    cached, said = x.ask(ids, 6)
    assert cached == 0
    for turn, more in enumerate((text_of(5, 3), text_of(4, 4) + A.tokens + text_of(3, 5), text_of(90, 6))):
        before, ids = len(ids) + len(said) - 1, ids + said + more
        x.learn(ids, 6)
        x.passes.clear()
        cached, said = x.ask(ids, 6, pieces=(1, 2) if turn == 0 else ())
        assert cached == before // 2 * 2 and x.passes[0][0] == cached, (turn, cached, before)


def test_another_image_of_the_same_size_is_another_prefix(chat):
    """The same words, the same number of tokens, another image: nothing from its first token on is taken from the first conversation; the first image again finds all of it."""
    x = shows(chat(), A, B)
    first, second = (text_of(40, 1) + p.tokens + text_of(20, 2) for p in (A, B))
    end = 40 + A.n
    for ids, least, most in ((first, 0, 0), (second, 0, 40), (first, end, len(first)), (second, end, len(second))):
        x.learn(ids, 7)
        cached, _said = x.ask(ids, 7)                                                         # (every row, window and token is held against the sequence form that read this very image)
        assert least <= cached <= most, (cached, least, most)
    x.emb.pictures[A.id] = B                                                                  # (... which sees it when another image's rows stand under the first one's number)
    with pytest.raises(AssertionError):
        x.ask(first, 7)


# ---- the rows come with the request --------------------------------------------------------------------------------------------------------------
def test_an_image_without_its_rows_is_an_error(chat):
    """No prompt goes on with zeros, or with another word's rows, in an image's place."""
    x = shows(chat(), A)
    ids = text_of(10, 1) + A.tokens + text_of(10, 2)

    def lost(y):
        y.req.multimodal_inputs.mm_items[0].precomputed_embeddings = None

    def none(y):
        y.req.multimodal_inputs = None

    def short(y):
        i = y.req.multimodal_inputs.mm_items[0]
        i.precomputed_embeddings = i.precomputed_embeddings[:-1]

    for admitted, what in ((lost, "without its rows"), (none, "rows for 0 of them"), (short, "without its rows")):
        with pytest.raises(RuntimeError, match=what):
            x.ask(ids, 2, judged=False, admitted=admitted)
        x.give_up(x.req)


def test_the_rows_of_a_piece_are_cut_out_of_the_image_s(chat):
    x = shows(chat(), A, E)
    ids = text_of(10, 1) + A.tokens + text_of(3, 2) + E.tokens + A.tokens + text_of(5, 3)
    req, whole = types.SimpleNamespace(multimodal_inputs=items_of(ids, (A, E))), x.emb[ids]
    for a, b in ((0, len(ids)), (0, 11), (12, 20), (30, 60), (35, 90), (10, 36), (len(ids) - 6, len(ids)), (len(ids) - 5, len(ids))):
        own = torch.tensor(ids[a:b])
        assert torch.equal(x.s._token_rows(own, own, a, req), whole[a:b]), (a, b)


# ---- all cards ---------------------------------------------------------------------------------------------------------------------------------
class TestAllCards:
    @pytest.fixture(scope="class")
    def toy(_cls):
        """The model of the pipeline's own test."""
        was, AH.small = AH.small, lambda kw: small({**SHAPE, **kw})
        try:
            return AH.make_toy((1, 8))
        finally:
            AH.small = was

    def test_an_image_still_to_be_read_goes_the_other_way(self, piped, caplog):
        x = shows(piped(), A, E)
        ids = text_of(180, 1) + E.tokens + text_of(83, 2)
        x.learn(ids, 6)
        with caplog.at_level("INFO"):
            cached, said = x.ask(ids, 6, pieces=(60, 50, 40))
        assert cached == 0 and x.lead.count["prompts"] == 0 and not x.lead.off and x.middle.count["pieces"] > 0 and "an image lies among" in caplog.text

    def through(self, piped, monkeypatch, *talk):
        """The prompts of ``talk`` one after the other, each behind all before it and the answers, through all cards and through the same pieces on the host's card alone (as ``test_deepseek_v41_lead_1228`` holds them against
        each other). -> [(the two servers', (cached, said), tokens in front of every wide piece of the host's, what stood behind every piece of the line)] of the last prompt, and that prompt."""
        out = []
        for cut in (CUT, "0:11"):
            monkeypatch.setenv(TOOLS.ENV_CUT, cut)
            x, ids = shows(piped(width=152), A, E), []
            for k, part in enumerate(talk):
                ids = ids + part
                x.learn(ids, 5)
                x.stood, before = {}, len(x.theirs)
                cached, said = x.ask(ids, 5, pieces=(60, 50, 40) if k == len(talk) - 1 else (), judged=False)
                if k < len(talk) - 1:
                    ids = ids + said
            assert not x.lead.off and not x.lead.count["given up"] and not x.middle.count["given up"]
            out.append((x, (cached, said), [(at, n) for at, n, is_wide in x.theirs[before:] if is_wide], x.stood))
        (x, got, _w, stood), (one, want, _v, alone) = out
        assert got == want and sorted(stood) == sorted(alone) and stood
        for pos in stood:
            same(stood[pos], alone[pos])
        return out[0], ids

    def grams(self, x, ids, monkeypatch, at):
        """What the line has asked the Engram tables for, from its first token ``at`` on, is what the whole text's n-grams ask for."""
        e = x.text.engram
        st = types.SimpleNamespace(ngram=e.behind(ids, at))
        return torch.equal(e.hashes(torch.tensor(ids[at:]), st), e.hashes(torch.tensor(ids), types.SimpleNamespace(ngram=None))[at:])

    def test_behind_its_image_a_prompt_goes_through_all_cards(self, piped, monkeypatch):
        """An image at the beginning of a long text: the host's card reads it in a wide piece, the rest takes the fast way with the next pass."""
        (x, (cached, _said), wides, stood), ids = self.through(piped, monkeypatch, E.tokens + text_of(265, 4))
        assert cached == 0 and x.lead.count["prompts"] == 1 and len(wides) >= 1 and wides[0][0] == 0
        assert x.lead.count["tokens"] == len(ids) - sum(wides[-1]) and sum(wides[-1]) >= E.n and max(stood) == len(ids)
        assert self.grams(x, ids, monkeypatch, sum(wides[-1]))

    def test_the_last_token_of_an_image_is_one_too(self, piped, monkeypatch):
        """A prompt that ends with an image: the next one takes the conversation up in front of the image's last token, which begins a group. A piece of the host's card reads that one."""
        (x, (cached, _said), wides, _stood), ids = self.through(piped, monkeypatch, text_of(60, 1) + E.tokens, text_of(200, 3))
        last = 60 + E.n - 1
        assert ids[last] == E.id and ids[last + 1] != E.id
        if cached <= last:
            assert wides and wides[0][0] == cached
        assert x.lead.count["prompts"] == 1 and self.grams(x, ids, monkeypatch, last + 1)

    def test_known_images_do_not_keep_a_prompt_from_it(self, piped, monkeypatch):
        """The image stands in the prefix: the prompt goes through all cards from its first new token on."""
        (x, (cached, _said), wides, stood), ids = self.through(piped, monkeypatch, text_of(60, 1) + A.tokens + text_of(2, 2), text_of(206, 3))
        assert cached == 92 and not wides and x.lead.count == {"prompts": 1, "tokens": len(ids) - 92, "given up": 0} and self.grams(x, ids, monkeypatch, 92)

    def test_a_look_back_into_the_image_ends_there_in_the_line_too(self, piped, monkeypatch):
        """The first tokens of the line stand right behind an image: their n-grams reach into it. What the home stage asks for them is held against the whole text's."""
        x, asked = shows(piped(width=152), E), []
        ids = E.tokens + text_of(265, 4)
        e, home = x.text.engram, ST.Home(x.text)
        for at in (E.n, E.n + 1, E.n + 2, E.n + 3):
            home.state = D.V41State.new(x.text.cfg)
            home.state.pos, home.state.ngram = at, e.behind(ids, at)
            home.cut, home.wide = x.lead.order(0, 304).plan.cut, True
            with monkeypatch.context() as mp:
                mp.setattr(e, "ask_all", lambda parts, ahead=None: (asked.append(parts[0]), [[None] * 2])[1])
                home.feed(types.SimpleNamespace(first=at, n=20, piece=0), torch.tensor(ids[at: at + 20]), lambda: x.emb[ids[at: at + 20]])
            assert torch.equal(asked[-1], e.hashes(torch.tensor(ids), types.SimpleNamespace(ngram=None))[at: at + 20]), at

    def test_the_pass_in_front_of_it_is_asked_with_its_own_tokens(self, piped):
        """``DeepseekV41ForCausalLM.pass_ready``: whether the exchange between the cards has to come to rest is found before the middle knows the prompt -- it may still hold the one before."""
        x = shows(piped(), A, E)
        ids = text_of(100, 1) + E.tokens + text_of(3, 2)
        x.learn(ids, 3)
        x.ask(ids, 3)
        x.s.middle.tokens = np.array(ids * 3)                                                   # (whatever stands there)
        seen, text = text_of(40, 1) + E.tokens + text_of(219, 3), text_of(300, 4)
        for tokens, at, goes in ((seen, 0, False), (seen, 80, False), (seen, 82, True), (text, 0, True), (seen, 0, False)):
            req = types.SimpleNamespace(extend_range=types.SimpleNamespace(start=at, end=at + 20), origin_input_ids=tokens, multimodal_inputs=items_of(tokens, (E,)) if tokens is seen else None)
            x.s.pass_ready([req])
            assert x.lead.awaits(at, len(tokens)) == goes, (at, goes)

    def test_who_reads_text_alone_says_so(self, piped):
        x = shows(piped(), A)
        home = ST.Home(x.text)
        home.state = D.V41State.new(x.text.cfg)
        with pytest.raises(ValueError, match="the pipeline reads text"):
            home.feed(types.SimpleNamespace(first=0, n=6, piece=0), torch.tensor(text_of(3, 1) + A.tokens[:3]), lambda: None)


def test_a_stage_s_router_takes_no_image():
    """A partner card has the text's bias alone: asked for an image's experts it says so instead of naming others."""
    text = types.SimpleNamespace(cfg=types.SimpleNamespace(experts=6), get=None, device=torch.device("cuda"))
    K.equip(text, types.SimpleNamespace(lin=None, unpacked=None, product=None, ext=object()))
    with pytest.raises(RuntimeError, match="the experts of an image"):
        text.route(0, torch.zeros((2, 8)), torch.tensor([True, False]))
