"""DeepSeek-V4.1's rounds with several conversations in the static buffers: one recording serves each of them, for a token's own conversation is one of the round's words. A conversation in any place computes what it computes
where there is but one, two in one round what each computes alone, and the places of the others are not touched: they read as 0xFF, as addresses without memory do (formhp_talks)."""
import os

import pytest
import torch

if not torch.cuda.is_available():
    os.environ["TRITON_INTERPRET"] = "1"

import test_deepseek_v41_ahead_1227 as AH
from test_deepseek_v41_ahead_1227 import toy  # noqa: F401
from test_deepseek_v41_index_1227 import _case, _close
from test_deepseek_v41_round_attn_1228 import rule
from test_deepseek_v41_step_1227 import DEV, HID, VOCAB, first_of_equals, model, torch_forms  # noqa: F401

from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_index as I
from flliper.srt.models import deepseek_v41_kernels as K
from flliper.srt.models.deepseek_v41_dspark import Drafter
from flliper.srt.models.deepseek_v41_step import Fixed, Places

TALKS, CTX, WIDE = 4, 256, 6


class Room:
    """The buffers of :data:`TALKS` conversations as formhp_talks lays them out: each one's in one piece, a step of whole pages from one to the next, 0xFF where nobody is."""

    def __init__(self, mine, open_):
        self.at, n = {}, 0
        for name, t in sorted(mine.items(), key=lambda kv: -kv[1].element_size()):
            self.at[name], n = (n, t), n + t.numel() * t.element_size()
        self.step = -(-n // 4096) * 4096
        assert any(4096 % (t.shape[-1] * t.element_size()) for _at, t in self.at.values())
        while not any(self.step % (t.shape[-1] * t.element_size()) for _at, t in self.at.values()):        # (a conversation begins between two rows of the first one's tables: no row number leads there)
            self.step += 4096
        self.bytes = torch.full((TALKS * self.step,), 255, dtype=torch.uint8, device=DEV)
        for k in open_:
            self.bytes[k * self.step: (k + 1) * self.step] = 0

    def all(self, name):
        at, t = self.at[name]
        size, width = t.element_size(), int(t.shape[-1])
        return self.bytes[at:].view(torch.uint8)[: (self.bytes.numel() - at) // size * size].view(t.dtype).as_strided((TALKS, t.numel() // width, width), (self.step // size, width, 1))

    def untouched(self, *but):
        return all(bool((self.bytes[k * self.step: (k + 1) * self.step] == 255).all()) for k in range(TALKS) if k not in but)


def several(t, *open_, **kw):
    fx = Fixed(t, CTX, **{"wide": WIDE, **kw})
    room = Room(fx._mine(), open_)
    fx.share(TALKS, room.all)
    return fx, room


def begins(t, embed, fx, ids, n, talk=0):
    fx.turn_to(talk)
    st = fx.state()
    t.rows(ids[:n], st, embed[ids[:n]])
    return st


def same(a, b):
    """Bit for bit. On a card the products of several conversations are other launches than those of one: a value on the edge of two steps goes either way, in some of the bytes."""
    if DEV == "cpu":
        return torch.equal(a, b)
    return float((a != b).double().mean()) < 0.05 if a.dtype == torch.uint8 else bool(b.isfinite().all()) and float((a - b).norm() / a.norm()) < 2e-2


def text(seed, n=150):
    return torch.randint(0, VOCAB, (n,), generator=torch.Generator().manual_seed(seed)).to(DEV)


@pytest.mark.skipif(DEV != "cpu", reason="bit for bit: on a card test_any_place_computes_what_the_only_one_does")
@pytest.mark.parametrize("talk,named", [(0, True), (0, False), (2, True), (3, True), (3, False)])
def test_a_conversation_elsewhere_is_the_only_one(talk, named):
    """``named``: whose the tokens are is one of the round's words; else it is recorded that they are all of this one (a conversation alone in the first place)."""
    t, embed = model()
    ids, at = text(2), 33
    one, (fx, room) = Fixed(t, CTX, wide=WIDE), several(t, talk)
    a, b = begins(t, embed, one, ids, at), begins(t, embed, fx, ids, at, talk)
    for n, stand in ((1, 1), (6, 4), (3, 3), (6, 6), (2, 1), (6, 2), (4, 4)):
        got = []
        for f, st in ((one, a), (fx, b)):
            f.feed(st, ids[at: at + n].cpu())
            got.append(f.step(embed[ids[at: at + n]], torch.arange(at, at + n, device=DEV), 128, talk if f is fx and not named else None))
            f.stood(st, stand)
        assert same(*got), at
        at += stand
    assert all(same(x.view(torch.uint8), fx._mine()[name].view(torch.uint8)) for name, x in one._mine().items()) and room.untouched(talk)
    fx.turn_to((talk + 1) % TALKS)                                      # (what stands in its buffers stays there while the host is about another one)
    assert fx.owner is None and fx.low(talk) == one.low()
    fx.turn_to(talk)
    assert fx.owner is b
    one.leave(), fx.leave()
    assert all(same(x, y) for x, y in zip(a.window, b.window))


#: errors of a place, one at a time: what the measure below has to see
WRONG = ("a row of the wrong place", "the windows of another conversation", "every place one further")


def test_any_place_computes_what_the_only_one_does():
    """ABSTAND: how far the numbers of the same tokens are apart, in the logits and in each kind of table; "one" is the only conversation of its buffers. The measure: the same rounds once more, and where a card makes the
    same numbers twice, the same tokens in rounds of other sizes, which a server of one conversation mixes all the time (other launches, whose last bits differ; the small model's coarse rows make a whole other row of one of
    them now and then). The first place, recorded so, and the third one by the round's words are no further off, in none of them, and name another token no more often. Each of three errors is seen, at twice the measure or
    more in one of them at the least: one token's raw rows out of another place, its windows and open groups those of another conversation, its positions one too far."""
    t, embed = model()
    head = torch.randn((VOCAB, HID), generator=torch.Generator().manual_seed(77)).to(DEV)
    ways = ("again", "sizes", "first", "third", *WRONG)
    far, other, count = {way: {} for way in ways}, dict.fromkeys(ways, 0), 0

    def run(ids, start, way):
        """-> the rows of the tokens that stand, and the tables behind them."""
        talk, at, out, room = {"first": 0, "third": 2, **dict.fromkeys(WRONG, 2)}.get(way, 0), start, [], None
        if way in ("one", "again", "sizes"):
            f = Fixed(t, CTX, wide=WIDE)
        else:
            f, room = several(t, 0, 2)
        if way in ("third", *WRONG):                                          # (somebody else is in the first place, as far as this one)
            f.enter(begins(t, embed, f, text(900 + start), start, 0))
        st = begins(t, embed, f, ids, start, talk)
        for r, (n, stand) in enumerate(((1, 1), (6, 4), (3, 3), (6, 6), (2, 1), (6, 2), (4, 4), (6, 5))):
            for a, k, keep in [(at + i, 1, 1) for i in range(stand)] if way == "sizes" else [(at, n, stand)]:
                f.feed(st, ids[a: a + k].cpu())
                if r == 0 and way in WRONG[:2]:
                    mine, his = f._each[2], f._each[0]
                    for name in mine:
                        if name == "window":
                            rows = [(a - 1) % mine[name].shape[1]] if way == WRONG[0] else slice(None)
                            mine[name][:, rows] = his[name][:, rows]
                        elif name[0] == "open" and way == WRONG[1]:
                            mine[name].copy_(his[name])
                pos = torch.arange(a, a + k, device=DEV) + (way == WRONG[2])
                out.append(f.step(embed[ids[a: a + k]], pos, 128, 0 if way == "first" else None)[:keep].clone())
                f.stood(st, keep)
            at += stand
        assert room is None or room.untouched(0, 2)
        near = torch.arange(at - 20, at, device=DEV)
        return torch.cat(out), {name if name == "window" else name[0] + str(name[1]): x[:, near % x.shape[1]].clone() if name == "window" else x[: at // 2].clone()
                                for name, x in f._mine().items() if name == "window" or name[0] in ("rows", "keys")}

    for seed in range(6):
        ids, start = text(40 + seed), 25 + 11 * seed
        a, ta = run(ids, start, "one")
        la, count = a @ head.T, count + len(a)
        for way in ways:
            b, tb = run(ids, start, way)
            assert bool(b.isfinite().all())
            lb, got = b @ head.T, far[way]
            other[way] += int((la.argmax(-1) != lb.argmax(-1)).sum())
            got["logits"] = max(got.get("logits", 0.0), float(((la - lb).norm(dim=-1) / la.norm(dim=-1)).max()))
            for name, x in ta.items():
                y, kind = tb[name], name.rstrip("0123456789")
                d = float((x - y).norm() / x.norm()) if name == "window" else float((x.contiguous().view(torch.uint8) != y.contiguous().view(torch.uint8)).double().mean())
                got[kind] = max(got.get(kind, 0.0), d)
    measure = "again" if any(far["again"].values()) or other["again"] else "sizes"
    limit, most = far[measure], other[measure]
    for way in ways:
        print(f"ABSTAND {way}{' (der Massstab)' if way == measure else ''}: " + ", ".join(f"{k} {d:.2e}" for k, d in sorted(far[way].items())) + f", anderes Token {other[way]} von {count}", flush=True)
    for way in ("first", "third"):
        assert all(d <= limit[k] for k, d in far[way].items()) and other[way] <= most, f"{way}: further off than {measure}"
    for way in WRONG:
        assert any(d > 2 * limit[k] for k, d in far[way].items()) or other[way] > 2 * most, f"{way}: the measure ({measure}) does not see it"


@pytest.mark.parametrize("of", [[1, 1, 3], 1])
def test_the_two_launches_are_told_where_a_conversation_begins(monkeypatch, of):
    """A block's attention with the round's own kernels (deepseek_v41_round_attn; their rule stands for them, the small model's shapes are not theirs) is the one with the torch forms, for tokens of two conversations, and for a round
    that is recorded for one of them: that one is handed its own rows, and nothing says where they begin."""
    t, _ = model()
    monkeypatch.setattr(K, "rms16", lambda x, w, eps: D.rms(x, w, eps))
    from_ = lambda x, off: x.view(torch.uint8).as_strided((len(x), x.shape[1] * x.element_size()), (x.shape[1] * x.element_size(), 1), x.storage_offset() * x.element_size() + int(off)).contiguous()  # noqa: E731

    def two(q, turn, ring, at, sink, scale, window, groups, table=None, pick=None, seen=None, ring_from=None, table_from=None):
        assert (ring_from is None) == isinstance(of, int) and (table is None or (table_from is None) == isinstance(of, int))
        if ring_from is None:
            ring_from = table_from = [0] * len(q)
        out = []
        for i in range(len(q)):
            own = () if pick is None else (from_(table, table_from[i]), pick[i: i + 1], seen[i: i + 1])
            out.append(rule(q[i: i + 1], tuple(v[i: i + 1] for v in turn), from_(ring, ring_from[i]).view(torch.float32), at[i: i + 1], sink, scale, window, groups, *own, rope_dim=t.cfg.rope_dim)[1].float())
        return torch.cat(out, 1)

    def row(raw, weight, eps, cs, ring, at, ring_from=None):                           # (deepseek_v41_round_row: a token's raw row straight into its own conversation's ring)
        new = D.quant_e4m3(t.rope[False].turn(D.rms(raw.float(), weight, eps), cs))
        for i in range(len(new)):
            from_(ring, 0 if ring_from is None else ring_from[i]).view(torch.float32)[int(at[i]) % len(ring)] = new[i]

    g, talk = torch.Generator().manual_seed(4), of if isinstance(of, int) else torch.tensor(of, device=DEV)
    (a, _), (b, room) = several(t, 1, 3), several(t, 1, 3)
    b.joined, b.ring_row = two, row
    for start in (0, 2, 40, 42):
        pos = torch.tensor([start, start + 1, start + 2 if isinstance(of, int) else 3 * start + 1], device=DEV)
        sa, sb = ({"places": Places(pos, int(a.window.shape[1]), talk)} for _ in range(2))
        for l in range(t.cfg.layers):
            x = torch.randn((3, t.cfg.hidden), generator=g).to(DEV)
            monkeypatch.setattr(D, "small", lambda x: False)
            want = a.attention(l, x, x, pos, 128, sa)
            monkeypatch.setattr(D, "small", lambda x: True)
            got = b.attention(l, x, x, pos, 128, sb)
            assert float((got - want).norm() / want.norm()) < 2e-2, (start, l)
    assert room.untouched(1, 3) and all(same(a._all["window"][k], b._all["window"][k]) for k in (1, 3))


def test_two_conversations_in_one_round():
    """At different places of their texts, and one of them with more tokens than the other: each token gets what it gets in a round of its conversation alone."""
    t, embed = model()
    words, at, alone = {1: text(3), 3: text(4)}, {1: 21, 3: 90}, {}
    fx, room = several(t, 1, 3)
    kept = {}
    for k, ids in words.items():
        alone[k] = Fixed(t, CTX, wide=WIDE)
        st = begins(t, embed, alone[k], ids, at[k])
        alone[k].enter(st)
        kept[k] = begins(t, embed, fx, ids, at[k], k)
        fx.enter(kept[k])
    for counts in ({1: 2, 3: 1}, {1: 1, 3: 5}, {1: 4, 3: 4}, {1: 3, 3: 0}, {1: 1, 3: 1}, {1: 6, 3: 2}):
        rows = [(k, at[k] + i) for k in (1, 3) for i in range(counts[k])]
        x = torch.stack([embed[words[k][p]] for k, p in rows])
        got = fx.step(x, torch.tensor([p for _k, p in rows], device=DEV), 128, torch.tensor([k for k, _p in rows], device=DEV))
        want = [alone[k].step(embed[words[k][at[k]: at[k] + n]], torch.arange(at[k], at[k] + n, device=DEV), 128) for k, n in counts.items() if n]
        want = torch.cat(want)
        assert float((got - want).abs().max()) < 2e-4 * float(got.abs().max()) if DEV == "cpu" else same(want, got), counts
        at = {k: at[k] + n for k, n in counts.items()}
    assert room.untouched(1, 3)


@pytest.mark.skipif(DEV != "cpu", reason="the card is played")
@pytest.mark.parametrize("right,hot", [(0.9, False), (0.6, True)])
def test_a_whole_answer_in_the_third_place(toy, right, hot, monkeypatch):
    """The recorded round, the words it is given and the rounds launched ahead of the scheduler: said is what the sequence form says."""
    rooms = []

    def third(t, ctx, **kw):
        fx, room = several(t, 2, **kw) if ctx == CTX else pytest.fail("another context")
        fx.turn_to(2), rooms.append(room)
        return fx

    monkeypatch.setattr(AH, "Fixed", third), monkeypatch.setattr(AH, "CTX", CTX)
    x, ids = AH.Served(toy, 3, right, hot), AH.text_of(37, 3)
    x.answer(ids, 60)
    st, token = x.prompt(ids)
    judge = AH.Judge(x, ids + [token])
    x.ahead.begin(st, x)
    for i in range(59):
        token = x.ahead.token(37 + i, token)
        judge.says(token)
        x.card.idle()
    x.ahead.land()
    assert x.s.round_talk.tolist() == [2] * WIDE and x.s.stats["tokens"] / x.s.stats["rounds"] > 1.2 and rooms[0].untouched(2)


def test_the_drafter_in_any_place(toy):
    text_, emb, _w = toy
    set_ = dict(dspark_block_size=5, num_nextn_predict_layers=2, dspark_num_experts_per_tok=2, dspark_target_layer_ids=[5, 6, 7], dspark_noise_token_id=1)
    ex = torch.randn((text_.cfg.experts, HID, HID), generator=torch.Generator().manual_seed(8)).to(DEV) / HID ** 0.5
    routed = lambda i, x, ids, p: torch.einsum("tkh,tk->th", torch.einsum("th,tkho->tko", x.float(), ex[ids]), p)  # noqa: E731
    one, many = (Drafter(text_, set_, routed, lambda ids: emb[ids], WIDE) for _ in range(2))
    S_, R, d = one.window.shape
    everybody = torch.full((TALKS, S_ * R + 3, d), float("nan"), device=DEV)
    many.share(TALKS, everybody[:, : S_ * R])
    rows = torch.randn((150, 3 * HID), generator=torch.Generator().manual_seed(9)).to(DEV)
    many.turn_to(3)
    many.window.zero_()
    for at in range(0, 140, 7):
        pos, talk = torch.arange(at, at + 7, device=DEV), torch.full((7,), 3, device=DEV)
        one.read(rows[at: at + 7], pos)
        many.read(rows[at: at + 7], pos, *([talk] if at % 2 else []))                # (named by the round's words, or the one that is on)
        ask = torch.tensor([at % VOCAB], device=DEV), torch.tensor([at + 7], device=DEV)
        for a, b in zip(one.propose(*ask), many.propose(*ask, *([talk[:1]] if at % 2 else []))):
            assert same(a, b) if a.is_floating_point() else torch.equal(a, b), at
    assert same(one.window, many.window) and bool(everybody[:3].isnan().all())


def test_the_buffers_have_to_fit(monkeypatch):
    t, _ = model()
    fx = Fixed(t, CTX, wide=WIDE)
    room = Room(fx._mine(), range(TALKS))
    with pytest.raises(ValueError, match="is .* of one"):
        fx.share(TALKS, lambda name: room.all(name)[:, :-1] if name != "window" else room.all(name))
    monkeypatch.setenv(I.ENV, "0")
    with pytest.raises(ValueError, match="search their keys"):
        Fixed(t, CTX, wide=WIDE).share(TALKS, room.all)


# ---- the search's launches
#: bytes from one conversation's place to the next one's at 1 048 576 tokens: a fifth one begins behind 4 GiB
APART = 1040 << 20


def nothing(n):
    """uint8 [n] whose pages are there once somebody writes to them (zeros)."""
    import mmap

    if DEV != "cpu":
        pytest.skip("so much memory stands on no card")
    return torch.frombuffer(mmap.mmap(-1, n, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | 0x4000), dtype=torch.uint8)      # (MAP_NORESERVE)


@pytest.mark.parametrize("T,H,D_,n,talks,far", [(3, 2, 32, 300, 4, 0), (6, 4, 32, 129, 4, 0), (2, 32, 128, 140, 4, 0), (3, 2, 32, 300, 5, 0), (6, 4, 32, 129, 6, 0), (3, 2, 32, 300, 7, 0), (6, 4, 32, 129, 8, 0),
                                                (2, 32, 128, 140, 8, 0), (6, 4, 32, 129, 8, APART), (2, 32, 128, 140, 8, APART)])
def test_every_row_of_a_token_s_own_conversation(T, H, D_, n, talks, far):
    q, w, _keys, seen = _case(T, H, D_, n)
    seen[0], seen[-1] = 0, n
    step = (far or n * D_) + 48                                            # (keys begin at a multiple of 16 bytes, between two rows)
    raw = nothing(talks * step) if far else torch.full((talks * step,), 255, dtype=torch.uint8, device=DEV)
    keys = raw.view(D.KEY_DTYPE).as_strided((talks, n, D_), (step, D_, 1))
    keys.view(torch.uint8).fill_(255)
    some = [k for k in range(talks) if k not in (0, 2)][::-1]              # (two tokens of one stand side by side and apart, and the last place is one of them)
    talk = torch.tensor([some[i % len(some)] for i in (0, 1, 2, 3, 3, 0)][:T], device=DEV)
    each = {k: _case(T, H, D_, n, 5 + k)[2] for k in some}
    for k, v in each.items():
        keys[k].view(torch.uint8).copy_(v.view(torch.uint8))
    got = I.scored(q, w, keys, seen, talk=talk)                            # (conversations 0 and 2 are no numbers)
    want = torch.stack([I.scored_torch(q[i: i + 1].clone(), w[i: i + 1], each[int(k)], seen[i: i + 1])[0] for i, k in enumerate(talk)])
    _close(got, want, w)
    C, size = 9, 8
    g = torch.Generator().manual_seed(2)
    blocks = torch.stack([torch.randperm(-(-n // size), generator=g)[:C].sort().values for _ in range(T)]).to(torch.int32).to(DEV)
    want = torch.stack([I.scored_among_torch(q[i: i + 1].clone(), w[i: i + 1], each[int(k)], seen[i: i + 1], blocks[i: i + 1], size)[0] for i, k in enumerate(talk)])
    _close(I.scored_among(q, w, keys, seen, blocks, size, talk=talk), want, w)
    for k in {0, 2} | set(some) - set(talk.tolist()):
        keys[k].view(torch.uint8).zero_()                                  # (the torch forms read all of them)
    _close(I.scored_torch(q.clone(), w, keys, seen, talk=talk), I.scored(q, w, keys, seen, talk=talk), w)
    many = -(-24 // T)                                                     # (a round of more tokens than a launch holds)
    _close(I.scored(q.repeat(many, 1, 1), w.repeat(many, 1), keys, seen.repeat(many), talk=talk.repeat(many)), I.scored(q, w, keys, seen, talk=talk).repeat(many, 1), w.repeat(many, 1))


@pytest.mark.skipif(DEV == "cpu", reason="a recording needs a card")
def test_one_recording_serves_every_place(monkeypatch):
    """ZEIT: a round of six tokens through the checkpoint's order of blocks, recorded where there is one conversation and where there may be four: what the look for a token's own costs. And the one recording, given
    another place in the round's words, computes that conversation."""
    kw = dict(layers=40, ratios=(0, 0) + (2,) * 18 + (1,) * 20, kv_sources=(2, 8, 14, 20), index_sources=(2, 8, 14, 20, 24, 28, 32, 36), candidate_layer=20)
    t, embed = model(**kw)
    ids, at, T, ms = text(2), 60, 6, {}
    one, (fx, room) = Fixed(t, CTX, wide=WIDE), several(t, 0, 2)
    stands = {("one", 0): begins(t, embed, one, ids, at)}
    one.enter(stands["one", 0])
    for k in (0, 2):
        stands["four", k] = begins(t, embed, fx, ids if k == 0 else text(9), at, k)
        fx.enter(stands["four", k])
    pos, talk, x = torch.arange(at, at + T, device=DEV), torch.zeros(T, dtype=torch.int64, device=DEV), embed[ids[at: at + T]].clone()
    out = {}
    for name, f in (("one", one), ("four", fx)):
        for _ in range(3):
            f.step(x, pos, CTX, talk)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y = f.step(x, pos, CTX, talk)
        took = []
        for _ in range(60):
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record(), g.replay(), b.record()
            torch.cuda.synchronize()
            took.append(a.elapsed_time(b))
        ms[name], out[name] = sorted(took)[len(took) // 2], (g, y)
    print(f"ZEIT Runde, {T} Token, 40 Bloecke: ein Gespraech {ms['one']:.3f} ms, bis zu vier {ms['four']:.3f} ms, Unterschied {1e3 * (ms['four'] - ms['one']):.0f} us", flush=True)
    assert same(out["one"][1], out["four"][1])
    g, y = out["four"]
    talk.fill_(2), x.copy_(embed[text(9)[at: at + T]])
    g.replay(), torch.cuda.synchronize()
    alone = Fixed(t, CTX, wide=WIDE)
    alone.enter(begins(t, embed, alone, text(9), at))
    assert same(alone.step(x, pos, CTX), y) and room.untouched(0, 2)
