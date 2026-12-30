"""The fixed decode step of DeepSeek-V4.1 against the sequence form, on a small random model on the CPU: prompt pieces, then token for token, across
the ring's edge, open groups and the rungs of the context."""
import dataclasses

import pytest
import torch

from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_kernels as K
from flliper.srt.models.deepseek_v41_step import Fixed

HID, HEADS, HD, GROUPS, VOCAB = 64, 4, 32, 2, 50
#: on a card the fixed step runs its fused kernels, on the CPU the torch forms
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def small(cfg_kw):
    names = {f.name for f in dataclasses.fields(D.V41Config)}
    kw = dict(layers=8, hidden=HID, inter=32, heads=HEADS, head_dim=HD, groups=GROUPS, experts=6, top_k=2, limit=10.0, window=16, eps=1e-6, hc=4, hc_iters=5,
              hc_eps=1e-6, ratios=(0, 2, 2, 2, 1, 1, 1, 1), kv_sources=(1, 3, 4), index_sources=(1, 3, 4, 6), index_heads=2, index_dim=32, index_topk=12,
              candidate_layer=4, candidate_blocks=6, candidate_size=4, rope_theta=10000.0, compress_theta=10000.0, rope_dim=16, vocab=VOCAB, route_scale=1.0,
              max_positions=4096, engram_layers=(), engram={},
              yarn={"original_max_position_embeddings": 1024, "beta_fast": 32, "beta_slow": 1, "factor": 4.0})
    kw.update(cfg_kw)
    lack = names - set(kw)
    assert not lack, f"fields of V41Config this test does not set: {sorted(lack)}"
    return D.V41Config(**{k: v for k, v in kw.items() if k in names})


@pytest.fixture(autouse=True)
def first_of_equals(monkeypatch):
    """Rows of one score (the heads' relu makes many exact zeros) are interchangeable for ``topk``; here both forms take the first of them."""
    def topk(self, k, dim=-1, **kw):
        got = self.sort(dim=dim, descending=True, stable=True)
        return torch.return_types.topk((got.values.narrow(dim, 0, k), got.indices.narrow(dim, 0, k)))

    monkeypatch.setattr(torch.Tensor, "topk", topk)


@pytest.fixture(autouse=True)
def torch_forms(monkeypatch):
    """The shapes are tested in the torch forms (triton's interpreter takes minutes for them); :func:`test_the_fused_kernels_are_the_torch_forms` ties the kernels to these."""
    if DEV == "cpu":
        monkeypatch.setattr(K, "on", lambda t: False)


class Weights(dict):
    def __init__(self, c):
        super().__init__()
        self.c, self.g = c, torch.Generator().manual_seed(7)

    def make(self, name):
        c, last = self.c, name.split(".", 2)[-1]
        shape = {"attn.wq_a": (HID, 24), "attn.wq_b": (24, HEADS * HD), "attn.wkv": (HID, HD), "attn.wo_b": (GROUPS * 16, HID), "attn.indexer.wq_b": (24, c.index_heads * c.index_dim)}.get(last)
        if shape is None and ".wo_a.slice." in name:
            shape = (HEADS * HD // GROUPS, 16)
        if shape is None and "shared_experts" in name:
            shape = (32, HID) if name.endswith("w2") else (HID, 32)
        if shape is not None:                                     # a packed linear: x @ W
            return torch.randn(shape, generator=self.g) / shape[0] ** 0.5
        n = c.hc
        plain = {"attn.q_norm.weight": (24,), "attn.kv_norm.weight": (HD,), "attn.attn_sink": (HEADS,), "attn.compressor.wkv.weight": (HD, HID), "attn.compressor.wgate.weight": (HD, HID),
                 "attn.compressor.norm.weight": (HD,), "attn.indexer.wk.weight": (c.index_dim, HD), "attn.indexer.k_norm.weight": (c.index_dim,),
                 "attn.indexer.weights_proj.weight": (c.index_heads, HID), "attn_norm.weight": (HID,), "ffn_norm.weight": (HID,), "ffn.gate.weight": (c.experts, HID), "ffn.gate.bias": (c.experts,),
                 "ffn.gate.bias_vl": (c.experts,)}
        if name == "norm.weight":
            return torch.ones(HID)
        if last.startswith("hc_"):
            return torch.randn({"fn": (2 * n + n * n, n * HID), "base": (2 * n + n * n,), "scale": (3,)}[last.rsplit("_", 1)[1]], generator=self.g) * 0.1
        t = torch.randn(plain[last], generator=self.g)
        return 1 + 0.1 * t if "norm" in last else t / HID ** 0.5

    def get(self, name):
        if name not in self:
            self[name] = self.make(name).to(DEV)
        return self[name]


def model(**kw):
    c = small(kw)
    w = Weights(c)
    ex = (torch.randn((c.experts, HID, HID), generator=torch.Generator().manual_seed(3)) / HID ** 0.5).to(DEV)
    experts = lambda l, x, ids, p: torch.einsum("tkh,tk->th", torch.einsum("th,tkho->tko", x, ex[ids]), p)
    return D.V41Text(c, lambda n, x: x.float() @ w.get(n), w.get, experts, DEV, None), torch.randn((VOCAB, HID), generator=torch.Generator().manual_seed(5)).to(DEV)


@pytest.mark.parametrize("prompt", [1, 2, 15, 16, 17, 40, 71])
def test_step_is_the_sequence_form(prompt):
    m, emb = model()
    ids = torch.randint(0, VOCAB, (prompt + 40,), generator=torch.Generator().manual_seed(prompt))
    ref = D.V41State.new(m.cfg)
    fx, dev = Fixed(m, 256), []
    st = fx.state()
    a, b = m.rows(ids[:prompt], ref, emb[ids[:prompt]]), m.rows(ids[:prompt], st, emb[ids[:prompt]])
    assert torch.equal(a, b)
    for i in range(prompt, prompt + 40):
        a = m.rows(ids[i:i + 1], ref, emb[ids[i:i + 1]])
        fx.feed(st, ids[i:i + 1])
        b = fx.step(emb[ids[i:i + 1]], torch.tensor([i], device=DEV), 128 if i < 128 else 256)
        assert st.pos == ref.pos == i + 1
        dev.append(float((a - b).norm() / a.norm()))
    # equal to the bit on the CPU, but for a value whose rounding fell the other way after another order of additions; that never grows
    assert (DEV == "cuda" or sorted(dev)[len(dev) // 4] == 0.0) and sorted(dev)[len(dev) // 2] < 1e-2 and max(dev) < 5e-2, dev


def test_where_a_rounds_tokens_stand_is_worked_out_once():
    """Ring rows and groups are the same for every block: more blocks, no more divisions."""
    from collections import Counter

    from torch.utils._python_dispatch import TorchDispatchMode

    class Count(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.of = Counter()

        def __torch_dispatch__(self, f, types, args=(), kwargs=None):
            out = f(*args, **(kwargs or {}))
            if isinstance(out, torch.Tensor) and out.dim() == 1:                # (a number a token: the torch form of the softmax asks every row of the ring for its age, too)
                self.of[f.overloadpacket.__name__] += 1
            return out

    def divisions(**kw):
        t, embed = model(**kw)
        ids = torch.randint(0, VOCAB, (40,), generator=torch.Generator().manual_seed(1)).to(DEV)
        fixed = Fixed(t, 256, wide=3)
        st = fixed.state()
        t.rows(ids[:31], st, embed[ids[:31]])
        fixed.feed(st, ids[31:34].cpu())
        with Count() as n:
            fixed.step(embed[ids[31:34]], torch.arange(31, 34, device=DEV), 64)
        return {k: n.of[k] for k in ("remainder", "floor_divide")}

    assert divisions() == divisions(layers=12, ratios=(0, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1)) == {"remainder": 4, "floor_divide": 4}


def test_leaving_the_step_continues_the_sequence_form():
    m, emb = model()
    ids = torch.randint(0, VOCAB, (90,), generator=torch.Generator().manual_seed(1))
    ref, fx = D.V41State.new(m.cfg), Fixed(m, 256)
    st = fx.state()
    m.rows(ids[:30], ref, emb[ids[:30]]), m.rows(ids[:30], st, emb[ids[:30]])
    for i in range(30, 61):
        m.rows(ids[i:i + 1], ref, emb[ids[i:i + 1]])
        fx.feed(st, ids[i:i + 1]), fx.step(emb[ids[i:i + 1]], torch.tensor([i], device=DEV), 128)
    fx.leave()
    a, b = m.rows(ids[61:], ref, emb[ids[61:]]), m.rows(ids[61:], st, emb[ids[61:]])
    assert float((a - b).norm() / a.norm()) < 2e-2


@pytest.mark.parametrize("pieces", [(200,), (90, 110), (64, 64, 64, 8), (199, 1), (30,), (150, 3, 47)])
def test_a_prompt_computes_only_what_its_last_token_reads(pieces, monkeypatch):
    monkeypatch.setattr(D, "MIN_ROWS", 2)
    m, emb = model()
    n = sum(pieces)
    ids = torch.randint(0, VOCAB, (n + 30,), generator=torch.Generator().manual_seed(n))
    ref, st, a, saved, plain = D.V41State.new(m.cfg), D.V41State.new(m.cfg), 0, 0, m.experts
    for k in pieces:
        want = m.rows(ids[a:a + k], ref, emb[ids[a:a + k]])
        count = [0]
        m.experts = lambda l, x, i, w: (count.__setitem__(0, count[0] + int(x.shape[0])), plain(l, x, i, w))[1]
        got = m.rows(ids[a:a + k], st, emb[ids[a:a + k]], after=n - a - k)
        m.experts = plain
        saved += k * m.cfg.layers - count[0]
        a += k
        assert st.pos == ref.pos == a
    assert float((want[-1] - got[-1]).norm() / want[-1].norm()) < 2e-2
    assert saved > 0 or n <= 1 + 4 * 15
    for i in range(n, n + 30):                                   # and what follows the prompt
        want, got = (m.rows(ids[i:i + 1], s, emb[ids[i:i + 1]]) for s in (ref, st))
        assert float((want - got).norm() / want.norm()) < 2e-2, i


def test_a_small_score_budget_picks_the_same_rows(monkeypatch):
    m, emb = model()
    ids = torch.randint(0, VOCAB, (150,), generator=torch.Generator().manual_seed(2))
    want = m.rows(ids, D.V41State.new(m.cfg), emb[ids])
    monkeypatch.setattr(D, "SCORE_BYTES", 4 * m.cfg.index_heads * 150 * 7)
    got = m.rows(ids, D.V41State.new(m.cfg), emb[ids])
    assert float(((want - got).norm(dim=-1) / want.norm(dim=-1)).median()) == 0.0 and float((want - got).norm() / want.norm()) < 2e-2


def test_a_wide_prompt_piece_is_its_narrow_one(monkeypatch):
    m, emb = model()
    ids = torch.randint(0, VOCAB, (150,), generator=torch.Generator().manual_seed(4))
    want = m.rows(ids, D.V41State.new(m.cfg), emb[ids])
    monkeypatch.setattr(D, "PIECE_ROWS", 16)
    monkeypatch.setattr(D, "QUERY_ROWS", 32)
    got = m.rows(ids, D.V41State.new(m.cfg), emb[ids])
    assert float(((want - got).norm(dim=-1) / want.norm(dim=-1)).median()) < 1e-3 and float((want - got).norm() / want.norm()) < 2e-2


@pytest.mark.parametrize("stand", [(1, 1, 1), (6, 6, 6), (3, 1, 6, 2, 5), (2, 4, 1, 1, 6)])
def test_a_wide_round_with_dropped_drafts(stand):
    """Rounds of six tokens of which some stand: every token that stands has the row of the sequence form, whatever the dropped ones wrote."""
    m, emb = model()
    g = torch.Generator().manual_seed(sum(stand))
    ids = torch.randint(0, VOCAB, (20 + 6 * 12 + 6,), generator=g)
    ref, fx = D.V41State.new(m.cfg), Fixed(m, 256, wide=6)
    st = fx.state()
    m.rows(ids[:20], ref, emb[ids[:20]]), m.rows(ids[:20], st, emb[ids[:20]])
    at, dev = 20, []
    for n in range(12):
        k = stand[n % len(stand)]
        t = ids[at:at + 6].clone()
        t[k:] = torch.randint(0, VOCAB, (6 - k,), generator=g)              # the drafts that will not stand
        fx.feed(st, t)
        got = fx.step(emb[t], torch.arange(at, at + 6, device=DEV), 128 if at + 6 <= 128 else 256)
        fx.stood(st, k)
        for i in range(k):
            want = m.rows(ids[at + i: at + i + 1], ref, emb[ids[at + i: at + i + 1]])
            dev.append(float((want - got[i: i + 1]).norm() / want.norm()))
        at += k
        assert st.pos == ref.pos == at
    assert sorted(dev)[len(dev) // 2] < 1e-2 and max(dev) < 5e-2, dev
    fx.leave()                                                               # and a prompt piece can follow
    a, b = m.rows(ids[at: at + 6], ref, emb[ids[at: at + 6]]), m.rows(ids[at: at + 6], st, emb[ids[at: at + 6]])
    assert float((a - b).norm() / a.norm()) < 5e-2


def test_packed_rows_and_keys_lose_nothing():
    g = torch.Generator().manual_seed(11)
    x = (torch.randn((400, 512), generator=g) * torch.logspace(-3, 2.5, 400)[:, None]).to(DEV)
    x[3], x[5, 16:32] = 0.0, 0.0
    t = D.pack_rows(x)
    assert t.dtype == torch.uint8 and t.shape[1] == D.row_bytes(512) == 288
    assert torch.equal(D.unpack_rows(t), D.quant_e2m1(x, 16, True) + 0.0)
    k = D.quant_e2m1(torch.randn((400, 128), generator=g).to(DEV), 32, False)
    assert torch.equal(k.to(D.KEY_DTYPE).float(), k)


SHAPES = [((6, 3), (2, 1), (4, 4), (1, 1), (3, 2)), ((1, 1), (6, 6), (2, 2), (6, 1))]


def _spoil(fx, at, one_too_many=False):
    """Something else in every row the tokens from ``at`` on may not read: raw rows outside the window or of drafts that did not stand, compressed rows and keys of groups that are not whole yet, both rows of a pair but
    for the open one's first. ``one_too_many`` = the raw row in front of them as well, which they do read. (Raw values as large as the format takes them: only a share of exactly 0 leaves a sum as it was, one of 1e-20
    would show. No NaN: a row outside the window has its share, 0 times what stands there.)"""
    c, size, g = fx.text.cfg, 1e30 if DEV == "cpu" else 6e4, torch.Generator().manual_seed(at)
    signs = lambda *shape: (torch.randint(0, 2, shape, generator=g) * 2.0 - 1.0).to(DEV) * size  # noqa: E731
    ring = int(fx.window.shape[1])
    read = {p % ring for p in range(max(0, at - c.window + 1), at - int(one_too_many))}
    for row in set(range(ring)) - read:
        fx.window[:, row] = signs(c.layers, int(fx.window.shape[2]))
    for s in c.kv_sources:
        whole, rows, keys = at // c.ratios[s], fx.rows[s], fx.keys[s]
        rows[whole:] = D.pack_rows(100 * torch.randn((len(rows) - whole, c.head_dim), generator=g)).to(DEV)
        keys[whole:] = D.quant_e2m1(100 * torch.randn((len(keys) - whole, int(keys.shape[1])), generator=g), 32, False).to(DEV).to(keys.dtype)
        for held in fx.open.get(s, ()):
            for row in range(len(held)):
                if at % c.ratios[s] == 0 or row != (at - 1) % len(held):
                    held[row] = signs(int(held.shape[1]))


def _rounds(shape, spoil=None):
    """Fourteen rounds, (tokens a round computes, how many of them stand) by turns. -> ([the rows that stand, a tensor a round], {(computed, stand): [how far each is from the row of the sequence form]})"""
    m, emb = model()
    g = torch.Generator().manual_seed(len(shape))
    ids = torch.randint(0, VOCAB, (120,), generator=g)
    ref, fx = D.V41State.new(m.cfg), Fixed(m, 256, wide=6)
    st = fx.state()
    m.rows(ids[:20], ref, emb[ids[:20]]), m.rows(ids[:20], st, emb[ids[:20]])
    at, rows, dev = 20, [], {}
    for r in range(14):
        n, k = shape[r % len(shape)]
        t = ids[at:at + n].clone()
        t[k:] = torch.randint(0, VOCAB, (n - k,), generator=g)
        if spoil is not None:
            fx.enter(st), spoil(fx, at)
        fx.feed(st, t)
        rows.append(fx.step(emb[t], torch.arange(at, at + n, device=DEV), 128)[:k].clone())
        fx.stood(st, k)
        for i in range(k if spoil is None else 0):
            want = m.rows(ids[at + i: at + i + 1], ref, emb[ids[at + i: at + i + 1]])
            dev.setdefault((n, k), []).append(float((want - rows[-1][i: i + 1]).norm() / want.norm()))
        at += k
        assert st.pos == at == (ref.pos if spoil is None else at)
    return rows, dev


@pytest.mark.parametrize("shape", SHAPES)
def test_a_round_reads_nothing_a_longer_one_left_behind(shape):
    """A short round leaves the rows of a longer one before it behind, nobody may read them: to the bit the same with something else in all of them. And that this would show: one row more, which IS read, and no round is the
    same."""
    rows, _dev = _rounds(shape)
    other = _rounds(shape, _spoil)[0]
    assert [r for r, (a, b) in enumerate(zip(rows, other)) if not torch.equal(a, b)] == []
    other = _rounds(shape, lambda fx, at: _spoil(fx, at, one_too_many=True))[0]
    assert [r for r, (a, b) in enumerate(zip(rows, other)) if torch.equal(a, b)] == []


@pytest.mark.parametrize("shape", SHAPES)
def test_rounds_of_changing_length(shape):
    """The rows are those of the sequence form. The two add up in another order, and what they make is rounded to values 6 % apart (fp8 e4m3): a sum within 1e-6 of the edge goes either way, and then a token may pick another
    row and its own be 10 % off, on one processor and not on the next. So not every row has a limit: the middle of each kind of round has one, and no more than two rows of all are far off."""
    dev = _rounds(shape)[1]
    assert set(dev) == set(shape) and all(sorted(d)[len(d) // 2] < 1e-2 for d in dev.values()), dev
    assert sum(d > 5e-2 for of in dev.values() for d in of) <= 2, dev


def test_the_length_of_a_round_follows_the_confidence():
    import types

    from flliper.srt.models.deepseek_v41_server import DeepseekV41ForCausalLM as M, Pace

    def steep():                                             # 45 ms a round of one token, 15 more for each further one
        p = Pace([1, 2, 3, 4, 6])
        p.sums = [0.0] * 5
        for n in p.sizes:
            p._add(n, 30.0 + 15.0 * n, 10.0)
        return p

    me = types.SimpleNamespace(_began=None, pace=steep(), stats={"hoped": 0.0})
    assert M._tokens_of(me, [1.0] * 5) == 6 and M._tokens_of(me, [0.0] * 5) == 1
    assert M._tokens_of(me, [0.9, 0.1, 0.9, 0.9, 0.9]) == 2
    assert M._tokens_of(me, [0.95, 0.9, 0.2, 0.1, 0.1]) in (3, 4)


def test_what_the_rounds_of_every_size_were():
    from flliper.srt.models.deepseek_v41_server import Pace

    pace, plain = Pace([1, 2, 3, 4, 6]), Pace([1, 2, 3, 4, 6])
    for i in range(20):
        pace.chose(6, 4.5), pace.took(6, 40.0 + i), pace.stood(6, 4 + i % 2)
        plain.took(6, 40.0 + i)
    pace.chose(2, 1.5), pace.took(2, 5000.0), pace.stood(2, 1)                # (as it was measured; the line takes less of it)
    plain.took(2, 5000.0)
    assert pace.said() == ("2: 1 rounds of 5000.0 ms (10 % 5000.0, 25 % 5000.0, 75 % 5000.0, 90 % 5000.0), 1.50 hoped for, 1.00 stood | "
                           "6: 20 rounds of 49.5 ms (10 % 42.0, 25 % 45.0, 75 % 55.0, 90 % 58.0), 4.50 hoped for, 4.50 stood")
    assert pace.said() == "" and pace.sums == plain.sums and pace.now == plain.now
    pace.stood(1, 1)                                                        # (a round nobody chose the size of: a grammar's)
    assert pace.said() == "1: 1 rounds, 0.00 hoped for, 1.00 stood"


def test_the_pace_is_a_line_and_not_a_mean_a_size():
    import random

    from flliper.srt.models.deepseek_v41_server import Pace

    p, r = Pace([1, 2, 3, 4, 6]), random.Random(1)
    for _ in range(600):
        n = r.choice(p.sizes)
        p.took(n, (60.0 + 5.0 * n) * r.choice((0.7, 1.0, 1.3)))
    assert abs(p.ms(1) - 65.0) < 8 and abs(p.ms(6) - 90.0) < 8 and p.ms(1) <= p.ms(2) <= p.ms(6)
    for _ in range(3000):                                    # one size alone: still a line, nothing divided by nothing
        p.took(6, 90.0)
    assert abs(p.ms(6) - 90.0) < 3 and p.ms(1) <= p.ms(6)


class Answers:
    """A server's rounds by the clock of a card on which one of ``n`` tokens takes ``ms(n)``, a fifth more or less, all of them longer now and then (another topic); how many tokens each has says the server's own choice."""

    def __init__(self, ms, seed=0):
        import random
        import types

        from flliper.srt.models.deepseek_v41_server import DeepseekV41ForCausalLM as M, Pace

        self.ms, self.r, self.topic, self.choose = ms, random.Random(seed), 1.0, M._tokens_of
        self.pace = Pace([1, 2, 3, 4, 6])
        self.me = types.SimpleNamespace(_began=None, pace=self.pace, stats={"hoped": 0.0})

    def rounds(self, k, sure, more=0.0):
        """``k`` rounds whose drafts stand by ``sure`` on average, each up to ``more`` ms longer (kernels are compiled); -> their tokens."""
        out = []
        for _ in range(k):
            self.me._began = None                                # (the time is told, not taken)
            n = self.choose(self.me, [min(0.999, max(0.02, self.r.betavariate(4 * sure, 4 * (1 - sure)))) for _ in range(5)])
            self.topic = self.r.choice((0.8, 1.0, 1.3)) if self.r.random() < 0.02 else self.topic
            self.pace.took(n, self.ms(n) * self.topic * self.r.uniform(0.8, 1.2) + self.r.uniform(0.2, 1.0) * more)
            out.append(n)
        return out

    def off(self):
        """How far the line is from the clock in what one token more costs of a round: the choice goes by that alone."""
        return abs(self.pace.ms(6) / self.pace.ms(1) / (self.ms(6) / self.ms(1)) - 1)


def clock(one, six):
    return lambda n: one + (six - one) * (n - 1) / 5


def test_rounds_of_one_size_do_not_make_the_line_flat():
    """3 000 rounds of six tokens in 60 ms. (RED before: "ms a round by its size {1: 62, 2: 62, 3: 62, 4: 62, 6: 62}", from then on six tokens a round whatever the drafts were worth, until the next start.)"""
    from flliper.srt.models.deepseek_v41_server import Pace

    p = Pace([1, 2, 3, 4, 6])
    for _ in range(3000):
        p.took(6, 60.0)
    assert abs(p.ms(6) - 60.0) < 0.1 and 20.0 < p.ms(1) < 32.0 and p.ms(1) < p.ms(2) < p.ms(3) < p.ms(4) < p.ms(6)
    a = Answers(clock(26.0, 50.0))
    a.pace = a.me.pace = p
    assert sum(n <= 3 for n in a.rounds(20, 0.4)) >= 12


@pytest.mark.parametrize("one, six", [(26.0, 50.0), (36.0, 85.0), (60.0, 90.0)])
def test_rounds_of_all_sizes_say_how_steep_it_is(one, six):
    import random

    from flliper.srt.models.deepseek_v41_server import Pace

    p, r, ms = Pace([1, 2, 3, 4, 6]), random.Random(3), clock(one, six)
    for _ in range(1500):
        n = r.choice(p.sizes)
        p.took(n, ms(n) * r.uniform(0.9, 1.1))
    assert all(abs(p.ms(n) / ms(n) - 1) < 0.1 for n in p.sizes), {n: (round(p.ms(n), 1), ms(n)) for n in p.sizes}


def mean(v):
    return sum(v) / len(v)


@pytest.mark.parametrize("one, six", [(26.0, 50.0), (36.0, 85.0)])
def test_text_behind_a_long_answer_of_code(one, six):
    """Code is six tokens nearly every round, for thousands of them. The text behind it goes back to narrower rounds in the next hundred, not after the next start. (Of 30 such servers: 2.6 tokens a round in the first
    hundred, 3.7 at the most; RED before: 6 at the most and for good.)"""
    for seed in range(8):
        a = Answers(clock(one, six), seed)
        fresh, code, text = a.rounds(1000, 0.55)[-400:], a.rounds(4000, 0.97), a.rounds(1000, 0.55)
        assert mean(code) > 5.7 and mean(text[:100]) < 4.3 and len(set(text[:100])) >= 3 and abs(mean(text[-400:]) - mean(fresh)) < 0.5 and a.off() < 0.25, (seed, mean(fresh), mean(text[:100]), mean(text[-400:]), a.off())


def test_a_line_of_the_experts_own_format():
    """Rounds as the experts of a GGUF set have them: from the first one on the server takes what they are worth. (With the other line: 1.6 tokens a round of text in the first 256, where 3.6 pay.)"""
    from flliper.srt.models.deepseek_v41_server import Pace

    ms = {1: 16.7, 2: 17.3, 3: 18.8, 4: 19.7, 6: 23.2}
    taken = {}
    for name, start in (("own", Pace.GGUF), ("other", None)):
        got = []
        for seed in range(8):
            a = Answers(ms.__getitem__, seed)
            a.pace = a.me.pace = Pace([1, 2, 3, 4, 6], start=start)
            got.append(mean(a.rounds(256, 0.55)))
        taken[name] = mean(got)
    assert taken["own"] > 1.8 * taken["other"], taken
    p, both = Pace([1, 2, 3, 4, 6], start=Pace.GGUF), Pace([2, 3, 4, 6, 8], more=1, start=Pace.GGUF)
    assert abs(p.ms(1) - 16.7) < 1e-6 and abs(p.ms(6) - 23.2) < 1e-6 and abs(both.ms(6) - 23.2 - Pace.MORE) < 1e-6
    assert Pace([1, 6]).ms(6) == Pace([1, 6], start=Pace.START).ms(6) and abs(Pace([1, 6]).ms(6) - 85.0) < 1e-6          # (nobody else's has changed)


def test_a_start_begins_with_what_the_last_one_took(monkeypatch, tmp_path):
    """The settled rounds' middle ms by size go into a file, for these very experts; the next start's first price is their line. Rounds that say nothing about the next start are not kept, a file that says nonsense is not believed."""
    import types

    from flliper.srt import formhp_tier_cost as tc
    from flliper.srt.models.deepseek_v41_server import DeepseekV41ForCausalLM as M, KEPT, Pace

    ms, sizes = {1: 16.7, 2: 17.3, 3: 18.8, 4: 19.7, 6: 23.2}, [1, 2, 3, 4, 6]
    p = Pace(sizes)
    for i in range(Pace.SETTLED):
        p.took(sizes[i % 5], 300.0)                                                              # a process' first rounds: nobody's price
    assert p.lasting() == {}
    for i in range(400):
        p.took(sizes[i % 5], ms[sizes[i % 5]] * (4.0 if i % 11 == 0 else 1.0))                    # (some wait for a disk)
    assert p.lasting() == ms
    start, own = Pace.by(p.lasting(), Pace.GGUF)
    q = Pace(sizes, start=start)
    assert own and all(abs(q.ms(n) - ms[n]) < 0.7 for n in sizes)
    p.last[6].clear(), p.last[6].extend([15.0] * 60)
    assert p.lasting() == {}                                                                      # wider and quicker
    one = Pace(sizes)
    for _ in range(900):
        one.took(6, 23.0)
    assert one.lasting() == {}                                                                    # one size says nothing about the others
    for odd in (None, {}, {"1": 16.0}, {"1": 20.0, "6": 10.0}, {"1": "x", "6": 20.0}, {"1": 0.0, "6": 20.0}, {"1": 16.0, "6": 1e6}, [1, 2], {"4": 20.0, "6": 90.0}):
        assert Pace.by(odd, Pace.GGUF) == (None, False), odd

    monkeypatch.setattr(tc, "model_fingerprint", lambda folder, experts=True: f"{folder}{experts}")
    monkeypatch.setattr(tc, "store_path_info", lambda name, file_env: (str(tmp_path / name), "test"))
    me = types.SimpleNamespace(model_dir="these", _gguf_experts=lambda: True)
    assert M._first_price(me) is Pace.GGUF
    me.round_shelf.put({"ms": {str(n): v for n, v in ms.items()}}), me.round_shelf.write()
    assert M._first_price(me) is Pace.GGUF                         # (left by a start that took a prompt's pass between two rounds for a round's time)
    me.round_shelf.put({KEPT: {str(n): v for n, v in ms.items()}}), me.round_shelf.write()
    assert abs(Pace(sizes, start=M._first_price(me)).ms(6) - 23.2) < 0.7
    assert M._first_price(types.SimpleNamespace(model_dir="others", _gguf_experts=lambda: False)) is Pace.START
    assert M._first_price(types.SimpleNamespace(_gguf_experts=lambda: True)) is Pace.GGUF         # (no folder: nothing to name it by)
    (tmp_path / "ds41-rounds.json").write_text("no json")
    assert M._first_price(me) is Pace.GGUF


@pytest.mark.parametrize("kept", [{1: 25.0, 6: 25.1}, {1: 20.0, 6: 21.0}, {1: 20.0, 2: 38.0, 6: 90.0}])
def test_a_start_does_not_hold_on_to_a_slope_nobody_has(kept):
    """Times by which all sizes cost the same, or a token more nearly as much as a round: their height counts, the slope is the list's. The rounds go on having several sizes, and what they take is kept again. (With 25.0 and
    25.1 ms believed, one of these servers takes six tokens in every one of its rounds, has nothing to keep, and the next start begins the same way.)"""
    from flliper.srt.models.deepseek_v41_server import Pace

    ms = {1: 16.7, 2: 17.3, 3: 18.8, 4: 19.7, 6: 23.2}
    start, own = Pace.by(kept, Pace.GGUF)
    x = sum(kept) / len(kept)
    assert not own and abs(Pace([1, 2, 3, 4, 6], start=start).ms(1) / Pace([1, 6], start=Pace.GGUF).ms(1) - start[0][1] / 16.7) < 1e-6
    assert abs(start[1][1] / start[0][1] - 23.2 / 16.7) < 1e-6 and abs(start[0][1] + (start[1][1] - start[0][1]) * (x - 1) / 5 - sum(kept.values()) / len(kept)) < 1e-6
    for seed in range(4):
        a = Answers(ms.__getitem__, seed)
        a.pace = a.me.pace = Pace([1, 2, 3, 4, 6], start=start)
        got = a.rounds(1200, 0.55)
        assert sum(n == 6 for n in got) < 0.7 * len(got) and len(set(got[-300:])) >= 3 and Pace.by(a.pace.lasting(), Pace.GGUF)[1], (seed, a.pace.lasting())


def test_the_first_rounds_compile_their_kernels():
    """Up to a second more in each of the first rounds, mostly narrow ones: the line is higher for a while, but never flat, and some hundred rounds later the choice is what it is without. (RED before: a server that began
    like this could stay at six.)"""
    for seed in range(8):
        a, b = Answers(clock(26.0, 50.0), seed), Answers(clock(26.0, 50.0), seed)
        a.rounds(15, 0.3, more=1000.0), b.rounds(15, 0.3)
        assert a.pace.ms(6) > 1.55 * a.pace.ms(1)
        x, y = a.rounds(800, 0.55), b.rounds(800, 0.55)
        assert mean(x[:200]) < 3.2 and abs(mean(x[-400:]) - mean(y[-400:])) < 0.5 and a.off() < 0.25, (seed, mean(x[:200]), mean(x[-400:]), mean(y[-400:]), a.off())


@pytest.mark.parametrize("cuts", [(0, 40, 100), (0, 32, 64, 100)])
@pytest.mark.parametrize("tail", [False, True])
def test_a_piece_in_ranges_is_the_piece(cuts, tail, monkeypatch):
    import types

    monkeypatch.setattr(D, "MIN_ROWS", 2)
    m, emb = model()
    ids = torch.randint(0, VOCAB, (160,), generator=torch.Generator().manual_seed(9))
    ref, st = D.V41State.new(m.cfg), D.V41State.new(m.cfg)
    for a, e in ((0, 30), (30, 130), (130, 160)):
        after = 160 - e if tail else None
        m.wave = None
        want = m.rows(ids[a:e], ref, emb[ids[a:e]], after=after)
        m.wave = lambda T: types.SimpleNamespace(bounds=cuts, run=lambda *fs: [f() for f in fs]) if T == 100 else None
        got = m.rows(ids[a:e], st, emb[ids[a:e]], after=after)
        assert st.pos == ref.pos == e
    assert float((want[-1] - got[-1]).norm() / want[-1].norm()) < 2e-2
    m.wave = None
    for i in range(10):
        want, got = (m.rows(ids[i:i + 1], s, emb[ids[i:i + 1]]) for s in (ref, st))
        assert float((want - got).norm() / want.norm()) < 2e-2, i


def test_the_fused_kernels_are_the_torch_forms(monkeypatch):
    """One prompt, a round of six and one of three, both ways. The packed products read fp32 here: rounded to fp16, as the card's kernels want them, the small random model answers with
    other picks (what the rounding does to one kernel's values is test_deepseek_v41_kernels_1227's)."""
    from flliper.srt.models.deepseek_v41_kernels import on, read_rms
    import os

    m, emb = model()
    ids = torch.randint(0, VOCAB, (40,), generator=torch.Generator().manual_seed(4))
    got = {}
    for way in ("torch", "kernels"):
        if way == "kernels":
            monkeypatch.setattr(K, "on", lambda t: bool(t.is_cuda) or os.environ.get("TRITON_INTERPRET") == "1")
            monkeypatch.setattr(K, "read_rms", lambda h, pre, w, eps, fp32=True: (read_rms(h, pre, w, eps, True)[0],) * 2)
            monkeypatch.setattr(K, "gated", lambda g, u, lim: torch.nn.functional.silu(g.clamp_max(lim)) * u.clamp(-lim, lim))
            monkeypatch.setattr(K, "match", lambda q, own: q @ own.transpose(1, 2))          # (these two round their factors to fp16)
            monkeypatch.setattr(K, "gather", lambda o, p, own: torch.baddbmm(o, p, own))
        monkeypatch.setattr(D, "FUSED", way == "kernels")
        fx = Fixed(m, 128, wide=6)
        st = fx.state()
        with monkeypatch.context() as c:
            c.setattr(K, "on", lambda t: False)                              # the prompt the same way both times
            m.rows(ids[:20], st, emb[ids[:20]])
        out = []
        for a, e in ((20, 26), (26, 29)):
            fx.feed(st, ids[a:e])
            out.append(fx.step(emb[ids[a:e]], torch.arange(a, e, device=DEV), 64))
            fx.stood(st, e - a)
        got[way] = torch.cat(out)
    dev = (got["torch"] - got["kernels"]).norm(dim=-1) / got["torch"].norm(dim=-1)
    assert float(dev.median()) < 1e-5, dev.tolist()


@pytest.mark.parametrize("opened", [False, True])
def test_a_prompt_through_the_fused_attention(opened, monkeypatch):
    """Pieces of a prompt, one after the other, with the raw rows shared as a ring and the packed rows unpacked by the kernel: the torch form's rows, tables and windows."""
    import os

    m, emb = model()
    ids = torch.randint(0, VOCAB, (150,), generator=torch.Generator().manual_seed(6))
    monkeypatch.setattr(D, "QUERY_ROWS", 24)
    monkeypatch.setattr(D, "ATTEND", False)                                  # (the one launch has its own: test_deepseek_v41_prompt_1227)
    if opened:                                                               # the two wide products' matrices handed over, as the server does
        monkeypatch.setattr(m, "unpacked", lambda wide, groups, rows: (m.get(wide), torch.stack([m.get(n) for n in groups])), raising=False)
        for l in range(m.cfg.layers):                                        # (the server's are fp16 and so are the rows they meet)
            for n in ["wq_b"] + [f"wo_a.slice.{g}" for g in range(m.cfg.groups)]:
                m.get(f"layers.{l}.attn.{n}")
    want_st, got_st, dev = D.V41State.new(m.cfg), D.V41State.new(m.cfg), []
    for a, e in ((0, 40), (40, 57), (57, 131), (131, 150)):
        want = m.rows(ids[a:e], want_st, emb[ids[a:e]])
        with monkeypatch.context() as c:
            c.setattr(K, "on", lambda t: bool(t.is_cuda) or os.environ.get("TRITON_INTERPRET") == "1")
            c.setattr(D, "small", lambda x: False)
            half = m._attended

            def fp32(l, qr, *rest, _f=half):                                 # the toy's products read fp32 (see the round's test)
                return _f(l, qr, *rest)

            c.setattr(torch, "float16", torch.float32)
            got = m.rows(ids[a:e], got_st, emb[ids[a:e]])
        dev += ((want - got).norm(dim=-1) / want.norm(dim=-1)).tolist()
        assert got_st.pos == want_st.pos == e
    assert sorted(dev)[len(dev) // 2] < 1e-4, sorted(dev)[::15]


def test_taken_rows_are_the_unpacked_rows():
    import os

    if DEV == "cpu" and os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("needs triton's interpreter")
    x = torch.randn((40, 64), generator=torch.Generator().manual_seed(2)) * torch.logspace(-6, 2, 40)[:, None]
    x[3] = 0
    table = D.pack_rows(x).to(DEV)
    pick = torch.tensor([[0, 3, 39], [7, 7, 21]], device=DEV)
    assert torch.equal(K.take(table, pick, D.ROW_BLOCK), D.unpack_rows(table[pick.flatten()]).view(2, 3, 64))
    assert torch.equal(K.take(table, torch.tensor([[-1, 1 << 40]], device=DEV), D.ROW_BLOCK)[0], D.unpack_rows(table[torch.tensor([0, 39], device=DEV)]))


@pytest.mark.parametrize("n,right", [(1, 0), (3, 0), (3, 1), (3, 2), (6, 5), (6, 2), (4, 3)])
def test_the_round_names_the_next_token_itself(n, right):
    """A round of ``n`` tokens whose first ``right`` drafts are the tokens its rows name: the card finds the token and the place the host goes on from, and says both with the rows' tokens."""
    import types

    from flliper.srt.models.deepseek_v41_server import DeepseekV41ForCausalLM as M

    W, V, base = 6, 11, 100
    best = torch.tensor([3, 7, 1, 9, 2, 5])
    ids = torch.cat([torch.tensor([4]), best[:5]])                                      # every draft right ...
    if right + 1 < n:
        ids[right + 1] = 10                                                             # ... but this one
    engram, embeds = (types.SimpleNamespace(count=torch.tensor([7, k], dtype=torch.int32)) for k in (2, 3))
    for gate, embed, gave_up in ((None, None, 0), (engram, None, 2), (None, embeds, 3), (engram, embeds, 5)):
        me = types.SimpleNamespace(round_best=best, round_ids=ids, round_pos=torch.arange(W) + base, round_n=torch.tensor([n]), round_at=torch.zeros(1, dtype=torch.int64), next_token=torch.zeros(1, dtype=torch.int64),
                                   next_pos=torch.zeros(1, dtype=torch.int64), _named=torch.zeros(W + 3, dtype=torch.int64), fixed=types.SimpleNamespace(gate=gate, wide=W), embeds=embed)
        M._name(me)
        assert (int(me.next_token), int(me.next_pos)) == (int(best[right]), base + right + 1)
        assert me._named.tolist() == best.tolist() + [int(best[right]), base + right + 1, gave_up]


def test_the_drafts_and_what_the_host_is_told_of_them():
    import types

    from flliper.srt.models.deepseek_v41_server import DeepseekV41ForCausalLM as M

    seen = []
    d = types.SimpleNamespace(block=5, read=lambda tapped, pos, talk: seen.append((tapped, pos, talk)), propose=lambda token, pos, talk: (torch.arange(5) + int(token), torch.full((5,), 0.25) + int(pos)))
    me = types.SimpleNamespace(drafter=d, round_tapped="rows", round_pos="places", round_talk="whose", next_token=torch.tensor([40]), next_pos=torch.tensor([3]), draft_ids=torch.zeros(5, dtype=torch.int64),
                               draft_sure=torch.zeros(5), _told=torch.zeros(11, dtype=torch.float64), draft_embeds=None, draft_lost=0, fixed=types.SimpleNamespace(talks=1))
    me._tell, me.proposals_for = lambda: M._tell(me), lambda told, parts: M.proposals_for(me, told, parts)
    M._draft(me)
    assert seen == [("rows", "places", 0)] and M.proposals(me, me._told) == ([40, 41, 42, 43, 44], [3.25] * 5) and me.draft_ids.tolist() == [40, 41, 42, 43, 44]


def test_a_tick_beside_the_round_only_where_the_host_waits(monkeypatch):
    from flliper.srt import formhp_graph_window as W
    from flliper.srt import formhp_plan as P

    monkeypatch.setattr(P, "model_profile", lambda: {})
    assert not W.tick_beside()
    monkeypatch.setattr(P, "model_profile", lambda: {"waits_each_round": True})
    assert W.tick_beside()
    monkeypatch.setenv("FLLIPER_FORMHP_TICK_BESIDE", "0")
    assert not W.tick_beside()
