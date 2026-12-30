"""A round's compression and search queries in a few kernels (models/deepseek_v41_small.py): the kernels as they stand over the host simulation, against the torch forms the rounds had."""
import types

import pytest
import torch

from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_kernels as K
from flliper.srt.models import deepseek_v41_small as M
from flliper.srt.models import deepseek_v41_step as S

H, HEADS, EPS = 64, 32, 1e-6


@pytest.fixture(scope="module")
def sim():
    return M.Small("sim")


@pytest.fixture(scope="module")
def quick(sim):
    """The kernels with the products through torch: a block of the simulation is as many threads, and a thousand of them a round take minutes. They have a test of their own (:func:`test_products`)."""
    return types.SimpleNamespace(dots=_dots, scores=_dots, squeeze=sim.squeeze, ask=sim.ask, pick=sim.pick, norm=sim.norm, mixes=sim.mixes, lib=sim.lib)


def _dots(x, w, w2=None, scale=1.0):
    return torch.cat([x @ w.T] + ([] if w2 is None else [x @ w2.T]), -1) * scale


def _made(*s, seed=0):
    return torch.randn(s, generator=torch.Generator().manual_seed(seed))


def _config(ratio, layers=2):
    return D.V41Config(hidden=H, inter=32, layers=layers, heads=4, head_dim=512, rope_dim=64, groups=2, window=16, ratios=(ratio,) * layers, kv_sources=(0,), index_sources=(0,), index_heads=HEADS, index_dim=128,
                       index_topk=12, candidate_layer=9, candidate_blocks=8, candidate_size=8, rope_theta=10000.0, compress_theta=160000.0,
                       yarn={"factor": 16, "beta_fast": 32, "beta_slow": 1, "original_max_position_embeddings": 65536}, experts=8, top_k=2, route_scale=1.5, limit=10.0, eps=EPS, hc=4, hc_iters=3, hc_eps=1e-6,
                       engram_layers=(), engram={}, vocab=100, max_positions=65536)


def _fixed(ratio, monkeypatch):
    """The rounds' buffers with a source block's weights; ``D.small`` as on a card, the rest through torch."""
    monkeypatch.setattr(D, "small", lambda x: 0 < int(x.shape[0]) <= 16)
    c, a = _config(ratio), "layers.0.attn."
    w = {a + "compressor.wkv.weight": _made(512, H, seed=1), a + "compressor.wgate.weight": _made(512, H, seed=2), a + "compressor.norm.weight": 1 + 0.1 * _made(512, seed=3),
         a + "indexer.wk.weight": _made(128, 512, seed=4) * 0.05, a + "indexer.k_norm.weight": 1 + 0.1 * _made(128, seed=5), a + "indexer.weights_proj.weight": _made(HEADS, H, seed=6)}
    wide = _made(32, HEADS * 128, seed=7)
    text = D.V41Text(c, lambda name, x: x.float() @ wide, w.__getitem__, None, torch.device("cpu"))
    return S.Fixed(text, 512, wide=6), text


def _near(got, want, most=M.OTHER):
    return float((got != want).float().mean()) <= most and M._off(got, want) <= 2e-2


@pytest.mark.parametrize("rows, tokens, second", [(7, 1, False), (5, 3, True), (288, 2, False), (6, 11, False)])
def test_matrices_in_16_bits_give_the_same_bits(sim, monkeypatch, rows, tokens, second):
    """Read as they lie, against the same ones widened first."""
    x, w, w2 = _made(tokens, 1284, seed=1), (_made(rows, 1284, seed=2) * 0.01).half(), _made(rows, 1284, seed=3).half() if second else None
    want = sim.dots(x, w.float(), None if w2 is None else w2.float())
    read, launch = [], sim._dots
    monkeypatch.setattr(sim, "_dots", lambda a, stream: read.append(a._obj.half) or launch(a, stream))
    assert torch.equal(sim.dots(x, w, w2), want) and torch.equal(sim.scores(x, w), want[:, :rows]) and set(read) == {1}
    with pytest.raises(ValueError):
        sim.dots(x, w, w.float())
    monkeypatch.setattr(sim, "halves", False)
    read.clear()
    assert torch.equal(sim.dots(x, w, w2), want) and set(read) == {0}


def _router(sim, spoil=1.0):
    """The kernels, their products with a matrix in 16 bits ``spoil`` times what they are, and a text model of two blocks' routers with such matrices."""
    c = types.SimpleNamespace(layers=2, top_k=2, route_scale=1.5)
    plain = {f"layers.{l}.ffn.gate.{n}": v for l in range(2) for n, v in (("weight", (_made(8, H, seed=l) * 0.3).half()), ("bias", _made(8, seed=9 + l) * 0.1))}
    k = types.SimpleNamespace(dots=lambda x, w: sim.dots(x, w) * (spoil if w.dtype == torch.float16 else 1.0), pick=sim.pick)
    return k, types.SimpleNamespace(cfg=c, raw=plain.__getitem__, get=lambda n: plain[n].float())


def test_every_block_has_to_choose_the_same_experts(sim):
    assert M._other_experts(*_router(sim)) == "" and "block 0's router" in M._other_experts(*_router(sim, 1.001))


def test_which_matrices_stay_as_the_checkpoint_has_them(monkeypatch):
    from flliper.srt.models import deepseek_v41_server as V

    names = {"layers.0.ffn.gate.weight": True, "mtp.1.ffn.gate.weight": True, "layers.2.attn.compressor.wkv.weight": True, "layers.2.attn.compressor.wgate.weight": True, "layers.2.attn.indexer.weights_proj.weight": True,
             "layers.2.attn.indexer.wk.weight": False, "layers.0.ffn.gate.bias": False, "layers.0.attn_norm.weight": False, "layers.0.hc_attn_fn": False}
    for on in (True, False):
        monkeypatch.setenv(M.ENV_HALVES, str(int(on)))
        t = V._Trunk(types.SimpleNamespace(layers=0, engram_layers=()), torch.device("cpu"))
        t.packed["head"], t.embed = dict.fromkeys(V._PARTS, torch.zeros(1)), torch.zeros(1)
        for n in names:
            t.put(n, torch.ones(4, 4).half())
        t.put("norm.weight", torch.ones(4).half())
        t.check()
        assert t.widen() == 0 and {n: t.plain[n].dtype == torch.float16 for n in names} == {n: half and on for n, half in names.items()} and t.get("layers.0.ffn.gate.weight").dtype == torch.float32
        assert [V.stands_wide(n, 16, torch.float16) for n in names] == [not (half and on) for half in names.values()]
    assert not V.stands_wide("layers.0.ffn.gate.weight", 16, torch.float32) and V.stands_wide("norm.weight", 16, torch.bfloat16) and not V.stands_wide("embed.weight", V.WIDEN + 1, torch.bfloat16)


@pytest.mark.parametrize("rows, tokens, second", [(7, 1, False), (5, 3, True), (288, 2, False), (6, 11, False)])
def test_products(sim, rows, tokens, second):
    """288 rows go three to a block; 11 tokens take two launches."""
    x, w, w2 = _made(tokens, 1284, seed=1), _made(rows, 1284, seed=2), _made(rows, 1284, seed=3)
    got = sim.dots(x, w, w2 if second else None, scale=0.5)
    assert M._off(got, torch.cat([x @ w.T, x @ w2.T], -1)[:, : rows * (1 + second)] * 0.5) <= M.APART


def test_the_check_at_the_start_passes_over_the_kernels(sim):
    freq = D.Rope(_config(2), True, "cpu").freq
    assert M._wrong(sim, H, freq, EPS, torch.device("cpu")) == ""


@pytest.mark.parametrize("ratio", [2, 1])
def test_a_conversation_round_by_round(quick, ratio, monkeypatch):
    """Rounds of several sizes, some of whose drafts fall and come again: groups that begin in one round and close in another. The tables are those of the torch form; no row of an open group is written."""
    (new, text), (old, _) = _fixed(ratio, monkeypatch), _fixed(ratio, monkeypatch)
    new.small = quick
    for at, n in ((0, 1), (1, 3), (2, 6), (8, 2), (9, 5), (14, 1), (15, 1)):
        x, pos = _made(n, H, seed=100 + at), torch.arange(at, at + n)
        for f in (new, old):
            f._compress(0, x, S.Places(pos, int(f.window.shape[1])), text.rope[True])
        last = (at + n) // ratio                                    # (rows that are closed)
        assert not last or _near(D.unpack_rows(new.rows[0][:last]), D.unpack_rows(old.rows[0][:last])) and _near(new.keys[0][:last].float(), old.keys[0][:last].float())
    if ratio == 2:
        assert all(torch.equal(a, b) for a, b in zip(new.open[0], old.open[0]))
    assert not bool(new.rows[0][16 // ratio:].any())


def test_several_conversations_in_one_round(quick, monkeypatch):
    f, text = _fixed(2, monkeypatch)
    pads = {name: torch.zeros((3, *t.shape), dtype=t.dtype) for name, t in f._mine().items()}
    monkeypatch.setattr(S.index, "serves", lambda c: True)
    f.share(3, pads.__getitem__)
    alone = {}
    pos, talk = torch.tensor([4, 5, 6, 9, 10, 11]), torch.tensor([2, 2, 2, 0, 0, 0])
    x, before = _made(6, H, seed=9), {2: 4, 0: 9}
    for who, at in before.items():                                  # what stands in front of the round, one conversation after the other
        f.turn_to(who)
        for k in range(at):
            f._compress(0, _made(1, H, seed=50 * who + k), S.Places(torch.tensor([k]), int(f.window.shape[1]), who), text.rope[True])
        alone[who] = [t[who].clone() for t in (pads["open", 0, "wkv"], pads["open", 0, "wgate"])]
    f.small = quick
    f._compress(0, x, S.Places(pos, int(f.window.shape[1]), talk), text.rope[True])
    for who in before:
        one, _ = _fixed(2, monkeypatch)
        mine = talk == who
        for t, was in zip(one.open[0], alone[who]):
            t.copy_(was)
        one._compress(0, x[mine], S.Places(pos[mine], int(one.window.shape[1])), text.rope[True])
        closed = [int(p) // 2 for p in pos[mine] if p % 2]
        assert _near(D.unpack_rows(pads["rows", 0][who, closed]), D.unpack_rows(one.rows[0][closed])) and _near(pads["keys", 0][who, closed].float(), one.keys[0][closed].float())
    assert not bool(pads["rows", 0][1].any()) and not bool(pads["open", 0, "wkv"][1].any())


def test_no_block_counts_on_another_ones_having_run(quick, monkeypatch):
    """The blocks of a launch run in any order: the other token of a group may be of the same round."""
    got = []
    for backwards in (0, 1):
        f, text = _fixed(2, monkeypatch)
        f.small = quick
        quick.lib.formhp_ds41_small_sim_backwards(backwards)
        try:
            f._compress(0, _made(6, H, seed=3), S.Places(torch.arange(10, 16), int(f.window.shape[1])), text.rope[True])
        finally:
            quick.lib.formhp_ds41_small_sim_backwards(0)
        got.append((f.rows[0].clone(), f.keys[0].view(torch.uint8).clone()))
    assert all(torch.equal(a, b) for a, b in zip(*got)) and bool(got[0][0][5:8].any(-1).all())


def test_the_queries_and_the_heads_weights(quick, monkeypatch):
    """What reaches the search is the torch form's, and the search is asked with it."""
    f, text = _fixed(2, monkeypatch)
    said = []
    monkeypatch.setattr(S.index, "pick", lambda c, l, q, w, *a, **k: (said.append((q.clone().float(), w.clone())), (torch.zeros(3, 12, dtype=torch.int64), None))[1])
    monkeypatch.setattr(S.index, "on", lambda: True), monkeypatch.setattr(S.index, "serves", lambda c: True)
    pos, x, qr = torch.tensor([40, 41, 42]), _made(3, H, seed=1), _made(3, 32, seed=2)
    places = S.Places(pos, int(f.window.shape[1]))
    for small in (None, quick):
        f.small = small
        f._select(0, x, qr, text.rope[True].at(pos), places.of(2)[1], 16, {"places": places})
    (q0, w0), (q1, w1) = said
    assert q1.shape == q0.shape == (3, HEADS, 128) and _near(q1, q0) and M._off(w1, w0) <= M.APART


class Card(torch.Tensor):
    """A tensor that says it is on a card."""

    is_cuda = property(lambda self: True)


def _balance(m, scale, base, eps=EPS):
    return D.V41Text.balance(types.SimpleNamespace(cfg=types.SimpleNamespace(hc=4, hc_iters=3, hc_eps=eps)), m, scale, base)


@pytest.mark.parametrize("tokens", [*range(1, 9), 13, 20])
def test_the_hyper_connections(sim, monkeypatch, tokens):
    """Every number of tokens a launch takes and two that take more of them (the drafter's for four conversations are twenty), streams of very different size, a balance that has something to do; and the rounds' own function asks for them."""
    d = 1284 if tokens <= 8 else 64
    h = _made(tokens, 4 * d, seed=1) * torch.logspace(-3, 3, tokens)[:, None]
    fn, scale, base = _made(24, 4 * d, seed=2) * 0.05, torch.tensor([0.3, -0.7, 1.9]), _made(24, seed=3)
    want = _balance((h @ fn.T) * torch.rsqrt(h.square().mean(-1, keepdim=True) + EPS), scale, base)
    asked = []
    monkeypatch.setattr(K, "SMALL", types.SimpleNamespace(folds=sim.folds, mixes=lambda h, *a: asked.append(1) or sim.mixes(h.as_subclass(torch.Tensor), *a)))
    got = K.mixes(h.as_subclass(Card), fn, scale, base, 4, 3, EPS, EPS)
    assert asked and all(a.shape == b.shape and torch.allclose(a, b, rtol=2e-4, atol=1e-6) for a, b in zip(got, want))


def test_other_hyper_connections_go_the_way_before(sim, monkeypatch):
    """More tokens than anybody asks for, streams in 16 bits, another number of rows: nothing is launched, and Triton's two are asked with the room between them."""
    d, said = 64, []
    monkeypatch.setattr(K, "SMALL", sim)
    monkeypatch.setattr(K, "mix_in", lambda h, fn, eps, out=None: said.append(tuple(out.shape)) or out)
    monkeypatch.setattr(K, "hc_mix", lambda m, scale, base, n, iters, eps, out=None: out)
    s, b = torch.ones(3), torch.zeros(24)
    for h, fn in ((_made(25, 4 * d), _made(24, 4 * d)), (_made(2, 4 * d).half(), _made(24, 4 * d)), (_made(2, 4 * d), _made(4 * d, 24).T)):
        assert not sim.folds(h, fn)
        K.mixes(h.as_subclass(Card), fn, s, b, 4, 3, EPS, EPS)
    assert said == [(25, 24), (2, 24), (2, 24)]


@pytest.mark.parametrize("what", ["dots", "squeeze", "ask", "pick", "norm", "mixes"])
def test_the_check_sees_a_wrong_kernel(quick, what):
    """One of the three does something else: a line names it, and torch goes on."""
    bad = types.SimpleNamespace(**vars(quick))
    if what == "dots":
        bad.dots = lambda x, w, w2: _dots(x, w2, w)
    elif what == "squeeze":
        bad.squeeze = lambda raw, norm, wk, kn, freq, *a: quick.squeeze(raw, norm, wk, kn, freq * 1.01, *a)
    elif what == "ask":
        bad.ask = lambda q, cs, heads: quick.ask(q, (cs[0], -cs[1]), heads)
    elif what == "pick":
        bad.pick = lambda s, bias, k, scale: quick.pick(s, bias * 3, k, scale)
    elif what == "mixes":
        bad.mixes = lambda h, fn, scale, base, *a: quick.mixes(h, fn, scale.flip(0), base, *a)
    else:
        bad.norm = lambda x, w, eps: quick.norm(x, w.flip(0), eps)
    why = M._wrong(bad, H, D.Rope(_config(2), True, "cpu").freq, EPS, torch.device("cpu"))
    assert {"dots": "products", "squeeze": "others", "ask": "queries", "pick": "other experts", "norm": "norm", "mixes": "hyper-connections"}[what] in why


@pytest.mark.parametrize("experts, k, tokens", [(384, 6, 5), (128, 6, 1), (41, 3, 4), (512, 6, 2), (6, 6, 1)])
def test_the_choice_of_experts(sim, experts, k, tokens):
    s, bias = _made(tokens, experts, seed=experts) * 5, _made(experts, seed=1) * 0.3
    s[0, 3] = s[0, 5] = 40.0                                         # two equal ones: the lower number first
    bias[3] = bias[5] = 0.0
    ids, w = sim.pick(s, bias, k, 1.5)
    p = torch.nn.functional.softplus(s).sqrt()
    order = torch.sort(p + bias, dim=-1, descending=True, stable=True).indices[:, :k]
    got = p.gather(1, order)
    assert torch.equal(ids, order) and M._off(w, got / got.sum(-1, keepdim=True) * 1.5) <= 1e-5
    assert ids[0, :2].tolist() == [3, 5]


def test_scores_that_are_no_numbers_are_nobodys_choice(sim):
    s, bias = _made(2, 64, seed=3), torch.zeros(64)
    s[0, 10], s[1] = float("nan"), float("nan")
    ids, w = sim.pick(s, bias, 6, 1.0)
    assert 10 not in ids[0].tolist() and bool(w[0].isfinite().all()) and ids[1].tolist() == [0, 1, 2, 3, 4, 5] and bool(w.isfinite().all())


@pytest.mark.parametrize("width", [1280, 64, 5120])
@pytest.mark.parametrize("half", [False, True])
def test_the_norm(sim, width, half):
    x, w = _made(3, width, seed=1) * 2, 1 + 0.1 * _made(width, seed=2)
    x = x.half() if half else x
    assert M._off(sim.norm(x, w, EPS), D.rms(x, w, EPS)) < 5e-4


def test_the_rounds_kernels_ask_them(quick, monkeypatch):
    """``deepseek_v41_kernels`` hands a card's rows over and keeps what they do not take."""
    from flliper.srt.models import deepseek_v41_kernels as K

    said = []
    monkeypatch.setattr(K, "SMALL", types.SimpleNamespace(scores=lambda x, w: said.append("scores") or "s", pick=lambda *a: said.append("pick") or "p", norm=lambda *a: said.append("norm") or "n"))
    card = types.SimpleNamespace(is_cuda=True, shape=(2, 8))
    assert (K.score(card, None), K.route(card, None, 2, 1.0), K.rms16(card, None, EPS)) == ("s", "p", "n") and said == ["scores", "pick", "norm"]


def test_rows_they_do_not_take_go_the_way_before(sim):
    x, w = _made(2, 66), _made(4, 66)
    assert sim.scores(x, w) is None and sim.scores(_made(2, 64).half(), _made(4, 64)) is None and sim.norm(x, w[0], EPS) is None
    assert sim.pick(_made(2, 600), _made(600), 6, 1.0) is None and sim.pick(_made(2, 4), _made(4), 6, 1.0) is None


def test_the_check_sees_a_group_with_another_conversations_token(quick):
    """43 is the first of its conversation in the round, and the row in front of it is 42 of the other one."""
    bad = types.SimpleNamespace(**vars(quick))
    bad.squeeze = lambda raw, norm, wk, kn, freq, pos, talk, *a: quick.squeeze(raw, norm, wk, kn, freq, pos, torch.ones_like(talk), *a)
    assert M._wrong(bad, H, D.Rope(_config(2), True, "cpu").freq, EPS, torch.device("cpu"))


@pytest.mark.parametrize("name, spoil, says", [("compressor.wgate", lambda w: w.double(), "float64"), ("compressor.wkv", lambda w: w.half(), ""), ("compressor.norm", lambda w: w.half(), "float16"), ("indexer.wk", lambda w: w.T.contiguous().T, "not in one piece"),
                                               ("indexer.weights_proj", lambda w: w[:8], "(8, 64)"), ("", None, "")])
def test_the_models_own_weights_are_looked_at_before_a_round_is_recorded(monkeypatch, name, spoil, says):
    _, text = _fixed(2, monkeypatch)
    get = text.get
    for way in ("get", "raw"):
        monkeypatch.setattr(text, way, lambda n: spoil(get(n)) if name and n.endswith(name + ".weight") else get(n))
    why = M._weights(text)
    assert (name in why and says in why) if says else why == ""


class Clock:
    """A card that needs ``slow`` us a product and a host that needs 5 us a launch of one and 400 for what is timed; what is timed takes the card 9 us where it has been waiting for nothing."""

    def __init__(self, monkeypatch, slow):
        self.host = self.card = 0.0
        me = self

        class Event:
            def __init__(self, enable_timing):
                assert enable_timing

            def record(self):
                self.at = me.card = max(me.card, me.host)

            def query(self):
                return self.at <= me.host

            def elapsed_time(self, other):
                return (other.at - self.at) / 1e3

        def mm(a, b, out):
            me.host += 5.0
            me.card = max(me.card, me.host) + slow

        def hold():
            me.host += 10.0
            me.card = max(me.card, me.host) + me.long

        self.long = 1300.0                                          # (what one launch of M.held keeps the card busy with)
        monkeypatch.setattr(M, "held", lambda device: hold)
        monkeypatch.setattr(torch.cuda, "Event", Event), monkeypatch.setattr(torch.cuda, "synchronize", lambda device: setattr(me, "host", max(me.host, me.card))), monkeypatch.setattr(torch, "mm", mm)

    def way(self, card):
        def launch():
            self.host += 400.0
            self.card = max(self.card, self.host if self.card <= self.host else self.card) + card
        return launch


def test_the_clock_reads_the_card_and_not_the_host(monkeypatch):
    """64 products of 12 us are enough of a lead or not: there are twice as many until the host is through first."""
    for slow in (30.0, 8.0, 6.0):
        c = Clock(monkeypatch, slow)
        assert M.card_times([c.way(9.0), c.way(23.0)], "cpu") == pytest.approx([9.0, 23.0])
    c, before = Clock(monkeypatch, 30.0), []
    with monkeypatch.context() as m:
        m.setattr(torch, "zeros", lambda *a, **k: pytest.fail("a card where nobody has multiplied by cuBLAS is not to begin with it"))
        assert M.card_times([c.way(9.0), c.way(23.0)], "cpu", ahead=lambda: before.append(1) or torch.mm(None, None, None)) == pytest.approx([9.0, 23.0]) and len(before) == 1 + 2 + 4 + 8 + 6 * 16


@pytest.mark.parametrize("own", [False, True])
def test_a_card_that_is_faster_than_the_host_is_held(monkeypatch, own):
    """Work the host needs as long for as the card, or longer, never puts it behind: 512 of them are as good as one, and then one long launch holds it. Without that there is no time, and an error says so."""
    c, before = Clock(monkeypatch, 5.0), []

    def short():                                                    # (the launches of a layer's experts: 60 us of the host, 20 of the card)
        before.append(1)
        c.host += 60.0
        c.card = max(c.card, c.host) + 20.0

    k = {"ahead": short} if own else {}
    assert M.card_times([c.way(9.0), c.way(23.0)], "cpu", **k) == pytest.approx([9.0, 23.0]) and len(before) == (2 * M.AHEAD_MOST - 1 if own else 0)
    c.long = 100.0                                                  # (a card that is through with it before the host's 400 us: there are more of them)
    assert M.card_times([c.way(9.0), c.way(23.0)], "cpu", **k) == pytest.approx([9.0, 23.0])
    c.long = 5.0
    with pytest.raises(RuntimeError, match="no time can be read"):
        M.card_times([c.way(9.0)], "cpu", **k)


def test_what_holds_a_card_is_one_launch_and_eight_bytes(monkeypatch):
    f = M.held("cpu")
    assert f.__self__.numel() == M.HELD == 2 ** 30 < 2 ** 31 and f.__self__.untyped_storage().nbytes() == 8, "torch makes several launches of a longer sum"
    monkeypatch.setattr(M, "HELD", 4096)
    was = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)                         # (the model's own while its weights are loaded)
    try:
        f = M.held("cpu")
        assert f.__self__.dtype == f().dtype == torch.float64 and float(f()) == 0.0, "another type than the number's own makes a copy of all of them"
    finally:
        torch.set_default_dtype(was)


def test_it_refuses_what_it_is_not_written_for(sim):
    with pytest.raises(ValueError):
        sim.dots(_made(2, 64).half(), _made(4, 64))
    with pytest.raises(RuntimeError, match="does not take"):
        sim.dots(_made(2, 66), _made(4, 66))
    t = types.SimpleNamespace(cfg=types.SimpleNamespace(rope_dim=32, index_dim=128, head_dim=512, hidden=5120, kv_sources=(0,), ratios=(2,)), device=torch.device("cpu"))
    assert M.fits(t) and M.of(t) is None


def test_the_library_knows_its_sources():
    assert set(M.sources()) == {"formhp_ds41_small.mk", "formhp_ds41_small.cu", "formhp_ds41_small.cuh"}
    assert M.library_path("sim") != M.library_path()


# ---- what stands in 32 bits has a post on the main card, by the loader's own rule
def _checkpoint(folder):
    """Two shards with the names a text model of two blocks has, F16 as shipped; -> {name: its tensor}"""
    import json

    from safetensors.torch import save_file

    half = lambda *shape: torch.ones(shape, dtype=torch.float16)  # noqa: E731
    first = {f"layers.{l}.{n}": t for l in (0, 1) for n, t in {"ffn.gate.weight": half(384, 640), "ffn.gate.bias": half(384), "attn_norm.weight": half(640), "attn.compressor.wkv.weight": half(256, 640),
                                                              "attn.wq_a.trellis": torch.ones(64, dtype=torch.int16), "attn.wq_a.suh": half(640), "ffn.experts.3.w1.suh": half(640)}.items()}
    second = {"mtp.0.ffn.gate.weight": half(128, 640), "norm.weight": half(640), "layers.1.hc_ffn_scale": torch.ones(4), "layers.1.engram.wkv.weight": half(1024, 640), "embed.weight": half(512, 640),
              "vision.patch.weight": half(640)}
    names = {}
    for file, some in (("model-1.safetensors", first), ("model-2.safetensors", second)):
        save_file(some, str(folder / file))
        names.update({n: file for n in some})
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": names}))
    return {**first, **second}


def test_the_plan_books_what_stands_in_32_bits_by_the_rule_the_loader_goes_by(tmp_path, monkeypatch):
    """MUTANT (every small tensor, whatever the loader leaves in 16 bits): memory nobody uses stays booked; MUTANT (a rule of the plan's own): the two part with the next change of one of them."""
    from flliper.srt import formhp_construct as FC
    from flliper.srt.models import deepseek_v41_server as server

    there = _checkpoint(tmp_path)
    monkeypatch.setattr(server, "WIDEN", 384 * 640)                             # (a block's Engram matrix is above it)
    monkeypatch.setattr(FC, "_DS41_WIDE", {})
    plain, booked = [n for n in there if not n.startswith(("embed.", "vision.")) and ".experts." not in n and n.rpartition(".")[2] not in ("trellis", "suh")], []
    for halves in ("1", "0"):
        monkeypatch.setenv(M.ENV_HALVES, halves)
        booked.append(FC.ds41_wide_mib(str(tmp_path)) * 2**20)
        assert booked[-1] == sum(2 * there[n].numel() for n in plain if server.stands_wide(n, there[n].numel(), there[n].dtype)) > 0
    assert booked[0] < booked[1] == sum(2 * there[n].numel() for n in plain if there[n].dtype == torch.float16 and there[n].numel() <= server.WIDEN)
    (tmp_path / "empty").mkdir()
    assert FC.ds41_wide_mib(str(tmp_path / "nowhere")) is None and FC.ds41_wide_mib(str(tmp_path / "empty")) is None


TEXT = dict(num_hidden_layers=40, sliding_window=128, head_dim=512, index_head_dim=128, hidden_size=5120, compress_ratios=[0, 0] + [2] * 18 + [1] * 20 + [0] * 3, kv_source_layer_ids=[2, 8, 14, 20],
            num_nextn_predict_layers=3, dspark_n_routed_experts=128, dspark_num_experts_per_tok=3, dspark_target_layer_ids=[37, 38, 39], vocab_size=129280, engram_layer_ids=[2, 20], engram_max_ngram_size=4,
            engram_n_heads=8, engram_head_dim=256, moe_intermediate_size=2304, num_experts_per_tok=6, num_attention_heads=64, q_lora_rank=1280, o_lora_rank=1024, o_groups=8)


def test_the_runtimes_post_is_the_sum_of_its_items(monkeypatch):
    """It was an older start's with another model, 361 MiB of it without a name. What stands there now has names, all of it, and what the loader no longer takes goes to the experts. MUTANTS (two dicts of items, of which the later
    one stands; the item for wider rounds put on top of the old sum): the names are there and nobody gains by them."""
    from flliper.srt import formhp_construct as FC
    from flliper.srt import formhp_loader_plan as LP
    from flliper.srt import formhp_model_geometry as MG
    from flliper.srt import formhp_plan as FP
    from flliper.srt.models import deepseek_v41_server as server

    monkeypatch.setattr(LP, "read_tensor_table", lambda d: []), monkeypatch.setattr(MG, "read_config", lambda d: {"text_config": TEXT}), monkeypatch.setattr(FC, "ds41_passes", lambda d: FC.DS41_PASSES_SEEN)
    monkeypatch.setattr(FP, "_MODEL_PROFILE", {}), monkeypatch.setattr(FC, "_is_deepseek_v41", lambda d: True)
    was = FP.FormHPPosts.measured_formb(mtp_gib=0.0, host_total_mib=32607, peer_total_mib=20480)

    def of(wide, talks=None):
        monkeypatch.setattr(FC, "ds41_wide_mib", lambda _d: wide)
        FC._ml5_plan_profile(FC.BootInputs(budgets_mib=(32607, 20480, 20480), card_names=("host", "peer1", "peer2"), drafter="mtp", model_dir="a model", seats=1, talks=talks))
        posts = FC._measure_posts_ds41(was, "a model")[0]
        named = {n: g * 1024 for n, g in FP.host_runtime_items_gib(posts).items()}
        return posts.host_runtime_gib * 1024, posts.host_runtime_gib * 1024 - sum(named.values()), named

    before, old, named = of(None, 4)                                            # (``old``: nobody's; how much depends on the items this start has, 361 MiB on the rig)
    more = server.wider_rounds_mib(TEXT, 4)
    beside_them = sum(named.get(n, 0.0) for n in (FC.DS41_DRAWS_ITEM, FC.DS41_TWOS_ITEM, FC.DS41_READS_ITEM))
    assert old > 50 and before == pytest.approx(was.host_runtime_gib * 1024 + more + beside_them) and named[FC.DS41_ROUNDS_ITEM] == more and FC.DS41_WIDE_ITEM not in named, "a checkpoint nobody can read: as it was"
    monkeypatch.setenv(server.ENV_PIECE, "1")
    beside = server.beside_mib(TEXT)
    assert 30 < beside < 34, "cuBLAS has its memory on three streams, 8.1 MiB each"
    for wide in (192.0, 2.0):
        now, rest, named = of(wide, 4)
        assert rest == pytest.approx(0) and named[FC.DS41_WIDE_ITEM] == wide and named[FC.DS41_BESIDE_ITEM] == pytest.approx(beside) and named[FC.DS41_ROUNDS_ITEM] == more
        assert before - now == pytest.approx(old - wide - beside)
    monkeypatch.setenv(server.ENV_PIECE, "0")
    assert of(2.0, 4)[0] - now == pytest.approx(server.OWN_BLOCKS_MIB), "a block of its own for every weight has a price"


@pytest.mark.parametrize("halves", ["1", "0"])
def test_the_weights_stand_one_behind_the_other_in_one_piece_of_memory(tmp_path, monkeypatch, halves):
    """Whatever order they come in, each with its own values and type, as far apart as torch's blocks and nowhere on another. MUTANT (the piece as large as the files' bytes): what is widened has no place in it."""
    from flliper.srt.models import deepseek_v41_server as server

    there = _checkpoint(tmp_path)
    monkeypatch.setattr(server, "WIDEN", 384 * 640), monkeypatch.setenv(M.ENV_HALVES, halves)
    for i, t in enumerate(there.values()):
        t.copy_(torch.randint(-900, 900, t.shape, generator=torch.Generator().manual_seed(i)))
    mine = {n: t for n, t in there.items() if not n.startswith(("embed.", "vision.")) and ".experts." not in n}
    t = server._Trunk(types.SimpleNamespace(), torch.device("cpu"))
    t.room(str(tmp_path))
    for n in sorted(mine, key=lambda n: n[::-1]):
        t.put(n, mine[n])
    stand = {**t.plain, **{f"{b}.{p}": v for b, parts in t.packed.items() for p, v in parts.items()}}
    assert set(stand) == set(mine) and t.beside == 0 and t._taken == t.piece.numel() == sum(-(-v.nbytes // 512) * 512 for v in stand.values())
    ends = 0
    for n, v in sorted(stand.items(), key=lambda x: x[1].data_ptr()):
        at = v.data_ptr() - t.piece.data_ptr()
        assert at % 512 == 0 and at >= ends and v.is_contiguous() and v.shape == mine[n].shape and torch.equal(v, mine[n].to(v.dtype)), n
        assert v.dtype == (torch.float32 if server.stands_wide(n, v.numel(), mine[n].dtype) and n in t.plain else mine[n].dtype), n
        ends = at + v.nbytes
    was = t.piece.clone()
    t.put("nobody.said.so.weight", torch.full((9,), 7.0))
    assert t.beside == 1 and torch.equal(t.piece, was) and t.plain["nobody.said.so.weight"].tolist() == [7.0] * 9, "what the headers did not say has a block of its own"


def test_without_the_piece_each_weight_has_a_block_of_its_own(tmp_path, monkeypatch, caplog):
    from flliper.srt.models import deepseek_v41_server as server

    there = _checkpoint(tmp_path)
    t = server._Trunk(types.SimpleNamespace(), torch.device("cpu"))
    with caplog.at_level("WARNING", logger=server.logger.name):
        t.room(str(tmp_path / "nowhere"))
    assert t.piece is None and len([r for r in caplog.records if "say no sizes" in r.getMessage()]) == 1
    monkeypatch.setenv(server.ENV_PIECE, "0")
    t.room(str(tmp_path))
    for n in ("layers.0.ffn.gate.weight", "layers.1.ffn.gate.weight"):
        t.put(n, there[n])
    assert t.piece is None and t.beside == 0 and len({v.untyped_storage().data_ptr() for v in t.plain.values()}) == 2
