# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223 (v100): the verify round of requests with a temperature draws one token a target row (kernels/ops/sampling/row_sampler, speculative/formhp_row_sampler) and accepts like a
temperature-0 round.

THE METAL (trace of 23.12., operation 16783d42a4, temperature 1.0, top_p 1.0, min_p 0.005, one session, 59 rounds): the selection took 477 us a round -- softmax 51, top-k 8, top-p 315
although it filters nothing at 1.0 (flashinfer 0.7.0 runs its three radix passes all the same), min_p and small kernels 28, accept and draw 48.

The kernels run here in Triton's interpreter: the same code as on the card.

  * the token of every row = the float64 reference's, for every filter alone and together, ties, masked tokens, rows of every length;
  * the kept tokens = the tree's own independent rule (formhp_sampler_parity.reference_probs);
  * "accept a draft exactly when the row drew it" has the target-only accept's distribution: the accepted length and the last token, counted;
  * a mixed batch: every row by its own request; a temperature-0 row gives torch.argmax's token;
  * eagle_sample: takes the draws, calls none of the filter kernels, draws once from the round's random source; the ways back; nothing is decided inside a recording;
  * the self-test sees a wrong kernel, turns the way off and says so;
  * all four kernels compile for the 5090 without spilling."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

import ast
import logging
import os
import subprocess
import sys
import textwrap
import types

os.environ["TRITON_INTERPRET"] = "1"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.kernels.ops.sampling import row_sampler as K
from flliper.srt import formhp_selftest_report as rep
from flliper.srt.speculative import eagle_utils as eu
from flliper.srt.speculative import formhp_row_sampler as rs
from flliper.srt.speculative import formhp_sampler_parity as sp

ALL = 1 << 30
_PY = os.pathsep.join(p for p in (os.path.join(os.path.dirname(rs.__file__), "..", "..", ".."), os.environ.get("PYTHONPATH", "")) if p)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(rs.ENV, raising=False)
    rs.reset_for_tests()
    yield
    rs.reset_for_tests()


def _params(rows):
    t = lambda i, dt: torch.tensor([r[i] for r in rows], dtype=dt)                                                # noqa: E731
    return t(0, torch.float32), t(1, torch.int32), t(2, torch.float32), t(3, torch.float32)


def _grid(n, seed=9):
    u = torch.rand(n, generator=torch.Generator().manual_seed(seed))
    u[0], u[-1] = 0.0, 1.0 - 2.0 ** -24
    return u


# -- one row, one token ---------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("vocab", [5, 4096, 4097, 3 * 4096 + 17])
def test_every_kind_of_request_draws_the_references_token(vocab):
    """The last chunk full, one logit long, and a row shorter than a chunk."""
    cases = list(rs.CASES) + [(1.0, 2, 1.0, 0.0), (1.0, vocab - 1, 1.0, 0.0), (1.0, vocab, 0.999, 0.0), (0.9, 0, 0.05, 0.0), (1.0, ALL, 1.0, 1.0), (2.5, 7, 0.4, 0.3)]
    n, w = len(cases), 3
    lg, u = rs._rows(vocab, n * w, 3) if vocab >= 24 else torch.randn(n * w, vocab, generator=torch.Generator().manual_seed(3)) * 3, _grid(n * w)
    t, k, p, m = _params(cases)
    want, near = rs.reference(lg, t, k, p, m, u, w)
    got = K.draw(lg, t.view(-1, 1), k, p, m, u, w)
    assert got.dtype == torch.int64 and rs.verdict(got, want, near) == (0, 0)


def test_the_reference_keeps_what_the_trees_own_rule_keeps():
    """formhp_sampler_parity.reference_probs: a per-token predicate, no sort, no cumulative sum shared with either side here. Sweeping u over a row's mass visits exactly its tokens."""
    v = 60
    lg = torch.randn(1, v, generator=torch.Generator().manual_seed(8)) * 2.0
    lg[0, [4, 9, 30]] = lg[0].max() + 0.5                                                                             # a tie at the top
    lg[0, 11] = lg[0, 12]                                                                                           # and one further down
    for t, k, p, m in ((0.7, ALL, 1.0, 0.005), (1.0, 2, 1.0, 0.0), (1.0, 20, 0.8, 0.0), (0.8, ALL, 0.6, 0.05), (1.3, 45, 0.97, 0.2)):
        want = sp.reference_probs(lg[0], t, min(k, v), p, m, flashinfer_minp_order=True)
        u = (torch.arange(128, dtype=torch.float32) + 0.5) / 128
        got = K.draw(lg.expand(128, v).contiguous(), *_params([(t, k, p, m)]), u, 128)
        share = torch.bincount(got, minlength=v).double() / 128
        assert float((share - want).abs().max()) < 1.0 / 128 + 1e-6, (t, k, p, m)
        assert set(torch.nonzero(share)[:, 0].tolist()) <= set(torch.nonzero(want)[:, 0].tolist())


def test_masked_tokens_are_never_drawn_and_a_row_without_any_gives_a_token_in_range():
    v = 4096 + 9
    lg = torch.full((4, v), -float("inf"))
    lg[0, 4100], lg[1, 3], lg[1, 4099] = 2.0, 1.0, 1.0                                                              # one token left; two, a chunk apart; none; none (NaN)
    lg[3] = float("nan")
    for k, p, m in ((ALL, 1.0, 0.0), (40, 0.9, 0.005)):
        got = [K.draw(lg, *_params([(1.0, k, p, m)]), torch.full((4,), q), 4).tolist() for q in (0.0, 0.49, 0.51, 1.0 - 2.0 ** -24)]
        assert [g[0] for g in got] == [4100] * 4 and [g[1] for g in got] == [3, 3, 4099, 4099]
        assert all(0 <= x < v for g in got for x in g)


def test_a_temperature_0_row_in_a_mixed_batch_is_argmax_even_on_a_tie():
    lg = rs._rows(5000, 6, 4)
    lg[2, 4321] = lg[2, 77] = lg[2].max() + 1.0
    got = K.draw(lg, *_params([(1.0, 1, 1.0, 0.005), (1.0, ALL, 1.0, 0.005)]), torch.full((6,), 0.999), 3)
    assert got[:3].tolist() == torch.argmax(lg[:3], -1).tolist() and int(got[2]) == 77


def test_dtypes_strides_and_what_is_refused(monkeypatch):
    lg = rs._rows(5000, 4, 6)
    one, u = _params([(0.8, ALL, 1.0, 0.005)]), _grid(4)
    wide = torch.full((4, 5120), 99.0)
    wide[:, :5000] = lg
    assert torch.equal(K.draw(wide[:, :5000], *one, u, 4), K.draw(lg, *one, u, 4))                                   # a row buffer wider than the vocabulary
    b = lg.to(torch.bfloat16)
    want, near = rs.reference(b.float(), *one, u, 4)
    assert rs.verdict(K.draw(b, *one, u, 4), want, near)[0] == 0
    assert "dtype" in K.fits(lg.double()) and "rows" in K.fits(lg.t()) and "rows" in K.fits(lg[0])
    for bad in (lambda: K.draw(lg, *one, u, 3), lambda: K.draw(lg, *one, u[:3], 4), lambda: K.draw(lg, *_params([(1.0, 1, 1.0, 0.0)] * 2), u, 4)):
        with pytest.raises(ValueError):
            bad()
    monkeypatch.delenv("TRITON_INTERPRET")
    assert K.fits(lg) == "not on the card"


# -- the accept -------------------------------------------------------------------------------------------------------------------------------------------------
def _greedy_accept(**kw):
    """``verify_tree_greedy``'s rule for a chain: the drafts that equal their row's token, then the first row's that does not."""
    cand, y = kw["candidates"], kw["target_predict"]
    bs, w = cand.shape
    for b in range(bs):
        n = 0
        while n < w - 1 and int(cand[b, n + 1]) == int(y[b, n]):
            n += 1
        kw["accept_token_num"][b] = n
        kw["accept_index"][b, : n + 1] = torch.arange(n + 1) + b * w
        kw["predicts"][b * w: b * w + n + 1] = y[b, : n + 1].to(kw["predicts"].dtype)
    return kw["predicts"], kw["accept_index"], kw["accept_token_num"]


def test_accepting_what_the_row_drew_is_the_target_only_accept():
    """The rule by counting: 2000 rounds of three rows over nine tokens. The accepted length and the token behind it against the exact probabilities: p1(d1) p2(d2) ..., then p without the draft."""
    n, w, v = 2000, 3, 9
    rows = torch.randn(w, v, generator=torch.Generator().manual_seed(21)) * 1.5
    drafts = [int(rows[0].argmax()), int(rows[1].topk(2).indices[1])]
    param = (0.9, ALL, 1.0, 0.08)
    p = torch.stack([sp.reference_probs(rows[i], *param, flashinfer_minp_order=True) for i in range(w)])
    want = torch.zeros(w, v, dtype=torch.float64)                                                                   # [accepted, last token]
    alive = 1.0
    for i in range(w):
        for t in range(v):
            if i == w - 1 or t != drafts[i]:
                want[i, t] = alive * float(p[i, t])
        if i < w - 1:
            alive *= float(p[i, drafts[i]])
    assert abs(float(want.sum()) - 1.0) < 1e-9
    u = torch.rand(n * w, generator=torch.Generator().manual_seed(4))
    y = torch.cat([K.draw(rows.repeat(500, 1), *_params([param] * 500), u[a: a + 500 * w], w) for a in range(0, n * w, 500 * w)]).view(n, w)
    cand = torch.tensor([[0] + drafts]).repeat(n, 1)
    pred, _, num = _greedy_accept(predicts=torch.zeros(n * w, dtype=torch.int32), accept_index=torch.full((n, w), -1, dtype=torch.int32), accept_token_num=torch.zeros(n, dtype=torch.int32),
                                  candidates=cand, target_predict=y)
    last = pred.view(n, w)[torch.arange(n), num.long()].long()
    seen = torch.zeros(w, v, dtype=torch.float64).index_put_((num.long(), last), torch.ones(n, dtype=torch.float64), accumulate=True)
    assert float(seen[want == 0].sum()) == 0                                                                        # nothing outside the kept tokens, no rejected draft again
    e = n * want[want > 0]
    chi = float(((seen[want > 0] - e) ** 2 / e).sum())
    dof = int((want > 0).sum()) - 1
    assert chi < dof + 4.0 * (2 * dof) ** 0.5, (chi, dof)


# -- eagle_sample ------------------------------------------------------------------------------------------------------------------------------------------------
W = 4


@pytest.fixture
def world(monkeypatch):
    """The verify round's function on the CPU: the row sampler in the interpreter, a chain's greedy accept, and filter kernels that must not be called."""
    from flliper.srt import distributed, runtime_context
    from flliper.srt.layers import dp_attention

    args = types.SimpleNamespace(speculative_use_rejection_sampling=False, speculative_accept_threshold_single=1.0, speculative_accept_threshold_acc=1.0, determinism_logits_dump_dir=None,
                                 sampling_backend="flashinfer")
    monkeypatch.setattr(eu, "_is_cpu", False)
    monkeypatch.setattr(runtime_context, "get_server_args", lambda: args)
    monkeypatch.setattr(dp_attention, "is_dp_attention_enabled", lambda: False)
    monkeypatch.setattr(distributed, "get_tp_group", lambda: types.SimpleNamespace(world_size=1, rank_in_group=0))
    e = types.SimpleNamespace(args=args, filters=[], drawn=0)
    m = types.ModuleType("sgl_kernel")
    m.top_k_renorm_prob = lambda x, k: (e.filters.append("top_k"), x)[1]
    m.top_p_renorm_prob = lambda x, k: (e.filters.append("top_p"), x)[1]

    def tree(**kw):
        e.filters.append("coins")
        kw["predicts"].zero_(), kw["accept_token_num"].zero_()

    m.tree_speculative_sampling_target_only = tree
    monkeypatch.setitem(sys.modules, "sgl_kernel", m)
    monkeypatch.setattr(eu, "verify_tree_greedy_func", lambda topk=-1, **kw: _greedy_accept(**{("target_predict" if k == "target_predict" else k): x for k, x in kw.items()}))
    coins = eu._verify_coins

    def counted(**kw):
        e.drawn += 1
        e.coins = coins(**kw)
        return e.coins

    monkeypatch.setattr(eu, "_verify_coins", counted)
    return e


MIXED = [(1.0, ALL, 1.0, 0.005), (0.7, ALL, 0.9, 0.0), (1.0, 1, 1.0, 0.0), (0.8, 40, 0.95, 0.05)]


def _round(rows, lg, drafts, seed=None, greedy=False):
    bs = len(rows)
    t, k, p, m = _params(rows)
    si = types.SimpleNamespace(is_all_greedy=greedy, sampling_seed=seed, acc_additive_penalties=None, acc_scaling_penalties=None, logit_bias=None, has_custom_logit_processor=False,
                               temperatures=t.view(-1, 1), top_ks=k, top_ps=p, min_ps=m)
    vi = types.SimpleNamespace(draft_token=drafts.reshape(-1), draft_token_num=W, max_tree_depth=W, tree_topk=1, draft_probs=None, grammar=None, retrieve_index=None, retrieve_next_token=None,
                               retrieve_next_sibling=None)
    batch = types.SimpleNamespace(device="cpu", forward_mode=types.SimpleNamespace(is_idle=lambda: False), seq_lens=torch.full((bs,), 50, dtype=torch.int64), sampling_info=si)
    return eu.eagle_sample(vi, batch, types.SimpleNamespace(next_token_logits=lg.clone()), None)


def _drafts(lg, bs):
    d = lg.argmax(-1).view(bs, W)
    return torch.cat([torch.zeros(bs, 1, dtype=torch.int64), d[:, :-1]], 1)                                          # the most likely token of every row, as a good drafter


def test_a_round_draws_its_rows_and_calls_no_filter_kernel(world, monkeypatch):
    monkeypatch.setattr(rs, "selftest", lambda device, vocab: (True, "stand-in"))
    lg = rs._rows(5000, len(MIXED) * W, 12)
    drafts = _drafts(lg, len(MIXED))
    pred, lens, index = _round(MIXED, lg, drafts)
    assert world.filters == [] and world.drawn == 1
    want, near = rs.reference(lg, *_params(MIXED), world.coins[0].reshape(-1), W)
    assert float(near.min()) > rs.CLOSE
    y = want.view(len(MIXED), W)
    for b in range(len(MIXED)):
        n = next((i for i in range(W - 1) if int(y[b, i]) != int(drafts[b, i + 1])), W - 1)
        assert int(lens[b]) == n + 1 and pred.view(-1, W)[b, : n + 1].tolist() == y[b, : n + 1].tolist()
        assert index[b].tolist() == [b * W + i for i in range(n + 1)] + [-1] * (W - 1 - n)
    assert int(lens[2]) == W                                                                                        # the temperature-0 row: argmax, the drafter's token every time


def test_a_requests_seed_replays_its_tokens(world, monkeypatch):
    monkeypatch.setattr(rs, "selftest", lambda device, vocab: (True, "stand-in"))
    lg = rs._rows(5000, 2 * W, 13)
    seed = torch.tensor([7, 8], dtype=torch.int64)
    a, b = _round(MIXED[:2], lg, _drafts(lg, 2), seed=seed), _round(MIXED[:2], lg, _drafts(lg, 2), seed=seed)
    assert all(torch.equal(x, y) for x, y in zip(a, b)) and torch.equal(world.coins[0], eu._seeded_verify_coins(sampling_seed=seed, seq_lens=torch.full((2,), 50), draft_token_num=W,
                                                                                                                       device="cpu")[0])


def test_the_ways_back_and_the_greedy_round(world, monkeypatch):
    monkeypatch.setattr(rs, "selftest", lambda device, vocab: (True, "stand-in"))
    lg = rs._rows(5000, W, 14)
    d = _drafts(lg, 1)
    _round(MIXED[:1], lg, d, greedy=True)
    assert world.filters == [] and world.drawn == 0                                                                 # a round of temperature-0 requests: argmax, nothing drawn
    for change in (lambda: monkeypatch.setenv(rs.ENV, "0"), lambda: setattr(world.args, "speculative_accept_threshold_acc", 0.3),
                   lambda: setattr(world.args, "speculative_accept_threshold_single", 0.5), lambda: monkeypatch.setattr(rs, "selftest", lambda device, vocab: (False, "stand-in"))):
        world.filters.clear(), rs.reset_for_tests()
        change()
        _round(MIXED[:1], lg, d)
        assert world.filters == ["top_k", "top_p", "coins"], change
        monkeypatch.delenv(rs.ENV, raising=False)
        world.args.speculative_accept_threshold_acc = world.args.speculative_accept_threshold_single = 1.0
    rs.reset_for_tests()
    monkeypatch.setattr(rs, "selftest", lambda device, vocab: (True, "stand-in"))
    si = types.SimpleNamespace(**dict(zip(("temperatures", "top_ks", "top_ps", "min_ps"), _params(MIXED[:1]))))
    assert rs.takes(lg, si, world.args)
    world.args.speculative_use_rejection_sampling = True                                                            # the draft's own distribution is part of that accept
    assert not rs.takes(lg, si, world.args)


def test_nothing_is_decided_inside_a_recording(monkeypatch):
    calls = []
    monkeypatch.setattr(rs, "selftest", lambda device, vocab: (calls.append((str(device), vocab)), (True, "stand-in"))[1])
    monkeypatch.setattr(rs, "card_us", lambda *a: 1.0)
    monkeypatch.setattr(K, "fits", lambda l: None)
    recording = [True]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: recording[0])
    lg = types.SimpleNamespace(device=torch.device("cuda", 0), shape=(4, 131072))
    si = types.SimpleNamespace(**dict(zip(("temperatures", "top_ks", "top_ps", "min_ps"), _params(MIXED[:1]))))
    assert not rs.takes(lg, si, types.SimpleNamespace()) and calls == [] and rs.decided(lg.device, 131072) is None
    recording[0] = False
    assert rs.takes(lg, si, types.SimpleNamespace()) and calls == [("cuda:0", 131072)]
    recording[0] = True
    assert rs.takes(lg, si, types.SimpleNamespace()) and len(calls) == 1                                             # decided: a recording takes it
    si.min_ps = None
    assert not rs.takes(lg, si, types.SimpleNamespace())


def test_the_recorded_rounds_key_and_its_statics_are_what_they_were():
    """One recording a width: the parameters stay data (formhp_mtp_cxx_tail copies them into the recording's own tensors)."""
    from flliper.srt.speculative import formhp_mtp_cxx_tail as mt

    assert mt.SAMPLING_TENSORS == ("temperatures", "top_ks", "top_ps", "min_ps")


# -- the self-test -----------------------------------------------------------------------------------------------------------------------------------------------
def test_the_selftest_passes_and_a_wrong_kernel_turns_the_way_off(monkeypatch):
    ok, why = rs.selftest("cpu", 4096 + 300, seeds=1)
    assert ok and "32 rows" in why, why
    draw = K.draw
    wrong = {
        "min_p not read": lambda l, t, k, p, m, u, w: draw(l, t, k, p, torch.zeros_like(m), u, w),
        "top_p not read": lambda l, t, k, p, m, u, w: draw(l, t, k, torch.ones_like(p), m, u, w),
        "top_k not read": lambda l, t, k, p, m, u, w: draw(l, t, torch.where(k == 1, k, -1), p, m, u, w),
        "the neighbour's temperature": lambda l, t, k, p, m, u, w: draw(l, t.roll(1), k, p, m, u, w),
        "random numbers not read": lambda l, t, k, p, m, u, w: draw(l, t, k, p, m, torch.full_like(u, 0.5), w),
    }
    for name, f in wrong.items():
        monkeypatch.setattr(K, "draw", f)
        ok, why = rs.selftest("cpu", 4096 + 300, seeds=1)
        assert not ok, name
    tally = rep.SelfTestTally()
    monkeypatch.setattr(logging.getLogger("flliper"), "level", logging.INFO)
    logging.getLogger("flliper").manager._clear_cache()
    logging.getLogger("flliper").addHandler(tally)
    try:
        assert rs._decide(torch.device("cpu"), 4096 + 300) is False and rs.decided("cpu", 4096 + 300) is False
        rs.reset_for_tests()
        monkeypatch.setattr(K, "draw", draw)
        assert rs._decide(torch.device("cpu"), 4096 + 300) is True
    finally:
        logging.getLogger("flliper").removeHandler(tally)
    assert {k[0] for k in tally.off} == {"FORMHP-ROW-SAMPLER"} and "FORMHP-ROW-SAMPLER" in tally.passed


def test_the_cards_part_of_the_selftest_records_for_this_thread_on_a_stream_of_its_own(monkeypatch):
    """Stand-ins for the card's graph, streams and events around the REAL kernels: what is recorded is replayed, a recording that draws something else is found, and the time is one draw's."""
    from flliper.srt.layers.attention import formhp_commit_graph as cg

    log, spoil = [], [0]

    class Stream:
        def __init__(self, name):
            self.name = name

        def wait_stream(self, other):
            log.append(f"{self.name} waits for {other.name}")

    main, side = Stream("main"), Stream("side")

    class Graph:
        def capture_begin(self, pool=None, capture_error_mode="global"):
            log.append(f"record {capture_error_mode}")

        def capture_end(self):
            log.append("end")

        def replay(self):
            log.append("replay")

    class Event:
        clock = 0.0

        def __init__(self, enable_timing=False):
            assert enable_timing

        def record(self):
            Event.clock += 0.08                                                                                      # 80 us between two marks
            self.t = Event.clock

        def synchronize(self):
            log.append("sync")

        def elapsed_time(self, other):
            return other.t - self.t

    import contextlib

    monkeypatch.setattr(cg, "private_capture_stream", lambda dev: side)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: main)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(torch.cuda, "Event", Event)

    class Card:                                                                                                      # a device that says "cuda" and keeps its tensors on the host
        type, index = "cuda", 0

    real = torch.Tensor.to
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *a, **kw: self if a and isinstance(a[0], Card) else real(self, *a, **kw))
    monkeypatch.setattr(rs.torch, "device", lambda d: d)
    draw = K.draw

    def recorded_differs(l, t, k, p, m, u, w):
        out = draw(l, t, k, p, m, u, w)
        return out + spoil[0] if log and log[-1].startswith("record") else out

    monkeypatch.setattr(K, "draw", recorded_differs)
    ok, why = rs.selftest(Card(), 4096 + 300, seeds=1)
    assert ok, why
    assert log == ["side waits for main", "record thread_local", "end", "main waits for side", "replay"]
    log.clear()
    assert rs.card_us(Card(), 4096 + 300, 4, calls=8, turns=2) == pytest.approx(10.0)                              # 80 us a replay of eight draws
    assert log.count("replay") == log.count("sync") == 3 and log.count("record thread_local") == 1
    log.clear()
    spoil[0] = 1
    ok, why = rs.selftest(Card(), 4096 + 300, seeds=1)
    assert not ok and "recorded pass" in why


_COMPILE = textwrap.dedent(
    """
    import contextlib, torch, triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from flliper.kernels.ops.sampling import row_sampler as K
    from flliper.test import triton_compile_check as tcc
    K.fits = lambda l: None
    names, out = ("_chunk_max_kernel", "_row_cut_kernel", "_chunk_mass_kernel", "_row_draw_kernel"), []
    with contextlib.ExitStack() as st:
        recs = [st.enter_context(tcc.capture(K, n)) for n in names]
        for rows in (4, 32):
            n = rows // 4
            K.draw(torch.empty(rows, 131072), torch.ones(n, 1), torch.ones(n, dtype=torch.int32), torch.ones(n), torch.zeros(n), torch.zeros(n, 4), 4)
    for n, rec in zip(names, recs):
        for ln in rec:
            sig, cx, attrs, opts, key = tcc._signature(ln)
            ptx = triton.compile(ASTSource(fn=ln.fn, signature=sig, constexprs=cx, attrs=attrs), target=GPUTarget("cuda", 120, 32), options=opts).asm["ptx"]
            out.append((n, "__local_depot" in ptx, ptx.count("ld.global") > 0))
    print("RES", out)
    """
)


def test_every_kernel_compiles_for_the_5090_without_spilling():
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    p = subprocess.run([sys.executable, "-c", _COMPILE], env=env, capture_output=True, text=True, timeout=1800)
    line = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert line, p.stdout[-1500:] + p.stderr[-2500:]
    got = ast.literal_eval(line[0][4:])
    assert len(got) == 8 and all(not depot and loads for _n, depot, loads in got), got
