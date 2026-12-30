# SPDX-License-Identifier: Apache-2.0
"""DS41 DRAFT METER (models/deepseek_v41_meter): what it says of made-up rows is what a plain count in fp64 says, under every filter; the rows it holds against each other are the ones the drafts came from, with one conversation and with
several; and no token of an answer is another one while it looks."""

from __future__ import annotations

import contextlib
import inspect
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

import test_deepseek_v41_ahead_1227 as AH
import test_deepseek_v41_together_1228 as TO
from test_deepseek_v41_ahead_1227 import _nobody_owes_the_next_test_a_row, text_of, toy  # noqa: F401
from test_deepseek_v41_step_1227 import first_of_equals, torch_forms  # noqa: F401

from flliper.srt.models import deepseek_v41_ahead as A
from flliper.srt.models import deepseek_v41_meter as M
from flliper.srt.models import deepseek_v41_server as S
from flliper.srt.models.deepseek_v41_dspark import Drafter

B, VOCAB = 5, 40


def _plain(logits, t, k, p, m):
    """The same distribution, token by token."""
    x = torch.softmax(logits.double() / t, -1)
    order, kept, run = sorted(range(len(x)), key=lambda i: -float(x[i])), [], 0.0
    for n, i in enumerate(order):
        if n and (0 < k <= n or p < 1.0 and run >= p or float(x[i]) < m * float(x[order[0]])):
            break
        kept.append(i)
        run += float(x[i])
    out = torch.zeros_like(x)
    out[kept] = x[kept]
    return out / out.sum()


@pytest.mark.parametrize("t,k,p,m", [(1.0, -1, 1.0, 0.0), (0.6, -1, 1.0, 0.0), (1.0, 7, 1.0, 0.0), (1.3, -1, 0.8, 0.0), (1.0, -1, 1.0, 0.1), (0.8, 12, 0.9, 0.05)])
def test_the_sums_are_those_of_a_plain_count(t, k, p, m):
    g = torch.Generator().manual_seed(int(100 * t) + k)
    meter, want, many = M.Meter(3, B, VOCAB, "cpu"), torch.zeros(B, len(M.NAMES), dtype=torch.float64), [0] * B
    for r in range(60):
        talks, parts, rows, best, first = [(r + j) % 3 for j in range(1 + r % 3)], [], [], [], 0
        for talk in talks:
            n = r % (B + 1)
            target = torch.randn((n + 1, VOCAB), generator=g) * 2.5
            q = torch.cat([target[:n] + torch.randn((n, VOCAB), generator=g) * 0.8, torch.randn((B - n, VOCAB), generator=g)])
            for i in range(B):
                if r % 2:
                    meter.keep(i, q[i][None], talk)
                else:
                    meter.keep(i, torch.stack([q[i], q[i]]), torch.tensor([talk, talk]))
            tokens, sure = [3] + q[:n].argmax(-1).tolist(), torch.rand(B, generator=g).tolist()
            named = [int(torch.multinomial(_plain(row, t, k, p, m), 1, generator=g)) for row in target]
            stands = True
            for i in range(n):
                if not stands:
                    break
                x, pp, qq = tokens[i + 1], _plain(target[i], t, k, p, m), _plain(q[i], t, k, p, m)
                a, b = float(pp[x]), float(torch.minimum(pp, qq).sum())
                c = [float(torch.minimum(pp, _plain(q[i], t * s, k, p, m)).sum()) for s in M.SHARP]
                stands = named[i] == x
                want[i] += torch.tensor([float(stands), a, b, *c, a if float(qq.max()) >= sure[i] else b, max(a, b, *c), sure[i], 1.0], dtype=torch.float64)
                many[i] += 1
            rows.append(target), best.extend(named), parts.append((talk, first, tokens, sure))
            first += n + 1
        n = first
        meter.look(torch.cat(rows), torch.tensor(best), parts, (torch.full((n,), t), torch.full((n,), k), torch.full((n,), p), torch.full((n,), m), k > 0 or p < 1 or m > 0))
    assert meter.many.tolist() == many and many[0] > 60 and many[2] > 0
    assert torch.allclose(meter.sums, want, atol=2e-3, rtol=0), (meter.sums - want).abs().max()
    rows = sum(many)
    stood, a, b = (float(want[:, i].sum()) / rows for i in range(3))
    assert abs(stood - a) < 5 * (a * (1 - a) / rows) ** 0.5 + 1e-3                  # (as often as p says)
    line = meter.said()
    assert f"all {rows} rows: stood {stood:.3f}, A {a:.3f}, B {b:.3f}" in line and "right 1.000" in line and meter.said() == ""


def test_a_request_of_temperature_0_is_not_counted():
    meter = M.Meter(1, B, VOCAB, "cpu")
    meter.look(torch.zeros((2, VOCAB)), torch.zeros(2, dtype=torch.int64), [(0, 0, [1, 0], [0.5] * B)], (torch.ones(2), torch.ones(2, dtype=torch.int64), torch.ones(2), torch.zeros(2), True))
    assert meter.rounds == 1 and meter.said() == ""


def test_what_comes_out_of_the_text_is_no_draft_of_the_drafter_s(monkeypatch):
    monkeypatch.setenv(M.ENV, "1")
    got, who = [], lambda talk: types.SimpleNamespace(st=types.SimpleNamespace(talk=talk), sure=[0.5] * 7, own=0, match=0)
    parts = [A.Part(who(k), 9, list(range(8)), None, 8 * k) for k in range(2)]
    parts[0].own, parts[1].own = 5, 0
    m = types.SimpleNamespace(draft_meter=types.SimpleNamespace(looks=M.Meter.looks, look=lambda _l, _b, parts, f: got.append((parts, f)), seen=None), round_logits=None, round_best=None, _beside=None)
    me = types.SimpleNamespace(m=m, hooks=types.SimpleNamespace(filters=lambda n: (n,)))
    A.Ahead._looked(me, parts, 16)["look"]()
    assert [(p[0], p[1], p[2]) for p in got[0][0]] == [(0, 0, [0, 1, 2, 3, 4, 5]), (1, 8, [0])] and got[0][1] == (16,)
    me.hooks.filters = lambda n: None                                                # nobody has a temperature
    assert A.Ahead._looked(me, parts, 16) == {}
    monkeypatch.setenv(M.ENV, "0")                                                   # the switch file
    me.hooks.filters = lambda n: (n,)
    assert A.Ahead._looked(me, parts, 16) == {}


def test_a_start_that_has_it_ready_costs_a_round_nothing(monkeypatch):
    """The drafter is recorded with its rows kept and without: whoever does not look has the launches of any other start. Behind the switch the first look waits for a drafter that has kept what it said."""
    Q = S.DeepseekV41ForCausalLM
    for asked, looks in (("1", True), ("ready", False)):
        ran, seen = [], []

        class Graph:
            def __init__(self):
                self.kept = me.drafter.keep is not None

            def pool(self):
                return "pool"

            def replay(self):
                ran.append(self.kept)

        monkeypatch.setenv(M.ENV, asked)
        assert M.on() and M.Meter.looks() == looks
        me = types.SimpleNamespace(drafter=types.SimpleNamespace(short=False, keep="the meter's"), fixed=types.SimpleNamespace(talks=2, most=16, wide=16), rounds_ahead=None, draft_picks=None, draft_meter=types.SimpleNamespace(
            looks=M.Meter.looks, before=lambda rows: seen.append("rows")), _draft=lambda: None, _draft_for=lambda *a: None, _draft_whole=None, _draft_keeping=None, _draft_twos=None, _kept=False, home=torch.device("cpu"), round_logits=torch.zeros(16, 3),
            round_best=torch.zeros(16, dtype=torch.int64), _beside=types.SimpleNamespace(wait_stream=lambda s: None), _heard=[(types.SimpleNamespace(record=lambda s: None),) * 2] * 2, _parts_graph=None,
            _name_graph=types.SimpleNamespace(replay=lambda: None), _named_host=torch.zeros(1), _named=torch.zeros(1), _told_host=torch.zeros(1), _told=torch.zeros(1))
        me._drafting, me._redraft = types.MethodType(Q._drafting, me), types.MethodType(Q._redraft, me)
        with monkeypatch.context() as mp:
            mp.setattr(S, "GUESS", False), mp.setattr(torch.cuda, "CUDAGraph", Graph), mp.setattr(torch.cuda, "graph", lambda g, pool=None: contextlib.nullcontext()), mp.setattr(torch.cuda, "synchronize", lambda *a: None)
            mp.setattr(torch.cuda, "current_stream", lambda *a: None), mp.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
            Q.decode_graphs_captured(me)
            assert me.drafter.keep is None and [g.kept for v in (me._draft_graphs, me._draft_keeping) for p in v.values() for g in p] == [False] * 3 + [True] * 3
            for word, keeps, looked in (("0", False, False), ("1", True, False), ("1", True, True), ("0", False, False), ("1", True, False), ("1", True, True)):
                monkeypatch.setenv(M.ENV, word)                                      # (the switch file)
                ran.clear(), seen.clear()
                Q.behind_round(me, 2, look=(lambda: seen.append("look")) if M.Meter.looks() else None)
                assert ran == [keeps] and ("look" in seen) == looked, (word, ran, seen)


def test_nobody_has_asked_for_it(monkeypatch):
    monkeypatch.delenv(M.ENV, raising=False)
    assert M.open_(4, B, VOCAB, "cpu") is None and M.booked_mib(4) == 0
    monkeypatch.setenv(M.ENV, "1")
    from flliper.srt import formhp_plan as fp

    assert M.open_(4, B, VOCAB, "cpu").rows.shape == (20, VOCAB) and M.booked_mib(1) == 27 + 10 and M.booked_mib(4) == 34 + 25
    assert fp.host_post_pool_items_mib()[fp.DRAFT_METER_ITEM] == fp.draft_meter_mib() > 0


def _drafters(text, emb, mp, dropped=0.0):
    """The checkpoint's own drafter on toy weights in the place of the played one. What the played card has spoilt (no numbers: rows no token of the round has written) is ``dropped`` for it: it reads them into places nobody sees, with
    a weight of zero, and zero times no number is none."""
    set_ = dict(dspark_block_size=5, num_nextn_predict_layers=2, dspark_num_experts_per_tok=2, dspark_target_layer_ids=[5, 6, 7], dspark_noise_token_id=1)
    ex = torch.randn((text.cfg.experts, AH.HID, AH.HID), generator=torch.Generator().manual_seed(8)) / AH.HID ** 0.5

    def made(_right, _seed):
        d = Drafter(text, set_, lambda i, x, ids, p: torch.einsum("tkh,tk->th", torch.einsum("th,tkho->tko", x.float(), ex[ids]), p), lambda ids: emb[ids], AH.WIDE)
        d.learn, d.answer, d.of = (lambda at, tokens: None), {}, {}
        read = d.read
        d.read = lambda tapped, pos, talk=None: read(torch.nan_to_num(tapped, nan=dropped), pos, talk)
        return d

    mp.setattr(AH, "Oracle", made), mp.setattr(TO, "Oracles", made)


class Hooks:
    """A temperature: every place has its own draw, whatever the round looks like. ``spoils``: the sampler leaves its probabilities where the logits were, as the runtime's does (layers/sampler.py)."""

    spoils = True

    def draw(self, rows):
        drawn = self._drawn(rows)
        if self.spoils:
            rows.copy_(torch.softmax(rows / 0.7, -1))
        return drawn

    def _drawn(self, rows):
        at = self.s.round_pos[: rows.shape[0]]
        u = torch.rand((AH.CTX + 16, rows.shape[1]), generator=torch.Generator().manual_seed(5)).clamp_min(1e-9)
        return torch.argmax(rows / 0.7 - torch.log(-torch.log(u))[at], -1)

    def filters(self, n):
        return torch.full((n,), 0.7), torch.full((n,), -1), torch.ones(n), torch.zeros(n), False

    def _behind(self, n, draw=None, parts=0, look=None):
        before = len(self.card.todo)
        if look is not None:
            self.card.put(lambda: self.s.draft_meter.before(self.s.round_logits[:n]))
            before += 1
        got = super()._behind(n, draw, parts)
        jobs = [self.card.todo.pop() for _ in range(len(self.card.todo) - before)][::-1]
        at = next(i for i, job in enumerate(jobs) if getattr(job, "__name__", "").startswith("_name"))
        self.card.todo.extend(jobs[: at + 1] + ([] if look is None else [look]) + jobs[at + 1:])          # (the card's order: the names, the look, the drafter)
        return got


class One(Hooks, AH.Served):
    pass


class More(Hooks, TO.Several):
    pass


@AH.played
def test_the_rows_are_the_ones_the_drafts_came_from(toy, monkeypatch, caplog):
    text, emb, _w = toy
    said = []
    for asked in ("1", "0"):
        monkeypatch.setenv(M.ENV, asked)
        with monkeypatch.context() as mp:
            _drafters(text, emb, mp)
            x = One(toy, 1)
            x.s._tokens_of = lambda sure: 4                                          # (this drafter is sure of nothing)
            ids = text_of(12, 3)
            st, token = x.prompt(ids)
            assert (x.s.draft_meter is None) == (asked == "0")
            x.ahead.begin(st, x)
            out = [token]
            for i in range(120):
                out.append(x.ahead.token(12 + i, out[-1]))
                x.card.idle()
            x.ahead.land()
        said.append(out)
        if asked == "1":
            meter = x.s.draft_meter
            sums, many = meter.sums.sum(0), float(meter.many.sum())
            assert bool(meter.sums.isfinite().all()) and bool(meter.rows.isfinite().all())
            assert meter.rounds > 30 and many > 20 and float(sums[M.NAMES.index("right")]) == many
            stood = float(sums[0])
            assert stood == x.s.stats["tokens"] - x.s.stats["rounds"] or abs(stood - (x.s.stats["tokens"] - x.s.stats["rounds"])) <= 5          # (the last round's are not handed over)
    assert said[0] == said[1]                                                        # no token is another one


@AH.played
def test_with_several_conversations(toy, monkeypatch):
    text, emb, _w = toy
    monkeypatch.setenv(M.ENV, "1")
    with monkeypatch.context() as mp:
        _drafters(text, emb, mp)
        x = More(toy, 3, open_=(0, 2, 3))
        x.oracle.share(TO.TALKS, torch.zeros((TO.TALKS, *x.oracle.window.shape)))
        x.s.rows_of = lambda sures, alone: [2] * len(sures)
        monkeypatch.setattr(AH.Judge, "says", lambda self, token: None)              # (it judges the likeliest tokens)
        for k in (0, 2, 3):
            x.comes(k, text_of(9 + 7 * k, k))
        for i in range(40):
            x.decode([0, 2, 3], i == 0)
        x.ahead.land()
    meter = x.s.draft_meter
    many = float(meter.many.sum())
    assert bool(meter.sums.isfinite().all()) and bool(meter.rows.isfinite().all())
    assert many > 40 and float(meter.sums.sum(0)[M.NAMES.index("right")]) == many


@AH.played
def test_the_sampler_s_probabilities_are_not_taken_for_logits(toy, monkeypatch):
    """The same rounds with a sampler that writes over the rows and with one that does not: the same sums. And behind the round's launch the rows are kept in front of the draw."""
    text, emb, _w = toy
    monkeypatch.setenv(M.ENV, "1")
    sums = []
    for spoils, dropped in ((True, 0.0), (False, 0.0), (True, 5.0)):                 # (.. and whatever stands in the rows nobody sees)
        with monkeypatch.context() as mp:
            _drafters(text, emb, mp, dropped), mp.setattr(Hooks, "spoils", spoils)
            x = One(toy, 1)
            x.s._tokens_of = lambda sure: 4
            ids = text_of(12, 3)
            st, token = x.prompt(ids)
            x.ahead.begin(st, x)
            for i in range(60):
                token = x.ahead.token(12 + i, token)
                x.card.idle()
            x.ahead.land()
        sums.append(x.s.draft_meter.sums.clone())
    assert float(sums[0].abs().sum()) > 0 and torch.equal(sums[0], sums[1]) and torch.equal(sums[0], sums[2])
    src = inspect.getsource(S.DeepseekV41ForCausalLM.behind_round)
    assert 0 < src.index("self.draft_meter.before(") < src.index("draw(self.round_logits")


def test_behind_the_runtime_s_own_sampler(monkeypatch):
    """layers/sampler.Sampler divides the logits by the temperature and writes their softmax over them: whoever looks behind it finds probabilities. A round's drafts are held against what stood there before: as often as the sampler
    draws the likeliest token, so often says A."""
    from flliper.srt.layers.logits_processor import LogitsProcessorOutput
    from flliper.srt.layers.sampler import Sampler
    from flliper.srt.sampling.sampling_batch_info import SamplingBatchInfo

    sampler = object.__new__(Sampler)
    torch.nn.Module.__init__(sampler)
    sampler.tp_sync_group = sampler._tp_sync_coordinator = sampler.rl_on_policy_target = None
    sampler.enable_deterministic = sampler.use_log_softmax_logprob = sampler.use_ascend_backend = False
    n, t, rounds = 6, 0.7, M.EVERY - 6                                               # (behind so many it says its line and begins anew)
    info = SamplingBatchInfo(temperatures=torch.full((n, 1), t), top_ps=torch.ones(n), top_ks=torch.full((n,), 1 << 30), min_ps=torch.zeros(n), is_all_greedy=False, is_any_greedy=False, need_top_p_sampling=False,
                             need_top_k_sampling=False, need_min_p_sampling=False, vocab_size=VOCAB, device="cpu")
    g, meter = torch.Generator().manual_seed(3), M.Meter(1, B, VOCAB, "cpu")
    torch.manual_seed(5)
    want = 0.0
    for _round in range(rounds):
        rows = torch.randn((n, VOCAB), generator=g) * 2.5
        for i in range(B):
            meter.keep(i, rows[i][None], 0)                                          # (a drafter that knows the text model's rows)
        plain, tokens = rows.clone(), [3] + rows[:B].argmax(-1).tolist()
        meter.before(rows)
        named = sampler(LogitsProcessorOutput(next_token_logits=rows), info, False, None, None, None)
        assert not torch.allclose(rows, plain) and torch.allclose(rows.sum(-1), torch.ones(n)) and torch.equal(meter.seen[:n], plain)
        meter.look(meter.seen, named, [(0, 0, tokens, [0.5] * B)], (torch.full((n,), t), torch.full((n,), -1), torch.ones(n), torch.zeros(n), False))
        want += float(torch.softmax(plain[0] / t, -1).max())
    first, stood, a, b = float(meter.many[0]), *(float(meter.sums[0, M.NAMES.index(k)]) for k in ("stood", "A", "B"))
    assert first == rounds and a == pytest.approx(want, rel=1e-4) and b == pytest.approx(rounds, rel=1e-4)
    assert abs(stood - a) < 5 * (a * (1 - a / rounds)) ** 0.5 and a > 25, (stood, a)
