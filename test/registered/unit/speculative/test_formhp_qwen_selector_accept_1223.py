# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223 (q8): a DFlash2 round with a temperature and a top-k accepts on the few tokens that can come out (kernels/ops/sampling/selector_accept, speculative/formhp_selector_accept).

The kernels run here in Triton's interpreter: the same code as on the card.

  * the round = a float64 reference that shares no step with the kernels, for every kind of request, both filter orders, verify widths, invalid proposals;
  * against the way before (the accept over two [rows, vocabulary] matrices), through the worker's own method, with the same random numbers: the same number of accepted drafts, and the last
    token with the same distribution (counted over an even grid of the last random number -- the two walk the kept tokens in another order);
  * what comes out first has the target's distribution, whatever the draft proposed;
  * the ways back: no top-k, a top-k above 64, the switch, a failed self-test; and which rounds take it;
  * both kernels compile for the 5090 without spilling."""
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

from flliper.kernels.ops.sampling import selector_accept as K
from flliper.srt.speculative import formhp_round_rng as rrng
from flliper.srt.speculative import formhp_sampler_parity as sp
from flliper.srt.speculative import formhp_selector_accept as sa

_PY = os.pathsep.join(p for p in (os.path.join(os.path.dirname(sa.__file__), "..", "..", ".."), os.environ.get("PYTHONPATH", "")) if p)
CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(sa.ENV, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_SELACC_GRAPH", "0")
    sa.reset_for_tests()
    yield
    sa.reset_for_tests()


def _info(cases):
    t = lambda i, dt: torch.tensor([c[i] for c in cases], dtype=dt)                                                                       # noqa: E731
    return types.SimpleNamespace(temperatures=t(0, torch.float32).view(-1, 1), top_ks=t(1, torch.int32), top_ps=t(2, torch.float32), min_ps=t(3, torch.float32), is_all_greedy=False,
                                 need_top_k_sampling=any(c[1] < (1 << 29) for c in cases), need_top_p_sampling=any(c[2] < 1.0 for c in cases), need_min_p_sampling=any(c[3] > 0.0 for c in cases))


def _worker():
    from flliper.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

    w = DFlashWorkerV2.__new__(DFlashWorkerV2)       # only what the method and the guard's report read (as test_dflash_selector_q_guard_specverify_1023)
    for name, value in (("_draft_probs_buf", None), ("_q_guard_stats", None), ("_q_guard_rounds", 0), ("_q_guard_last", None), ("tp_rank", 0)):
        object.__setattr__(w, name, value)
    return w


def _round(h, cases, monkeypatch, new, last=None, lens=None):
    """One sampled accept through DFlashWorkerV2._selector_sampling_accept with given random numbers."""
    monkeypatch.setenv(sa.ENV, "1" if new else "0")
    sa.reset_for_tests()
    if new:
        sa._decided[("cpu", int(h["logits"].shape[-1]))] = True
    coins = (h["coins"], h["coins_last"] if last is None else last)
    monkeypatch.setattr(rrng, "for_device", lambda d: "given")
    monkeypatch.setattr(rrng, "split_accept_final", lambda r, bs, g: (coins[0].clone(), coins[1].clone()))
    tops = [c[1] for c in cases]
    di = types.SimpleNamespace(max_top_k=min(max(tops), int(h["logits"].shape[-1])), uniform_top_k_value=tops[0] if len(set(tops)) == 1 else None)
    w = _worker()
    a, t = w._selector_sampling_accept(candidates=h["candidates"], next_token_logits=h["logits"].clone(), candidate_ids=h["candidate_ids"], q_rows=h["q_rows"], sampling_info=_info(cases),
                                       draft_input=di, verify_lens=lens)
    return a, t, w


# ---- against the reference ------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("vocab", [300, 4096, 2 * 4096 + 17])
def test_every_kind_of_request_against_the_reference(vocab):
    ok, why = sa.selftest(CPU, vocab, block=5, seeds=4)
    assert ok, why


def test_the_reference_keeps_what_the_trees_own_rule_keeps():
    """formhp_sampler_parity.reference_probs: a per-token predicate without a sort."""
    v = 70
    row = torch.randn(v, generator=torch.Generator().manual_seed(4)) * 2.5
    for t, k, p, m in ((1.0, 20, 0.95, 0.0), (0.7, 5, 0.8, 0.0), (1.3, 40, 0.6, 0.1), (1.0, 1, 1.0, 0.0), (0.9, 64, 1.0, 0.05)):
        for joint in (True, False):
            ids, pr, _near = sa.kept(row, t, k, p, m, joint)
            want = sp.reference_probs(row, t, k, p, m, flashinfer_minp_order=not joint)
            got = torch.zeros(v, dtype=torch.float64).scatter_(0, ids, pr)
            assert float((got - want).abs().max()) < 1e-12, (t, k, p, m, joint)


def test_the_rounds_hold_every_kind_of_slot():
    """The worlds the comparisons run on: accepted and refused drafts, a whole chain, every way a proposal can be invalid."""
    h = sa.world(3000, 6, 16, 5)
    par = [torch.tensor([c[i] for c in sa.CASES]) for i in range(4)]
    a, _t, near = sa.reference(logits=h["logits"], candidates=h["candidates"], candidate_ids=h["candidate_ids"], q_rows=h["q_rows"], temps=par[0], top_ks=par[1], top_ps=par[2], min_ps=par[3],
                               joint=True, coins=torch.full_like(h["coins"], 0.02), coins_last=h["coins_last"])
    assert int(a.min()) == 0 and int(a.max()) >= 3 and int((near < sa.CLOSE).sum()) <= 1
    st = torch.zeros(6, dtype=torch.int64)
    from flliper.srt.speculative import dflash_utils as du

    du._selector_q_guard_scatter_torch(draft_probs=torch.zeros(8, 5, 3000), candidate_ids=h["candidate_ids"], q_rows=h["q_rows"], draft_tokens=h["candidates"][:, 1:], stats=st)
    assert int(st[0]) == 40 and all(int(x) > 0 for x in st[1:]), st.tolist()


# ---- against the way before -------------------------------------------------------------------------------------------------------------------------------------------------------
MIXES = {"the model's default": [(1.0, 20, 0.95, 0.0)] * 6, "every request its own": [(1.0, 20, 0.95, 0.0), (0.7, 40, 0.8, 0.0), (1.3, 5, 0.6, 0.0), (1.0, 1, 1.0, 0.0), (1.0, 64, 1.0, 0.0), (0.8, 9, 0.9, 0.0)],
         "with a min-p": [(1.0, 20, 0.95, 0.05), (1.0, 20, 1.0, 0.0), (0.9, 33, 0.9, 0.3), (1.0, 1, 1.0, 0.0), (1.2, 50, 0.99, 0.01), (1.0, 12, 1.0, 0.1)], "a top-k alone": [(1.0, 20, 1.0, 0.0)] * 6}


@pytest.mark.parametrize("name", list(MIXES))
@pytest.mark.parametrize("widths", [False, True])
def test_the_same_rounds_as_over_the_dense_matrices(monkeypatch, name, widths):
    cases, block, v = MIXES[name], 5, 700
    lens = torch.tensor([1, 2, 3, 4, 5, 3], dtype=torch.int32) if widths else None
    drafts = set()
    for seed in (1, 2):
        h = sa.world(v, block, 16, seed, requests=len(cases))
        a_old, _t, w_old = _round(h, cases, monkeypatch, False, lens=lens)
        a_new, _t, w_new = _round(h, cases, monkeypatch, True, lens=lens)
        assert a_old.tolist() == a_new.tolist() and a_new.dtype == torch.int32, (name, seed)
        assert w_old._q_guard_stats.tolist() == w_new._q_guard_stats.tolist() and int(w_new._q_guard_stats[1]) > 0
        assert not bool(w_new._draft_probs_buf.any())
        drafts |= set(a_new.tolist())
        n = 48                                                     # the last token: every kept token as often as its probability says, in either order
        counts = [torch.zeros(len(cases), v), torch.zeros(len(cases), v)]
        for i in range(n):
            last = torch.full((len(cases),), (i + 0.5) / n)
            for c, new in zip(counts, (False, True)):
                _a, t, _w = _round(h, cases, monkeypatch, new, last=last, lens=lens)
                assert t.dtype == torch.int64
                c[torch.arange(len(cases)), t] += 1.0
        assert float((counts[0] - counts[1]).abs().max()) <= 2.0, (name, seed)                    # one grid step at each end of a token's share
    assert len(drafts) >= 2


def test_what_comes_out_first_has_the_targets_distribution():
    """Exact whatever the draft proposes: over many rounds of the reference, the first token out of a round (the accepted draft, or the one drawn behind a refusal) follows the filtered target."""
    g = torch.Generator().manual_seed(11)
    v, kq, n = 40, 8, 1200
    row = torch.randn(v, generator=g) * 1.5
    ids, p, _near = sa.kept(row, 1.0, 12, 0.95, 0.0, True)
    want = torch.zeros(v, dtype=torch.float64).scatter_(0, ids, p)
    cid = torch.stack([torch.randperm(v, generator=g)[:kq] for _ in range(n)]).view(n, 1, kq)
    q = torch.softmax(torch.randn(n, 1, kq, generator=g), -1)
    x = cid[:, 0][torch.arange(n), torch.multinomial(q[:, 0], 1, generator=g)[:, 0]]
    q[::9] = float("nan")                                          # a broken selector: target-only, still exact
    vals, top = torch.topk(row.repeat(2 * n, 1), 12, dim=-1)
    a, t = K.accept(logits=row.repeat(2 * n, 1), vals=vals, ids=top, candidates=torch.stack([torch.zeros_like(x), x], 1), candidate_ids=cid, q_rows=q, temperatures=torch.ones(n),
                    top_ks=torch.full((n,), 12), top_ps=torch.full((n,), 0.95), min_ps=None, need_p=True, need_m=False, joint=True, coins=torch.rand(n, 1, generator=g),
                    coins_last=torch.rand(n, generator=g))
    first = torch.where(a >= 1, x, t)
    got = torch.bincount(first, minlength=v).double() / n
    assert 0 < int(a.sum()) < n
    assert float((got - want).abs().max()) < 5.0 * (0.25 / n) ** 0.5 and set(torch.nonzero(got)[:, 0].tolist()) <= set(ids.tolist())


# ---- who takes it --------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_the_ways_back(monkeypatch):
    h = sa.world(700, 4, 16, 3, requests=2)
    calls = []
    real = K.accept
    monkeypatch.setattr(K, "accept", lambda **k: calls.append(1) or real(**k))
    for cases, takes in (([(1.0, 20, 0.95, 0.0)] * 2, True), ([(1.0, 1 << 30, 0.95, 0.0)] * 2, False), ([(1.0, 20, 0.95, 0.0), (1.0, 1 << 30, 0.9, 0.0)], False), ([(1.0, 65, 0.95, 0.0)] * 2, False),
                         ([(1.0, 1 << 30, 1.0, 0.0)] * 2, False)):
        calls.clear()
        _round(h, cases, monkeypatch, True)
        assert bool(calls) == takes, cases
    calls.clear()
    _round(h, [(1.0, 20, 0.95, 0.0)] * 2, monkeypatch, False)
    assert not calls


def _asked(**k):
    """A request's parameters as they arrive, through the server's own normalisation (top_k -1 = all, temperature 0 = the likeliest token)."""
    from flliper.srt.sampling.sampling_params import SamplingParams

    sp_ = SamplingParams(max_new_tokens=16, **k)
    sp_.normalize(None)
    return (float(sp_.temperature), int(sp_.top_k), float(sp_.top_p), float(sp_.min_p))


@pytest.mark.parametrize("batch, takes", [
    ([dict(temperature=1.0, top_k=20, top_p=0.95), dict(temperature=0.6, top_k=20, top_p=0.95)], True),                # the server's default, another temperature
    ([dict(temperature=1.0, top_k=20, top_p=0.95), dict(temperature=0.0)], True),                                      # a temperature-0 request beside it
    ([dict(temperature=1.0, top_k=3), dict(temperature=1.0, top_k=64, top_p=0.5)], True),
    ([dict(temperature=1.0, top_k=40, min_p=0.1), dict(temperature=0.8, top_k=20, top_p=0.9)], True),
    ([dict(temperature=1.0, top_k=-1, top_p=0.95), dict(temperature=1.0, top_k=-1)], False),                           # no top-k at all
    ([dict(temperature=1.0, top_k=20, top_p=0.95), dict(temperature=1.0, top_k=-1, top_p=0.95)], False),               # one request without decides for the batch
    ([dict(temperature=1.0, top_k=20, top_p=0.95), dict(temperature=1.0, top_k=65)], False),
    ([dict(temperature=1.0, top_k=-1, top_p=0.9), dict(temperature=0.0)], False)])
def test_requests_that_set_their_own_parameters(monkeypatch, batch, takes):
    """top_k -1 or above 20, mixed in one batch: each batch takes a way that serves all of its requests, and both ways give the same accepted drafts and a token the request's
    own filters keep."""
    cases = [_asked(**k) for k in batch]
    calls = []
    real = K.accept
    monkeypatch.setattr(K, "accept", lambda **k: calls.append(1) or real(**k))
    for seed in (4, 5):
        h = sa.world(600, 5, 16, seed, requests=len(cases))
        calls.clear()
        a, t, _w = _round(h, cases, monkeypatch, True)
        assert bool(calls) == takes
        a_old, _t, _w = _round(h, cases, monkeypatch, False)
        assert a.tolist() == a_old.tolist()
        for b, c in enumerate(cases):
            ids, _p, _n = sa.kept(h["logits"][b * 5 + int(a[b])], c[0], min(c[1], 600), c[2], c[3], sa._joint(any(x[3] > 0.0 for x in cases)))
            assert int(t[b]) in ids.tolist(), (batch[b], int(t[b]))
        if any(k["temperature"] == 0.0 for k in batch):
            b = [k["temperature"] for k in batch].index(0.0)
            assert int(t[b]) == int(torch.argmax(h["logits"][b * 5 + int(a[b])]))


class _Batch:
    """What dflash_utils.apply_dflash_verify_logits_adjustments reads of a batch's SamplingBatchInfo."""

    def __init__(self, n, penalties=None, bias=None, mask=None):
        self.n, self.acc_linear_penalties, self.logit_bias, self.vocab_mask = n, penalties, bias, mask
        self.has_custom_logit_processor, self.penalizer_orchestrator = False, None

    def __len__(self):
        return self.n

    def apply_logits_bias(self, lin):
        if self.acc_linear_penalties is not None:
            lin.add_(self.acc_linear_penalties)
        lin.masked_fill_(self.vocab_mask, -float("inf"))


@pytest.mark.parametrize("what", ["penalties", "a logit bias", "allowed tokens", "one allowed token", "fewer allowed than the top-k"])
def test_penalties_and_allowed_tokens(monkeypatch, what):
    """They change the verify's rows before the accept (the server's own function): the few largest are then the allowed ones, a forbidden token never comes out, not even as an accepted draft."""
    from flliper.srt.speculative import dflash_utils as du

    v, block, cases = 600, 5, [_asked(temperature=1.0, top_k=20, top_p=0.95), _asked(temperature=0.8, top_k=40, top_p=1.0)]
    g = torch.Generator().manual_seed(3)
    out = set()
    for seed in (6, 7, 8):
        h = sa.world(v, block, 16, seed, requests=2)
        allowed = None
        if what == "penalties":
            info = _Batch(2, penalties=torch.where(torch.rand(2, v, generator=g) < 0.3, torch.full((2, v), -4.0), torch.zeros(2, v)))
        elif what == "a logit bias":
            info = _Batch(2, bias=torch.where(torch.rand(2, v, generator=g) < 0.1, torch.full((2, v), 6.0), torch.zeros(2, v)))
        else:
            n = {"allowed tokens": 200, "one allowed token": 1, "fewer allowed than the top-k": 7}[what]
            allowed = torch.zeros(2, v, dtype=torch.bool)
            for b in range(2):
                allowed[b, torch.randperm(v, generator=g)[:n]] = True
                allowed[b, h["candidates"][b, 1]] |= n > 1
            info = _Batch(2, mask=~allowed)
        du.apply_dflash_verify_logits_adjustments(next_token_logits=h["logits"], sampling_info=info, draft_token_num=block)
        for last in (0.0, 0.4, 0.9999):
            coins = torch.full((2,), last)
            a_new, t_new, _w = _round(h, cases, monkeypatch, True, last=coins)
            a_old, t_old, _w = _round(h, cases, monkeypatch, False, last=coins)
            assert a_new.tolist() == a_old.tolist()
            for b in range(2):
                row = h["logits"][b * block + int(a_new[b])]
                ids, _p, _n = sa.kept(row, cases[b][0], cases[b][1], cases[b][2], 0.0, True)
                assert int(t_new[b]) in ids.tolist() and bool(torch.isfinite(row[int(t_new[b])]))
                if allowed is not None:
                    assert bool(allowed[b, int(t_new[b])]) and all(bool(allowed[b, int(x)]) for x in h["candidates"][b, 1:1 + int(a_new[b])])
                out.add(int(t_new[b]))
    assert out


def test_the_worker_decides_once_before_its_first_round(monkeypatch, caplog):
    h = sa.world(700, 4, 16, 3, requests=2)
    seen = []
    real = sa.selftest
    monkeypatch.setattr(sa, "selftest", lambda dev, vocab, **k: seen.append(vocab) or real(dev, vocab, block=4, seeds=2))
    di = types.SimpleNamespace(max_top_k=20, uniform_top_k_value=20)
    w = _worker()
    with caplog.at_level(logging.INFO, logger=sa.logger.name):
        for _ in range(3):
            w._selector_sampling_accept(candidates=h["candidates"], next_token_logits=h["logits"], candidate_ids=h["candidate_ids"], q_rows=h["q_rows"],
                                        sampling_info=_info([(1.0, 20, 0.95, 0.0)] * 2), draft_input=di)
    assert seen == [700] and sa._decided == {("cpu", 700): True}
    assert [m.getMessage() for m in caplog.records if "SELFTEST PASSED" in m.getMessage()]


@pytest.mark.parametrize("fault", ["accepts too much", "forgets q behind a refusal", "wrong row", "raises"])
def test_a_wrong_kernel_turns_the_way_off(monkeypatch, caplog, fault):
    real = K.accept

    def broken(**k):
        if fault == "raises":
            raise RuntimeError("no such launch")
        if fault == "accepts too much":
            k["coins"] = k["coins"] * 0.5
        elif fault == "forgets q behind a refusal":
            a, _t = real(**k)
            k["q_rows"] = torch.where(torch.arange(k["q_rows"].shape[1])[None, :, None] == a.long()[:, None, None], torch.zeros_like(k["q_rows"]), k["q_rows"])
            k["coins"] = torch.ones_like(k["coins"]) * 0.0 + (torch.arange(k["coins"].shape[1])[None, :] >= a[:, None]).float() * 0.9999999
            return a, real(**k)[1]
        elif fault == "wrong row":
            k["vals"], k["ids"] = k["vals"].roll(1, 0), k["ids"].roll(1, 0)
        return real(**k)

    monkeypatch.setattr(K, "accept", broken)
    with caplog.at_level(logging.INFO, logger=sa.logger.name):
        assert sa.ensure_selftest(CPU, 900) is False
    assert any("SELFTEST FAILED" in m.getMessage() and m.levelno == logging.ERROR for m in caplog.records)
    h = sa.world(900, 4, 16, 3, requests=2)
    di = types.SimpleNamespace(max_top_k=20, uniform_top_k_value=20)
    assert not sa.takes(h["logits"], h["candidate_ids"], h["q_rows"], _info([(1.0, 20, 0.95, 0.0)] * 2), di)


def test_what_the_kernels_refuse():
    h = sa.world(700, 4, 16, 3, requests=2)
    f = lambda **k: K.fits(k.get("l", h["logits"]), k.get("c", h["candidate_ids"]), k.get("q", h["q_rows"]), k.get("top", 20))                     # noqa: E731
    assert f() is None and f(l=h["logits"].to(torch.bfloat16)) is None
    assert "top-k" in f(top=0) and "top-k" in f(top=65) and "top-k" in f(top=None) and "logits" in f(l=h["logits"].double()) and "logits" in f(l=h["logits"].t())
    assert "candidate" in f(c=h["candidate_ids"].int()) and "candidates" in f(q=h["q_rows"][:, :, :3])


# ---- compiled for the card ---------------------------------------------------------------------------------------------------------------------------------------------------------------
_COMPILE = textwrap.dedent(
    """
    import contextlib, torch, triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from flliper.kernels.ops.sampling import selector_accept as K
    from flliper.test import triton_compile_check as tcc
    names, out = ("_row_mass_kernel", "_accept_kernel"), []
    with contextlib.ExitStack() as st:
        recs = [st.enter_context(tcc.capture(K, n)) for n in names]
        for bs, joint, lens in ((1, True, False), (8, True, True), (8, False, False)):
            r = bs * 8
            K.accept(logits=torch.empty(r, 248320), vals=torch.empty(r, 20), ids=torch.empty(r, 20, dtype=torch.int64), candidates=torch.zeros(bs, 8, dtype=torch.int64),
                     candidate_ids=torch.zeros(bs, 7, 16, dtype=torch.int64), q_rows=torch.zeros(bs, 7, 16), temperatures=torch.ones(bs, 1), top_ks=torch.full((bs,), 20, dtype=torch.int32),
                     top_ps=torch.ones(bs), min_ps=torch.zeros(bs), need_p=True, need_m=not joint, joint=joint, coins=torch.zeros(bs, 7), coins_last=torch.zeros(bs),
                     verify_lens=torch.full((bs,), 8, dtype=torch.int32) if lens else None, stats=torch.zeros(6, dtype=torch.int64))
    for n, rec in zip(names, recs):
        for ln in rec:
            sig, cx, attrs, opts, key = tcc._signature(ln)
            ptx = triton.compile(ASTSource(fn=ln.fn, signature=sig, constexprs=cx, attrs=attrs), target=GPUTarget("cuda", 120, 32), options=opts).asm["ptx"]
            out.append((n, "__local_depot" in ptx, ptx.count("ld.global") > 0))
    print("RES", out)
    """
)


def test_both_kernels_compile_for_the_5090_without_spilling():
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    p = subprocess.run([sys.executable, "-c", _COMPILE], env=env, capture_output=True, text=True, timeout=1800)
    line = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert line, p.stdout[-1500:] + p.stderr[-2500:]
    got = ast.literal_eval(line[0][4:])
    assert len(got) == 5 and all(not depot and loads for _n, depot, loads in got), got
