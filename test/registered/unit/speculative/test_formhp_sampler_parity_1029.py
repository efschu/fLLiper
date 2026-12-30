"""formhp-samplerparity-1029: the speculative verify's target distribution == the normal sampler's distribution.

Pinned (CPU, no kernels):
  * repro: the pre-1029 construction (FLLIPER_FORMHP_SAMPLER_PARITY=0) ignores min_p and applies top-k first -- for a
    (top_k, top_p) pair it differs from the normal sampler's joint rule, for min_p > 0 it differs by the whole filter;
  * parity: over a (top_k, top_p, min_p) grid x temperatures x two vocab sizes, ``build_dflash_verify_target_probs`` equals the
    distribution the normal sampler samples from, for each of its three cases (flashinfer joint; flashinfer min_p batch =
    top-k renorm -> top-p renorm -> min_p; torch backend = joint then min_p). The references are written as independent
    per-token predicates / the sampler's own torch masking, not through ``filter_sorted``;
  * sparse (top-k candidate set + full-vocabulary logsumexp) == dense (sort) construction, bit for bit up to float order;
  * the original construction is byte-identical where the filter order cannot matter (top-k only, top-p only, neither);
  * mixed batches (rows with top_k = TOP_K_ALL, top_p = 1, min_p = 0), draft_token_num > 1 repeat rows;
  * the captured selacc graph's proxy carries ``min_ps`` / ``need_min_p_sampling`` and the accept core leaves the plain-softmax
    shortcut when min_p is set;
  * the boot self-test passes on CPU (the construction against the float64 reference) and a broken construction FAILs it.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

import itertools
import os

import pytest
import torch

from flliper.srt.speculative import dflash_utils as du
from flliper.srt.speculative import formhp_sampler_parity as sp

TOP_K_ALL = 1 << 30


class Info:
    def __init__(self, temps, ks, ps, mps):
        self.temperatures = torch.as_tensor(temps, dtype=torch.float32).view(-1, 1)
        self.top_ks = torch.as_tensor(ks, dtype=torch.int32)
        self.top_ps = torch.as_tensor(ps, dtype=torch.float32)
        self.min_ps = torch.as_tensor(mps, dtype=torch.float32)
        self.need_top_k_sampling = bool((self.top_ks < (1 << 29)).any())
        self.need_top_p_sampling = bool((self.top_ps < 1.0).any())
        self.need_min_p_sampling = bool((self.min_ps > 0).any())


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SAMPLER_PARITY", raising=False)
    sp.reset_for_tests()
    yield
    sp.reset_for_tests()


def _logits(rows, vocab, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, vocab, generator=g) * 2.0
    x[:, :4] += 3.5  # a head so that top-p / min_p cut something
    return x


# ---- independent references -------------------------------------------------------------------------------------------
def ref_joint_flashinfer(pr, k, p):
    """flashinfer TopKTopPSamplingFromProbKernel as a predicate on the ORIGINAL probs: count(>x) < k and sum(>x) < p."""
    pr = pr.double()
    keep = torch.tensor([(pr > pr[i]).sum().item() < k and pr[pr > pr[i]].sum().item() < p for i in range(pr.numel())])
    out = torch.where(keep, pr, torch.zeros_like(pr))
    return out / out.sum()


def ref_torch_backend(pr, k, p, mp):
    """top_k_top_p_min_p_sampling_from_probs_torch's masking, read off layers/sampler.py (sorted row, cumsum on the original)."""
    ps_, idx = pr.double().sort(descending=True)
    cs = torch.cumsum(ps_, 0)
    ps_[torch.arange(pr.numel()) >= k] = 0.0
    ps_[(cs - ps_) > p] = 0.0  # the sampler zeroes where the PRECEDING mass > p
    if mp > 0:
        ps_[ps_ < ps_[0] * mp] = 0.0
    out = torch.zeros_like(ps_)
    out[idx] = ps_
    return out / out.sum()


def ref_flashinfer_minp(pr, k, p, mp):
    """top_k_renorm_prob -> top_p_renorm_prob -> min_p_sampling_from_probs (keep p >= mp * max)."""
    pr = pr.double()
    if k < pr.numel():
        keep = torch.tensor([(pr > pr[i]).sum().item() < k for i in range(pr.numel())])
        pr = torch.where(keep, pr, torch.zeros_like(pr))
        pr = pr / pr.sum()
    if p < 1.0:
        keep = torch.tensor([pr[pr > pr[i]].sum().item() < p for i in range(pr.numel())])
        pr = torch.where(keep, pr, torch.zeros_like(pr))
        pr = pr / pr.sum()
    if mp > 0:
        pr = torch.where(pr >= mp * pr.max(), pr, torch.zeros_like(pr))
        pr = pr / pr.sum()
    return pr


def _expected(logits_row, t, k, p, mp, mode_minp_flashinfer, torch_backend):
    pr = torch.softmax(logits_row.double() / t, dim=-1)
    k = min(k, pr.numel())
    if torch_backend:
        return ref_torch_backend(pr, k, p, mp)
    if mp > 0:
        assert mode_minp_flashinfer
        return ref_flashinfer_minp(pr, k, p, mp)
    return ref_joint_flashinfer(pr, k, p)


GRID = list(itertools.product([1, 3, 20, 64, TOP_K_ALL], [0.3, 0.8, 0.95, 1.0], [0.0, 0.05, 0.3]))


def _build(logits, info, draft_token_num=1, sparse=True, max_top_k="auto"):
    bs = logits.shape[0] // draft_token_num
    if max_top_k == "auto":
        max_top_k = min(int(info.top_ks.max()), logits.shape[1]) if sparse else None
    return du.build_dflash_verify_target_probs(
        next_token_logits=logits, sampling_info=info, draft_token_num=draft_token_num, bs=bs,
        max_top_k=max_top_k, uniform_top_k_value=None, use_sparse_topk=sparse,
    ).view(logits.shape[0], -1).double()


@pytest.mark.parametrize("backend", ["flashinfer", "pytorch"])
@pytest.mark.parametrize("vocab", [64, 300])
@pytest.mark.parametrize("sparse", [True, False])
def test_grid_equals_the_normal_sampler(monkeypatch, backend, vocab, sparse):
    monkeypatch.setattr(sp, "normal_sampler_is_torch_backend", lambda: backend == "pytorch")
    # one batch per grid point x temperature: the min_p path is a BATCH flag, so each point is its own homogeneous batch
    for (k, p, mp), t in itertools.product(GRID, [0.7, 1.0]):
        logits = _logits(2, vocab, seed=hash((k, p, mp, vocab)) % 1000)
        info = Info([t, t], [k, k], [p, p], [mp, mp])
        got = _build(logits, info, sparse=sparse)
        for r in range(2):
            exp = _expected(logits[r], t, k, p, mp, mode_minp_flashinfer=True, torch_backend=backend == "pytorch")
            assert float((got[r] - exp).abs().max()) < 3e-6, (backend, vocab, sparse, k, p, mp, t, r)
            assert abs(float(got[r].sum()) - 1.0) < 1e-5


def test_sparse_equals_dense_and_mixed_batch(monkeypatch):
    monkeypatch.setattr(sp, "normal_sampler_is_torch_backend", lambda: False)
    vocab = 256
    # rows: heterogeneous per-seat params, draft_token_num 3 repeats each seat's params over its 3 verify rows
    ks = [20, TOP_K_ALL, 5]
    ps = [0.8, 0.9, 1.0]
    mps = [0.0, 0.0, 0.0]
    logits = _logits(9, vocab, seed=3)
    info = Info([0.7, 0.7, 1.0], ks, ps, mps)
    a = _build(logits, info, draft_token_num=3, sparse=True)
    b = _build(logits, info, draft_token_num=3, sparse=False)
    assert float((a - b).abs().max()) < 3e-6
    for seat in range(3):
        for j in range(3):
            r = seat * 3 + j
            exp = _expected(logits[r], float(info.temperatures[seat]), ks[seat], ps[seat], 0.0, True, False)
            assert float((a[r] - exp).abs().max()) < 3e-6, (seat, j)
    # a min_p batch with a mixed row (min_p 0 row keeps the top-k-first order of that batch)
    info2 = Info([0.7, 0.7, 1.0], ks, ps, [0.0, 0.1, 0.0])
    a2 = _build(logits, info2, draft_token_num=3, sparse=True)
    b2 = _build(logits, info2, draft_token_num=3, sparse=False)
    assert float((a2 - b2).abs().max()) < 3e-6
    for seat in range(3):
        exp = _expected(logits[seat * 3], float(info2.temperatures[seat]), ks[seat], ps[seat], float(info2.min_ps[seat]), True, False) \
            if info2.min_ps[seat] > 0 else ref_flashinfer_minp(torch.softmax(logits[seat * 3].double() / float(info2.temperatures[seat]), -1), min(ks[seat], vocab), ps[seat], 0.0)
        assert float((a2[seat * 3] - exp).abs().max()) < 3e-6, seat


def _torch_top_p_renorm(probs, ps):
    """flashinfer top_p_renorm_prob stand-in for the legacy (pre-1029) construction on CPU: keep PRECEDING mass < p, renormalise."""
    sp_, idx = probs.sort(dim=-1, descending=True)
    keep = (torch.cumsum(sp_, -1) - sp_) < ps.float().view(-1, 1)
    out = torch.zeros_like(probs).scatter_(1, idx, torch.where(keep, sp_, torch.zeros_like(sp_)))
    return out / out.sum(-1, keepdim=True)


def test_repro_legacy_differs_and_switch_off_restores_it(monkeypatch):
    monkeypatch.setattr(sp, "normal_sampler_is_torch_backend", lambda: False)
    monkeypatch.setattr(du, "top_p_renorm_prob", _torch_top_p_renorm)
    vocab = 300
    logits = _logits(4, vocab, seed=11)
    # top-k 20 + top-p 0.8: joint vs the legacy top-k-first nucleus boundary
    info = Info([0.7] * 4, [20] * 4, [0.8] * 4, [0.0] * 4)
    new = _build(logits, info)
    monkeypatch.setenv("FLLIPER_FORMHP_SAMPLER_PARITY", "0")
    old = _build(logits, info)
    monkeypatch.delenv("FLLIPER_FORMHP_SAMPLER_PARITY")
    exp = torch.stack([_expected(logits[r], 0.7, 20, 0.8, 0.0, True, False) for r in range(4)])
    assert float((new - exp).abs().max()) < 3e-6
    # legacy = top-k first: its row is still a valid distribution, but a different one in at least one row of this batch
    # (a flat-tail logit set puts a token between 0.8*s and 0.8 of the mass)
    flat = torch.zeros(1, vocab)
    flat[0, :25] = torch.linspace(3.0, 2.0, 25)
    info1 = Info([1.0], [20], [0.9], [0.0])
    new1 = _build(flat, info1)
    monkeypatch.setenv("FLLIPER_FORMHP_SAMPLER_PARITY", "0")
    old1 = _build(flat, info1)
    assert float((new1 - old1).abs().max()) > 1e-3, "the flat-tail row must separate joint from top-k-first"
    # min_p: legacy ignores it (a 0.3 min_p must cut tokens)
    info_m = Info([1.0], [TOP_K_ALL], [1.0], [0.3])
    old_m = _build(logits[:1], info_m)
    monkeypatch.delenv("FLLIPER_FORMHP_SAMPLER_PARITY")
    new_m = _build(logits[:1], info_m)
    assert float((old_m - torch.softmax(logits[:1].double(), -1)).abs().max()) < 1e-6  # legacy: untouched softmax
    assert int((new_m > 0).sum()) < vocab and float((new_m - old_m).abs().max()) > 1e-3


def test_original_construction_untouched_where_order_is_irrelevant(monkeypatch):
    vocab = 200
    logits = _logits(3, vocab, seed=5)
    for info in (
        Info([0.7] * 3, [20] * 3, [1.0] * 3, [0.0] * 3),   # top-k only
        Info([0.7] * 3, [TOP_K_ALL] * 3, [0.8] * 3, [0.0] * 3),  # top-p only (dense path, kernel None on CPU -> legacy raises)
        Info([0.7] * 3, [TOP_K_ALL] * 3, [1.0] * 3, [0.0] * 3),  # neither
    ):
        if info.need_top_p_sampling and not info.need_top_k_sampling and du.top_p_renorm_prob is None:
            continue  # the legacy dense top-p path is a CUDA kernel call
        a = _build(logits, info)
        monkeypatch.setenv("FLLIPER_FORMHP_SAMPLER_PARITY", "0")
        b = _build(logits, info)
        monkeypatch.delenv("FLLIPER_FORMHP_SAMPLER_PARITY")
        assert torch.equal(a, b)


def test_proxy_carries_min_p_and_core_leaves_the_softmax_shortcut(monkeypatch):
    from flliper.srt.speculative import formhp_segment_graph as sg

    px = sg.SamplingProxy(temperatures=1, top_ks=None, top_ps=None, need_top_k_sampling=False, need_top_p_sampling=False,
                          min_ps=torch.tensor([0.1]), need_min_p_sampling=True)
    assert px.need_min_p_sampling is True and float(px.min_ps[0]) == pytest.approx(0.1)
    assert sg.SamplingProxy(temperatures=1, top_ks=None, top_ps=None, need_top_k_sampling=False,
                            need_top_p_sampling=False).need_min_p_sampling is False  # old constructors keep working
    from flliper.srt.speculative.dspark_components.kernels import dspark_accept as da

    seen = {}

    def fake_softmax(**kw):
        seen["softmax"] = True
        return torch.softmax(kw["logits"], -1)

    monkeypatch.setattr(da.SoftmaxTemp, "execute", staticmethod(lambda **kw: fake_softmax(**kw)))
    monkeypatch.setattr(da, "chain_speculative_sampling_triton", lambda **kw: seen.setdefault("target", kw["target_probs"]))
    monkeypatch.setattr(da, "_get_or_create_chain_verify_buffers", lambda **kw: tuple(torch.zeros(kw["bs"], kw["draft_token_num"], dtype=torch.int64) for _ in range(6)))
    vocab, block = 64, 4
    logits = _logits(block, vocab, seed=2)
    cand = torch.zeros(1, block, dtype=torch.int64)
    info = Info([1.0], [TOP_K_ALL], [1.0], [0.3])

    class DI:
        max_top_k = None
        uniform_top_k_value = None

    da._accept_sampling_core(candidates=cand, target_logits=logits, draft_probs=torch.zeros(1, block - 1, vocab),
                             sampling_info=info, draft_input=DI(), gamma=block - 1, verify_num_draft_tokens=block,
                             cutoff_verify_lens=None)
    assert "softmax" not in seen, "min_p batches must not take the plain-softmax shortcut"
    assert int((seen["target"][0, 0] > 0).sum()) < vocab


def test_selftest_passes_on_cpu_and_a_broken_construction_fails(monkeypatch):
    monkeypatch.setattr(sp, "normal_sampler_is_torch_backend", lambda: False)
    ok, why = sp.run_selftest("cpu", vocab=256)
    assert ok, why
    real = du._build_parity_target_probs

    def broken(**kw):  # the pre-1029 sin: ignore min_p
        kw["need_min_p"] = False
        return real(**kw)

    monkeypatch.setattr(du, "_build_parity_target_probs", broken)
    ok, why = sp.run_selftest("cpu", vocab=256)
    assert not ok and "differs" in why
    # ensure_selftest: a FAIL puts the old construction back for the process
    sp.reset_for_tests()
    assert sp.ensure_selftest("cpu") is False and sp.switch_on() is False
