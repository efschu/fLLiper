# SPDX-License-Identifier: Apache-2.0
"""formhp-exl3-1121 (warm 4): the verify's dense top-k renormalisation is bit-reproducible (CPU only, plain pytest).

MEASURED on the 5090 (22.11., boot gap X3A32): of every step of the sampling verify only the kernel ``top_k_renorm_prob`` gives other bytes
from run to run (199 of 199 runs; the last place of 833 of 15.9 M values at k=40, of 6.2 M at "top-k over the whole vocabulary"), and through it
the draw lands one or two ids beside in 17 of 150 calls -- the self-test failures of 10 of the last 70 boots ("eager=208719 replay=208720").
Pinned: the kernel names the kept set, torch the values; a kernel whose normaliser moves gives the same bytes; the switch; both call sites.
"""

from __future__ import annotations

import inspect
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.speculative import dflash_utils as du  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class _NoisyKernel:
    """top_k_renorm_prob as the card runs it: the right kept set, a normaliser that is another float at every call."""

    def __init__(self):
        self.calls = 0

    def __call__(self, probs, top_ks):
        self.calls += 1
        k = top_ks.to(torch.int64).clamp(min=1, max=probs.shape[-1])
        srt = torch.sort(probs, dim=-1, descending=True).values
        pivot = srt.gather(1, (k - 1).unsqueeze(1))
        kept = torch.where(probs >= pivot, probs, torch.zeros_like(probs))
        return kept / (kept.sum(-1, keepdim=True) * (1.0 + 3e-7 * self.calls))


@pytest.fixture()
def kernel(monkeypatch):
    monkeypatch.delenv(du.ENV_TOPK_RENORM_EXACT, raising=False)
    k = _NoisyKernel()
    monkeypatch.setattr(du, "top_k_renorm_prob", k)
    return k


def _probs(rows=6, vocab=4096, seed=22):
    g = torch.Generator().manual_seed(seed)
    return torch.softmax(torch.randn(rows, vocab, generator=g) * 2.5, dim=-1)


def test_the_noisy_kernel_alone_moves_and_the_reproducible_form_does_not(kernel):
    p = _probs()
    ks = torch.tensor([40, 1 << 30, 7, 4096, 1, 300], dtype=torch.int32)        # rows with and without a limit: the dense path's batch
    a, b = kernel(p, ks), kernel(p, ks)
    assert not torch.equal(a, b), "(the stand-in behaves like the card's kernel: other bytes at every call)"
    x, y, z = (du.top_k_renorm_reproducible(p, ks) for _ in range(3))
    assert torch.equal(x, y) and torch.equal(y, z), "the same bytes whatever the kernel's normaliser did"


def test_the_values_are_the_inputs_own_normalised_over_the_kept_set(kernel):
    p = _probs()
    ks = torch.tensor([40, 1 << 30, 7, 4096, 1, 300], dtype=torch.int32)
    out = du.top_k_renorm_reproducible(p, ks)
    for r, k in enumerate([40, 4096, 7, 4096, 1, 300]):
        row = p[r].double()
        top = torch.topk(row, k).indices
        want = torch.zeros_like(row)
        want[top] = row[top] / row[top].sum()
        assert int((out[r] > 0).sum()) == k, (r, k)
        assert float((out[r].double() - want).abs().max()) < 1e-7, (r, k)
        assert abs(float(out[r].double().sum()) - 1.0) < 1e-5
    # a row without a limit keeps every class: the row itself, normalised by its own sum
    assert torch.equal(out[1], p[1] / p[1].sum(dim=-1, keepdim=True))


def test_a_row_the_kernel_keeps_nothing_of_stays_finite(monkeypatch):
    monkeypatch.delenv(du.ENV_TOPK_RENORM_EXACT, raising=False)
    monkeypatch.setattr(du, "top_k_renorm_prob", lambda probs, ks: torch.zeros_like(probs))
    out = du.top_k_renorm_reproducible(_probs(rows=2, vocab=64), torch.tensor([5, 5], dtype=torch.int32))
    assert bool(torch.isfinite(out).all()) and float(out.abs().sum()) == 0.0


def test_the_switch_gives_the_kernels_own_values(kernel, monkeypatch):
    p = _probs()
    ks = torch.full((6,), 40, dtype=torch.int32)
    monkeypatch.setenv(du.ENV_TOPK_RENORM_EXACT, "0")
    assert not du.top_k_renorm_exact_on()
    a, b = du.top_k_renorm_reproducible(p, ks), du.top_k_renorm_reproducible(p, ks)
    assert not torch.equal(a, b), "0 = the form of before: the kernel's values (the failed boots)"
    monkeypatch.delenv(du.ENV_TOPK_RENORM_EXACT)
    assert du.top_k_renorm_exact_on()


def test_the_verify_calls_the_kernel_only_through_the_reproducible_form():
    src = inspect.getsource(du)
    assert src.count("top_k_renorm_prob(") == 1, "one call of the kernel: inside top_k_renorm_reproducible"
    assert "top_k_renorm_prob(" in inspect.getsource(du.top_k_renorm_reproducible)
    assert inspect.getsource(du.build_dflash_verify_target_probs).count("top_k_renorm_reproducible(") == 1
    assert inspect.getsource(du._build_parity_target_probs).count("top_k_renorm_reproducible(") == 1
