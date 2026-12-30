"""Form B formhp-s (25.10.): the one-program Triton ``compact_align`` (CPU only, TRITON_INTERPRET=1).

Pinned: the Triton program is BIT-IDENTICAL to the torch reference ``compact_align_reference`` (and so to the vLLM
python-loop reference of test_formhp_marlin_compact_n.py) over T/k/block/slot grids, dead fractions, out-of-range ids,
int64 / non-contiguous input and the big-window shapes (T=64, k=10, S=134, block 64); ``compact_align`` dispatch
(auto / env / refusals); the ``auto`` Marlin-call mode falls back to ``filtered`` when the fast align is not what runs.
The GPU numbers (target <= ~6 us at T <= 64) are the window script tools/formhp_marlin_call_bench.py (align-time rows).
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

import flliper.srt.layers.moe.formhp_compact_align as CA
import flliper.srt.layers.moe.formhp_marlin_grouped as G
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")


def loop_reference(ids: torch.Tensor, bs: int, s: int):
    flat = ids.reshape(-1)
    n = flat.numel()
    srt, eid = [], []
    for e in range(s):
        lanes = torch.nonzero(flat == e).flatten().tolist()
        if not lanes:
            continue
        pad = (-len(lanes)) % bs
        srt += lanes + [n] * pad
        eid += [e] * ((len(lanes) + pad) // bs)
    return srt, eid


def same(a, b):
    return all(x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y) for x, y in zip(a, b)) and len(a) == len(b) == 3


@pytest.mark.parametrize("t,k", [(1, 1), (1, 10), (4, 10), (9, 3), (17, 10), (40, 4)])
@pytest.mark.parametrize("bs", [8, 16, 48, 64])
@pytest.mark.parametrize("s", [1, 3, 92, 134])
def test_triton_equals_reference_and_loop(t, k, bs, s):
    g = torch.Generator().manual_seed(t * 1000 + k * 100 + bs + s)
    for dead_frac in (0.0, 0.7, 1.0):
        ids = torch.randint(0, s, (t, k), generator=g)
        ids = torch.where(torch.rand(t, k, generator=g) < dead_frac, torch.full_like(ids, -1), ids).to(torch.int32)
        a = CA.compact_align_triton(ids, bs, s)
        assert same(a, CA.compact_align_reference(ids, bs, s))
        srt, eid = loop_reference(ids, bs, s)
        post = int(a[2])
        assert post == len(srt) and a[0][:post].tolist() == srt and a[1][: post // bs].tolist() == eid
        assert (a[0][post:] == t * k).all() and (a[1][post // bs :] == 0).all()


def test_big_window_shapes():
    g = torch.Generator().manual_seed(77)
    for t, k, bs, s in [(64, 10, 64, 134), (64, 10, 8, 134), (32, 10, 16, 92), (64, 8, 32, 512)]:
        ids = torch.randint(0, s, (t, k), generator=g).to(torch.int32)
        ids = torch.where(torch.rand(t, k, generator=g) < 0.4, torch.full_like(ids, -1), ids)
        assert same(CA.compact_align_triton(ids, bs, s), CA.compact_align_reference(ids, bs, s)), (t, k, bs, s)


def test_out_of_range_int64_noncontiguous_and_hot_expert():
    g = torch.Generator().manual_seed(5)
    ids = torch.randint(-3, 100, (12, 7), generator=g)  # ids >= S and < 0 are dead
    assert same(CA.compact_align_triton(ids, 16, 92), CA.compact_align_reference(ids, 16, 92))  # int64
    wide = torch.randint(-1, 20, (12, 14), generator=g).to(torch.int32)
    view = wide[:, ::2]  # not contiguous
    assert not view.is_contiguous()
    assert same(CA.compact_align_triton(view, 8, 20), CA.compact_align_reference(view.contiguous(), 8, 20))
    hot = torch.full((50, 3), 4, dtype=torch.int32)  # one expert, 150 lanes across several lane chunks
    assert same(CA.compact_align_triton(hot, 16, 8), CA.compact_align_reference(hot, 16, 8))
    one = torch.tensor([[5]], dtype=torch.int32)
    assert same(CA.compact_align_triton(one, 8, 6), CA.compact_align_reference(one, 8, 6))


def test_static_shapes_and_graph_safety():
    for t, k, bs, s in [(1, 10, 8, 92), (64, 10, 64, 134)]:
        a = CA.compact_align_triton(torch.full((t, k), -1, dtype=torch.int32), bs, s)
        b = CA.compact_align_triton(torch.zeros((t, k), dtype=torch.int32), bs, s)
        L = CA.compact_sorted_len(t * k, s, bs)
        assert a[0].shape == b[0].shape == (L,) and a[1].shape == b[1].shape == (L // bs,) and a[2].shape == (1,)
        assert int(a[2]) == 0 and (a[0] == t * k).all()


def test_dispatch_env_and_refusals(monkeypatch):
    ids = torch.randint(0, 10, (3, 4), generator=torch.Generator().manual_seed(1)).to(torch.int32)
    ref = CA.compact_align_reference(ids, 8, 10)
    calls = []
    monkeypatch.setattr(CA, "compact_align_triton", lambda *a: (calls.append("triton"), ref)[1])
    monkeypatch.setattr(CA, "compact_align_reference", lambda *a: (calls.append("torch"), ref)[1])
    monkeypatch.delenv(CA.COMPACT_ALIGN_ENV, raising=False)
    CA.compact_align(ids, 8, 10)  # CPU tensor + TRITON_INTERPRET=1 -> triton
    monkeypatch.setenv(CA.COMPACT_ALIGN_ENV, "torch")
    CA.compact_align(ids, 8, 10)
    monkeypatch.setenv(CA.COMPACT_ALIGN_ENV, "auto")
    CA.compact_align(ids, 8, CA.MAX_TRITON_SLOTS + 1)  # beyond the limit -> torch
    monkeypatch.setenv(CA.COMPACT_ALIGN_ENV, "triton")
    CA.compact_align(ids, 8, 10)
    assert calls == ["triton", "torch", "torch", "triton"]
    monkeypatch.setenv(CA.COMPACT_ALIGN_ENV, "bogus")
    with pytest.raises(ValueError, match="auto|triton|torch"):
        CA.compact_align(ids, 8, 10)
    monkeypatch.undo()  # the real implementations from here on
    with pytest.raises(ValueError):
        CA.compact_align_triton(ids, 0, 10)
    with pytest.raises(ValueError, match="num_slots"):
        CA.compact_align_triton(ids, 8, CA.MAX_TRITON_SLOTS + 1)
    assert CA.triton_supported(512) and not CA.triton_supported(513) and CA.triton_supported(1)


def test_auto_mode_needs_the_fast_align(monkeypatch):
    monkeypatch.setenv(G.MARLIN_CALL_ENV, "auto")  # auto is opt-in since 26.10. (the default is filtered)
    monkeypatch.delenv(CA.COMPACT_ALIGN_ENV, raising=False)
    monkeypatch.delenv(G.COMPACT_MAX_TOKENS_ENV, raising=False)
    assert G.resolve_mode(None, 4, 92) == "compact" and G.resolve_mode(None, 8, 134) == "compact" and G.resolve_mode(None, 4) == "compact"
    assert G.resolve_mode(None, 9, 92) == "filtered" and G.resolve_mode(None, 65, 92) == "filtered"
    assert G.resolve_mode(None, 4, 600) == "filtered", "slots beyond the Triton limit: the torch align would make compact lose"
    monkeypatch.setenv(CA.COMPACT_ALIGN_ENV, "torch")
    assert G.resolve_mode(None, 4, 92) == "filtered"
    assert G.resolve_mode("compact", 4, 92) == "compact", "an explicit mode is never rewritten"
    monkeypatch.delenv(CA.COMPACT_ALIGN_ENV)
    monkeypatch.setenv(G.COMPACT_MAX_TOKENS_ENV, "0")
    assert G.resolve_mode(None, 1, 92) == "filtered", "MAX_TOKENS=0 pins decode to filtered"
