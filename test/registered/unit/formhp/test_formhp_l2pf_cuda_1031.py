# SPDX-License-Identifier: Apache-2.0
"""formhp-d1overlap-1031 (D1b): GPU tests of FORMHP-L2PF (one card, < 1 GiB; run inside a gpuq window; skipped without CUDA).

* the REAL kernel, REAL streams, a CUDA-graph CAPTURE with the fork after each window and the one join after the last (formhp_l2pf.after_window called as the window does): the capture
  succeeds (no unjoined stream), the replay runs, and the chain's output is BIT-IDENTICAL with and without the prefetch (a prefetch is a cache hint);
* the self-test of ``_prepare`` passes on the card;
* the prefetch kernel over an arbitrary range list changes no byte of the ranges.
"""

from __future__ import annotations

import types

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def _fresh(monkeypatch, n_layers=6, mib=8):
    from flliper.srt import formhp_l2pf as P

    for k in ("FLLIPER_FORMHP_L2PF", "FLLIPER_FORMHP_L2PF_MIB"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_L2PF_MIB", "16")
    P.reset_for_tests()
    dev = torch.device("cuda", 0)
    ws = [torch.randn(mib * 2**20 // 2, device=dev, dtype=torch.bfloat16) for _ in range(n_layers)]
    P._S.layers = {o: types.SimpleNamespace(w=ws[o]) for o in range(n_layers)}
    monkeypatch.setattr(P, "_decoder_layer_tensors", lambda layer: [("self_attn.qkv.weight", layer.w)])
    return P, dev, ws


def _chain(P, dev, ws, x, with_prefetch):
    """a decode round: layer l's 'dense' = x * w_l.sum(), then the window's end hook"""
    h = types.SimpleNamespace(is_cuda=True, device=dev)
    y = x
    for l, w in enumerate(ws):
        y = y * 1.0001 + w[:1024].float().sum() * 0.0 + w[:1].float()
        if with_prefetch:
            P.after_window(len(ws), l, h)
    return y


def test_selftest_passes_and_forks_join_in_a_capture_and_the_output_is_bit_identical(monkeypatch):
    P, dev, ws = _fresh(monkeypatch)
    x = torch.randn(1024, device=dev)
    ref = _chain(P, dev, ws, x, with_prefetch=False)
    # eager round: prepares (self-test on the card), forks, joins
    eager = _chain(P, dev, ws, x, with_prefetch=True)
    torch.cuda.synchronize()
    assert P._S.prepared and not P._S.broken, P._S.why
    assert P._S.forks == len(ws) - 1 and P._S.joins == 1 and not P._S.open
    assert torch.equal(eager, ref)
    # capture
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        _chain(P, dev, ws, x, with_prefetch=True)
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = _chain(P, dev, ws, x, with_prefetch=True)
    assert not P._S.open and not P._S.broken
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, ref)


def test_the_kernel_changes_no_byte_of_the_ranges(monkeypatch):
    from flliper.jit_kernel import l2_prefetch as k

    dev = torch.device("cuda", 0)
    bufs = [torch.randint(0, 255, (n,), dtype=torch.uint8, device=dev) for n in (1 << 20, 3 << 20, (5 << 20) + 16, 4096)]
    refs = [b.clone() for b in bufs]
    r = torch.zeros((8, 2), dtype=torch.int64)
    for i, b in enumerate(bufs):
        r[i, 0], r[i, 1] = int(b.data_ptr()), (b.numel() // 16) * 16
    k.load()
    k.prefetch(r.to(dev), len(bufs), 8)
    torch.cuda.synchronize()
    assert all(torch.equal(a, b) for a, b in zip(bufs, refs))
