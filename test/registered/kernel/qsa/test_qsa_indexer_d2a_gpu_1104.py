# SPDX-License-Identifier: Apache-2.0
"""D2a QSA indexer, GPU half (needs CUDA + TileLang; skipped otherwise). Run in a gpuq window on any card (sm_86 or sm_120):

    CUDA_VISIBLE_DEVICES=<card> PYTHONPATH=python python -m pytest -q test/registered/kernel/qsa/test_qsa_indexer_d2a_gpu_1104.py

1. formhp-idxsplit-1104 (H2): the split kernel's logits are bitwise equal (torch.equal) to the old full-width kernel on every position
   < context_len, for page sizes 16 / 64, rows 1 / 8 / 48, splits 1 / 3 / auto, lengths 0 .. table width, a 1M-wide table (16384 pages
   x 16) and a narrow one -- and the bounded top-k (JIT fast_topk 512) of both is identical.
2. formhp-mqafill-1104 (H4): the unfilled buffer gives the identical top-k with a poisoned allocator (a +inf canary of the buffer's
   size freed right before the allocation, so the caching allocator hands its block to the empty buffer).
3. Graph replay (the open question of plan v8 D2a-1): the decode selection (qsa_mqa_decode fill_tail=False -> fast_topk) captured
   into a CUDA graph; between replays the captured logits block is overwritten with +inf / NaN from outside the graph and the lengths
   change (grow, shrink, 0); every replay's top-k equals the eager filled path's.
"""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

from flliper.srt.layers.attention.qsa import mqa  # noqa: E402

if not mqa.HAS_TILELANG:  # pragma: no cover
    pytest.skip("needs TileLang", allow_module_level=True)


def _fast_topk(logits, lens):
    """The selection as the multiset of selected logit VALUES per row (sorted; -1 slots -> -inf). fast_topk resolves exact ties at the
    threshold by atomic order -- ReLU makes exact 0.0 ties common -- so two runs over the SAME bytes may swap tied indices; the values
    (what the attention then sees as 'the top-k') are the run-independent part. Rows over 512 keys only differ there."""
    from flliper.kernels.ops.elementwise.fast_topk import fast_topk

    idx = fast_topk(logits, lens, topk=512).long()
    vals = torch.where(idx >= 0, logits.gather(1, idx.clamp_min(0)), torch.full_like(idx, 0, dtype=logits.dtype) - float("inf"))
    return torch.sort(vals, dim=1).values


def _case(rows, ps, max_pages, seed, dev="cuda"):
    g = torch.Generator(device="cpu").manual_seed(seed)
    heads, dim = 8, 128
    q = torch.randn(rows, heads, dim, generator=g).to(dev, torch.bfloat16)
    pool_pages = min(max_pages, 4096) + 7
    cache = torch.randn(pool_pages, ps, 1, dim, generator=g).to(dev, torch.bfloat16)
    table = torch.randint(0, pool_pages, (rows, max_pages), generator=g, dtype=torch.int32).to(dev)
    return q, cache, table


def _lengths(rows, full, seed):
    """Row lengths: the LONG ones first (review d2a-review-1104 FIX 3: rows=1 got only length 0, rows=8 only <= 513 -- the bs1 case
    in depth, one row with many groups per CTA, went unchecked), then the edge cases, then random."""
    g = torch.Generator(device="cpu").manual_seed(seed + 1)
    base = [full - 1, full, 0, 1, 63, 64, 65, 511, 512, 513]
    vals = [base[i] if i < len(base) else int(torch.randint(0, full + 1, (1,), generator=g)) for i in range(rows)]
    return torch.tensor([min(v, full) for v in vals], dtype=torch.int32, device="cuda")


@pytest.mark.parametrize("ps,max_pages", [(16, 64), (64, 24), (16, 16384)])
@pytest.mark.parametrize("rows", [1, 8, 48])
@pytest.mark.parametrize("split", ["1", "3", "auto"])
def test_split_kernel_bitwise_equal_to_the_old_grid(monkeypatch, ps, max_pages, rows, split):
    q, cache, table = _case(rows, ps, max_pages, seed=rows * 7 + ps)
    full = max_pages * ps
    if full > 20000:
        # the 1M-wide table: bs1 (rows=1) runs the whole 262143-key depth (4096 groups, one CTA walks them all at split 1);
        # wider row counts stay at 16384 keys (64k tokens) to keep the reference cheap
        full_len = full if rows == 1 else 16384
    else:
        full_len = full
    lens = _lengths(rows, full_len, seed=rows)
    monkeypatch.setenv("FLLIPER_QSA_INDEXER_SPLIT", "off")
    old = mqa.tilelang_qsa_mqa_decode(q, cache, table, lens, full, fill_tail=True)
    monkeypatch.setenv("FLLIPER_QSA_INDEXER_SPLIT", split)
    new = mqa.tilelang_qsa_mqa_decode(q, cache, table, lens, full, fill_tail=True)
    for b, n in enumerate(lens.tolist()):
        assert torch.equal(old[b, :n], new[b, :n]), (b, n)
        assert torch.isneginf(new[b, n:]).all()
    assert torch.equal(_fast_topk(old, lens), _fast_topk(new, lens))


@pytest.mark.parametrize("poison", [float("inf"), float("nan")])
def test_nofill_topk_identical_with_a_poisoned_allocator(poison):
    rows, ps, max_pages = 48, 16, 2048
    q, cache, table = _case(rows, ps, max_pages, seed=11)
    full = max_pages * ps
    lens = _lengths(rows, full, seed=5)
    filled = mqa.tilelang_qsa_mqa_decode(q, cache, table, lens, full, fill_tail=True)
    ref = _fast_topk(filled, lens)
    canary = torch.full((rows, full), poison, dtype=torch.float32, device="cuda")
    del canary
    lean = mqa.tilelang_qsa_mqa_decode(q, cache, table, lens, full, fill_tail=False)
    for b, n in enumerate(lens.tolist()):
        assert torch.equal(filled[b, :n], lean[b, :n])
    assert torch.equal(ref, _fast_topk(lean, lens))


def test_graph_replay_topk_equals_the_eager_filled_path():
    rows, ps, max_pages = 48, 16, 16384           # the 1M page-table width of a captured verify graph
    q, cache, table = _case(rows, ps, max_pages, seed=21)
    full = max_pages * ps
    lens = torch.zeros(rows, dtype=torch.int32, device="cuda")
    q_static = q.clone()
    holder = {}

    def body():
        logits = mqa.tilelang_qsa_mqa_decode(q_static, cache, table, lens, full, fill_tail=False)
        holder["logits"] = logits
        holder["idx"] = _fast_topk(logits, lens)

    lens.copy_(_lengths(rows, 9000, seed=1))
    body()                                         # warm-up / compile outside the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        body()
    for step, (seed, top, poison) in enumerate([(2, 9000, float("inf")), (3, 300, float("nan")), (4, 16000, float("inf")),
                                                (5, 0, float("nan")), (6, 4096, 3.0e38)]):
        holder["logits"].fill_(poison)             # the replay's buffer holds garbage before the kernel runs
        new_lens = _lengths(rows, top, seed=seed) if top else torch.zeros(rows, dtype=torch.int32, device="cuda")
        lens.copy_(new_lens)
        q_static.copy_(torch.randn_like(q_static, dtype=torch.float32).to(torch.bfloat16))
        graph.replay()
        torch.cuda.synchronize()
        eager = mqa.tilelang_qsa_mqa_decode(q_static, cache, table, lens, full, fill_tail=True)
        assert torch.equal(holder["idx"], _fast_topk(eager, lens)), step
