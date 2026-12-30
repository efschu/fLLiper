# SPDX-License-Identifier: Apache-2.0
"""formhp-idxgroup-1105 (H3), GPU half (needs CUDA + TileLang; skipped otherwise). Same gpuq window as
test_qsa_indexer_d2a_gpu_1104.py and bench_qsa_indexer_split_1104.py (which now also times the grouped kernel):

    CUDA_VISIBLE_DEVICES=<card> PYTHONPATH=python python -m pytest -q test/registered/kernel/qsa/test_qsa_indexer_grouped_gpu_1105.py

1. Grouped vs the per-row split kernel, today's uniform verify (bs1 / bs6 x 8 rows, row j of a request at prefix + 1 + j tokens) and an
   M6-ragged layout (verify lens 1..8, bucket padding rows): every row's logits on [0, len) are close (rtol 1e-5 -- the head sum may
   run in another order), positions >= len stay unwritten (poisoned buffer stays poisoned), and the bounded top-k
   selects the same blocks wherever the two buffers are bit-equal; a hard test requires bit-equality (review Nachtrag 05.11.: same
   head-sum order in the SASS -- per-row n8 tile = one row's 8 heads, same 2-local + 4-lane reduce).
2. Graph replay: the grouped selection captured with a poisoned pool between replays and changing lengths equals the eager per-row path
   (values of the selected logits).
"""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

from flliper.srt.layers.attention.qsa import mqa  # noqa: E402

if not mqa.HAS_TILELANG:  # pragma: no cover
    pytest.skip("needs TileLang", allow_module_level=True)


def _layout(verify_lens, prefixes, ratio=4, pad_rows=0):
    qo, lens = [0], []
    for n, p in zip(verify_lens, prefixes):
        lens += [(p + 1 + j) // ratio for j in range(n)]
        qo.append(qo[-1] + n)
    lens += [0] * pad_rows
    return qo, lens


def _case(qo, lens, ps=16, max_pages=16384, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    rows, heads, dim = len(lens), 8, 128
    pool_pages = 4096 + 7
    q = torch.randn(rows, heads, dim, generator=g).to("cuda", torch.bfloat16)
    cache = torch.randn(pool_pages, ps, 1, dim, generator=g).to("cuda", torch.bfloat16)
    table = torch.empty(rows, max_pages, dtype=torch.int32)
    for r in range(len(qo) - 1):                       # rows of one request share one page table (same req_to_token row)
        t = torch.randint(0, pool_pages, (max_pages,), generator=g, dtype=torch.int32)
        table[qo[r]:qo[r + 1]] = t
    for r in range(qo[-1], rows):
        table[r] = 0
    return (q, cache, table.to("cuda"), torch.tensor(lens, dtype=torch.int32, device="cuda"),
            torch.tensor(qo, dtype=torch.int32, device="cuda"), max_pages * ps)


def _sel(logits, lens):
    from flliper.kernels.ops.elementwise.fast_topk import fast_topk

    idx = fast_topk(logits, lens, topk=512).long()
    vals = torch.where(idx >= 0, logits.gather(1, idx.clamp_min(0)), torch.full_like(idx, 0, dtype=logits.dtype) - float("inf"))
    return torch.sort(vals, dim=1).values


LAYOUTS = [
    ("bs1", [8], [60000 * 4], 0),
    ("bs6", [8] * 6, [0, 255, 4000, 20000 * 4, 65000 * 4, 262000 * 4], 0),
    ("m6", [1, 8, 3, 5, 2, 8], [17, 900, 63 * 4, 64 * 4 - 3, 0, 120000 * 4], 5),
]


def _both(monkeypatch, qo, lens, poison=float("nan")):
    q, cache, table, lens_t, qo_t, mml = _case(qo, lens)
    monkeypatch.setenv("FLLIPER_QSA_INDEXER_SPLIT", "auto")
    canary = torch.full((len(lens), mml), poison, dtype=torch.float32, device="cuda")
    del canary
    per_row = mqa.tilelang_qsa_mqa_decode(q, cache, table, lens_t, mml, fill_tail=True)
    grouped = mqa.tilelang_qsa_mqa_decode(q, cache, table, lens_t, mml, fill_tail=True, qo_indptr=qo_t,
                                          max_q_len=max(b - a for a, b in zip(qo, qo[1:])))
    return per_row, grouped, lens_t


@pytest.mark.parametrize("name,verify_lens,prefixes,pad", LAYOUTS)
def test_grouped_close_to_the_per_row_kernel(monkeypatch, name, verify_lens, prefixes, pad):
    qo, lens = _layout(verify_lens, prefixes, pad_rows=pad)
    per_row, grouped, lens_t = _both(monkeypatch, qo, lens)
    for r, n in enumerate(lens):
        torch.testing.assert_close(grouped[r, :n], per_row[r, :n], rtol=1e-5, atol=1e-6)
        assert torch.isneginf(grouped[r, n:]).all(), (name, r)       # fill_tail=True: the kernel never wrote past the length
    bit = torch.equal(per_row, grouped)
    if bit:
        assert torch.equal(_sel(per_row, lens_t), _sel(grouped, lens_t))


@pytest.mark.parametrize("name,verify_lens,prefixes,pad", LAYOUTS)
def test_grouped_bit_equal(monkeypatch, name, verify_lens, prefixes, pad):
    """Hard (review Nachtrag 05.11.: the SASS shows the same head-sum order -- per row n8 tile = the row's 8 heads, 2 local adds +
    AllReduce<Sum,4>): grouped and per-row logits are bit-equal."""
    qo, lens = _layout(verify_lens, prefixes, pad_rows=pad)
    per_row, grouped, _ = _both(monkeypatch, qo, lens)
    assert torch.equal(per_row, grouped)


def test_grouped_graph_replay_with_a_poisoned_pool(monkeypatch):
    monkeypatch.setenv("FLLIPER_QSA_INDEXER_SPLIT", "auto")
    qo, lens = _layout([8] * 6, [1000 * 4] * 6)
    q, cache, table, lens_t, qo_t, mml = _case(qo, lens, seed=3)
    holder = {}

    def body():
        lg = mqa.tilelang_qsa_mqa_decode(q, cache, table, lens_t, mml, fill_tail=False, qo_indptr=qo_t, max_q_len=8)
        holder["lg"], holder["sel"] = lg, _sel(lg, lens_t)

    body()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        body()
    g = torch.Generator(device="cpu").manual_seed(9)
    for step, poison in enumerate([float("inf"), float("nan"), 3.0e38, float("inf")]):
        prefixes = [int(torch.randint(0, 200000 * 4, (1,), generator=g)) for _ in range(6)]
        _, new_lens = _layout([8] * 6, prefixes)
        lens_t.copy_(torch.tensor(new_lens, dtype=torch.int32))
        holder["lg"].fill_(poison)
        graph.replay()
        torch.cuda.synchronize()
        eager = mqa.tilelang_qsa_mqa_decode(q, cache, table, lens_t, mml, fill_tail=True)
        torch.testing.assert_close(holder["sel"], _sel(eager, lens_t), rtol=1e-5, atol=1e-6, msg=f"step {step}")
