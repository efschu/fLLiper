# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1221 (d): the SDSA indexer's fused top-k (Basalt's radix select, kernels.ops.elementwise.sdsa_topk) -- the selection it makes,
against today's.

Pinned (CPU; the kernel itself is held against the same reference by its boot selftest, ``SDSA-TOPK SELFTEST OK``):
  * the reference is the set ``torch.topk`` gives over a row's causal keys, a tie at the k-th key to the LOWER position, in ascending
    position order, mapped through the page table (or the positions), -1 behind; a row with <= k causal keys takes all of them;
  * on tie-free rows it is exactly today's ``index_topk`` set (two-stage, tiled) -- where the k-th key is tied across tiles the two may
    take different tied positions of the SAME score (named, ``SELECTION_NOTE``); MUTANT: a reference without the position tie rule
    differs from torch.topk's set on tie-rich rows;
  * Basalt's chunking rule (``plan``), the kernel source's entry points, the model's pool path wired to it (slots; positions for the
    staged prefill), the switch and the boot selftest.
"""

from __future__ import annotations

import os
import re

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.kernels.ops.elementwise import sdsa_topk as st  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))


def _topk_lower_ties(row: torch.Tensor, k: int) -> list:
    """torch.topk's set with the k-th key's ties resolved to the lower positions (the rule the kernel and torch's radix select share)."""
    n = int(row.shape[0])
    vals = row.tolist()
    order = sorted(range(n), key=lambda i: (-vals[i], i))
    return sorted(order[:k])


def test_the_reference_is_the_causal_topk_lower_ties_in_position_order():
    g = torch.Generator().manual_seed(7)
    sc = torch.randn(3, 500, generator=g)
    sc[1, :300] = torch.round(sc[1, :300] * 2) / 2                       # many tied keys
    pos = torch.tensor([499, 250, 30], dtype=torch.int32)
    k = 64
    got = st.sdsa_topk_ref(sc, pos, None, k)
    for b in range(3):
        n = int(pos[b]) + 1
        want = _topk_lower_ties(sc[b, :n], k) if n > k else list(range(n))
        assert got[b, : len(want)].tolist() == want, b
        assert (got[b, len(want):] == -1).all()
    # through a page table: the slots of the same positions
    page = torch.randperm(500, generator=g).to(torch.int32)
    slots = st.sdsa_topk_ref(sc, pos, page, k)
    assert torch.equal(slots[got >= 0], page[got[got >= 0].long()])
    assert (slots[got < 0] == -1).all()


def test_order_keys_follow_float_order():
    x = torch.tensor([-float("inf"), -2.0, -0.0, 0.0, 1e-30, 3.0, float("inf")])
    k = st.order_keys(x)
    assert (k[1:] >= k[:-1]).all() and int(k[2]) < int(k[3])            # -0 below +0, strictly increasing elsewhere
    assert int(k.min()) >= 0 and int(k.max()) <= 0xFFFFFFFF


def test_on_tie_free_rows_it_is_todays_index_topk_set():
    g = torch.Generator().manual_seed(11)
    k = 128
    for width in (200, 5000, 40000):
        sc = torch.randn(4, width, generator=g)
        pos = torch.tensor([width - 1, width // 2, k // 2, width - 7], dtype=torch.int32)
        col = torch.arange(width)
        masked = sc.masked_fill(col[None, :] > pos[:, None].long(), float("-inf"))
        idx = M.index_topk(masked, min(k, width))                         # today's (two-stage above INDEX_TOPK_TILED_FROM x k keys)
        dead = idx > pos[:, None].long()
        ref = st.sdsa_topk_ref(sc, pos, None, k)
        for b in range(4):
            today = sorted(int(i) for i, d in zip(idx[b].tolist(), dead[b].tolist()) if not d)
            new = [int(i) for i in ref[b].tolist() if i >= 0]
            assert new == today, (width, b)


def test_a_tie_across_tiles_is_named_not_hidden():
    """The k-th key tied across tiles: today's two-stage pick and the lower-position rule may take different tied positions -- every
    difference is a position of the SAME score (the set of scores is equal)."""
    k, width = 64, 64 * 64 * 4
    sc = torch.zeros(1, width) - 1.0
    hot = torch.arange(0, width, 97)[: k + 40]                             # more equal maxima than k, spread over many tiles
    sc[0, hot] = 5.0
    pos = torch.tensor([width - 1], dtype=torch.int32)
    idx = M.index_topk(sc, k)[0].tolist()
    ref = [int(i) for i in st.sdsa_topk_ref(sc, pos, None, k)[0].tolist()]
    assert ref == sorted(hot.tolist())[:k]                                # the lower positions
    assert sorted(float(sc[0, i]) for i in idx) == sorted(float(sc[0, i]) for i in ref)     # the same scores either way
    assert "lower position" in st.SELECTION_NOTE and "tile order" in st.SELECTION_NOTE


def test_mutant_without_the_position_tie_rule_is_caught():
    g = torch.Generator().manual_seed(3)
    sc = torch.round(torch.randn(1, 3000, generator=g) * 2) / 2
    pos = torch.tensor([2999], dtype=torch.int32)
    k = 100

    def mutant(scores, p, page, kk):                                      # ties by the HIGHER position
        keys = st.order_keys(scores.float()).numpy()
        n = int(p[0]) + 1
        order = np.lexsort((-np.arange(n), 0xFFFFFFFF - keys[0, :n]))
        return sorted(order[:kk].tolist())

    assert mutant(sc, pos, None, k) != _topk_lower_ties(sc[0], k)
    assert st.sdsa_topk_ref(sc, pos, None, k)[0].tolist() == _topk_lower_ties(sc[0], k)


def test_basalts_chunk_rule():
    assert st.plan(4, 2048, 32767, 170) == (1, 0)                        # below 32768 keys: one block a row
    chunks, chunk = st.plan(4, 2048, 1 << 20, 170)                         # 1M keys, a decode row group: min(128, 170 // 4, 64)
    assert chunks == 42 and chunk == ((((1 << 20) + 41) // 42) + 1023) // 1024 * 1024 and chunk * chunks >= 1 << 20
    assert st.plan(128, 2048, 1 << 20, 170) == (1, 0)                     # a wide prefill call: the SMs are full with one block a row
    assert st.plan(8, 2048, 100000, 170)[0] == 13                         # by keys: ceil(100000 / 8192)
    assert st.plan(1, 2048, 1 << 20, 170)[0] == st.TOP_MAX_CHUNKS


def test_the_kernel_source_carries_the_entry_points_and_basalts_rule():
    src = open(os.path.join(ROOT, "python", "flliper", "jit_kernel", "csrc", "elementwise", "sdsa_topk.cuh")).read()
    for fn in ("static void rows(", "static void chunks(", "static void merge(", "static void group(", "static void merge_groups("):
        assert fn in src, fn
    assert "MIT License, Copyright (c) 2026 Jesus Gulfo" in src
    assert "return page ? page[i] : (int32_t)i;" in src                   # positions when no page is given (the staged prefill)
    assert src.count("fill_all(o, page, n, k);") == 3                     # every final stage takes a short row whole
    py = open(st.__file__).read()
    for w in ("rows", "chunks", "merge", "group", "merge_groups"):
        assert f'("{w}", "SdsaTopKKernel::{w}")' in py


def test_the_pool_path_uses_it_for_slots_and_staged_positions():
    src = open(M.__file__).read()
    body = src[src.index("def _mqa_pool_attend"):src.index("SparseMQAMixer.pool_attend = _mqa_pool_attend")]
    # v100 p3: the staged prefill takes positions (no page), every other pass the slots -- through the request's row, or (PageRows) the
    # runtime's table read in place at the request's row index
    assert ("picks=(sdsa_topk_slots(sc,p32,None,topk)ifselisnotNoneelsesdsa_topk_slots(sc,p32,kpage,topk,**kkw))"
            in "".join(body.split()))
    assert re.search(r"if SDSA_TOPK:", body) and "idx = index_topk(sc, k_n)" in body       # the old path stays behind the switch
    assert body.count("dsa_index_scores(") == 2                                             # one score call a path, shared by both top-k forms
    assert "sel[a - r0 : e - r0] = picks" in body and "rows = picks" in body
    assert 'logger.info("SDSA-TOPK SELFTEST OK %s; %s", _sdsa.selftest(self.home), _sdsa.SELECTION_NOTE)' in src


def test_the_switch(monkeypatch):
    monkeypatch.delenv(st.SWITCH_ENV, raising=False)
    assert st.on()
    monkeypatch.setenv(st.SWITCH_ENV, "0")
    assert not st.on()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the kernel runs on a card (the boot selftest holds it there)")
def test_the_kernel_against_the_reference():
    st.selftest(torch.device("cuda", 0), k=2048)


def test_off_the_card_it_is_the_reference():
    """A CPU tensor (or a test's tensor that only says is_cuda) takes the exact reference: the same selection, no JIT build."""
    g = torch.Generator().manual_seed(5)
    sc = torch.randn(3, 900, generator=g)
    pos = torch.tensor([899, 400, 10], dtype=torch.int32)
    page = torch.randperm(900, generator=g).to(torch.int32)
    assert torch.equal(st.sdsa_topk_slots(sc, pos, page, 128), st.sdsa_topk_ref(sc, pos, page, 128))
    assert torch.equal(st.sdsa_topk_slots(sc, pos, None, 128), st.sdsa_topk_ref(sc, pos, None, 128))
