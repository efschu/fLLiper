# SPDX-License-Identifier: Apache-2.0
"""§96 the dense sampler filter in row chunks (5-card form 230v5h runs 3+4: OOM 116 MiB in ``filter_dense``'s sort of the eager verify, selacc's capture having
failed -- the filter sorted every row at once, ~28 bytes an element at peak against the 3 booked copies of the [rows, vocab] matrix).

Pinned here (CPU only, plain pytest, never -n):
  * chunked == one-shot bit for bit, for every filter flag combination x both modes x rows with TIES (the stable sort on both sides) x row counts that do and do not
    divide by the chunk;
  * the chunk row count follows the budget (vocab 248320 / 40 rows / 48 MiB -> 6 rows -> 7 chunks; 0 = one shot);
  * the sort never sees more rows than the chunk (mutant: one shot -> red), the full path ``_build_parity_target_probs`` equals the one-shot result at a tiny budget;
  * the ON line once per shape, FEATURE-EFFECT ``sampler-dense-chunk`` registered.
"""

import itertools
import logging

import pytest
import torch

from flliper.srt.speculative import dflash_utils as du
from flliper.srt.speculative import formhp_sampler_parity as sp

V = 2000


def _probs(n, seed=7, ties=True):
    g = torch.Generator().manual_seed(seed)
    lg = torch.randn(n, V, generator=g) * 2.0
    if ties:
        lg = torch.round(lg * 4.0) / 4.0           # many equal logits -> equal probabilities
    return torch.softmax(lg, dim=-1)


def _args(n, k, p, mp):
    g = torch.Generator().manual_seed(11)
    return dict(
        top_ks=torch.randint(1, 80, (n,), generator=g, dtype=torch.int64) if k else None,
        top_ps=(torch.rand(n, generator=g) * 0.5 + 0.4) if p else None,
        min_ps=(torch.rand(n, generator=g) * 0.2) if mp else None,
        need_k=k, need_p=p, need_min_p=mp,
    )


def _one_shot(probs, a, mode):
    with_env = sp.filter_dense  # same function, budget 0
    return with_env(probs, mode=mode, **a)


@pytest.mark.parametrize("n", [1, 5, 13])
@pytest.mark.parametrize("k,p,mp", [c for c in itertools.product([False, True], repeat=3) if any(c)])
@pytest.mark.parametrize("mode", [sp.MODE_JOINT, sp.MODE_TOPK_FIRST_MINP])
def test_chunked_equals_one_shot_bit_for_bit(monkeypatch, n, k, p, mp, mode):
    probs = _probs(n)
    a = _args(n, k, p, mp)
    monkeypatch.setenv("FLLIPER_FORMHP_SAMPLER_DENSE_CHUNK_MIB", "0")
    ref = sp.filter_dense(probs.clone(), mode=mode, **a)
    # a budget of 3 rows' transient -> chunks of 3 rows (n=5: 3+2, n=13: 3x4+1)
    monkeypatch.setenv("FLLIPER_FORMHP_SAMPLER_DENSE_CHUNK_MIB", str(3 * V * sp.DENSE_BYTES_PER_ELEMENT / 2**20))
    assert sp.dense_chunk_rows(n, V) == min(n, 3)
    got = sp.filter_dense(probs.clone(), mode=mode, **a)
    assert torch.equal(got, ref)


def test_the_chunk_rows_follow_the_budget():
    assert sp.dense_chunk_rows(40, 248320, 48.0) == 6 and (40 + 5) // 6 == 7
    assert sp.dense_chunk_rows(40, 248320, 0.0) == 40
    assert sp.dense_chunk_rows(4, 248320, 48.0) == 4              # the budget covers all rows: one shot
    assert sp.dense_chunk_rows(40, 248320, 0.001) == 1            # never below one row


def test_the_sort_never_sees_more_rows_than_the_chunk(monkeypatch):
    seen = []
    real = torch.Tensor.sort

    def spy(self, *a, **kw):
        seen.append(int(self.shape[0]))
        return real(self, *a, **kw)

    monkeypatch.setattr(torch.Tensor, "sort", spy)
    monkeypatch.setenv("FLLIPER_FORMHP_SAMPLER_DENSE_CHUNK_MIB", str(4 * V * sp.DENSE_BYTES_PER_ELEMENT / 2**20))
    sp.filter_dense(_probs(10), mode=sp.MODE_JOINT, **_args(10, True, True, False))
    assert seen and max(seen) <= 4 and sum(seen) == 10
    seen.clear()
    monkeypatch.setenv("FLLIPER_FORMHP_SAMPLER_DENSE_CHUNK_MIB", "0")
    sp.filter_dense(_probs(10), mode=sp.MODE_JOINT, **_args(10, True, True, False))
    assert seen == [10]                                           # the switch = one shot as before


def test_the_full_verify_path_equals_the_one_shot_result(monkeypatch):
    n_req, draft = 3, 4
    g = torch.Generator().manual_seed(5)
    logits = torch.randn(n_req * draft, V, generator=g) * 2.0

    class Info:
        temperatures = torch.full((n_req, 1), 0.8)
        top_ks = torch.full((n_req,), 1 << 30, dtype=torch.int32)    # top_k >= vocab: the dense path
        top_ps = torch.full((n_req,), 0.9)
        min_ps = torch.zeros(n_req)
        need_top_k_sampling = True
        need_top_p_sampling = True
        need_min_p_sampling = False

    def run():
        return du.build_dflash_verify_target_probs(next_token_logits=logits, sampling_info=Info, draft_token_num=draft, bs=n_req, use_sparse_topk=True)

    monkeypatch.setenv("FLLIPER_FORMHP_SAMPLER_DENSE_CHUNK_MIB", "0")
    ref = run()
    monkeypatch.setenv("FLLIPER_FORMHP_SAMPLER_DENSE_CHUNK_MIB", "0.001")   # one row a chunk
    assert torch.equal(run(), ref)


def test_on_line_once_per_shape_and_the_effect(caplog, monkeypatch):
    from flliper.srt import feature_effect as fe

    sp.STATS["shapes"].clear()
    monkeypatch.setenv("FLLIPER_FORMHP_SAMPLER_DENSE_CHUNK_MIB", str(2 * V * sp.DENSE_BYTES_PER_ELEMENT / 2**20))
    with caplog.at_level(logging.INFO):
        for _ in range(3):
            sp.filter_dense(_probs(6), mode=sp.MODE_JOINT, **_args(6, True, True, False))
    lines = [m for m in caplog.messages if "dense filter rows=6" in m]
    assert len(lines) == 1 and "3 chunk(s) of 2 row(s)" in lines[0] and "§96" in lines[0]
    rec = fe._FEATURES.get(sp.FE_NAME)
    assert rec is not None and rec.counters.get("dense_calls", 0) >= 3 and rec.counters.get("chunked_calls", 0) >= 3


# ---------------------------------------------------------------- the capture pool is booked by name (§96)
def test_the_decode_capture_pool_is_booked_by_name(monkeypatch):
    from flliper.srt import formhp_chunk_fit as cf
    from flliper.srt import formhp_plan as fp

    monkeypatch.setitem(cf._VERIFY_GEOM, "seats", 0)
    assert fp.decode_capture_pool_mib() == 136 + 48 + 8                    # the seed while the geometry is not registered
    cf.set_decode_verify_geometry(6, 8, 248320, 4)
    try:
        assert fp.decode_capture_pool_mib() == int(6 * 8 * 248320 * 4 * 3 // 2**20) + 48 + 8
        assert fp.host_post_pool_items_mib()[fp.DECODE_CAPTURE_POOL_ITEM] == fp.decode_capture_pool_mib()
        monkeypatch.setenv("FLLIPER_FORMHP_SAMPLER_DENSE_CHUNK_MIB", "0")
        assert fp.decode_capture_pool_mib() == int(6 * 8 * 248320 * 4 * 3 // 2**20) + 8   # no chunk: the verify copies alone
        monkeypatch.setenv("FLLIPER_FORMHP_CAPTURE_POOL_BOOK", "0")
        assert fp.decode_capture_pool_mib() == 0 and fp.DECODE_CAPTURE_POOL_ITEM not in fp.host_post_pool_items_mib()
        monkeypatch.delenv("FLLIPER_FORMHP_CAPTURE_POOL_BOOK")
        monkeypatch.setenv("FLLIPER_FORMHP_SELACC_GRAPH", "0")
        assert fp.decode_capture_pool_mib() == 0                           # no selacc graph, no pool
    finally:
        cf.set_decode_verify_geometry(0, 0, 0, 4)


def test_the_ledger_books_the_capture_pool_at_serve():
    from flliper.srt import formhp_plan as fp
    from flliper.srt import formhp_vram_ledger as vl

    assert vl._RUNTIME_ITEM_PHASE[fp.DECODE_CAPTURE_POOL_ITEM] == "serve"
