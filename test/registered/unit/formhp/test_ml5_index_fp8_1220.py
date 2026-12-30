# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1220 (k36): Mistral Large 5's index keys in fp8 as Basalt keeps them (release params.json ``dsa.fp8_indexer``; Basalt
``include/basalt/models/mistral5/kernels.hpp`` kIdxRowBytes = 128 + 4, ``src/models/mistral5/kernels/sdsa.cu`` pow2_scale / fp8_group /
idx_prepare_stage, MIT): 128 e4m3 codes (SATFINITE, round half to even) of ``key / s`` and ``s`` as fp32, ``s`` = the power of two at or above
``amax / 448``. 132 B a key against 256 B bf16 -- the biggest post on the 5090 (2 097 152 slots x 8 layers: 4.000 -> 2.062 GiB).
Default ON (``FLLIPER_ML5_INDEX_FP8``).

Pinned here, each with its mutant: the recipe against an independent rendering of Basalt's (nearest e4m3 by table, ties to the even code,
the power-of-two scale by its bits), the Triton writer bit-identical to it (ties, subnormals, zero rows, -0), the pool (132-B rows, the
writer, moves), the SCORE KERNEL over the fp8 rows bit-identical to the bf16 kernel over the dequantised keys (the scale is a power of
two: ``s x (q . codes)`` is ``q . (codes x s)``), its top-k, and the forgotten scale as the mutant. CPU only (the Triton interpreter)."""

from __future__ import annotations

import os
import struct

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

DK = 128


@pytest.fixture(scope="module", autouse=True)
def _triton_interpreter():
    from flliper.test.triton_interpret import interpreted_kernels

    with interpreted_kernels():
        yield


@pytest.fixture()
def sm():
    from flliper.srt.mem_cache import sparse_mqa_kv_pool as m

    return m


# ------------------------------------------------------------------------------------------------------------------ Basalt's recipe, rendered apart
_POS_CODES = list(range(0x00, 0x7F))                                   # 0x7F is NaN in e4m3fn
_POS_VALS = [float(v) for v in torch.tensor(_POS_CODES, dtype=torch.uint8).view(torch.float8_e4m3fn).float()]


def _e4m3(x: float) -> int:
    """The nearest e4m3 code of ``x`` (saturating at +-448, a tie to the even code): Basalt's ``__nv_cvt_float_to_fp8(x, __NV_SATFINITE,
    __NV_E4M3)``, by table -- not torch's cast."""
    if x != x:
        return 0x7F
    a = min(abs(x), 448.0)
    best = min(abs(v - a) for v in _POS_VALS)
    cand = [c for c, v in zip(_POS_CODES, _POS_VALS) if abs(v - a) == best]
    c = cand[0] if len(cand) == 1 else [c for c in cand if c % 2 == 0][0]
    return c | (0x80 if np.signbit(np.float32(x)) else 0)


def _basalt_row(x: np.ndarray) -> bytes:
    x = x.astype(np.float32)
    amax = np.float32(np.max(np.abs(x)))
    s = np.float32(amax / np.float32(448.0))                            # amax / 448.0f
    if s == 0:
        p2 = np.float32(0.0)
    else:
        b = np.array([s], dtype=np.float32).view(np.uint32)[0]
        p2 = np.array([(int(b) + 0x7FFFFF) & 0x7F800000], dtype=np.uint32).view(np.float32)[0]
    inv = np.float32(0.0) if p2 == 0 else np.float32(np.float32(1.0) / p2)
    codes = bytes(_e4m3(float(np.float32(v * inv))) for v in x)
    return codes + struct.pack("<f", float(p2))


def _rows():
    """Random rows over six decades, a zero row, a row at an exact power-of-two scale, the ties of normals and subnormals, -0."""
    g = torch.Generator().manual_seed(21)
    x = torch.randn(24, DK, generator=g) * (10.0 ** torch.randint(-4, 3, (24, 1), generator=g).float())
    special = torch.zeros(4, DK)
    special[1, 0] = 448.0 * 2.0 ** -3                                   # amax / 448 = 2^-3 exactly: no rounding up
    special[1, 1:6] = torch.tensor([-17.0, 0.1, 3.3, -0.0, 55.0]) * 2.0 ** -3
    special[2, 0] = 448.0                                               # scale 1: the codes are the values
    ties = [1.0625, 1.1875, 432.0, 2.0 ** -10, 1.5 * 2.0 ** -9, 2.5 * 2.0 ** -9, 0.3, -1.0625, -432.0, 3.0 * 2.0 ** -10]
    special[2, 1: 1 + len(ties)] = torch.tensor(ties)
    special[3, :] = -0.0                                                # a zero row of -0: scale 0, the codes -0 (0x80)
    return torch.cat([x, special])


def test_the_recipe_is_basalts(sm):
    x = _rows()
    got = sm.quant_index_rows(x)
    assert tuple(got.shape) == (x.shape[0], 132) and got.dtype == torch.uint8
    for i in range(x.shape[0]):
        assert bytes(got[i].tolist()) == _basalt_row(x[i].numpy()), i
    sc = got[:, DK:].contiguous().view(torch.float32).reshape(-1)
    assert float(sc[25]) == 2.0 ** -3 and float(sc[26]) == 1.0 and float(sc[24]) == 0.0
    assert bool(torch.all((sc == 0) | (torch.frexp(sc).mantissa == 0.5)))   # every scale a power of two
    # dequantised: code x scale, within half an e4m3 step of the value
    deq = sm.dequant_index_rows(got, DK)
    assert torch.equal(deq[26, 1:5], torch.tensor([1.0, 1.25, 448.0, 0.0]))     # the ties went to the even code
    err = (deq - x).abs() / sc.clamp_min(1e-30)[:, None]
    assert float(err[:24].max()) <= 16.0                                 # |x / s| <= 448: half a step of the top binade is 16


def test_mutant_a_scale_that_is_not_a_power_of_two_is_not_basalts(sm, monkeypatch):
    monkeypatch.setattr(sm, "pow2_scale", lambda amax: amax.float() / 448.0)
    got = sm.quant_index_rows(_rows())
    assert any(bytes(got[i].tolist()) != _basalt_row(_rows()[i].numpy()) for i in range(24))


def test_the_triton_writer_is_bit_identical_to_the_recipe(sm):
    x = _rows()
    for dtype in (torch.float32, torch.float16):                      # (the interpreter of triton 3.6 has no bf16; the card runs bf16)
        xx = x.to(dtype)
        buf = torch.full((40, 132), 0xA5, dtype=torch.uint8)
        loc = torch.randperm(40)[: x.shape[0]].to(torch.int64)
        sm.store_index_rows(buf, loc, xx)                                # the interpreter runs the Triton writer
        assert torch.equal(buf[loc], sm.quant_index_rows(xx)), dtype
        rest = torch.ones(40, dtype=torch.bool)
        rest[loc] = False
        assert bool((buf[rest] == 0xA5).all())                           # only the named slots are written
    # the strided input (a view of a wider projection) is read by its strides
    wide = torch.randn(6, 2 * DK)
    buf = torch.zeros(8, 132, dtype=torch.uint8)
    sm.store_index_rows(buf, torch.arange(6), wide[:, ::2])
    assert torch.equal(buf[:6], sm.quant_index_rows(wide[:, ::2].contiguous()))
    with pytest.raises(ValueError, match="132"):
        sm.store_index_rows(torch.zeros(8, 128, dtype=torch.uint8), torch.arange(6), wide[:, ::2])


def test_mutant_truncation_instead_of_round_half_to_even_is_caught_by_the_ties(sm):
    """The tie row (scale 1) discriminates the rounding: a writer that truncated the mantissa would store 1.0625 as 1.0 like the even rule,
    but 1.1875 as 1.125 (odd) where Basalt stores 1.25 -- the byte comparison above fails for it."""
    tie = torch.tensor([1.1875])
    trunc = int(torch.tensor([1.125]).to(torch.float8_e4m3fn).view(torch.uint8))
    assert _e4m3(float(tie)) != trunc and _e4m3(float(tie)) == int(torch.tensor([1.25]).to(torch.float8_e4m3fn).view(torch.uint8))


# ------------------------------------------------------------------------------------------------------------------ the pool
def test_the_pool_holds_132_byte_keys_and_moves_them(sm):
    pool = sm.SparseMqaTokenToKVPool(sparse_mqa_index_head_dim=DK, sparse_mqa_index_fp8=True, size=30, dtype=torch.bfloat16, page_size=1,
                                     head_num=1, head_dim=256, full_attention_layer_ids=[3, 8], device="cpu", mamba_pool=None)
    assert pool.index_fp8 and pool.index_dtype == torch.uint8
    assert [tuple(t.shape) for t in pool.index_k_buffer_pool] == [(31, 132), (31, 132)]
    assert pool.index_bytes() == 2 * 31 * 132 == 31 * sm.index_bytes_per_token(DK, 2, fp8=True)
    x = torch.randn(5, DK).to(torch.bfloat16)
    loc = torch.tensor([2, 3, 11, 12, 30])
    pool.set_index_k_buffer(8, loc, x)
    assert torch.equal(pool.get_index_k_buffer(8)[loc], sm.quant_index_rows(x)) and int(pool.get_index_k_buffer(3).sum()) == 0
    pool.move_index_rows(torch.tensor([20]), torch.tensor([11]))
    assert torch.equal(pool.get_index_k_buffer(8)[20], sm.quant_index_rows(x)[2])
    bf = sm.SparseMqaTokenToKVPool(sparse_mqa_index_head_dim=DK, size=30, dtype=torch.bfloat16, page_size=1, head_num=1, head_dim=256,
                                   full_attention_layer_ids=[3, 8], device="cpu", mamba_pool=None)
    assert not bf.index_fp8 and tuple(bf.index_k_buffer_pool[0].shape) == (31, DK) and bf.index_bytes() == 2 * 31 * 256   # the switch off


# ------------------------------------------------------------------------------------------------------------------ the score kernel
def _keys_with_own_scales(slots, seed=5):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(slots, DK, generator=g) * (2.0 ** torch.randint(-3, 7, (slots, 1), generator=g).float())


def test_the_score_kernel_over_fp8_rows_is_the_16_bit_kernel_over_the_dequantised_keys(sm):
    """fp16 queries here (the interpreter of triton 3.6 has no bf16); the card runs the same kernel with bf16 queries -- an e4m3 code times a
    power of two is a bf16 value as well."""
    from flliper.kernels.ops.attention.dsa_index_score import dsa_index_scores
    from flliper.srt.models.mistral_large_5 import index_topk

    torch.manual_seed(6)
    t_n, h, slots, n_ctx = 3, 4, 96, 80
    rows8 = sm.quant_index_rows(_keys_with_own_scales(slots))
    deq = sm.dequant_index_rows(rows8, DK)
    assert torch.equal(deq.to(torch.float16).float(), deq)               # e4m3 x 2^k is a 16-bit value: the 16-bit kernel sees the same keys
    q = torch.randn(t_n, h, DK).to(torch.float16)
    w = torch.randn(t_n, h)
    page = torch.randperm(slots)[:n_ctx].to(torch.int32)
    pos = torch.tensor([10, 45, 79], dtype=torch.int32)
    sc8 = dsa_index_scores(q, w, rows8, page, n_ctx, pos=pos)
    sc16 = dsa_index_scores(q, w, deq.to(torch.float16).contiguous(), page, n_ctx, pos=pos)
    assert torch.equal(sc8, sc16)
    ref = torch.einsum("thn,th->tn", torch.relu(torch.einsum("thd,nd->thn", q.float(), deq[page.long()])), w)
    ref = ref.masked_fill(torch.arange(n_ctx)[None, :] > pos[:, None].long(), float("-inf"))
    fin = torch.isfinite(ref)
    assert torch.equal(fin, torch.isfinite(sc8)) and torch.allclose(sc8[fin], ref[fin], rtol=1e-4, atol=1e-3)
    assert torch.equal(index_topk(sc8, 8), index_topk(sc16, 8))
    nopos = dsa_index_scores(q, w, rows8, page, n_ctx)                   # without positions: every score (the fast top-k's form)
    assert torch.equal(nopos[fin], sc8[fin])
    # mutant: a kernel that forgets the key's scale (every scale read as 1.0) -- other scores, other picks
    bad = rows8.clone()
    bad[:, DK:] = torch.tensor([1.0] * slots).view(torch.uint8).reshape(slots, 4)
    sc_bad = dsa_index_scores(q, w, bad, page, n_ctx, pos=pos)
    assert not torch.allclose(sc_bad[fin], ref[fin], rtol=1e-2, atol=1e-2)
    assert not torch.equal(index_topk(sc_bad, 8), index_topk(sc8, 8))


def test_the_score_kernel_refuses_rows_of_another_width(sm):
    from flliper.kernels.ops.attention.dsa_index_score import dsa_index_scores

    q = torch.randn(2, 4, DK).to(torch.float16)
    w = torch.randn(2, 4)
    page = torch.arange(10, dtype=torch.int32)
    with pytest.raises(ValueError, match=r"\+ 4 scale bytes"):
        dsa_index_scores(q, w, torch.zeros(10, DK, dtype=torch.uint8), page, 10)
    with pytest.raises(ValueError, match="must both be bf16 \\(or fp16\\)"):
        dsa_index_scores(q, w, torch.zeros(10, DK, dtype=torch.float32), page, 10)
