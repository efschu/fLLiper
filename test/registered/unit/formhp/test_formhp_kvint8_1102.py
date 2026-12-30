# SPDX-License-Identifier: Apache-2.0
"""formhp-kvint8-1102: int8 K/V with one fp16 scale per 64 values (Basalt's kv_q8 format, 1056 B per cell and layer) for the QSA layers of the
Form B host, replacing the fp8 e4m3 cell (1024 B, no scale).
 (PLAN-ABEND-1029 S6: all readers / writers, HiCache, ledger).

The design pin: one PACKED row per token and layer and for each of K and V, ``[codes: kv_heads x head_dim int8 | scales: kv_heads x head_dim/64 fp16]``
= 528 B. The pool is the stock ``MHATokenToKVPool`` with head_num=1, head_dim=528, dtype uint8, so the born stage tensors (pricing), KvPageCopier,
HiCache L2 / L3 and the canonical page see ONE homogeneous byte buffer -- scales travel with their codes everywhere, nothing can restore codes
under a stale scale. CPU only (CUDA_VISIBLE_DEVICES=, TRITON_INTERPRET=1)."""

from __future__ import annotations

import inspect
import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")


@pytest.fixture(scope="module", autouse=True)
def _triton_interpreter():
    """Review 36: the kernels run through the Triton interpreter whatever the import order of a combined pytest run (an import-time
    ``os.environ["TRITON_INTERPRET"]`` only helped when this module imported the kernels first, and leaked into every module after it)."""
    from flliper.test.triton_interpret import interpreted_kernels

    with interpreted_kernels():
        yield

ROOT = Path(__file__).resolve().parents[4] / "python" / "flliper" / "srt"
H, D = 2, 256


@pytest.fixture()
def ki(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_KV_INT8", raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_KV_FORMAT", "int8_g64")  # formhp-kvdtype-1105: the published --kv-cache-dtype
    from flliper.srt import formhp_kvint8 as m

    m._reset_for_tests()
    yield m
    m._reset_for_tests()


# ------------------------------------------------------------------------------------------------------------------ switch / numbers
def test_the_switch_is_the_server_arg_never_the_alias_env(monkeypatch):
    """formhp-kvdtype-1105: the predicates read the RESOLVED --kv-cache-dtype (bound
    by ServerArgs / ModelRunner, or the FLLIPER_FORMHP_KV_FORMAT mirror ServerArgs publishes) -- the FLLIPER_FORMHP_KV_INT8 env alone switches nothing."""
    from flliper.srt import formhp_kvint8 as m

    m._reset_for_tests()
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_FORMAT", "")  # recorded, so the teardown also clears a value envs.<X>.set() left in os.environ
    monkeypatch.delenv("FLLIPER_FORMHP_KV_FORMAT")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_INT8", "1")
    assert m.wanted() is False and m.args_kv_dtype() is None  # the alias env without server args: no int8 cell behind the args' back
    monkeypatch.delenv("FLLIPER_FORMHP_KV_INT8")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_FORMAT", "int8_g64")
    assert m.wanted() is True
    monkeypatch.setenv("FLLIPER_FORMHP_KV_FORMAT", "fp8_e4m3")
    assert m.wanted() is False  # another dtype: the fp8 cell as before
    import types

    m.bind_args(types.SimpleNamespace(kv_cache_dtype="int8_g64"))  # the bound value wins over the mirror (this process's own server args)
    assert m.wanted() is True
    monkeypatch.delenv("FLLIPER_FORMHP")
    assert m.wanted() is False  # a tree that never passes --formhp is untouched
    m._reset_for_tests()

def test_bytes_per_cell_basalt_1056_vs_fp8_1024(ki):
    g = ki.geometry(H, D)
    assert g.row_bytes == 528 and g.cell_bytes == 1056 and g.scale_bytes_per_cell == 32
    assert ki.extra_cell_bytes_per_layer(H, D) == 1056 - 1024 == 32
    # Qwen3.8-Flash-Next: 12 attention layers x (1056 + 64 indexer) = 13440 B/token against 13056 (+2.94 %), stated in the plan line
    assert 12 * (g.cell_bytes + 64) == 13440 and 13440 - 13056 == 384
    assert round(100.0 * 384 / 13056, 1) == 2.9


def test_geometry_refuses_a_head_dim_without_whole_groups(ki):
    with pytest.raises(ValueError, match="multiple of 64"):
        ki.geometry(2, 100)


def test_plan_cell_follows_the_switch(monkeypatch):
    import dataclasses

    from flliper.srt.formhp_model_geometry import SEED

    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM", "0")  # int8 alone (composed with the streaming the card cell is the indexer keys: test_plan_numbers_compose)
    geo = dataclasses.replace(SEED, attn_layers=12, kv_heads=2, head_dim=256, indexer_kv_heads=1, indexer_head_dim=128)
    monkeypatch.delenv("FLLIPER_FORMHP_KV_INT8", raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_KV_FORMAT", "int8_g64")  # formhp-kvdtype-1105: the published --kv-cache-dtype
    assert geo.kv_cell_bytes() == 13440
    monkeypatch.setenv("FLLIPER_FORMHP_KV_FORMAT", "fp8_e4m3")
    assert geo.kv_cell_bytes() == 13056  # byte-identical with the switch off
    assert geo.kv_cell_bytes(int8=True) == 13440 and geo.kv_cell_bytes(int8=False) == 13056


def test_pool_configurator_cell_adds_the_scales(ki):
    src = (ROOT / "model_executor" / "pool_configurator.py").read_text()
    assert "formhp_kvint8" in src and "extra_cell_bytes_per_layer" in src


# ------------------------------------------------------------------------------------------------------------------ quantisation
def test_quantize_matches_the_basalt_recipe(ki):
    torch.manual_seed(0)
    x = (torch.randn(7, H, D) * 3.0).to(torch.bfloat16)
    packed = ki.quantize_rows(x)
    assert packed.dtype == torch.uint8 and tuple(packed.shape) == (7, 528)
    codes = packed[:, : H * D].contiguous().view(torch.int8).reshape(7, H, D // 64, 64)
    scales = packed[:, H * D :].contiguous().view(torch.float16).reshape(7, H, D // 64)
    xf = x.float().reshape(7, H, D // 64, 64)
    amax = xf.abs().amax(dim=-1)
    assert torch.equal(scales, (amax / 127.0).to(torch.float16))  # scale = fp16(max|x| / 127)
    assert int(codes.min()) >= -127 and int(codes.max()) <= 127
    sf = scales.float().unsqueeze(-1)
    assert torch.equal(codes, torch.clamp(torch.round(xf / sf), -127, 127).to(torch.int8))  # quantised against the STORED scale, rint
    assert int(codes.abs().amax()) == 127  # the group maximum lands on +-127


def test_dequantize_error_is_half_a_step(ki):
    torch.manual_seed(1)
    x = torch.randn(33, H, D) * 5.0
    y = ki.dequantize_rows(ki.quantize_rows(x), H, D)
    sf = (x.reshape(33, H, D // 64, 64).abs().amax(-1) / 127.0).to(torch.float16).float()
    err = (x - y).reshape(33, H, D // 64, 64).abs().amax(-1)
    assert bool((err <= 0.5 * sf * 1.0001 + 1e-7).all())
    # against e4m3 (3 mantissa bits): the int8 group-scaled cell is the finer one on gaussian data
    e4 = x.to(torch.float8_e4m3fn).float()
    assert float(((x - y) ** 2).mean()) < float(((x - e4) ** 2).mean())


def test_zero_group_and_exact_values(ki):
    x = torch.zeros(2, H, D)
    x[1, 0, :64] = torch.arange(64).float() * 0.5  # values k * scale are exact at codes k * 127 / 63.5
    packed = ki.quantize_rows(x)
    y = ki.dequantize_rows(packed, H, D)
    assert float(y[0].abs().max()) == 0.0
    assert float((y[1, 0, :64] - x[1, 0, :64]).abs().max()) <= 31.5 / 127 / 2 * 1.0001
    assert float(y[1, 1].abs().max()) == 0.0


def test_ties_round_half_to_even(ki):
    x = torch.zeros(1, 1, 64)
    x[0, 0, 0] = 127.0  # scale = 1.0 exactly
    x[0, 0, 1] = 0.5   # -> 0
    x[0, 0, 2] = 1.5   # -> 2
    x[0, 0, 3] = 2.5   # -> 2
    x[0, 0, 4] = -0.5  # -> 0
    x[0, 0, 5] = -2.5  # -> -2
    codes = ki.quantize_rows(x)[0, :64].view(torch.int8).tolist()
    assert codes[:6] == [127, 0, 2, 2, 0, -2]


def test_triton_store_matches_the_reference(ki):
    torch.manual_seed(2)
    n, rows = 5, 40
    k = (torch.randn(n, H, D) * 2).to(torch.bfloat16)
    v = (torch.randn(n, H, D) * 2).to(torch.bfloat16)
    loc = torch.tensor([3, 17, 9, 38, 1], dtype=torch.int64)
    kb = torch.zeros(rows, 1, 528, dtype=torch.uint8)
    vb = torch.zeros(rows, 1, 528, dtype=torch.uint8)
    ki.quant_store(k, v, kb, vb, loc, H, D)
    ref_k, ref_v = ki.quantize_rows(k), ki.quantize_rows(v)
    for i, s in enumerate(loc.tolist()):
        got = kb[s, 0]
        # Review 8: tl.math.div_rn (IEEE division) instead of fp32 `/` (div.full.f32): codes AND scales equal the torch recipe, no one-code tolerance
        assert torch.equal(got, ref_k[i]) and torch.equal(vb[s, 0], ref_v[i])
    untouched = [r for r in range(rows) if r not in loc.tolist()]
    assert int(kb[untouched].abs().sum()) == 0 and int(vb[untouched].abs().sum()) == 0


# ------------------------------------------------------------------------------------------------------------------ the pool
class _Layer:
    layer_id = 0


def _pool(ki, size=64, page=4, layers=2):
    g = ki.configure(H, D)
    return ki.MHATokenToKVPoolInt8(size=size, page_size=page, dtype=torch.uint8, head_num=1, head_dim=g.row_bytes,
                                   layer_num=layers, device="cpu", enable_memory_saver=False), g


def test_pool_write_read_roundtrip(ki):
    pool, g = _pool(ki)
    assert pool.kv_int8_g64 and tuple(pool.get_key_buffer(0).shape) == (68, 1, 528) and pool.get_key_buffer(0).dtype == torch.uint8
    torch.manual_seed(3)
    k = (torch.randn(4, H, D) * 2).to(torch.bfloat16)
    v = (torch.randn(4, H, D) * 2).to(torch.bfloat16)
    loc = torch.tensor([5, 6, 7, 40])
    pool.set_kv_buffer(_Layer(), loc, k, v, k_scale=1.0, v_scale=1.0)  # the hybrid pool passes 1.0, the scale is in the cell
    rk = ki.dequantize_rows(pool.get_key_buffer(0)[loc].reshape(4, 528), H, D)
    assert float((rk - k.float()).abs().max()) <= float(k.float().abs().max()) / 127.0
    assert int(pool.get_key_buffer(0)[0].abs().sum()) == 0  # the padding row stays zero
    assert int(pool.get_key_buffer(1).abs().sum()) == 0  # another layer untouched


def test_pool_refuses_dcp_masked_writes_and_a_wrong_cell(ki):
    pool, g = _pool(ki)
    with pytest.raises(NotImplementedError, match="int8"):
        pool.set_kv_buffer(_Layer(), torch.tensor([1]), torch.zeros(1, H, D), torch.zeros(1, H, D), dcp_kv_mask=torch.ones(1, dtype=torch.bool))
    with pytest.raises(ValueError, match="row_bytes"):
        ki.MHATokenToKVPoolInt8(size=16, page_size=4, dtype=torch.uint8, head_num=2, head_dim=256, layer_num=1, device="cpu",
                                enable_memory_saver=False)


def test_pool_bytes_are_the_priced_bytes(ki):
    pool, g = _pool(ki, size=64, page=4, layers=3)
    per_token_layer = pool.get_key_buffer(0).element_size() * pool.get_key_buffer(0)[0].numel() * 2  # K + V
    assert per_token_layer == g.cell_bytes == 1056


# ------------------------------------------------------------------------------------------------------------------ readers
def test_rows_kernel_int8_matches_the_dequantised_reference(ki, monkeypatch):
    from flliper.srt.layers.attention.qsa import sparse_attn as sa

    monkeypatch.setattr(sa, "_get_rows_config", lambda total_q: (16, 4, 1))  # the launch table needs a CUDA arch; the interpreter does not
    torch.manual_seed(4)
    pool_rows, tq, kk, hq = 48, 3, 24, 4
    kf = (torch.randn(pool_rows, H, D) * 1.5)
    vf = (torch.randn(pool_rows, H, D) * 1.5)
    kb = ki.quantize_rows(kf).reshape(pool_rows, 1, 528)
    vb = ki.quantize_rows(vf).reshape(pool_rows, 1, 528)
    q = torch.randn(tq, hq, D).to(torch.float16)  # the Triton interpreter has no bf16 scalar constant; the kernel is dtype generic
    rows = torch.randint(1, pool_rows, (tq, kk), dtype=torch.int32)
    rows[1, 10:] = -1
    rows[2, :] = -1  # a query without keys: out 0, lse -inf (the merge weighs it 0)
    out, lse = sa.sparse_attn_rows_triton(q, kb, vb, rows, 0.0625, kv_int8=ki.geometry(H, D))
    kd = ki.dequantize_rows(kb.reshape(pool_rows, 528), H, D)
    vd = ki.dequantize_rows(vb.reshape(pool_rows, 528), H, D)
    ref, ref_lse = sa.sparse_attn_rows_reference(q, kd.to(torch.float16), vd.to(torch.float16), rows, 0.0625)
    assert float((out.float() - ref.float()).abs().max()) < 3e-2
    assert float((lse[:2] - ref_lse[:2]).abs().max()) < 3e-2
    assert float(out[2].abs().max()) == 0.0 and bool(torch.isinf(lse[2]).all())


def test_compact_kv_int8_dequantises_while_gathering(ki):
    from flliper.srt.layers.attention.qsa import sparse_attn as sa

    torch.manual_seed(5)
    pool_rows, topk = 40, 8
    kf, vf = torch.randn(pool_rows, H, D), torch.randn(pool_rows, H, D)
    kb, vb = ki.quantize_rows(kf).reshape(pool_rows, 1, 528), ki.quantize_rows(vf).reshape(pool_rows, 1, 528)
    req_to_token = torch.arange(pool_rows, dtype=torch.int32).unsqueeze(0).repeat(2, 1)
    idx = torch.tensor([[0, 2, 5, -1, -1, -1, -1, -1], [1, 3, 4, 6, -1, -1, -1, -1]], dtype=torch.int32)
    seq_lens = torch.tensor([10, 10], dtype=torch.int32)
    counts = torch.tensor([3, 4], dtype=torch.int32)
    cu = torch.tensor([0, 3, 7], dtype=torch.int32)
    out_k = torch.zeros(7, H, D, dtype=torch.bfloat16)
    out_v = torch.zeros(7, H, D, dtype=torch.bfloat16)
    sa.qwen_sparse_kv_extraction_compact_triton(kb, vb, req_to_token, torch.tensor([0, 1], dtype=torch.int32), idx, seq_lens, cu,
                                                out_k, out_v, 2, topk, kv_int8=ki.geometry(H, D))
    kd = ki.dequantize_rows(kb.reshape(pool_rows, 528), H, D)
    want = torch.stack([kd[0], kd[2], kd[5], kd[1], kd[3], kd[4], kd[6]])
    assert float((out_k.float() - want).abs().max()) < 2e-2  # bf16 rounding of the dequantised value
    assert out_k.dtype == torch.bfloat16


def test_compact_kv_int8_reads_the_arena_through_the_residency_map(ki):
    """formhp-xqastream-1102 composed with int8 (v3): the xqa pack with ``kv_int8`` AND ``page_table`` -- ``k`` / ``v`` are the layer's resident int8 ARENA, the
    pool slot of every selected lane is translated through the map (block = slot >> 2 -> arena page). Against the same pack over the resident packed pool: the
    dequantised pages are identical; a block without a page gives ZERO rows (never the poisoned arena bytes: 0x7F = code 127 + a NaN fp16 scale); qsa_topk_drop_unplaced
    (format-agnostic: slots + the map) is the identity while every block has a page and takes exactly the lost block's lanes out when one has not."""
    from flliper.srt.layers.attention.qsa import rows_resolve as rr
    from flliper.srt.layers.attention.qsa import sparse_attn as sa

    torch.manual_seed(6)
    CPB, shift = 4, 2
    pool_rows, topk, n_slots = 64, 8, 12
    kf, vf = torch.randn(pool_rows, H, D), torch.randn(pool_rows, H, D)
    kb, vb = ki.pack_rows(kf.to(torch.float16), H, D), ki.pack_rows(vf.to(torch.float16), H, D)
    r2t = (torch.arange(pool_rows, dtype=torch.int32).reshape(2, -1)[:, torch.randperm(32)]).contiguous()  # two requests over shuffled slots
    req = torch.tensor([0, 1, 1], dtype=torch.int32)
    seq = torch.tensor([30, 20, 25], dtype=torch.int32)
    idx = torch.tensor([[0, 3, 9, 17, 29, -1, -1, -1], [1, 2, 8, 19, -1, -1, -1, -1], [5, 6, 7, 24, 31, -1, -1, -1]], dtype=torch.int32)
    named = sorted({int(r2t[int(req[t]), int(p)]) // CPB for t in range(3) for p in idx[t].tolist() if 0 <= p < int(seq[t])})
    assert len(named) <= n_slots
    pt = torch.full((pool_rows // CPB,), -1, dtype=torch.int32)
    ak = torch.full((n_slots * CPB, 1, 528), 0x7F, dtype=torch.uint8)  # every arena row that is not a resident block holds the poison
    av = ak.clone()
    for sl, b in zip(torch.randperm(n_slots).tolist(), named):
        pt[b] = sl
        ak[sl * CPB:(sl + 1) * CPB] = kb[b * CPB:(b + 1) * CPB]
        av[sl * CPB:(sl + 1) * CPB] = vb[b * CPB:(b + 1) * CPB]
    counts = torch.tensor([int(((idx[t] >= 0) & (idx[t] < seq[t])).sum()) for t in range(3)], dtype=torch.int32)
    stride = 16
    cu = torch.arange(4, dtype=torch.int32) * stride

    def pack(k_, v_, **kw):
        ok_, ov_ = (torch.full((3 * stride, H, D), 7.0, dtype=torch.float16) for _ in range(2))
        sa.qwen_sparse_kv_extraction_compact_triton(k_, v_, r2t, req, idx, seq, cu, ok_, ov_, 3, topk, zero_fill_cols=stride, kv_int8=ki.geometry(H, D), **kw)
        return ok_, ov_

    rk, rv = pack(kb, vb)
    sk, sv = pack(ak, av, page_table=pt, page_shift=shift)
    assert torch.equal(rk, sk) and torch.equal(rv, sv)  # the arena through the map IS the resident pack
    assert torch.isfinite(sk.float()).all() and bool((rk.float().abs().sum() > 0))
    # one named block loses its page
    lost = named[len(named) // 2]
    pt2 = pt.clone()
    pt2[lost] = -1
    sk2, sv2 = pack(ak, av, page_table=pt2, page_shift=shift)
    lane = torch.zeros(3 * stride, dtype=torch.bool)
    for t in range(3):
        for j, p in enumerate(idx[t].tolist()):
            if 0 <= p < int(seq[t]) and int(r2t[int(req[t]), p]) // CPB == lost:
                lane[t * stride + j] = True
    assert int(lane.sum()) > 0
    assert bool((sk2[lane] == 0).all() and (sv2[lane] == 0).all()) and torch.equal(sk2[~lane], rk[~lane]) and torch.equal(sv2[~lane], rv[~lane])
    assert torch.isfinite(sk2.float()).all() and torch.isfinite(sv2.float()).all()  # the poison of the free arena rows never reaches the pack
    # the top-k filter of the streamed xqa route
    assert torch.equal(rr.qsa_topk_drop_unplaced(idx, seq, req, r2t, pt, shift), idx)
    want = torch.full_like(idx, -1)
    for t in range(3):
        keep = [p for p in idx[t].tolist() if not (0 <= p < int(seq[t]) and int(r2t[int(req[t]), p]) // CPB == lost)]
        want[t, : len(keep)] = torch.tensor(keep, dtype=torch.int32)
    assert torch.equal(rr.qsa_topk_drop_unplaced(idx, seq, req, r2t, pt2, shift), want)
    with pytest.raises(ValueError, match="residency map needs its block shift"):
        pack(ak, av, page_table=pt, page_shift=0)


def test_every_backend_reader_site_knows_int8():
    src = (ROOT / "layers" / "attention" / "qwen_sparse_attn_backend.py").read_text()
    assert src.count("kv_int8") >= 8, src.count("kv_int8")
    for needle in ("def _attend_rows", "def _trtllm_sparse_pack_decode", "def _forward_trtllm_sparse", "def _forward_xqa_extend",
                   "def _kv_int8_geometry"):
        assert needle in src, needle
    # the e4m3 pack is never wanted for a uint8 packed pool (its dtype is not float8): the bf16 pack path runs, through the int8 gather
    body = src.split("def _xqa_fp8_pack_wanted", 1)[1].split("def ", 1)[0]
    assert "float8_e4m3fn" in body


# ------------------------------------------------------------------------------------------------------------------ L3 / log / call sites
def _sargs(hf=object(), kv="int8_g64"):
    return type("A", (), dict(model_path="/m", revision="", dtype="bfloat16", quantization="", kv_cache_dtype=kv, served_model_name="x",
                              tp_size=1, tp_rank=0, rank_tp_ratio=None, rank_kv_ratio=None,
                              get_model_config=lambda self=None: type("M", (), dict(hf_config=hf))()))()


def test_l3_namespace_separates_the_byte_format(monkeypatch):
    from flliper.srt import formhp_kvint8 as ki
    from flliper.srt.layers.attention.qsa import config as qc
    from flliper.srt import rank_role
    from flliper.srt.mem_cache import hicache_storage as hs

    ki._reset_for_tests()
    monkeypatch.setattr(qc, "parse_qsa_profile", lambda hf: object())
    monkeypatch.setattr(rank_role, "this_rank_is_form_a_worker", lambda: False)
    sa, sa8 = _sargs(kv="fp8_e4m3"), _sargs(kv="int8_g64")  # formhp-kvdtype-1105: the server arg is the switch
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    h_fp8 = hs.compute_model_identity_hash(sa)
    assert hs.kv_format_tag(sa) == ""
    ki._TAGGED["tag"] = None  # another boot (another process)
    h_int8 = hs.compute_model_identity_hash(sa8)
    assert hs.kv_format_tag(sa8) == "+int8g64"
    assert h_fp8 != h_int8  # an fp8 page in a persistent tier is a clean MISS for the int8 cell, never read as int8
    # the int8 identity is the one the env-era int8 stores carry (base dtype + tag): they keep their keys under the arg
    assert hs.kv_identity_dtype(sa8) == "fp8_e4m3+int8g64" and hs.l3_rank_format(sa8)["kv_cache_dtype"] == "fp8_e4m3+int8g64"
    assert hs.kv_identity_dtype(sa) == "fp8_e4m3" and hs.l3_rank_format(sa)["kv_cache_dtype"] == "fp8_e4m3"
    monkeypatch.delenv("FLLIPER_FORMHP")
    ki._TAGGED["tag"] = None
    assert hs.compute_model_identity_hash(sa) == h_fp8  # off --formhp the keys do not move (byte-identical)
    ki._reset_for_tests()


def test_the_tag_is_per_rank_a_form_a_worker_or_non_qsa_rank_never_gets_int8(monkeypatch):
    """Review 8 MUST: under the SAME --formhp environment (the L3 identity is shared by every rank of the group) a rank that does not build the int8 cell
    must not carry +int8g64: it would store fp8 pages under it -- a wrong READ later, not a miss."""
    from flliper.srt import formhp_kvint8 as ki
    from flliper.srt.layers.attention.qsa import config as qc
    from flliper.srt import rank_role
    from flliper.srt.mem_cache import hicache_storage as hs

    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_KV_INT8", raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_KV_FORMAT", "int8_g64")  # formhp-kvdtype-1105: the published --kv-cache-dtype
    ki._reset_for_tests()
    sa = _sargs()
    # the host (attends, QSA): +int8g64
    monkeypatch.setattr(qc, "parse_qsa_profile", lambda hf: object())
    monkeypatch.setattr(rank_role, "this_rank_is_form_a_worker", lambda: False)
    assert hs.kv_format_tag(sa) == "+int8g64" and ki.rank_applies(object()) is True
    # a Form A worker: no attention, no KV pool, no int8 cell (another rank = another process: its own remembered tag)
    ki._TAGGED["tag"] = None
    monkeypatch.setattr(rank_role, "this_rank_is_form_a_worker", lambda: True)
    assert hs.kv_format_tag(sa) == "" and ki.rank_applies(object()) is False
    # a non-QSA model
    ki._TAGGED["tag"] = None
    monkeypatch.setattr(rank_role, "this_rank_is_form_a_worker", lambda: False)
    monkeypatch.setattr(qc, "parse_qsa_profile", lambda hf: None)
    assert hs.kv_format_tag(sa) == "" and ki.rank_applies(object()) is False
    # a draft pool worker
    monkeypatch.setattr(qc, "parse_qsa_profile", lambda hf: object())
    assert ki.rank_applies(object(), is_draft_pool_worker=True) is False
    # the pool this process BUILT is the truth, whatever the predicate says (no identity has been keyed in this scenario: forget the remembered tag)
    ki._TAGGED["tag"] = None
    ki.mark_built(False)
    assert hs.kv_format_tag(sa) == ""
    ki.mark_built(True)
    monkeypatch.setattr(rank_role, "this_rank_is_form_a_worker", lambda: True)
    assert hs.kv_format_tag(sa) == "+int8g64"
    ki._reset_for_tests()
    # the pool construction and the tag use the one predicate
    mix = (ROOT / "model_executor" / "model_runner_kv_cache_mixin.py").read_text()
    assert "_formhp_kvint8.pool_plan(" in mix and "not _is_fa_worker()" in mix  # the same conditions rank_applies encodes (QSA profile, no draft pool, no Form A worker)


def test_mark_built_asserts_the_identity_tag_against_the_built_pool(ki, monkeypatch):
    """Review 14: the L3 / HiCache identity is keyed on ``rank_applies`` BEFORE the pool exists. A pool that is then built in the OTHER format (the fp8 cell
    after the identity said +int8g64, or the reverse) would store pages the identity names wrongly -- ``mark_built`` fails fast, naming the way out."""
    from flliper.srt.layers.attention.qsa import config as qc
    from flliper.srt import rank_role
    from flliper.srt.mem_cache import hicache_storage as hs

    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_KV_INT8", raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_KV_FORMAT", "int8_g64")  # formhp-kvdtype-1105: the published --kv-cache-dtype
    monkeypatch.setattr(qc, "parse_qsa_profile", lambda hf: object())
    monkeypatch.setattr(rank_role, "this_rank_is_form_a_worker", lambda: False)
    ki._reset_for_tests()
    assert hs.kv_format_tag(_sargs()) == "+int8g64"  # the identity is keyed on int8 ...
    with pytest.raises(RuntimeError, match="identity was keyed on the tag '\\+int8g64'.*fp8 cell.*--kv-cache-dtype fp8_e4m3"):
        ki.mark_built(False)  # ... and the pool fell back to fp8
    assert ki._BUILT["int8"] is None  # nothing recorded for the refused build
    ki.mark_built(True)  # the agreeing build passes
    assert hs.kv_format_tag(_sargs()) == "+int8g64"
    # the reverse: the identity said fp8 (a Form A worker / non-QSA rank), the pool is int8
    ki._reset_for_tests()
    monkeypatch.setattr(rank_role, "this_rank_is_form_a_worker", lambda: True)
    assert hs.kv_format_tag(_sargs()) == ""
    with pytest.raises(RuntimeError, match="identity was keyed on the tag ''.*int8 cell"):
        ki.mark_built(True)
    ki.mark_built(False)
    # without a keyed identity (no L3 / HiCache identity computed yet) the build is free
    ki._reset_for_tests()
    ki.mark_built(True)
    ki._reset_for_tests()
    # the mixin records the fp8 cell too, after the construction, for every non-draft QSA rank
    mix = (ROOT / "model_executor" / "model_runner_kv_cache_mixin.py").read_text()
    assert "mark_built(_kvi8 is not None)" in mix and mix.index("mark_built(_kvi8 is not None)") > mix.index("self.token_to_kv_pool = _kv_pool_class(")


def test_building_the_int8_pool_marks_the_rank(ki):
    assert ki._BUILT["int8"] is None
    _pool(ki)
    assert ki._BUILT["int8"] is True


def test_pool_plan_swaps_dtype_head_num_head_dim_and_class(ki, monkeypatch):
    import torch

    plan = ki.pool_plan(H, D)
    assert plan.dtype == torch.uint8 and plan.head_num == 1 and plan.head_dim == 528 and plan.geometry.cell_bytes == 1056
    assert plan.pool_class is ki.MHATokenToKVPoolInt8
    monkeypatch.setenv("FLLIPER_FORMHP_KV_FORMAT", "fp8_e4m3")
    assert ki.pool_plan(H, D) is None  # Notaus: the construction keeps (kv_cache_dtype, kv_heads, head_dim, MHATokenToKVPool)
    monkeypatch.setenv("FLLIPER_FORMHP_KV_FORMAT", "int8_g64")
    with pytest.raises(RuntimeError, match="page-major"):
        ki.pool_plan(H, D, page_major=True)


def test_configurator_books_int8_minus_the_actual_base_cell(ki, monkeypatch):
    from flliper.srt.model_executor.pool_configurator import DefaultPoolConfigurator as PC

    cfg = type("M", (), dict(hf_config=object(), head_dim=D))()
    from flliper.srt.layers.attention.qsa import config as qc
    from flliper.srt import rank_role

    monkeypatch.setattr(qc, "parse_qsa_profile", lambda hf: object())
    monkeypatch.setattr(rank_role, "this_rank_is_form_a_worker", lambda: False)
    assert PC._kv_int8_extra_cell_bytes(model_config=cfg, num_kv_heads=H, num_layers=12, base_kv_bytes=1) == 12 * 32 == 384  # fp8: +32 B per cell and layer
    # --kv-cache-dtype auto (bf16, 2 B): the configurator priced 2048 B per cell and layer, the int8 pool holds 1056 -> the delta is NEGATIVE
    assert PC._kv_int8_extra_cell_bytes(model_config=cfg, num_kv_heads=H, num_layers=12, base_kv_bytes=2) == 12 * (1056 - 2048)
    assert ki.extra_cell_bytes_per_layer(H, D, 2) == -992 and ki.extra_cell_bytes_per_layer(H, D) == 32
    monkeypatch.setattr(rank_role, "this_rank_is_form_a_worker", lambda: True)
    assert PC._kv_int8_extra_cell_bytes(model_config=cfg, num_kv_heads=H, num_layers=12) == 0  # a Form A worker keeps no KV
    monkeypatch.setattr(rank_role, "this_rank_is_form_a_worker", lambda: False)
    monkeypatch.setattr(qc, "parse_qsa_profile", lambda hf: None)
    assert PC._kv_int8_extra_cell_bytes(model_config=cfg, num_kv_heads=H, num_layers=12) == 0  # no QSA: untouched
    monkeypatch.setattr(qc, "parse_qsa_profile", lambda hf: object())
    monkeypatch.setenv("FLLIPER_FORMHP_KV_FORMAT", "fp8_e4m3")
    assert PC._kv_int8_extra_cell_bytes(model_config=cfg, num_kv_heads=H, num_layers=12) == 0
    src = (ROOT / "model_executor" / "pool_configurator.py").read_text()
    assert "base_kv_bytes=kv_size" in src


def test_dcp_above_one_is_refused_at_boot(ki, monkeypatch):
    import types

    from flliper.srt import runtime_context

    monkeypatch.setattr(runtime_context, "get_parallel", lambda: types.SimpleNamespace(attn_dcp_size=2))
    with pytest.raises(RuntimeError, match=r"decode context parallelism \(attn_dcp_size 2\).*--kv-cache-dtype fp8_e4m3"):
        ki.pool_plan(H, D)
    monkeypatch.setattr(runtime_context, "get_parallel", lambda: types.SimpleNamespace(attn_dcp_size=1))
    assert ki.pool_plan(H, D) is not None


def test_the_writer_stores_straight_to_loc_without_the_temporary_buffer(ki, monkeypatch):
    pool, g = _pool(ki)

    def boom(*a, **k):
        raise AssertionError("pack_rows (the temporary [N, 1, 528] buffer) must not be on the stock writer's path any more")

    monkeypatch.setattr(ki, "pack_rows", boom)
    torch.manual_seed(7)
    k = (torch.randn(3, H, D) * 2).to(torch.bfloat16)
    v = (torch.randn(3, H, D) * 2).to(torch.bfloat16)
    loc = torch.tensor([9, 10, 11])
    pool.set_kv_buffer(_Layer(), loc, k, v, k_scale=1.0, v_scale=1.0)
    assert torch.equal(pool.get_key_buffer(0)[loc].reshape(3, 528), ki.quantize_rows(k))
    assert torch.equal(pool.get_value_buffer(0)[loc].reshape(3, 528), ki.quantize_rows(v))


def test_triton_quantiser_ties_are_exact_against_basalt_and_torch(ki):
    """A group whose quotient x / scale sits ON a .5 tie after IEEE division: round-half-even, bit for bit the torch recipe."""
    x = torch.zeros(1, H, D)
    x[0, 0, 0] = 127.0  # scale 1.0
    for i, v in enumerate([0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5]):
        x[0, 0, 1 + i] = v
    kb = torch.zeros(4, 1, 528, dtype=torch.uint8)
    vb = torch.zeros(4, 1, 528, dtype=torch.uint8)
    ki.quant_store(x, x, kb, vb, torch.tensor([2]), H, D)
    assert torch.equal(kb[2, 0], ki.quantize_rows(x)[0])
    assert kb[2, 0, :8].view(torch.int8).tolist() == [127, 0, 2, 2, 4, 0, -2, -2]


# ------------------------------------------------------------------------------------------------------------------ int8 COMPOSED with the streaming
@pytest.fixture()
def sk(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_KV_INT8", raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_KV_FORMAT", "int8_g64")  # formhp-kvdtype-1105: the published --kv-cache-dtype
    monkeypatch.delenv("FLLIPER_FORMHP_KV_STREAM", raising=False)
    from flliper.srt import formhp_kvint8 as ki
    from flliper.srt import formhp_kvstream as ks

    ki._reset_for_tests()
    ks._reset_for_tests()
    geo = ki.configure(H, D)
    ks.configure(8, 2051, int8_geometry=geo)  # 4120 slots
    pool = ks.pool_class()(size=60, page_size=4, dtype=torch.uint8, head_num=1, head_dim=geo.row_bytes, layer_num=2, device="cpu",
                           enable_memory_saver=False)
    yield ki, ks, pool, geo
    ki._reset_for_tests()
    ks._reset_for_tests()
    ks.note_geometry(0)


def test_streamed_int8_pool_packs_on_write_and_streams_the_bytes(sk):
    ki, ks, pool, geo = sk
    assert pool.kv_streamed and pool.kv_int8_geometry is geo and ki.pool_geometry(pool) is geo and ki._BUILT["int8"] is True
    assert tuple(pool.k_buffer[0].shape) == (64, 1, 528) and tuple(pool.get_key_buffer(0).shape) == (4120 * 4, 1, 528)
    torch.manual_seed(8)
    k = (torch.randn(5, H, D) * 2).to(torch.bfloat16)
    v = (torch.randn(5, H, D) * 2).to(torch.bfloat16)
    loc = torch.tensor([4, 5, 6, 40, 41])
    pool.set_kv_buffer(_Layer(), loc, k, v, k_scale=1.0, v_scale=1.0)
    assert torch.equal(pool.k_buffer[0][loc].reshape(5, 528), ki.quantize_rows(k))  # the HOST copy holds the packed cells
    out = pool.stream(0).resolve(torch.tensor([[4, 5, 6, 40, 41, -1]], dtype=torch.int32))
    assert torch.equal(pool.get_key_buffer(0)[int(out[0, 3])].reshape(528), ki.quantize_rows(k)[3])  # and the ring the same bytes


def test_int8_rows_kernel_over_the_arena_is_bit_identical_to_the_resident_packed_pool(sk, monkeypatch):
    import types

    from flliper.srt.layers.attention import qwen_sparse_attn_backend as be
    from flliper.srt.layers.attention.qsa import sparse_attn as sa

    ki, ks, pool, geo = sk
    monkeypatch.setattr(sa, "_get_rows_config", lambda total_q: (16, 4, 1))
    torch.manual_seed(10)
    k = (torch.randn(40, H, D) * 1.5).to(torch.float16)
    v = (torch.randn(40, H, D) * 1.5).to(torch.float16)
    pool.set_kv_buffer(_Layer(), torch.arange(4, 44), k, v)
    hybrid = types.SimpleNamespace(full_kv_pool=pool, get_key_buffer=pool.get_key_buffer, get_value_buffer=pool.get_value_buffer)
    fake = types.SimpleNamespace(token_to_kv_pool=hybrid, dcp_size=1)
    fake._kv_int8_geometry = lambda p=None: be.QwenSparseAttnBackend._kv_int8_geometry(fake, p)
    q = torch.randn(2, 4, D).to(torch.float16)
    rows = torch.tensor([[4, 9, 12, 33, 40, -1, -1, -1], [5, 6, 7, 43, -1, -1, -1, -1]], dtype=torch.int32)
    layer = types.SimpleNamespace(layer_id=0, scaling=0.0625)
    streamed = be.QwenSparseAttnBackend._attend_rows(fake, q, layer, rows)
    resident, _ = sa.sparse_attn_rows_triton(q, pool.k_buffer[0], pool.v_buffer[0], rows, 0.0625, kv_int8=geo)  # the host copy IS the resident packed pool
    assert torch.equal(streamed, resident)


def test_streamed_int8_prefix_extend_runs_the_int8_rows_kernel_over_the_staged_packed_rows(sk, monkeypatch):
    import types

    from flliper.srt.layers.attention import qwen_sparse_attn_backend as be
    from flliper.srt.layers.attention.qsa import sparse_attn as sa

    ki, ks, pool, geo = sk
    monkeypatch.setattr(sa, "_get_rows_config", lambda total_q: (16, 4, 1))
    torch.manual_seed(11)
    seq = 12
    k = (torch.randn(seq, H, D) * 1.5).to(torch.float16)
    v = (torch.randn(seq, H, D) * 1.5).to(torch.float16)
    slots = torch.tensor([20, 7, 33, 8, 9, 41, 42, 43, 12, 13, 14, 15], dtype=torch.int32)
    pool.set_kv_buffer(_Layer(), slots.long(), k, v)
    hybrid = types.SimpleNamespace(full_kv_pool=pool, get_key_buffer=pool.get_key_buffer, get_value_buffer=pool.get_value_buffer)
    r2t = torch.zeros(2, 16, dtype=torch.int32)
    r2t[1, :seq] = slots
    fake = types.SimpleNamespace(token_to_kv_pool=hybrid, req_to_token_pool=types.SimpleNamespace(req_to_token=r2t))
    fake._kv_int8_geometry = lambda p=None: be.QwenSparseAttnBackend._kv_int8_geometry(fake, p)
    fb = types.SimpleNamespace(req_pool_indices=torch.tensor([1]))
    q = torch.randn(3, 4, D).to(torch.float16)
    topk = torch.tensor([[0, 3, 5, -1], [1, 2, 8, 9], [11, 4, -1, -1]], dtype=torch.int32)
    ks.take_staged_peak()
    out = be.QwenSparseAttnBackend._forward_streamed_prefix_extend(fake, q, _LayerScaled(), fb, topk, [seq], [3])
    # the staging is the PACKED rows: seq x 2 x 528 B, never a 16-bit copy of the sequence
    assert ks.take_staged_peak() == seq * 2 * 528
    ref, _ = sa.sparse_attn_rows_triton(q, pool.k_buffer[0][slots.long()], pool.v_buffer[0][slots.long()], topk, 0.0625, kv_int8=geo)
    assert torch.equal(out, ref)


def test_streamed_int8_prefix_extend_never_reads_a_position_past_the_staging(sk, monkeypatch):
    """Review 14 MUST 2: the staging buffer holds exactly ``n`` rows and the int8 rows kernel has no ``token < kv_len`` mask (the ck kernel's, 9009426a4).
    A selected position >= n (a reserve-ahead / padded lane, a stale index) must be an invalid lane (-1), exactly the ck kernel's masking."""
    import types

    from flliper.srt.layers.attention import qwen_sparse_attn_backend as be
    from flliper.srt.layers.attention.qsa import sparse_attn as sa

    ki, ks, pool, geo = sk
    monkeypatch.setattr(sa, "_get_rows_config", lambda total_q: (16, 4, 1))
    torch.manual_seed(12)
    seq = 12
    k = (torch.randn(seq, H, D) * 1.5).to(torch.float16)
    v = (torch.randn(seq, H, D) * 1.5).to(torch.float16)
    slots = torch.tensor([20, 7, 33, 8, 9, 41, 42, 43, 12, 13, 14, 15], dtype=torch.int32)
    pool.set_kv_buffer(_Layer(), slots.long(), k, v)
    hybrid = types.SimpleNamespace(full_kv_pool=pool, get_key_buffer=pool.get_key_buffer, get_value_buffer=pool.get_value_buffer)
    r2t = torch.zeros(2, 16, dtype=torch.int32)
    r2t[1, :seq] = slots
    fake = types.SimpleNamespace(token_to_kv_pool=hybrid, req_to_token_pool=types.SimpleNamespace(req_to_token=r2t))
    fake._kv_int8_geometry = lambda p=None: be.QwenSparseAttnBackend._kv_int8_geometry(fake, p)
    fb = types.SimpleNamespace(req_pool_indices=torch.tensor([1]))
    q = torch.randn(3, 4, D).to(torch.float16)
    # lanes at n (12), past n (13, 40, 100000) and negative: every one is "not attended"
    topk = torch.tensor([[0, 3, 12, -1, 13, 5], [1, 2, 8, 40, 9, 100000], [11, 4, 12, 12, -7, -1]], dtype=torch.int32)
    masked = torch.where((topk >= 0) & (topk < seq), topk, torch.full_like(topk, -1))
    assert int((masked != topk).sum()) == 7
    out = be.QwenSparseAttnBackend._forward_streamed_prefix_extend(fake, q, _LayerScaled(), fb, topk, [seq], [3])
    ref, _ = sa.sparse_attn_rows_triton(q, pool.k_buffer[0][slots.long()], pool.v_buffer[0][slots.long()], masked, 0.0625, kv_int8=geo)
    assert torch.isfinite(out).all() and torch.equal(out, ref)
    assert topk[1, 3] == 40  # the caller's selection is not rewritten in place


class _LayerScaled:
    layer_id = 0
    scaling = 0.0625


def test_a_row_that_is_not_16_byte_aligned_has_no_streamed_form(monkeypatch):
    """Found by the e2e's poisoned host rows (review 14): the refresh of one cell (append_kernel) and the staging gather move ``row_bytes / 16`` uint4 words from a
    16 B aligned row start. A 132 B int8 row (2 kv heads x head_dim 64) lost its last 4 B -- the fp16 scale -- in the resident slot (a NaN scale read as the poison),
    and the card would fault on the misaligned load. The production cell (2 x 256 -> 528 B) and every fp8 cell are aligned; any other row fails fast at boot."""
    from flliper.srt import formhp_kvint8 as ki
    from flliper.srt import formhp_kvstream as ks

    ki._reset_for_tests()
    ks._reset_for_tests()
    odd = ki.geometry(2, 64)
    assert odd.row_bytes == 132 and odd.row_bytes % 16 != 0
    with pytest.raises(RuntimeError, match=r"132 B, not a multiple of 16 B.*FLLIPER_FORMHP_KV_STREAM=0.*--kv-cache-dtype fp8_e4m3"):
        ks.configure(8, 66, int8_geometry=odd)
    ok = ki.geometry(2, 256)
    assert ok.row_bytes == 528 and ks.configure(8, 66, int8_geometry=ok) is not None
    hk = torch.zeros(4096, 132, dtype=torch.uint8)
    ak = torch.zeros(1024 * 4, 132, dtype=torch.uint8)
    with pytest.raises(ValueError, match=r"a K / V row is 132 B, not a multiple of 16 B"):
        ks.LayerStream(hk, hk.clone(), ak, ak.clone(), 1024)  # the layer refuses it too, whoever configured the pool
    ks._reset_for_tests()


def test_the_staging_price_of_the_int8_cell_is_1056_bytes_per_cell(sk):
    ki, ks, pool, geo = sk
    assert ks.staging_cell_bytes() == 1056  # note_geometry(528) when the pool was built
    assert ks.staging_bytes(518_000) == 518_000 * 1056


def test_plan_numbers_compose(monkeypatch):
    import dataclasses

    from flliper.srt.formhp_model_geometry import SEED

    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    geo = dataclasses.replace(SEED, attn_layers=12, kv_heads=2, head_dim=256, indexer_kv_heads=1, indexer_head_dim=128, kind="geometry",
                              index_budget=2048, index_ratio=4)
    monkeypatch.delenv("FLLIPER_FORMHP_KV_INT8", raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_KV_FORMAT", "int8_g64")  # formhp-kvdtype-1105: the published --kv-cache-dtype
    monkeypatch.delenv("FLLIPER_FORMHP_KV_STREAM", raising=False)
    assert geo.kv_cell_bytes() == 12 * 64 == 768  # streamed: only the indexer keys scale with the tokens on the card, int8 or fp8
    assert geo.kv_ring_bytes() == 12 * 2 * 24720 * 4 * 528  # int8 rows in the ring: 1.17 GiB
    monkeypatch.setenv("FLLIPER_FORMHP_KV_FORMAT", "fp8_e4m3")
    assert geo.kv_ring_bytes() == 12 * 2 * 24720 * 4 * 512  # fp8 rows: 1.13 GiB
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM", "0")
    assert geo.kv_cell_bytes() == 13056  # neither: the fp8 cell as before
    monkeypatch.setenv("FLLIPER_FORMHP_KV_FORMAT", "int8_g64")
    assert geo.kv_cell_bytes() == 13440  # int8 alone
    assert geo.kv_cell_bytes(int8=True, streamed=False) == 13440 and geo.kv_cell_bytes(int8=False, streamed=False) == 13056


def test_mixin_composes_both_in_one_construction():
    mix = (ROOT / "model_executor" / "model_runner_kv_cache_mixin.py").read_text()
    assert "int8_geometry=None if _kvi8 is None else _kvi8.geometry" in mix
    assert "_kvs_cls if _kvs_cls is not None else (mha_pool_class if _kvi8 is None else _kvi8.pool_class)" in mix
    assert '"int8_g64" if _kvi8 is not None else str(self.kv_cache_dtype)' in mix
def test_backend_attend_rows_runs_the_int8_kernel(ki, monkeypatch):
    """The real ``_attend_rows`` on a fake backend over a REAL packed pool: the int8 geometry is found through the hybrid pool's full pool and
    the output equals the fp reference over the dequantised cells (the selftest of this reader)."""
    import types

    from flliper.srt.layers.attention import qwen_sparse_attn_backend as be
    from flliper.srt.layers.attention.qsa import sparse_attn as sa

    monkeypatch.setattr(sa, "_get_rows_config", lambda total_q: (16, 4, 1))
    pool, g = _pool(ki, size=60, page=4, layers=1)
    torch.manual_seed(6)
    k = (torch.randn(24, H, D) * 1.5)
    v = (torch.randn(24, H, D) * 1.5)
    loc = torch.arange(4, 28)
    pool.set_kv_buffer(_Layer(), loc, k, v)
    hybrid = types.SimpleNamespace(full_kv_pool=pool, get_key_buffer=pool.get_key_buffer, get_value_buffer=pool.get_value_buffer)
    fake = types.SimpleNamespace(token_to_kv_pool=hybrid, dcp_size=1)
    fake._kv_int8_geometry = lambda p=None: be.QwenSparseAttnBackend._kv_int8_geometry(fake, p)
    q = torch.randn(2, 4, D).to(torch.float16)
    rows = torch.tensor([[4, 7, 9, 20, -1, -1, -1, -1], [5, 6, 27, -1, -1, -1, -1, -1]], dtype=torch.int32)
    layer = types.SimpleNamespace(layer_id=0, scaling=0.0625)
    out = be.QwenSparseAttnBackend._attend_rows(fake, q, layer, rows)
    kd = ki.dequantize_rows(pool.get_key_buffer(0).reshape(-1, 528), H, D).to(torch.float16)
    vd = ki.dequantize_rows(pool.get_value_buffer(0).reshape(-1, 528), H, D).to(torch.float16)
    ref, _ = sa.sparse_attn_rows_reference(q, kd, vd, rows, 0.0625)
    assert float((out.float() - ref.float()).abs().max()) < 3e-2
    # an fp8 / 16-bit pool takes the old call (no kv_int8 kwarg): the geometry is None
    fake2 = types.SimpleNamespace(token_to_kv_pool=types.SimpleNamespace(), dcp_size=1)
    assert be.QwenSparseAttnBackend._kv_int8_geometry(fake2, fake2.token_to_kv_pool) is None


def test_dense_readers_dequantise_the_packed_cells(ki):
    from flliper.srt.layers.attention import qwen_sparse_attn_backend as be
    import types

    pool, g = _pool(ki, size=40, page=4, layers=1)
    k = torch.randn(6, H, D)
    pool.set_kv_buffer(_Layer(), torch.arange(4, 10), k, k)
    fake = types.SimpleNamespace(token_to_kv_pool=pool)
    fake._kv_int8_geometry = lambda p=None: be.QwenSparseAttnBackend._kv_int8_geometry(fake, p)
    got = be.QwenSparseAttnBackend._kv_dequant(fake, pool.get_key_buffer(0)[4:10], torch.float32)
    assert tuple(got.shape) == (6, H, D) and float((got - k).abs().max()) <= float(k.abs().max()) / 127.0
    kk, vv = be.QwenSparseAttnBackend._kv_logical_buffers(fake, pool.get_key_buffer(0), pool.get_value_buffer(0), torch.float32)
    assert tuple(kk.shape) == (44, H, D) and tuple(vv.shape) == (44, H, D)


def test_log_line_names_the_cost():
    from flliper.srt import formhp_kvint8 as m

    line = m.on_line(m.geometry(H, D), attn_layers=12, indexer_bytes_per_layer=64)
    assert line.startswith("FORMHP-KVINT8 ON")
    for part in ("int8 codes + fp16 scale per 64", "1056 B per cell and layer", "13440 B/token", "13056", "+2.9 %", "--kv-cache-dtype fp8_e4m3"):
        assert part in line, part


def test_call_sites_are_in_place():
    mix = (ROOT / "model_executor" / "model_runner_kv_cache_mixin.py").read_text()
    assert "formhp_kvint8" in mix and "_kvi8.pool_class" in mix and "_kvi8.head_dim" in mix and "_kvi8.dtype" in mix
    geo = (ROOT / "formhp_model_geometry.py").read_text()
    assert "int8" in geo
    env = (ROOT / "environ.py").read_text()
    assert "FLLIPER_FORMHP_KV_INT8 = EnvBool(True)" in env


# ================================================================================================================== review 36 (v5)
def test_the_int8_staged_extend_follows_the_compacted_staging(sk, monkeypatch):
    """formhp-attnstage-compact-1103 composed with int8 (v5): when ``2 m c <= n`` the staged extend stages only the cells the indices name and hands the kernel
    the indices RENUMBERED to the compact buffer. The int8 rows kernel must take those renumbered indices and the staged row count (the v4 branch used the original
    positions and read past the compact buffer). Output = the rows kernel over the whole sequence, staged bytes = the compact buffer only."""
    import types

    from flliper.srt.layers.attention import qwen_sparse_attn_backend as be
    from flliper.srt.layers.attention.qsa import sparse_attn as sa

    ki, ks, pool, geo = sk
    monkeypatch.setattr(sa, "_get_rows_config", lambda total_q: (16, 4, 1))
    torch.manual_seed(31)
    seq, m, cpr = 40, 2, 4
    assert 2 * m * cpr <= seq and ks.compact_on()
    k = (torch.randn(seq, H, D) * 1.5).to(torch.float16)
    v = (torch.randn(seq, H, D) * 1.5).to(torch.float16)
    slots = (torch.randperm(seq) + 8).to(torch.int32)
    pool.set_kv_buffer(_Layer(), slots.long(), k, v)
    hybrid = types.SimpleNamespace(full_kv_pool=pool, get_key_buffer=pool.get_key_buffer, get_value_buffer=pool.get_value_buffer)
    r2t = torch.zeros(2, 64, dtype=torch.int32)
    r2t[1, :seq] = slots
    fake = types.SimpleNamespace(token_to_kv_pool=hybrid, req_to_token_pool=types.SimpleNamespace(req_to_token=r2t))
    fake._kv_int8_geometry = lambda p=None: be.QwenSparseAttnBackend._kv_int8_geometry(fake, p)
    fb = types.SimpleNamespace(req_pool_indices=torch.tensor([1]))
    q = torch.randn(m, 4, D).to(torch.float16)
    topk = torch.tensor([[3, 17, 38, -1], [5, 17, 39, 99]], dtype=torch.int32)  # 5 distinct cells, one invalid lane, one past the sequence
    ks.take_staged_peak()
    out = be.QwenSparseAttnBackend._forward_streamed_prefix_extend(fake, q, _LayerScaled(), fb, topk, [seq], [m])
    n_buf = ks.staged_cells(seq, m, cpr)
    assert n_buf == m * cpr < seq
    # the compact buffer of 528 B rows (not the whole sequence) + the compaction's own index temporaries (attnstage review F2), exact from lanes and dtype
    assert ks.take_staged_peak() == n_buf * 2 * 528 + ks.compact_scratch_bytes(int(topk.numel()), int(topk.element_size()))
    masked = torch.where((topk >= 0) & (topk < seq), topk, torch.full_like(topk, -1))
    ref, _ = sa.sparse_attn_rows_triton(q, pool.k_buffer[0][slots.long()], pool.v_buffer[0][slots.long()], masked, 0.0625, kv_int8=geo)
    assert torch.isfinite(out).all() and torch.equal(out, ref)


def test_the_feature_effect_probe_measures_int8_better_than_fp8(ki, monkeypatch, caplog):
    """Review 36 F2: ONE FEATURE-EFFECT line kv_int8 per boot, on real K/V rows and queries: the rows-kernel output for int8 and for fp8 against a
    float32 reference over the bf16 rows, both relative deviations and their ratio (the goal: int8 < fp8). The reviewer's CPU estimate 0.55 % vs 2.66 %."""
    import logging

    from flliper.srt.layers.attention.qsa import sparse_attn as sa

    monkeypatch.setattr(sa, "_get_rows_config", lambda total_q: (16, 4, 1))
    torch.manual_seed(7)
    t, hq = 96, 8
    q = torch.randn(t, hq, D).to(torch.float16)
    k = (torch.randn(t, H, D) * 1.5).to(torch.float16)
    v = (torch.randn(t, H, D) * 1.5).to(torch.float16)
    res = ki.effect_probe(q, k, v, 0.0625, n_queries=4, window=64)
    assert res["rows"] == t and res["n_q"] == 4 and res["window"] == 64
    assert 0.0 < res["rel_int8"] < res["rel_fp8"] < 0.2, res  # both small, int8 the better one (e4m3 keeps 3 mantissa bits: ~2-3 %)
    assert res["ratio"] < ki.EFFECT_OK_RATIO, res
    assert abs(res["ratio"] - res["rel_int8"] / res["rel_fp8"]) < 1e-12
    # the line (feature-wirkungsnachweis-1102.md rule 2) carries every field
    line = ki.effect_line(res, layer=3, heads=H, head_dim=D)
    for part in ("FEATURE-EFFECT name=kv_int8 active=1 metric=rel_rms_int8=", ",rel_rms_fp8=", ",ratio=", "target=", "physics=", "cost=+32 B/token/layer (+3.1% KV bytes vs fp8)",
                 "verdict=OK", "layer=3", "rows=96", "n_q=4", "window=64"):
        assert part in line, (part, line)
    # once per process, never on too few rows
    ki._reset_for_tests()
    assert ki.effect_pending()
    assert ki.maybe_log_effect(q[:10], k[:10], v[:10], 0.0625, 3) is False and ki.effect_pending()  # < EFFECT_MIN_ROWS: not consumed
    monkeypatch.setattr(ki, "EFFECT_WINDOW", 64)
    monkeypatch.setattr(ki, "EFFECT_QUERIES", 4)
    with caplog.at_level(logging.INFO, logger=ki.logger.name):
        assert ki.maybe_log_effect(q, k, v, 0.0625, 3) is True
        assert ki.maybe_log_effect(q, k, v, 0.0625, 3) is False
    lines = [r.getMessage() for r in caplog.records if "FEATURE-EFFECT name=kv_int8" in r.getMessage()]
    assert len(lines) == 1 and "verdict=OK" in lines[0] and not ki.effect_pending(), lines
    ki._reset_for_tests()
    assert ki.effect_pending()


def test_the_feature_effect_verdicts():
    from flliper.srt import formhp_kvint8 as ki

    assert ki.effect_verdict(0.0055, 0.0266) == "OK"  # the reviewer's CPU estimate: ratio 0.21
    assert ki.effect_verdict(0.02, 0.0266) == "OK"  # ratio 0.75 <= 0.8
    assert ki.effect_verdict(0.024, 0.0266) == "NO_EFFECT"  # ratio 0.90: not better enough
    assert ki.effect_verdict(0.03, 0.0266) == "NO_EFFECT"  # ratio 1.13 <= 1.25: no gain, no harm
    assert ki.effect_verdict(0.05, 0.0266) == "HARM"  # int8 worse than fp8
    assert ki.effect_verdict(float("nan"), 0.0266) == "IMPL_GAP" and ki.effect_verdict(0.01, float("inf")) == "IMPL_GAP" and ki.effect_verdict(0.01, 0.0) == "IMPL_GAP"


def test_the_backend_hook_runs_the_probe_on_the_last_sequence_and_never_raises(ki, monkeypatch, caplog):
    import logging
    import types

    from flliper.srt.layers.attention import qwen_sparse_attn_backend as be
    from flliper.srt.layers.attention.qsa import sparse_attn as sa

    monkeypatch.setattr(sa, "_get_rows_config", lambda total_q: (16, 4, 1))
    monkeypatch.setattr(ki, "EFFECT_WINDOW", 64)
    monkeypatch.setattr(ki, "EFFECT_QUERIES", 4)
    src = (ROOT / "layers" / "attention" / "qwen_sparse_attn_backend.py").read_text()
    # the hook sits after the speculative-paged return and before the CPU / kernel branches of _forward_extend_impl
    ext = src.split("def _forward_extend_impl", 1)[1]
    assert ext.index("self._kv_effect_probe(q, k, v, layer, forward_batch, num_valid_rows)") < ext.index("if not q.is_cuda:")
    torch.manual_seed(8)
    n, m, hq = 150, 100, 8  # two sequences in the extend: 50 + 100 rows; the probe uses the LAST one
    q = torch.randn(n, hq, D).to(torch.float16)
    k = (torch.randn(n, H, D)).to(torch.float16)
    v = (torch.randn(n, H, D)).to(torch.float16)
    layer = types.SimpleNamespace(head_dim=D, scaling=0.0625, layer_id=7)
    fb = types.SimpleNamespace(extend_seq_lens_cpu=[50, m], rids=["req-a", "req-b"])  # a real batch: ForwardBatch.init_new sets rids
    fake = types.SimpleNamespace(_kv_int8_geometry=lambda p=None: ki.geometry(H, D))
    # v6: no rids (pfgraph eager / graph runner batches) and the boot warmup's rid never probe
    with caplog.at_level(logging.INFO):
        be.QwenSparseAttnBackend._kv_effect_probe(fake, q, k.reshape(n, H * D), v.reshape(n, H * D), layer, types.SimpleNamespace(extend_seq_lens_cpu=[50, m]), n)
        be.QwenSparseAttnBackend._kv_effect_probe(
            fake, q, k.reshape(n, H * D), v.reshape(n, H * D), layer,
            types.SimpleNamespace(extend_seq_lens_cpu=[50, m], rids=["req-a", ki.WARMUP_RID_PREFIX + "0123-0"]), n)
    assert ki.effect_pending() and not ki._PROBED and not [r for r in caplog.records if "EFFECT" in r.getMessage()]
    fake._kv_effect_pending = lambda: be.QwenSparseAttnBackend._kv_effect_pending(fake)
    assert be.QwenSparseAttnBackend._kv_effect_pending(fake) is True
    with caplog.at_level(logging.INFO):
        be.QwenSparseAttnBackend._kv_effect_probe(fake, q, k.reshape(n, H * D), v.reshape(n, H * D), layer, fb, n)  # flat [T, H*D] k / v as the writer gets them
    lines = [r.getMessage() for r in caplog.records if "FEATURE-EFFECT name=kv_int8" in r.getMessage()]
    assert len(lines) == 1 and "layer=7" in lines[0] and f"rows={m}" in lines[0] and "verdict=OK" in lines[0], lines
    assert be.QwenSparseAttnBackend._kv_effect_pending(fake) is False  # done: the next extend does not probe again
    # a sequence shorter than EFFECT_MIN_ROWS does not consume it; garbage never raises
    ki._reset_for_tests()
    be.QwenSparseAttnBackend._kv_effect_probe(fake, q, k, v, layer, types.SimpleNamespace(extend_seq_lens_cpu=[n - 10, 10], rids=["a", "b"]), n)
    assert ki.effect_pending()
    be.QwenSparseAttnBackend._kv_effect_probe(fake, q, k, v, layer, types.SimpleNamespace(), n)  # no extend lens at all
    assert ki.effect_pending()
    fake_fp8 = types.SimpleNamespace(_kv_int8_geometry=lambda p=None: None)
    assert be.QwenSparseAttnBackend._kv_effect_pending(fake_fp8) is False  # an fp8 pool never probes


def test_dequantize_rows_into_a_dtype_in_chunks_equals_the_fp32_math(ki, monkeypatch):
    """Review 36 F3: ``dequantize_rows(..., dtype=)`` writes straight into an output of that dtype a few thousand rows at a time (the fp32 temporaries never cover the
    whole sequence); the values are the fp32 reference's, rounded once, at every chunk boundary."""
    torch.manual_seed(9)
    x = (torch.randn(53, H, D) * 3.0).to(torch.float32)
    packed = ki.quantize_rows(x)
    ref32 = ki.dequantize_rows(packed, H, D)
    assert ref32.dtype == torch.float32
    monkeypatch.setattr(ki, "DEQUANT_CHUNK_ROWS", 7)  # 53 rows = 7 chunks of 7 + a tail of 4
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        out = ki.dequantize_rows(packed, H, D, dtype=dt)
        assert out.dtype == dt and tuple(out.shape) == (53, H, D)
        assert torch.equal(out, ref32.to(dt))
    assert torch.equal(ki.dequantize_rows(packed[:0], H, D, dtype=torch.float16), torch.empty(0, H, D, dtype=torch.float16))
    src = (ROOT / "layers" / "attention" / "qwen_sparse_attn_backend.py").read_text()
    assert "dequantize_rows(packed, geo.kv_heads, geo.head_dim, dtype=q_dtype)" in src  # the backend's per-sequence dequant takes it
    assert "dequantize_rows(k_buffer, geo.kv_heads, geo.head_dim, dtype=q_dtype)" in src


def test_an_int8_pool_on_the_card_never_reaches_the_dense_prefix_gather():
    """Review 36 F3: the resident dense prefix extend (KV_STREAM=0, a prefix kernel that is not rows / xqa) unpacked every sequence into fp32 temporaries
    (~4-6 KB per token and layer, unbooked). An int8 pool on a CUDA q takes the rows route (the packed rows are read in place); the dense gather below
    it refuses an int8 pool by name instead of unpacking."""
    src = (ROOT / "layers" / "attention" / "qwen_sparse_attn_backend.py").read_text()
    ext = src.split("def _forward_extend_impl", 1)[1].split("def _forward_streamed_prefix_extend", 1)[0]
    route = ext.index("(q.is_cuda and _kvi8(self) is not None)")
    gather = ext.index("k_parts = [")
    refuse = ext.index("the dense chunk-prefill gather has no int8 form")
    assert route < refuse < gather
    assert "self._kv_dequant(kp" not in ext and "k_parts = [self._kv_dequant" not in ext  # the whole-batch unpack is gone


def test_the_fp16_scale_saturates_instead_of_running_to_inf(ki):
    """Review 36 F5: amax > 65504 x 127 ran the fp16 scale to inf, so 0 x inf = NaN for the whole 64-group. The scale saturates at the fp16 maximum, in the torch
    reference and the Triton writer alike, byte for byte."""
    torch.manual_seed(10)
    x = torch.randn(4, H, D) * 2.0
    x[0, 0, :64] = 1.0e7  # amax / 127 = 78740 > 65504: inf in fp16 before the fix
    x[1, 1, 64:128] = -3.0e7
    packed = ki.quantize_rows(x)
    g = ki.geometry(H, D)
    scales = packed[:, H * D :].contiguous().view(torch.float16).reshape(4, H, g.groups)
    assert torch.isfinite(scales).all() and float(scales[0, 0, 0]) == 65504.0 and float(scales[1, 1, 1]) == 65504.0
    deq = ki.dequantize_rows(packed, H, D)
    assert torch.isfinite(deq).all()
    assert float(deq[0, 0, 0]) == 127.0 * 65504.0  # the group saturates at the largest representable value
    other = torch.ones(x.shape[0], H, g.groups, dtype=torch.bool)
    other[0, 0, 0] = other[1, 1, 1] = False
    assert torch.equal(torch.isfinite(deq.reshape(4, H, g.groups, 64).abs().amax(-1))[other], torch.ones(int(other.sum()), dtype=torch.bool))  # every other group untouched
    # the Triton writer saturates the same way, byte for byte
    kb = torch.zeros(8, 1, g.row_bytes, dtype=torch.uint8)
    vb = torch.zeros_like(kb)
    ki.quant_store(x, x, kb, vb, torch.arange(4, dtype=torch.int32), H, D)
    assert torch.equal(kb[:4].reshape(4, g.row_bytes), packed) and torch.equal(vb[:4].reshape(4, g.row_bytes), packed)


def test_the_bf16_xqa_pack_scratch_is_booked_in_the_kv_post(monkeypatch):
    """Review 36 F4: an int8 pool cannot hand xqa e4m3 bytes, so its xqa pack is the 16-bit dequantised gather (2 B per value) where the fp8 cell's sm_120 pack is a byte copy
    (1 B): +2 x 64 x 2112 x 2 x 256 B = 132 MiB of scratch, a CONSTANT shared by every layer. It is booked in the kv post (``FormHPPosts.kv_int8_pack_bytes``), never solved
    by taking more VRAM state slots."""
    import dataclasses

    from flliper.srt import formhp_kvint8 as ki
    from flliper.srt.formhp_model_geometry import SEED
    from flliper.srt.formhp_plan import FormHPPosts
    from flliper.srt.layers.attention import qwen_sparse_attn_backend as be

    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_KV_INT8", raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_KV_FORMAT", "int8_g64")  # formhp-kvdtype-1105: the published --kv-cache-dtype
    geo = dataclasses.replace(SEED, attn_layers=12, kv_heads=2, head_dim=256, indexer_kv_heads=1, indexer_head_dim=128, kind="geometry", index_budget=2048, index_ratio=4)
    stride = 2112  # (2048 + 4 - 1) rounded up to the pack page 64
    assert ki.XQA_PACK_PAGE == be._TRTLLM_SPARSE_PAGE_SIZE == 64
    want = 2 * 64 * stride * 2 * 256
    assert geo.kv_int8_pack_scratch_bytes() == want == ki.xqa_pack_extra_bytes(2, 256) == 138412032 and want / (1 << 20) == 132.0
    # the scratch capacity the backend allocates: the verify rows (cuda graph max tokens, 64 without graphs) x the stride, K and V
    src = (ROOT / "layers" / "attention" / "qwen_sparse_attn_backend.py").read_text()
    assert "max(1, int(self._cuda_graph_max_tokens or 64))" in src and ki.XQA_PACK_ROWS == 64
    monkeypatch.setenv("FLLIPER_FORMHP_KV_FORMAT", "fp8_e4m3")
    assert geo.kv_int8_pack_scratch_bytes() == 0  # the fp8 cell: its pack is the baseline
    monkeypatch.setenv("FLLIPER_FORMHP_KV_FORMAT", "int8_g64")
    assert dataclasses.replace(geo, indexer_kv_heads=0).kv_int8_pack_scratch_bytes() == 0  # not a QSA model
    # the kv post carries it, next to the ring: the posts built from this geometry book it, the fp8 cell books nothing
    posts = FormHPPosts.measured_formb(0.27, geometry=geo)
    assert posts.kv_int8_pack_bytes == want and posts.kv_ring_bytes == geo.kv_ring_bytes()
    assert abs(posts.kv_gib_for("dflash2") - dataclasses.replace(posts, kv_int8_pack_bytes=0).kv_gib_for("dflash2") - want / (1 << 30)) < 1e-12
    monkeypatch.setenv("FLLIPER_FORMHP_KV_FORMAT", "fp8_e4m3")
    assert FormHPPosts.measured_formb(0.27, geometry=geo).kv_int8_pack_bytes == 0
    monkeypatch.setenv("FLLIPER_FORMHP_KV_FORMAT", "int8_g64")
    assert FormHPPosts.section_2_3(0.27).kv_int8_pack_bytes == 0  # the spec posts: nothing booked
    assert "XQA pack" in ki.on_line(ki.geometry(2, 256), 12) or "xqa pack" in ki.on_line(ki.geometry(2, 256), 12)


def test_the_base_cell_of_the_int8_cost_follows_kv_bytes(monkeypatch):
    """Review 36 F6: ``kv_cell_bytes(kv_bytes=...)`` priced the int8 extra against a base cell of 1 B per value whatever ``kv_bytes`` said (a bf16 pool, kv_bytes=2, got
    2048 + 32 = 2080 where the int8 cell is 1056): the int8 cell is 1056 B per layer for every kv_bytes."""
    import dataclasses

    from flliper.srt.formhp_model_geometry import SEED

    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    geo = dataclasses.replace(SEED, attn_layers=12, kv_heads=2, head_dim=256, indexer_kv_heads=1, indexer_head_dim=128, kind="geometry", index_budget=2048, index_ratio=4)
    assert geo.kv_cell_bytes(kv_bytes=1, int8=True, streamed=False) == 12 * (1056 + 64) == 13440
    assert geo.kv_cell_bytes(kv_bytes=2, int8=True, streamed=False) == 13440  # was 12 * (2048 + 32 + 64) = 25728
    assert geo.kv_cell_bytes(kv_bytes=2, int8=False, streamed=False) == 12 * (2048 + 64)
    assert geo.kv_cell_bytes(kv_bytes=1, int8=False, streamed=False) == 13056


# ================================================================================================================== formhp-kvint8-1104: reconstruction per layer
def test_the_reconstruction_of_int8_is_finer_than_fp8_and_inside_the_physics(ki):
    """Order 04.11. (metric = reconstruction accuracy against bf16): the int8 cell's mean relative L1 error is far below the e4m3 cell's on the same rows, and both
    stay inside their physics -- int8 worst group <= half a step of amax/127 (+ the fp16 rounding of the scale), e4m3 <= 2^-4 of the group maximum."""
    torch.manual_seed(21)
    x = (torch.randn(300, H, D) * 1.5).to(torch.bfloat16)
    x[5, 0, :64] = 0  # an all-zero group: never a division by zero, never counted in max
    r = ki.recon_stats(x)
    i8, f8 = r["int8"], r["fp8"]
    assert i8["nonfinite"] == 0 and f8["nonfinite"] == 0
    assert 0.0 < i8["mean"] < 0.5 * f8["mean"], r
    assert i8["max"] <= 0.5 / 127 + 2.0 ** -10, r  # 0.39 % + the fp16 scale rounding
    assert i8["max"] < f8["max"] <= 2.0 ** -4 + 1e-6, r
    # the int8 path IS the production writer + the reader's dequantisation
    back = ki.dequantize_rows(ki.pack_rows(x, H, D), H, D)
    err = (back - x.float()).abs().sum() / x.float().abs().sum()
    assert abs(float(err) - i8["mean"]) < 1e-7


def test_the_effect_collects_every_layer_of_the_rank_then_logs_one_line(ki, monkeypatch, caplog):
    """One EFFECT-LAYER line per QSA layer (reconstruction K / V int8 vs fp8, attention, ms), then ONE FEATURE-EFFECT kv_int8 line over all of them; a layer that
    comes round again before all were seen closes the probe with what it has (a later pass: some layers never reached it)."""
    import logging

    from flliper.srt.layers.attention.qsa import sparse_attn as sa

    monkeypatch.setattr(sa, "_get_rows_config", lambda total_q: (16, 4, 1))
    monkeypatch.setattr(ki, "EFFECT_WINDOW", 64)
    monkeypatch.setattr(ki, "EFFECT_QUERIES", 4)
    torch.manual_seed(22)
    t, hq = 96, 8
    q = torch.randn(t, hq, D).to(torch.float16)
    k = (torch.randn(t, H, D) * 1.5).to(torch.float16)
    v = (torch.randn(t, H, D) * 1.5).to(torch.float16)
    with caplog.at_level(logging.INFO, logger=ki.logger.name):
        assert ki.maybe_log_effect(q, k, v, 0.0625, 0, expected_layers=3) is True
        assert ki.maybe_log_effect(q, k, v, 0.0625, 4, expected_layers=3) is True
        assert ki.effect_pending()
        assert not [r for r in caplog.records if "FEATURE-EFFECT name=kv_int8" in r.getMessage()]
        assert ki.maybe_log_effect(q, k, v, 0.0625, 8, expected_layers=3) is True
        assert not ki.effect_pending() and ki.maybe_log_effect(q, k, v, 0.0625, 9, expected_layers=3) is False
    msgs = [r.getMessage() for r in caplog.records]
    per_layer = [m for m in msgs if "EFFECT-LAYER" in m]
    summary = [m for m in msgs if "FEATURE-EFFECT name=kv_int8" in m]
    assert [m.split("layer=")[1].split()[0] for m in per_layer] == ["0", "4", "8"], per_layer
    for part in ("k_mean_rel int8=", "k_rms_rel int8=", "v_max_rel int8=", "attn_rel_rms int8=", "subnormal_scale_groups=", "ms write int8=", " read int8="):
        assert part in per_layer[0], (part, per_layer[0])
    assert len(summary) == 1, summary
    line = summary[0]
    for part in ("recon_k_mean_rel=int8:", "recon_k_rms_rel=int8:", "recon_k_max_rel=int8:", "recon_v_mean_rel=int8:", "recon_v_max_rel=int8:", ",fp8:", "recon=ok",
                 "subnormal_scale_groups=0",
                 "attn_verdict=OK", "layers=3", "price_ms write int8=", "cost=+32 B/token/layer (+3.1% KV bytes vs fp8)", "verdict=OK"):
        assert part in line, (part, line)
    # int8 below fp8 in the summary numbers themselves
    km = line.split("recon_k_mean_rel=int8:")[1].split()[0]
    assert float(km.split(",fp8:")[0]) < float(km.split(",fp8:")[1])
    # a layer that comes round again closes the probe with the layers it has
    ki._reset_for_tests()
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=ki.logger.name):
        ki.maybe_log_effect(q, k, v, 0.0625, 0, expected_layers=12)
        ki.maybe_log_effect(q, k, v, 0.0625, 4, expected_layers=12)
        assert ki.effect_pending()
        assert ki.maybe_log_effect(q, k, v, 0.0625, 0, expected_layers=12) is False  # the repeat closes, it does not probe
    summary = [r.getMessage() for r in caplog.records if "FEATURE-EFFECT name=kv_int8" in r.getMessage()]
    assert len(summary) == 1 and "layers=2" in summary[0] and not ki.effect_pending(), summary


def test_the_verdict_hangs_on_the_attention_and_the_reconstruction_only_flags_harm(ki):
    """Review kvint8-review-1104 §5 (the measure 02.11. is the attention output): the verdict is the attention verdict over EVERY layer; the
    reconstruction is a component that can only turn it into HARM (int8 > 1.25 x fp8 in the RMS measure or the worst group) or IMPL_GAP -- the relative
    L1 mean is reported, never judged (an outlier channel makes int8 lose there and win where the dot product looks)."""
    def half(i8, f8, nf=0):
        return {"int8": {"mean": i8[0], "rms": i8[1], "max": i8[2], "nonfinite": nf, "subnormal": 0},
                "fp8": {"mean": f8[0], "rms": f8[1], "max": f8[2], "nonfinite": 0, "subnormal": 0}}

    def rec(att_i8, att_f8, k=((0.006, 0.008, 0.004), (0.022, 0.03, 0.058)), v=((0.006, 0.008, 0.004), (0.022, 0.03, 0.058)), nf=0, layer=0):
        return {"layer": layer, "k": half(*k, nf=nf), "v": half(*v), "rows": 96, "heads": H, "head_dim": D,
                "att": {"rel_int8": att_i8, "rel_fp8": att_f8, "ratio": att_i8 / att_f8, "rows": 96, "n_q": 8, "window": 96},
                "ms_write_int8": 0.0, "ms_write_fp8": 0.0, "ms_read_int8": 0.0, "ms_read_fp8": 0.0}

    assert ki.attn_verdict([]) == "IMPL_GAP" and ki.recon_flag([]) == "IMPL_GAP"
    good = [rec(0.01, 0.045, layer=0), rec(0.035, 0.072, layer=4)]
    assert ki.attn_verdict(good) == "OK" and ki.recon_flag(good) == "ok"
    # the CPU outlier-channel case: K's L1 mean 1.05 x fp8, RMS and group max better, attention 0.49 -> OK (L1 is not judged)
    outlier = [rec(0.0351, 0.0720, k=((0.0237, 0.020, 0.0039), (0.0225, 0.030, 0.0588)))]
    assert ki.recon_flag(outlier) == "ok" and ki.attn_verdict(outlier) == "OK"
    assert "verdict=OK " in ki.summary_line(outlier)
    # one layer not better enough in the attention -> NO_EFFECT for the boot
    assert ki.attn_verdict([rec(0.01, 0.045), rec(0.04, 0.045, layer=4)]) == "NO_EFFECT"
    assert ki.attn_verdict([rec(0.06, 0.045)]) == "HARM"
    # the reconstruction turns an OK attention into HARM: RMS or the worst group above 1.25 x fp8
    bad_rms = [rec(0.01, 0.045, v=((0.006, 0.04, 0.004), (0.022, 0.03, 0.058)))]
    bad_max = [rec(0.01, 0.045, k=((0.006, 0.008, 0.08), (0.022, 0.03, 0.058)))]
    assert ki.recon_flag(bad_rms) == "HARM" and ki.recon_flag(bad_max) == "HARM"
    assert "verdict=HARM " in ki.summary_line(bad_rms) and "attn_verdict=OK" in ki.summary_line(bad_rms) and "recon=HARM" in ki.summary_line(bad_rms)
    assert ki.recon_flag([rec(0.01, 0.045, nf=1)]) == "IMPL_GAP" and "verdict=IMPL_GAP " in ki.summary_line([rec(0.01, 0.045, nf=1)])


def test_the_backend_passes_the_rank_s_qsa_layer_count(ki):
    import types

    from flliper.srt.layers.attention import qwen_sparse_attn_backend as be

    full = types.SimpleNamespace(layer_num=12)
    assert be.QwenSparseAttnBackend._kv_effect_layers(types.SimpleNamespace(token_to_kv_pool=types.SimpleNamespace(full_kv_pool=full, layer_num=48))) == 12
    assert be.QwenSparseAttnBackend._kv_effect_layers(types.SimpleNamespace(token_to_kv_pool=types.SimpleNamespace(layer_num=5))) == 5
    assert be.QwenSparseAttnBackend._kv_effect_layers(types.SimpleNamespace()) == 1
    src = (ROOT / "layers" / "attention" / "qwen_sparse_attn_backend.py").read_text()
    assert "expected_layers=QwenSparseAttnBackend._kv_effect_layers(self)" in src


# ================================================================================================================== v6 (review kvint8-review-1104)
def test_recon_reports_rms_and_counts_subnormal_scales(ki):
    """The RMS measure (the one the HARM flag reads) and the groups whose fp16 scale is subnormal (amax < 127 x 2^-14): named, not clamped."""
    torch.manual_seed(31)
    x = (torch.randn(40, H, D) * 1.5).to(torch.bfloat16)
    x[3, 1, 64:128] = (torch.randn(64) * 1e-3).to(torch.bfloat16)  # amax ~3e-3 < 7.8e-3: a subnormal scale
    x[7, 0, :64] = 0  # a zero group: scale 0, not subnormal
    r = ki.recon_stats(x)
    assert r["int8"]["subnormal"] == 1 and r["fp8"]["subnormal"] == 0, r
    assert 0.0 < r["int8"]["rms"] < r["fp8"]["rms"], r
    packed = ki.pack_rows(x, H, D).reshape(40, -1)
    sc = packed[3, H * D :].contiguous().view(torch.float16).float()
    assert 0 < float(sc[1 * (D // 64) + 1]) < ki.F16_MIN_NORMAL  # the stored scale of that group IS subnormal: the writer is unchanged


def test_two_identity_callers_with_different_tags_are_refused(ki, monkeypatch):
    """Review §2 SOLL: _TAGGED compares every caller with the one before (not only the last one with the pool)."""
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_FORMAT", "int8_g64")
    answers = iter([True, True, False])
    monkeypatch.setattr(ki, "rank_applies", lambda hf=None, is_draft_pool_worker=False, on=None: next(answers))
    assert ki.kv_format_tag(None) == "+int8g64" and ki.kv_format_tag(None) == "+int8g64"
    with pytest.raises(RuntimeError, match=r"was '\+int8g64' for an earlier identity caller and is '' now"):
        ki.kv_format_tag(None)


def test_the_int8_rows_kernel_has_its_own_stages_inside_the_shared_memory(monkeypatch):
    """Review §3: the lean decode band raises the table's stages to 3; the int8 kernel caps its own stages by an upper estimate against the card's
    opt-in shared memory (sm_86 / sm_120: 101376 B), and learns one stage less from a Triton OutOfResources at the first launch."""
    from flliper.srt.layers.attention.qsa import sparse_attn as sa

    lim = sa.INT8_ROWS_SMEM_DEFAULT
    # the per-group scale load: BLOCK_N 64 x 2 stages fits (the fp8 kernel's own estimate at the pinned (64, 8, 2) is 98816 B and it compiles), 3 do not
    assert sa.int8_rows_smem_bytes(64, 16, 256, 2) <= lim < sa.int8_rows_smem_bytes(64, 16, 256, 3)
    assert sa.int8_rows_stages(64, 16, 256, 3, lim) == 2 and sa.int8_rows_stages(32, 16, 256, 3, lim) == 3 and sa.int8_rows_stages(64, 16, 256, 1, 1000) == 1
    # the old full-width scale load would have staged 6 B per code: over the limit at BLOCK_N 64 even with ONE stage
    assert max(256 * 64 * 2, 16 * 256 * 2) + 1 * (6 * 256 * 64 + 64 * 4) > lim
    full = (ROOT / "layers" / "attention" / "qsa" / "sparse_attn.py").read_text()
    i = full.index("def _sparse_attn_rows_int8_fwd(")
    src = full[i : full.index("\ndef ", i + 10)]
    assert "offs_d[:, None] // 64" not in src and "offs_d[None, :] // 64" not in src and "offs_g[:, None]" in src and "offs_g[None, :]" in src
    # OutOfResources at the launch: one stage less, learned per asked config, logged; any other error is raised
    calls = []

    class OutOfResources(Exception):
        pass

    def fake_launch(*args):
        stages = args[-2]
        calls.append(stages)
        if stages > 1:
            raise OutOfResources("shared memory, Required: 120000, Hardware limit: 101376")

    monkeypatch.setattr(sa, "_launch_int8_rows", fake_launch)
    monkeypatch.setattr(sa, "_INT8_STAGES_LEARNED", {})
    from flliper.srt import formhp_kvint8 as ki

    geo = ki.geometry(H, D)
    q = torch.randn(3, 8, D).to(torch.float16)
    pool = torch.zeros(16, 1, geo.row_bytes, dtype=torch.uint8)
    rows = torch.zeros(3, 4, dtype=torch.int32)
    sa._sparse_attn_rows_int8(q, pool, pool, rows, 0.0625, None, geo, (64, 8, 3))
    assert calls == [3, 2, 1] and sa._INT8_STAGES_LEARNED == {(64, 8, 3): 1}
    monkeypatch.setattr(sa, "_launch_int8_rows", lambda *a: (_ for _ in ()).throw(ValueError("other")))
    with pytest.raises(ValueError, match="other"):
        sa._sparse_attn_rows_int8(q, pool, pool, rows, 0.0625, None, geo, (64, 8, 2))


def test_the_probe_never_reads_the_host_in_the_forward_and_resolves_later(ki, monkeypatch, caplog):
    """Review §4: no host sync in the forward path (no .item / .tolist / .cpu / synchronize in the device functions); a record whose copy has not landed
    stays pending (``event.query()`` False: no wait) and is logged by a LATER call once it has."""
    import logging

    for fn in (ki._probe_layer_dev, ki._recon_dev, ki._attn_dev, ki._window_rows, ki.poll_effect, ki._resolve):
        src = inspect.getsource(fn)
        for bad in (".item(", ".cpu(", "synchronize(", "torch.cuda.synchronize"):
            assert bad not in src, (fn.__name__, bad)
    assert ".tolist()" not in inspect.getsource(ki._probe_layer_dev)

    class Ev:
        def __init__(self):
            self.ready = False

        def query(self):
            return self.ready

    torch.manual_seed(33)
    q = torch.randn(96, 8, D).to(torch.float16)
    k = (torch.randn(96, H, D) * 1.5).to(torch.float16)
    v = (torch.randn(96, H, D) * 1.5).to(torch.float16)
    from flliper.srt.layers.attention.qsa import sparse_attn as sa

    monkeypatch.setattr(sa, "_get_rows_config", lambda total_q: (16, 4, 1))
    monkeypatch.setattr(ki, "EFFECT_WINDOW", 64)
    monkeypatch.setattr(ki, "EFFECT_QUERIES", 4)
    ev = Ev()
    real = ki._probe_layer_dev

    def lagged(*a, **kw):
        rec = real(*a, **kw)
        rec["done"] = ev  # a copy still on its way
        return rec

    monkeypatch.setattr(ki, "_probe_layer_dev", lagged)
    with caplog.at_level(logging.INFO, logger=ki.logger.name):
        assert ki.maybe_log_effect(q, k, v, 0.0625, 2, expected_layers=1) is True
        assert ki.effect_pending() and len(ki._PENDING) == 1 and not [r for r in caplog.records if "EFFECT" in r.getMessage()]
        assert ki.maybe_log_effect(q, None, None, 0.0625, 2, eligible=False) is False  # an ineligible extend polls: not landed, nothing logged
        assert len(ki._PENDING) == 1
        ev.ready = True
        ki.maybe_log_effect(q, None, None, 0.0625, 2, eligible=False)
    msgs = [r.getMessage() for r in caplog.records]
    assert [m for m in msgs if "EFFECT-LAYER layer=2" in m] and [m for m in msgs if "FEATURE-EFFECT name=kv_int8" in m and "verdict=OK" in m], msgs
    assert not ki.effect_pending() and not ki._PENDING


def test_the_probe_books_its_transients(ki, monkeypatch):
    """Review §4 (never unbooked VRAM): the probe of a layer runs inside ``formhp_vram_ledger.scope`` with its upper bound."""
    import contextlib

    from flliper.srt import formhp_vram_ledger as fvl
    from flliper.srt.layers.attention.qsa import sparse_attn as sa

    seen = []

    @contextlib.contextmanager
    def scope(name, mib):
        seen.append((name, mib))
        yield

    monkeypatch.setattr(fvl, "scope", scope)
    monkeypatch.setattr(sa, "_get_rows_config", lambda total_q: (16, 4, 1))
    monkeypatch.setattr(ki, "EFFECT_WINDOW", 64)
    monkeypatch.setattr(ki, "EFFECT_QUERIES", 4)
    torch.manual_seed(34)
    q = torch.randn(96, 8, D).to(torch.float16)
    k = (torch.randn(96, H, D)).to(torch.float16)
    ki.maybe_log_effect(q, k, k, 0.0625, 0, expected_layers=1)
    assert seen == [("kv_int8 effect probe", ki.probe_bytes(96, H, D, 4, 64) / float(1 << 20))], seen
    # the production numbers: t 4096, 2 x 256, 8 queries, window 1024 -- 27.2 MiB booked as an upper bound (v5: ~50 MiB, unbooked)
    assert 20 * (1 << 20) < ki.probe_bytes(4096, 2, 256, 8, 1024) < 32 * (1 << 20)


def test_the_boot_warmup_request_carries_the_warmup_rid_prefix(ki):
    src = (ROOT / "entrypoints" / "http_server.py").read_text()
    i = src.index("def _execute_server_warmup")
    body = src[i : i + 12000]
    assert "from flliper.srt.formhp_kvint8 import WARMUP_RID_PREFIX" in body and 'json_data["rid"] =' in body
    assert body.index('json_data["rid"] =') < body.index("# Send a warmup request")
