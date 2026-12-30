# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1220 (k36): Mistral Large 5's K / V rows in int8 (vi).

The rows are formhp_kvint8's packed rows -- the recipe of Qwen's operation (Basalt kv_q8, MIT): int8 codes + one fp16 scale per 64 values --
padded to 272 B at 1 x 256 (264 B of codes + scales, 8 B of zero pad): the K/V stream moves 16 B words, a 264-B row has no streamed form
(two 272-B rows, K and V apart, instead of Basalt's one 528-B K|V row -- +3 % named). Default ON
(``FLLIPER_ML5_KV_INT8``); the MTP block keeps its bf16 rows (as Basalt).

Pinned here, each with its mutant: the geometry (272 / pad 8, Qwen's 528 unchanged), the pad (zero, never read), the writer (Triton = the
reference bytes, the pad untouched), the ROWS KERNEL over the padded rows (bit-identical to the unpadded rows; the geometry without the pad
refused by name; a 264-B stride over 272-B rows reads other values), the STREAM (host copy, staging gather) and the RING (the resident rows:
the same bytes) at 272 B, the plan's posts and the pool configurator's cell at the new geometry (the draft term stays bf16).
CPU only (CUDA_VISIBLE_DEVICES=, the Triton interpreter)."""

from __future__ import annotations

import os
import types
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

D = 256


@pytest.fixture(scope="module", autouse=True)
def _triton_interpreter():
    from flliper.test.triton_interpret import interpreted_kernels

    with interpreted_kernels():
        yield


@pytest.fixture()
def ki():
    from flliper.srt import formhp_kvint8 as m

    m._reset_for_tests()
    yield m
    m._reset_for_tests()


class _Layer:
    layer_id = 0


# ------------------------------------------------------------------------------------------------------------------ geometry / switches
def test_mistral_rows_are_272_bytes_and_qwens_rows_stay_528(ki):
    from flliper.srt.mem_cache import sparse_mqa_kv_pool as sm

    g = sm.kv_geometry(1, D)
    assert (g.row_bytes, g.pad, ki.data_bytes(g), g.cell_bytes) == (272, 8, 264, 544)
    assert ki.align_of(g) == 272 and ki.geometry(1, D, ki.align_of(g)) == g
    q = ki.geometry(2, D)                                    # Qwen's operation: no pad, as before
    assert (q.row_bytes, q.pad, q.cell_bytes) == (528, 0, 1056) and ki.align_of(q) == 1 and ki.geometry(2, D, 16) == q
    assert sm.kv_row_bytes(1, D, True) == 272 and sm.kv_row_bytes(1, D, False) == 512
    assert sm.kv_int8_fits(1, D) and not sm.kv_int8_fits(0, D) and not sm.kv_int8_fits(1, 16)


def test_the_switches_are_on_by_default_and_off_by_name(monkeypatch):
    from flliper.srt.mem_cache import sparse_mqa_kv_pool as sm

    monkeypatch.delenv(sm.KV_INT8_ENV, raising=False)
    monkeypatch.delenv(sm.INDEX_FP8_ENV, raising=False)
    assert sm.kv_int8_on() and sm.kv_int8_on("auto") and sm.index_fp8_on()
    assert not sm.kv_int8_on("bfloat16") and not sm.kv_int8_on("bf16")       # an explicit --kv-cache-dtype builds what it names
    assert not sm.kv_int8_on("fp8_e4m3")
    hf = types.SimpleNamespace(sparse_mqa_index_head_dim=128, head_dim=D)
    assert sm.kv_int8_applies(hf) and not sm.kv_int8_applies(hf, is_draft_pool_worker=True)   # the MTP block keeps bf16
    assert not sm.kv_int8_applies(types.SimpleNamespace(sparse_mqa_index_head_dim=None, head_dim=D))
    assert not sm.kv_int8_applies(mock.MagicMock())                         # a mock config is no sparse-MQA model
    assert not sm.kv_int8_applies(hf, head_num=0)                           # an expert rank without a K/V head
    monkeypatch.setenv(sm.KV_INT8_ENV, "0")
    monkeypatch.setenv(sm.INDEX_FP8_ENV, "0")
    assert not sm.kv_int8_on() and not sm.index_fp8_on() and not sm.kv_int8_applies(hf)


def test_the_boot_line_names_both_formats_and_the_bf16_mtp_block():
    from flliper.srt.mem_cache import sparse_mqa_kv_pool as sm

    on = sm.on_line(sm.kv_geometry(1, D), 1, D, 8, 128, True)
    assert "FORMHP-ML5-KV8 ON" in on and "272 B a row incl. 8 B pad" in on and "544 B K + V" in on and "1024 B bf16" in on
    assert "= 132 B against 256 B bf16" in on and "5408 B a token" in on and "10240 B all bf16" in on and "MTP block keeps its bf16" in on
    off = sm.on_line(None, 1, D, 8, 128, False)
    assert "FORMHP-ML5-KV8 OFF" in off and "1024 B K + V" in off and "FLLIPER_ML5_INDEX_FP8=0" in off and "10240 B a token" in off


# ------------------------------------------------------------------------------------------------------------------ the pad, the writer
def test_the_pad_is_zero_and_never_read(ki):
    torch.manual_seed(1)
    x = (torch.randn(5, 1, D) * 3).to(torch.bfloat16)
    p = ki.quantize_rows(x, 16)
    assert tuple(p.shape) == (5, 272)
    assert torch.equal(p[:, :264], ki.quantize_rows(x)) and int(p[:, 264:].sum()) == 0
    ref = ki.dequantize_rows(ki.quantize_rows(x), 1, D)
    p[:, 264:] = 0xFF                                                       # a poisoned pad changes nothing
    assert torch.equal(ki.dequantize_rows(p, 1, D, align=16), ref)
    assert torch.equal(ki.dequantize_rows(p, 1, D, dtype=torch.bfloat16, align=16), ref.to(torch.bfloat16))
    # mutant: a reader that does not know the pad cuts the 272-B rows as 264-B rows
    with pytest.raises(RuntimeError):
        ki.dequantize_rows(p, 1, D)


def test_the_triton_writer_stores_the_reference_bytes_and_leaves_the_pad(ki):
    torch.manual_seed(2)
    k = (torch.randn(6, 1, D) * 2).to(torch.float16)
    v = (torch.randn(6, 1, D) * 2).to(torch.float16)
    out = ki.pack_rows(k, 1, D, 16)                                         # the Triton quantiser (interpreter)
    assert tuple(out.shape) == (6, 1, 272) and torch.equal(out.reshape(6, 272), ki.quantize_rows(k, 16))
    kb = torch.zeros(20, 1, 272, dtype=torch.uint8)
    vb = torch.zeros_like(kb)
    kb[:, :, 264:] = 0x5A
    vb[:, :, 264:] = 0x5A
    loc = torch.tensor([3, 4, 9, 10, 15, 19])
    ki.quant_store(k, v, kb, vb, loc, 1, D, 16)
    assert torch.equal(kb[loc, 0, :264], ki.quantize_rows(k)) and torch.equal(vb[loc, 0, :264], ki.quantize_rows(v))
    assert bool((kb[:, :, 264:] == 0x5A).all()) and bool((vb[:, :, 264:] == 0x5A).all())     # the writer never touches the pad
    rest = torch.ones(20, dtype=torch.bool)
    rest[loc] = False
    assert int(kb[rest, :, :264].sum()) == 0 and int(vb[rest, :, :264].sum()) == 0
    # the stock pool class over the padded rows: the writer goes through quant_store with the pad
    ki.configure(1, D, 16)
    pool = ki._pool_class()(size=30, page_size=1, dtype=torch.uint8, head_num=1, head_dim=272, layer_num=1, device="cpu",
                            enable_memory_saver=False)
    pool.set_kv_buffer(_Layer(), loc, k, v)
    assert ki.pool_geometry(pool).row_bytes == 272
    assert torch.equal(pool.k_buffer[0][loc, 0, :264], ki.quantize_rows(k))


# ------------------------------------------------------------------------------------------------------------------ the rows kernel
def _ref_attend(q, k, v, rows, scale):
    out = torch.zeros(q.shape, dtype=torch.float32)
    for t in range(q.shape[0]):
        r = rows[t][rows[t] >= 0].long()
        att = (q[t].float() @ k[r, 0].float().T) * scale
        out[t] = att.softmax(-1) @ v[r, 0].float()
    return out


def test_the_rows_kernel_reads_the_padded_rows_bit_identical_to_unpadded_rows(ki, monkeypatch):
    from flliper.srt.layers.attention.qsa import sparse_attn as sa

    monkeypatch.setattr(sa, "_get_rows_config", lambda total_q: (16, 4, 1))
    torch.manual_seed(3)
    k = (torch.randn(40, 1, D) * 1.5).to(torch.float16)
    v = (torch.randn(40, 1, D) * 1.5).to(torch.float16)
    g272, g264 = ki.geometry(1, D, 16), ki.geometry(1, D)
    k272, v272 = ki.pack_rows(k, 1, D, 16), ki.pack_rows(v, 1, D, 16)
    k264, v264 = ki.pack_rows(k, 1, D), ki.pack_rows(v, 1, D)
    q = torch.randn(3, 16, D).to(torch.float16)                             # 16 query heads on the one K/V head (Mistral Large 5)
    rows = torch.tensor([[4, 9, 12, 33, 39, -1, -1, -1], [5, 6, 7, 0, -1, -1, -1, -1], [1, 2, 3, 10, 11, 20, 30, 38]], dtype=torch.int32)
    scale = D ** -0.5
    out272, _ = sa.sparse_attn_rows_triton(q, k272, v272, rows, scale, kv_int8=g272)
    out264, _ = sa.sparse_attn_rows_triton(q, k264, v264, rows, scale, kv_int8=g264)
    assert torch.equal(out272, out264)                                      # the pad changes no byte the kernel reads
    kd = ki.dequantize_rows(k272.reshape(-1, 272), 1, D, align=16)
    vd = ki.dequantize_rows(v272.reshape(-1, 272), 1, D, align=16)
    ref = _ref_attend(q, kd, vd, rows, scale)
    assert float((out272.float() - ref).abs().max()) < 6e-3                # fp16 keys / values / output in the kernel (|out| <= ~1.5)
    # mutant 1: the geometry without the pad over the 272-B pool -- refused by name, never read
    with pytest.raises(TypeError, match=r"\[rows, 1, 264\] pool is required, got \(40, 1, 272\)"):
        sa.sparse_attn_rows_triton(q, k272, v272, rows, scale, kv_int8=g264)
    # mutant 2: the 272-B bytes read at a 264-B stride (a pool that forgot the pad) -- other values
    bad_k = k272.reshape(-1)[: 40 * 264].reshape(40, 1, 264)
    bad_v = v272.reshape(-1)[: 40 * 264].reshape(40, 1, 264)
    out_bad, _ = sa.sparse_attn_rows_triton(q, bad_k, bad_v, rows, scale, kv_int8=g264)
    assert not torch.allclose(out_bad.float(), ref, atol=0.1)               # (bytes of codes read as fp16 scales: even NaN)


# ------------------------------------------------------------------------------------------------------------------ the stream and the ring
@pytest.fixture()
def sk(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_KV_STREAM", raising=False)
    from flliper.srt import formhp_kvint8 as ki
    from flliper.srt import formhp_kvstream as ks
    from flliper.srt.mem_cache.sparse_mqa_kv_pool import KV_ROW_ALIGN, stream_cap

    ki._reset_for_tests()
    ks._reset_for_tests()
    plan8 = ki.pool_plan(1, D, align=KV_ROW_ALIGN, force=True)              # what the mixin builds for Mistral Large 5
    assert (plan8.dtype, plan8.head_num, plan8.head_dim) == (torch.uint8, 1, 272)
    plan = ks.configure(4, stream_cap(8), int8_geometry=plan8.geometry)
    pool = ks.pool_class()(size=60, page_size=4, dtype=torch.uint8, head_num=1, head_dim=272, layer_num=2, device="cpu",
                           enable_memory_saver=False)
    yield ki, ks, pool, plan8.geometry, plan
    ki._reset_for_tests()
    ks._reset_for_tests()
    ks.note_geometry(0)


def test_the_stream_and_the_ring_hold_the_272_byte_rows(sk):
    ki, ks, pool, geo, plan = sk
    assert pool.kv_streamed and ki.pool_geometry(pool) is geo and ki._BUILT["int8"] is True
    assert tuple(pool.k_buffer[0].shape) == (64, 1, 272)                    # the host copy
    assert tuple(pool.get_key_buffer(0).shape) == (plan.n_slots * 4, 1, 272)   # the ring
    assert ks.staging_cell_bytes() == 544                                   # the CHUNK-FIT price: K + V of 272 B
    assert ks.ring_bytes(plan, 8, geo.row_bytes) == 8 * 2 * plan.n_slots * 4 * 272
    torch.manual_seed(4)
    k = (torch.randn(5, 1, D) * 2).to(torch.bfloat16)
    v = (torch.randn(5, 1, D) * 2).to(torch.bfloat16)
    loc = torch.tensor([4, 5, 6, 40, 41])
    pool.set_kv_buffer(_Layer(), loc, k, v)
    ref_k, ref_v = ki.quantize_rows(k, 16), ki.quantize_rows(v, 16)
    assert torch.equal(pool.k_buffer[0][loc].reshape(5, 272), ref_k) and torch.equal(pool.v_buffer[0][loc].reshape(5, 272), ref_v)
    out = pool.stream(0).resolve(torch.tensor([[4, 5, 6, 40, 41, -1]], dtype=torch.int32))
    ring_rows = out[0, :5].long()
    assert torch.equal(pool.get_key_buffer(0)[ring_rows].reshape(5, 272), ref_k)    # the ring: the same bytes, pad included
    assert torch.equal(pool.get_value_buffer(0)[ring_rows].reshape(5, 272), ref_v)
    assert torch.equal(pool.stream(0).gather_rows(loc.to(torch.int32), "v"), ref_v)  # the prefill's staging
    assert pool.stream(0).consistent()


def test_the_mtp_rings_cells_do_not_hang_on_the_main_rows(monkeypatch, ki):
    """A drafter's K/V is int8 (before that bf16, as Basalt's MTP block ``kv_row_bytes(KvFmt::Bf16)``) -- whatever the main rows are (``FLLIPER_ML5_KV_INT8``);
    Qwen's int8 cell (--kv-cache-dtype int8_g64) keeps its int8 ring as before."""
    from flliper.srt.mem_cache import sparse_mqa_kv_pool as sm
    from flliper.srt.speculative import formhp_mtp_ring as mr

    monkeypatch.setenv("FLLIPER_FORMHP_MTP_RING", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_FORMAT", "auto")
    monkeypatch.delenv(sm.KV_INT8_ENV, raising=False)
    monkeypatch.setattr(mr, "_sparse_mqa_model", lambda: True)
    monkeypatch.delenv(mr.CELLS_ENV, raising=False)
    assert sm.kv_int8_on(ki.args_kv_dtype()) and mr.ring_form() == "int8"
    monkeypatch.setenv(sm.KV_INT8_ENV, "0")
    assert not sm.kv_int8_on(ki.args_kv_dtype()) and mr.ring_form() == "int8"
    monkeypatch.setenv(mr.CELLS_ENV, "bf16")
    monkeypatch.delenv(sm.KV_INT8_ENV)
    assert sm.kv_int8_on(ki.args_kv_dtype()) and mr.ring_form() == "bf16"
    monkeypatch.setenv("FLLIPER_FORMHP_KV_FORMAT", "int8_g64")
    assert mr.ring_form() == "int8" and not sm.kv_int8_on(ki.args_kv_dtype())


def test_mutant_the_unpadded_row_has_no_streamed_form(ki):
    from flliper.srt import formhp_kvstream as ks

    ks._reset_for_tests()
    try:
        with pytest.raises(RuntimeError, match="264 B, not a multiple of 16 B"):
            ks.configure(4, 8, int8_geometry=ki.geometry(1, D))
        assert ks.configure(4, 8, int8_geometry=ki.geometry(1, D, 16)) is not None
        with pytest.raises(ValueError, match="264 B, not a multiple of 16 B|head_dim 272"):   # a pool built at 264 under the 272-B plan
            ks.pool_class()(size=60, page_size=4, dtype=torch.uint8, head_num=1, head_dim=264, layer_num=1, device="cpu",
                            enable_memory_saver=False)
    finally:
        ks._reset_for_tests()
        ks.note_geometry(0)


# ------------------------------------------------------------------------------------------------------------------ the plan's posts
def _spec_graphs_module():
    """The Mistral Large 5 checkpoint fixtures of test_formhp_spec_graphs_1220 (the real params.json of NemoChonk-Nano, one small shard)."""
    import importlib.util
    import pathlib

    spec = importlib.util.spec_from_file_location("ml5_spec_graphs_fixtures", pathlib.Path(__file__).resolve().parent / "test_formhp_spec_graphs_1220.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ml5_dir(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    return _spec_graphs_module()._ml5_dir(tmp_path)


def _posts(monkeypatch, tmp_path, stream: bool, env=()):
    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_plan as fp

    monkeypatch.setenv("FLLIPER_ML5_STATE", "pool")
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM", "1" if stream else "0")
    monkeypatch.delenv("FLLIPER_FORMHP_KV_STREAM_SLOTS", raising=False)
    for k, v in dict(env).items():
        monkeypatch.setenv(k, v)
    fp.set_model_profile(None)
    posts, _ = fc._measure_posts_ml5(fp.FormHPPosts.measured_formb(1.741), _ml5_dir(tmp_path), 8, "mtp")
    return posts


def test_the_plan_books_the_272_byte_rows_and_the_132_byte_keys(monkeypatch, tmp_path):
    from flliper.srt import formhp_kvstream as ks
    from flliper.srt.mem_cache.sparse_mqa_kv_pool import RING_GRANULE, ring_slots

    slots = ring_slots(8, 4, 2048)
    stamps = ks.miss_stamp_bytes(8, 1)                                       # nemochonk-1221 (k40): the stream's H5a stamps ride in the cell
    streamed = _posts(monkeypatch, tmp_path / "a", stream=True)
    assert streamed.kv_bytes_per_token == 8 * 132 + stamps                  # the keys on the card, e4m3 + scale, + 1 B a row a layer
    paged = lambda row: -(-slots * ks.CELLS_PER_BLOCK * row // RING_GRANULE) * RING_GRANULE   # noqa: E731 -- on whole pages: its memory follows the requests (FORMHP-SEAT-PAGES)
    assert streamed.kv_ring_bytes == 8 * 2 * paged(272)                           # the ring the pool builds (ks.ring_bytes at 272)
    assert streamed.kv_mtp_extra_bytes_per_token == 1024 + 256              # the MTP block's draft row + key: bf16, as Basalt
    src = streamed.source_of("kv_bytes_per_token")[1]
    assert "K / V int8" in src and "272 B a row" in src and "e4m3" in src and "stay bf16" in src
    whole = _posts(monkeypatch, tmp_path / "b", stream=False)
    assert whole.kv_bytes_per_token == 8 * (2 * 272 + 132) and whole.kv_ring_bytes == 0
    # mutant: the 16-bit rows and keys of before (the switches off) -- the numbers the pool would no longer build
    old = _posts(monkeypatch, tmp_path / "c", stream=True, env={"FLLIPER_ML5_KV_INT8": "0", "FLLIPER_ML5_INDEX_FP8": "0"})
    assert old.kv_bytes_per_token == 8 * 256 + stamps and old.kv_ring_bytes == 8 * 2 * paged(512)
    assert old.kv_ring_bytes != streamed.kv_ring_bytes and old.kv_bytes_per_token != streamed.kv_bytes_per_token
    old_whole = _posts(monkeypatch, tmp_path / "d", stream=False, env={"FLLIPER_ML5_KV_INT8": "0", "FLLIPER_ML5_INDEX_FP8": "0"})
    assert old_whole.kv_bytes_per_token == 8 * (1024 + 256)
    # the H5a counter off (last: the helper's env stays set for the rest of the test): no stamp array, no bytes
    no_stamps = _posts(monkeypatch, tmp_path / "a0", stream=True, env={"FLLIPER_FORMHP_KV_STREAM_MISS": "0", "FLLIPER_ML5_KV_INT8": "1",
                                                                       "FLLIPER_ML5_INDEX_FP8": "1"})
    assert no_stamps.kv_bytes_per_token == 8 * 132


def test_the_host_ledger_books_the_272_byte_host_copy(monkeypatch):
    import dataclasses

    from flliper.srt import formhp_model_geometry as fmg
    from flliper.srt import formhp_plan as fp
    from flliper.srt.speculative import formhp_mtp_ring as mr

    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM", "1")
    monkeypatch.setenv("FLLIPER_ML5_STATE", "pool")
    monkeypatch.delenv("FLLIPER_ML5_KV_INT8", raising=False)
    geo = dataclasses.replace(fmg.SEED, attn_layers=8, kv_heads=1, head_dim=256, act_bytes=2, kind="geometry")
    monkeypatch.setattr(fmg, "boot_geometry", lambda: geo)
    sa = types.SimpleNamespace(max_total_tokens=2097152, page_size=1, kv_cache_dtype="auto")
    monkeypatch.setattr("flliper.srt.runtime_context.get_server_args", lambda: sa)
    monkeypatch.setattr(fp, "_host_copy_staged_at_plan", lambda: False)
    monkeypatch.setattr(mr, "_sparse_mqa_model", lambda: True)
    assert fp.kv_stream_host_gib() == pytest.approx(8 * 2 * 2097153 * 272 / 2**30)        # 8.50 GiB
    monkeypatch.setenv("FLLIPER_ML5_KV_INT8", "0")                                         # mutant: the bf16 rows of before
    assert fp.kv_stream_host_gib() == pytest.approx(8 * 2 * 2097153 * 512 / 2**30)        # 16.00 GiB


# ------------------------------------------------------------------------------------------------------------------ the pool configurator's cell
def test_the_configurator_cell_follows_the_pool_and_keeps_the_draft_term_bf16(monkeypatch):
    import importlib.util
    import pathlib

    spec = importlib.util.spec_from_file_location(
        "k22_cells", pathlib.Path(__file__).resolve().parents[1] / "model_executor" / "test_k22_streamed_fixed_pool_cell_1220.py")
    k22 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(k22)
    draft = 1024 + 256                                                      # the MTP block's bf16 row + key (its pool is not streamed, not 8-bit)
    cell, _ = k22._cell(k22.SOLO)                                           # the stream ON, both switches at their default (ON)
    assert cell == 8 * 132 + draft
    cell, _ = k22._cell(dict(k22.SOLO, FLLIPER_FORMHP_KV_STREAM="0"))
    assert cell == 8 * (2 * 272 + 132) + draft                              # the rows on the card: 544 + 132 a layer
    # mutant: the draft term scaled from the 8-bit target cell (the rule before k36) books (544 + 132) for a bf16 draft layer of 1280
    assert int(8 * (2 * 272 + 132) * (1 + 1 / 8)) < 8 * (2 * 272 + 132) + draft
    cell, _ = k22._cell(dict(k22.SOLO, FLLIPER_ML5_KV_INT8="0", FLLIPER_ML5_INDEX_FP8="0"))
    assert cell == 8 * 256 + draft                                          # the switches off: the cell of before
