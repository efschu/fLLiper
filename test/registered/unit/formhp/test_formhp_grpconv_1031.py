# SPDX-License-Identifier: Apache-2.0
"""formhp-grpconv-1031: the batched grouped-blk rows <-> Marlin converters (kernel_impl/marlin_grouped_batch.py) give the bytes of
the per-expert reference for every descriptor Marlin computes.

Boot dkrnfawq (AWQ int4 g32+zp, Rev a1152642b4): cold_convert_ms=5146.6 for 3662 experts (1.4 ms per expert, NVFP4 0.014) and the
swap's card -> CPU landings at 0.01 GB/s -- the cold ring, the swap mover's rows -> arena and arena -> rows all converted per
expert. The batch converts a wave in a fixed number of launches; this file pins it to the reference on CPU (the numpy layout the
CUDA ``gptq_marlin_repack`` must produce, here over the K-stacked experts), through the production entry points (cold_convert,
device_rows_to_marlin, device_marlin_to_rows) and the Notaus. Plain pytest, CPU only, never -n.
"""

from __future__ import annotations

import os

import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.expfmt.descriptor import FormatDescriptor  # noqa: E402
from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc  # noqa: E402
from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg  # noqa: E402
from flliper.srt.expfmt.kernel_impl import marlin_grouped_batch as mgb  # noqa: E402
from flliper.srt.expfmt.loaders import grouped_common as gcm  # noqa: E402

DESCS = [
    FormatDescriptor("int-zp", 4, 32, "bfloat16", "ct-pack-quantized", zp_dtype="int4"),       # cyankiwi "AWQ"
    FormatDescriptor("int-zp", 4, 128, "float16", "awq", zp_dtype="int4"),                     # AutoAWQ g128 (fp16 scales round)
    FormatDescriptor("int-zp", 4, -1, "bfloat16", "ct-pack-quantized", zp_dtype="int4"),
    FormatDescriptor("int-sym", 4, 128, "bfloat16", "ct-pack-quantized"),                      # AutoRound / GPTQ g128 sym
    FormatDescriptor("int-sym", 4, 32, "bfloat16", "ct-pack-quantized"),
    FormatDescriptor("int-sym", 4, 64, "float16", "gptq"),
    FormatDescriptor("int-sym", 4, -1, "bfloat16", "ct-pack-quantized"),
    FormatDescriptor("int-sym", 4, 128, "bfloat16", "gptq", act_order=True),                   # desc_act
    FormatDescriptor("int-sym", 4, 32, "float16", "gptq", act_order=True),
    FormatDescriptor("int-sym", 8, -1, "bfloat16", "ct-int-quantized"),                        # int8 channel
    FormatDescriptor("int-sym", 8, 128, "bfloat16", "gptq"),
    FormatDescriptor("int-sym", 8, 64, "bfloat16", "ct-int-quantized", act_order=True),
    FormatDescriptor("fp8-e4m3", 8, 128, "float32", "fp8-block", block_rows=128),              # block FP8
    FormatDescriptor("fp8-e4m3", 8, -1, "bfloat16", "ct-float-quantized"),
    FormatDescriptor("fp8-e4m3", 8, 128, "bfloat16", "ct-float-quantized"),
    FormatDescriptor("fp4-e2m1", 4, 32, "float8_e8m0fnu", "ct-pack-quantized"),                # MXFP4
]
IDS = [d.key for d in DESCS]


@pytest.fixture(autouse=True)
def _grouped_blk_way(monkeypatch):
    """formhp-awqway-1031: this file pins the group formats' grouped-blk way (the format's own device converters over grouped-blk rows)
    -- since the NVFP4 way is the default for the 4-bit integer descriptors, that way is FLLIPER_FORMHP_GROUPED_NVFP4WAY=0 (Notaus)."""
    monkeypatch.setenv("FLLIPER_FORMHP_GROUPED_NVFP4WAY", "0")
H, I, N = 512, 256, 3


def _experts(d, n=N, seed=31, h=H, i=I):
    g = torch.Generator().manual_seed(seed)
    ex = [(gc.synthetic_record(d, i, h, g), gc.synthetic_record(d, i, h, g), gc.synthetic_record(d, h, i, g)) for _ in range(n)]
    if d.act_order:   # one fused w13: gate and up share g_idx (GPTQ desc_act orders by the shared input)
        ex = [(a, gcm.make_projection(d, b.codes, b.scales, zeros=b.zeros, g_idx=a.g_idx), c) for a, b, c in ex]
    return ex


def _rows(d, experts):
    rows = [gc.cpu_rows(d, *e) for e in experts]
    return torch.stack([r.gu for r in rows]), torch.stack([r.down for r in rows])


def _same_block(a, b):
    assert a.fields() == b.fields(), (a.fields(), b.fields())
    for f in b.fields():
        x, y = getattr(a, f), getattr(b, f)
        assert x.dtype == y.dtype and tuple(x.shape) == tuple(y.shape), (f, x.dtype, y.dtype, x.shape, y.shape)
        assert torch.equal(x.contiguous().reshape(-1).view(torch.uint8), y.contiguous().reshape(-1).view(torch.uint8)), f


def _exact_inverse(d) -> bool:
    return not mg.scale_rounding(d) and not (d.number == "fp8-e4m3" and d.scale_dtype != "bfloat16")


@pytest.mark.parametrize("d", DESCS, ids=IDS)
def test_rows_to_marlin_batch_equals_per_expert_reference(d):
    assert mg.marlin_refusal(d) is None, mg.marlin_refusal(d)
    ex = _experts(d)
    gu, dn = _rows(d, ex)
    ref = mg.native_to_marlin(d, ex, torch.bfloat16)
    _same_block(mgb.rows_to_marlin(d, gu, dn, torch.bfloat16, validate=True), ref)
    _same_block(mgb.rows_to_marlin(d, gu, dn, torch.bfloat16, validate=False), ref)


@pytest.mark.parametrize("d", DESCS, ids=IDS)
def test_marlin_to_rows_batch_equals_per_slot_reference(d):
    ex = _experts(d, seed=32)
    blk = mg.native_to_marlin(d, ex, torch.bfloat16)
    want = []
    for s in range(N):
        try:
            r = gc.cpu_rows(d, *mg.marlin_to_projections(d, blk, s))
        except Exception as exc:  # noqa: BLE001 -- the reference refuses a rounded arena by name: the batch must not invent bytes
            pytest.skip(f"reference inverse refuses: {exc}")
        want.append(r)
    gu, dn = mgb.marlin_to_rows(d, blk)
    for s in range(N):
        assert torch.equal(gu[s], want[s].gu) and torch.equal(dn[s], want[s].down), s
    gu2, dn2 = mgb.marlin_to_rows(d, blk, [2, 0])
    assert torch.equal(gu2[0], want[2].gu) and torch.equal(dn2[1], want[0].down)
    if _exact_inverse(d):   # arena -> rows -> arena is the identity where the arena kept the shipped scales
        _same_block(mgb.rows_to_marlin(d, gu, dn, torch.bfloat16), blk)


def test_marlin_to_rows_chunks_give_the_same_bytes(monkeypatch):
    d = DESCS[0]
    blk = mg.native_to_marlin(d, _experts(d, n=5, seed=33), torch.bfloat16)
    full = mgb.marlin_to_rows(d, blk)
    monkeypatch.setenv("FLLIPER_FORMHP_GRPCONV_CHUNK_MB", "0.5")   # 1 expert per chunk at H=512, I=256
    part = mgb.marlin_to_rows(d, blk, list(range(5)))
    assert torch.equal(full[0], part[0]) and torch.equal(full[1], part[1])


@pytest.mark.parametrize("d", [DESCS[0], DESCS[7], DESCS[12]], ids=[DESCS[0].key, DESCS[7].key, DESCS[12].key])
def test_production_entry_points_take_the_batch_and_the_notaus_the_reference(d, monkeypatch):
    from flliper.srt.expfmt import entry as EN
    from flliper.srt.expfmt.formats import grouped as G

    fmt = G.make_entry(d)
    prev = EN.current()
    EN.set_current(fmt)
    try:
        ex = _experts(d, seed=34)
        gu, dn = _rows(d, ex)
        ref = mg.native_to_marlin(d, ex, torch.bfloat16)
        calls = []
        real = mgb.rows_to_marlin
        monkeypatch.setattr(mgb, "rows_to_marlin", lambda *a, **k: calls.append(1) or real(*a, **k))
        conv = fmt.cold_convert()
        _same_block(conv(gu, dn, torch.ones(N), torch.ones(N)), ref)
        _same_block(G._GroupedOps.device_rows_to_marlin(gu, dn, torch.bfloat16), ref)
        assert len(calls) == 2, "cold_convert / device_rows_to_marlin did not take the batched converter"
        if _exact_inverse(d):
            gu2, dn2 = G._GroupedOps.device_marlin_to_rows(ref)
            assert torch.equal(gu2, gu) and torch.equal(dn2, dn)
        monkeypatch.setenv("FLLIPER_FORMHP_GRPCONV_BATCH", "0")
        calls.clear()
        _same_block(fmt.cold_convert()(gu, dn, torch.ones(N), torch.ones(N)), ref)
        _same_block(G._GroupedOps.device_rows_to_marlin(gu, dn, torch.bfloat16), ref)
        assert not calls, "the Notaus FLLIPER_FORMHP_GRPCONV_BATCH=0 still took the batch"
    finally:
        EN.set_current(prev)


def test_refusals_stay_by_name():
    d = DESCS[0]
    ex = _experts(d, seed=35)
    blk = mg.native_to_marlin(d, ex, torch.bfloat16)
    blk.z13 = None
    with pytest.raises(Exception, match="zero points"):
        mgb.marlin_to_rows(d, blk)
    with pytest.raises(Exception, match="3 bit"):
        mgb.rows_to_marlin(FormatDescriptor("int-sym", 3, 32, "bfloat16", "ct-int-quantized"),
                           torch.zeros(1, 512, 4, 28, dtype=torch.uint8), torch.zeros(1, 256, 8, 28, dtype=torch.uint8))


def test_swap_mover_fdev_selfcheck_and_convert_label(monkeypatch):
    """The swap mover on the format's device converters says convert=gpu, checks them against the reference converters before
    the first move (fdev_selfcheck), and a mismatch puts it on the reference converters by name (convert=cpu)."""
    import types

    from flliper.srt.expfmt import entry as EN
    from flliper.srt.expfmt.formats import grouped as G
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    d = DESCS[0]
    fmt = G.make_entry(d)
    prev = EN.current()
    EN.set_current(fmt)
    try:
        blk = mg.native_to_marlin(d, _experts(d, seed=37), torch.bfloat16)
        arenas = types.SimpleNamespace(blocks={0: blk})
        mv = sc.ExpertLayoutMover(device="cpu", mode="gpu", batch=N)
        assert mv.fdev is not None and mv.mode == "cpu" and mv.convert_label == "gpu", (mv.fdev, mv.mode, mv.why_cpu)
        assert sc.mover_selfcheck(mv, arenas, None) is None
        real = mgb.marlin_to_rows

        def broken(*a, **k):
            gu, dn = real(*a, **k)
            gu = gu.clone()
            gu.view(-1)[5] ^= 1
            return gu, dn

        monkeypatch.setattr(mgb, "marlin_to_rows", broken)
        why = sc.mover_selfcheck(mv, arenas, None)
        assert why is not None and "differs" in why, why
        mv.disable_gpu(f"self-check FAILED ({why})")
        assert mv.fdev is None and mv.convert_label == "cpu"
        assert sc.ExpertLayoutMover(device="cpu", mode="cpu").convert_label == "cpu"
    finally:
        EN.set_current(prev)


# ---- formhp-reviewm-1031 (M2): chunk by the counted peak, limited by the card's available memory, named fallback ----------------
def test_chunk_size_uses_the_counted_peak_not_three_copies(monkeypatch):
    dev = torch.device("cpu")
    monkeypatch.setenv("FLLIPER_FORMHP_GRPCONV_CHUNK_MB", "64")
    k, n = 2048, 1536
    assert mgb._experts_per_chunk(dev, k, n) == max(1, (64 << 20) // (mgb._PEAK_COPIES * k * n))
    assert mgb._PEAK_COPIES >= 5  # the code-counted peak (see the table above _PEAK_COPIES); the old factor was 3


def test_chunk_is_limited_by_available_vram_with_a_floor(monkeypatch, caplog):
    import logging

    dev = torch.device("cpu")
    monkeypatch.setenv("FLLIPER_FORMHP_GRPCONV_CHUNK_MB", "512")
    k, n = 512, 512
    one = mgb._PEAK_COPIES * k * n
    monkeypatch.setattr(mgb, "_avail_bytes", lambda d: 400 << 20)       # card nearly full: 1/4 = 100 MiB < the env 512 MiB
    with caplog.at_level(logging.INFO, logger=mgb.logger.name):
        assert mgb._experts_per_chunk(dev, k, n) == (100 << 20) // one
    assert any("GRPCONV-CHUNK" in r.getMessage() and "experts_per_chunk" in r.getMessage() for r in caplog.records)
    monkeypatch.setattr(mgb, "_avail_bytes", lambda d: 2 * one)         # tiny budget: the floor (8 MiB) and at least one expert
    assert mgb._experts_per_chunk(dev, k, n) == max(1, mgb._CHUNK_FLOOR // one)


def test_one_expert_over_the_available_memory_raises_the_named_fallback(monkeypatch):
    monkeypatch.setattr(mgb, "_avail_bytes", lambda d: 1 << 20)
    with pytest.raises(mgb.BatchOverBudget, match="available"):
        mgb._experts_per_chunk(torch.device("cpu"), 2048, 1536)


def test_over_budget_takes_the_reference_path_with_the_same_bytes(monkeypatch, caplog):
    import logging

    from flliper.srt.expfmt import entry as EN
    from flliper.srt.expfmt.formats import grouped as G

    d = DESCS[0]
    fmt = G.make_entry(d)
    prev = EN.current()
    EN.set_current(fmt)
    try:
        blk = mg.native_to_marlin(d, _experts(d, seed=41), torch.bfloat16)
        want = mgb.marlin_to_rows(d, blk)
        monkeypatch.setattr(mgb, "_avail_bytes", lambda dev: 1)
        with caplog.at_level(logging.WARNING):
            gu, dn = G._GroupedOps.device_marlin_to_rows(blk)
        assert any("GRPCONV-BATCH-OVER-BUDGET" in r.getMessage() for r in caplog.records)
        assert torch.equal(gu, want[0]) and torch.equal(dn, want[1])
    finally:
        EN.set_current(prev)


def test_chunked_output_has_no_cat_copy_and_equals_the_whole(monkeypatch):
    d = DESCS[0]
    blk = mg.native_to_marlin(d, _experts(d, n=5, seed=42), torch.bfloat16)
    full = mgb.marlin_to_rows(d, blk)
    monkeypatch.setenv("FLLIPER_FORMHP_GRPCONV_CHUNK_MB", "0.5")
    monkeypatch.setattr(torch, "cat", lambda *a, **k: (_ for _ in ()).throw(AssertionError("torch.cat doubles the output")))
    part = mgb.marlin_to_rows(d, blk, list(range(5)))
    assert part[0].shape == full[0].shape and torch.equal(full[0], part[0]) and torch.equal(full[1], part[1])
