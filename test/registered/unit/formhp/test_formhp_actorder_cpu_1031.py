# SPDX-License-Identifier: Apache-2.0
"""formhp-actorder-1031: GPTQ act_order (desc_act, g_idx) on Form B's CPU stage, and the group formats' card-side mover converters.

R2 of the conformance gate (test_formhp_conformance_1031.py): the CPU stage refused act_order. Now the grouped-blk rows carry the
matrix's g_idx (one int16 per block, entry e in block e % nb of row e // nb) and each row's scales / zeros in GROUP order; the
CPU kernel takes the group of value c from g_idx[c] -- the checkpoint's columns are not re-sorted, the weights are the record's
w32 bit for bit (scalar and AVX2 builds), records -> rows -> records is the identity.
R7: ``_GroupedOps.device_rows_to_marlin`` / ``device_marlin_to_rows`` (ExpertFormat.device_mover) give the bytes of the
per-expert reference converters (records_from_cpu_rows + native_to_marlin / marlin_to_projections + cpu_rows).
Plain pytest, CPU only, never -n.
"""

from __future__ import annotations

import os

import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.expfmt.descriptor import FormatDescriptor  # noqa: E402
from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc  # noqa: E402
from flliper.srt.expfmt.loaders import grouped_common as gcm  # noqa: E402

AO = [
    FormatDescriptor("int-sym", 4, 128, "float16", "gptq", act_order=True),
    FormatDescriptor("int-sym", 3, 32, "bfloat16", "gptq", act_order=True),
    FormatDescriptor("int-zp", 4, 64, "float16", "gptq", zp_dtype="int4", act_order=True),
    FormatDescriptor("int-sym", 8, 128, "float32", "gptq", act_order=True),
    FormatDescriptor("int-sym", 6, 16, "float16", "gptq", act_order=True),
]
IDS = [d.key for d in AO]


@pytest.fixture(autouse=True)
def _grouped_blk_way(monkeypatch):
    """formhp-awqway-1031: this file pins the group formats' grouped-blk way (the format's own device converters over grouped-blk rows)
    -- since the NVFP4 way is the default for the 4-bit integer descriptors, that way is FLLIPER_FORMHP_GROUPED_NVFP4WAY=0 (Notaus)."""
    monkeypatch.setenv("FLLIPER_FORMHP_GROUPED_NVFP4WAY", "0")


@pytest.mark.parametrize("d", AO, ids=IDS)
def test_act_order_rows_roundtrip_and_kernel_is_the_record(d):
    g = torch.Generator().manual_seed(7)
    p = gc.synthetic_record(d, 256, 512, g)
    assert p.g_idx is not None and not torch.equal(p.g_idx, torch.arange(512, dtype=torch.int32) // max(1, d.group_size))
    assert gc.cpu_refusal(d) is None
    q = gc.projection_from_blocks(d, gc.blocks_from_projection(d, p))
    assert torch.equal(q.codes, p.codes) and torch.equal(q.g_idx, p.g_idx)
    assert torch.equal(q.scales.view(torch.uint8), p.scales.view(torch.uint8))
    assert (p.zeros is None and q.zeros is None) or torch.equal(q.zeros, p.zeros)
    ref = gcm.dequant_f64(d, p).float()   # w32 = fp32(fp32(code - zp(g_idx[c])) * fp32(scale(g_idx[c]))), exact for these widths
    for scalar in (True, False):
        assert torch.equal(gc.dequant_rows(d, p, scalar=scalar).view(torch.int32), ref.view(torch.int32)), scalar
    x = torch.randn(3, 512, generator=g)
    assert torch.equal(gc.matvec(d, p, x, scalar=True), gc.matvec(d, p, x, scalar=False))
    ok, msg = gc.selftest(d)
    assert ok, msg


def test_act_order_needs_64_rows_to_carry_g_idx():
    d = AO[0]
    p = gc.synthetic_record(d, 32, 512, torch.Generator().manual_seed(1))
    with pytest.raises(Exception, match="64 rows"):
        gc.blocks_from_projection(d, p)


CONV = AO[:1] + [
    FormatDescriptor("int-zp", 4, 32, "bfloat16", "ct-pack-quantized", zp_dtype="int4"),
    FormatDescriptor("int-sym", 8, -1, "bfloat16", "ct-int-quantized"),
    FormatDescriptor("int-sym", 4, 128, "bfloat16", "gptq", act_order=True),
]


@pytest.mark.parametrize("d", CONV, ids=[d.key for d in CONV])
def test_grouped_device_converters_equal_the_reference(d):
    from flliper.srt.expfmt import entry as EN
    from flliper.srt.expfmt.formats import grouped as G
    from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg

    if mg.marlin_refusal(d) is not None:
        pytest.skip(f"no Marlin instance: {mg.marlin_refusal(d)}")
    fmt = G.make_entry(d)
    prev = EN.current()
    EN.set_current(fmt)
    try:
        # the mover's card path hands on w13/w2/s13/s2 only: zero points / act_order keep the reference converters
        assert fmt.device_mover  # formhp-generic-1031: every grouped descriptor (int-zp, act_order too) takes the card converters
        g = torch.Generator().manual_seed(11)
        H, I, n = 512, 256, 3
        experts = [(gc.synthetic_record(d, I, H, g), gc.synthetic_record(d, I, H, g), gc.synthetic_record(d, H, I, g))
                   for _ in range(n)]
        if d.act_order:   # one fused w13: gate and up share g_idx (GPTQ's desc_act order is per input, i.e. per H)
            experts = [(a, gcm.make_projection(d, b.codes, b.scales, zeros=b.zeros, g_idx=a.g_idx), c) for a, b, c in experts]
        rows = [gc.cpu_rows(d, *e) for e in experts]
        gu, dn = torch.stack([r.gu for r in rows]), torch.stack([r.down for r in rows])
        blk = G._GroupedOps.device_rows_to_marlin(gu, dn, torch.bfloat16)
        ref = mg.native_to_marlin(d, [gc.records_from_cpu_rows(r, d) for r in rows], torch.bfloat16)
        for f in ref.fields():
            a, b = getattr(blk, f), getattr(ref, f)
            assert a.dtype == b.dtype and a.shape == b.shape, f
            assert torch.equal(a.reshape(-1).clone().view(torch.uint8), b.reshape(-1).clone().view(torch.uint8)), f
        if mg.scale_rounding(d) or (d.number == "fp8-e4m3" and d.scale_dtype != "bfloat16"):
            return   # the arena rounded the scales: no exact way back (refused by name, the arena_reads_back stage)
        gu2, dn2 = G._GroupedOps.device_marlin_to_rows(blk)
        for b in range(n):
            r = gc.cpu_rows(d, *mg.marlin_to_projections(d, ref, b))
            assert torch.equal(gu2[b], r.gu) and torch.equal(dn2[b], r.down), b
            assert torch.equal(gu2[b], rows[b].gu) and torch.equal(dn2[b], rows[b].down), b
    finally:
        EN.set_current(prev)
