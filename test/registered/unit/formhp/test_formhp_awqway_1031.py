# SPDX-License-Identifier: Apache-2.0
"""formhp-awqway-1031 (part 1: CPU): the 4-bit integer group formats (AWQ / GPTQ int4) on the NVFP4 way -- q4w16 rows and the W4A16 driver.

Pinned here (CPU only, no card):
* the q4w16 block has the grouped-blk block's size for every descriptor it carries (plan / store / ring bytes unchanged);
* record -> q4w16 rows -> record is the identity (codes, scales, zeros bit for bit), the codes sit in the NVFP4 ggml nibble order;
* the W4A16 driver of formhp_nvfp4_avx2.cpp on q4w16 rows (DecQ4, format word bit 25) equals the grouped-blk kernel
  (formhp_grouped_blk.h) on the same record BIT FOR BIT, for every token count (token groups), and the boot self-test says so;
* the format word: row bytes = n / 64 x B, an invalid word is refused;
* the row form is switched by FLLIPER_FORMHP_GROUPED_NVFP4WAY and only once every stage reads it (Q4WAY_STAGES_READY): rows, row
  object word and store tag follow; switch off = grouped-blk as before.
One file, plain pytest, never -n.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.expfmt.descriptor import FormatDescriptor  # noqa: E402
from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

AWQ = FormatDescriptor("int-zp", 4, 32, "bfloat16", "ct-pack-quantized", zp_dtype="int4")   # the NF AWQ checkpoint's descriptor
DESCS = [
    AWQ,
    FormatDescriptor("int-zp", 4, 32, "float16", "awq", zp_dtype="int4"),
    FormatDescriptor("int-zp", 4, 64, "float16", "gptq", zp_dtype="int4"),
    FormatDescriptor("int-zp", 4, 128, "bfloat16", "ct-pack-quantized", zp_dtype="int4"),
    FormatDescriptor("int-zp", 4, -1, "float16", "gptq", zp_dtype="int4"),
    FormatDescriptor("int-sym", 4, 32, "float16", "gptq"),
    FormatDescriptor("int-sym", 4, 128, "bfloat16", "ct-pack-quantized"),
    FormatDescriptor("int-sym", 4, 64, "float32", "gptq"),
]
IDS = [d.key for d in DESCS]


def _rec(d, rows, cols, seed):
    return gc.synthetic_record(d, rows, cols, torch.Generator().manual_seed(seed))


def _blk_rows(d, p):
    return gc._grouped_blk_rows(d, p)


@pytest.mark.parametrize("d", DESCS, ids=IDS)
def test_q4w16_block_bytes_equal_grouped_blk(d):
    assert gc.q4_ok(d)
    assert gc.q4_geom(d)[4] == gc.geom(d)[4]
    p = _rec(d, 8, 256, 1)
    assert tuple(gc.q4_blocks_from_projection(d, p).shape) == tuple(_blk_rows(d, p).shape)


@pytest.mark.parametrize("d", DESCS, ids=IDS)
def test_q4w16_rows_are_an_exact_relay_of_the_record(d):
    p = _rec(d, 16, 512, 2)
    b = gc.q4_blocks_from_projection(d, p)
    back = gc.q4_projection_from_blocks(d, b)
    assert torch.equal(back.codes, p.codes)
    assert torch.equal(back.scales.view(torch.uint8), p.scales.contiguous().view(torch.uint8))
    if d.number == "int-zp":
        assert torch.equal(back.zeros.to(torch.uint8), p.zeros.to(torch.uint8))
    else:
        assert back.zeros is None


def test_q4w16_code_bytes_are_the_nvfp4_ggml_nibble_order():
    d = AWQ
    p = _rec(d, 4, 128, 3)
    h = gc.q4_geom(d)[0]
    b = gc.q4_blocks_from_projection(d, p)
    vals = torch.stack((p.codes & 0xF, p.codes >> 4), -1).reshape(4, 128)
    qs = b[..., h:h + 32]
    for blk in range(2):
        for m in range(4):
            for i in range(8):
                byte = qs[:, blk, 8 * m + i]
                assert torch.equal(byte & 0xF, vals[:, 64 * blk + 16 * m + i])
                assert torch.equal(byte >> 4, vals[:, 64 * blk + 16 * m + 8 + i])
    # header: the two groups' bf16 scales as shipped, then the two zero points
    s = p.scales.view(torch.uint8).reshape(4, 4, 2)
    assert torch.equal(b[:, 0, 0:2], s[:, 0]) and torch.equal(b[:, 0, 2:4], s[:, 1]) and torch.equal(b[:, 1, 0:2], s[:, 2])
    assert torch.equal(b[:, 0, 4], p.zeros[:, 0].to(torch.uint8)) and torch.equal(b[:, 0, 5], p.zeros[:, 1].to(torch.uint8))


def _expert(d, seed, n_embd=512, n_ff=256):
    g = torch.Generator().manual_seed(seed)
    return [gc.synthetic_record(d, r, c, g) for r, c in ((n_ff, n_embd), (n_ff, n_embd), (n_embd, n_ff))]


@pytest.mark.parametrize("d", DESCS, ids=IDS)
def test_w16_driver_on_q4w16_equals_the_grouped_blk_kernel_bit_for_bit(d):
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k

    recs = _expert(d, 11)
    q4 = gc.q4_cpu_rows(d, *recs)
    gb, ub, db = (_blk_rows(d, p) for p in recs)
    ref_rows = gc.GroupedCpuRows(torch.cat([gb, ub], 0).contiguous(), db, 512, 256)
    x = torch.randn(7, 512, generator=torch.Generator().manual_seed(12))
    x[:, 3] *= 30.0
    x = x.to(torch.bfloat16).float()
    ref = gc.expert_forward(ref_rows, x, d)
    assert k.fmt_is_q4(q4.fmt_word)
    for nt in (1, 2, 3, 4, 5, 7):
        got = k.expert_forward_q4(q4, x[:nt])
        assert torch.equal(got.view(torch.int32), ref[:nt].view(torch.int32)), f"nt={nt}"
    # the single-expert entry routes q4w16 rows by their word
    assert torch.equal(k.expert_forward_single(q4, x[:2]).view(torch.int32), ref[:2].view(torch.int32))


@pytest.mark.parametrize("d", [AWQ, DESCS[5]], ids=[AWQ.key, DESCS[5].key])
def test_q4_selftest_passes(d):
    ok, why = gc.q4_selftest(d)
    assert ok, why


def test_format_word_row_bytes_and_refusal():
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k

    L = k.lib()
    for d in DESCS:
        w = gc.q4_fmt_word(d)
        assert L.formhp_fmt_row_bytes(w, 640) == 10 * gc.q4_geom(d)[4]
        assert L.formhp_fmt_row_bytes(w, 100) == 0
    bad = gc.q4_fmt_word(AWQ) ^ 4   # block bytes no longer the decoder's
    assert L.formhp_fmt_row_bytes(bad, 640) == 0
    x = torch.zeros(1, 512)
    ff = torch.zeros(1, 256)
    assert L.formhp_gu_rows_f32_q4(bad, 0, 0, 0, 512, 1.0, 1.0, x.data_ptr(), 512, 1, ff.data_ptr(), 256, 0, 0, 0) == -1
    assert L.formhp_fmt_row_bytes(0, 640) == 10 * 36   # the 36-byte blocks of before


def test_row_form_switch_and_stage_gate(monkeypatch):
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt.expfmt.formats import grouped as G

    p = _rec(AWQ, 8, 256, 5)
    monkeypatch.delenv(gc.NVFP4WAY_ENV, raising=False)
    assert gc.Q4WAY_STAGES_READY   # every reader of the rows is wired (part 2)
    ent = G.make_entry(AWQ)
    assert ent.gpu_layout_kernels and ent.store_layout.startswith("formhp-cpu-q4w16/")
    assert not gc.q4way_active(AWQ)   # not the boot's format yet: a tool / test of the grouped-blk kernel keeps grouped-blk
    assert torch.equal(gc.blocks_from_projection(AWQ, p), _blk_rows(AWQ, p))
    ef.set_current(ent)
    try:
        monkeypatch.setattr(gc, "Q4WAY_STAGES_READY", False)
        assert not gc.q4way_active(AWQ) and gc.row_fmt_word(AWQ) == gc.FMT_WORD
        assert gc.store_layout(AWQ).startswith("formhp-cpu-grouped-blk/")
        monkeypatch.setattr(gc, "Q4WAY_STAGES_READY", True)
        assert gc.q4way_active(AWQ)
        assert torch.equal(gc.blocks_from_projection(AWQ, p), gc.q4_blocks_from_projection(AWQ, p))
        back = gc.projection_from_blocks(AWQ, gc.blocks_from_projection(AWQ, p))
        assert torch.equal(back.codes, p.codes)
        assert gc.store_layout(AWQ).startswith("formhp-cpu-q4w16/")
        recs = _expert(AWQ, 6)
        assert gc.cpu_rows(AWQ, *recs).fmt_word == gc.q4_fmt_word(AWQ)
        assert gc.cpu_rows(AWQ, *recs).with_buffers(torch.zeros(512 * 8 * 40, dtype=torch.uint8),
                                                    torch.zeros(512 * 4 * 40, dtype=torch.uint8)).fmt_word == gc.q4_fmt_word(AWQ)
        monkeypatch.setenv(gc.NVFP4WAY_ENV, "0")
        assert not gc.q4way_active(AWQ)
        assert torch.equal(gc.blocks_from_projection(AWQ, p), _blk_rows(AWQ, p))
        assert gc.store_layout(AWQ).startswith("formhp-cpu-grouped-blk/")
        assert not G.make_entry(AWQ).gpu_layout_kernels
    finally:
        ef.set_current(None)
    act = FormatDescriptor("int-zp", 4, 64, "float16", "gptq", zp_dtype="int4", act_order=True)
    assert not gc.q4way_wanted(act) and gc.row_fmt_word(act) == gc.FMT_WORD   # act_order stays outside (decision pending)


def test_awq_boot_cpu_tier_runs_the_w4a16_driver_on_q4w16_rows(monkeypatch):
    """The CPU tier of an AWQ boot on the NVFP4 way: kernel W4A16 (not the external grouped-blk kernel) after the q4 self-test, the
    precision label of NVFP4 ("w4a16"), the pool (place / copy_rows / run, its self-test) bit-equal to the single-thread driver."""
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt import formhp_precision as fp
    from flliper.srt.expfmt.formats import grouped as G
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
    from flliper.srt.layers.moe.formhp_cpu_tier import CpuTier, arith_selftest

    monkeypatch.delenv(gc.NVFP4WAY_ENV, raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_CPU_ARITH", raising=False)
    ent = G.make_entry(AWQ)
    ef.set_current(ent)
    k._reset_tier_kernel_for_tests()
    try:
        assert ent.stage_kernel("cpu").name == "avx2-w4a16-q4w16" and ent.stage_kernel("cold", 120).name == "triton-q4w16-to-marlin"
        assert k.tier_kernel() == k.KERNEL_W4A16 and "q4w16 selftest=PASSED" in k.tier_kernel_why()
        assert k.kernel_for_format() == k.KERNEL_W4A16
        assert fp.cpu_part() == "w4a16"
        e = gc.cpu_rows(AWQ, *_expert(AWQ, 41, n_embd=512, n_ff=256))
        assert e.fmt_word == gc.q4_fmt_word(AWQ)
        x = (torch.randn(5, 512, generator=torch.Generator().manual_seed(42)) * 0.5).to(torch.bfloat16).float()
        one = k.expert_forward_q4(e, x)
        tier = CpuTier(threads_per_ccd=2, knobs={"kernel": k.KERNEL_W4A16})
        try:
            ok, why = arith_selftest(tier, tokens=(1, 3))
            assert ok, why
            placed = tier.place([e, e])
            for p in placed:
                assert k.fmt_word(p) == gc.q4_fmt_word(AWQ) and torch.equal(p.gu, e.gu) and torch.equal(p.down, e.down)
            dst = gc.GroupedCpuRows(torch.zeros_like(e.gu), torch.zeros_like(e.down), e.n_embd, e.n_ff, fmt=e.fmt)
            tier.copy_rows([(dst, e)])
            assert torch.equal(dst.gu, e.gu) and torch.equal(dst.down, e.down)
            got = tier.run([(placed[0], x), (placed[1], x[:2])])
            assert torch.equal(got[0].view(torch.int32), one.view(torch.int32))
            assert torch.equal(got[1].view(torch.int32), one[:2].view(torch.int32))
            v = k.row_view(0, e.gu.reshape(e.gu.shape[0], -1), e.down.reshape(e.down.shape[0], -1), 1.0, 1.0, 1.0)
            assert isinstance(v, gc.GroupedCpuRows) and v.fmt_word == gc.q4_fmt_word(AWQ)
        finally:
            tier.close()
    finally:
        ef.set_current(None)
        k._reset_tier_kernel_for_tests()
