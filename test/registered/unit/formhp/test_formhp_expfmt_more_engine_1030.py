# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-more-1030: the group formats in the CPU TIER ENGINE through the ONE external-row-kernel mechanism of
formhp_nvfp4_avx2.cpp (KERNEL_EXT, format word per row, row bytes from the kernel -- the GGUF entry's), and the cold-ring converter on
grouped-blk rows.

(a) NVFP4 boots unchanged: row block 36, the W4A16 self-test passes, CPU_KERNEL_OF_WORD keeps nvfp4 -> kernel 2;
(b) a grouped boot (cyankiwi class int-zp 4 bit g32 bf16, and int8 channel, FP8 block, MXFP4): tier_kernel() == KERNEL_EXT with the
    grouped self-test PASSED and the row functions registered; rows carry FMT_WORD; a CpuTier pool run (arith_selftest, 2 threads)
    == the standalone build bit for bit; CpuTier.place / copy_rows move grouped-blk rows byte-exact (sizes from the kernel's
    row_bytes, not 36) and keep the row object's format; row_view wraps placed bytes into the boot format's rows;
(c) cold_convert(w13 rows, w2 rows) == native_to_marlin(records) (CPU reference layout here; the card path in the marlin test).

CPU only (nice, <= 2 tier threads), one file, plain pytest, never -n.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import expfmt as E  # noqa: E402
from flliper.srt.expfmt import entry as EN  # noqa: E402
from flliper.srt.expfmt.descriptor import FormatDescriptor  # noqa: E402
from flliper.srt.expfmt.formats import grouped as G  # noqa: E402
from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc  # noqa: E402
from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg  # noqa: E402
from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k  # noqa: E402

pytestmark = pytest.mark.skipif(not k.cpu_has_avx2(), reason="the tier engine needs AVX2")

DESCS = [FormatDescriptor("int-zp", 4, 32, "bfloat16", "ct-pack-quantized", zp_dtype="int4"),
         FormatDescriptor("int-sym", 8, -1, "bfloat16", "ct-pack-quantized"),
         FormatDescriptor("fp8-e4m3", 8, 128, "float32", "fp8-block", block_rows=128),
         FormatDescriptor("fp4-e2m1", 4, 32, "float8_e8m0fnu", "ct-pack-quantized")]


@pytest.fixture(autouse=True)
def _grouped_blk_way(monkeypatch):
    """formhp-awqway-1031: this file pins the grouped-blk engine / entry (the 4-bit integer descriptors take the NVFP4 way by
    default -- test_formhp_awqway_1031 / _gpu_1031 pin that one); FLLIPER_FORMHP_GROUPED_NVFP4WAY=0 = the grouped-blk way."""
    monkeypatch.setenv("FLLIPER_FORMHP_GROUPED_NVFP4WAY", "0")


@pytest.fixture
def boot():
    old = EN._CURRENT

    def use(d):
        E.set_current(G.GROUPED.ops.entry_for(d) if d is not None else None)
        k._reset_tier_kernel_for_tests()

    yield use
    E.set_current(old)
    k._reset_tier_kernel_for_tests()


def test_nvfp4_unchanged(boot):
    boot(None)
    assert k.CPU_KERNEL_OF_WORD[E.current().cpu_kernel_name] == k.KERNEL_W4A16
    assert E.current().cpu_row_geometry(2560, 640) == (2560, 640, 64, 36, "w4a16")
    ok, why = k.w4a16_selftest()
    assert ok, why
    e = k.row_view(0, torch.zeros(4, 2, 36, dtype=torch.uint8), torch.zeros(128, 1, 36, dtype=torch.uint8), 1.0, 1.0, 1.0)
    assert type(e) is k.ExpertGGML and k.fmt_word(e) == 0


@pytest.mark.parametrize("d", DESCS, ids=lambda d: d.key)
def test_grouped_engine(boot, d):
    boot(d)
    blk = gc.geom(d)[4]
    assert E.current().cpu_row_geometry(2560, 640) == (2560, 640, 64, blk, "grouped")
    assert k.tier_kernel() == k.KERNEL_EXT, k.tier_kernel_why()
    assert "PASSED" in k.tier_kernel_why()
    g = torch.Generator().manual_seed(3)
    recs = [gc.synthetic_record(d, r, c, g) for r, c in ((256, 512), (256, 512), (512, 256))]
    e = gc.cpu_rows(d, *recs)
    assert k.fmt_word(e) == gc.FMT_WORD and int(gc.lib().fhg_ext_row_bytes(gc.FHG_TYPE, 512)) == 8 * blk
    x = (torch.randn(6, 512, generator=g) * 0.5).to(torch.bfloat16).float()
    one = gc.expert_forward(e, x, d)

    from flliper.srt.layers.moe.formhp_cpu_tier import CpuTier, arith_selftest

    tier = CpuTier(threads_per_ccd=2, knobs={"kernel": k.KERNEL_EXT})
    try:
        ok, why = arith_selftest(tier, tokens=(1, 3))
        assert ok, why
        placed = tier.place([e, e])
        for p in placed:
            assert k.fmt_word(p) == gc.FMT_WORD and torch.equal(p.gu, e.gu) and torch.equal(p.down, e.down)
        dst = gc.GroupedCpuRows(torch.zeros_like(e.gu), torch.zeros_like(e.down), e.n_embd, e.n_ff)
        tier.copy_rows([(dst, e)])
        assert torch.equal(dst.gu, e.gu) and torch.equal(dst.down, e.down)
        got = tier.run([(placed[0], x)])[0]
        assert torch.equal(got.view(torch.int32), one.view(torch.int32))
        v = k.row_view(0, e.gu.reshape(e.gu.shape[0], -1), e.down.reshape(e.down.shape[0], -1), 1.0, 1.0, 1.0)
        assert isinstance(v, gc.GroupedCpuRows) and tuple(v.gu.shape) == tuple(e.gu.shape)
    finally:
        tier.close()


@pytest.mark.parametrize("d", [DESCS[0], DESCS[3]], ids=lambda d: d.key)
def test_cold_convert_on_rows(boot, d):
    boot(d)
    g = torch.Generator().manual_seed(4)
    rows, recs = [], []
    for _ in range(2):
        r = [gc.synthetic_record(d, a, b, g) for a, b in ((128, 256), (128, 256), (256, 128))]
        rows.append(gc.cpu_rows(d, *r))
        recs.append(tuple(r))
    conv = E.current().cold_convert()
    conv = getattr(conv, "__wrapped__", conv)
    blk = conv(torch.stack([e.gu for e in rows]), torch.stack([e.down for e in rows]), None, None)
    want = mg.native_to_marlin(d, recs, torch.bfloat16, device="cpu")
    for f in ("w13", "w2", "s13", "s2", "z13", "z2"):
        a, b = getattr(blk, f), getattr(want, f)
        assert (a is None) == (b is None), f
        if a is not None:
            assert torch.equal(a.view(torch.uint8) if a.element_size() == 1 else a, b.view(torch.uint8) if b.element_size() == 1 else b), f
