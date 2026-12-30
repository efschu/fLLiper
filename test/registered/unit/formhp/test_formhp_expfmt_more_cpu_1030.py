# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-more-1030: the ONE parametric CPU kernel (layers/moe/csrc/formhp_grouped_blk.h, standalone build
formhp_grouped_cpu.cpp) on grouped-blk rows of every group descriptor.

(a) the kernel's fp32 weights == grouped_common.dequant_f32 BIT FOR BIT (int-sym / int-zp 2..8 bit, fp4 e2m1 + e8m0 / e4m3+global,
    fp8 e4m3; groups 8 / 32 / 64 / 128 / channel; fp16 / bf16 / fp32 / e8m0 / e4m3 scales; block rows), AVX2 and scalar builds;
    act_order runs the same check since formhp-actorder-1031 (g_idx rows); only a second scale is refused by name on the CPU stage;
(b) projections and whole experts against the float64 oracle (rel. L2 <= 1e-5);
(c) bit-identical results for any thread split / token grouping, and AVX2 == scalar build;
(d) cpu_rows <-> records exact; the stage refuses what it cannot compute (group % 8, Notaus) by name.

CPU only, one file, plain pytest, never -n.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import expfmt_more_synth as S  # noqa: E402
from flliper.srt.expfmt.descriptor import FormatDescriptor, FormatStageRefused  # noqa: E402
from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc  # noqa: E402
from flliper.srt.expfmt.loaders import grouped_common as gcm  # noqa: E402

AVX2 = gc._has_avx2()


def record(d: FormatDescriptor, rows: int, cols: int, seed: int, factor: float = 1.0):
    """A random record of descriptor d (codes / scales / zeros / g_idx drawn directly in the record layout)."""
    g = S.gen(seed)
    b = int(d.bits)
    gs = cols if d.group_size < 0 else int(d.group_size)
    if d.number == "fp8-e4m3":
        q = S.fp8_bytes((rows, cols), g)
    else:
        q = torch.randint(0, 1 << b, (rows, cols), generator=g).to(torch.uint8)
    sr = gcm.scale_rows(d, rows)
    if d.scale_dtype == "float8_e8m0fnu":
        s = torch.randint(110, 135, (sr, cols // gs), generator=g).to(torch.uint8).view(torch.float8_e8m0fnu)
    elif d.scale_dtype == "float8_e4m3fn":
        s = (torch.rand((sr, cols // gs), generator=g) * 0.5 + 0.01).to(torch.float8_e4m3fn)
    else:
        s = S.rand_scales((sr, cols // gs), getattr(torch, d.scale_dtype), g)
    z = torch.randint(0, 1 << b, (rows, cols // gs), generator=g).to(torch.uint8) if d.number == "int-zp" else None
    gi = S.random_g_idx(cols, gs, g) if d.act_order else None
    return gcm.make_projection(d, gcm.pack_bitstream(q, b), s, zeros=z, g_idx=gi, factor=factor)


DESCS = [
    FormatDescriptor("int-zp", 4, 32, "bfloat16", "ct-pack-quantized", zp_dtype="int4"),          # cyankiwi AWQ class
    FormatDescriptor("int-zp", 4, 128, "float16", "awq", zp_dtype="int4"),
    FormatDescriptor("int-sym", 4, 128, "float16", "gptq", act_order=True),
    FormatDescriptor("int-sym", 8, -1, "bfloat16", "ct-pack-quantized"),
    FormatDescriptor("int-sym", 8, 32, "float32", "ct-int-quantized"),
    FormatDescriptor("int-zp", 8, 64, "bfloat16", "ct-pack-quantized", zp_dtype="int8"),
    FormatDescriptor("int-sym", 2, 32, "float16", "gptq"),
    FormatDescriptor("int-sym", 3, 32, "bfloat16", "ct-int-quantized"),
    FormatDescriptor("int-zp", 5, 64, "bfloat16", "ct-int-quantized", zp_dtype="int8"),
    FormatDescriptor("int-sym", 6, 8, "float16", "ct-int-quantized"),
    FormatDescriptor("int-sym", 7, 128, "bfloat16", "ct-int-quantized", act_order=True),
    FormatDescriptor("fp8-e4m3", 8, -1, "float32", "ct-float-quantized"),
    FormatDescriptor("fp8-e4m3", 8, 128, "float32", "fp8-block", block_rows=128),
    FormatDescriptor("fp8-e4m3", 8, 128, "bfloat16", "ct-float-quantized"),
    FormatDescriptor("fp4-e2m1", 4, 32, "float8_e8m0fnu", "ct-pack-quantized"),
    FormatDescriptor("fp4-e2m1", 4, 16, "float8_e4m3fn", "ct-pack-quantized", second_scale="global", second_scale_dtype="float32"),
]
IDS = [d.key for d in DESCS]


@pytest.mark.parametrize("d", DESCS, ids=IDS)
@pytest.mark.parametrize("scalar", [False, True])
def test_dequant_bit_exact(d, scalar):
    if not scalar and not AVX2:
        pytest.skip("host without AVX2")
    p = record(d, 200, 256, hash(d.key) % 1000)
    if d.second_scale != "none":
        # formhp-genrest-1031: act_order is no refusal any more (formhp-actorder-1031: the rows carry the matrix's g_idx, the CPU kernel
        # takes the group of value c from g_idx[c]; test_formhp_actorder_cpu_1031) -- it runs the same bit-exact check below
        word = "second scale"
        assert word in (gc.cpu_refusal(d) or "")
        with pytest.raises(FormatStageRefused, match=word):
            gc.dequant_rows(d, p, scalar=scalar)
        return
    assert gc.cpu_refusal(d) is None
    got = gc.dequant_rows(d, p, scalar=scalar)
    want = gcm.dequant_f32(d, p)
    assert torch.equal(got.view(torch.int32), want.view(torch.int32)), f"max |diff| {(got - want).abs().max()}"


@pytest.mark.parametrize("d", DESCS, ids=IDS)
def test_matvec_vs_oracle(d):
    fac = 0.75 if d.second_scale == "global" else 1.0
    p = record(d, 96, 256, 5 + hash(d.key) % 97, factor=fac)
    if d.second_scale != "none":
        pytest.skip("refused on the CPU stage (test_dequant_bit_exact pins the refusal)")
    x = torch.randn(5, 256, generator=S.gen(1)).to(torch.bfloat16)
    y = gc.matvec(d, p, x)
    ref = gcm.matvec_f64(d, p, x)
    rel = float((y.double() - ref).norm() / ref.norm())
    assert rel <= 1e-5, rel


def _expert(d, h=256, i=128, seed=0):
    return record(d, i, h, seed), record(d, i, h, seed + 1), record(d, h, i, seed + 2)


def _expert_oracle(d, gate, up, down, x):
    xd = x.to(torch.float64)
    gv = gcm.matvec_f64(d, gate, xd)
    uv = gcm.matvec_f64(d, up, xd)
    ff = gv / (1 + torch.exp(-gv)) * uv
    return gcm.matvec_f64(d, down, ff)


@pytest.mark.parametrize("d", [DESCS[0], DESCS[1], DESCS[3], DESCS[7], DESCS[12], DESCS[14]], ids=lambda d: d.key)
def test_expert_forward_oracle_and_determinism(d):
    gate, up, down = _expert(d, seed=17)
    e = gc.cpu_rows(d, gate, up, down)
    x = torch.randn(7, 256, generator=S.gen(2)).to(torch.bfloat16)
    out = gc.expert_forward(e, x, d, nthreads=1)
    ref = _expert_oracle(d, gate, up, down, x)
    rel = float((out.double() - ref).norm() / ref.norm())
    assert rel <= 1e-5, rel
    for nt in (2, 5, 16):                                  # any thread split: identical bits
        assert torch.equal(gc.expert_forward(e, x, d, nthreads=nt).view(torch.int32), out.view(torch.int32))
    single = torch.cat([gc.expert_forward(e, x[t:t + 1], d) for t in range(x.shape[0])])   # token grouping: identical bits
    assert torch.equal(single.view(torch.int32), out.view(torch.int32))
    if AVX2:                                               # the scalar build: identical bits
        assert torch.equal(gc.expert_forward(e, x, d, scalar=True).view(torch.int32), out.view(torch.int32))


@pytest.mark.parametrize("d", [DESCS[0], DESCS[1], DESCS[3], DESCS[9], DESCS[12], DESCS[13], DESCS[14]], ids=lambda d: d.key)
def test_cpu_rows_roundtrip_exact(d):
    gate, up, down = _expert(d, seed=3)
    rows = gc.cpu_rows(d, gate, up, down)
    assert int(rows.gu.shape[2]) == gc.geom(d)[4] and rows.n_embd == 256 and rows.n_ff == 128
    back = gc.records_from_cpu_rows(rows, d)
    for a, b in zip((gate, up, down), back):
        assert torch.equal(a.codes, b.codes)
        assert torch.equal(a.scales.view(torch.uint8) if a.scales.element_size() == 1 else a.scales,
                           b.scales.view(torch.uint8) if b.scales.element_size() == 1 else b.scales)
        assert (a.zeros is None) == (b.zeros is None) and (a.zeros is None or torch.equal(a.zeros, b.zeros))
        assert (a.g_idx is None) == (b.g_idx is None) and (a.g_idx is None or torch.equal(a.g_idx, b.g_idx))


def test_bytes_and_layout():
    d = DESCS[0]
    gate, up, down = _expert(d, seed=9)
    e = gc.cpu_rows(d, gate, up, down)
    assert e.nbytes() == gc.cpu_layer_bytes(d, 256, 128)
    assert gc.store_layout(d) == f"formhp-cpu-grouped-blk/{d.key}/1"
    assert gc.geom(d) == (32, 2, 2, 2, 40)          # cyankiwi class: 32 code bytes + 2 bf16 scales + 2 zero points = 38 -> 40


def test_refusals(monkeypatch):
    d = FormatDescriptor("int-sym", 4, 4, "bfloat16", "ct-int-quantized")
    assert "group 4" in (gc.cpu_refusal(d) or "")
    assert "group 48" in (gc.cpu_refusal(FormatDescriptor("int-sym", 4, 48, "bfloat16", "ct-int-quantized")) or "")
    monkeypatch.setenv("FLLIPER_FORMHP_GROUPED_CPU", "0")
    with pytest.raises(FormatStageRefused, match="Notaus"):
        gc.cpu_rows(DESCS[0], *_expert(DESCS[0], seed=1))
