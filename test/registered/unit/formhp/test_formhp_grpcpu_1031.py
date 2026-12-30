# SPDX-License-Identifier: Apache-2.0
"""formhp-grpcpu-1031: the grouped CPU kernel's row-blocked 4-bit integer driver (formhp_grouped_blk.h ``rows_dot4``, AWQ / GPTQ int4)
computes the SAME BITS as the generic per-row driver (the scalar build compiles the generic path only: identical order, scalar code).

For every 4-bit int-sym / int-zp descriptor the fast path serves (group 32 / 64 / 128 / 256 / channel; fp16 / bf16 / fp32 scales) and
for the generic controls (act_order, 8 bit, fp4): whole experts and single projections, token counts 1..9 (token groups of 4 + tail),
thread splits that cut the rows at odd places (the R-row tails), AVX2 build == scalar build bit for bit, AVX2 build independent of
threads / token grouping; and the weights stay the checkpoint's (dequant bit-exact against grouped_common is test_formhp_expfmt_more_cpu_1030).

CPU only, <= 5 std::threads for a few ms, plain pytest, never -n.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.expfmt.descriptor import FormatDescriptor  # noqa: E402
from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc  # noqa: E402

pytestmark = pytest.mark.skipif(not gc._has_avx2(), reason="host without AVX2: the scalar build is the only build")

FAST = [
    FormatDescriptor("int-zp", 4, 32, "bfloat16", "ct-pack-quantized", zp_dtype="int4"),   # cyankiwi AWQ (2 scales + 2 zp per block)
    FormatDescriptor("int-zp", 4, 32, "float16", "awq", zp_dtype="int4"),
    FormatDescriptor("int-zp", 4, 32, "float32", "ct-int-quantized", zp_dtype="int8"),
    FormatDescriptor("int-zp", 4, 64, "bfloat16", "ct-pack-quantized", zp_dtype="int4"),
    FormatDescriptor("int-zp", 4, 128, "float16", "awq", zp_dtype="int4"),
    FormatDescriptor("int-zp", 4, 256, "float32", "ct-int-quantized", zp_dtype="int8"),
    FormatDescriptor("int-sym", 4, 32, "bfloat16", "ct-int-quantized"),
    FormatDescriptor("int-sym", 4, 32, "float32", "ct-int-quantized"),
    FormatDescriptor("int-sym", 4, 128, "float16", "gptq"),
    FormatDescriptor("int-sym", 4, -1, "bfloat16", "ct-pack-quantized"),
    # nemochonk-1219 (e28): MXFP4 (the Mistral Large 5 experts) on the row-blocked driver -- ggml's doubled e2m1 lookup, the e8m0 scale halved
    FormatDescriptor("fp4-e2m1", 4, 32, "float8_e8m0fnu", "ct-pack-quantized"),
]
CONTROL = [
    FormatDescriptor("int-sym", 4, 128, "float16", "gptq", act_order=True),
    FormatDescriptor("int-zp", 4, 16, "bfloat16", "ct-pack-quantized", zp_dtype="int4"),   # group 16: four scales per block, generic
    FormatDescriptor("int-sym", 8, 32, "float32", "ct-int-quantized"),
    FormatDescriptor("int-zp", 8, 64, "bfloat16", "ct-pack-quantized", zp_dtype="int8"),
    FormatDescriptor("fp4-e2m1", 4, 16, "float8_e8m0fnu", "ct-pack-quantized"),   # fp4 group 16: four scales per block, generic
]


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int32)


def _expert(d, n_embd=768, n_ff=256, seed=0):
    g = torch.Generator().manual_seed(seed)
    recs = [gc.synthetic_record(d, r, c, g) for r, c in ((n_ff, n_embd), (n_ff, n_embd), (n_embd, n_ff))]
    return gc.cpu_rows(d, *recs), recs, g


@pytest.mark.parametrize("d", FAST + CONTROL, ids=lambda d: d.key)
def test_expert_avx2_equals_scalar_any_split(d):
    e, _recs, g = _expert(d, seed=1)
    x = (torch.randn(9, e.n_embd, generator=g) * 0.7).to(torch.bfloat16).float()
    x[:, 5] *= 30.0
    ref = gc.expert_forward(e, x, d, nthreads=1, scalar=True)
    for nthreads in (1, 3, 5):
        got = gc.expert_forward(e, x, d, nthreads=nthreads)
        assert torch.equal(_bits(got), _bits(ref)), f"{d.key}: avx2 x{nthreads} threads != scalar build"
    for t in range(9):   # each token alone (token group of 1) == its row of the 9-token run (groups 4 + 4 + 1)
        one = gc.expert_forward(e, x[t:t + 1], d)
        assert torch.equal(_bits(one), _bits(ref[t:t + 1])), f"{d.key}: token {t} alone differs"
    for lo, hi in ((0, 3), (2, 7), (1, 4)):   # token groups of 3 / 5 / 3 (the NT = 3 driver, R = 2 / 3 row groups)
        part = gc.expert_forward(e, x[lo:hi], d, nthreads=3)
        assert torch.equal(_bits(part), _bits(ref[lo:hi])), f"{d.key}: tokens {lo}:{hi} differ"


@pytest.mark.parametrize("d", FAST, ids=lambda d: d.key)
def test_matvec_odd_row_ranges(d):
    """single projections with row counts that leave 1 / 2 / 3 tail rows after the R-row groups"""
    g = torch.Generator().manual_seed(2)
    recs = [gc.synthetic_record(d, 195, 512, g)]   # 195 rows: tails of 3 / 2 / 1 behind the 4-row groups, odd splits under threads
    x = (torch.randn(4, 512, generator=g) * 0.5).to(torch.bfloat16).float()
    p = recs[0]
    ref = gc.matvec(d, p, x, nthreads=1, scalar=True)
    for nthreads in (1, 2, 3, 5, 7):
        assert torch.equal(_bits(gc.matvec(d, p, x, nthreads=nthreads)), _bits(ref)), (d.key, nthreads)
    for nt in (1, 2, 3, 4):
        assert torch.equal(_bits(gc.matvec(d, p, x[:nt], nthreads=3)), _bits(ref[:nt])), (d.key, nt)


def test_fast_driver_extreme_codes():
    """all-zero / all-max codes and extreme zero points (0 and 15) -- the int8 subtraction q - zp must stay exact"""
    d = FAST[0]
    g = torch.Generator().manual_seed(7)
    from flliper.srt.expfmt.loaders import grouped_common as gcm

    recs = []
    for r, c in ((128, 256), (128, 256), (256, 128)):
        q = torch.randint(0, 16, (r, c), generator=g).to(torch.uint8)
        q[::3] = 0
        q[1::3] = 15
        z = torch.randint(0, 16, (r, c // 32), generator=g).to(torch.uint8)
        z[::2] = 0
        z[1::2] = 15
        s = (torch.rand((r, c // 32), generator=g) * 0.02 + 0.001).to(torch.bfloat16)
        recs.append(gcm.make_projection(d, gcm.pack_bitstream(q, 4), s, zeros=z))
    e = gc.cpu_rows(d, *recs)
    x = (torch.randn(5, 256, generator=g)).to(torch.bfloat16).float()
    assert torch.equal(_bits(gc.expert_forward(e, x, d)), _bits(gc.expert_forward(e, x, d, scalar=True)))


def test_e28_mxfp4_every_code_and_the_edge_exponents_on_the_fast_driver():
    """nemochonk-1219 (e28): MXFP4 on the row-blocked driver (ggml's doubled e2m1 lookup, the e8m0 scale halved) against the scalar build
    (the generic per-row driver, the reference table with -0.0 for code 8): every one of the 16 codes in every row -- code 8 (-0.0) in whole
    groups too --, the e8m0 exponents at the low edge (0 and 1: subnormal halves, 2), a large one (140) and the middle (118..127), activations with negative values
    and exact zeros. The tolerance contract (formhp_tolerance.tol_pair) holds; the test also shows the bits are the scalar build's, signed
    zeros included. MUTANTS (by hand): the e8m0 scale not halved -> every weight x2; one lookup entry off (code 7 -> 6 instead of 12) ->
    wrong values. fast4_ok without the MXFP4 clause passes here (the generic path IS the reference): that one shows in the timing of
    karte/experten/tuer_profil.py."""
    from flliper.srt.expfmt.loaders import grouped_common as gcm
    from flliper.srt.layers.formhp_tolerance import tol_pair

    d = FAST[-1]
    assert d.number == "fp4-e2m1" and d.scale_dtype == "float8_e8m0fnu"
    g = torch.Generator().manual_seed(28)
    recs = []
    for r, c in ((128, 256), (256, 128)):   # up [n_ff, n_embd], down [n_embd, n_ff] of a one-matrix expert
        q = torch.randint(0, 16, (r, c), generator=g).to(torch.uint8)
        q[:, :16] = torch.arange(16, dtype=torch.uint8)   # every code in every row
        q[::4, 32:64] = 8                                  # whole groups of -0.0
        e = torch.randint(118, 128, (r, c // 32), generator=g).to(torch.uint8)
        e[0::7, 0] = 0
        e[1::7, 0] = 1
        e[2::7, 0] = 2
        e[3::7, -1] = 140                                  # a large group scale (2^13) inside the activation clamp's range
        recs.append(gcm.make_projection(d, gcm.pack_bitstream(q, 4), e.view(torch.float8_e8m0fnu)))
    up, down = recs
    ex = gc.cpu_rows(d, None, up, down)
    from flliper.srt.expfmt.registry import ACT_CLAMPED_RELU2, ExpertKind

    kind = ExpertKind(1, ACT_CLAMPED_RELU2, 16.0)
    x = (torch.randn(6, 256, generator=g)).to(torch.bfloat16).float()
    x[:, ::5] = 0.0
    x[1] = -x[1].abs()
    ref = gc.expert_forward(ex, x, d, nthreads=1, scalar=True, kind=kind)
    for nthreads in (1, 3):
        got = gc.expert_forward(ex, x, d, nthreads=nthreads, kind=kind)
        ok, why, worst = tol_pair(ref, got)
        assert ok, f"tolerance: {why} (worst {worst:.3g})"
        assert torch.equal(_bits(got), _bits(ref)), f"MXFP4 fast x{nthreads} threads != scalar build"
    # one projection alone, rows with the edge exponents in the first group (the subnormal halves 2^-128 / 2^-127)
    xm = (torch.randn(3, 256, generator=g)).to(torch.bfloat16).float()
    refm = gc.matvec(d, up, xm, nthreads=1, scalar=True)
    gotm = gc.matvec(d, up, xm, nthreads=2)
    assert tol_pair(refm, gotm)[0] and torch.equal(_bits(gotm), _bits(refm))
