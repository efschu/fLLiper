# SPDX-License-Identifier: Apache-2.0
"""formhp-awqway-1031 (part 2: layout kernels): the q4w16 rows of the 4-bit integer group formats through the NVFP4 layout kernels.

Pinned here (CPU: the Triton interpreter for the bytes; ``triton.compile`` for sm_120 and sm_86 in a subprocess without it):
* q4w16 rows -> Marlin (codes: NVFP4's code pass with the q4w16 block geometry; scales: SCALE_Q4 pass; zeros: the zp pass) equals the
  grouped arena's reference repack (``marlin_grouped.repack_weight`` / ``repack_scales`` / ``repack_zeros`` -- gptq_marlin_repack's
  numpy reference, marlin_permute_scales, marlin_zero_points) byte for byte, for int-zp / int-sym, groups 32 / 64 / 128 / channel,
  bf16 / f16 / f32 scales;
* Marlin -> q4w16 rows is its exact inverse (bf16 scales bit for bit; f16 / f32: the arena's bf16-rounded value in the shipped dtype),
  with an expert subset (ids) and the swap's [up, gate] convention;
* the cold ring converter (q4_gate_up_to_marlin_gpu) == the reference arena block;
* every launch of the q4 kernels (and the code pass with the q4w16 geometry) compiles for sm_120 and sm_86.
One file, plain pytest, never -n.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import textwrap

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.expfmt.descriptor import FormatDescriptor  # noqa: E402
from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc  # noqa: E402
from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg  # noqa: E402
from flliper.srt.layers.quantization import nvfp4_expert_layout_kernels as kx  # noqa: E402
from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=300, suite="base-a-test-cpu")

_PY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "python"))
H, I = 256, 128
AWQ = FormatDescriptor("int-zp", 4, 32, "bfloat16", "ct-pack-quantized", zp_dtype="int4")
DESCS = [
    AWQ,
    FormatDescriptor("int-zp", 4, 32, "float16", "awq", zp_dtype="int4"),
    FormatDescriptor("int-zp", 4, 64, "bfloat16", "gptq", zp_dtype="int4"),
    FormatDescriptor("int-zp", 4, 128, "float16", "gptq", zp_dtype="int4"),
    FormatDescriptor("int-zp", 4, -1, "bfloat16", "gptq", zp_dtype="int4"),
    FormatDescriptor("int-sym", 4, 32, "bfloat16", "gptq"),
    FormatDescriptor("int-sym", 4, 128, "float32", "gptq"),
]
IDS = [d.key for d in DESCS]


def _b(t):
    return t.contiguous().view(torch.uint8).reshape(-1)


def _experts(d, n, seed):
    g = torch.Generator().manual_seed(seed)
    return [tuple(gc.synthetic_record(d, r, c, g) for r, c in ((I, H), (I, H), (H, I))) for _ in range(n)]


def _q4_stack(d, ex, up_first=False):
    """q4w16 rows of the experts: w13 [n, 2I, H/64, B] ([gate, up], or [up, gate]), w2 [n, H, I/64, B]."""
    w13 = torch.stack([torch.cat([gc.q4_blocks_from_projection(d, u if up_first else g),
                                  gc.q4_blocks_from_projection(d, g if up_first else u)], 0) for g, u, _dn in ex])
    w2 = torch.stack([gc.q4_blocks_from_projection(d, dn) for _g, _u, dn in ex])
    return w13.contiguous(), w2.contiguous()


def _reference(d, ex):
    return mg.native_to_marlin(d, ex, torch.bfloat16, torch.device("cpu"))


def _bf16_rounded(d, ex):
    """The experts with their scales rounded to bf16 once and back in the shipped dtype (what the arena holds)."""
    from flliper.srt.expfmt.record import Projection

    out = []
    for trip in ex:
        out.append(tuple(Projection(p.codes, p.scales.to(torch.bfloat16).to(p.scales.dtype), p.factor, p.zeros, p.g_idx) for p in trip))
    return out


@pytest.mark.parametrize("d", DESCS, ids=IDS)
def test_q4w16_rows_to_marlin_equal_the_grouped_arena_repack(d):
    ex = _experts(d, 3, 1)
    geom = kx.q4_geom_of(d)
    w13r, w2r = _q4_stack(d, ex)
    ref = _reference(d, ex)
    w13, s13, z13 = kx.q4_rows_to_marlin(w13r, 2 * I, H, geom)
    w2, s2, z2 = kx.q4_rows_to_marlin(w2r, H, I, geom)
    assert torch.equal(w13, ref.w13) and torch.equal(w2, ref.w2)
    assert torch.equal(s13.view(torch.int16), ref.s13.view(torch.int16)) and torch.equal(s2.view(torch.int16), ref.s2.view(torch.int16))
    if d.number == "int-zp":
        assert torch.equal(z13, ref.z13) and torch.equal(z2, ref.z2)
    else:
        assert z13 is None and z2 is None and ref.z13 is None
    cold = kx.q4_gate_up_to_marlin_gpu(w13r, w2r, geom=geom)
    assert torch.equal(cold.w13, ref.w13) and torch.equal(cold.s2.view(torch.int16), ref.s2.view(torch.int16))
    assert cold.fmt == "grouped" and kx.scale_kind_of(cold) == kx.SCALE_Q4


@pytest.mark.parametrize("d", DESCS, ids=IDS)
def test_marlin_to_q4w16_rows_is_the_exact_inverse(d):
    ex = _experts(d, 4, 2)
    geom = kx.q4_geom_of(d)
    ref = _reference(d, ex)
    want13, want2 = _q4_stack(d, _bf16_rounded(d, ex))
    r13 = kx.marlin_to_q4_rows(ref.w13, ref.s13, ref.z13, 2 * I, H, geom)
    r2 = kx.marlin_to_q4_rows(ref.w2, ref.s2, ref.z2, H, I, geom)
    assert torch.equal(r13, want13) and torch.equal(r2, want2)
    # an expert subset and the swap's convention ([up, gate] rows <-> [gate, up] Marlin) through convert_q4
    up13, _ = _q4_stack(d, _bf16_rounded(d, ex), up_first=True)
    gb = kx.convert_q4(ref, "ggml", geom, ids=[3, 1], swap13=True)
    assert torch.equal(gb.w13, up13[[3, 1]]) and torch.equal(gb.w2, want2[[3, 1]])
    assert gb.scale_kind == kx.SCALE_Q4
    back = kx.convert_q4(kx.GgmlExpertBlock(up13, want2, None, None, scale_kind=kx.SCALE_Q4, q4=geom), "marlin", geom, swap13=True)
    assert torch.equal(back["w13"], ref.w13) and torch.equal(back["s13"].view(torch.int16), ref.s13.view(torch.int16))
    if d.number == "int-zp":
        assert torch.equal(back["z13"], ref.z13) and torch.equal(back["z2"], ref.z2)


@pytest.mark.parametrize("d", [AWQ, DESCS[3], DESCS[5]], ids=[AWQ.key, DESCS[3].key, DESCS[5].key])
def test_one_launch_units_equal_the_separate_launches(monkeypatch, d):
    ex = _experts(d, 3, 7)
    geom = kx.q4_geom_of(d)
    up13, w2r = _q4_stack(d, ex, up_first=True)
    gb = kx.GgmlExpertBlock(up13, w2r, None, None, scale_kind=kx.SCALE_Q4, q4=geom)
    ref = _reference(d, ex)
    for one in ("1", "0"):
        monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CONVERT_ONE_LAUNCH", one)
        f = kx.convert_q4(gb, "marlin", geom, ids=[2, 0])
        for nm in ("w13", "s13", "w2", "s2") + (("z13", "z2") if d.number == "int-zp" else ()):
            assert torch.equal(_b(f[nm]), _b(getattr(ref, nm)[[2, 0]])), (one, nm)
        back = kx.convert_q4(ref, "ggml", geom, ids=[1, 2])
        want13, want2 = _q4_stack(d, _bf16_rounded(d, ex), up_first=True)
        assert torch.equal(back.w13, want13[[1, 2]]) and torch.equal(back.w2, want2[[1, 2]]), one


def test_bf16_scales_round_trip_bit_for_bit_and_the_awq_rows_survive():
    d = AWQ
    ex = _experts(d, 2, 3)
    geom = kx.q4_geom_of(d)
    w13r, w2r = _q4_stack(d, ex)
    w, s, z = kx.q4_rows_to_marlin(w13r, 2 * I, H, geom)
    assert torch.equal(kx.marlin_to_q4_rows(w, s, z, 2 * I, H, geom), w13r)   # bf16 checkpoint scales: no rounding anywhere


def test_q4_geometry_refusals():
    geom = kx.q4_geom_of(AWQ)
    with pytest.raises(ValueError):
        kx._q4_check(100, 256, geom)
    with pytest.raises(ValueError):
        kx.q4_geom_of(FormatDescriptor("int-zp", 4, 64, "float16", "gptq", zp_dtype="int4", act_order=True))
    blk = nl.MarlinExpertBlock(torch.zeros(1, 16, 512, dtype=torch.int32), torch.zeros(1, 8, 512, dtype=torch.int32),
                               torch.zeros(1, 8, 256, dtype=torch.bfloat16), torch.zeros(1, 4, 256, dtype=torch.bfloat16), None, None,
                               fmt="grouped")
    assert kx.scale_kind_of(blk) == kx.SCALE_Q4
    with pytest.raises(ValueError):
        kx.convert_codes(blk, "ggml")   # zero points / geometry: convert_q4 only


_CODE = textwrap.dedent(
    """
    import sys
    import torch
    from flliper.srt.expfmt.descriptor import FormatDescriptor
    from flliper.srt.layers.quantization import nvfp4_expert_layout_kernels as kx
    from flliper.test import triton_compile_check as tcc
    cc = int(sys.argv[1])
    descs = [FormatDescriptor("int-zp", 4, 32, "bfloat16", "ct-pack-quantized", zp_dtype="int4"),
             FormatDescriptor("int-zp", 4, 32, "float16", "awq", zp_dtype="int4"),
             FormatDescriptor("int-zp", 4, 128, "float16", "gptq", zp_dtype="int4"),
             FormatDescriptor("int-zp", 4, -1, "bfloat16", "gptq", zp_dtype="int4"),
             FormatDescriptor("int-sym", 4, 32, "bfloat16", "gptq"),
             FormatDescriptor("int-sym", 4, 128, "float32", "gptq")]
    import contextlib
    names = ("_q4_scale_to_marlin_kernel", "_q4_zp_to_marlin_kernel", "_q4_header_kernel", "_convert_weight_kernel",
             "_q4_block_to_marlin_kernel", "_q4_block_to_rows_kernel")
    out = []
    with contextlib.ExitStack() as st:
        recs = {nm: st.enter_context(tcc.capture(kx, nm)) for nm in names}   # every kernel of a call recorded (none launches)
        for d in descs:
            geom = kx.q4_geom_of(d)
            for (n_ff, hidden) in ((128, 256), (512, 2048)):    # small, and the NF expert (inter 512, hidden 2048)
                e = 2
                B = geom.block_bytes
                w13r = torch.zeros(e, 2 * n_ff, hidden // 64, B, dtype=torch.uint8)
                w2r = torch.zeros(e, hidden, n_ff // 64, B, dtype=torch.uint8)
                kx.q4_rows_to_marlin(w13r, 2 * n_ff, hidden, geom, swap=True)
                kx.q4_rows_to_marlin(w2r, hidden, n_ff, geom, ids=torch.tensor([1]))
                kx.q4_gate_up_to_marlin_gpu(w13r, w2r, geom=geom)
                kg13 = hidden // geom.group_of(hidden)
                w13 = torch.zeros(e, hidden // 16, 4 * n_ff, dtype=torch.int32)
                s13 = torch.zeros(e, kg13, 2 * n_ff, dtype=torch.bfloat16)
                z13 = torch.zeros(e, kg13, 2 * n_ff // 8, dtype=torch.int32) if geom.zp else None
                kx.marlin_to_q4_rows(w13, s13, z13, 2 * n_ff, hidden, geom, swap=True)
                kx.marlin_to_q4_rows(w13, s13, z13, 2 * n_ff, hidden, geom, ids=torch.tensor([0]))
                # the one-launch units (both directions, with / without ids)
                kg2 = n_ff // geom.group_of(n_ff)
                w2 = torch.zeros(e, n_ff // 16, 2 * hidden, dtype=torch.int32)
                s2 = torch.zeros(e, kg2, hidden, dtype=torch.bfloat16)
                z2 = torch.zeros(e, kg2, hidden // 8, dtype=torch.int32) if geom.zp else None
                from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl
                mb = nl.MarlinExpertBlock(w13, w2, s13, s2, None, None, fmt="grouped", z13=z13, z2=z2)
                gb = kx.GgmlExpertBlock(w13r, w2r, None, None, scale_kind=kx.SCALE_Q4, q4=geom)
                kx.convert_q4(gb, "marlin", geom)
                kx.convert_q4(gb, "marlin", geom, ids=[1])
                kx.convert_q4(mb, "ggml", geom)
                kx.convert_q4(mb, "ggml", geom, ids=[0])
    for name in names:
        rec = recs[name]
        res = tcc.compile_all(rec, cc=cc)
        out.append((name, len(rec), len(res), [k + " -> " + str(err) for k, err in res if err is not None][:4]))
    print("RES", out)
    """
)


@pytest.mark.parametrize("cc", [120, 86])
def test_every_q4_launch_compiles(cc):
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    p = subprocess.run([sys.executable, "-c", _CODE, str(cc)], env=env, capture_output=True, text=True, timeout=3000)
    out = [ln for ln in p.stdout.splitlines() if ln.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    res = ast.literal_eval(out[0][4:])
    by = {n: (nr, nv, bad) for n, nr, nv, bad in res}
    for n in ("_q4_scale_to_marlin_kernel", "_q4_zp_to_marlin_kernel", "_q4_header_kernel", "_convert_weight_kernel",
              "_q4_block_to_marlin_kernel", "_q4_block_to_rows_kernel"):
        assert by[n][0] >= 4, by
    for k, (_n, _v, bad) in by.items():
        assert bad == [], (k, bad)


def test_awq_mover_takes_mode_gpu_and_moves_q4w16_rows(monkeypatch):
    """The path test: the AWQ boot's mover runs mode gpu (the layout kernels, the swap engine's native units -- not the fdev converters
    over grouped-blk rows), the CPU rows are q4w16 with the W4A16 driver's word, the cold ring converts with the layout kernels."""
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt.expfmt.formats import grouped as G
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    monkeypatch.delenv(gc.NVFP4WAY_ENV, raising=False)
    ent = G.make_entry(AWQ)
    ef.set_current(ent)
    try:
        assert ent.gpu_layout_kernels and sc.layout_kernels_on(ent) and ent.store_layout.startswith("formhp-cpu-q4w16/")
        mv = sc.ExpertLayoutMover(device="cpu", mode="gpu", batch=2)
        assert mv.mode == "gpu" and mv.fdev is None and mv.convert_label == "gpu"
        ex = _experts(AWQ, 4, 5)
        rows = [gc.cpu_rows(AWQ, *trip) for trip in ex]
        assert all(r.fmt_word == gc.q4_fmt_word(AWQ) and k.fmt_is_q4(r.fmt_word) for r in rows)
        ref = _reference(AWQ, ex)
        fields, exact = mv.cpu_to_marlin_stacked(rows[:3])
        assert tuple(fields) == tuple(ent.marlin_fields) == ("w13", "w2", "s13", "s2", "z13", "z2")
        assert bool(torch.isnan(exact).all())
        for f in fields:
            assert torch.equal(_b(fields[f]), _b(getattr(ref, f)[:3])), f
        # card slots -> CPU rows (the copy-down / flip leg)
        got = mv.slots_to_cpu(ref, [3, 1])
        for s, r in zip((3, 1), got):
            assert torch.equal(_b(r.gu), _b(rows[s].gu)) and torch.equal(_b(r.down), _b(rows[s].down))
            assert r.fmt_word == gc.q4_fmt_word(AWQ)
        # a mailbox run (payload rows) -> CPU rows
        codec = sc.MarlinPayloadCodec.from_block(ref)
        base = sc._HDR_BYTES
        run = torch.zeros((4, base + codec.nbytes), dtype=torch.uint8)
        for s in range(4):
            codec.pack(sc.block_read(ref, s), sc.block_exact(ref, s), run[s, base:])
        got = mv.rows_to_cpu(codec, run, base)
        for s, r in enumerate(got):
            assert torch.equal(_b(r.gu), _b(rows[s].gu)) and torch.equal(_b(r.down), _b(rows[s].down))
        # the cold ring: q4w16 ring rows [gate, up] -> the arena block, in the layout kernels
        conv = ent.cold_convert()
        assert getattr(getattr(conv, "__wrapped__", conv), "q4w16", False)
        w13r, w2r = _q4_stack(AWQ, ex)
        mb = conv(w13r, w2r)
        for f in ("w13", "w2", "s13", "s2", "z13", "z2"):
            assert torch.equal(_b(getattr(mb, f)), _b(getattr(ref, f))), f
        # the CPU tier computes these rows with the W4A16 driver, bit-equal to the grouped-blk kernel
        ok, why = gc.q4_selftest(AWQ)
        assert ok, why
    finally:
        ef.set_current(None)


def test_switch_off_keeps_the_grouped_blk_way(monkeypatch):
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt.expfmt.formats import grouped as G
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    monkeypatch.setenv(gc.NVFP4WAY_ENV, "0")
    ent = G.make_entry(AWQ)
    ef.set_current(ent)
    try:
        assert not ent.gpu_layout_kernels and not sc.layout_kernels_on(ent)
        assert ent.store_layout.startswith("formhp-cpu-grouped-blk/")
        assert gc.cpu_rows(AWQ, *_experts(AWQ, 1, 9)[0]).fmt_word == gc.FMT_WORD
        mv = sc.ExpertLayoutMover(device="cpu", mode="gpu", batch=2)
        assert mv.mode == "cpu"   # the format's own converters, as before
    finally:
        ef.set_current(None)


def test_zero_copy_row_kernel_reads_q4w16_rows_like_grouped_blk(monkeypatch):
    """The zero-copy assist / no-Marlin row kernel (grouped_gpu) on q4w16 rows gives the bits it gives on the grouped-blk rows of the
    same record (the reader of the CPU rows on the card follows the row form)."""
    from flliper.srt.expfmt.kernel_impl import grouped_gpu as gg

    ex = _experts(AWQ, 3, 21)
    blk_rows = [gc.GroupedCpuRows(torch.cat([gc._grouped_blk_rows(AWQ, g), gc._grouped_blk_rows(AWQ, u)], 0),
                                  gc._grouped_blk_rows(AWQ, dn), H, I) for g, u, dn in ex]
    w13b = torch.stack([r.gu for r in blk_rows])
    w2b = torch.stack([r.down for r in blk_rows])
    x = torch.randn(3, H, generator=torch.Generator().manual_seed(4)).to(torch.bfloat16)
    ids = torch.tensor([[0, 2], [1, -1], [2, 0]], dtype=torch.int32)
    wts = torch.rand(3, 2, generator=torch.Generator().manual_seed(5))
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt.expfmt.formats import grouped as G

    monkeypatch.delenv(gc.NVFP4WAY_ENV, raising=False)
    ref = gg.masked_moe(x, gg.GroupedBlkBlock(w13b, w2b, AWQ), ids, wts, out_fp32=True)   # not the boot's format: grouped-blk
    ef.set_current(G.make_entry(AWQ))
    try:
        assert gc.q4way_active(AWQ)
        w13q, w2q = _q4_stack(AWQ, ex)
        got = gg.masked_moe(x, gg.GroupedBlkBlock(w13q, w2q, AWQ), ids, wts, out_fp32=True)
    finally:
        ef.set_current(None)
    assert torch.equal(got.view(torch.int32), ref.view(torch.int32))


_GG_CODE = """
import torch
from flliper.srt.expfmt.descriptor import FormatDescriptor as FD
from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc, grouped_gpu as gg
from flliper.test import triton_compile_check as tcc
from flliper.srt import formhp_expert_format as ef
from flliper.srt.expfmt.formats import grouped as G
P = "ct-pack-quantized"
descs = [FD("int-zp", 4, 32, "bfloat16", P, zp_dtype="int4"), FD("int-zp", 4, 128, "float16", P, zp_dtype="int4"),
         FD("int-sym", 4, 32, "float16", P), FD("int-sym", 4, -1, "float32", P)]
H, I, S = 128, 64, 3
# nemochonk-1219 (e29a): masked_moe launches the three lane kernels, the per-lane loop (the bit reference) the old two -- all recorded
NAMES = ("_gu_lanes_kernel", "_down_lanes_kernel", "_combine_lanes_kernel", "_gu_kernel", "_down_kernel", "_items_kernel", "_stage_kernel")
import contextlib
with contextlib.ExitStack() as st:
    rec = {nm: st.enter_context(tcc.capture(gg, nm)) for nm in NAMES}
    for d in descs:
        ef.set_current(G.make_entry(d))
        assert gc.q4way_active(d)
        B = gc.q4_geom(d)[4]
        w13 = torch.zeros((S, 2 * I, H // 64, B), dtype=torch.uint8)
        w2 = torch.zeros((S, H, I // 64, B), dtype=torch.uint8)
        for fn in (gg.masked_moe, gg.masked_moe_per_lane):
            fn(torch.zeros(4, H, dtype=torch.bfloat16), gg.GroupedBlkBlock(w13, w2, d), torch.zeros((4, 2), dtype=torch.int32),
               torch.ones(4, 2), out_fp32=True)
        # nemochonk-1219 (e29): the staged call (items, two stage copies, the STAGED lanes) on the q4w16 rows
        st = gg.GroupedStage(4, max(w13[0].numel(), w2[0].numel()), S, 8, "cpu")
        gg.masked_moe(torch.zeros(4, H, dtype=torch.bfloat16), gg.GroupedBlkBlock(w13, w2, d), torch.zeros((4, 2), dtype=torch.int32),
                      torch.ones(4, 2), out_fp32=True, stage=st)
        assert st.calls == 1, st.skip_why
out = []
for cc in (86, 120):
    res = tcc.compile_all([ln for nm in NAMES for ln in rec[nm]], cc=cc)
    out.append((cc, len(res), [k + " -> " + e for k, e in res if e is not None][:3]))
print("RES", repr(({nm: len(r) for nm, r in rec.items()}, out)))
"""


def test_zero_copy_row_kernel_q4w16_variants_compile_for_sm86_and_sm120():
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    p = subprocess.run([sys.executable, "-c", _GG_CODE], env=env, capture_output=True, text=True, timeout=3000)
    got = [ln for ln in p.stdout.splitlines() if ln.startswith("RES ")]
    assert got, p.stdout[-2000:] + p.stderr[-4000:]
    launches, out = ast.literal_eval(got[0][4:])
    # 4 descriptors: one launch of each lane kernel per call (e29a) -- in place and staged (e29: + the items kernel and two stage copies),
    # K = 2 launches of each per-lane kernel
    assert launches == {"_gu_lanes_kernel": 8, "_down_lanes_kernel": 8, "_combine_lanes_kernel": 8, "_gu_kernel": 8, "_down_kernel": 8,
                        "_items_kernel": 4, "_stage_kernel": 8}, launches
    for cc, n_var, bad in out:
        # 4 descriptors x (2 lane kernels x in place / staged + 2 per-lane kernels) + the combine, the items kernel, the stage copy
        assert n_var >= 27 and bad == [], (cc, n_var, bad)
