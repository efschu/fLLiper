# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1219 (e1): the expert KIND (``expfmt.registry.ExpertKind``) through every stage that leaves the Marlin arena -- the
ONE-MATRIX kind of Mistral Large 5 (``w1`` -> clamped ReLU^2 -> ``w2``, MXFP4) beside the gated SwiGLU kind every format had.

Device boot 19.12.2026 (boot_nemochonk_formb3_mtp_4338ea578f_pool_bar1_memop_1219_193606.D.log):

    FORMHP-SWAP converter self-check failed: converter raised AttributeError: 'NoneType' object has no attribute 'codes'
    FORMHP-SWAP GPU re-layout self-check failed: device converters raised RuntimeError: shape '[128, 48, 16, 16]' is invalid ...
    FORMHP-SWAP cascade ON: pairs=host<->peer only            (Qwen: pairs=all (host<->peer, host<->cpu, peer<->cpu))
    FORMHP-PLAN slots-clip ... the CPU tier is empty          (build_cpu_arenas refused the kind by name)

What is pinned here (CPU, small shapes):
  * records <-> grouped-blk CPU rows <-> Marlin arena for an expert without a gate, per expert and batched, byte for byte;
  * the CPU row kernel of the kind: the activation bit-equal to ITS definition (``grouped_common.clamped_relu2_f32``), both GEMMs
    against float64, the scalar build == the AVX2 build, token groups, threads;
  * the tier engine (KERNEL_EXT, the pool run, place / copy) on rows WITHOUT a gate matrix (format word FMT_WORD_1);
  * the grouped-blk GPU row kernel (cold ring / zero-copy) of the kind against the CPU kernel (Triton interpreter);
  * the swap cascade's boot self-checks (``converter_selfcheck``, ``mover_selfcheck``) on an arena of such experts: both None --
    the two lines above are the red form (MUTANTS: the converters of before raise exactly those errors);
  * ``build_cpu_arenas`` places such experts on the CPU tier, the dense oracle computes them;
  * the gated kind is unchanged (the same entry points, the old bytes).

Plain pytest, never -n.
"""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import expfmt as E  # noqa: E402
from flliper.srt.expfmt import entry as EN  # noqa: E402
from flliper.srt.expfmt.formats import grouped as G  # noqa: E402
from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc  # noqa: E402
from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg  # noqa: E402
from flliper.srt.expfmt.kernel_impl import marlin_grouped_batch as mgb  # noqa: E402
from flliper.srt.expfmt.loaders import grouped_common as gcm  # noqa: E402
from flliper.srt.expfmt.loaders import mxfp4  # noqa: E402
from flliper.srt.expfmt.registry import ACT_CLAMPED_RELU2, _ADAPTERS, ExpertKind  # noqa: E402
from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k  # noqa: E402

D = mxfp4.MXFP4_DESC
CLAMP = 16.0
ONE = ExpertKind(1, ACT_CLAMPED_RELU2, CLAMP)
H, I, N = 512, 256, 3


@pytest.fixture(autouse=True)
def _the_model_plan_profile_does_not_leak():
    """A boot plan of Mistral Large 5 registers the model's plan profile for the PROCESS (formhp_plan.set_model_profile; one process = one
    boot on the device). In a test process it stayed registered for every later test: since e18 the seed's price follows it
    (formhp_layer_slots.model_seed_costs), and four seed-priced tests of test_formhp_growlane_1107 run after this file planned without a
    priced card split (side machine 20.12.2026, the full planner set: red only in that order, green alone and at the base)."""
    from flliper.srt import formhp_plan as _fpl

    before = _fpl.model_profile()
    yield
    _fpl.set_model_profile(before or None)


@pytest.fixture(autouse=True)
def _the_installed_cascade_does_not_leak():
    """The tiny Mistral world (``_ml5_world``: construct_host -> _wire_cascade, the production wiring) installs its cascade driver for the
    PROCESS (``formhp_swap_cascade.install_driver``). It stayed installed for every later test: the chunk fit then names the staging room's
    hold ('booked: hold 0/20 s', ``formhp_chunk_fit.stage_demand``) and three tests of test_formhp_unmeasured_post_1219 that look for p8c's
    ' hold ' in the same line failed after this file (side machine 20.12.2026; bisected to
    test_the_buffer_swap_sees_the_3080s_on_a_boot_without_a_v100). The driver of before is put back."""
    from flliper.srt.layers.moe import formhp_swap_cascade as _sc

    before = _sc._INSTALLED
    yield
    if _sc._INSTALLED is not before:
        _sc.install_driver(before)


@pytest.fixture
def ml5_boot():
    """A boot of the Mistral Large 5 adapter (``ml5-mxfp4``: one first matrix, clamped ReLU^2 with the clamp of params.json) on the
    MXFP4 group entry -- what ``activate_from_checkpoint`` sets for that checkpoint."""
    old_fmt, old_ad, old_clamp = EN._CURRENT, EN._BOOT_ADAPTER, dict(mxfp4._ML5_KIND)
    mxfp4._ML5_KIND["clamp"] = CLAMP
    ad = _ADAPTERS["ml5-mxfp4"]
    EN._BOOT_ADAPTER = ad
    E.set_current(G.GROUPED.ops.entry_for(D), adapter=ad)
    k._reset_tier_kernel_for_tests()
    k._EXT_SET = None
    yield ad
    mxfp4._ML5_KIND.clear()
    mxfp4._ML5_KIND.update(old_clamp)
    EN._CURRENT, EN._BOOT_ADAPTER = old_fmt, old_ad
    k._reset_tier_kernel_for_tests()
    k._EXT_SET = None


def _experts(n=N, seed=19, h=H, i=I):
    g = torch.Generator().manual_seed(seed)
    return [(None, gc.synthetic_record(D, i, h, g), gc.synthetic_record(D, h, i, g)) for _ in range(n)]


def _x(t, h=H, seed=7, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(t, h, generator=g) * scale
    x[:, 3] *= 30.0
    return x.to(torch.bfloat16).float()


def _bytes(t):
    return t.contiguous().reshape(-1).view(torch.uint8)


# ---- the kind ----------------------------------------------------------------------------------------------------------------
def test_the_boot_adapter_names_the_kind(ml5_boot):
    kind = EN.current_kind()
    assert (kind.shards, kind.activation, kind.clamp, kind.gated) == (1, ACT_CLAMPED_RELU2, CLAMP, False)
    assert EN.current_w13_shards() == 1 and EN.current_kernel_words()["clamp_limit"] == CLAMP   # the Marlin call's words: one source
    assert _ADAPTERS["ct-mxfp4"].expert_kind() == ExpertKind()                                    # every other adapter: gated SwiGLU
    with pytest.raises(E.ExpertFormatError, match="has no kernel"):
        ExpertKind(1, "silu", 0.0)
    with pytest.raises(E.ExpertFormatError, match="clamp scale"):
        ExpertKind(1, ACT_CLAMPED_RELU2, 0.0)


def test_before_a_boot_the_kind_is_gated():
    assert EN.current_kind() == ExpertKind() or EN._BOOT_ADAPTER is not None


# ---- the definition of the activation ------------------------------------------------------------------------------------------
def test_the_activation_is_the_models_definition_in_bf16():
    """clamped_relu2_f32 == the model's reference (models/mistral_large_5.clamped_relu2 round_before_square on a bf16 tensor) wherever
    the reference's fp32 tanh is the correctly rounded one -- and never further than one bf16 step from it."""
    from flliper.srt.models.mistral_large_5 import clamped_relu2

    g = torch.Generator().manual_seed(1)
    y = torch.cat([torch.randn(4000, generator=g) * s for s in (1e-3, 0.3, 4.0, 40.0, 400.0)]).to(torch.bfloat16)
    y[:5] = torch.tensor([0.0, -0.0, float("inf"), float("-inf"), float("nan")]).to(torch.bfloat16)
    ref = clamped_relu2(y, CLAMP, True).float()
    got = gcm.clamped_relu2_f32(y.float(), CLAMP)
    nan = torch.isnan(ref)
    assert torch.equal(nan, torch.isnan(got)) and int(nan.sum()) == 1
    same = (ref.view(torch.int32) == got.view(torch.int32)) | nan
    assert float(same.float().mean()) > 0.999, float(same.float().mean())
    # where they differ: the two tanh's rounded the clamp to neighbouring bf16 values (one step of r, at most ~2^-6 of r^2)
    bad = ~same
    if bool(bad.any()):
        rel = ((ref[bad] - got[bad]).abs() / ref[bad].abs().clamp_min(1e-30)).max()
        assert float(rel) < 2.0 ** -6, float(rel)
    assert float(got[1]) == 0.0 and float(got[2]) == CLAMP * CLAMP and float(got[3]) == 0.0


def test_the_kernels_activation_is_the_definition_bit_for_bit():
    g = torch.Generator().manual_seed(2)
    y = torch.cat([torch.randn(20000, generator=g) * s for s in (1e-4, 1e-2, 0.5, 5.0, 60.0, 600.0)]).float().contiguous()
    y[:5] = torch.tensor([0.0, -0.0, float("inf"), float("-inf"), float("nan")])
    want = gcm.clamped_relu2_f32(y, CLAMP)
    for scalar in (False, True):
        out = torch.empty_like(y)
        gc.lib(scalar).fhg_clamped_relu2(y.data_ptr(), out.data_ptr(), int(y.numel()), CLAMP)
        nan = torch.isnan(want)
        assert torch.equal(nan, torch.isnan(out))
        assert torch.equal(out[~nan].view(torch.int32), want[~nan].view(torch.int32)), scalar


# ---- records <-> CPU rows <-> arena --------------------------------------------------------------------------------------------
def test_rows_of_an_expert_without_a_gate_are_the_up_rows_alone():
    (_, up, down), = _experts(1)
    e = gc.cpu_rows(D, None, up, down)
    B = gc.geom(D)[4]
    assert tuple(e.gu.shape) == (I, H // 64, B) and tuple(e.down.shape) == (H, I // 64, B)
    assert (e.n_embd, e.n_ff, e.shards) == (H, I, 1) and k.fmt_word(e) == gc.FMT_WORD_1 and gc.shards_of_word(e.fmt_word) == 1
    assert gc.shards_of_word(gc.FMT_WORD) == 2
    assert e.nbytes() == gc.cpu_layer_bytes(D, H, I, shards=1) == (I * (H // 64) + H * (I // 64)) * B
    assert gc.cpu_layer_bytes(D, H, I, shards=2) == (2 * I * (H // 64) + H * (I // 64)) * B
    back = gc.records_from_cpu_rows(e, D)
    assert back[0] is None
    for a, b in ((back[1], up), (back[2], down)):
        assert torch.equal(a.codes, b.codes) and torch.equal(_bytes(a.scales), _bytes(b.scales))
    # a plain carrier of the same bytes (what a device landing hands on) reads the same records: n_ff comes off the down rows
    car = k.ExpertGGML(e.gu.clone(), e.down.clone(), 1.0, 1.0, 1.0)
    assert car.n_ff == I // 2 and gc.rows_n_ff(car, D) == I
    back2 = gc.records_from_cpu_rows(car, D)
    assert back2[0] is None and torch.equal(back2[1].codes, up.codes) and torch.equal(back2[2].codes, down.codes)


def test_arena_of_one_matrix_experts_and_its_exact_inverse():
    ex = _experts()
    blk = mg.native_to_marlin(D, ex, torch.bfloat16)
    assert tuple(blk.w13.shape) == (N, H // 16, I * 2) and tuple(blk.w2.shape) == (N, I // 16, H * 2)     # ONE shard: I columns of 4 bit
    assert tuple(blk.s13.shape) == (N, H // 32, I) and tuple(blk.s2.shape) == (N, I // 32, H)
    assert mg.block_shards(D, blk) == (H, I, I, 1)
    for s, (_, up, down) in enumerate(ex):
        g_, u_, d_ = mg.marlin_to_projections(D, blk, s)
        assert g_ is None
        for a, b in ((u_, up), (d_, down)):
            assert torch.equal(a.codes, b.codes) and torch.equal(_bytes(a.scales), _bytes(b.scales))


def test_batched_converters_equal_the_reference_for_one_matrix_rows():
    ex = _experts(seed=23)
    rows = [gc.cpu_rows(D, *e) for e in ex]
    gu, dn = torch.stack([r.gu for r in rows]), torch.stack([r.down for r in rows])
    ref = mg.native_to_marlin(D, ex, torch.bfloat16)
    got = mgb.rows_to_marlin(D, gu, dn, torch.bfloat16, validate=True)
    assert got.fields() == ref.fields()
    for f in ref.fields():
        assert torch.equal(_bytes(getattr(got, f)), _bytes(getattr(ref, f))), f
    g2, d2 = mgb.marlin_to_rows(D, ref)
    assert torch.equal(g2, gu) and torch.equal(d2, dn)
    g3, d3 = mgb.marlin_to_rows(D, ref, [2, 0])
    assert torch.equal(g3, gu[[2, 0]]) and torch.equal(d3, dn[[2, 0]])
    with pytest.raises(E.FormatStageRefused, match="do not chain"):
        mgb.rows_to_marlin(D, torch.cat([gu, gu, gu], 1), dn)                 # three matrices over I: no expert of this format


def test_the_format_entry_converts_either_kind_by_the_rows_shapes(ml5_boot):
    ops = E.current().ops
    ex = _experts(seed=29)
    rows = [gc.cpu_rows(D, *e) for e in ex]
    gu, dn = torch.stack([r.gu for r in rows]), torch.stack([r.down for r in rows])
    ref = mg.native_to_marlin(D, ex, torch.bfloat16)
    for batch in ("1", "0"):                                                   # the batched pass and the per-expert reference path
        os.environ["FLLIPER_FORMHP_GRPCONV_BATCH"] = batch
        try:
            got = ops.device_rows_to_marlin(gu, dn, torch.bfloat16)
            for f in ref.fields():
                assert torch.equal(_bytes(getattr(got, f)), _bytes(getattr(ref, f))), (batch, f)
            g2, d2 = ops.device_marlin_to_rows(ref)
            assert torch.equal(g2, gu) and torch.equal(d2, dn), batch
            conv = getattr(E.current().cold_convert(), "__wrapped__", E.current().cold_convert())
            cold = conv(gu, dn, None, None)
            for f in ref.fields():
                assert torch.equal(_bytes(getattr(cold, f)), _bytes(getattr(ref, f))), (batch, f)
        finally:
            os.environ.pop("FLLIPER_FORMHP_GRPCONV_BATCH", None)
    objs = ops.device_row_objects(gu, dn, None)
    assert all(isinstance(o, gc.GroupedCpuRows) and o.n_ff == I and k.fmt_word(o) == gc.FMT_WORD_1 for o in objs)
    v = k.row_view(0, rows[0].gu.reshape(I, -1), rows[0].down.reshape(H, -1), 1.0, 1.0, 1.0)
    assert isinstance(v, gc.GroupedCpuRows) and (v.n_ff, v.shards) == (I, 1) and k.fmt_word(v) == gc.FMT_WORD_1
    # the plan / ledger bytes of the kind: arena slot and CPU rows of ONE first matrix
    fmt = E.current()
    assert fmt.plan_layer_bytes(768, 4096) == 3_342_336                         # the FORMHP-PLAN line: 3.1875 MiB per expert-layer
    assert fmt.cpu_layer_bytes(768, 4096) == (4096 * 12 + 768 * 64) * 36 == 3_538_944


def test_gated_rows_take_the_old_path_unchanged():
    g = torch.Generator().manual_seed(31)
    ex = [(gc.synthetic_record(D, I, H, g), gc.synthetic_record(D, I, H, g), gc.synthetic_record(D, H, I, g)) for _ in range(2)]
    rows = [gc.cpu_rows(D, *e) for e in ex]
    assert all(k.fmt_word(r) == gc.FMT_WORD and r.shards == 2 and tuple(r.gu.shape) == (2 * I, H // 64, 36) for r in rows)
    gu, dn = torch.stack([r.gu for r in rows]), torch.stack([r.down for r in rows])
    ref = mg.native_to_marlin(D, ex, torch.bfloat16)
    assert mg.block_shards(D, ref) == (H, 2 * I, I, 2)
    got = mgb.rows_to_marlin(D, gu, dn, torch.bfloat16, validate=True)
    for f in ref.fields():
        assert torch.equal(_bytes(getattr(got, f)), _bytes(getattr(ref, f))), f
    g2, d2 = mgb.marlin_to_rows(D, ref)
    assert torch.equal(g2, gu) and torch.equal(d2, dn)
    carriers = G._GroupedOps.device_row_objects(gu, dn, None)
    assert all(type(c) is k.ExpertGGML for c in carriers)                       # the plain carriers of before


# ---- the CPU row kernel ----------------------------------------------------------------------------------------------------------
def test_cpu_kernel_selftest_of_the_kind():
    ok, why = gc.selftest(D, kind=ONE)
    assert ok and "activation bit-equal" in why, why
    ok, why = gc.selftest(D)                                                   # the gated self-test of before
    assert ok, why


@pytest.mark.parametrize("scale", [1e-3, 0.5, 30.0], ids=["linear", "mid", "flat"])
def test_cpu_kernel_against_the_float64_oracle(scale):
    (_, up, down), = _experts(1, seed=37)
    e = gc.cpu_rows(D, None, up, down)
    x = _x(6, scale=scale)
    out = gc.expert_forward(e, x, D, kind=ONE)
    pre = gc.matvec(D, up, x)
    assert float((pre.double() - gcm.matvec_f64(D, up, x)).norm() / gcm.matvec_f64(D, up, x).norm()) < 1e-5
    ref = gcm.expert_forward_f64(D, ONE, None, up, down, x, pre32=pre)
    assert float((out.double() - ref).norm() / ref.norm()) < 1e-5
    # determinism: the scalar build, threads, token groups -- the same bits
    assert torch.equal(out.view(torch.int32), gc.expert_forward(e, x, D, kind=ONE, scalar=True).view(torch.int32))
    assert torch.equal(out.view(torch.int32), gc.expert_forward(e, x, D, kind=ONE, nthreads=3).view(torch.int32))
    for t in range(x.shape[0]):
        assert torch.equal(gc.expert_forward(e, x[t:t + 1], D, kind=ONE).view(torch.int32), out[t:t + 1].view(torch.int32))


def test_rows_of_one_kind_are_never_computed_as_the_other():
    (_, up, down), = _experts(1, seed=41)
    e = gc.cpu_rows(D, None, up, down)
    with pytest.raises(E.FormatStageRefused, match="1-matrix"):
        gc.expert_forward(e, _x(1), D, kind=ExpertKind())                       # SwiGLU over rows without a gate
    two = gc.cpu_rows(D, up, up, down)
    with pytest.raises(E.FormatStageRefused, match="2-matrix"):
        gc.expert_forward(two, _x(1), D, kind=ONE)


# ---- the tier engine ---------------------------------------------------------------------------------------------------------------
@pytest.mark.skipif(not k.cpu_has_avx2(), reason="the tier engine needs AVX2")
def test_tier_engine_runs_rows_without_a_gate(ml5_boot):
    from flliper.srt.layers.moe.formhp_cpu_tier import CpuTier, arith_selftest

    assert k.tier_kernel() == k.KERNEL_EXT, k.tier_kernel_why()
    assert "PASSED" in k.tier_kernel_why() and "clamped_relu2" in k.tier_kernel_why(), k.tier_kernel_why()
    L = gc.lib()
    blk = gc.geom(D)[4]
    assert int(L.fhg_ext_row_bytes(gc.FHG_NONE, H)) == 0 and int(L.fhg_ext_row_bytes(gc.FHG_TYPE, H)) == (H // 64) * blk
    assert int(L.fhg_ext_row_bytes(0x33, H)) == -1
    ex = _experts(2, seed=43)
    rows = [gc.cpu_rows(D, *e) for e in ex]
    x = _x(5, seed=11, scale=0.7)
    want = [gc.expert_forward(r, x, D) for r in rows]                            # the boot's kind (no explicit kind)
    tier = CpuTier(threads_per_ccd=2, knobs={"kernel": k.KERNEL_EXT})
    try:
        ok, why = arith_selftest(tier, tokens=(1, 3))
        assert ok, why
        placed = tier.place(rows)
        for p, r in zip(placed, rows):
            assert k.fmt_word(p) == gc.FMT_WORD_1 and torch.equal(p.gu, r.gu) and torch.equal(p.down, r.down)
        got = tier.run([(p, x) for p in placed])
        for a, b in zip(got, want):
            assert torch.equal(a.view(torch.int32), b.view(torch.int32))
        dst = gc.GroupedCpuRows(torch.zeros_like(rows[0].gu), torch.zeros_like(rows[0].down), H, I, fmt=gc.FMT_WORD_1)
        tier.copy_rows([(dst, rows[1])])
        assert torch.equal(dst.gu, rows[1].gu) and torch.equal(dst.down, rows[1].down)
        assert torch.equal(tier.run([(dst, x)])[0].view(torch.int32), want[1].view(torch.int32))
    finally:
        tier.close()


# ---- the grouped-blk GPU row kernel (cold ring identity / zero-copy assist) ----------------------------------------------------------
def test_gpu_row_kernel_of_the_kind_equals_the_cpu_kernel():
    from flliper.srt.expfmt.kernel_impl import grouped_gpu as gg

    if gg.triton is None:
        pytest.skip("triton is not importable")
    h, i = 128, 64
    ex = _experts(3, seed=47, h=h, i=i)
    rows = [gc.cpu_rows(D, *e) for e in ex]
    blk = gg.GroupedBlkBlock(torch.stack([r.gu for r in rows]), torch.stack([r.down for r in rows]), D)
    assert (blk.inter, blk.hidden, blk.shards) == (i, h, 1)
    x = _x(4, h=h, seed=13, scale=2.0)
    slots = torch.tensor([[0, 2], [1, -1], [-1, -1], [2, 1]], dtype=torch.int32)
    w = torch.tensor([[0.5, 0.25], [1.0, 9.0], [3.0, 3.0], [0.125, 0.75]])
    got = gg.masked_moe(x, blk, slots, w, out_fp32=True, kind=ONE)
    per = [gc.expert_forward(r, x, D, kind=ONE) for r in rows]
    want = torch.zeros(4, h)
    for t in range(4):
        for j in range(2):
            s = int(slots[t, j])
            if s >= 0:
                want[t] = want[t] + float(w[t, j]) * per[s][t]
    assert float((got.double() - want.double()).norm() / want.double().norm()) < 2e-6      # interpreter: fma not guaranteed fused
    assert float(got[2].abs().max()) == 0.0
    with pytest.raises(ValueError, match="1-matrix"):
        gg.masked_moe(x, blk, slots, w, out_fp32=True, kind=ExpertKind())                  # never SwiGLU over halves of the up rows


# ---- the swap cascade's boot self-checks ---------------------------------------------------------------------------------------------
class _Source:
    def __init__(self, experts):
        self.experts = experts

    def native_expert(self, layer, e):
        from flliper.srt.formhp_construct import NativeExpert

        return NativeExpert(*self.experts[int(e)])

    def layer_done(self, layer):
        pass


def _tables(n):
    from flliper.srt.formhp_placement import TIER_HOST

    return types.SimpleNamespace(tier_of=[np.full(n, TIER_HOST, np.int32)], slot_of=[np.arange(n, dtype=np.int32)],
                                 cpu_row=[np.full(n, -1, np.int32)], num_layers=1)


def test_swap_selfchecks_pass_on_an_arena_of_one_matrix_experts(ml5_boot):
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    ex = _experts(seed=53)
    blk = mg.native_to_marlin(D, ex, torch.bfloat16)
    arenas = types.SimpleNamespace(blocks={0: blk})
    # the strong form (expert of host slot 0 re-encoded from the checkpoint) and the inverse-only form
    assert sc.converter_selfcheck(arenas, source=_Source(ex), tables=_tables(N)) is None
    assert sc.converter_selfcheck(arenas) is None
    mv = sc.ExpertLayoutMover(device="cpu", mode="gpu", batch=N)
    assert mv.fdev is not None and mv.convert_label == "gpu", (mv.fdev, mv.mode, mv.why_cpu)
    assert sc.mover_selfcheck(mv, arenas, None) is None
    # the moves themselves: CPU rows -> payload -> CPU rows, card form -> CPU rows
    rows = [gc.cpu_rows(D, *e) for e in ex]
    fields, _exact = mv.cpu_to_marlin_stacked(rows)
    for f in blk.fields():
        assert torch.equal(_bytes(fields[f]), _bytes(getattr(blk, f))), f
    back = mv.slots_to_cpu(blk, [0, 1, 2])
    for b, r in zip(back, rows):
        assert torch.equal(b.gu.reshape(-1), r.gu.reshape(-1)) and torch.equal(b.down.reshape(-1), r.down.reshape(-1))
        assert gc.rows_n_ff(b, D) == I
    ne = sc.payload_to_native(sc.block_read(blk, 1), sc.block_exact(blk, 1))
    assert ne.gate is None and torch.equal(ne.up[0], ex[1][1].codes) and torch.equal(ne.down[0], ex[1][2].codes)
    st = sc.native_to_ggml(ne)
    assert isinstance(st, gc.GroupedCpuRows) and torch.equal(st.gu, rows[1].gu) and torch.equal(st.down, rows[1].down)
    pl, _x2 = sc.native_to_payload(sc.ggml_to_native(st))
    for f in blk.fields():
        assert torch.equal(_bytes(pl[f][0]), _bytes(getattr(blk, f)[1])), f


def test_mutant_the_converters_of_before_raise_the_boot_lines(ml5_boot, monkeypatch):
    """MUTANT = the tree at a3031e05f8: a converter that reads the gate / halves w13 gives the two red lines of the device boot."""
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    ex = _experts(seed=59)
    blk = mg.native_to_marlin(D, ex, torch.bfloat16)
    arenas = types.SimpleNamespace(blocks={0: blk})

    def old_native_to_marlin(d, experts, param_dtype=torch.bfloat16, device=None, fmt="grouped", validate=True):
        for g, _u, _dn in experts:
            gcm.check_projection(d, g, "gate")                                   # the line of before: every expert has a gate
        raise AssertionError("unreachable")

    monkeypatch.setattr(mg, "native_to_marlin", old_native_to_marlin)
    why = sc.converter_selfcheck(arenas, source=_Source(ex), tables=_tables(N))
    assert why is not None and "'NoneType' object has no attribute 'codes'" in why, why
    monkeypatch.undo()

    def old_block_shards(d, block):
        k13, n13 = int(block.w13.shape[1]) * 16, int(block.w13.shape[2]) * 32 // (16 * int(d.bits))
        return k13, n13, n13 // 2, 2                                             # inter = half of w13's rows, whatever w2 says

    monkeypatch.setattr(mg, "block_shards", old_block_shards)
    mv = sc.ExpertLayoutMover(device="cpu", mode="gpu", batch=N)
    why = sc.mover_selfcheck(mv, arenas, None)
    assert why is not None and "is invalid for input of size" in why, why


# ---- the construction ---------------------------------------------------------------------------------------------------------------
def test_build_cpu_arenas_places_one_matrix_experts(ml5_boot):
    from flliper.srt import formhp_construct as fc
    from flliper.srt.formhp_placement import TIER_CPU

    ex = _experts(seed=61)
    tables = types.SimpleNamespace(tier_of=[np.full(N, TIER_CPU, np.int32)], slot_of=[np.full(N, -1, np.int32)],
                                   cpu_row=[np.array([2, 0, 1], np.int32)], num_layers=1)
    arenas = fc.build_cpu_arenas(_Source(ex), tables)
    assert len(arenas[0]) == N
    for row, e in zip(arenas[0], (1, 2, 0)):                                     # indexed by cpu_row
        want = gc.cpu_rows(D, *ex[e])
        assert isinstance(row, gc.GroupedCpuRows) and row.shards == 1 and torch.equal(row.gu, want.gu) and torch.equal(row.down, want.down)
    # the dense reference of the construction computes the kind; the CPU kernel agrees with it
    ne = fc.NativeExpert(*ex[0])
    x = _x(3, seed=17)
    dense = fc.dense_expert_forward(ne, x)
    cpu = gc.expert_forward(gc.cpu_rows(D, *ex[0]), x, D)
    # dense squares fp32 matmuls (torch's BLAS order), the kernel its own FMA order: equal where no bf16 rounding edge is crossed
    rel = float((dense.double() - cpu.double()).norm() / cpu.double().norm())
    assert rel < 5e-3, rel
    blocks = fc.build_marlin_arenas(_Source(ex), types.SimpleNamespace(
        tier_of=[np.zeros(N, np.int32)], slot_of=[np.arange(N, dtype=np.int32)], cpu_row=[np.full(N, -1, np.int32)], num_layers=1), 0)
    ref = mg.native_to_marlin(D, ex, torch.bfloat16)
    for f in ref.fields():
        assert torch.equal(_bytes(getattr(blocks[0], f)), _bytes(getattr(ref, f))), f


# ---- the production wiring: store, heat, control and CPU rows on a world of one-matrix experts -------------------------------------
WL, WE, WK, WH, WI = 3, 12, 3, 128, 64


class _Ml5World:
    """Deterministic one-matrix MXFP4 experts behind the ``ExpertSource`` interface (the tiny world of WP11b with the Mistral kind)."""

    def __init__(self, seed=0):
        self.seed = seed

    def native_expert(self, layer, expert):
        from flliper.srt import formhp_construct as fc

        g = torch.Generator().manual_seed(self.seed * 100_003 + layer * 1009 + expert * 17)
        return fc.NativeExpert(None, gc.synthetic_record(D, WI, WH, g), gc.synthetic_record(D, WH, WI, g))

    def layer_done(self, layer):
        pass


def _wstream(rnd, layer, T):
    g = torch.Generator().manual_seed(7000 + rnd * 31 + layer)
    return (torch.randn(T, WH, generator=g) * 0.5).to(torch.bfloat16), torch.softmax(torch.randn(T, WK, generator=g), dim=1)


def _wdense(src, layer, h, ids, wt):
    from flliper.srt import formhp_construct as fc

    out = torch.zeros(h.shape[0], WH)
    x = h.float()
    for t in range(h.shape[0]):
        for j in range(ids.shape[1]):
            out[t] += wt[t, j] * fc.dense_expert_forward(src.native_expert(layer, int(ids[t, j])), x[t:t + 1])[0]
    return out


def _ml5_world(tmp_path, *, background, host_spare_rows=0):
    """The tiny three-rank world of WP11b on ONE-MATRIX experts through the production wiring (construct_host -> _wire_cascade): real Marlin arenas of the kind,
    real grouped-blk CPU rows, the real AVX2 engine behind the door, the swap mailbox. ``host_spare_rows``: unoccupied rows behind the host arena's residents (the
    distributor's free homes)."""
    import dataclasses

    from test_formhp_construct_wp11b import tiny_inputs

    from flliper.srt import formhp_construct as fc
    from flliper.srt.formhp_instruments import FormhpRoundCollector
    from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    boot = fc.solve_boot_plan(tiny_inputs(tmp_path, hidden=WH, top_k=WK, layers=WL, experts=WE, caps=(3072, 2304, 1536)))
    src = _Ml5World()
    gpu = {t: fc.MarlinArenas(fc.build_marlin_arenas(src, boot.tables, t)) for t in (TIER_HOST, TIER_PEER1, TIER_PEER2)}
    if host_spare_rows:
        for l, b in gpu[TIER_HOST].blocks.items():
            gpu[TIER_HOST].blocks[l] = dataclasses.replace(b, **{f: torch.cat([getattr(b, f), torch.zeros_like(getattr(b, f)[:host_spare_rows])], 0)
                                                                for f in b.fields()})
    cpu = fc.build_cpu_arenas(src, boot.tables)
    assert all(isinstance(e, gc.GroupedCpuRows) and e.shards == 1 for v in cpu.values() for e in v) and boot.capacity[TIER_CPU] == 3 + 3 * boot.buffer_rows
    engine = fc.Avx2CpuEngine(cpu, place=False)
    codec = sc.MarlinPayloadCodec.from_block(gpu[TIER_HOST].blocks[0])
    slots = 4
    mailbox = sc.SwapMailbox(torch.zeros(sc.SwapMailbox.bytes_needed(codec, slots), dtype=torch.uint8), codec, slots)
    settings = dataclasses.replace(
        sc.CascadeSettings(period_rounds=1, decay=0.5, hysteresis=0.1, min_gain=1.0, max_swaps_per_layer=3, min_observations=1,
                           slots_per_peer=slots, heat_dump=str(tmp_path / "heat.json"), heat_dump_every_s=0.0,
                           background=background, policy="decayed_lfu"),
        seed_gap_host_cpu=1.0, seed_gap_peer_cpu=1.0, seed_gap_host_peer=3.0, tune_every_s=0.0)
    world = fc.construct_in_process(
        boot, host_experts=fc.ReferenceMarlinExperts(gpu[TIER_HOST]),
        peer_experts={1: fc.ReferenceMarlinExperts(gpu[TIER_PEER1]), 2: fc.ReferenceMarlinExperts(gpu[TIER_PEER2])},
        cpu_engine=engine, door_rows=8, sub_chunk_rows=8, max_decode_rows=8, deadline_s=30.0, collector=FormhpRoundCollector(WL),
        swap_mailbox=mailbox, cascade=settings, swap_source=src)
    return boot, src, engine, world


def _ml5_run(world, src, hot, rounds):
    host = world.host.runtime
    worst = 0.0
    for _ in range(rounds):
        rnd = host.round_no
        for layer in range(WL):
            h, wt = _wstream(rnd, layer, 6)
            ids = torch.tensor([hot[layer]] * 6)
            out = host.moe_forward(layer, h, ids, wt)
            want = _wdense(src, layer, h, ids, wt)
            err = float((out.float() - want).norm() / want.norm())
            worst = max(worst, err)
            assert err < 0.02, (rnd, layer, err)            # a wrong slot / row / kind is an error of order 1
    return worst


def _ml5_hot(boot):
    from flliper.srt.formhp_placement import TIER_CPU, TIER_PEER1, TIER_PEER2

    tm0 = boot.tier_map()
    hot = {}
    for l in range(WL):
        cold = [e for e in range(WE) if int(tm0.tier_of[l, e]) == TIER_CPU]
        peer = [e for e in range(WE) if int(tm0.tier_of[l, e]) in (TIER_PEER1, TIER_PEER2)]
        hot[l] = [cold[0], cold[0], peer[0]]
    return tm0, hot


def _ml5_rows_hold_their_experts(src, engine, m):
    """Every CPU row holds the bytes of the expert the map names for it, as rows of the kind (a card expert that came down was converted by the format)."""
    from flliper.srt.formhp_placement import TIER_CPU

    n = 0
    for l in range(WL):
        for e in range(WE):
            if int(m.tier_of[l, e]) == TIER_CPU:
                row = engine.arenas[l][int(m.cpu_row[l, e])]
                ne = src.native_expert(l, e)
                want = gc.cpu_rows(D, ne.gate, ne.up, ne.down)
                assert torch.equal(row.gu.reshape(-1), want.gu.reshape(-1)) and torch.equal(row.down.reshape(-1), want.down.reshape(-1)), (l, e)
                assert k.fmt_word(row) == gc.FMT_WORD_1 and row.n_ff == WI
                n += 1
    return n


@pytest.mark.skipif(not k.cpu_has_avx2(), reason="needs avx2/fma/f16c for the CPU tier engine")
@pytest.mark.parametrize("background", [False, True])
def test_pair_cascade_exchanges_one_matrix_experts_between_cards_and_cpu_rows_with_exact_outputs(ml5_boot, tmp_path, background, caplog, monkeypatch):
    """The DATA PLANE of an exchange with the CPU tier on a world of one-matrix experts, through the production wiring: both boot self-checks pass ->
    ``pairs=all``; a hammered CPU expert climbs onto the host card (CPU rows -> arena by the format's converters), its victim lands in a CPU row (arena ->
    CPU rows) and is computed there by the CPU door with the kind's kernel; every round equals the dense reference; the three maps agree. The planner here
    is the pair cascade (``FLLIPER_FORMHP_CENTRAL_PLACE=0``, as the nine files that pin it): all cards of this world are full, and the ONE distributor only moves
    into free rows (its case is the next test). What the K/V ladder's executor asks of the host (formhp_kv_elastic.build_for_host: swap store, heat, control,
    CPU rows) is this wiring."""
    import logging

    from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    monkeypatch.setenv("FLLIPER_FORMHP_CENTRAL_PLACE", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_PLACE_COST_ON", "0")          # the strict 5090 > 3080 > CPU order (as test_formhp_swap_lfu_1026)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_LFU_NOISE_Z", "0")
    caplog.set_level(logging.INFO)
    boot, src, engine, world = _ml5_world(tmp_path, background=background)
    world.start_peers()
    parts = world.host
    drv = parts.driver
    try:
        msgs = [r.getMessage() for r in caplog.records]
        assert not any("self-check failed" in m for m in msgs), [m for m in msgs if "self-check" in m]
        assert parts.executor.cfg.class_pairs == sc.ALL_CLASS_PAIRS                    # the Soll line: pairs=all
        assert any("FORMHP-SWAP cascade ON: pairs=all (host<->peer, host<->cpu, peer<->cpu)" in m for m in msgs)
        # the ladder's four things on this host
        assert drv.store is not None and drv.store.cpu is engine.arenas and hasattr(parts.executor, "heat") and parts.control is not None
        tm0, hot = _ml5_hot(boot)
        tmh = world.tier_maps["host"]
        worst = 0.0
        for _ in range(80):
            worst = max(worst, _ml5_run(world, src, hot, 1))
            if drv.state == drv.IDLE and all(int(tmh.tier_of[l, hot[l][0]]) == TIER_HOST for l in range(WL)):
                break
        worst = max(worst, _ml5_run(world, src, hot, 2))
        assert drv.disabled is None, drv.disabled
        assert "the swap cascade is disabled" not in "\n".join(r.getMessage() for r in caplog.records)
        routes = parts.executor.stats.by_route
        assert any(TIER_CPU in (a, b) for a, b in routes) and any(TIER_HOST in (a, b) for a, b in routes), (routes, dict(drv.skips), drv.jobs_done, drv.state)
        m = world.tier_maps
        for r in ("peer1", "peer2"):
            assert torch.equal(m["host"].tier_of, m[r].tier_of) and torch.equal(m["host"].cpu_row, m[r].cpu_row)
        for l in range(WL):
            assert int(m["host"].tier_of[l, hot[l][0]]) == TIER_HOST, l               # the hot CPU expert reached the host card
        for t in (TIER_HOST, TIER_PEER1, TIER_PEER2, TIER_CPU):
            assert int((m["host"].tier_of == t).sum()) == int((tm0.tier_of == t).sum())
        assert _ml5_rows_hold_their_experts(src, engine, m["host"]) == 3 * WL
        jobs = [r.getMessage() for r in caplog.records if "FORMHP-SWAP job=" in r.getMessage()]
        assert jobs and any("host<->cpu=" in j for j in jobs), jobs[:2]
        assert worst < 0.02
    finally:
        world.close()
        drv.close()
        engine.close()
    assert not world.errors, world.errors
@pytest.mark.skipif(not k.cpu_has_avx2(), reason="needs avx2/fma/f16c for the CPU tier engine")
def test_the_one_distributor_plans_on_three_cards_and_brings_a_cpu_expert_into_a_free_host_row(ml5_boot, tmp_path, caplog, monkeypatch):
    """nemochonk-1219 (e2). Device boot 19.12.2026 (three cards, no V100): ``FORMHP-CENTRAL STATS plans=235 ... skip_unknown_tier=235 ... jobs=0`` -- the ONE
    distributor (the production planner, default ON) took its 3080 stage from the LEND chain, which is empty by its own rule without a V100 room job; every plan
    ended before it began and no expert moved for the whole boot. With ``central_chain`` it plans the three cards: here the host arena has ONE unoccupied row per
    layer and the hammered CPU expert of every layer is brought into it by a 'place' job (CPU rows -> arena through the
    kind's converters); every round equals the dense reference. MUTANT: the lend chain as the distributor's stages -> skip_unknown_tier at every plan, no job."""
    import logging

    from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    monkeypatch.setenv("FLLIPER_FORMHP_PLACE_COST_ON", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_LFU_NOISE_Z", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_CENTRAL_EVERY_MS", "0")       # every boundary plans, inline (the window and the plan thread have their own tests)
    monkeypatch.setenv("FLLIPER_FORMHP_CENTRAL_PLACE", "1")          # nine test files pin "0" at IMPORT (os.environ.setdefault): this test is the ON case
    monkeypatch.setenv("FLLIPER_FORMHP_CENTRAL_THREAD", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_CENTRAL_DUTY", "1.0")
    caplog.set_level(logging.INFO)
    for k_ in list(sc.CENTRAL):
        sc.CENTRAL[k_] = 0
    boot, src, engine, world = _ml5_world(tmp_path, background=False, host_spare_rows=1)
    world.start_peers()
    parts = world.host
    drv = parts.driver
    try:
        assert sc.central_place_on()
        ch = sc.CascadeSwapDriver.central_chain(drv)
        assert tuple(sorted(ch.t3080)) == (1, 2) and tuple(ch.v100) == () and sc.CascadeSwapDriver.lend_chain(drv).t3080 == ()
        tm0, hot = _ml5_hot(boot)
        tmh = world.tier_maps["host"]
        n_host0 = [int((tm0.tier_of[l] == TIER_HOST).sum()) for l in range(WL)]
        for _ in range(60):
            _ml5_run(world, src, hot, 1)
            if drv.state == drv.IDLE and all(int((tmh.tier_of[l] == TIER_HOST).sum()) == n_host0[l] + 1 for l in range(WL)):
                break
        _ml5_run(world, src, hot, 2)
        C = {k_: v for k_, v in sc.CENTRAL.items() if v}
        assert drv.disabled is None, drv.disabled
        assert C.get("plans", 0) > 0 and C.get("skip_unknown_tier", 0) == 0 and C.get("jobs", 0) >= 1, C
        m = world.tier_maps
        for r in ("peer1", "peer2"):
            assert torch.equal(m["host"].tier_of, m[r].tier_of) and torch.equal(m["host"].cpu_row, m[r].cpu_row)
        for l in range(WL):
            # ONE CPU expert of the layer (the hottest by the plan's heat) sits in the host arena's free row now and is served from the card
            up = [e for e in range(WE) if int(tm0.tier_of[l, e]) == TIER_CPU and int(m["host"].tier_of[l, e]) == TIER_HOST]
            assert len(up) == 1 and int(m["host"].slot_of[l, up[0]]) == n_host0[l], (l, up, C)
            assert int((m["host"].tier_of[l] == TIER_HOST).sum()) == n_host0[l] + 1
            assert int((m["host"].tier_of[l] == TIER_CPU).sum()) == int((tm0.tier_of[l] == TIER_CPU).sum()) - 1
        assert _ml5_rows_hold_their_experts(src, engine, m["host"]) == 2 * WL
        # the cards are full now: the Soll's descents to the CPU are no decode target of the distributor (formhp-central-1118: "the CPU is no decode
        # target") -- steps without a wave, by name; an exchange with the CPU stage is the pair cascade's job (the test above) or the K/V machine's demotion
        assert C.get("no_wave", 0) >= 1, C
        # MUTANT: the distributor on the lend chain (the tree before): nothing is planned
        for k_ in list(sc.CENTRAL):
            sc.CENTRAL[k_] = 0
        monkeypatch.setattr(sc.CascadeSwapDriver, "central_chain", lambda self: sc.CascadeSwapDriver.lend_chain(self))
        _ml5_run(world, src, hot, 3)
        assert sc.CENTRAL["plans"] >= 1 and sc.CENTRAL["skip_unknown_tier"] == sc.CENTRAL["plans"] and sc.CENTRAL["jobs"] == 0, dict(sc.CENTRAL)
    finally:
        world.close()
        drv.close()
        engine.close()
    assert not world.errors, world.errors


# ---- nemochonk-1219 (e3): the tier module's Marlin repack per expert, over the checkpoint-format bytes -----------------------------
class _Layer(torch.nn.Module):
    """A tier module as CompressedTensorsW4A16Mxfp4MoE leaves it for the repack (the fused names, raw E8M0 bytes as uint8)."""

    def __init__(self, experts, shards):
        super().__init__()
        cat = (lambda g, u: torch.cat([g.codes, u.codes], 0)) if shards == 2 else (lambda g, u: u.codes)
        scat = (lambda g, u: torch.cat([g.scales.view(torch.uint8), u.scales.view(torch.uint8)], 0)) if shards == 2 else \
            (lambda g, u: u.scales.view(torch.uint8))
        self.w13_weight = torch.nn.Parameter(torch.stack([cat(g, u) for g, u, _d in experts]).contiguous(), requires_grad=False)
        self.w2_weight = torch.nn.Parameter(torch.stack([d.codes for _g, _u, d in experts]).contiguous(), requires_grad=False)
        self.w13_weight_scale = torch.nn.Parameter(torch.stack([scat(g, u) for g, u, _d in experts]).contiguous(), requires_grad=False)
        self.w2_weight_scale = torch.nn.Parameter(torch.stack([d.scales.view(torch.uint8) for _g, _u, d in experts]).contiguous(),
                                                  requires_grad=False)
        self.orig_dtype = torch.bfloat16


@pytest.mark.parametrize("shards", [1, 2])
def test_mxfp4_inplace_repack_gives_the_stock_bytes_in_the_same_storage(monkeypatch, shards):
    """Device boot 19.12.: 'FORMHP-VRAMLEDGER OOM rank=1 ... tried 322 MiB with 149 MiB free ... OOM-STACK marlin_utils_fp4.py:382 _repack_weight <
    prepare_moe_mxfp4_layer_for_marlin' -- the stock repack holds input + list + stack of a field. The in-place form gives the SAME bytes (and the bytes
    of the format's own arena: native_to_marlin), in the storage the fields were born in, with the Parameter objects kept."""
    from flliper.srt.layers.quantization import marlin_utils_fp4 as mf

    def ref_repack(b_q_weight, perm, size_k, size_n, num_bits):
        return mgb._ref_repack(b_q_weight, perm, size_k, size_n, num_bits)

    monkeypatch.setattr(mf, "gptq_marlin_repack", ref_repack, raising=False)
    monkeypatch.setattr(mf, "marlin_make_workspace", lambda dev, n: torch.zeros(4, dtype=torch.int32))
    g = torch.Generator().manual_seed(71)
    if shards == 2:
        ex = [(gc.synthetic_record(D, I, H, g), gc.synthetic_record(D, I, H, g), gc.synthetic_record(D, H, I, g)) for _ in range(N)]
    else:
        ex = _experts(seed=71)
    stock, inpl = _Layer(ex, shards), _Layer(ex, shards)
    mf.prepare_moe_mxfp4_layer_for_marlin(stock, num_w13_shards=shards)
    names = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
    before = {n: (getattr(inpl, n), int(getattr(inpl, n).data_ptr())) for n in names}
    mf.prepare_moe_mxfp4_layer_for_marlin_inplace(inpl, num_w13_shards=shards, reuse_storage=True)
    ref = mg.native_to_marlin(D, ex, torch.bfloat16)
    for n, f in zip(names, ("w13", "w2", "s13", "s2")):
        a, b = getattr(stock, n).data, getattr(inpl, n).data
        assert a.dtype == b.dtype and tuple(a.shape) == tuple(b.shape), (n, a.dtype, b.dtype, a.shape, b.shape)
        assert torch.equal(_bytes(a), _bytes(b)), n
        assert torch.equal(_bytes(b), _bytes(getattr(ref, f))), n                      # = the arena the format's converters build
        assert getattr(inpl, n) is before[n][0] and int(b.data_ptr()) == before[n][1], n   # the same Parameter, the same storage
    # without reuse_storage: one fresh output per field, the same bytes
    fresh = _Layer(ex, shards)
    ptr0 = int(fresh.w13_weight.data_ptr())
    mf.prepare_moe_mxfp4_layer_for_marlin_inplace(fresh, num_w13_shards=shards, reuse_storage=False)
    assert int(fresh.w13_weight.data_ptr()) != ptr0
    for n in names:
        assert torch.equal(_bytes(getattr(fresh, n).data), _bytes(getattr(stock, n).data)), n
    # a host module born with VA tail rows (formhp_va_head): the tail is never read or written, the real rows are the stock bytes
    va = _Layer(ex, shards)
    va._formhp_va_rows = 1
    tail = {n: getattr(va, n).data[N - 1].clone() for n in names}
    mf.prepare_moe_mxfp4_layer_for_marlin_inplace(va, num_w13_shards=shards, reuse_storage=True)
    for n in names:
        assert torch.equal(_bytes(getattr(va, n).data[:N - 1]), _bytes(getattr(stock, n).data[:N - 1])), n
        assert torch.equal(_bytes(getattr(va, n).data[N - 1]), _bytes(tail[n])), n


# ---- nemochonk-1219 (e4): the Marlin form file of a format that is not the line format ---------------------------------------------
def test_marlin_form_file_of_one_matrix_experts_holds_the_arena_records_under_its_own_name(ml5_boot, tmp_path, caplog, monkeypatch):
    """Device boots 19.12. (every Mistral boot): 'FORMHP-FORMSTORE host marlin not attached: no Marlin form file .../marlin-nvfp4-v1.bin' -- the host asked for
    the LINE format's file and the builder (build_marlin) reads NVFP4 projections only. Now the form is named after the boot's format, and
    build_marlin_format builds its file through the format layer: each record is the swap codec's payload of the expert's arena slot."""
    import zlib

    from flliper.srt import formhp_expert_format as ef
    from flliper.srt.layers.moe import formhp_formstore as FS
    from flliper.srt.layers.moe import formhp_formstore_build as FB
    from flliper.srt.layers.moe import formhp_swap_cascade as scd

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "params.json").write_text('{"dim": 64, "moe": {"num_experts": 5}}')
    fmt = ef.current()
    form = FS.marlin_form(fmt.name, fmt.descriptor.key)
    assert form == FB.marlin_form_of_boot() and form.startswith("marlin-") and form != FS.FORM_MARLIN and "/" not in form
    assert FS.marlin_form("nvfp4", "whatever") == FS.FORM_MARLIN == FS.marlin_form()          # the line format keeps the name every file has
    L_all, layers = 2, [_experts(seed=31), _experts(seed=32)]

    class Src:
        def native_expert(self, layer, e):
            from flliper.srt.formhp_construct import NativeExpert

            return NativeExpert(*layers[int(layer)][int(e)])

    lines = []
    path = FB.build_marlin_format(str(ckpt), "cpu", None, None, verify_cpu=2, threads=2, batch=2, source=Src(), n_layers=L_all, n_experts=N,
                                  log=lines.append)
    assert path == FS.default_path(str(ckpt), form) and os.path.exists(path) and not os.path.exists(path + ".part")
    assert any("byte-equal to the CPU conversion" in s for s in lines) and any("complete=True" in s for s in lines)
    # the record layout the HOST opens it with (formhp_construct._attach_host_marlin_formstore: the mailbox codec of the boot's arena block)
    ref = [mg.native_to_marlin(D, layers[l], torch.bfloat16) for l in range(L_all)]
    codec = scd.MarlinPayloadCodec.from_block(ref[0])
    nb = int(codec.nbytes)
    table, rb, stride = FS.record_layout({"payload": ((nb,), torch.uint8)})
    geo = {"payload_bytes": nb, "fields": [list(map(str, d)) for d in codec.describe()]}
    hdr = FS.read_header(path)
    fp = FS.checkpoint_fingerprint(str(ckpt))
    assert FS.check_header(hdr, form, geo, table, fp) is None
    assert FS.check_header(hdr, FS.FORM_MARLIN, geo, table, fp) is not None                    # never opened as the line format's file
    assert FS.check_header(hdr, form, geo, table, "another-checkpoint") is not None
    assert hdr["n_layers"] == L_all and hdr["n_experts"] == N and hdr["complete"] is True
    raw = open(path, "rb").read()
    crc = np.frombuffer(raw, dtype=np.uint32, count=L_all * N, offset=int(hdr["crc_off"]))
    for l in range(L_all):
        for e in range(N):
            off = int(hdr["data_off"]) + (l * N + e) * stride
            rec = torch.frombuffer(bytearray(raw[off:off + stride]), dtype=torch.uint8)
            assert int(crc[l * N + e]) == zlib.crc32(raw[off:off + rb]) & 0xFFFFFFFF
            got, exact = codec.unpack(rec[:nb])
            for f in codec.fields:
                assert torch.equal(_bytes(got[f]), _bytes(getattr(ref[l], f)[e:e + 1])), (l, e, f)
            assert all(np.isnan(x) for x in exact)                                              # MXFP4 has no exact global scale
    # the store itself serves the records (the ring the hand-back and the buffer swap read)
    said = []
    store = FS.FormStore(path, 8, form=form, geometry=geo, fields=table, fingerprint=fp, readers=2, log=said.append)
    try:
        rec = store.get(1, 2)
        assert rec is not None, said
        got, _ = codec.unpack(rec[:nb])
        assert torch.equal(_bytes(got["w13"]), _bytes(ref[1].w13[2:3])) and torch.equal(_bytes(got["s2"]), _bytes(ref[1].s2[2:3]))
        assert store.get(1, N) is None                                                         # no such expert: not served
    finally:
        close = getattr(store, "close", None)
        if callable(close):
            close()
    # the HOST's attach (formhp_construct._attach_host_marlin_formstore) opens THIS file with the boot's mailbox codec ...
    import logging

    from flliper.srt import formhp_construct as fc

    monkeypatch.setenv("FLLIPER_FORMHP_FORMSTORE_HOST_MARLIN_MIB", "8")
    drv, box = types.SimpleNamespace(), types.SimpleNamespace(codec=codec, path="")
    with caplog.at_level(logging.INFO):
        fc._attach_host_marlin_formstore(drv, box, str(ckpt))
    assert drv.form_marlin is not None and drv.form_marlin_args["form"] == form and drv.form_marlin_args["path"] == path, caplog.text[-600:]
    rec = drv.form_marlin.get(0, 1)
    got, _ = codec.unpack(rec[:nb])
    assert torch.equal(_bytes(got["w2"]), _bytes(ref[0].w2[1:2]))
    close = getattr(drv.form_marlin, "close", None)
    if callable(close):
        close()
    # ... and the mutant of before (the line format's name whatever the boot's format is) finds no file: the boot line of every Mistral boot
    caplog.clear()
    monkeypatch.setattr(FS, "marlin_form", lambda *a, **k: FS.FORM_MARLIN)
    drv2 = types.SimpleNamespace()
    with caplog.at_level(logging.INFO):
        fc._attach_host_marlin_formstore(drv2, box, str(ckpt))
    assert drv2.form_marlin is None and "host marlin not attached: no Marlin form file" in caplog.text and "marlin-nvfp4-v" in caplog.text
    monkeypatch.undo()
    # the line format is refused by name (its builder is build_marlin, its file marlin-nvfp4)
    with pytest.raises(FS.FormStoreError, match="line format"):
        old = EN._CURRENT
        try:
            E.set_current(E.FORMATS["nvfp4"]) if "nvfp4" in getattr(E, "FORMATS", {}) else pytest.skip("no nvfp4 entry")
            FB.build_marlin_format(str(ckpt), "cpu", str(tmp_path / "x.bin"), source=Src(), n_layers=1, n_experts=N, log=lambda s: None)
        finally:
            EN._CURRENT = old


def test_checkpoint_fingerprint_of_a_config_json_checkpoint_is_unchanged_and_params_json_counts(tmp_path):
    from flliper.srt.layers.moe import formhp_formstore as FS

    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    (a / "config.json").write_text('{"x": 1}')
    fa = FS.checkpoint_fingerprint(str(a))
    (a / "params.json").write_text('{"y": 2}')                    # a config.json checkpoint: params.json changes nothing (every built file stays valid)
    assert FS.checkpoint_fingerprint(str(a)) == fa
    (b / "params.json").write_text('{"y": 2}')
    fb = FS.checkpoint_fingerprint(str(b))
    (b / "params.json").write_text('{"y": 3}')
    assert FS.checkpoint_fingerprint(str(b)) != fb


# ---- nemochonk-1219 (e5): ONE checkpoint identity for both checkpoint layouts ------------------------------------------------------
def _hf_dir(p):
    p.mkdir()
    (p / "config.json").write_text('{"model_type": "x", "num_experts": 4}')
    (p / "model-00001-of-00001.safetensors").write_bytes(b"s" * 64)
    (p / "model.safetensors.index.json").write_text('{"weight_map": {"a": "model-00001-of-00001.safetensors"}}')
    return p


def _mistral_dir(p):
    p.mkdir()
    (p / "params.json").write_text('{"dim": 64, "moe": {"num_experts": 4}}')
    (p / "consolidated-00001-of-00001.safetensors").write_bytes(b"s" * 64)
    (p / "consolidated.safetensors.index.json").write_text('{"weight_map": {"a": "consolidated-00001-of-00001.safetensors"}}')
    return p


def test_a_hugging_face_checkpoint_keeps_every_key_bit_for_bit(tmp_path):
    """The stores written so far (Qwen: formhp-boot-measure.json, formhp-tier-cost.json, the VRAM ledger, 303 G of CPU tier store) are
    keyed by these functions: their values for a directory with config.json / model.safetensors.index.json are the OLD recipes',
    computed here by hand -- whatever else lies beside the two files."""
    import hashlib
    import json

    from flliper.srt import formhp_boot_measure as fbm
    from flliper.srt import formhp_tier_cost as tc
    from flliper.srt.layers.moe import formhp_cpu_store as cs

    d = _hf_dir(tmp_path / "hf")

    def old_fp():
        h = hashlib.sha256()
        for name in ("config.json", "model.safetensors.index.json"):
            h.update((d / name).read_bytes())
        return h.hexdigest()[:16]

    def old_key(extra=""):
        h = hashlib.sha1()
        h.update(cs.layout().encode())
        h.update(extra.encode())
        raw = (d / "model.safetensors.index.json").read_bytes()
        h.update(raw)
        for s in sorted(set(json.loads(raw)["weight_map"].values())):
            st = os.stat(d / s)
            h.update(f"{s}:{st.st_size}:{st.st_mtime_ns};".encode())
        return h.hexdigest()[:24]

    fp, key = old_fp(), old_key("x")
    assert fbm.model_fingerprint(str(d)) == fp == tc.model_fingerprint(str(d))
    assert cs.model_key(str(d), "x") == key
    # Mistral-layout files BESIDE the Hugging Face ones change nothing
    (d / "params.json").write_text('{"dim": 1}')
    (d / "consolidated.safetensors.index.json").write_text('{"weight_map": {}}')
    assert fbm.model_fingerprint(str(d)) == fp == tc.model_fingerprint(str(d)) and cs.model_key(str(d), "x") == key
    assert fbm.identity_files(str(d)) == (str(d / "config.json"), str(d / "model.safetensors.index.json"))
    # ... and one of the two alone is read as before (the old loop took whichever exists)
    only = tmp_path / "only"
    only.mkdir()
    (only / "model.safetensors.index.json").write_text('{"weight_map": {}}')
    (only / "params.json").write_text('{"dim": 1}')
    assert fbm.model_fingerprint(str(only)) == hashlib.sha256((only / "model.safetensors.index.json").read_bytes()).hexdigest()[:16]


def test_a_mistral_checkpoint_has_an_identity_in_every_store(tmp_path, ml5_boot):
    """Device 19.12. (run B): 'no FORMHP-TIER-COST key (no checkpoint dir)', VRAM ledger 'key nomodel/32607-20480-20480MiB/...',
    and formhp_cpu_store.model_key opened 'model.safetensors.index.json' of a checkpoint that has 'consolidated.safetensors.index.json'."""
    from flliper.srt import formhp_boot_measure as fbm
    from flliper.srt import formhp_tier_cost as tc
    from flliper.srt import formhp_vram_ledger as vl
    from flliper.srt.layers.moe import formhp_cpu_store as cs

    d = _mistral_dir(tmp_path / "ml5")
    fp = fbm.model_fingerprint(str(d))
    assert len(fp) == 16 and fp == tc.model_fingerprint(str(d))
    assert tc.plan_key(str(d), (32607, 20480, 20480))                                   # the cost recorder gets its key (recorder_for)
    assert not vl.form_key(fp, (32607, 20480, 20480), 8).startswith("nomodel/")
    assert fbm.index_file(str(d)).endswith("consolidated.safetensors.index.json")
    key = cs.model_key(str(d))
    assert len(key) == 24
    # the identity follows the checkpoint: another description, another shard
    (d / "params.json").write_text('{"dim": 65, "moe": {"num_experts": 4}}')
    assert fbm.model_fingerprint(str(d)) != fp and cs.model_key(str(d)) == key          # the store keys by index + shards, as ever
    (d / "consolidated-00001-of-00001.safetensors").write_bytes(b"s" * 65)
    assert cs.model_key(str(d)) != key
    # a directory with neither layout: no identity (the callers' "no checkpoint dir"), as before
    e = tmp_path / "empty"
    e.mkdir()
    assert fbm.model_fingerprint(str(e)) == "" and tc.plan_key(str(e), (1,)) == "" and fbm.identity_files(str(e)) == ()
    with pytest.raises(OSError):
        cs.model_key(str(e))


# ---- nemochonk-1219 (e6): the check of a finished form file, and a partial build ---------------------------------------------------
def test_form_file_check_passes_the_built_file_and_names_every_way_it_can_be_wrong(ml5_boot, tmp_path):
    """Before a server may open a form file: header, exact size, and records read from the FILE against the checkpoint's experts
    converted anew, byte for byte. A partial build (a time probe) is never a file a server opens."""
    import shutil
    import zlib

    from flliper.srt import formhp_expert_format as ef
    from flliper.srt.layers.moe import formhp_formstore as FS
    from flliper.srt.layers.moe import formhp_formstore_build as FB

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "params.json").write_text('{"dim": 64, "moe": {"num_experts": 5}}')
    L_all, layers = 2, [_experts(seed=41), _experts(seed=42)]

    class Src:
        def native_expert(self, layer, e):
            from flliper.srt.formhp_construct import NativeExpert

            return NativeExpert(*layers[int(layer)][int(e)])

    kw = dict(source=Src(), n_layers=L_all, n_experts=N, log=lambda s: None)
    path = FB.build_marlin_format(str(ckpt), "cpu", None, None, verify_cpu=2, threads=2, batch=2, **kw)
    ok, text = FB.verify_marlin_format(str(ckpt), "cpu", samples=64, crc="all", **kw)
    assert ok and f"{L_all * N} records over {L_all} layers byte-equal" in text and "every record's crc32 checked (6)" in text, text
    hdr = FS.read_header(path)
    assert os.path.getsize(path) == FB.expected_file_bytes(hdr) == int(hdr["data_off"]) + L_all * N * int(hdr["stride"])
    stride, rb, off0 = int(hdr["stride"]), int(hdr["record_bytes"]), int(hdr["data_off"])

    def copy(name):
        q = str(tmp_path / name)
        shutil.copyfile(path, q)
        return q

    # (1) one flipped byte in a record: the crc names it
    q = copy("flip.bin")
    with open(q, "r+b") as f:
        f.seek(off0 + (1 * N + 1) * stride + 1000)
        b = f.read(1)
        f.seek(-1, 1)
        f.write(bytes([b[0] ^ 0x10]))
    ok, text = FB.verify_marlin_format(str(ckpt), "cpu", path=q, **kw)
    assert not ok and "crc of record (layer 1, expert 1)" in text, text
    # (2) a record that is CONSISTENT (its crc fits) but is another expert's: only the comparison with the checkpoint finds it
    q = copy("swapped.bin")
    with open(q, "r+b") as f:
        f.seek(off0 + 0 * stride)
        other = f.read(stride)
        f.seek(off0 + (1 * N + 2) * stride)
        f.write(other)
        f.seek(int(hdr["crc_off"]) + (1 * N + 2) * 4)
        f.write(int(zlib.crc32(other[:rb]) & 0xFFFFFFFF).to_bytes(4, "little"))
    ok, text = FB.verify_marlin_format(str(ckpt), "cpu", path=q, **kw)
    assert not ok and "record (layer 1, expert 2) differs from the checkpoint's expert" in text and "NOT a file a server may open" in text, text
    # (3) a truncated file
    q = copy("short.bin")
    os.truncate(q, os.path.getsize(q) - stride)
    ok, text = FB.verify_marlin_format(str(ckpt), "cpu", path=q, **kw)
    assert not ok and "the header's records end at" in text, text
    # (4) a PARTIAL build (one layer of two, a time probe): complete=false -- the check refuses it and the store does not open it
    part = FB.build_marlin_format(str(ckpt), "cpu", str(tmp_path / "part.bin"), [0], verify_cpu=1, threads=2, batch=2, **kw)
    assert FS.read_header(part)["complete"] is False
    ok, text = FB.verify_marlin_format(str(ckpt), "cpu", path=part, **kw)
    assert not ok and "did not finish" in text, text
    fmt = ef.current()
    form, codec, nb, table, _rb, _st = FB._format_record(fmt, Src(), 0)
    with pytest.raises(FS.FormStoreError, match="did not finish"):
        FS.FormStore(part, 8, form=form, geometry=FB.marlin_geometry(codec), fields=table, fingerprint=FS.checkpoint_fingerprint(str(ckpt)))
    # (5) the file of ANOTHER checkpoint (its description changed): the fingerprint
    (ckpt / "params.json").write_text('{"dim": 65, "moe": {"num_experts": 5}}')
    ok, text = FB.verify_marlin_format(str(ckpt), "cpu", path=path, **kw)
    assert not ok and "checkpoint fingerprint" in text, text
    # (6) no file
    ok, text = FB.verify_marlin_format(str(ckpt), "cpu", path=str(tmp_path / "none.bin"), **kw)
    assert not ok and "no such file" in text


# ---- nemochonk-1219 (e7): the prefill chain ends on a boot without the K/V-elastic executor ----------------------------------------
class _Mode:
    def __init__(self, decode):
        self._d = bool(decode)

    def is_decode(self):
        return self._d


@pytest.fixture
def chain():
    from flliper.srt import formhp_chunk_fit as cf

    old_chain, old_wait = dict(cf._CHAIN), cf._STAGE.get("pf_wait")
    cf._CHAIN.update(open=False, t0=None, r0=None, listeners=[])
    yield cf
    cf._CHAIN.clear()
    cf._CHAIN.update(old_chain)
    cf._STAGE["pf_wait"] = old_wait


def test_the_prefill_chain_ends_without_a_kv_elastic_executor(chain):
    """Device 19.12.: 'FORMHP-BUFSWAP ticks=2544 plans=0 ... prefill_skips=2544' -- every tick of every phase a prefill skip.
    The sizing of a prefill pass opens the chain; its end was computed only behind handback_tick's executor guard, and Mistral Large 5
    boots without the K/V-elastic executor. The buffer swap's own predicate (BufSwapHost._in_prefill -> _prefill_open) follows the chain."""
    from flliper.srt import formhp_scheduler_hooks as sh
    from flliper.srt.layers.moe import formhp_bufswap_exec as bx

    cf = chain
    ends = []
    cf.add_chain_end_listener(lambda: ends.append(1))
    sched = types.SimpleNamespace(_formhp_chunk_fit=object(), waiting_queue=[], chunked_req=None, last_batch=None)
    host = types.SimpleNamespace(drv=types.SimpleNamespace(_run_tick=False))
    in_prefill = lambda: bx.BufSwapHost._in_prefill(host)  # noqa: E731

    # a prefill pass is sized (chunk_fit_width does this for every pass, with or without an executor): the chain is open
    cf.note_prefill_chain_open(None)
    cf.note_prefill_waiting(True)
    assert cf.prefill_chain_open() and in_prefill()
    # (1) the prompt is still being prefilled (a chunked request, the last batch was a prefill chunk): open, no switching
    sched.chunked_req, sched.last_batch = object(), types.SimpleNamespace(forward_mode=_Mode(False))
    assert sh.handback_tick(sched, None) is None
    assert cf.prefill_chain_open() and in_prefill() and not ends and cf._STAGE["pf_wait"] is True
    # (2) its last chunk ran, nothing waits: the chain ENDS at this tick (once), the staging's "a prefill waits" with it
    sched.chunked_req = None
    assert sh.handback_tick(sched, None) is None
    assert not cf.prefill_chain_open() and not in_prefill() and ends == [1] and cf._STAGE["pf_wait"] is False
    assert sh.handback_tick(sched, None) is None and ends == [1]                      # a closed chain ends no second time
    # (3) a DECODE (or verify) round is no prefill: a prompt waits in the queue, but a decode round ran -- the chain ends
    cf.note_prefill_chain_open(None)
    sched.waiting_queue, sched.last_batch = [object()], types.SimpleNamespace(forward_mode=_Mode(True))
    assert sh.chain_tick_without_executor(sched) is True
    assert not cf.prefill_chain_open() and not in_prefill() and ends == [1, 1]
    # (4) a tick of the decode RUN is decode whatever the chain says (the Qwen path, unchanged)
    cf.note_prefill_chain_open(None)
    host.drv._run_tick = True
    assert cf.prefill_chain_open() and not in_prefill()
    host.drv._run_tick = False
    # (5) a scheduler without the Form B chunk fit: nothing is read, nothing ends (as before)
    assert sh.handback_tick(types.SimpleNamespace(), None) is None and cf.prefill_chain_open()
    # the boot's evidence line counts what ended the chains
    c = sh.CHAIN_NOEX
    assert c["ends"] >= 2 and c["by_decode"] >= 1 and c["by_no_prefill"] >= 1 and c["open_ticks"] >= 3 and c["ticks"] >= c["open_ticks"]


def test_mutant_the_executor_guard_of_before_keeps_the_chain_open_for_ever(chain, monkeypatch):
    from flliper.srt import formhp_scheduler_hooks as sh

    cf = chain
    monkeypatch.setattr(sh, "chain_tick_without_executor", lambda self: False)        # = `if _fit is None or ex is None: return None`
    sched = types.SimpleNamespace(_formhp_chunk_fit=object(), waiting_queue=[], chunked_req=None,
                                  last_batch=types.SimpleNamespace(forward_mode=_Mode(True)))
    cf.note_prefill_chain_open(None)
    for _ in range(2544):
        sh.handback_tick(sched, None)
    assert cf.prefill_chain_open()                                                    # the device line: prefill_skips == ticks


# ---- nemochonk-1219 (e8): expert fields with a block-scale dtype the CUDA foreach-copy kernel does not carry ------------------------
E8M0 = torch.float8_e8m0fnu


@pytest.fixture
def cuda_foreach_kernel(monkeypatch):
    """torch._foreach_copy_ as the CARD answers it (device 19.12.2026, torch 2.11): no kernel for float8_e8m0fnu. On the
    CPU the call goes through, so a CPU test of the real dtype needs the card's refusal put in front of the real function."""
    real = torch._foreach_copy_
    seen = {"calls": 0, "e8m0": 0}

    def fake(dsts, srcs, non_blocking=False):
        seen["calls"] += 1
        if any(t.dtype == E8M0 for t in list(dsts) + list(srcs)):
            seen["e8m0"] += 1
            raise NotImplementedError('"foreach_tensor_copy" not implemented for \'Float8_e8m0fnu\'')
        return real(dsts, srcs, non_blocking=non_blocking)

    monkeypatch.setattr(torch, "_foreach_copy_", fake)
    return seen


def test_expert_fields_with_e8m0_scales_copy_as_their_bytes_in_one_call(cuda_foreach_kernel):
    from flliper.srt.layers.moe import formhp_swap_cascade as scd
    from flliper.srt.layers.moe import formhp_swap_codec as cdc

    assert E8M0 in cdc.NO_FOREACH_DTYPES and torch.float8_e4m3fn not in cdc.NO_FOREACH_DTYPES   # NVFP4's scale dtype is left as it was
    g = torch.Generator().manual_seed(5)
    src = [torch.randint(0, 2 ** 31 - 1, (1, 6, 8), dtype=torch.int32, generator=g),
           torch.randint(0, 256, (1, 3, 16), dtype=torch.uint8, generator=g).view(E8M0),
           torch.randint(0, 256, (1, 16, 3), dtype=torch.uint8, generator=g).view(E8M0).transpose(1, 2)]   # a strided view too
    for fn in (cdc.copy_pairs, scd._copy_pairs):                                  # the cascade's pack / land helper IS the one copy
        dst = [torch.zeros(tuple(t.shape), dtype=t.dtype) for t in src]
        fn(dst, src, non_blocking=True)
        for a, b in zip(dst, src):
            assert a.dtype == b.dtype and torch.equal(_bytes(a), _bytes(b))
    assert cuda_foreach_kernel["e8m0"] == 0 and cuda_foreach_kernel["calls"] == 2   # ONE torch call per copy, none carries the dtype
    cdc.copy_pairs([], [])                                                          # nothing to copy: no call
    assert cuda_foreach_kernel["calls"] == 2
    # the mutant of before: the fields handed to the kernel as they are -- the device's error
    with pytest.raises(NotImplementedError, match="Float8_e8m0fnu"):
        torch._foreach_copy_([torch.zeros(tuple(t.shape), dtype=t.dtype) for t in src], src)


def test_the_cold_streams_convert_cache_serves_a_wave_of_mxfp4_blocks_from_its_hits(cuda_foreach_kernel, monkeypatch):
    """'FORMHP-COLDSTREAM FALLBACK cpu round=175 layer=5 rows=1309 ... NotImplementedError: "foreach_tensor_copy" not implemented for
    'Float8_e8m0fnu'' at formhp_cold_stream._convert_cached_locked: a wave with cache HITS copies the cached rows' fields into the staging
    block. The test's converter gives the fields of an MXFP4 arena (int32 codes, float8_e8m0fnu scales)."""
    rm = pytest.importorskip("test_formhp_rmcp_1104", reason="the cache's harness lives beside this file")
    from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl

    class Mxfp4Conv:
        wants_layer = False

        def __call__(self, w13, w2, gs13, gs2):
            e = int(w13.shape[0])
            mk = lambda t: (t.reshape(e, -1).to(torch.int32) * 7 + 3).contiguous()                       # noqa: E731
            sc = lambda t: (t.reshape(e, -1).to(torch.uint8) + 120).contiguous().view(E8M0)               # noqa: E731
            return nl.MarlinExpertBlock(mk(w13), mk(w2), sc(w13), sc(w2), fmt="grouped")

    from flliper.srt import feature_effect as _fe
    from flliper.srt.layers.moe.formhp_cold_stream import GpuStreamColdWave

    _fe.reset_for_tests()
    for name, val in (("_MCP_MIN_ROWS", 0), ("_MCP_ARM_RATE", 0.0), ("_MCP_SHADOW_EVERY", 1)):   # the ARMED cache, as the harness's own tests pin it
        monkeypatch.setattr(GpuStreamColdWave, name, val)
    old = os.environ.get(rm.ENV)
    os.environ[rm.ENV] = "8"
    try:
        st = rm._mk(Mxfp4Conv())
        ex = [rm._Row(0), rm._Row(1), rm._Row(2), rm._Row(3)]
        plain = lambda ids: rm._direct(st, 5, ex, ids)                                                    # noqa: E731
        for ids in ([0, 1, 2], [0, 1, 2], [2, 0], [1, 3, 0, 2]):       # full miss; all hits; subset; hits + a miss in the middle
            got = rm._wave(st, 5, ex, ids)
            want = plain(ids)
            for f in ("w13", "w2", "s13", "s2"):
                assert getattr(got, f).dtype == getattr(want, f).dtype and torch.equal(_bytes(getattr(got, f)), _bytes(getattr(want, f))), (ids, f)
        assert st.stats.get("mcp_hits", 0) >= 5 and got.s13.dtype == E8M0
        assert cuda_foreach_kernel["e8m0"] == 0                         # no call carried the dtype the card's kernel lacks
    finally:
        _fe.reset_for_tests()
        if old is None:
            os.environ.pop(rm.ENV, None)
        else:
            os.environ[rm.ENV] = old


def test_the_cold_fallback_line_carries_the_true_count(caplog):
    """One line 'fallbacks=1 ... sampled 1/1024' was all a boot said whose every cached cold wave fell back. Now: the first of the boot,
    then at most one line a minute, each with the total and the count since the last line."""
    import inspect

    from flliper.srt import formhp_worker_forward as wf

    src = inspect.getsource(wf)
    i = src.index("FORMHP-COLDSTREAM FALLBACK cpu round=")
    blk = src[i - 900:i + 700]
    assert "sampled 1/" not in blk and "since the last line" in blk and "COLD_FALLBACK_LOG_S" in blk
    assert "overflow_log_due(self.cold_stream_fallbacks)" not in src and wf.COLD_FALLBACK_LOG_S == 60.0



# ---- nemochonk-1219 (e9): the buffer swap plans over the distributor's stages on three cards -------------------------------------
def test_the_buffer_swap_sees_the_3080s_on_a_boot_without_a_v100(ml5_boot, tmp_path, monkeypatch):
    """The executor took its partner cards and the exchange's tiers from the LEND chain -- whose 3080 stage is empty without a V100 room
    job. On Mistral's three cards the exchange then ranked the 5090 against nothing and a CPU expert had no partner card to go to."""
    from flliper.srt.formhp_placement import TIER_HOST, TIER_PEER1, TIER_PEER2
    from flliper.srt.layers.moe import formhp_bufswap_exec as bx
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    _boot, _src, _engine, world = _ml5_world(tmp_path, background=False)
    drv = world.host.driver
    assert not sc.CascadeSwapDriver.lend_chain(drv).t3080                        # the lend chain's own rule: nothing here runs on three cards
    ch = bx._chain_of(drv)
    assert sorted(int(t) for t in ch.t3080) == [TIER_PEER1, TIER_PEER2] and not ch.v100
    host = types.SimpleNamespace(drv=drv, v100=set())
    assert sorted(bx.BufSwapHost._partner_tiers(host)) == [TIER_PEER1, TIER_PEER2]   # the CPU experts' partner cards
    # the exchange's tiers (BufSwapHost._xchg_inputs reads the same chain): the 5090 AND both 3080s
    tiers = [TIER_HOST] + [int(x) for x in ch.t3080] + [int(x) for x in ch.v100]
    assert sorted(tiers) == [TIER_HOST, TIER_PEER1, TIER_PEER2]
    # mutant: the lend chain of before -- no partner card at all
    monkeypatch.setattr(bx, "_chain_of", lambda d: type(d).lend_chain(d))
    assert bx.BufSwapHost._partner_tiers(host) == []
    # a stand-in driver without central_chain keeps its lend chain (the executor's own tests)
    monkeypatch.undo()

    class Fake:
        def lend_chain(self):
            return types.SimpleNamespace(t3080=(7,), v100=(9,))

    assert bx._chain_of(Fake()).t3080 == (7,)


# ---- nemochonk-1219 (e10): a cost entry without a positive per-expert term is no price -------------------------------------------
def _cost_entry(host, peer, cpu):
    mk = lambda fx, pe, n: {"fixed_us": fx, "per_expert_us": pe, "status": "fit", "n": n, "sums": [n, 1, 1, 1, 1, 1, 1], "carried": 0.0, "rejected": 0}   # noqa: E731
    return {"host": mk(*host), "peer": mk(*peer), "cpu": mk(*cpu), "rows": 19, "boot": "t"}


def test_a_thin_cost_entry_never_prices_the_plan_or_the_prefill_split(tmp_path, monkeypatch):
    """Device 19.12., the first boot of this checkpoint with a cost key: 'FORMHP-TIER-COST host=92.83+0/expert(fit n=3 ...)
    peer=168.3+0.2129/expert(fit n=84 ...) cpu=316.9+0/expert(fit n=84 ...)' -- written as the key's first measurement. A CPU tier that
    costs nothing per expert: the next boot's layer slots and the prefill split's CPU price would have been taken from it.
    e18: the entry prices PER TIER -- the measured peer keeps its numbers (e10 threw them away with the rest), the CPU tier without a
    per-expert term takes the seed's, the host without one is NAMED (no priced card split, formhp_layer_slots.card_split_unpriced)."""
    from flliper.srt import formhp_tier_cost as tc
    from flliper.srt.layers.moe import formhp_prefill_cpu_split as fps

    thin = _cost_entry((92.827, 0.0, 3), (168.315, 0.2129, 84), (316.854, 0.0, 84))        # the device's entry
    good = _cost_entry((45.4, 0.2926, 266), (65.45, 0.5545, 12766), (118.4, 64.52, 12768))  # the Qwen operation's (18.12.)
    why = tc.entry_unidentified(thin)
    assert "host (92.83+0/expert, n=3)" in why and "cpu (316.9+0/expert, n=84)" in why and "peer" not in why
    assert tc.entry_unidentified(good) == "" and tc.entry_unidentified({}) != ""
    d = _mistral_dir(tmp_path / "ml5")
    store = tmp_path / "formhp-tier-cost.json"
    env = {"FLLIPER_FORMHP_TIER_COST_STORE": str(store)}
    monkeypatch.setattr(tc, "store_path", lambda e=None: str(store))
    key = tc.plan_key(str(d), (32607, 20480, 20480))
    seed = tc.plan_costs("", str(d), (32607, 20480, 20480), env=env)
    assert tc.write_entry(key, thin, str(store))
    assert seed.unpriced == ()                                                              # (e18) no model profile here: the Qwen family's seed, a price as ever
    c = tc.plan_costs("", str(d), (32607, 20480, 20480), env=env)
    assert (c.host_us, c.host_fixed_us, c.peer_us, c.peer_fixed_us) == (0.0, 92.827, 0.2129, 168.315)   # the entry's card numbers, per tier
    assert (c.cpu_us, c.cpu_fixed_us) == (seed.cpu_us, seed.cpu_fixed_us) and c.cpu_us > 0  # the CPU tier: the seed, not 0
    assert [t for t, _w in c.unpriced] == ["host"] and "92.83+0/expert, n=3: no positive per-expert term" in c.unpriced[0][1]
    assert "cpu (316.9+0/expert, n=84)" in c.source and "the cpu tier is priced with the seed" in c.source and c.key == key
    assert tc.write_entry(key, good, str(store))
    c = tc.plan_costs("", str(d), (32607, 20480, 20480), env=env)
    assert (c.host_us, c.peer_us, c.cpu_us) == (0.2926, 0.5545, 64.52) and c.source.startswith("measured:")        # a real entry as ever
    assert c.unpriced == ()

    # the prefill split's CPU price: this boot's fit only with a positive per-expert term
    class Fit:
        def __init__(self, ab, n):
            self.ab, self.n = ab, n

        def solve(self):
            return self.ab

    monkeypatch.setattr(fps, "native_cpu_kernel", lambda: False)                       # a format's own row kernel (Mistral: grouped-blk)
    monkeypatch.setattr(tc, "active", lambda: types.SimpleNamespace(fits={"cpu": Fit((316.854, 0.0), 84)}, previous={"cpu": thin["cpu"]}))
    pe, src = fps.cpu_costs_from_store()
    assert pe == fps.UNMEASURED_US and "unmeasured" in src                             # not 0.0: no cold expert is sent to an unpriced CPU
    monkeypatch.setattr(tc, "active", lambda: types.SimpleNamespace(fits={"cpu": Fit((120.0, 3400.0), 900)}, previous={}))
    pe, src = fps.cpu_costs_from_store()
    assert pe == 3400.0 and "fit of this boot" in src
    monkeypatch.setattr(tc, "active", lambda: types.SimpleNamespace(fits={"cpu": Fit((316.854, 0.0), 84)}, previous={"cpu": good["cpu"], "boot": "b"}))
    pe, src = fps.cpu_costs_from_store()
    assert pe == 64.52 and "store entry" in src                                        # the stored price while this boot's fit has none


# ---- nemochonk-1219 (e11): the plan books the buffer swap's buffer row --------------------------------------------------------------
V100_CARDS = ("name=3080a,prefill=1;name=3080b,prefill=1;"
              "name=exta,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,swaps=0,lane_d=0,pull=0,vram=16384,bdf=0000:14:00.0;"
              "name=extb,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=0,swaps=0,lane_d=0,pull=0,vram=16384,bdf=0000:11:00.0")


def _form_file(ckpt):
    """The Marlin form file of the boot's expert format in ``ckpt`` (empty: the plan only asks whether it lies there)."""
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt.layers.moe import formhp_formstore as FS

    fmt = ef.current()
    path = FS.default_path(str(ckpt), FS.marlin_form(fmt.name, fmt.descriptor.key if fmt.descriptor is not None else ""))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "wb").close()
    return path


def _buffer_env(monkeypatch):
    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_topology as topo

    for name in ("FLLIPER_FORMHP_BUFSWAP", "FLLIPER_FORMHP_FORMSTORE", fc.PLAN_BUFFER_ROWS_ENV, topo.PEER_CARDS_ENV, topo.EXTERNAL_PEERS_ENV):
        monkeypatch.delenv(name, raising=False)


def test_buffer_rows_are_planned_only_where_the_buffer_swap_attaches_and_no_card_brings_free_rows(ml5_boot, tmp_path, monkeypatch):
    import dataclasses

    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_topology as topo

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    inputs = types.SimpleNamespace(model_dir=str(ckpt))
    _buffer_env(monkeypatch)
    two_3080 = topo.peer_cards_from_env(2)
    rows, why = fc.plan_buffer_rows(inputs, two_3080)
    assert rows == 0 and "no Marlin form file" in why and "does not attach" in why          # no file: the executor is not attached
    _form_file(ckpt)
    rows, why = fc.plan_buffer_rows(inputs, two_3080)
    assert rows == 1 and "the buffer swap attaches" in why
    # a card with its own expert library (the V100 of the Qwen operation) is born with free rows: the plan of before, not a word
    v100 = [dataclasses.replace(c, kernel=topo.KERNEL_SM70_NVFP4_FP16) if i == 1 else c for i, c in enumerate(two_3080)]
    assert fc.plan_buffer_rows(inputs, v100) == (0, "")
    for name in ("FLLIPER_FORMHP_BUFSWAP", "FLLIPER_FORMHP_FORMSTORE", fc.PLAN_BUFFER_ROWS_ENV):
        monkeypatch.setenv(name, "0")
        assert fc.plan_buffer_rows(inputs, two_3080)[0] == 0, name
        monkeypatch.delenv(name)
    assert fc.plan_buffer_rows(types.SimpleNamespace(model_dir=""), two_3080) == (0, "")   # no checkpoint dir: the plan of before


def test_the_plan_leaves_one_bought_row_per_card_and_layer_unoccupied(tmp_path, monkeypatch):
    """Device 19.12.: 'FORMHP-PLAN layer-slots ... host=3282/3282 peer1=5359/5359 peer2=5359/5359' -- every bought row a
    place, and the buffer swap scanned 1855 times without one launch: an exchange lands in an UNOCCUPIED row of the card."""
    from test_formhp_construct_wp11b import tiny_inputs

    from flliper.srt import formhp_construct as fc
    from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2

    inp = tiny_inputs(tmp_path)                                         # 12 experts, the cards buy 4 / 3 / 2 rows per layer
    before = fc.solve_boot_plan(inp)
    assert before.buffer_rows == 0 and not before.arena_rows and before.capacity == {TIER_HOST: 4, TIER_PEER1: 3, TIER_PEER2: 2, TIER_CPU: 3}
    monkeypatch.setattr(fc, "plan_buffer_rows", lambda inputs, cards: (1, "the buffer swap attaches (test)"))
    boot = fc.solve_boot_plan(inp)
    L = boot.num_layers
    assert boot.buffer_rows == 1 and boot.capacity == {TIER_HOST: 3, TIER_PEER1: 2, TIER_PEER2: 1, TIER_CPU: 6}
    assert boot.plan.slots == before.plan.slots                                        # the cards buy what they bought: no VRAM moves
    for role, rows in (("host", 4), ("peer1", 3), ("peer2", 2)):
        for l in range(L):
            assert boot.rows_of(role, l) == rows and boot.slots_of(role, l) == rows - 1 and boot.buffer_rows_of(role, l) == 1
            assert before.rows_of(role, l) == rows == before.slots_of(role, l) and before.buffer_rows_of(role, l) == 0
        assert boot.expert_layers_of(role) == rows * L == before.expert_layers_of(role)  # the arena bytes are the bought rows'
        assert boot.expert_bytes_of(role) == before.expert_bytes_of(role)
    with pytest.raises(KeyError):
        boot.rows_of("cpu", 0)                                                         # the CPU tier is no role and has no buffer row
    t, t0 = boot.tables, before.tables
    for l in range(L):
        heat = np.asarray(boot.heat[l])
        on_card = t.tier_of[l] != TIER_CPU
        assert int(on_card.sum()) == 6 and heat[on_card].min() >= heat[~on_card].max()   # the six hottest stay on cards, by this layer's heat
        assert set(np.flatnonzero(t.tier_of[l] == TIER_HOST)) <= set(np.flatnonzero(t0.tier_of[l] == TIER_HOST))   # the 5090 keeps its hottest three
        assert sorted(t.slot_of[l][t.tier_of[l] == TIER_HOST].tolist()) == [0, 1, 2]     # row 3 of the host arena is nobody's
    lines = fc.plan_lines(boot)
    line = next(ln for ln in lines if "buffer rows: 1 per card and layer" in ln)
    mib = L * 256.0                                                                      # one row on every layer
    assert f"{3 * L} rows on 3 cards x {L} layers (host {L} rows {mib:.1f} MiB, peer1 {L} rows {mib:.1f} MiB, peer2 {L} rows {mib:.1f} MiB; {3 * mib:.1f} MiB in all)" in line
    assert "NOT a place" in line and "the cpu tier holds 6..6 experts per layer" in line
    assert f"0 of them are rows the cards bought beyond what the model fills (no place given up: host 0, peer1 0, peer2 0), for the other {3 * L}" in line
    assert not any("buffer rows" in ln for ln in fc.plan_lines(before))                  # the plan of before says nothing new


def test_a_per_layer_plan_keeps_each_layers_bought_rows_and_a_layer_without_a_row_gets_none(tmp_path, monkeypatch):
    """The plan of the device is PER LAYER (layer-slots by heat): each layer's module is built with exactly the rows the plan bought
    there, the placement fills one less; a layer a card bought no row on gets no buffer row (no byte nobody booked)."""
    import dataclasses

    from test_formhp_construct_wp11b import tiny_inputs

    from flliper.srt import formhp_construct as fc
    from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2

    inp = tiny_inputs(tmp_path)
    L = fc.solve_boot_plan(inp).num_layers
    bought = {TIER_HOST: np.array(([5, 3, 4, 4] * L)[:L]), TIER_PEER1: np.array([3] * L), TIER_PEER2: np.array(([2, 2, 0, 4] * L)[:L])}
    real = fc._layer_slot_plan

    def per_layer(*a, **kw):
        lp, note = real(*a, **kw)
        counts = {**{t: v.copy() for t, v in bought.items()}, TIER_CPU: 12 - sum(bought.values())}
        return dataclasses.replace(lp, counts=counts, source="test: per layer"), note

    monkeypatch.setattr(fc, "_layer_slot_plan", per_layer)
    before = fc.solve_boot_plan(inp)
    monkeypatch.setattr(fc, "plan_buffer_rows", lambda inputs, cards: (1, "the buffer swap attaches (test)"))
    boot = fc.solve_boot_plan(inp)
    for role, tier in (("host", TIER_HOST), ("peer1", TIER_PEER1), ("peer2", TIER_PEER2)):
        for l in range(L):
            b = int(bought[tier][l])
            assert before.slots_of(role, l) == b == before.rows_of(role, l)
            assert boot.rows_of(role, l) == b and boot.slots_of(role, l) == max(0, b - 1) and boot.buffer_rows_of(role, l) == min(1, b)
        assert boot.expert_bytes_of(role) == before.expert_bytes_of(role)               # the arenas are the bought rows', as before
    if L > 2:
        assert boot.rows_of("peer2", 2) == 0 == boot.buffer_rows_of("peer2", 2)         # nothing bought, nothing built
    cpu = boot.tables.layer_counts(TIER_CPU)
    assert [int(x) for x in cpu] == [12 - sum(max(0, int(bought[t][l]) - 1) for t in bought) for l in range(L)]
    line = next(ln for ln in fc.plan_lines(boot) if "buffer rows: 1 per card and layer" in ln)
    n2 = int((bought[TIER_PEER2] > 0).sum())
    assert f"{2 * L + n2} rows on 3 cards x {L} layers (host {L} rows" in line and f"peer2 {n2} rows {n2 * 256.0:.1f} MiB" in line


def test_a_cards_spare_expert_layers_give_the_buffer_row_layer_by_layer_and_the_coldest_layer_gives_up_the_place(tmp_path, monkeypatch):
    """nemochonk-1219 (e22). Plan 20.12. (Mistral Large 5, heat prior, layer-slot plan): a 3080 with 27 unplaced expert-layers
    for its 28 layers had NO buffer row for free -- e14 gave a card's spare rows to all its layers or to none -- so every card gave up
    a place on every layer: 84 experts cold where 30 must. Now the spare expert-layers give the buffer row to as many layers as they
    reach, and the one layer that still gives up a place is the layer whose marginal expert (the coldest the cards hold there) carries
    the smallest share of the layer's heat. MUTANTS (checked by hand at the commit): the rule of e14 (every layer gives up a place when
    ``spare < layers``) -> peer1 gives up a place on every layer, the cpu counts are one higher on L - 1 layers; the first layer instead
    of the coldest -> the place is given up on layer 0, not on layer 1."""
    import dataclasses
    import json

    from test_formhp_construct_wp11b import tiny_inputs

    from flliper.srt import formhp_construct as fc
    from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2

    inp = tiny_inputs(tmp_path)                                     # 12 experts, the cards' bytes buy 4 / 3 / 2 rows a layer
    L = fc.solve_boot_plan(inp).num_layers
    assert L >= 3
    E = 12
    cold_layer = 1
    heat = {}
    for l in range(L):                                              # hottest = lowest id; layer 1's tail (sorted rank >= 6) is near 0
        h = [float(E - e) for e in range(E)]
        if l == cold_layer:
            h = [v if e < 6 else 0.01 for e, v in enumerate(h)]
        heat[str(l)] = h
    path = tmp_path / "heat_e22.json"
    path.write_text(json.dumps(heat))
    inp = dataclasses.replace(inp, heat_prior=str(path))
    # the layer-slot plan: the host and peer2 fill every bought row, peer1 leaves L - 1 of its 3 L expert-layers unplaced
    bought = {TIER_HOST: np.array([4] * L), TIER_PEER1: np.array([2] * (L - 1) + [3]), TIER_PEER2: np.array([2] * L)}
    real = fc._layer_slot_plan

    def per_layer(*a, **kw):
        lp, note = real(*a, **kw)
        counts = {**{t: v.copy() for t, v in bought.items()}, TIER_CPU: E - sum(bought.values())}
        return dataclasses.replace(lp, counts=counts, source="test: per layer"), note

    monkeypatch.setattr(fc, "_layer_slot_plan", per_layer)
    before = fc.solve_boot_plan(inp)
    assert [int(x) for x in before.plan.expert_layers][:3] == [4 * L, 2 * L + 1, 2 * L]  # (e25) booked = built: peer1's L - 1 spare are not
    monkeypatch.setattr(fc, "plan_buffer_rows", lambda inputs, cards: (1, "the buffer swap attaches (test)"))
    boot = fc.solve_boot_plan(inp)
    free1 = [0 if l == cold_layer else 1 for l in range(L)]
    for l in range(L):
        assert boot.rows_of("host", l) == 4 and boot.slots_of("host", l) == 3                   # no spare: a place given up on every layer
        assert boot.rows_of("peer2", l) == 2 and boot.slots_of("peer2", l) == 1
        assert boot.rows_of("peer1", l) == int(bought[TIER_PEER1][l]) + free1[l]                # the spare rows: one layer gets none
        assert boot.slots_of("peer1", l) == int(bought[TIER_PEER1][l]) + free1[l] - 1 and boot.buffer_rows_of("peer1", l) == 1
    assert boot.expert_layers_of("peer1") == 3 * L == before.expert_layers_of("peer1") + L - 1   # every expert-layer the card bought is built
    assert [int(x) for x in boot.plan.expert_layers][:3] == [4 * L, 3 * L, 2 * L]        # ... and booked: the spare are its buffer rows now
    cpu = [int(x) for x in boot.tables.layer_counts(TIER_CPU)]
    assert cpu == [E - (3 + int(bought[TIER_PEER1][l]) + free1[l] - 1 + 1) for l in range(L)]
    assert sum(cpu) == sum(int(x) for x in before.tables.layer_counts(TIER_CPU)) + 2 * L + 1      # 2 L + 1 places for 3 L buffer rows
    for l in range(L):                                                                          # the cold experts are each layer's coldest
        h = np.asarray(boot.heat[l])
        on_cpu = np.asarray(boot.tables.tier_of[l]) == TIER_CPU
        assert h[on_cpu].max() <= h[~on_cpu].min()
    line = next(ln for ln in fc.plan_lines(boot) if "buffer rows: 1 per card and layer" in ln)
    assert (f"{L - 1} of them are rows the cards bought beyond what the model fills (no place given up: host 0, peer1 {L - 1}, "
            f"peer2 0), for the other {2 * L + 1} the placement fills a place less") in line
    # the rule itself: as many layers as the spare reaches keep their place; the coldest marginal gives it up; ties by the lower layer
    shares = fc.layer_heat_shares(None, 4, 3)
    assert shares.shape == (3, 4) and np.allclose(shares, 0.25)
    assert fc.buffer_place_layers(np.array([0, 1, 2]), 3, 1, np.array([2, 2, 2]), shares).tolist() == []
    assert fc.buffer_place_layers(np.array([0, 1, 2]), 2, 1, np.array([2, 2, 2]), shares).tolist() == [0]
    assert fc.buffer_place_layers(np.array([0, 1, 2]), 0, 1, np.array([2, 2, 2]), shares).tolist() == [0, 1, 2]
    hs = fc.layer_heat_shares(np.array([[4.0, 3, 2, 1], [4, 3, 0.5, 0.5], [1, 1, 1, 1]]), 4, 3)
    assert fc.buffer_place_layers(np.array([0, 1, 2]), 2, 1, np.array([3, 3, 3]), hs).tolist() == [1]       # 0.5 / 8 is the coldest
    assert fc.buffer_place_layers(np.array([0, 2]), 1, 1, np.array([3, 3, 3]), hs).tolist() == [0]          # 2 / 10 < 1 / 4


def test_e22b_a_place_given_up_for_a_buffer_row_goes_to_a_partner_cards_spare_not_to_the_cpu(tmp_path, monkeypatch):
    """nemochonk-1219 (e22b). Device 20.12.2026 (boot ``…_betrieb_1220_102512``, the first boot with a measured host / peer slope:
    ``layer-slots: PER LAYER by heat``): the 5090 bought exactly what the plan placed, its buffer row gave up a place on every layer while
    the 3080s had 253 / 254 spare expert-layers -- ``placement … cpu=28 [1..1]``, the zero-copy assist armed for nothing, decode 113.9-117.2
    against 129.4. Now the place goes to a partner card with spare expert-layers left (one place + one row there); the cpu tier holds what
    the layer plan put there, no more. MUTANT (by hand): ``place_given_up_places`` not called -> one cpu expert more on every layer, the
    line without "went to a partner card"."""
    import dataclasses

    from test_formhp_construct_wp11b import tiny_inputs

    from flliper.srt import formhp_construct as fc
    from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2

    inp = tiny_inputs(tmp_path)                                     # 12 experts, the cards' bytes buy 4 / 3 / 2 rows a layer
    L = fc.solve_boot_plan(inp).num_layers
    assert L >= 3
    E = 12
    # the layer plan (per layer: peer1 places one more on the last layer): the host fills every row it bought (no spare), peer1 leaves
    # 3 L - (L + 1) = 2 L - 1 expert-layers unplaced (L for its buffer rows, L - 1 left), peer2 L (exactly its buffer rows)
    bought = {TIER_HOST: np.array([4] * L), TIER_PEER1: np.array([1] * (L - 1) + [2]), TIER_PEER2: np.array([1] * L)}
    real = fc._layer_slot_plan

    def per_layer(*a, **kw):
        lp, note = real(*a, **kw)
        counts = {**{t: v.copy() for t, v in bought.items()}, TIER_CPU: E - sum(bought.values())}
        return dataclasses.replace(lp, counts=counts, source="test: per layer"), note

    monkeypatch.setattr(fc, "_layer_slot_plan", per_layer)
    before = fc.solve_boot_plan(inp)
    assert [int(x) for x in before.tables.layer_counts(TIER_CPU)] == [E - 6] * (L - 1) + [E - 7]
    monkeypatch.setattr(fc, "plan_buffer_rows", lambda inputs, cards: (1, "the buffer swap attaches (test)"))
    boot = fc.solve_boot_plan(inp)
    # the host's buffer row costs a place on every layer; peer1's L - 1 spare take it on L - 1 layers (equal heat: the lower layers first),
    # the last layer's place goes to the cpu -- before e22b every layer had one cpu expert more than its plan
    assert [int(x) for x in boot.tables.layer_counts(TIER_CPU)] == [E - 6] * L
    for l in range(L):
        assert boot.rows_of("host", l) == 4 and boot.slots_of("host", l) == 3
        assert boot.rows_of("peer1", l) == 3 and boot.slots_of("peer1", l) == 2 and boot.buffer_rows_of("peer1", l) == 1
        assert boot.rows_of("peer2", l) == 2 and boot.slots_of("peer2", l) == 1 and boot.buffer_rows_of("peer2", l) == 1
    assert boot.expert_layers_of("peer1") == 3 * L                                       # every expert-layer it bought is built (and booked)
    line = next(ln for ln in fc.plan_lines(boot) if "buffer rows: 1 per card and layer" in ln)
    want = f"and {L - 1} of those places went to a partner card's spare expert-layers instead of the cpu (peer1 {L - 1}; nemochonk-1219 e22b)"
    assert want in line, line
    for l in range(L):                                                                   # the cpu still holds each layer's coldest
        h = np.asarray(boot.heat[l])
        on_cpu = np.asarray(boot.tables.tier_of[l]) == TIER_CPU
        assert h[on_cpu].max() <= h[~on_cpu].min()


def test_e22b_the_rule_hottest_layer_first_most_spare_first_and_none_beyond_the_spare():
    """``place_given_up_places`` itself: the given-up places of each layer (planned - places over the cards), hottest displaced expert first;
    each to the partner card with the most spare expert-layers left (ties: the lower tier) that has a row on the layer; what the spare does
    not reach stays given up (the cpu). External cards (beyond ``n_tp``) never take one."""
    from flliper.srt import formhp_construct as fc

    planned = {0: np.array([4, 4, 4]), 1: np.array([3, 3, 3]), 2: np.array([3, 3, 3]), 3: np.array([2, 2, 2])}
    places = {0: np.array([3, 3, 3]), 1: np.array([3, 3, 3]), 2: np.array([3, 3, 3]), 3: np.array([2, 2, 2])}
    rows = {0: [4, 4, 4], 1: [4, 4, 4], 2: [4, 4, 4], 3: [3, 3, 3]}
    units = {0: 12, 1: 14, 2: 13, 3: 99}                                  # peer1 2 left, peer2 1 left, the external card plenty
    share = np.full((3, 12), 0.05)
    share[:, 11] = [0.01, 0.03, 0.02]                                    # 11 places a layer: column 11 = the first expert NOT placed
    taken = fc.place_given_up_places([0, 1, 2, 3], planned, places, rows, units, n_tp=3, share=share)
    assert taken == {0: 0, 1: 2, 2: 1}                                    # the external card (tier 3) took none
    # order: layer 1 (0.03), layer 2 (0.02), layer 0 (0.01); peer1 (2 left) first, then the tie of 1 / 1 -> the lower tier, then peer2
    assert places[1].tolist() == [3, 4, 4] and rows[1] == [4, 5, 5] and places[2].tolist() == [4, 3, 3] and rows[2] == [5, 4, 4]
    assert places[3].tolist() == [2, 2, 2] and rows[3] == [3, 3, 3]
    # spare exhausted: a further given-up place stays given up
    places2 = {0: np.array([3, 3, 3]), 1: np.array([3, 3, 3]), 2: np.array([3, 3, 3])}
    rows2 = {0: [4, 4, 4], 1: [4, 4, 4], 2: [4, 4, 4]}
    taken2 = fc.place_given_up_places([0, 1, 2], {0: np.array([4, 4, 4]), 1: np.array([3, 3, 3]), 2: np.array([3, 3, 3])}, places2, rows2,
                                      {0: 12, 1: 13, 2: 12}, n_tp=3, share=None)
    assert taken2 == {0: 0, 1: 1, 2: 0} and places2[1].tolist() == [4, 3, 3]


def test_rows_a_card_bought_beyond_what_the_model_fills_are_its_buffer_rows(tmp_path, monkeypatch, caplog):
    """nemochonk-1219 (e14). The cards of the operation buy MORE rows than the model has experts (Mistral Large 5, 5090 + 2 x 3080, pool
    147456: 131 / 191 / 191 = 513 for 512; with the pass post 132 / 191 / 191 = 514) and the planner gives the surplus up at the coldest
    card. e11 then still took a place from EVERY card: the coldest card kept two unfilled rows per layer and three experts per layer lay
    cold. A row a card bought and does not fill IS its buffer row: the surplus is given up one row of every card first, and only a
    card without such a row gives up a place. MUTANT (checked by hand at the commit: ``_free = 0``, every card gives up a place
    whatever it bought): 131 / 189 / 189 and three cold experts per layer for 514 bought -- this test fails."""
    import dataclasses
    import logging

    from test_formhp_construct_wp11b import tiny_inputs

    from flliper.srt import formhp_construct as fc
    from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2

    base = tiny_inputs(tmp_path, experts=512)
    L = fc.solve_boot_plan(dataclasses.replace(base, capacity_override=(100, 100, 100))).num_layers

    def plan(bought, buf=1):
        monkeypatch.setattr(fc, "plan_buffer_rows", lambda inputs, cards: (buf, "the buffer swap attaches (test)" if buf else ""))
        return fc.solve_boot_plan(dataclasses.replace(base, capacity_override=tuple(bought)))

    def shape(boot):
        places = tuple(int(boot.tables.layer_counts(t).max()) for t in (TIER_HOST, TIER_PEER1, TIER_PEER2))
        assert all(int(boot.tables.layer_counts(t).min()) == int(boot.tables.layer_counts(t).max()) for t in (TIER_HOST, TIER_PEER1, TIER_PEER2))
        rows = tuple(boot.rows_of(r, 0) for r in ("host", "peer1", "peer2"))
        assert all(boot.rows_of(r, l) == rows[i] for i, r in enumerate(("host", "peer1", "peer2")) for l in range(L))
        return rows, places, int(boot.tables.layer_counts(TIER_CPU).max())

    # 514 bought for 512 experts on three cards: the two surplus rows are the 3080s' buffer rows, only the 5090 gives up a place
    with caplog.at_level(logging.WARNING):
        boot = plan((132, 191, 191))
    assert shape(boot) == ((132, 191, 191), (131, 190, 190), 1)
    assert "clipped to (132, 190, 190) (external cards coldest first, the partner cards levelled" in caplog.text
    assert "FORMHP-PLAN slots-clip with buffer rows: 1 row(s) of EVERY card went first" in caplog.text
    assert boot.capacity == {TIER_HOST: 131, TIER_PEER1: 190, TIER_PEER2: 190, TIER_CPU: 1}
    for l in range(L):                                                    # the ONE cold expert of a layer is its coldest by the prior
        heat = np.asarray(boot.heat[l])
        cold = np.flatnonzero(np.asarray(boot.tables.tier_of[l]) == TIER_CPU)
        assert cold.size == 1 and heat[cold[0]] == heat.min()
    line = next(ln for ln in fc.plan_lines(boot) if "buffer rows: 1 per card and layer" in ln)
    assert (f"{2 * L} of them are rows the cards bought beyond what the model fills (no place given up: host 0, peer1 {L}, peer2 {L}), "
            f"for the other {L} the placement fills a place less; the cpu tier holds 1..1 experts per layer") in line
    # 513 bought: one surplus row -- the coldest card has its buffer row, the other two give up a place (2 cold, not 3)
    assert shape(plan((131, 191, 191))) == ((131, 191, 191), (130, 190, 190), 2)
    # 515 bought: every card has its buffer row from the surplus -- NO expert is cold, the placement is full
    boot = plan((133, 191, 191))
    assert shape(boot) == ((133, 191, 191), (132, 190, 190), 0) and int(boot.tables.tier_totals().get(TIER_CPU, 0)) == 0
    # more surplus than buffer rows: a row of every card first, the rest of the surplus at the coldest card as before (not built)
    assert shape(plan((135, 191, 191))) == ((135, 191, 189), (134, 190, 188), 0)
    # no surplus at all: every card gives up a place (e11's case)
    assert shape(plan((131, 191, 190))) == ((131, 191, 190), (130, 190, 189), 3)
    # no buffer rows: the clip of before, to the last number
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        boot = plan((132, 191, 191), buf=0)
    assert shape(boot) == ((132, 191, 189), (132, 191, 189), 0) and not boot.arena_rows
    assert "clipped to (132, 191, 189) (external cards coldest first, the partner cards levelled, the host last; the CPU tier is empty" in caplog.text
    assert "slots-clip with buffer rows" not in caplog.text
    rec = [r for r in caplog.records if "FORMHP-PLAN slots-clip:" in r.getMessage()][-1]
    assert len(rec.args) == 5                                             # the record of before (test_formhp_einecode_la12b_plan_1114 reads its args)


def test_a_plan_with_a_v100_is_the_plan_of_before_character_for_character(tmp_path, monkeypatch):
    """The Qwen operation's five cards (5090, two 3080, two V100; the inputs of test_formhp_review1107_v100): the V100s are born with
    free rows (peer_headroom_for), the buffer swap restores its buffer rows there -- the form file lies, the buffer swap is on, and the
    plan is what it was: every line, every table."""
    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_topology as topo

    _buffer_env(monkeypatch)
    monkeypatch.setenv(topo.PEER_CARDS_ENV, V100_CARDS)
    monkeypatch.setenv(topo.EXTERNAL_PEERS_ENV, "2")
    monkeypatch.setenv("FLLIPER_FORMHP_PF2_X4_PREFILL", "0")
    monkeypatch.delenv("FLLIPER_PDFLIP_USER_RESERVE_MIB_BY_CARD", raising=False)
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    _form_file(ckpt)
    ext = topo.external_cards(2)

    def solve():
        return fc.solve_boot_plan(fc.BootInputs(budgets_mib=(40000, 20480, 20480) + tuple(c.vram_mib for c in ext), external_cards=2,
                                                prefill_mirror=fc._mirror_cards(3, ext), model_dir=str(ckpt)))

    asked = []
    real = fc.plan_buffer_rows
    monkeypatch.setattr(fc, "plan_buffer_rows", lambda inputs, cards: asked.append(real(inputs, cards)) or asked[-1])
    now = solve()
    assert asked == [(0, "")] and now.buffer_rows == 0 and not now.arena_rows          # the rule was asked and answered "as before"
    # (e25b) an external card (a V100: born with free rows, its own library) keeps the booking of its purchase -- e25 lowers only the
    # tensor-parallel cards' booking to their built rows (MUTANT by hand: every card lowered -> the V100s book only their placed experts)
    for i_ in range(3, 5):
        t_ = fc.peer_tier(i_ - 1)
        assert int(now.plan.expert_layers[i_]) > int(now.tables.layer_counts(t_).sum()), (i_, now.plan.expert_layers)
    monkeypatch.setattr(fc, "plan_buffer_rows", lambda inputs, cards: (_ for _ in ()).throw(AssertionError("not asked")) if False else (0, ""))
    old = solve()                                                                       # the code path of before: no buffer row, no word
    assert fc.plan_lines(now) == fc.plan_lines(old) and len(fc.plan_lines(now)) > 10
    for a, b in ((now.tables.tier_of, old.tables.tier_of), (now.tables.slot_of, old.tables.slot_of), (now.tables.cpu_row, old.tables.cpu_row)):
        assert np.array_equal(np.asarray(a), np.asarray(b))
    assert now.capacity == old.capacity and now.plan == old.plan
    # the same cards without the V100s: the rule gives the row (so the test above is not green because the rule never fires here)
    monkeypatch.setattr(fc, "plan_buffer_rows", real)
    monkeypatch.delenv(topo.PEER_CARDS_ENV)
    monkeypatch.delenv(topo.EXTERNAL_PEERS_ENV)
    three = fc.solve_boot_plan(fc.BootInputs(budgets_mib=(40000, 20480, 20480), model_dir=str(ckpt)))
    assert three.buffer_rows == 1 and any("buffer rows: 1 per card and layer" in ln for ln in fc.plan_lines(three))


def test_the_seams_build_the_bought_rows_and_load_the_places(tmp_path, monkeypatch):
    """``local_expert_count`` (the tier module's rows) answers the bought rows, ``expert_places_for_load`` (what the loader must have
    placed) the places: Mistral's Form B loader counted 'placed != 4 x module rows' -- with a buffer row that refused the boot."""
    from test_formhp_construct_wp11b import tiny_inputs

    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_worker_forward as fw

    monkeypatch.setattr(fc, "plan_buffer_rows", lambda inputs, cards: (1, "the buffer swap attaches (test)"))
    boot = fc.solve_boot_plan(tiny_inputs(tmp_path))
    monkeypatch.setattr(fw, "formhp_active", lambda: True)
    for role, rows in (("host", 4), ("peer1", 3), ("peer2", 2)):
        monkeypatch.setattr(fc, "_PROCESS_BOOT", (boot, role))
        assert fc.local_expert_count(512) == rows and fc.local_expert_count(512, layer_id=1) == rows
        assert fc.expert_places_for_load(1, rows) == rows - 1
        assert fc.expert_places_for_load(boot.num_layers + 3, 7) == 7                    # not a routed layer of the plan: the module's own
        placed = sum(1 for e in range(12) if fc.expert_slot_for_load(1, e) is not None)
        assert placed == rows - 1 and max(fc.expert_slot_for_load(1, e) or 0 for e in range(12)) == rows - 2   # the last row is nobody's
    monkeypatch.setattr(fc, "_PROCESS_BOOT", None)
    assert fc.expert_places_for_load(1, 9) == 9 and fc.local_expert_count(512) == 512
    src = open(os.path.join(os.path.dirname(fc.__file__), "models", "mistral_large_5.py")).read()
    assert "want = per_expert * sum(expert_places_for_load(o, int(t.num_local_experts)) for o, t in enumerate(self.tiers))" in src


def test_buffer_rows_behind_the_loaded_places_are_zeroed_as_bytes():
    from flliper.srt import formhp_construct as fc

    class Blk:
        def __init__(self):
            self.w13 = torch.full((4, 3, 2), 7, dtype=torch.int32)
            self.s = torch.full((4, 5), 9, dtype=torch.uint8).view(torch.float8_e8m0fnu)
            self.other = "x"

        def fields(self):
            return ("w13", "s", "other")

    b = Blk()
    fc._zero_buffer_rows(b, 3, 0)
    assert int(b.w13[3].sum()) == 42                                                    # no buffer row: untouched
    fc._zero_buffer_rows(b, 3, 1)
    assert int(b.w13[:3].min()) == 7 and int(b.w13[3].abs().sum()) == 0
    assert int(b.s.view(torch.uint8)[:3].min()) == 9 and int(b.s.view(torch.uint8)[3].sum()) == 0


def test_the_driver_sees_a_buffer_row_on_every_card_and_names_a_plan_without(ml5_boot, tmp_path, monkeypatch, caplog):
    import dataclasses
    import logging

    from flliper.srt import formhp_construct as fc
    from flliper.srt.formhp_placement import TIER_HOST, TIER_PEER1, TIER_PEER2

    # the full plan of before: no card has an unoccupied row
    _boot, _src, _engine, world = _ml5_world(tmp_path, background=False)
    cells, without, first = fc.buffer_row_census(world.host.driver)
    assert cells == 3 * WL and without == cells and first[0] == (0, TIER_HOST)
    world.host.driver._bufswap = object()
    with caplog.at_level(logging.INFO):
        fc._name_buffer_rows(world.host.driver, _boot)
    assert f"FORMHP-BUFSWAP NO BUFFER ROW on {cells} of {cells} (layer, card) cells" in caplog.text
    # rows booked and the executor not attached: said, once
    caplog.clear()
    world.host.driver._bufswap = None
    with caplog.at_level(logging.INFO):
        fc._name_buffer_rows(world.host.driver, types.SimpleNamespace(buffer_rows=1))
        fc._name_buffer_rows(world.host.driver, _boot)                                 # nothing booked, nothing attached: silence
    assert caplog.text.count("FORMHP-BUFSWAP buffer rows booked (1 per card and layer) but the buffer swap is NOT attached") == 1
    # the plan with buffer rows: every arena is built with the bought rows, the placement fills one less
    caplog.clear()
    monkeypatch.setattr(fc, "plan_buffer_rows", lambda inputs, cards: (1, "the buffer swap attaches (test)"))
    real_build = fc.build_marlin_arenas

    def build_with_rows(source, tables, tier, **kw):       # what the tier modules are (local_expert_count = the bought rows); the row is NOT zero at birth
        out = real_build(source, tables, tier, **kw)
        return {l: dataclasses.replace(b, **{f: torch.cat([getattr(b, f), getattr(b, f)[:1].clone()], 0) for f in b.fields()})
                for l, b in out.items()}

    monkeypatch.setattr(fc, "build_marlin_arenas", build_with_rows)
    boot, _src, _engine, world = _ml5_world(tmp_path, background=False)
    drv = world.host.driver
    assert boot.buffer_rows == 1
    T = np.asarray(drv.executor.tables.tier_of)
    for tier in (TIER_HOST, TIER_PEER1, TIER_PEER2):
        for l in range(WL):
            assert int(drv._cap(l, tier)) - int(np.count_nonzero(T[l] == tier)) == 1, (tier, l)
            assert len(drv._spares(l, tier)) == 1                                     # the driver's spare rule lists exactly that row
    assert fc.buffer_row_census(drv)[1] == 0
    drv._bufswap = object()
    with caplog.at_level(logging.INFO):
        fc._name_buffer_rows(drv, boot)
    assert f"FORMHP-BUFSWAP buffer rows: every one of the {3 * WL} (layer, card) cells has an unoccupied row" in caplog.text


def test_full_cards_exchange_nothing_and_the_line_counts_it_and_with_a_buffer_row_the_heat_order_is_reached(monkeypatch):
    """The device of 19.12. in the REAL executor (the rig of test_formhp_bufswap_integration_1120): every row of every card
    a place -- a hot expert of a slower card beats the 5090's coldest, and nothing can be launched ('xchg_scans=1855 ... switched_moves=0',
    no field said why). The counter says it; with the buffer rows back the same heat reaches its order by exchanges."""
    import test_formhp_bufswap_integration_1120 as BI

    BX, SC, ke = BI.BX, BI.SC, BI.ke
    ke.set_boot_tokens(None)
    ke.install(None)
    for key in list(BX.STATS):
        BX.STATS[key] = 0.0 if isinstance(BX.STATS[key], float) else (0 if isinstance(BX.STATS[key], int) else BX.STATS[key])
    try:
        rig = BI.Rig(monkeypatch, plan_thread=False, xchg=True)
        rig.settle()
        assert " xchg_no_buffer=0 " in rig.bx.line()                                    # the field is in the line from the start
        placed = np.asarray(rig.w.mirror.tier_of).copy()
        real = SC.CascadeSwapDriver._spares
        with monkeypatch.context() as m:
            m.setattr(SC.CascadeSwapDriver, "_spares", lambda self_, l, tier, taken=None: [])   # every card full: no unoccupied row anywhere
            rig.heat[:, 7] = 20.0
            rig.heat[:, 8] = 15.0
            x0 = BX.STATS.get("xchg_launched", 0)
            for _ in range(BX.XCHG_EXACT_EVERY + 4):
                rig.boundary()
            assert BX.STATS.get("xchg_launched", 0) == x0 and np.array_equal(placed, np.asarray(rig.w.mirror.tier_of))
            assert BX.STATS["xchg_no_buffer"] > 0 and f" xchg_no_buffer={BX.STATS['xchg_no_buffer']} " in rig.bx.line()
        assert SC.CascadeSwapDriver._spares is real
        rig.heat += 1e-6                              # a scan is an event (heat / tables / flights changed, or 50 ms): the rig's boundaries are milliseconds apart
        rig.settle()
        want = BI._by_heat_target(rig)
        assert BI._on_host(rig) == {k for k, t in want.items() if t == BI.H}, "with the buffer rows the hot experts did not reach the 5090"
        assert BX.STATS.get("xchg_launched", 0) > x0
        rig.finish()
    finally:
        ke.install(None)


# ---- nemochonk-1219 (e12): the checkpoint source keeps its shard handles for Mistral's names too -----------------------------------
def test_the_thread_shard_source_reads_mistrals_experts_through_one_handle_per_shard(ml5_boot, tmp_path, monkeypatch):
    """Device 19.12.2026 (the K/V ladder's boot): 'FORMHP-ROOM-RAM-COPY copy rows=512 ... ms=57446 ...
    ms_per_expert=114.64(measured) ... src_store=29 src_ckpt=1507' and every third prefill chunk stood 38-47 s for exactly the time a
    copy job ran. ThreadShardSource exists to keep ONE safe_open per thread and shard ('formb22 opened the shard (and parsed its header
    JSON) three times per expert'); an adapter with its own names read around it -- four opens per expert, each parsing the shard's
    1.9-2.5 MB header with the GIL held. MUTANT: without ``expert_keys`` the opens are 4 per expert again."""
    import json

    import safetensors
    from safetensors.torch import save_file

    from flliper.srt.layers.moe import formhp_cpu_store as cs

    d = tmp_path / "ml5"
    d.mkdir()
    g = torch.Generator().manual_seed(5)
    subs = (3, 7)                                                     # the checkpoint's sublayer of MoE ordinal 0 / 1
    recs, ts = {}, {}
    for o, sub in enumerate(subs):
        for e in range(3):
            up, dn = gc.synthetic_record(D, I, H, g), gc.synthetic_record(D, H, I, g)
            recs[(o, e)] = (up, dn)
            for m, r in (("w1", up), ("w2", dn)):
                ts[f"layers.{sub}.experts.{e}.{m}.weight"] = r.codes.clone()
                ts[f"layers.{sub}.experts.{e}.{m}.weight_scale"] = r.scales.view(torch.uint8).clone()
    shards = ("consolidated-00001-of-00002.safetensors", "consolidated-00002-of-00002.safetensors")
    save_file({k_: v for k_, v in ts.items() if k_.startswith("layers.3.")}, str(d / shards[0]))
    save_file({k_: v for k_, v in ts.items() if k_.startswith("layers.7.")}, str(d / shards[1]))
    (d / "consolidated.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {k_: shards[0] if k_.startswith("layers.3.") else shards[1] for k_ in ts}}))
    (d / "params.json").write_text("{}")
    monkeypatch.setattr(mxfp4, "ml5_moe_sublayers", lambda model_dir: subs)
    opens = []
    real_open = safetensors.safe_open

    def counted(path, *a, **kw):
        opens.append(os.path.basename(str(path)))
        return real_open(path, *a, **kw)

    monkeypatch.setattr(safetensors, "safe_open", counted)

    def same(ne, o, e):
        up, dn = recs[(o, e)]
        return (ne.gate is None and torch.equal(ne.up.codes, up.codes) and torch.equal(ne.down.codes, dn.codes)
                and torch.equal(ne.up.scales.view(torch.uint8), up.scales.view(torch.uint8))
                and torch.equal(ne.down.scales.view(torch.uint8), dn.scales.view(torch.uint8)))

    src = cs.ThreadShardSource(str(d))
    opens.clear()
    for o in range(2):
        for e in range(3):
            assert same(src.native_expert(o, e), o, e), (o, e)
    assert sorted(opens) == sorted(shards), opens                      # six experts, 24 tensors: each shard opened ONCE
    for o in range(2):
        for e in range(3):
            assert same(src.native_expert(o, e), o, e)
    assert len(opens) == 2                                              # and never again on this thread
    assert ml5_boot.expert_keys(str(d), 0, 1, "gate_proj") is None      # the kind has no gate
    base, keys = ml5_boot.expert_keys(str(d), 1, 2, "down_proj")
    assert base == "layers.7.experts.2.w2" and keys == {"weight_scale": base + ".weight_scale", "weight": base + ".weight"}
    with pytest.raises(KeyError):
        ml5_boot.expert_keys(str(d), 2, 0, "up_proj")                   # no such MoE ordinal
    with pytest.raises(KeyError):
        src.native_expert(0, 3)                                         # no such expert: named, not a silent None
    # the adapter's own read is the same tensors (one open per tensor: the single-expert way)
    opens.clear()
    up = ml5_boot.read(str(d), 1, 0, "up_proj")
    assert torch.equal(up.codes, recs[(1, 0)][0].codes) and ml5_boot.read(str(d), 1, 0, "gate_proj") is None and len(opens) == 2
    # MUTANT: the source without the adapter's names -> through the adapter's read, four opens per expert
    class NoNames:                                                      # the adapter as the source saw it before: its own read, no names
        expert_keys = None

        def __getattr__(self, name):
            return getattr(ml5_boot, name)

        def read(self, *a):
            return ml5_boot.read(*a)

    old = cs.ThreadShardSource(str(d))
    old.fmt = types.SimpleNamespace(adapter=NoNames, ops=old.fmt.ops)
    opens.clear()
    assert same(old.native_expert(0, 0), 0, 0) and len(opens) == 4


def test_the_room_copys_helper_lane_keeps_its_thread_across_jobs(monkeypatch):
    """The copy job's coordinator runs on a persistent worker (formhp_sched_thread); its helper lanes were a new thread per job, the
    default being two lanes -- so lane 1's per-thread shard handles were opened again in every job (a header parse with the GIL held per
    shard and job, in the middle of a prefill). Now the helper lane is the persistent worker of its name. MUTANT: the switch off =
    a fresh thread per job."""
    import threading

    import test_formhp_rc_1104 as R

    from flliper.srt import formhp_room_copy as rc
    from flliper.srt import formhp_sched_thread as st

    def two_jobs():
        seen = []

        class Src(R._FakeSrc):
            def fill(self, row, l, e):
                seen.append(threading.current_thread())               # the objects stay referenced: two threads are two objects
                return super().fill(row, l, e)

        for _job in range(2):
            store = R._WStore()
            src = Src(store)
            items = [(0, e, e) for e in range(4)]
            obj, job = R._mk_rc(store, src, rc._split_lanes(items, 2))
            obj._run(job)                                              # this thread is the coordinator = lane 0
            assert job["finished"].is_set() and job["error"] is None and sorted(d[:3] for d in job["done"]) == sorted(items)
        helpers = [t for t in seen if t is not threading.current_thread()]
        assert len(helpers) == 4 and {t.name for t in helpers} == {"formhp-room-copy-1"}     # two items of lane 1 in each job
        return len({id(t) for t in helpers})

    st.reset_for_tests()
    monkeypatch.delenv(st.ENV, raising=False)
    assert two_jobs() == 1                                             # ONE thread served lane 1 of both jobs
    st.reset_for_tests()
    monkeypatch.setenv(st.ENV, "0")
    assert two_jobs() == 2                                             # the thread per job of before
    st.reset_for_tests()


# ---- nemochonk-1219 (e13): another file's fake must not reach this file's driver tests ----------------------------------------------
def test_the_driver_tests_of_this_file_are_green_after_the_central_tests_in_one_process():
    """Side machine 19./20.12.2026, 30 test files in ONE process: ``test_the_one_distributor_plans_on_three_cards...`` and
    ``test_the_buffer_swap_sees_the_3080s...`` red (``t3080 == (2,)``), green alone and as this file. Narrowed down file by file:
    only after test_formhp_central_1118.py -- it assigned a fake ``lend_chain`` to the CLASS ``CascadeSwapDriver`` and never put
    the real method back, so every later test of the process planned over the fake's stages. (The Hauptverteiler's target order,
    suspected first, returns a permutation: it cannot drop a stage.) That file restores the method after each of its tests now;
    THIS test runs the order that was red, in a child process: one central test that assigns the fake, then the driver test."""
    import subprocess

    here = os.path.dirname(os.path.abspath(__file__))
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:warnings", "-p", "no:cacheprovider",
           os.path.join(here, "test_formhp_central_1118.py") + "::test_a_hot_v100_expert_goes_up_into_the_5090_buffer_cold_one_out_first",
           os.path.join(here, "test_formhp_expert_kind_1219.py") + "::test_the_buffer_swap_sees_the_3080s_on_a_boot_without_a_v100"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=dict(os.environ))
    assert r.returncode == 0 and "2 passed" in r.stdout, (r.stdout[-1800:], r.stderr[-600:])


# ---- nemochonk-1219 (e15): the copy-ahead estimates a self-routing model's next block on the model's own route rows ---------------
def _ml5_small_model():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"))
    import nc_ref as R

    from flliper.srt.configs.mistral_large_5 import FFN_MOE, mistral_large_5_config_from_params
    from flliper.srt.models import mistral_large_5 as M

    torch.manual_seed(9)
    cfg = mistral_large_5_config_from_params(R.small_params())
    model = M.MistralLarge5TextModel(cfg, dtype=torch.float32)
    M.load_checkpoint(model, R.random_weights(R.small_params(), seed=11).items())
    moes = [model.blocks[str(b)].moe for b in model.block_ids if model.blocks[str(b)].spec.ffn == FFN_MOE]
    return cfg, model, moes, M


def test_the_copy_ahead_router_of_a_block_is_that_blocks_own_routing_on_the_streams():
    """Device 19.12. (boot e9D): 'FORMHP-COPYAHEAD estimate on: layers=28 routers=0', 'GATE closed reason=no_router count=256 ...
    registered=28', not one 'COPYAHEAD SLOTS ON' in any Mistral boot. The estimator reads the router of MoE block L + 1 as
    block.mlp.gate on the window's rows; these blocks keep the router inside the MoE module and route on their OWN normed read of the
    residual streams (the experts get a latent). The model's adapter hands the estimator each block's routing keys on the streams a
    window passes along: the plain top-k of the estimator IS that block's routing for those streams."""
    from flliper.srt.layers.moe import formhp_copy_ahead as CA

    cfg, model, moes, M = _ml5_small_model()
    assert len(moes) >= 2 and CA.class_gate(type(model)) == (True, "model adapter")
    blocks = model.formhp_copy_ahead_layers(list(range(len(moes))))
    assert sorted(blocks) == list(range(len(moes))) and all(b.mlp.moe is moes[o] for o, b in blocks.items())
    assert sorted(model.formhp_copy_ahead_layers([0])) == [0]                    # only the runtime's layers
    g = torch.Generator().manual_seed(4)
    T, S, d = 9, int(cfg.num_residual_streams), int(cfg.hidden_size)
    streams = torch.randn(T, S, d, generator=g)
    for o, moe in enumerate(moes):
        shortcut = M._read_rms(streams, moe.shortcut_read_logit, moe.shortcut_norm, moe.eps, streams.dtype, moe, "_f_shortcut")
        want, _w = moe.route(shortcut)                                             # the block's real routing of these rows
        got = CA.estimate_ids(blocks[o].mlp, streams)
        assert torch.equal(got, want.to(torch.int64)), o
        assert torch.equal(CA.estimate_ids(blocks[o].mlp, shortcut), want.to(torch.int64))   # rows that already are the read
        cfgk = blocks[o].mlp.topk.topk_config
        assert cfgk.top_k == moe.top_k and not cfgk.use_grouped_topk and cfgk.correction_bias is None
    # two blocks do not route alike on the same streams (each its own read weights, norm, gate): the adapter is per block
    assert not torch.equal(CA.estimate_ids(blocks[0].mlp, streams), CA.estimate_ids(blocks[1].mlp, streams))
    # the experts' rows (the latent) are NOT a router input: refused by name, never estimated on
    with pytest.raises(CA.EstimateRefused, match="not this block's router input"):
        CA.estimate_ids(blocks[0].mlp, torch.randn(T, int(cfg.moe_latent_size), generator=g))
    # the estimator's own wiring: the layers are the adapter's, the gate finds its router
    est = CA.CopyAheadEstimate.__new__(CA.CopyAheadEstimate)
    est.learner = None
    assert CA.CopyAheadEstimate.install_layers(est, model, list(range(len(moes)))) == len(moes)
    assert all(getattr(est.layers[o].mlp, "gate", None) is not None for o in range(len(moes)))


def test_route_keys_is_the_routing_of_route_bit_for_bit():
    """``route`` was split into ``route_keys`` + the top-k so the estimator and the block share ONE definition of the keys: the
    ids and weights of ``route`` are what the old body computed (re-derived here by hand), with and without the bias, in both spaces."""
    import torch.nn.functional as F

    _cfg, _model, moes, _M = _ml5_small_model()
    moe = moes[0]
    x = torch.randn(7, moe.gate.shape[1], generator=torch.Generator().manual_seed(2))
    bias0 = moe.router_biases
    for space, bias in (("score", bias0), ("logit", bias0), ("score", None)):
        moe.bias_space, moe.router_biases = space, bias
        logits = F.linear(x.float(), moe.gate.float())
        scores = torch.sigmoid(logits)
        keys = scores if bias is None else ((logits + bias) if space == "logit" else (scores + bias))
        ids = keys.topk(moe.top_k, dim=-1).indices
        w = scores.gather(1, ids)
        w = w / w.sum(-1, keepdim=True) * moe.scale
        got_ids, got_w = moe.route(x)
        assert torch.equal(got_ids, ids) and torch.equal(got_w, w), (space, bias is None)
        assert torch.equal(moe.route_keys(x)[0], keys)


def test_a_self_routing_models_route_rows_reach_the_window_and_only_the_window(monkeypatch):
    from flliper.srt import formhp_worker_forward as fw

    seen = []

    class Rt:
        graph = None
        lanes = None

        def moe_forward(self, layer, h, ids, w, shared_out=None):
            seen.append((layer, fw.window_route_rows()))
            return h

    monkeypatch.setattr(fw, "get_formhp_host_runtime", lambda: Rt())
    monkeypatch.setattr(fw._pf, "active", lambda: False)
    h, ids, w = torch.zeros(4, 8), torch.zeros(4, 2, dtype=torch.int64), torch.ones(4, 2)
    rows = torch.ones(4, 3, 16)
    assert fw.window_route_rows() is None
    fw.formhp_host_routed(5, h, ids, w, route_rows=rows)
    fw.formhp_host_routed(6, h, ids, w)                                           # a model whose router reads the experts' rows
    assert seen[0][0] == 5 and seen[0][1] is rows and seen[1] == (6, None) and fw.window_route_rows() is None
    # an empty window does not touch the slot; an exception inside the window leaves no rows behind
    fw.formhp_host_routed(7, h[:0], ids[:0], w[:0], route_rows=rows[:0])
    assert len(seen) == 2

    class Boom(Rt):
        def moe_forward(self, *a, **k):
            raise RuntimeError("x")

    monkeypatch.setattr(fw, "get_formhp_host_runtime", lambda: Boom())
    with pytest.raises(RuntimeError):
        fw.formhp_host_routed(5, h, ids, w, route_rows=rows)
    assert fw.window_route_rows() is None
    # the prefill graph's break carries them the same way (cut to the live rows)
    from flliper.srt import formhp_pfgraph as pf

    got = []
    monkeypatch.setattr(pf, "live_rows", lambda t: 3)
    real = pf._pf_moe_window

    def inner(h_, ids_, w_, shared_, out_, layer_, route_rows_=None):
        if route_rows_ is not None:
            return real(h_, ids_, w_, shared_, out_, layer_, route_rows_)
        got.append(fw.window_route_rows())

    monkeypatch.setattr(pf, "_pf_moe_window", inner)
    real(h, ids, w, None, torch.empty_like(h), 2, rows)
    assert len(got) == 1 and tuple(got[0].shape) == (3, 3, 16) and fw.window_route_rows() is None
    # the model side: the block hands its streams to its MoE, the MoE to the Form B window
    src = open(os.path.join(os.path.dirname(fw.__file__), "models", "mistral_large_5.py")).read()
    assert "with route_rows_scope(streams):" in src and "formhp_host_routed(self.formb_ordinal, latent.contiguous(), ids, w, route_rows=window_route_rows(), beside=beside)" in src
    win = open(fw.__file__).read()
    assert "ca.begin_window(layer, h_est, ids, T, L, self.cpu_tier.max_rows" in win


def test_a_copy_ahead_pair_is_sized_by_the_cold_experts_of_a_layer():
    """It was max(need, 32) rows a pair whatever lay cold -- 3 pairs x 32 x 3.19 MiB = 306 MiB on Mistral Large 5 for 2 cold experts a
    layer. ONE function, read by the allocation and (formhp_vram_ledger.copy_ahead_slots_book_mib, the plan's post) by the booking.
    The Qwen operation's numbers do not move."""
    import test_formhp_ca_slots_1106 as CSL

    CS = CSL.CS
    assert CS.ca_pair_rows(2, 2) == 8 and CS.ca_pair_rows(0, 2) == 8 and CS.ca_pair_rows(0, 1) == 8
    assert CS.ca_pair_rows(0, 0) == 0 and CS.ca_pair_rows(3, 0) == 8             # nothing cold: nothing held until something is asked
    assert CS.ca_pair_rows(16, 110) == 32 and CS.ca_pair_rows(0, 110) == 32 == CS.ca_pair_rows(5, None)   # Qwen: 110 cold a layer -> one wave, as before
    assert CS.ca_pair_rows(40, 110) == 40 and CS.ca_pair_rows(33, 2) == 40       # a larger request is served, rounded up to 8
    assert 3 * CS.ca_pair_rows(0, 110) * 2764992 / 2**20 == pytest.approx(253.1, abs=0.1)     # Qwen's booked 253 MiB
    assert 3 * CS.ca_pair_rows(0, 2) * 3342336 / 2**20 == pytest.approx(76.5, abs=0.1)        # Mistral, 2 cold a layer
    # the allocation reads it: 10 experts a layer in the arena (no live-row mirror) -> 16 rows a pair, not 32
    cs = CSL._cs()
    assert cs._ca_cold_max() == CSL.E == 10
    CSL._fill(cs, 1, [1, 2])
    assert cs._ca_slots["cap"] == 16 == CS.ca_pair_rows(2, 10)
    cs.live_rows = lambda layer: [0, 1]                                           # the tier map's mirror: 2 CPU-tier experts a layer
    assert cs._ca_cold_max() == 2
    cs.ca_release_slots("test")
    CSL._fill(cs, 2, [0, 1])
    assert cs._ca_slots["cap"] == 8
    cs.live_rows = lambda layer: (_ for _ in ()).throw(RuntimeError("unreadable"))
    assert cs._ca_cold_max() is None                                              # unreadable: one wave, the size of before


# ---- nemochonk-1219 (e16): the continuous exchange's SEARCH TIME ------------------------------------------------------------------
def _xchg_rig(monkeypatch, lazy=True):
    import test_formhp_bufswap_integration_1120 as BI

    BI.ke.set_boot_tokens(None)
    BI.ke.install(None)
    for key in list(BI.BX.STATS):
        BI.BX.STATS[key] = 0.0 if isinstance(BI.BX.STATS[key], float) else (0 if isinstance(BI.BX.STATS[key], int) else BI.BX.STATS[key])
    monkeypatch.setenv("FLLIPER_FORMHP_BUFSWAP_XCHG_LAZY", "1" if lazy else "0")
    rig = BI.Rig(monkeypatch, plan_thread=False, xchg=True)
    rig.settle()
    return BI, rig


def test_the_exchange_does_not_scan_while_no_card_has_an_unoccupied_row(monkeypatch):
    """Device 20.12.2026 (the plan without buffer rows, 'NO BUFFER ROW on 84 of 84 cells'): 'xchg_scans=1491
    xchg_scan_ms_sum=6784.5 ... xchg_no_buffer=125109 ... switched_moves=0' -- 6.8 s of the scheduler thread in two minutes to find, at
    every boundary, that nothing can land anywhere. No unoccupied row on any card = no scan (no snapshot, no row list); a row that
    becomes free is seen at the next boundary. MUTANT (the pre-check answers False): the scans run again, and launch nothing either."""
    BI, rig = _xchg_rig(monkeypatch)
    BX, SC = BI.BX, BI.SC
    try:
        placed = np.asarray(rig.w.mirror.tier_of).copy()
        assert not rig.bx._no_row_anywhere(placed)                                 # every card has its buffer row
        full = lambda self_, l, tier: int(np.count_nonzero(np.asarray(self_.executor.tables.tier_of)[int(l)] == int(tier)))  # noqa: E731
        with monkeypatch.context() as m:
            m.setattr(SC.CascadeSwapDriver, "_cap", full)                           # every card born full: rows = experts
            m.setattr(SC.CascadeSwapDriver, "_spares", lambda self_, l, tier, taken=None: [])   # ... and so says the spare rule
            assert rig.bx._no_row_anywhere(placed)
            snaps = []
            real_inputs = rig.bx._xchg_inputs
            m.setattr(rig.bx, "_xchg_inputs", lambda: snaps.append(1) or real_inputs())
            rig.heat[:, 7] = 20.0                                                   # hot experts that WOULD be exchanged
            rig.heat[:, 8] = 15.0
            s0, k0, x0 = BX.STATS["xchg_scans"], BX.STATS["xchg_no_row_skips"], BX.STATS.get("xchg_launched", 0)
            for _ in range(40):
                rig.heat += 1e-6                                                    # the decode keeps counting: every boundary is a new signature
                rig.boundary()
            n_b = BX.STATS["xchg_scans"] - s0 + BX.STATS["xchg_no_row_skips"] - k0     # boundaries that reached the pre-check
            assert n_b >= 40 and BX.STATS["xchg_scans"] - s0 == n_b // BX.XCHG_EXACT_EVERY == len(snaps)   # every 32nd scans anyway (the spare rule's last word)
            assert BX.STATS["xchg_no_row_skips"] - k0 >= 38
            assert BX.STATS.get("xchg_launched", 0) == x0 and np.array_equal(placed, np.asarray(rig.w.mirror.tier_of))
            assert " xchg_no_row_skips=" in rig.bx.line()
            # MUTANT: without the pre-check every boundary scans -- and still launches nothing (the same result, the old price)
            m.setattr(BX.BufSwapHost, "_no_row_anywhere", lambda self_, T0: False)
            for _ in range(BX.XCHG_EXACT_EVERY + 8):
                rig.heat += 1e-6
                rig.boundary()
            assert BX.STATS["xchg_scans"] - s0 >= 40 and len(snaps) >= 40 and BX.STATS["xchg_no_buffer"] > 0
            assert BX.STATS.get("xchg_launched", 0) == x0 and np.array_equal(placed, np.asarray(rig.w.mirror.tier_of))
        rig.heat += 1e-6                                                            # the rows are back: the hot experts reach the 5090
        rig.settle()
        want = BI._by_heat_target(rig)
        assert BI._on_host(rig) == {k for k, t in want.items() if t == BI.H} and BX.STATS.get("xchg_launched", 0) > x0
        rig.finish()
    finally:
        BI.ke.install(None)


def test_a_full_card_whose_hottest_candidate_is_a_cpu_expert_is_passed_without_its_row_list(monkeypatch):
    """Device 20.12.2026 (two CPU experts a layer under full cards): 'xchg_cpu_hot_full=134739' in 3720 scans -- 36 row
    lists a scan to end at 'the hottest candidate is a CPU expert: no exchange with the CPU tier'. The estimate pass knows it
    before the row list. Same counter, same tables with the shortcut and without (the exact body)."""
    out = {}
    for lazy in (True, False):
        BI, rig = _xchg_rig(monkeypatch, lazy=lazy)
        BX, SC = BI.BX, BI.SC
        try:
            T, SL, CR = rig.w.mirror.tier_of, rig.w.mirror.slot_of, rig.w.mirror.cpu_row
            assert not (np.asarray(T) == BI.C).any()
            l = 0
            e = int(np.flatnonzero(np.asarray(T)[l] == BI.P2)[0])                   # an expert of the slowest card goes to the CPU tier
            r = next(i for i, row in rig.w.store.cpu[l].items()) if isinstance(rig.w.store.cpu[l], dict) else 0
            rig.w.store.cpu[l][r].v = float(e)
            T[l][e], SL[l][e], CR[l][e] = BI.C, -1, r
            occ = sorted(int(x) for x in np.asarray(SL)[l][np.asarray(T)[l] == BI.P2].tolist())
            rig.caps[(l, BI.P2)] = (max(occ) + 1 if occ else 0) + (0 if occ and len(occ) < max(occ) + 1 else 1)   # exactly ONE unoccupied row
            for tier in (BI.H, BI.P1, BI.P2):
                assert len(SC.CascadeSwapDriver._spares(rig.d, l, tier)) == 1, tier  # every card of the layer: its buffer row, no free place
            rig.heat[l, e] = 99.0                                                   # ... and the CPU expert is the hottest of the layer
            asked = []
            real = SC.CascadeSwapDriver._spares
            monkeypatch.setattr(SC.CascadeSwapDriver, "_spares", lambda self_, ll, tier, taken=None: asked.append((int(ll), int(tier))) or real(self_, ll, tier, taken))
            rig.bx._xchg_scan_no = 0                                                # not the every-32nd exact scan
            rig.bx._xchg_sig = None
            c0, before = BX.STATS["xchg_cpu_hot_full"], np.asarray(T)[l].copy()
            rig.bx.exchange_now()
            lists_l = [a for a in asked if a[0] == l]
            assert BX.STATS["xchg_cpu_hot_full"] - c0 == 3                           # the 5090, the 3080 and the slowest card of this layer
            assert np.array_equal(before, np.asarray(T)[l]) and not any(f.moves and int(f.moves[0][0]) == l for f in rig.bx.flights)
            out[lazy] = (len(lists_l), np.asarray(T).copy())
            monkeypatch.setattr(SC.CascadeSwapDriver, "_spares", real)
        finally:
            BI.ke.install(None)
    assert out[True][0] == 0 and out[False][0] >= 3                                  # no row list with the shortcut; one a card without
    assert np.array_equal(out[True][1][0], out[False][1][0])


def test_a_slow_scan_is_named_with_its_phases(monkeypatch, caplog):
    """'xchg_scan_ms_max=504.1' (device 20.12.) / 2538.9 (the Qwen operation 07.-18.12.) said that a scan took half a second and more
    of the scheduler thread, never where. Every scan above SLOW_SCAN_MS is counted, and named with its phases at most once per
    SLOW_SCAN_LOG_S."""
    import logging

    BI, rig = _xchg_rig(monkeypatch)
    BX = BI.BX
    try:
        monkeypatch.setattr(BX, "SLOW_SCAN_MS", 0.0)                                # every scan counts as slow here
        n0 = BX.STATS["xchg_slow_scans"]
        with caplog.at_level(logging.WARNING):
            for _ in range(6):
                rig.heat += 1e-6
                rig.boundary()
        assert BX.STATS["xchg_slow_scans"] - n0 >= 6
        lines = [r.getMessage() for r in caplog.records if "FORMHP-BUFSWAP SLOW-SCAN" in r.getMessage()]
        assert len(lines) == 1                                                       # at most one line per SLOW_SCAN_LOG_S
        for field in ("ms=", "cpu_ms=", "inputs_ms=", "est_ms=", "launch_ms=", "loop_ms=", "row_lists=", "slow_scans="):
            assert field in lines[0], field
        assert " xchg_slow_scans=" in rig.bx.line()
        for field in (" xchg_inputs_ms_sum=", " xchg_launch_ms_sum=", " xchg_row_lists="):   # where the scans' time goes, summed like xchg_scan_ms_sum
            assert field in rig.bx.line(), field
        assert 0.0 <= BX.STATS["xchg_inputs_ms_sum"] + BX.STATS["xchg_launch_ms_sum"] <= BX.STATS["xchg_scan_ms_sum"] + 1.0
        rig.finish()
    finally:
        BI.ke.install(None)


# ---- nemochonk-1219 (e17): MXFP4 scales below the fp16 range on the V100 -- admitted only for provably dead units -------------------
def _tm_record(H=64, I=128, seed=3):
    """One raw MXFP4 record as the TurboMind path reads it: {proj: (packed codes uint8 [N, K/2], e8m0 bytes [N, K/32])}, scales in range."""
    g = torch.Generator().manual_seed(seed)
    rec = {}
    for p, (n, kk) in (("gate_proj", (I, H)), ("up_proj", (I, H)), ("down_proj", (H, I))):
        rec[p] = (torch.randint(0, 256, (n, kk // 2), dtype=torch.uint8, generator=g), torch.randint(115, 124, (n, kk // 32), dtype=torch.uint8, generator=g))
    return rec


def _tm_dense(spec, rec, low_ok):
    """float64 weights of a record as the kernel form holds them: code value x fp16 scale (the 32-group's scale on both 16-groups)."""
    e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float64)
    out = {}
    for p in rec:
        codes, sc16 = spec.to_kernel(p, rec[p][0], rec[p][1], low_ok=low_ok.get(p)) if low_ok is not None else spec.to_kernel(p, rec[p][0], rec[p][1])
        out[p] = (e2m1[codes.long()] * sc16.double().repeat_interleave(16, 0)).t().contiguous()      # [N, K]
    return out


def test_a_scale_below_the_fp16_range_is_admitted_on_the_v100_only_for_a_provably_dead_unit():
    """The V100's TurboMind stages hold MXFP4 scales as fp16; 2^-25 and below is no fp16 number and the path refused the whole checkpoint
    by name. Mistral Large 5 has 1.26 % of its w1 scales there (down to 2^-66) -- in hidden units whose w2 column is exactly zero. Such a
    scale is held as an exact 0 when the RECORD proves the unit dead (no output value can change); every other case is the refusal of
    before. The one expert with tiny w1 rows AND tiny non-zero w2 columns stays refused."""
    from flliper.srt.layers.moe import formhp_v100_experts_tm as TM

    H, I = 64, 128
    spec = TM.Mxfp4Spec.__new__(TM.Mxfp4Spec)
    spec.ckpt, spec.H, spec.I = "", H, I
    rec = _tm_record(H, I)
    assert spec.admit(rec) == {}                                                    # every scale in range: nothing to admit
    strict = _tm_dense(spec, rec, None)
    # a DEAD unit: hidden unit 5 has scales below the range in gate and up, its column of the down matrix is exactly zero (codes 0 / -0)
    dead = {p: (rec[p][0].clone(), rec[p][1].clone()) for p in rec}
    dead["up_proj"][1][5, 0], dead["up_proj"][1][5, 1], dead["gate_proj"][1][5, 1] = 61, 102, 90
    dead["down_proj"][0][:, 2] &= 0x0F                                              # column 5 = the HIGH nibble of byte 2 -> code 0 in every row
    dead["down_proj"][0][::2, 2] |= 0x80                                            # ... and -0 in half of them (still exactly zero)
    with pytest.raises(TM.V100ExpertsError, match=r"outside 103\.\.142"):
        spec.to_kernel("up_proj", *dead["up_proj"])                                 # the conversion alone refuses, as before
    ok = spec.admit(dead)
    assert sorted(ok) == ["gate_proj", "up_proj"] and int(ok["up_proj"].sum()) == 2 and int(ok["gate_proj"].sum()) == 1
    codes, sc16 = spec.to_kernel("up_proj", *dead["up_proj"], low_ok=ok["up_proj"])
    assert sc16.dtype == torch.float16 and tuple(sc16.shape) == (H // 16, I)
    assert float(sc16[0, 5]) == 0.0 == float(sc16[1, 5]) == float(sc16[2, 5]) == float(sc16[3, 5])   # both 32-groups of unit 5 (H = 64): exact zeros
    held = _tm_dense(spec, dead, ok)
    exact = {p: v.clone() for p, v in _tm_dense(spec, {p: (dead[p][0], rec[p][1]) for p in dead}, None).items()}   # the same codes at in-range scales ...
    e2 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float64)
    cu = torch.stack([dead["up_proj"][0] & 15, dead["up_proj"][0] >> 4], -1).reshape(I, H).long()
    cg = torch.stack([dead["gate_proj"][0] & 15, dead["gate_proj"][0] >> 4], -1).reshape(I, H).long()
    su = torch.exp2(dead["up_proj"][1].double() - 127).repeat_interleave(32, 1)     # ... and the checkpoint's TRUE float64 weights of the record
    sg = torch.exp2(dead["gate_proj"][1].double() - 127).repeat_interleave(32, 1)
    Wu, Wg, Wd = e2[cu] * su, e2[cg] * sg, held["down_proj"]
    assert float(Wd[:, 5].abs().sum()) == 0.0 and torch.equal(held["down_proj"], exact["down_proj"])
    x = torch.randn(9, H, dtype=torch.float64, generator=torch.Generator().manual_seed(1))

    def out(wg, wu, wd):                                                            # the gated expert in float64
        gt = x @ wg.T
        return (gt / (1 + torch.exp(-gt)) * (x @ wu.T)) @ wd.T

    assert torch.equal(out(Wg, Wu, Wd), out(held["gate_proj"], held["up_proj"], Wd))   # NO output value changes: the unit is dead
    assert not torch.equal(Wu, held["up_proj"])                                     # although the unit's own weights do
    # a LIVE unit with such a scale: refused by name, with the count
    live = {p: (dead[p][0].clone(), dead[p][1].clone()) for p in dead}
    live["down_proj"][0][7, 2] |= 0x30                                              # one non-zero code in column 5
    with pytest.raises(TM.V100ExpertsError, match=r"outside 103\.\.142.* in 1 LIVE hidden unit"):
        spec.admit(live)
    # the down matrix: a scale below the range on zero codes is inert, on a non-zero code it is refused
    dn = {p: (rec[p][0].clone(), rec[p][1].clone()) for p in rec}
    dn["down_proj"][1][3, 1] = 80
    with pytest.raises(TM.V100ExpertsError, match=r"down_proj: e8m0 scale codes .* on 1 group\(s\) with non-zero codes"):
        spec.admit(dn)
    dn["down_proj"][0][3, 16:32] = 0x80                                             # the 32 codes of group 1 of row 3: 0 / -0
    ok = spec.admit(dn)
    assert sorted(ok) == ["down_proj"] and int(ok["down_proj"].sum()) == 1
    assert torch.equal(_tm_dense(spec, dn, ok)["down_proj"], _tm_dense(spec, {**dn, "down_proj": (dn["down_proj"][0], rec["down_proj"][1])}, None)["down_proj"])
    # a code ABOVE the range is never admitted, whatever the mask says
    hi = {p: (rec[p][0].clone(), rec[p][1].clone()) for p in rec}
    hi["up_proj"][1][0, 0] = 143
    assert spec.admit(hi) == {}
    with pytest.raises(TM.V100ExpertsError, match=r"outside 103\.\.142"):
        spec.to_kernel("up_proj", *hi["up_proj"], low_ok=torch.ones_like(hi["up_proj"][1], dtype=torch.bool))
    # in range: the conversion with and without the question is the same tensor
    c0, s0 = spec.to_kernel("up_proj", *rec["up_proj"])
    c1, s1 = spec.to_kernel("up_proj", *rec["up_proj"], low_ok=torch.zeros_like(rec["up_proj"][1], dtype=torch.bool))
    assert torch.equal(c0, c1) and torch.equal(s0, s1) and torch.equal(strict["up_proj"], _tm_dense(spec, rec, {})["up_proj"])
    # a slot loaded with such a 0 cannot be rebuilt from the arena: named
    with pytest.raises(TM.V100ExpertsError, match="a scale held as 0"):
        spec.from_kernel("up_proj", codes, sc16)


# ---- nemochonk-1219 (e18a): WHERE the buffer row is missing -- the periodic FORMHP-BUFSWAP line names the cells ------------------------
def test_the_bufswap_line_names_the_cells_without_an_unoccupied_row_and_the_cells_the_scans_counted(monkeypatch):
    """Device 20.12.2026 (K/V ladder, launcher_boot_ncl11): the boot said 'every one of the 84 (layer, card) cells has an
    unoccupied row', a minute later 'xchg_no_buffer=5947 ... xchg_buffer_restores=7' -- and no line said on which card the row was
    missing (the cells were named at the boot only). The minute line now carries the census of that moment and the cells the scans
    counted, by tier. ONE census: formhp_construct.buffer_row_census is the same function's answer."""
    import re

    BI, rig = _xchg_rig(monkeypatch)
    BX, SC = BI.BX, BI.SC
    from flliper.srt import formhp_construct as fc
    try:
        T = np.asarray(rig.w.mirror.tier_of)
        cells, bad = BX.buffer_cells_without(rig.d)
        assert cells == 3 * T.shape[0] and bad == []                                 # the rig is born with a buffer row everywhere
        line = rig.bx.line()
        assert f" cells_no_row=0/{cells}" in line and " by_tier=" not in line and " no_buffer_by_tier=" not in line
        assert fc.buffer_row_census(rig.d) == (cells, 0, [])
        # the slowest card of the first and the last layer loses its unoccupied row (rows = experts): the census names exactly these two cells
        la, lb = 0, int(T.shape[0]) - 1
        assert lb > la
        real_cap = SC.CascadeSwapDriver._cap
        occ = lambda l, tier: int(np.count_nonzero(np.asarray(rig.d.executor.tables.tier_of)[int(l)] == int(tier)))  # noqa: E731
        hit = {(la, BI.P2), (lb, BI.P2)}
        with monkeypatch.context() as m:
            m.setattr(SC.CascadeSwapDriver, "_cap", lambda self_, l, tier: occ(l, tier) if (int(l), int(tier)) in hit else real_cap(self_, l, tier))
            cells2, bad2 = BX.buffer_cells_without(rig.d)
            assert cells2 == cells and set(bad2) == hit
            assert fc.buffer_row_census(rig.d) == (cells, 2, sorted(hit))
            line = rig.bx.line()
            assert f" cells_no_row=2/{cells} by_tier={BI.P2}:2 first=L{la}/t{BI.P2},L{lb}/t{BI.P2}" in line
        # every card full (the plan without buffer rows): the scans count xchg_no_buffer, and the line says on which tier and cell
        full = lambda self_, l, tier: occ(l, tier)  # noqa: E731
        with monkeypatch.context() as m:
            m.setattr(SC.CascadeSwapDriver, "_cap", full)
            m.setattr(SC.CascadeSwapDriver, "_spares", lambda self_, l, tier, taken=None: [])
            m.setattr(BX.BufSwapHost, "_no_row_anywhere", lambda self_, T0: False)     # the scans run (the pre-check of e16 would skip them)
            rig.heat[:, 7] = 20.0
            n0 = BX.STATS["xchg_no_buffer"]
            for _ in range(6):
                rig.heat += 1e-6
                rig.boundary()
            counted = BX.STATS["xchg_no_buffer"] - n0
            assert counted > 0
            line = rig.bx.line()
            assert f" cells_no_row={cells}/{cells} by_tier=" in line
            mt = re.search(r" no_buffer_by_tier=(\S+) no_buffer_cells=(\d+) no_buffer_top=(\S+)", line)
            assert mt, line
            by = {int(a): int(b) for a, b in (x.split(":") for x in mt.group(1).split(","))}
            assert sum(by.values()) == counted == sum(rig.bx._no_buffer_cells.values())  # every count has its cell
            assert set(by) <= {BI.H, BI.P1, BI.P2} and int(mt.group(2)) == len(rig.bx._no_buffer_cells)
            assert re.fullmatch(r"(L\d+/t\d+:\d+)(,L\d+/t\d+:\d+){0,3}", mt.group(3))
        # a stand-in driver without tables: the counters still print, the census names why it is missing
        with monkeypatch.context() as m:
            m.setattr(BX, "buffer_cells_without", lambda drv: (_ for _ in ()).throw(AttributeError("no tables")))
            assert " cells_no_row=?(AttributeError)" in rig.bx.line() and " xchg_no_buffer=" in rig.bx.line()
        rig.finish()
    finally:
        BI.ke.install(None)


# ---- nemochonk-1219 (e19a): the launches' clock of the continuous exchange, split ---------------------------------------------------------
def test_the_launches_clock_names_the_rings_readiness_and_the_cards_orders(monkeypatch):
    """Device 20.12.2026 (run A', the exchange on three cards): 'xchg_launch_ms_sum=11285.4' for 8431 groups -- 62 % of the
    scans' time on the scheduler thread -- of which 'host_land_ms_sum=2079.2' + 'peer_lease_ms_sum=112.3' had a name; 'ring_waits=8920'
    calls came back empty through the same clock. The rest is named now: the calls, the form ring's readiness question
    (ready_or_prefetch) and the lane board's post + the ring slot's hold. An instrument: the tables end where they ended before."""
    import time

    BI, rig = _xchg_rig(monkeypatch)
    BX = BI.BX
    try:
        names = ("xchg_launch_calls", "xchg_launched", "xchg_ready_ms_sum", "xchg_post_ms_sum", "xchg_launch_ms_sum", "loads_peer", "ring_waits")
        c0 = {k: BX.STATS.get(k, 0) for k in names}
        asked = {}

        def ready_or_prefetch(keys):                              # every record takes one boundary to be "read", and the question costs 3 ms
            time.sleep(0.003)
            ok = True
            for k in keys:
                k = (int(k[0]), int(k[1]))
                asked[k] = asked.get(k, 0) + 1
                ok = ok and asked[k] >= 2
            return ok

        for ring in rig.rings.values():
            ring.ready_or_prefetch = ready_or_prefetch
        rig.heat[0, 7] = 20.0
        rig.settle()
        d = {k: BX.STATS.get(k, 0) - c0[k] for k in names}
        assert d["xchg_launched"] >= 1 and d["ring_waits"] >= 1 and d["loads_peer"] >= 1
        assert d["xchg_launch_calls"] >= d["xchg_launched"] + d["ring_waits"]            # the empty calls are calls too
        assert d["xchg_ready_ms_sum"] >= 3.0 * d["xchg_launch_calls"] * 0.9              # the ring's question, per call and ring asked
        assert d["xchg_post_ms_sum"] > 0.0                                               # a card's order was posted and held
        assert d["xchg_launch_ms_sum"] + 0.5 >= d["xchg_ready_ms_sum"] + d["xchg_post_ms_sum"]   # both are PARTS of the launches' clock
        line = rig.bx.line()
        assert all(f" {k}=" in line for k in ("xchg_launch_calls", "xchg_ready_ms_sum", "xchg_post_ms_sum", "host_land_ms_sum", "peer_lease_ms_sum"))
        want = BI._by_heat_target(rig)
        assert BI._on_host(rig) == {k for k, t in want.items() if t == BI.H}             # the heat order is reached all the same
        rig.finish()
    finally:
        BI.ke.install(None)


# ---- nemochonk-1219 (e20): the copy-ahead slot pairs -- ONE size for rows AND bytes a row --------------------------------------------------
def test_the_copy_ahead_pairs_are_booked_at_the_bytes_their_rows_take(ml5_boot, monkeypatch, caplog):
    """Device 20.12.2026: 'FORMHP-COPYAHEAD SLOTS ON: 3 persistent pairs of 8 rows (81 MiB held ...)' beside the plan's 'copy-ahead
    slots 77' (324 against 306 at 32 rows): the rows agreed (ca_pair_rows), the bytes a row did not -- the pairs hold a cold expert's rows
    in the CPU tier's form (blocks with a 2-byte scale), the booking priced the card slot (expert_layer_bytes, 1-byte scales). 4 MiB
    allocated and not booked. ca_row_bytes / ca_pairs_bytes are the one size now; an allocation above it is named."""
    import logging

    import test_formhp_ca_slots_1106 as CSL
    from flliper.srt import formhp_model_geometry as fmg

    CS = CSL.CS
    monkeypatch.setattr(fmg, "boot_geometry", lambda: types.SimpleNamespace(hidden=768, moe_intermediate=4096))
    assert CS.CA_SLOT_PAIRS == 3 == CS.GpuStreamColdWave._CA_SLOTS
    assert CS.ca_row_bytes() == 3_538_944 == E.current().cpu_layer_bytes(768, 4096)      # the CPU rows of ONE Mistral expert (3.375 MiB)
    assert CS.ca_row_bytes() - 3_342_336 == 196_608                                       # the card slot's price lacked one byte a 32-group
    assert CS.ca_pairs_bytes(2) == 3 * 8 * 3_538_944 and CS.ca_pairs_bytes(2) / 2**20 == pytest.approx(81.0, abs=0.01)    # the device's 81 MiB
    assert CS.ca_pairs_bytes(110) / 2**20 == pytest.approx(324.0, abs=0.01)               # ... and its 324 MiB at one wave
    assert CS.ca_pairs_bytes(None) == CS.ca_pairs_bytes(110) and CS.ca_pairs_bytes(0) == 0
    assert CS.ca_pairs_bytes(2, need=12) == 3 * 16 * 3_538_944 and CS.ca_pairs_bytes(2, pairs=1) == 8 * 3_538_944
    # the allocation is checked against it: the stand-in's rows are far smaller than a Mistral expert's -> silence
    cs = CSL._cs()
    with caplog.at_level(logging.WARNING):
        CSL._fill(cs, 1, [1, 2])
    assert "SLOTS UNBOOKED" not in caplog.text and not cs.stats.get("ca_slot_overbook")
    got = sum(g.numel() * g.element_size() + d.numel() * d.element_size() for g, d in cs._ca_slots["bufs"])
    # ... and an expert form whose rows take MORE than the size function says is named, with the bytes
    cs.ca_release_slots("test")
    caplog.clear()
    monkeypatch.setattr(CS, "ca_row_bytes", lambda layer=None: 1)                       # a size function that says 1 B a row
    with caplog.at_level(logging.WARNING):
        CSL._fill(cs, 2, [1, 2])
    assert cs.stats.get("ca_slot_overbook") == 1 and "FORMHP-COPYAHEAD SLOTS UNBOOKED: 3 pairs of" in caplog.text
    assert f"take {got} B, the size function books {3 * cs._ca_slots['cap']} B" in caplog.text
    # no boot format readable: named once, the pairs are there
    cs.ca_release_slots("test")
    caplog.clear()
    monkeypatch.setattr(CS, "ca_row_bytes", lambda layer=None: (_ for _ in ()).throw(LookupError("no boot format")))
    with caplog.at_level(logging.WARNING):
        CSL._fill(cs, 3, [1, 2])
        cs.ca_release_slots("test")
        CSL._fill(cs, 4, [1, 2])
    assert caplog.text.count("SLOTS size not checked against its booking: LookupError") == 1 and cs._ca_slots is not None



# ---- nemochonk-1219 (e18): no priced card split without a measured slope of every card tier ---------------------------------------------
#: the REAL entries, with the running sums the stores carry (read 20.12.2026): the Qwen operation's of 18.12. (48 layers, boot
#: be678d82b17b, /srv/flliper/docker-acceptance/nf-formb/evidence/formhp-tier-cost.json) and Mistral Large 5's of 20.12. (28 layers)
QWEN_1218 = {"host": {"fixed_us": 45.399, "per_expert_us": 0.2926, "n": 266.0, "status": "fit",
                      "sums": [266.0, 264.649103, 11903.200543, 587811.801771, 15497.531248, 712380.286043, 982220.054417]},
             "peer": {"fixed_us": 65.447, "per_expert_us": 0.5545, "n": 12766.0, "status": "fit",
                      "sums": [12766.0, 12752.187946, 284903.3932, 7984234.94889, 992556.117449, 23072914.160149, 86420655.91613]},
             "cpu": {"fixed_us": 118.351, "per_expert_us": 64.516, "n": 12768.0, "status": "fit",
                     "sums": [12768.0, 251.284791, 1304.785674, 12245.588683, 113919.317112, 944458.64331, 242574557.497694]},
             "rows": 24, "boot": "be678d82b17b"}
ML5_1220 = {"host": {"fixed_us": 161.818, "per_expert_us": 0.0, "n": 17.91, "status": "kept",
                     "sums": [17.911701, 17.889993, 447.091213, 12286.807517, 2554.534089, 62343.709767, 392889.701862]},
            "peer": {"fixed_us": 148.482, "per_expert_us": 0.8625, "n": 517.19, "status": "kept",
                     "sums": [517.185596, 498.359465, 5189.531086, 113426.143977, 73867.650614, 783446.572177, 16123606.903347]},
            "cpu": {"fixed_us": 0.0, "per_expert_us": 308.6124, "n": 523.45, "status": "kept",
                    "sums": [523.44521, 39.938959, 42.294135, 46.749707, 12643.151736, 14253.607148, 21083683.391953]},
            "rows": 12, "boot": "nc"}


def _e18_heat(L=8, E=64, seed=5):
    """Routed-lookup counts with equal layer sums: concentrated layers beside flat ones (what makes a priced split move rows)."""
    g = np.random.default_rng(seed)
    h = np.empty((L, E))
    for l in range(L):
        z = 1.0 / np.arange(1, E + 1) ** (0.3 + 1.9 * l / (L - 1))
        h[l] = g.permutation(z / z.sum() * 1.0e6)
    return h


def test_the_card_split_is_priced_only_with_a_measured_slope_of_every_card_tier():
    """Computed 20.12.2026 on Mistral Large 5 (three cards, every expert has a card row): with the seed the layer slots put 27..509
    experts a layer on the 5090, with Qwen's real entry 44..509, with this model's entry as it is 71..190 -- and with the same entry and
    a host slope of 0.05 us 0..509. 'Fixed + per expert' without a slope is all-or-nothing per layer and flips on noise; the device
    says the 5090 has no slope to measure (host_marlin_ms 1.60 at 75 % of the lookups, 1.58 at 48 %). A card tier's per-expert term
    counts when it is positive AND told apart from zero by the entry's own sums; else the host holds the same count on every layer
    and the heat decides only who sits where. The Qwen operation's entry is measured: its plan is the plan of before, count for count."""
    import copy
    import dataclasses

    from flliper.srt import formhp_layer_slots as ls
    from flliper.srt import formhp_tier_cost as tc
    from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2

    L, E = 8, 64
    heat = _e18_heat(L, E)
    units = {TIER_HOST: 16 * L, TIER_PEER1: 24 * L, TIER_PEER2: 24 * L}                    # every expert has a card row (no cold set to choose)
    uni = {TIER_HOST: 16, TIER_PEER1: 24, TIER_PEER2: 24}
    alloc = lambda c: ls.allocate_layer_slots(heat, units, num_experts=E, uniform_slots=uni, top_k=4, costs=c)  # noqa: E731

    # WHICH tiers are measured -- the real entries
    assert tc.card_tiers_without_slope(QWEN_1218, 48) == {}                                 # host 4.1 se, peer 3.9 se
    bad = tc.card_tiers_without_slope(ML5_1220, 28)
    assert sorted(bad) == ["host", "peer"]
    assert "161.8+0/expert, n=17.91: no positive per-expert term" in bad["host"]
    assert "148.5+0.8625/expert" in bad["peer"] and "not told apart from zero (se 2.1" in bad["peer"] and "18.5 lines" in bad["peer"]
    noisy = copy.deepcopy(ML5_1220)
    noisy["host"]["per_expert_us"] = 0.05                                                   # the sign of noise: a positive term from the same sums
    assert "not told apart from zero (se 1.2" in tc.card_tiers_without_slope(noisy, 28)["host"]
    old = {t: {k: v for k, v in QWEN_1218[t].items() if k != "sums"} for t in ("host", "peer", "cpu")}   # an entry of before the sums
    assert tc.card_tiers_without_slope(old, 48) == {} and tc.card_tiers_without_slope(QWEN_1218) == {}  # ... is taken at its word

    # the SEED belongs to the model family it was measured on: a boot without a model plan profile (the Qwen plan) prices with it as ever,
    # a model with its own profile and no seed in it has none -- and one that carries its own seed prices with THAT
    from flliper.srt import formhp_plan as fpl

    assert fpl.model_profile() == {} and ls.branch_costs("", env={}).unpriced == () and ls.model_seed_costs() == (None, "")
    try:
        fpl.set_model_profile({"source": "a test model", ls.PROFILE_SEED_KEY: (1.5, 2.5, 60.0, 30.0, 40.0, 0.0)})
        own = ls.branch_costs("", env={})
        assert (own.host_us, own.peer_us, own.cpu_us, own.host_fixed_us, own.peer_fixed_us) == (1.5, 2.5, 60.0, 30.0, 40.0) and own.unpriced == ()
        assert "the model plan profile's tier_cost_seed_us (a test model)" in own.source
        fpl.set_model_profile({"source": "a test model"})
        seed = ls.branch_costs("", env={})
    finally:
        fpl.set_model_profile(None)
    assert (seed.host_us, seed.peer_us, seed.cpu_us) == ls.SEED_COSTS_US and [t for t, _w in seed.unpriced] == ["host", "peer"]
    assert "this model's plan profile carries no tier_cost_seed_us (a test model)" in seed.unpriced[0][1]
    # the five cases of the table: (costs, priced?)
    qwen = tc.costs_from_entry(QWEN_1218, "k", "store.json", num_layers=48)
    ml5 = tc.costs_from_entry(ML5_1220, "k", "store.json", num_layers=28)
    ml5_n = tc.costs_from_entry(noisy, "k", "store.json", num_layers=28)
    at_seed = copy.deepcopy(ML5_1220)
    at_seed["host"]["per_expert_us"] = 0.9
    ml5_s = tc.costs_from_entry(at_seed, "k", "store.json", num_layers=28)
    assert qwen.unpriced == () and ls.card_split_unpriced(qwen) == "" and ls.card_split_unpriced(None) == ""
    for c, tiers in ((seed, ["host", "peer"]), (ml5, ["host", "peer"]), (ml5_n, ["host", "peer"]), (ml5_s, ["host", "peer"])):
        assert [t for t, _w in c.unpriced] == tiers
        p = alloc(c)
        assert p.tier_split.startswith("tier host has no measured slope (") and "; tier peer has no measured slope (" in p.tier_split
        assert p.counts[TIER_HOST].tolist() == [16] * L                                     # the host: the same count on every layer, its capacity
        assert int(p.counts[TIER_PEER1].sum()) == 24 * L and int(p.counts[TIER_PEER2].sum()) == 24 * L and int(p.counts[TIER_CPU].sum()) == 0
        assert p.metrics.get("tier_split_uniform") == 1.0
        assert any(x.startswith("layer slots: tier split uniform -- tier host has no measured slope (") for x in ls.plan_lines(p))
        assert "no measured slope: host, peer" in c.describe()
    # Qwen's REAL entry: the plan of before, count for count (the same numbers handed in as plain costs = the path of every boot until now)
    plain = ls.BranchCosts(0.2926, 0.5545, 64.516, 45.399, 65.447, 118.351, "plain", 24)
    p_q, p_plain = alloc(qwen), alloc(plain)
    assert p_q.tier_split == "" and "tier_split_uniform" not in p_q.metrics
    assert all(np.array_equal(p_q.counts[t], p_plain.counts[t]) for t in p_plain.counts)
    assert not any(x.startswith("layer slots: tier split uniform") for x in ls.plan_lines(p_q))
    assert p_q.counts[TIER_HOST].min() < p_q.counts[TIER_HOST].max()                         # ... and it IS a split by heat and price
    # what the rule keeps out: this model's numbers taken as a price -- the host's count swings between the bounds with a slope of 0.05
    as_price = dataclasses.replace(ml5_n, unpriced=())
    p_bad = alloc(as_price)
    assert int(p_bad.counts[TIER_HOST].max()) - int(p_bad.counts[TIER_HOST].min()) >= 8
    # a cold set stays the lookup greedy's (by heat), whatever the card prices are: half the experts have no card row
    half = {TIER_HOST: 8 * L, TIER_PEER1: 12 * L, TIER_PEER2: 12 * L}
    p_c = ls.allocate_layer_slots(heat, half, num_experts=E, top_k=4, costs=ml5)
    p_g = ls.allocate_layer_slots(heat, half, num_experts=E, top_k=4, costs=None)
    assert np.array_equal(p_c.counts[TIER_CPU], p_g.counts[TIER_CPU]) and p_c.counts[TIER_CPU].min() < p_c.counts[TIER_CPU].max()
    hh, hi = p_c.counts[TIER_HOST], (E - p_c.counts[TIER_CPU]) - 2                          # the host: even, up to a layer's GPU experts less one a peer
    assert int(hh.sum()) == half[TIER_HOST] and (hh <= hi).all() and (hh >= 1).all()         # ... and it ends at its capacity
    free = hh[hh < hi]
    assert free.size and int(free.max()) - int(free.min()) <= 1                              # the same count wherever the bound does not bind
    # five cards (two capped partners, as the V100 are): a measured entry's plan is the plan of before there too; an unpriced one keeps
    # the host even, every card inside its capacity and the caps
    from flliper.srt.formhp_placement import peer_tier

    p3, p4 = peer_tier(2), peer_tier(3)
    u5 = {TIER_HOST: 10 * L, TIER_PEER1: 16 * L, TIER_PEER2: 16 * L, p3: 8 * L, p4: 8 * L}
    caps = {p3: 10, p4: 10}
    a5 = lambda c: ls.allocate_layer_slots(heat, u5, num_experts=E, top_k=4, costs=c, layer_caps=caps)  # noqa: E731
    q5, pl5, m5 = a5(dataclasses.replace(qwen, rows=4)), a5(dataclasses.replace(plain, rows=4)), a5(ml5)
    assert q5.tier_split == "" and all(np.array_equal(q5.counts[t], pl5.counts[t]) for t in pl5.counts)
    assert m5.tier_split and int(m5.counts[TIER_HOST].max()) - int(m5.counts[TIER_HOST].min()) <= 1 and int(m5.counts[TIER_HOST].sum()) == u5[TIER_HOST]
    assert all(int(m5.counts[t].sum()) <= u5[t] for t in u5) and int(m5.counts[p3].max()) <= 10 and int(m5.counts[p4].max()) <= 10
    assert np.array_equal(sum(m5.counts[t] for t in m5.counts), np.full(L, E))
    # even_counts: the water level, the bounds, the bytes
    assert ls.even_counts(10, [4, 4, 4]).tolist() == [4, 3, 3] and ls.even_counts(10, [1, 9, 9]).tolist() == [1, 5, 4]
    assert ls.even_counts(100, [2, 3]).tolist() == [2, 3] and ls.even_counts(7, [5, 5], price=[2, 1]).tolist() == [2, 3]


# ---- nemochonk-1219 (e24): the gain gate of the continuous exchange; (e19) a ring read ends as an event; the cost store without a CPU tier ---
class _FakeRec:
    """A FORMHP-TIER-COST recorder as the gain gate reads it: per fit key ``measured_slope`` = (per-expert us, se, df, why)."""

    def __init__(self, slopes, classes=None, order=None):
        self.slopes = dict(slopes)
        self.peer_classes = dict(classes or {})
        self.class_order = list(order or [])
        self.multi_class = len(self.class_order) > 1

    def measured_slope(self, t):
        return self.slopes.get(t, (None, None, None, f"no fit key {t!r} on this boot"))


#: the Qwen operation's store of 18.12. as e18 computed it (host 45.4+0.2926 se 0.071, peer 65.45+0.5545 se 0.142): both MEASURED, their
#: difference 0.2619 us inside the 95 % band of the two standard errors (df 30: 2.042 x 0.1588 = 0.3242) -- the tuner's ``floor`` case
QWEN_SLOPES = {"host": (0.2926, 0.071, 30.0, ""), "peer": (0.5545, 0.142, 30.0, "")}


def _gate_host(seed_gap=11.5, swap_cost=None, waste=1.0):
    from flliper.srt.layers.moe import formhp_bufswap_exec as BX
    from flliper.srt.layers.moe.formhp_swap_tune import TuneValue

    bx = BX.BufSwapHost.__new__(BX.BufSwapHost)
    bx._gate_cache = {}
    bx.drv = types.SimpleNamespace(settings=types.SimpleNamespace(seed_gap_host_peer=seed_gap, seed_gap_peer_peer=seed_gap))
    tn = types.SimpleNamespace(swap_cost=lambda: (TuneValue(float(swap_cost), "measured") if swap_cost is not None else TuneValue(float("nan"), "seed")),
                               waste_boost=lambda: TuneValue(float(waste), "measured" if waste != 1.0 else "seed"))
    return bx, types.SimpleNamespace(tuner=tn)


def test_e24_the_gate_prices_a_card_to_card_move_with_the_tuners_pair_cost_and_names_every_closed_case():
    """Device 20.12.2026 (Mistral Large 5, three cards, buffer row + exchange): 33 234 exchanges in ~6 min for 0.8 ms less
    ``peer_wait`` a round, ``sched_ms`` 0.94 -> 10.68, decode 126.6 -> 59.5 tok/s -- the thresholds were access counts. The gate is the swap
    tuner's own price: gap = pair cost / the per-expert saving, the saving from MEASURED slopes only."""
    import math

    from flliper.srt import formhp_tier_cost as tc

    try:
        # Qwen's store: open. No pair cost measured yet -> the tuner's named seed gap; the difference is inside the band -> priced at its edge
        tc.arm(_FakeRec(QWEN_SLOPES))
        bx, ex_ = _gate_host()
        g, st = bx._heat_gate(ex_, 0, 1)
        assert g == pytest.approx(11.5) and st.startswith("open: host<-peer gap 11.5 lookups") and "floor: 0.2619 inside the 95 % band 0.3242" in st
        assert bx._heat_gate(ex_, 0, 1) is bx._gate_cache[(0, 1)]                 # once per scan
        # ... a measured pair cost of 4 ms: gap = 4 ms / the band's edge (the gap is a LOWER bound while the difference is unresolved)
        bx, ex_ = _gate_host(swap_cost=0.004)
        g, st = bx._heat_gate(ex_, 0, 1)
        edge = 2.042 * math.hypot(0.071, 0.142)
        assert g == pytest.approx(0.004 / (edge * 1e-6), rel=1e-4) and "pair cost 4 ms" in st
        # ... measured waste (ping-pong) multiplies the gap, never below 1
        bx, ex_ = _gate_host(swap_cost=0.004, waste=1.5)
        assert bx._heat_gate(ex_, 0, 1)[0] == pytest.approx(1.5 * 0.004 / (edge * 1e-6), rel=1e-4)
        # a resolved difference prices with itself
        tc.arm(_FakeRec({"host": (0.30, 0.02, 60.0, ""), "peer": (0.90, 0.02, 60.0, "")}))
        bx, ex_ = _gate_host(swap_cost=0.004)
        g, st = bx._heat_gate(ex_, 0, 1)
        assert g == pytest.approx(0.004 / 0.6e-6, rel=1e-6) and "(resolved)" in st
        # CLOSED: Mistral's store (the host's term is no measurement), the slower card not slower, no recorder at all
        why = "161.8+0/expert, n=17.91: no positive per-expert term"
        tc.arm(_FakeRec({"host": (None, None, None, why), "peer": (0.8625, None, None, "")}))
        bx, ex_ = _gate_host(swap_cost=0.004)
        assert bx._heat_gate(ex_, 0, 1) == (None, f"closed: host has no measured slope ({why})")
        tc.arm(_FakeRec({"host": (0.9, None, None, ""), "peer": (0.5, None, None, "")}))
        bx, ex_ = _gate_host()
        assert bx._heat_gate(ex_, 0, 1) == (None, "closed: peer 0.5 us/expert is not above host 0.9")
        tc.disarm()
        bx, ex_ = _gate_host()
        assert bx._heat_gate(ex_, 0, 1)[0] is None and "no FORMHP-TIER-COST recorder" in bx._heat_gate(ex_, 0, 1)[1]
        # a partner of another class prices with its own fit key ('peer:<class>')
        rec = _FakeRec({"host": (0.3, None, None, ""), "peer": (0.6, None, None, ""), "peer:v100": (1.6, None, None, "")},
                       classes={1: "marlin", 2: "marlin", 4: "v100"}, order=["marlin", "v100"])
        tc.arm(rec)
        bx, ex_ = _gate_host(swap_cost=0.002)
        assert bx._cost_key(rec, 4) == "peer:v100" and bx._cost_key(rec, 2) == "peer" and bx._cost_key(rec, 0) == "host"
        assert bx._heat_gate(ex_, 1, 4)[0] == pytest.approx(0.002 / 1.0e-6, rel=1e-6)
    finally:
        tc.disarm()


def test_e24_without_a_measured_slope_no_card_expert_moves_by_heat_cpu_comes_up_and_qwens_slopes_reach_the_heat_order(monkeypatch, caplog):
    """The exchange of the integration rig (the real driver's flip, the KV world): without a recorder (Mistral's operation today: no store,
    no slope) the CPU expert still comes up (CPU -> card is not gated) and no card expert changes its card by heat, however hot -- the
    counters and ONE GAIN-GATE line say why. With Qwen's measured slopes the gate opens at the tuner's seed gap (the rig's executor has no
    tuner: no pair cost) and the same heat reaches its order by exchanges, as the exchange did before the gate. MUTANT (by hand): the gate
    asked with the FRESH heat instead of the long usage, or ``gate_on`` forced off -- the first half fails."""
    import logging

    import test_formhp_bufswap_integration_1120 as BI

    from flliper.srt import formhp_tier_cost as tc

    BX, ke, C, H = BI.BX, BI.ke, BI.C, BI.H
    ke.set_boot_tokens(None)
    ke.install(None)
    for key in list(BX.STATS):
        BX.STATS[key] = 0.0 if isinstance(BX.STATS[key], float) else (0 if isinstance(BX.STATS[key], int) else BX.STATS[key])
    tc.disarm()
    try:
        with caplog.at_level(logging.WARNING):
            rig = BI.Rig(monkeypatch, plan_thread=False, xchg=True, gain_gate=True)      # the gate as in a boot
            T0 = np.asarray(rig.w.mirror.tier_of).copy()
            rig.heat *= 100.0                                           # usage far above any seed gap: only the gate can hold it
            rig.settle()
            T1 = np.asarray(rig.w.mirror.tier_of).copy()
            assert (T0 == C).any() and not (T1 == C).any()               # the CPU expert came up
            card = T0 != C
            assert np.array_equal(T0[card], T1[card]), "a card expert changed its card by heat without a measured slope"
            rig.heat[:, 7] = 4000.0
            rig.heat[:, 8] = 3000.0
            rig.settle()
            assert np.array_equal(np.asarray(rig.w.mirror.tier_of), T1)
            closed = BX.STATS.get("xchg_gate_closed", 0) + BX.STATS.get("xchg_gate_idle_skips", 0)
            assert closed > 0 and BX.STATS.get("xchg_gate") == "closed"
            # nothing may move at all (closed, no CPU expert, every buffer row there): the scan takes no snapshot -- only every
            # XCHG_EXACT_EVERY-th boundary (the usage's decay prologue catches up there)
            snaps = []
            real_inputs = rig.bx._xchg_inputs
            rig.bx._xchg_inputs = lambda: (snaps.append(1), real_inputs())[1]
            i0 = BX.STATS.get("xchg_gate_idle_skips", 0)
            for _ in range(2 * BX.XCHG_EXACT_EVERY):
                rig.heat += 1e-3                                         # a new signature every boundary, as in decode
                rig.boundary()
            assert len(snaps) <= 3 and BX.STATS.get("xchg_gate_idle_skips", 0) - i0 >= 2 * BX.XCHG_EXACT_EVERY - 3
            rig.bx._xchg_inputs = real_inputs
        lines = [r.getMessage() for r in caplog.records if "FORMHP-BUFSWAP GAIN-GATE" in r.getMessage()]
        assert len(lines) == 1 and "closed: no FORMHP-TIER-COST recorder" in lines[0]
        rig.finish()
        # Qwen's measured slopes: open (the seed gap 11.5 until a pair cost is measured) -- the heat order is reached as before
        tc.arm(_FakeRec(QWEN_SLOPES))
        x0 = BX.STATS.get("xchg_launched", 0)
        rig.heat += 1e-6
        rig.settle()
        want = BI._by_heat_target(rig)
        assert BI._on_host(rig) == {k for k, t in want.items() if t == H}, "with Qwen's slopes the hot experts did not reach the 5090"
        assert BX.STATS.get("xchg_launched", 0) > x0 and BX.STATS.get("xchg_gate_passed", 0) > 0
        # the rig's two partner cards are ONE class here (one 'peer' fit): no measured difference between them -> no heat move between
        # them; the 5090 against either is open (a five-card boot prices its V100 class with its own fit, 'peer:<class>')
        said = [r.getMessage() for r in caplog.records if "FORMHP-BUFSWAP GAIN-GATE" in r.getMessage()][-1]
        assert "open: host<-peer gap 11.5 lookups" in said and "closed: peer 0.5545 us/expert is not above peer 0.5545" in said
        assert BX.STATS.get("xchg_gate") == "mixed"
        rig.finish()
    finally:
        tc.disarm()
        ke.install(None)


def test_e24_the_exchange_settles_its_moves_in_the_cascades_books_and_hands_the_tuner_its_pair_cost():
    """The exchange's flips never reached the tuner (``_commit_flip_after`` feeds it only for a job's pair programs): ``swap_cost_s=nan(seed)
    commit_jobs=0 waste_boost=1(seed) reversed_moves=0`` after 33 234 exchanges. Now the flip settles its moves in the SAME books as a cascade
    job (``_settle_moves``, one body): the promotion's direction / route / lookups since, a reversal before it paid is waste, and the scans'
    launch seconds are the pair cost (whole pairs; an odd move waits)."""
    import dataclasses

    from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
    from flliper.srt.layers.moe import formhp_swap_cascade as sc
    from flliper.srt.layers.moe.formhp_swaps import TierTables

    cap = {TIER_HOST: 4, TIER_PEER1: 4, TIER_PEER2: 4, TIER_CPU: 4}
    s = dataclasses.replace(sc.CascadeSettings(background=False, summary_every_s=0.0, slots_per_peer=8, tune_every_s=0.0))
    ex = sc.CascadeExecutor(TierTables.initial(1, 16, cap), s.executor_config(s.class_pairs()), s, top_k=2)
    # an exchange: expert 4 (3080) up into the 5090's buffer row, expert 0 (5090) down into the 3080's
    rev, n = ex.settle_exchange_moves([(0, 4, TIER_PEER1, 0, TIER_HOST, 3), (0, 0, TIER_HOST, 0, TIER_PEER1, 3)], 0.002)
    assert (rev, n) == (0, 2) and int(ex.last_dir[0, 4]) == 1 and int(ex.last_dir[0, 0]) == -1
    assert ex.tuner.commit_pairs == 1 and ex.tuner.commit_s == pytest.approx(0.002) and ex.tuner.swap_cost().source == "measured"
    # the ping-pong signature the gate asks before the cold one leaves: 4 has not paid its promotion yet
    assert ex.reversing_fn(0, ex.gaps())(4, -1) and not ex.reversing_fn(0, ex.gaps())(0, -1)
    # it goes down at once anyway (a restore): early -> waste, the tuner's damping grows
    rev, n = ex.settle_exchange_moves([(0, 4, TIER_HOST, 3, TIER_PEER1, 1)], 0.001)
    assert (rev, n) == (1, 1) and ex.tuner.reversed_moves == 1 and ex.tuner.waste_boost().value > 1.0
    assert ex.tuner.commit_pairs == 1 and ex._xchg_carry_moves == 1      # one move = half a pair: carried
    ex.settle_exchange_moves([(0, 5, TIER_PEER1, 1, TIER_HOST, 0)], 0.003)
    assert ex.tuner.commit_pairs == 2 and ex.tuner.commit_s == pytest.approx(0.006) and ex._xchg_carry_moves == 0


def test_e24_a_boot_without_a_cpu_expert_stores_its_card_fits(tmp_path):
    """Mistral Large 5 on three cards places no expert on the CPU (``cpu=0/0``): the CPU tier gets no point, ``entry()`` refused the whole
    entry for it, and the card tiers' fits were never stored -- no slope could grow across boots (the operation's boots: no
    FORMHP-TIER-COST line at all). Now the CPU tier is written ABSENT and the cards' fits go into the store; the next boot carries them."""
    from flliper.srt import formhp_tier_cost as tc

    path = str(tmp_path / "formhp-tier-cost.json")
    rec = tc.TierCostRecorder("k", layers=4, top_k=2, max_decode_rows=1, every=1, previous=None, path=path, cards_mib=(32607, 20480, 20480),
                              emit=lambda s: None)
    for p, d in ((1.0, 2.0), (1.0, 5.0), (1.0, 9.0), (1.0, 13.0)):
        rec.fits["host"].add(p, d, 40.0 + 0.3 * d)
        rec.raw["host"].add(p, d, 40.0 + 0.3 * d)
        rec.fits["peer"].add(p, d, 60.0 + 0.6 * d)
        rec.raw["peer"].add(p, d, 60.0 + 0.6 * d)
    ent = rec.entry()
    assert ent is not None and ent["cpu"]["status"] == "absent" and ent["cpu"]["per_expert_us"] == 0.0
    assert ent["host"]["per_expert_us"] == pytest.approx(0.3, rel=1e-3) and ent["peer"]["per_expert_us"] == pytest.approx(0.6, rel=1e-3)
    assert rec.publish() is not None and tc.lookup("k", path)["host"]["status"] == "fit"
    # (e24d) every GRAPHCLOCK line adds a CPU point per layer -- on such a boot without a request (p = d = 0): still absent
    for _ in range(5):
        rec.raw["cpu"].add(0.0, 0.0, 12.0)
    assert rec.entry() is not None and rec.entry()["cpu"]["status"] == "absent"
    # a CPU tier WITH a request but no fit stays the refusal (nothing complete to hand on), as before
    rec.raw["cpu"].add(1.0, 1.0, 10.0)
    assert rec.entry() is None
    # the gate's reader: this boot's fit with its evidence, the young one named
    rec2 = tc.TierCostRecorder("k", layers=4, top_k=2, max_decode_rows=1, every=1, previous=tc.lookup("k", path), path=path,
                               cards_mib=(32607, 20480, 20480), emit=lambda s: None)
    b, se, df, why = rec2.measured_slope("host")
    assert b == pytest.approx(0.3, rel=1e-3) and why == ""              # kept from the store, its sums judge it
    assert rec2.measured_slope("nope")[3].startswith("no fit key")


def test_e19_a_full_ring_takes_its_victim_from_a_window_at_the_old_end_and_a_read_ends_as_an_event(tmp_path, monkeypatch):
    """Device 20.12.2026 (ring 3 208 slots, free=0): ``xchg_ready_ms_sum=22845`` of ``xchg_launch_ms_sum=45023`` -- every prefetch
    chunk LISTED the whole LRU order to find one victim, and the exchange asks one chunk of one or two keys per launch. The victims now come
    from a window at the old end that grows x4 only while it yields none: the same choice (the oldest slot no copy reads and nobody keeps).
    And the end of a background read is an EVENT (``notify_when_read``) the exchange waits for instead of asking again."""
    import threading

    import test_formhp_formstore_1117 as FT

    FS = FT.FS
    path = str(tmp_path / "f.bin")
    table, geo = FT._build_file(path, FT.LB._Ckpt())
    st = FT._store(path, table, geo, ring_mib=12)
    n = int(st.n_slots)
    assert FT.NE >= n + 3, (FT.NE, n)
    for e in range(n):
        st.get(0, e)
        if e >= 2:
            st.release_now(0, e)                       # 0 and 1 stay held by a copy in flight
    assert not st.free_slots
    monkeypatch.setattr(FS, "VICTIM_WINDOW", 1)        # the window must grow past the two busy ones
    assert st.prefetch([(0, n)], limit=1) == 1
    for f in list(st.inflight.values()):
        f.result()
    assert (0, 2) not in st.lru and (0, 0) in st.lru and (0, 1) in st.lru and (0, n) in st.lru   # the oldest FREE one went
    st.keep = {(0, 3)}
    assert st.prefetch([(0, n + 1)], limit=1) == 1 and (0, 3) in st.lru and (0, 4) not in st.lru   # a kept one is no victim
    for f in list(st.inflight.values()):
        f.result()
    # the event: a read in flight calls back at its end, a key that is not being read calls nothing
    gate, real = threading.Event(), st._read_into
    st._read_into = lambda key, slot: (gate.wait(5.0), real(key, slot))[1]
    got = []
    assert not st.ready_or_prefetch([(0, n + 2)])
    assert st.notify_when_read([(0, n + 2), (0, 0)], got.append) == [(0, n + 2)] and got == []
    gate.set()
    for f in list(st.inflight.values()):
        f.result()
    assert got == [(0, n + 2)]


def test_e19_the_exchange_passes_a_candidate_whose_record_is_being_read_until_its_read_ends():
    """``_launch`` went back with "ring" (ring_waits=24943 of 55695 launch calls): the group's records are PENDING until the ring calls back;
    the exchange passes such a candidate instead of launching it and asking again at every boundary. A read whose end never comes is asked
    again after ``RING_PENDING_MAX_S``."""
    from flliper.srt.layers.moe import formhp_bufswap_exec as BX

    calls = {}

    class _Ring:
        def notify_when_read(self, keys, cb):
            calls.update({k: cb for k in keys if k != (0, 9)})       # (0, 9) is not being read (its read ended meanwhile)
            return [k for k in keys if k != (0, 9)]

    bx = BX.BufSwapHost.__new__(BX.BufSwapHost)
    bx.rings = {7: _Ring()}
    bx._ring_wait_on({7: [(0, 2), (0, 9)]})
    assert bx._pending([(0, 2)]) and not bx._pending([(0, 9)]) and not bx._pending([(1, 2)])
    n0 = int(bx.__dict__.get("_ring_done_n", 0))
    calls[(0, 2)]((0, 2))
    assert not bx._pending([(0, 2)]) and bx._ring_done_n == n0 + 1       # the end is an event: the exchange's signature changes with it
    bx._ring_wait_on({7: [(0, 3)]})
    bx._ring_pending[(0, 3)] = (1, -1e9)                                   # reported long ago, no end: asked again
    assert not bx._pending([(0, 3)])


def test_e25_the_surplus_of_two_equal_cards_is_levelled_and_the_book_holds_only_the_built_rows(tmp_path, monkeypatch, caplog):
    """Device 20.12.2026 (Mistral Large 5, pool 147456, buffer rows): 'RESIDENT 530 of 512', 'placement[28x512] host=131/131
    peer1=198/198 peer2=183/183' -- the surplus came off the second 3080 alone (its load lighter, the first one binds the round) and its
    self-test said 'serve booked=20140 used=18237': 199 rows bought and booked, 183 + 1 built, 1.9 GiB booked and never taken. Now two cards
    of EQUAL budget give up together (levelled) and the VRAM ledger books the BUILT rows. MUTANT (by hand): the coldest-first loop of before
    -> 198 / 183 again; the booking from ``plan.expert_layers`` as bought -> the ledger entry stays at 199 rows."""
    import dataclasses
    import logging

    from test_formhp_construct_wp11b import tiny_inputs

    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_vram_ledger as vl
    from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2

    L = fc.solve_boot_plan(tiny_inputs(tmp_path)).num_layers
    mib = 256                                                           # the tiny geometry's expert-layer (256 MiB), zero posts
    monkeypatch.setattr(fc, "plan_buffer_rows", lambda inputs, cards: (1, "the buffer swap attaches (test)"))
    with caplog.at_level(logging.WARNING):                              # budgets that BUY 132 / 199 / 199 slots: two EQUAL partner cards
        boot = fc.solve_boot_plan(tiny_inputs(tmp_path, experts=512, caps=(132 * L * mib, 199 * L * mib, 199 * L * mib)))
    assert [int(x) for x in boot.plan.slots] == [132, 199, 199]
    # 530 bought for 512: a buffer row of every card first (3), the other 15 levelled over the two equal cards (8 + 7), the host keeps its own
    assert boot.capacity == {TIER_HOST: 131, TIER_PEER1: 191, TIER_PEER2: 190, TIER_CPU: 0}
    assert "clipped to (131, 191, 190) (external cards coldest first, the partner cards levelled" in caplog.text
    assert [boot.rows_of(r, 0) for r in ("host", "peer1", "peer2")] == [132, 192, 191]
    # the book: the built rows (places + the buffer row), not the 199 bought
    assert [int(x) for x in boot.plan.expert_layers] == [132 * L, 192 * L, 191 * L]
    assert [int(x) for x in boot.plan.slots] == [132, 199, 199]                        # the purchase is still named as such (RESIDENT 530 of 512)
    note = next(ln for ln in fc.plan_lines(boot) if "booked expert rows = built rows" in ln)
    assert f"peer1 {192 * L} of {199 * L} expert-layers bought" in note and f"peer2 {191 * L} of {199 * L}" in note and "host" not in note.split(":", 1)[1].split("(")[0]
    for card, rows in ((1, 192), (2, 191)):
        ent = next(e for e in vl.entries_for_card(boot, card) if e.name == "experts")
        assert ent.mib == pytest.approx(rows * L * 256.0) and ent.phase == "load"
    # unequal cards keep the coldest-first rule of before (the tiny rig's 3072 / 2048), and a plan without a surplus books what it bought
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        old = fc.solve_boot_plan(dataclasses.replace(tiny_inputs(tmp_path, experts=512), capacity_override=(132, 199, 199)))
    assert old.capacity == {TIER_HOST: 131, TIER_PEER1: 198, TIER_PEER2: 183, TIER_CPU: 0}
    fits = fc.solve_boot_plan(tiny_inputs(tmp_path, experts=512, caps=(131 * L * mib, 191 * L * mib, 189 * L * mib)))   # 511 for 512: no surplus
    assert [int(x) for x in fits.plan.expert_layers] == [131 * L, 191 * L, 189 * L]
    assert not any("booked expert rows" in ln for ln in fc.plan_lines(fits))


def test_e24d_the_gate_line_comes_when_its_kind_changes_not_with_every_number(caplog, monkeypatch):
    """Device 20.12.2026: 60 'FORMHP-BUFSWAP GAIN-GATE' lines in 2.5 min -- the gap's number moved with every measured pair and
    every fit line. A line now when the gate's KIND changes (open / closed, a pair, a reason), else at most once a minute; the counter
    ``xchg_gate`` follows every call."""
    import logging

    from flliper.srt.layers.moe import formhp_bufswap_exec as BX

    bx = BX.BufSwapHost.__new__(BX.BufSwapHost)
    bx._gate_said = ""
    t = [1000.0]
    monkeypatch.setattr(BX.time, "monotonic", lambda: t[0])
    with caplog.at_level(logging.WARNING):
        for gap in (2392, 3023, 3058, 3295, 3600):
            bx._gate_say([f"open: host<-peer gap {gap} lookups (pair cost 5.8 ms / saving 1.9 us (resolved); waste x1)"])
            t[0] += 1.0
        bx._gate_say(["closed: host has no measured slope (this boot's fit 0.48 us/expert is not told apart from zero)"])
        t[0] += 61.0
        bx._gate_say(["closed: host has no measured slope (this boot's fit 0.51 us/expert is not told apart from zero)"])
    lines = [r.getMessage() for r in caplog.records if "GAIN-GATE" in r.getMessage()]
    assert len(lines) == 3 and "gap 2392" in lines[0] and lines[1].startswith("FORMHP-BUFSWAP GAIN-GATE closed") and "0.51" in lines[2]
    assert BX.STATS["xchg_gate"] == "closed"
