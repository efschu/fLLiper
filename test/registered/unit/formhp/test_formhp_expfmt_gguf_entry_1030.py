# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-gguf-1030: the GGUF entry of the expert-format layer (CPU only): detection through the registry, per-layer
bytes, projection / arena / CPU-row round trips (pure re-packing of the same bytes), stage kernels and refusals, kill switch."""

from __future__ import annotations

import os

import pytest
import torch

from flliper.srt import expfmt as ef
from flliper.srt.expfmt.formats import gguf as fg
from flliper.srt.expfmt.formats import gguf_types as gt
from flliper.srt.expfmt.kernel_impl import gguf_arena as ga
from flliper.srt.expfmt.kernel_impl import gguf_cpu as gc

SIBLING = "/models/Qwen3.8-Flash-Next-GGUF-unsloth-sibling"
NVFP4_DIR = "/models/Qwen3.8-Flash-Next-NVFP4-nvidia"
HAVE_CKPT = os.path.isdir(SIBLING) and any(n.endswith(".gguf") for n in os.listdir(SIBLING))
need_ckpt = pytest.mark.skipif(not HAVE_CKPT, reason="real GGUF checkpoint not on this host")


def _blocks(t, rows, cols, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (rows, gt.row_bytes(t, cols)), generator=g, dtype=torch.uint8)


def _expert(types, H=512, I=64, seed=0):
    tg, tu, td = types
    return (fg._projection(_blocks(tg, I, H, seed), tg), fg._projection(_blocks(tu, I, H, seed + 1), tu),
            fg._projection(_blocks(td, H, I, seed + 2), td))


@pytest.fixture(autouse=True)
def _table():
    fg._BOOT.update(types={0: (21, 21, 20), 1: (23, 23, 8)}, model_dir=None, geometry=(512, 64))
    yield
    fg.set_boot_checkpoint(None)


def test_registered_and_kernels():
    assert "gguf" in ef.FORMATS and ef.FORMATS["gguf"].arena_kind == "gguf-block"
    assert any(a.name == "gguf-blocks" for a in ef.adapters())
    f = ef.FORMATS["gguf"]
    assert f.stage_kernel("gpu_arena").name == "llama-cuda-gguf-moe"
    assert f.stage_kernel("cpu").name == "ggml-cpu-vec-dot-q8"
    assert f.stage_kernel("cold").name == "gguf-rows-identity"
    # formhp-coldh2d-1031 (a stage refusing a format is a defect): the zero-copy assist reads the GGUF rows through the
    # arena's strided MMQ kernels (was: refused)
    assert f.stage_kernel("zc").name == "gguf-zc-mapped-mmq"
    assert ef.has_foreign_arenas()
    row = ef.stage_matrix({"gguf": f.descriptor})["gguf"]
    assert "MISSING" not in row.values() and row["zc"] == "gguf-zc-mapped-mmq"


def test_layer_bytes_exact_and_slot_is_max():
    f = ef.FORMATS["gguf"]
    b0 = 64 * 2 * gt.row_bytes(21, 512) + 512 * gt.row_bytes(20, 64)
    b1 = 64 * 2 * gt.row_bytes(23, 512) + 512 * gt.row_bytes(8, 64)
    assert f.ckpt_layer_bytes(512, 64, 0) == b0 and f.ckpt_layer_bytes(512, 64, 1) == b1
    assert f.ckpt_layer_bytes(512, 64) == max(b0, b1)
    assert f.layer_descriptor(0).gguf_type == "IQ3_S" and f.layer_descriptor(1).gguf_type == "IQ4_XS"
    assert f.layer_descriptor(0, "down").gguf_type == "IQ4_NL" and f.layer_descriptor(1, "down_proj").gguf_type == "Q8_0"
    offs, stride = fg.slot_layout_of(1, 512, 64)
    assert offs["w13"] == 0 and offs["w2"] % 34 == 0 and offs["w2"] % 136 == 0 and stride % 136 == 0  # lcm(136, 34) = 136
    assert f.marlin_layer_bytes(512, 64) == max(fg.slot_layout_of(l, 512, 64)[1] for l in (0, 1)) + fg.TT_BYTES >= f.ckpt_layer_bytes(512, 64)  # conform-1031 R9: + the types row


def test_projection_ownership_and_native_block_roundtrip():
    f = ef.FORMATS["gguf"]
    experts = [_expert((21, 21, 20), seed=10 * i) for i in range(3)]
    assert ef.format_of_projection(experts[0][0]) is f
    nb = f.native_block(experts)
    assert nb.fields() == ("w13", "w2", "tt") and nb.num_experts == 3 and nb.hidden == 512 and nb.inter == 64
    assert ga.check_block(nb, 512) is None
    arena = f.native_to_marlin(nb)
    assert ef.format_of_arena(arena) is f and f.check_marlin_block(arena, 512) is None
    for s, (g, u, d) in enumerate(experts):
        g2, u2, d2 = f.marlin_to_projections(arena, s)
        for a, b in ((g, g2), (u, u2), (d, d2)):
            assert torch.equal(a.codes, b.codes) and a.extra == b.extra
    ga.write_slot(arena, 1, *experts[2])
    assert torch.equal(f.marlin_to_projections(arena, 1)[0].codes, experts[2][0].codes)
    assert "hidden" in ga.check_block(arena, 256)
    bad = ga.GgufArenaBlock(w2=arena.w2, t1=21, t3=21, t2=20, w13=torch.empty(3, 2 * 64 + 1, arena.w13.shape[2],
                                                                            dtype=torch.uint8)[:, :128])
    assert "slot stride" in ga.check_block(bad, 512)  # a padded slot step is refused (Strata PR #3788)
    with pytest.raises(ga.GgufArenaError):
        ga.write_slot(arena, 0, *_expert((23, 23, 8)))


def test_split_gate_up_boot_wide():
    fg._BOOT["types"] = {0: (21, 21, 20), 1: (21, 23, 20)}
    f = ef.FORMATS["gguf"]
    assert fg.split_gate_up() and f.marlin_fields == ("w1", "w3", "w2", "tt")
    nb = f.native_block([_expert((21, 21, 20))])  # a one-type layer of a split boot keeps the boot's field set
    assert nb.fields() == ("w1", "w3", "w2", "tt") and ga.check_block(nb, 512) is None
    nb2 = f.native_block([_expert((21, 23, 20))])
    assert nb2.fields() == ("w1", "w3", "w2", "tt") and ga.check_block(nb2, 512) is None
    with pytest.raises(ef.FormatStageRefused):
        f.stage_kernel("cold")


def test_cpu_rows_and_cold_identity():
    f = ef.FORMATS["gguf"]
    g, u, d = _expert((21, 21, 20), seed=3)
    rows = f.ggml_from_native(g, u, d)
    assert isinstance(rows, gc.GgufCpuRows) and tuple(rows.gu.shape) == (128, gt.row_bytes(21, 512))
    g2, u2, d2 = f.native_from_ggml(rows)
    assert torch.equal(g2.codes, g.codes) and torch.equal(d2.codes, d.codes)
    conv = f.cold_convert()
    assert getattr(conv, "wants_layer", False)
    blk = conv(rows.gu[None], rows.down[None], None, None, layer=0)
    assert ga.check_block(blk, 512) is None and torch.equal(blk.w13[0], rows.gu)
    with pytest.raises(ef.ExpertFormatError):
        conv(rows.gu[None], rows.down[None])  # mixed per-layer types: the layer is needed


def test_dequant_oracle_matches_cpu_to_float():
    f = ef.FORMATS["gguf"]
    g, _u, d = _expert((21, 21, 20), seed=7)
    for p in (g, d):
        ref = f.dequant_projection_float64(p)
        cols = ref.shape[1]
        assert torch.equal(gc.to_float(p.extra, p.codes, cols).double().nan_to_num(), ref.nan_to_num())


def test_masked_moe_validates_without_gpu():
    nb = ef.FORMATS["gguf"].native_block([_expert((21, 21, 20))])
    with pytest.raises(ga.GgufArenaError):
        ga.masked_moe(torch.zeros(2, 256), nb, torch.zeros(2, 4, dtype=torch.int32), torch.zeros(2, 4))
    with pytest.raises(ga.GgufArenaError):
        ga.masked_moe(torch.zeros(2, 512), nb, torch.zeros(2, 4, dtype=torch.int32), torch.zeros(2, 4), add=torch.zeros(2, 512))
    os.environ["FLLIPER_FORMHP_GGUF_ARITH"] = "bogus"
    try:
        with pytest.raises(ga.GgufArenaError):
            ga.arith()
    finally:
        del os.environ["FLLIPER_FORMHP_GGUF_ARITH"]


@need_ckpt
def test_detect_real_checkpoint_through_registry_and_kill_switch():
    fmt, ev = ef.detect(SIBLING)
    assert fmt.name == "gguf" and "IQ3_S" in ev
    tt = fg.boot_types()
    assert len(tt) == 48 and tt[0][2] in (20, 8)
    assert fmt.ckpt_layer_bytes(2560, 640) == max(fmt.ckpt_layer_bytes(2560, 640, l) for l in tt)
    os.environ["FLLIPER_FORMHP_GGUF"] = "0"
    try:
        with pytest.raises(ef.ExpertFormatError):
            ef.detect(SIBLING)
    finally:
        del os.environ["FLLIPER_FORMHP_GGUF"]
    if os.path.isdir(NVFP4_DIR):
        assert ef.detect(NVFP4_DIR)[0].name == "nvfp4"


@need_ckpt
def test_real_expert_through_the_entry():
    fmt, _ev = ef.detect(SIBLING)
    src_g = fmt.load_projection(SIBLING, 5, 77, "gate_proj")
    assert src_g.extra == fg.boot_types()[5][0]
    from flliper.srt.expfmt.loaders.gguf import GgufExpertSource

    ne = GgufExpertSource(SIBLING).native_expert(5, 77)
    assert torch.equal(ne.gate.codes, src_g.codes)
    nb = fmt.native_block([(ne.gate, ne.up, ne.down)])
    assert ga.check_block(nb, 2560) is None
    rows = fmt.ggml_from_native(ne.gate, ne.up, ne.down)
    assert rows.nbytes() == fmt.ckpt_layer_bytes(2560, 640, 5)


@pytest.mark.parametrize("types", [(21, 21, 20), (23, 8, 8)])
def test_swap_payload_roundtrip_is_identity(types):
    """formhp_swap_cascade.native_to_payload / payload_to_native (the swap's pivot): the payload is the slot's own bytes + its
    types (tt); back to projections bit for bit; CPU rows of the same expert carry the same bytes."""
    from flliper.srt import formhp_construct as fc
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    fg._BOOT["types"] = {0: types}
    ef.set_current(ef.FORMATS["gguf"])
    try:
        ne = fc.NativeExpert(*_expert(types, seed=11))
        fields, exact = sc.native_to_payload(ne)
        assert set(fields) == set(ef.FORMATS["gguf"].marlin_fields) and all(t.shape[0] == 1 for t in fields.values())
        assert tuple(fields["tt"][0].tolist()) == types and all(x != x for x in exact)
        back = sc.payload_to_native(fields, exact)
        for a, b in ((ne.gate, back.gate), (ne.up, back.up), (ne.down, back.down)):
            assert torch.equal(a.codes, b.codes) and a.extra == b.extra
        rows = sc.native_to_ggml(back) if hasattr(sc, "native_to_ggml") else ef.current().ggml_from_native(*back)
        assert torch.equal(rows.down, ne.down.codes)
        assert torch.equal(sc.ggml_to_native(rows).gate.codes, ne.gate.codes)
    finally:
        ef.set_current(None)


def test_arena_store_write_read_gpu_and_cpu_tiers():
    """formhp_construct.Nvfp4ArenaStore (the swap's reference data plane): a GGUF expert written into a GPU-tier arena slot and a
    CPU row reads back bit for bit -- the write goes through the arena's own format, not the Marlin converter."""
    from flliper.srt import formhp_construct as fc
    from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST

    fg._BOOT["types"] = {0: (21, 21, 20)}
    ef.set_current(ef.FORMATS["gguf"])
    try:
        f = ef.FORMATS["gguf"]
        experts = [_expert((21, 21, 20), seed=20 + 3 * i) for i in range(3)]
        arena = f.native_to_marlin(f.native_block(experts))
        cpu = {0: [f.ggml_from_native(*e) for e in experts]}
        st = fc.Nvfp4ArenaStore({TIER_HOST: fc.MarlinArenas({0: arena})}, cpu)
        new = fc.NativeExpert(*_expert((21, 21, 20), seed=99))
        for tier in (TIER_HOST, TIER_CPU):
            st.write(tier, 0, 1, new)
            got = st.read(tier, 0, 1)
            for a, b in ((new.gate, got.gate), (new.up, got.up), (new.down, got.down)):
                assert torch.equal(a.codes, b.codes) and int(a.extra) == int(b.extra)
            assert torch.equal(st.read(tier, 0, 0).gate.codes, experts[0][0].codes)  # neighbours untouched
    finally:
        ef.set_current(None)


@need_ckpt
def test_checkpoint_dir_of_gguf_file_path():
    from flliper.srt.expfmt.loaders.gguf import checkpoint_dir

    f = os.path.join(SIBLING, sorted(n for n in os.listdir(SIBLING) if n.endswith(".gguf"))[0])
    assert checkpoint_dir(f) == os.path.abspath(SIBLING) and checkpoint_dir(SIBLING) == SIBLING and checkpoint_dir("") == ""
    assert ef.detect(checkpoint_dir(f))[0].name == "gguf"
