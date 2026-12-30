# SPDX-License-Identifier: Apache-2.0
"""formhp-exl3-1121 (2): the expert format ``exl3`` (flliper.srt.expfmt.formats.exl3, kernel_impl/exl3_arena, kernel_impl/exl3_rows).


The generic contract of an expert format is pinned by test_formhp_conformance_1031 (case ``exl3``); here is what is EXL3's own:
  * detection reads the per-layer bit rates, the geometry and the codebook from the shard headers; a non-EXL3 directory is not touched;
  * one expert costs the same bytes in the checkpoint, the arena, the CPU rows and the plan -- 2 476 800 B for the real model at K 4,
    per layer where the layers differ; with the real checkpoint's headers (a header-only copy, when present) for all 48 layers;
  * the arena over a module of the quantization method ``exl3`` is VIEWS of the module's parameters;
  * the tier call's CPU reference equals a float64 oracle; another tier's lane (-1) adds exactly 0; ``add`` / ``out_fp32`` / scaling;
  * CPU rows are the arena's bytes: rows -> arena (converter and the swap engine's byte-copy plan) -> rows is the identity, the cold
    ring's converter hands out an arena over the ring's rows;
  * a rate off the half steps, unequal gate / up rates, mixed codebooks and a payload without a boot codebook are refused by name;
  * the stages: ``gpu_arena`` and ``cold`` have kernels, ``cpu`` and ``zc`` are named open (not silently absent);
  * with the ExLlamaV3 extension built on this host: its own CPU MoE kernel (int8 activations) agrees with the reference within its
    activation error and disagrees clearly when gate and up are swapped.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from flliper.srt import formhp_expert_format as ef
from flliper.srt.expfmt import exl3_codec as C
from flliper.srt.expfmt import registry as R
from flliper.srt.expfmt.descriptor import ExpertFormatError
from flliper.srt.expfmt.formats import exl3 as FX
from flliper.srt.expfmt.kernel_impl import exl3_arena as XA
from flliper.srt.expfmt.kernel_impl import exl3_rows as XR

H, I, E = 256, 128, 4
BITS = {0: (4, 4), 1: (3, 5)}
SPARSE = os.environ.get("FLLIPER_EXL3_SPARSE_CKPT", "/models/sparse/Qwen3.8-Flash-Next-exl3-4.05bpw")
EXT_DIR = os.environ.get("FLLIPER_EXL3_EXT_DIR", "ExLlamaV3")


def _proj(g, k_in, n_out, k, cb="mul1"):
    tr = torch.randint(-32768, 32768, (k_in // 16, n_out // 16, 16 * k), generator=g, dtype=torch.int32).to(torch.int16)
    return XA.projection(tr, (torch.randn(k_in, generator=g) * 0.2).to(torch.float16), (torch.randn(n_out, generator=g) * 0.2).to(torch.float16), cb)


def _expert(seed, k13=4, k2=4, cb="mul1", h=H, i=I):
    g = torch.Generator().manual_seed(seed)
    return _proj(g, h, i, k13, cb), _proj(g, h, i, k13, cb), _proj(g, i, h, k2, cb)


def _ckpt(root, bits=BITS):
    os.makedirs(root, exist_ok=True)
    t, raw = {}, {}
    for l, (k13, k2) in bits.items():
        for e in range(E):
            ex = _expert(100 * l + e, k13, k2)
            raw[(l, e)] = ex
            for name, p in zip(("gate_proj", "up_proj", "down_proj"), ex):
                tr, suh, svh, _cb = XA.projection_parts(p)
                b = f"model.language_model.layers.{l}.mlp.experts.{e}.{name}"
                t.update({b + ".trellis": tr, b + ".suh": suh.clone(), b + ".svh": svh.clone(), b + ".mul1": torch.zeros((), dtype=torch.int32)})
    save_file(t, os.path.join(root, "model.safetensors"))
    json.dump({"weight_map": {k: "model.safetensors" for k in t}}, open(os.path.join(root, "model.safetensors.index.json"), "w"))
    json.dump({"model_type": "qwen4_exp", "quantization_config": {"quant_method": "exl3", "bits": 4.05, "codebook": "mul1"}},
              open(os.path.join(root, "config.json"), "w"))
    return raw


@pytest.fixture()
def boot(tmp_path):
    raw = _ckpt(str(tmp_path / "ck"))
    fmt = ef.activate_from_checkpoint(str(tmp_path / "ck"))
    yield fmt, raw, str(tmp_path / "ck")
    ef.set_current(None)
    FX.set_boot_checkpoint(None)


def _bytes(t):
    return t.detach().contiguous().reshape(-1).view(torch.uint8)


def test_detection_reads_bits_geometry_and_codebook_from_the_headers(boot, tmp_path):
    fmt, _raw, root = boot
    assert fmt.name == "exl3" and fmt.arena_kind == "exl3" and fmt.layout_identity and fmt.born_in_place
    assert FX.boot_bits() == BITS and FX.boot_codebook() == "mul1" and FX.layer_bits(1) == (3, 5)
    assert FX.layer_bits(None) == (4, 4)                                         # the dearest layer: 2 x 4 + 4 > 2 x 3 + 5
    assert fmt.layer_params == (("w13", "w13_trellis"), ("w2", "w2_trellis"), ("su13", "w13_suh"), ("sv13", "w13_svh"),
                                ("su2", "w2_suh"), ("sv2", "w2_svh"))
    d0, d1 = fmt.layer_descriptor(0, "gate"), fmt.layer_descriptor(1, "down_proj")
    assert (d0.number, d0.bits, d0.packing, d0.codebook) == ("trellis", 4, "exl3", "mul1") and d1.bits == 5 and "cb:mul1" in d1.key
    assert fmt.layer_descriptor(1, "up").bits == 3
    with pytest.raises(ExpertFormatError, match="layer 7"):
        FX.layer_bits(7)
    other = str(tmp_path / "plain")
    os.makedirs(other)
    json.dump({"model_type": "x"}, open(os.path.join(other, "config.json"), "w"))
    assert fmt.ops.detect(other) is None and FX.boot_bits() == BITS              # a foreign directory does not disturb the boot
    from flliper.srt import expfmt

    assert expfmt.detect_from_config({"quantization_config": {"quant_method": "exl3", "bits": 4.05, "codebook": "mul1"}})[0].name == "exl3"


def test_one_expert_costs_the_same_bytes_on_every_tier(boot):
    fmt, _raw, _root = boot
    for layer, (k13, k2) in BITS.items():
        want = (2 * H * I * k13 + I * H * k2) // 8 + 6 * (H + I)
        assert fmt.ckpt_layer_bytes(H, I, layer) == fmt.plan_layer_bytes(H, I, layer) == fmt.cpu_layer_bytes(H, I, layer) == want
        gb, db = XR.row_bytes(H, I, k13, k2)
        assert gb + db == want and fmt.ops.cpu_row_geometry(layer) == ((gb,), (db,))
    assert fmt.plan_layer_bytes(H, I, None) == fmt.marlin_layer_bytes(H, I) == fmt.plan_layer_bytes(H, I, 0)
    assert XA.slot_bytes(2560, 640, 4, 4) == 2476800


@pytest.mark.skipif(not os.path.exists(os.path.join(SPARSE, "config.json")), reason="no header-only copy of the checkpoint")
def test_the_real_checkpoints_headers_price_every_layer_at_2476800_bytes():
    try:
        fmt = ef.activate_from_checkpoint(SPARSE)
        assert fmt.name == "exl3" and len(FX.boot_bits()) == 48 and set(FX.boot_bits().values()) == {(4, 4)}
        assert [fmt.plan_layer_bytes(2560, 640, l) for l in (0, 23, 47, None)] == [2476800] * 4
        # the CPU runs: the fields back to back (1651200 + 825600 B = the slot), `down` padded to 2560 whole engine rows of 323 B
        assert fmt.ops.cpu_row_geometry(5) == ((1651200,), (826880,))
    finally:
        ef.set_current(None)
        FX.set_boot_checkpoint(None)


def test_the_arena_over_an_exl3_module_is_views_of_its_parameters(boot):
    from flliper.srt.layers.quantization import exl3 as Q

    fmt, raw, root = boot

    class Layer(torch.nn.Module):
        num_local_experts = 3

    lay = Layer()
    cfg = Q.Exl3Config.from_config({"quant_method": "exl3", "codebook": "mul1"})
    cfg.model_dir = root
    Q.Exl3MoEMethod(cfg, prefix="model.language_model.layers.1.mlp.experts").create_weights(lay, E, H, I, torch.bfloat16)
    for p in lay.parameters():
        p.data.zero_()
    blk = fmt.ops.marlin_block_from_layer(lay)
    assert fmt.ops.check_arena_block(fmt, blk, H) is None and (blk.k13, blk.k2, blk.num_experts, blk.codebook) == (3, 5, 3, "mul1")
    assert blk.w13.data_ptr() == lay.w13_trellis.data_ptr() and blk.sv2.data_ptr() == lay.w2_svh.data_ptr()
    gate, up, down = raw[(1, 2)]
    for shard, p in (("w1", gate), ("w3", up), ("w2", down)):
        tr, suh, svh, _ = XA.projection_parts(p)
        pre = "w2_" if shard == "w2" else "w13_"
        for part, t in (("trellis", tr), ("suh", suh), ("svh", svh)):
            Q.load_expert_tensor(getattr(lay, pre + part), t, f"x.{part}", shard, 1)
    got = fmt.ops.marlin_to_projections(blk, 1)                                  # the loader's write is visible through the block
    for a, b in zip(got, (gate, up, down)):
        assert torch.equal(_bytes(a[0]), _bytes(b[0])) and torch.equal(_bytes(a[1]), _bytes(b[1])) and a[5] == b[5] == 2
    assert fmt.ops.owns_arena(blk) and ef.format_of_arena(blk).name == "exl3"
    assert "hidden" in fmt.ops.check_arena_block(fmt, blk, 512)


def _oracle(experts, x, ids, w):
    out = np.zeros((x.shape[0], H))
    ws = {}
    for t in range(x.shape[0]):
        for j in range(ids.shape[1]):
            e = int(ids[t, j])
            if e < 0:
                continue
            if e not in ws:
                ws[e] = [C.reconstruct_weight(*(a.numpy() for a in XA.projection_parts(p)[:3]), "mul1").astype(np.float64) for p in experts[e]]
            wg, wu, wd = ws[e]
            g = x[t] @ wg
            out[t] += float(w[t, j]) * ((g / (1 + np.exp(-g)) * (x[t] @ wu)) @ wd)
    return out


def test_the_tier_calls_reference_equals_the_oracle_and_masks_foreign_lanes(boot):
    fmt, raw, _root = boot
    experts = [raw[(0, e)] for e in range(E)]
    blk = fmt.native_to_marlin(fmt.native_block(experts))
    g = torch.Generator().manual_seed(9)
    x = (torch.randn((5, H), generator=g) * 0.5).to(torch.bfloat16)
    ids = torch.randint(-1, E, (5, 3), generator=g, dtype=torch.int32)
    ids[3] = -1
    w = torch.rand((5, 3), generator=g)
    want = _oracle(experts, x.double().numpy(), ids.numpy(), w.double().numpy())
    got = fmt.ops.masked_moe(x, blk, ids, w, out_fp32=True)
    assert got.dtype == torch.float32 and np.allclose(got.double().numpy(), want, rtol=1e-5, atol=1e-6)
    assert torch.count_nonzero(got[3]) == 0
    bf = fmt.ops.masked_moe(x, blk, ids, w)
    assert bf.dtype == torch.bfloat16 and np.allclose(bf.double().numpy(), want, rtol=2e-2, atol=2e-3)
    seen = []
    plus = torch.ones((5, H), dtype=torch.bfloat16)
    summed = fmt.ops.masked_moe(x, blk, ids, w, out_fp32=True, add=lambda: seen.append(1) or plus, routed_scaling_factor=2.0)
    assert seen == [1] and torch.allclose(summed, got * 2.0 + 1.0)
    from flliper.srt.layers.moe.formhp_marlin_grouped import marlin_masked_moe

    assert torch.equal(marlin_masked_moe(x, blk, ids, w, out_fp32=True), got)    # the Form B tier call reaches the format's kernel
    with pytest.raises(ValueError, match="out_fp32"):
        fmt.ops.masked_moe(x, blk, ids, w, add=plus)
    with pytest.raises(XA.Exl3ArenaError, match="outside"):
        fmt.ops.masked_moe(x, blk, torch.full((5, 3), E, dtype=torch.int32), w)


def test_cpu_rows_are_the_arenas_bytes(boot):
    fmt, raw, _root = boot
    experts = [raw[(1, e)] for e in range(E)]
    blk = fmt.native_block(experts)
    rows = [fmt.ggml_from_native(*ex) for ex in experts]
    assert all(r.gu.dtype == torch.uint8 and (r.sg, r.su, r.sd) == (1.0, 1.0, 1.0) and r.nbytes() == fmt.cpu_layer_bytes(H, I, 1) for r in rows)
    key = fmt.ops.device_row_key(rows[0])
    assert key == (3, 5, H, I)
    gu, dn = torch.stack([r.gu for r in rows]), torch.stack([r.down for r in rows])
    back = fmt.ops.device_rows_to_marlin(gu, dn, key=key)
    for f in XA.FIELDS:
        assert torch.equal(_bytes(getattr(back, f)), _bytes(getattr(blk, f))), f
    gu2, dn2 = fmt.ops.device_marlin_to_rows(blk)
    assert torch.equal(gu2, gu) and torch.equal(dn2, dn)
    gu3, _dn3 = fmt.ops.device_slots_to_rows(blk, [2, 0])
    assert torch.equal(gu3[0], gu[2]) and torch.equal(gu3[1], gu[0])
    # the swap engine's byte-copy plan lands the same bytes as the converter
    fields, copies, zeros = fmt.ops.identity_plan(rows, key, "cpu")
    assert tuple(fields) == XA.FIELDS and zeros == [] and sum(c[3] for c in copies) == rows[0].nbytes()
    for name, src, off, nb in copies:
        for b, r in enumerate(rows):
            fields[name][b].reshape(-1).view(torch.uint8).copy_(getattr(r, src)[off:off + nb])
        assert torch.equal(_bytes(fields[name]), _bytes(getattr(blk, name))), name
    assert fmt.ops.identity_plan(rows, (4, 4, H, I), "cpu") is None               # rows of another size: not this plan's
    for a, b in zip(fmt.native_from_ggml(rows[3]), experts[3]):
        assert torch.equal(_bytes(a[0]), _bytes(b[0])) and torch.equal(_bytes(a[1]), _bytes(b[1]))
    # the cold ring's converter: ring rows -> an arena over the same bytes
    conv = fmt.cold_convert()
    assert conv.grouped and conv.wants_layer
    cold = conv(gu, dn, layer=1)
    assert fmt.ops.check_arena_block(fmt, cold, H) is None and torch.equal(_bytes(cold.w2), _bytes(blk.w2))
    with pytest.raises(ExpertFormatError, match="layer is needed"):
        conv(gu, dn)
    payload = {f: getattr(blk, f)[2:3] for f in XA.FIELDS}
    for a, b in zip(fmt.ops.payload_to_projections(payload), experts[2]):
        assert torch.equal(_bytes(a[0]), _bytes(b[0])) and torch.equal(_bytes(a[1]), _bytes(b[1]))
    assert fmt.ops.device_payload_keys({f: [getattr(blk, f)[0], getattr(blk, f)[1]] for f in XA.FIELDS}) == [key, key]


def test_refusals_by_name(boot):
    fmt, raw, _root = boot
    g = torch.Generator().manual_seed(1)
    with pytest.raises(ExpertFormatError, match="bit rate"):
        fmt.ops.projection_from_tensors({"trellis": torch.zeros((16, 8, 60), dtype=torch.int16), "suh": torch.zeros(256, dtype=torch.float16),
                                         "svh": torch.zeros(128, dtype=torch.float16)}, "x")
    with pytest.raises(ExpertFormatError, match="needs 'trellis'"):
        fmt.ops.projection_from_tensors({"suh": torch.zeros(256, dtype=torch.float16)}, "x")
    with pytest.raises(XA.Exl3ArenaError, match="share one row field"):
        XA.block_from_projections([(_proj(g, H, I, 4), _proj(g, H, I, 3), _proj(g, I, H, 4))])
    with pytest.raises(XA.Exl3ArenaError, match="codebooks"):
        XA.block_from_projections([_expert(1), _expert(2, cb="mcg")])
    with pytest.raises(XA.Exl3ArenaError, match="multiples of 128"):
        XA.field_shapes(2560, 600, 4, 4)
    blk = fmt.native_block([raw[(0, 0)]])
    blk.codebook = "nope"
    assert "codebook" in XA.check_block(blk, H)
    assert XA.codebook_name(2) == "mul1" and XA.codebook_name("mcg") == "mcg"
    with pytest.raises(XA.Exl3ArenaError):
        XA.codebook_name(9)
    FX.set_boot_checkpoint(None)
    with pytest.raises(ExpertFormatError, match="without a checkpoint"):
        FX.boot_codebook()


def test_the_cold_rings_halves_are_byte_rows_and_one_grouped_call_reads_them(boot):
    """FINDING of the second boot (21.11., FORMHP-COLDSTREAM FALLBACK): the cold ring allocates its halves as
    ``torch.empty(uint8)`` (gu) and ``slot_buffer("w2", ...)`` (down) and hands both to the format's cold converter -- the format typed
    its ``w2`` slots int16 and the converter refused the pair. A slot is a CPU row: a uint8 byte run of ``cpu_row_geometry``."""
    from flliper.srt.expfmt.kernel_impl import exl3_cpu as xc
    from flliper.srt.expfmt.kernel_impl import exl3_rows as xr
    from flliper.srt.expfmt.kernel_impl.exl3_arena import Exl3ArenaBlock

    fmt, _raw, _root = boot
    h, i = FX.cpu_geometry()
    k13, k2 = FX.layer_bits(0)
    (gb,), (db,) = fmt.ops.cpu_row_geometry(0)
    n = 5
    big13 = torch.empty((n, gb), dtype=torch.uint8)
    big2 = fmt.slot_buffer("w2", n, (db,))
    assert big2.dtype == torch.uint8 and tuple(big2.shape) == (n, db)
    g = torch.Generator().manual_seed(3)
    rows = [xc.synthetic_rows(h, i, k13, k2, g, FX.boot_codebook()) for _ in range(n)]
    for s, e in enumerate(rows):                                           # what the ring's copies do: the rows' bytes into the slots
        big13[s].copy_(e.gu)
        big2[s].copy_(e.down)
    conv = fmt.ops.cold_convert()                                          # the converter the cold stream calls (grouped, wants the layer)
    assert getattr(conv, "grouped", False) and getattr(conv, "wants_layer", False)
    blk = conv(big13, big2, None, None, layer=0)
    assert isinstance(blk, Exl3ArenaBlock) and blk.num_experts == n
    g2, d2 = xr.rows_from_block(blk, [3])
    assert torch.equal(g2[0], rows[3].gu) and torch.equal(d2[0], rows[3].down)


def test_an_arena_block_answers_like_every_block_and_the_convert_cache_leaves_it_alone(boot, monkeypatch):
    """FINDING boots X3A9 / X3A11 / X3A12 (21.11., three dead boots): ``FORMHP-COLDSTREAM FALLBACK ... TypeError: 'int' object is not
    callable`` in ``formhp_cold_stream._convert_cached_locked`` -- ``Exl3ArenaBlock.nbytes`` was a property, the convert cache calls
    ``mb.nbytes()``; the window's cold experts then ran on the CPU engine and the host stood there beyond the peers' 10 s deadline.
    ``nbytes`` is a method as on every arena block, and the cache holds only Marlin blocks (an EXL3 'convert' is the identity)."""
    from flliper.srt.layers.moe import formhp_cold_stream as CS
    from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl

    _fmt, raw, _root = boot
    blk = XA.block_from_projections([raw[(0, e)] for e in range(E)])
    assert callable(blk.nbytes) and blk.nbytes() == E * XA.slot_bytes(H, I, *BITS[0]) and callable(blk.fields)
    assert callable(nl.MarlinExpertBlock.nbytes) and not isinstance(nl.MarlinExpertBlock.nbytes, property)   # the family's contract
    cs = CS.GpuStreamColdWave({}, device="cpu", pin=False, copy_stream=False, prefetch=False)
    assert not cs._mcp_family(blk) and not cs._mcp_family(object())
    monkeypatch.setattr(cs, "_mcp_budget_mib", lambda now=None: 256)
    monkeypatch.setattr(cs, "_mcp_keys", lambda layer, experts, wave, token: [(0, int(r), 1, 1.0, 1.0) for r in wave])
    monkeypatch.setattr(cs, "_convert_raw", lambda layer, a13, a2, asg, asd: blk)
    a13, a2, sc = torch.zeros(E, 8, dtype=torch.uint8), torch.zeros(E, 4, dtype=torch.uint8), torch.ones(E)
    for armed in (False, True):                       # the shadow step and the armed pool's full miss: both met the block in a boot
        cs._mcp_plain_family = False
        monkeypatch.setattr(cs, "_mcp_shadow_step", lambda keys, n, rb, limit, armed=armed: armed)
        got = cs._convert_cached(0, [None] * E, list(range(E)), a13, a2, sc, sc)
        assert got is blk and cs._mcp_plain_family is True, armed
    assert cs.stats.get("mcp_plain") == 2
    monkeypatch.setattr(cs, "_mcp_keys", lambda *a: pytest.fail("a block outside the family is not keyed again"))
    assert cs._convert_cached(0, [None] * E, list(range(E)), a13, a2, sc, sc) is blk


def test_the_stages_gpu_arena_cpu_and_cold_have_kernels_zc_is_named_open(boot):
    fmt, _raw, _root = boot
    row = R.stage_matrix({"exl3": fmt.descriptor})["exl3"]
    assert row["gpu_arena"] == "exllamav3-exl3-moe" and row["cold"] == "exl3-rows-identity"
    assert row["cpu"] == "exl3-trellis-rows" and row["zc"] == "exl3-zc-arena-rows"
    assert "MISSING" not in row.values()
    from flliper.srt.layers.moe import formhp_swap_codec as SC

    assert SC.format_id("exl3") == 6 and SC.format_of_id(6) == "exl3"


def _ext():
    if EXT_DIR not in sys.path:
        sys.path.insert(0, EXT_DIR)
    try:
        import exllamav3_ext as m  # type: ignore

        return m if callable(getattr(m, "exl3_moe_cpu_forward", None)) else None
    except Exception:  # noqa: BLE001 -- not built on this host
        return None


def test_exllamav3s_own_cpu_kernel_agrees_with_the_reference(boot):
    m = _ext()
    if m is None:
        pytest.skip("the ExLlamaV3 extension is not built on this host")
    fmt, raw, _root = boot
    experts = [raw[(0, e)] for e in range(E)]
    parts = [[XA.projection_parts(p)[:3] for p in ex] for ex in experts]
    args = []
    for pi in range(3):
        for si in range(3):
            args.append([parts[e][pi][si].contiguous().clone() for e in range(E)])
    h = m.exl3_moe_cpu_make_layer(*args, [], [], [], 0, 0.0, 0)
    try:
        g = torch.Generator().manual_seed(4)
        x = (torch.randn((6, H), generator=g) * 0.5).to(torch.float16)
        sel = torch.stack([torch.randperm(E, generator=g)[:3] for _ in range(6)]).to(torch.int64)
        w = torch.rand((6, 3), generator=g).to(torch.float16)
        out = torch.zeros((6, H), dtype=torch.float32)
        m.exl3_moe_cpu_forward(h, x, sel, w, out, 2)
    finally:
        m.exl3_moe_cpu_free_layer(h)
    blk = fmt.native_block(experts)
    ref = fmt.ops.masked_moe(x.float(), blk, sel.to(torch.int32), w.float(), out_fp32=True).double()
    rel = float((out.double() - ref).norm() / ref.norm())
    assert rel < 0.05, f"ExLlamaV3's CPU kernel differs from the reference by {rel:.3f}"
    swapped = [(u, g_, d) for g_, u, d in experts]
    ref2 = fmt.ops.masked_moe(x.float(), fmt.native_block(swapped), sel.to(torch.int32), w.float(), out_fp32=True).double()
    assert float((out.double() - ref2).norm() / ref2.norm()) > 5 * rel
