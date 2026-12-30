# SPDX-License-Identifier: Apache-2.0
"""formhp-exl3-1121 (v100 2): the V100's EXL3 expert library (layers/moe/formhp_v100_experts_exl3.py) and its swap ingest.


CPU only (the library runs on the kernels' host simulation, a synthetic checkpoint with layers of different bit rates):
  * ``make_experts`` of the V100 hands out the EXL3 library for an EXL3 checkpoint (the raw form);
  * the load puts every held expert's checkpoint bytes into its row -- nothing converted -- and the g2l table names the rows;
  * a decode call of the library equals the format's float64 reference over the SAME bytes, an expert that is not held adds exactly 0,
    a smaller row count uses the head of the ONE work area, a prefill larger than the area runs in chunks with the same rows;
  * the tier adapter the member rank uses (``OneCatTierExperts``: host slot -> expert id on the device) computes the same;
  * the swap ingest is the format-neutral one (``V100RawIngest``): a payload exported from the arena equals the payload built straight
    from the checkpoint, byte for byte; LAND -> publish -> compute -> export -> release round-trips; the self-test passes;
  * refusals by name: a bit rate the sm_70 gemv is not built for, a layer the checkpoint does not have, a record of another layer's size.
"""

from __future__ import annotations

import json
import os

import pytest
import torch
from safetensors.torch import save_file

from flliper.srt.expfmt.kernel_impl import exl3_arena as XA
from flliper.srt.layers.moe import formhp_arena_1cat_raw as RAW
from flliper.srt.layers.moe import formhp_onecat_tier as OT
from flliper.srt.layers.moe import formhp_swap_codec as PL
from flliper.srt.layers.moe import formhp_v100_experts as X
from flliper.srt.layers.moe import formhp_v100_exl3 as XK
from flliper.srt.layers.moe import formhp_v100_experts_exl3 as XE
from flliper.srt.layers.moe import formhp_v100_forms as F

H, I, E, K = 512, 256, 6, 3
BITS = {0: (4, 4), 1: (3, 5)}
CPU = torch.device("cpu")
QUIET = lambda s: None   # noqa: E731


def _proj(g, k_in, n_out, k):
    tr = torch.randint(-32768, 32768, (k_in // 16, n_out // 16, int(16 * k)), generator=g, dtype=torch.int32).to(torch.int16)
    return XA.projection(tr, (torch.randn(k_in, generator=g) * 0.25).to(torch.float16), (torch.randn(n_out, generator=g) * 0.25).to(torch.float16), "mul1")


def _ckpt(root, bits=BITS):
    os.makedirs(root, exist_ok=True)
    t, raw = {}, {}
    for l, (k13, k2) in bits.items():
        for e in range(E):
            g = torch.Generator().manual_seed(100 * l + e)
            ex = (_proj(g, H, I, k13), _proj(g, H, I, k13), _proj(g, I, H, k2))
            raw[(l, e)] = ex
            for name, p in zip(("gate_proj", "up_proj", "down_proj"), ex):
                tr, suh, svh, _cb = XA.projection_parts(p)
                b = f"model.language_model.layers.{l}.mlp.experts.{e}.{name}"
                t.update({b + ".trellis": tr, b + ".suh": suh.clone(), b + ".svh": svh.clone(), b + ".mul1": torch.zeros((), dtype=torch.int32)})
    names = sorted(t)
    a, b = {n: t[n] for n in names[::2]}, {n: t[n] for n in names[1::2]}          # a shard boundary splits experts
    save_file(a, os.path.join(root, "model-00001-of-00002.safetensors"))
    save_file(b, os.path.join(root, "model-00002-of-00002.safetensors"))
    wm = {n: "model-00001-of-00002.safetensors" for n in a}
    wm.update({n: "model-00002-of-00002.safetensors" for n in b})
    json.dump({"weight_map": wm}, open(os.path.join(root, "model.safetensors.index.json"), "w"))
    json.dump({"model_type": "qwen4_exp", "text_config": {"hidden_size": H, "moe_intermediate_size": I, "num_experts": E, "num_experts_per_tok": K,
                                                          "num_hidden_layers": len(bits)},
               "quantization_config": {"quant_method": "exl3", "bits": 4.05, "codebook": "mul1"}}, open(os.path.join(root, "config.json"), "w"))
    return raw


@pytest.fixture(scope="module")
def rig(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("exl3v100"))
    raw = _ckpt(root)
    lines = []
    lib = X.make_experts(root, {0: [4, 1, 3], 1: [0, 5]}, CPU, spare=2, decode_ladder=[1, 2, 4], log=lines.append)
    return dict(root=root, raw=raw, lib=lib, lines=lines)


def _bytes(t):
    return t.detach().contiguous().reshape(-1).view(torch.uint8)


def _ref(lib, raw, layer, h, ids, w):
    held = lib.experts[layer]
    blk = XA.block_from_projections([raw[(layer, e)] for e in held])
    loc = {int(e): i for i, e in enumerate(held)}
    local = torch.tensor([[loc.get(int(e), -1) for e in row] for row in ids.tolist()], dtype=torch.int32)
    return XA.masked_moe(h.float(), blk, local, w, out_fp32=True).double()


def _inputs(T, seed):
    g = torch.Generator().manual_seed(seed)
    ids = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(T)]).to(torch.int32)
    return (torch.randn((T, H), generator=g) * 0.5).to(torch.bfloat16), ids, torch.rand((T, K), generator=g, dtype=torch.float32)


def test_the_v100_hands_out_the_exl3_library_and_loads_the_checkpoints_bytes(rig):
    lib, raw = rig["lib"], rig["raw"]
    assert isinstance(lib, XE.V100ExpertsExl3) and (lib.form, lib.fmt, lib.codebook) == ("raw", "exl3", "mul1")
    assert lib.selection.format == "exl3" and lib.bits == BITS and lib.cap == {0: 5, 1: 4} and lib.layers == [0, 1]
    assert lib.work_max.T == 4 and lib.decode_ladder == (1, 2, 4) and lib.vmm is None
    for L, held in lib.experts.items():
        for l, e in enumerate(held):
            assert int(lib.g2l[lib.li[L], e]) == l
            for got, want in zip(lib.slot_projections(L, l), raw[(L, e)]):
                assert torch.equal(_bytes(got[0]), _bytes(want[0])) and torch.equal(_bytes(got[1]), _bytes(want[1]))
        assert int((lib.g2l[lib.li[L]] >= 0).sum()) == len(held) and lib.load_report[L]["converted"] is False
    assert lib.plan["arena"] == 5 * XA.slot_bytes(H, I, 4, 4) + 4 * XA.slot_bytes(H, I, 3, 5) and lib.plan["total"] > lib.plan["arena"]
    assert any("self-check layer 0" in s for s in rig["lines"]) and lib.selfcheck_rel < 5e-3
    assert lib.launch_starts(8) == 5


@pytest.mark.parametrize("layer, T", [(0, 1), (0, 4), (1, 2)])
def test_a_decode_call_equals_the_reference_over_the_same_bytes(rig, layer, T):
    lib, raw = rig["lib"], rig["raw"]
    h, ids, w = _inputs(T, 10 * layer + T)
    out = lib.decode_into(lib.work_for(T), layer, h, ids, w).clone()
    ref = _ref(lib, raw, layer, h, ids, w)
    assert tuple(out.shape) == (T, H) and out.dtype == torch.float32
    assert float((out.double() - ref).norm() / ref.norm()) < 3e-3


def test_a_prefill_larger_than_the_work_area_runs_in_chunks_with_the_same_rows(rig):
    lib, raw = rig["lib"], rig["raw"]
    h, ids, w = _inputs(7, 77)
    ids[3] = torch.tensor([0, 2, 5], dtype=torch.int32)                       # layer 0 holds 4, 1, 3: this row is foreign
    out = lib._prefill(0, h, ids, w)
    ref = _ref(lib, raw, 0, h, ids, w)
    assert tuple(out.shape) == (7, H) and torch.count_nonzero(out[3]) == 0
    assert float((out.double() - ref).norm() / ref.norm()) < 3e-3
    one = lib.decode_into(lib.work_for(1), 0, h[5:6], ids[5:6], w[5:6]).clone()
    assert torch.equal(one[0], out[5])
    assert torch.equal(lib.partial(0, h, ids, w), out) and lib.partial_bf16(0, h, ids, w).dtype == torch.bfloat16
    with pytest.raises(XE.V100ExpertsExl3Error, match="work_for"):
        lib.work_for(5)


def test_a_prefill_step_runs_grouped_and_gives_the_per_slot_rows_bit_for_bit(rig, monkeypatch):
    """FINDING boot X3A23 (22.11.): a 13 236-token prefill piece 7.76 s, the 5090 waiting 3.88 s for the partners, both 3080 done
    after 0.7 s -- the V100 computed its prefill rows with the per-slot kernels in chunks of the decode work area. With a prefill ladder the
    library holds ONE work area of the ladder's largest rung with run tables and computes a step grouped (``layer_call_runs``): the per-slot
    rows bit for bit, checked on the card at load too."""
    monkeypatch.delenv(XE.ENV_PREFILL_RUNS, raising=False)
    lines = []
    lib = X.make_experts(rig["root"], {0: [4, 1, 3], 1: [0, 5]}, CPU, spare=2, decode_ladder=[1, 2, 4], prefill_ladder=[8, 16], log=lines.append)
    assert lib.pf_rows == 16 and lib.work_pf is not None and lib.work_pf.T == 16 and lib.work_pf.runs is not None and lib.work_max.T == 4
    assert lib.plan["prefill"] == XK.work_bytes(16, K, H, I, runs_for=max(lib.cap.values())) > 0
    assert lib.plan["total"] == lib.plan["arena"] + lib.plan["decode"] + lib.plan["prefill"] + lib.plan["tables"]
    assert any("grouped prefill self-check" in l and "bit-equal" in l for l in lines), lines[-3:]
    h, ids, w = _inputs(23, 78)                                               # more than one step: 16 + 7 rows
    ids[:, 0] = 4                                                             # one expert of layer 0 in EVERY row: runs of 8, 8 and 7
    ids[3] = torch.tensor([0, 2, 5], dtype=torch.int32)[:K]                   # a row of another tier
    got = lib._prefill(0, h, ids, w)
    ref = rig["lib"]._prefill(0, h, ids, w)                                   # the rig's library has no ladder: per-slot chunks of 4 rows
    assert rig["lib"].work_pf is None and torch.equal(got, ref) and torch.count_nonzero(got[3]) == 0
    f64 = _ref(lib, rig["raw"], 0, h, ids, w)
    assert float((got.double() - f64).norm() / f64.norm()) < 3e-3
    assert torch.equal(lib._prefill(0, h[:3], ids[:3], w[:3]), ref[:3])       # no more rows than the decode work area: that area serves
    # the switch: the per-slot chunks, no second work area
    monkeypatch.setenv(XE.ENV_PREFILL_RUNS, "0")
    off = X.make_experts(rig["root"], {0: [4, 1, 3]}, CPU, decode_ladder=[1, 2, 4], prefill_ladder=[8, 16], log=QUIET)
    assert off.work_pf is None and off.pf_rows == 0 and off.plan["prefill"] == 0
    assert XE.prefill_step_rows([128, 2048], 10) == 2048 and XE.prefill_step_rows(None, 10) == 2048 and XE.prefill_step_rows([8192], 10) == 3276


def test_the_member_ranks_tier_adapter_computes_the_same(rig):
    lib, raw = rig["lib"], rig["raw"]
    tier = OT.OneCatTierExperts(lib)
    assert tier.decode_max_tokens == 4
    h, _ids, w = _inputs(2, 5)
    slots = torch.tensor([[0, 2, -1], [1, -1, 0]], dtype=torch.int32)        # the HOST's slots of this card's rows; -1 = another tier
    ids = tier.ids_of(0, slots)
    assert ids.tolist() == [[4, 3, -1], [1, -1, 4]]
    out = tier(0, h, slots, w)
    ref = _ref(lib, raw, 0, h, ids, w)
    assert float((out.double() - ref).norm() / ref.norm()) < 3e-3
    assert tier.call_bf16(0, h, slots, w).dtype == torch.bfloat16
    assert tier.margin_mib_of(["[v100x] VRAM plan cuda:0 (Tesla V100) EXL3 ...: margin 512 MiB"]) == 512


def test_the_swap_ingest_is_byte_copies_and_round_trips(rig):
    lib, raw, root = rig["lib"], rig["raw"], rig["root"]
    sel = lib.selection
    ing = RAW.V100RawIngest(lib, log=QUIET)
    assert isinstance(ing.codec, RAW.Exl3Codec) and RAW.payload_nbytes(sel, root) == ing.codec.nbytes
    pay = ing.export_payload(1, 5)
    assert torch.equal(RAW.checkpoint_payload(sel, root, 1, 5)[:pay.numel()], pay)   # straight from the checkpoint == exported from the arena
    views, _ex = PL.record_views(ing.codec.table.for_layer(1), pay)
    gate, up, down = raw[(1, 5)]
    assert torch.equal(_bytes(views["w13"][1]), _bytes(up[0])) and torch.equal(_bytes(views["w2"]), _bytes(down[0]))
    assert torch.equal(_bytes(views["su13"][0]), _bytes(gate[1][:H])) and torch.equal(_bytes(views["sv2"]), _bytes(down[1][I:]))
    # an expert this card does not hold yet lands from the checkpoint's payload, is published, computes, leaves again
    new = RAW.checkpoint_payload(sel, root, 1, 2)
    slot = ing.ingest_payload(1, 2, new, publish=True)
    assert ing.local_of(1, 2) == slot and int(lib.g2l[lib.li[1], 2]) == slot and lib.experts[1][slot] == 2
    h, _ids, w = _inputs(1, 9)
    ids = torch.tensor([[2, 0, 4]], dtype=torch.int32)
    out = lib.decode_into(lib.work_for(1), 1, h, ids, w).clone()
    blk = XA.block_from_projections([raw[(1, 2)], raw[(1, 0)]])
    ref = XA.masked_moe(h.float(), blk, torch.tensor([[0, 1, -1]], dtype=torch.int32), w, out_fp32=True).double()
    assert float((out.double() - ref).norm() / ref.norm()) < 3e-3
    assert torch.equal(ing.export_payload(1, 2)[:new.numel()], new)
    ing.release(1, 2)
    assert ing.local_of(1, 2) is None and int(lib.g2l[lib.li[1], 2]) == -1
    s2 = ing.ingest_checkpoint(0, 0)
    for got, want in zip(lib.slot_projections(0, s2), raw[(0, 0)]):
        assert torch.equal(_bytes(got[0]), _bytes(want[0]))
    assert "layer" in ing.selftest()
    for name in ("warm", "capacity", "free_slots", "holds", "local_of", "ingest_payload", "export_payload", "publish", "release", "sync_g2l", "selftest"):
        assert callable(getattr(ing, name)), name


def test_refusals_by_name(tmp_path, rig):
    lib, raw = rig["lib"], rig["raw"]
    with pytest.raises(XE.V100ExpertsExl3Error, match="outside 0"):
        lib.write_slot(0, 9, raw[(0, 0)])
    with pytest.raises(XE.V100ExpertsExl3Error, match="per expert"):
        lib.write_slot(0, 4, lib.read_slot(1, 0))                              # a row of layer 1 (K 3 / 5) into layer 0 (K 4 / 4)
    with pytest.raises(XE.V100ExpertsExl3Error, match="no routed experts on layers"):
        XE.V100ExpertsExl3(rig["root"], {7: [0]}, CPU, log=QUIET)
    with pytest.raises(XE.V100ExpertsExl3Error, match="distinct"):
        XE.V100ExpertsExl3(rig["root"], {0: [1, 1]}, CPU, log=QUIET)
    six = str(tmp_path / "k6")
    _ckpt(six, bits={0: (6, 4)})
    with pytest.raises(XE.V100ExpertsExl3Error, match=r"K \[6\]"):
        XE.V100ExpertsExl3(six, {0: [0]}, CPU, log=QUIET)
    with pytest.raises(F.V100FormRefused):
        F.select("nope", lib.selection.geometry, env={})


# ---- the member rank's swap plane and payload codec (formhp-exl3-1121 v100 3) ----------------------------------------------------------------
def test_the_member_ranks_swap_plane_takes_the_raw_ingest_for_an_exl3_library(rig):
    """``build_onecat_swap_data`` (the V100 member's end of the swap data plane): a raw-form library gets ``V100RawIngest`` and its own format
    word; the dry LAND + PREPARE of the boot (``selftest``) runs over the mailbox-sized buffers."""
    from types import SimpleNamespace

    lib = rig["lib"]
    seen = {}

    class Prof:
        name = "sm70"

        def arena_io(self, *, ingest=None, stream=None, **kw):
            seen.update(ingest=ingest, stream=stream, **kw)
            return SimpleNamespace(ing=ingest, form=None)

    class SD:
        def __init__(self, mb, arenas, tier, seat, tmap, arena_io=None):
            self.io = arena_io

    nbytes = RAW.payload_nbytes(lib.selection, rig["root"])
    mb = SimpleNamespace(codec=SimpleNamespace(nbytes=nbytes))
    data = OT.build_onecat_swap_data(lib, mb, 4, 3, object(), profile=Prof(), stream_factory=lambda dev: None, swap_data_cls=SD, log=QUIET)
    assert isinstance(seen["ingest"], RAW.V100RawIngest) and data.io.ing is seen["ingest"]
    assert (seen["mb_mode"], seen["fmt"]) == ("payload", "exl3") and seen["errors"] == (RAW.V100IngestError,)
    assert int(seen["buf_down"].numel()) == nbytes == int(seen["buf_up"].numel())


def test_the_v100s_payload_codec_is_the_marlin_cards_codec_field_for_field(rig):
    """The host and the 3080s build the swap payload codec over their arena blocks (``from_blocks``); the V100 rank has no block and builds it from
    the layer shapes (card profile). EXL3 rows are the same bytes on every card: the two tables must be one layout, or a payload a 3080 packs
    lands shifted on a V100."""
    from types import SimpleNamespace

    from flliper.srt import formhp_card_profile as cp
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt.expfmt.formats import exl3 as fx

    raw, root = rig["raw"], rig["root"]
    try:
        ef.activate_from_checkpoint(root)
        blocks = {L: XA.block_from_projections([raw[(L, e)] for e in range(E)]) for L in BITS}
        host = PL.MarlinPayloadCodec.from_blocks(blocks)
        mods = [(L, SimpleNamespace(experts=SimpleNamespace(_formhp_onecat_shape=(E, H, I)))) for L in BITS]
        v100 = cp.SM70.swap_codec(mods, "exl3")
        raw_codec = RAW.Exl3Codec(rig["lib"].selection, root)
        assert host.nbytes == v100.nbytes == raw_codec.nbytes
        for L in BITS:
            a, b, c = host.for_layer(L), v100.for_layer(L), raw_codec.table.for_layer(L)
            assert a.describe() == b.describe() == c.describe() and a.offsets == b.offsets == c.offsets, L
        with pytest.raises(ValueError, match="nvfp4, exl3 and gguf expert formats only"):
            cp.SM70.swap_codec(mods, "awq")
        assert cp.SM86.swap_codec(mods, "exl3") is None                          # a Marlin card keeps the from-blocks path
    finally:
        ef.set_current(None)
        fx.set_boot_checkpoint(None)
