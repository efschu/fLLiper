# SPDX-License-Identifier: Apache-2.0
"""formhp-exl3-1121 (form): the FORM FILE of an EXL3 checkpoint and its consumers -- the prefill's streaming path of the NVFP4 boots.

 The reason was a missing file: the host's shared ring, the buffer swap and the cold stream's form source hang on
``<ckpt>/.formcache/<form>-v1.bin``, and only the Marlin form of NVFP4 had a builder.

  * the form of a boot is named by its expert format (``marlin-nvfp4`` as ever, ``payload-exl3``); EXL3 is a ONE-FORM format;
  * ``build_exl3`` writes one record per expert = its swap payload = the checkpoint's six row fields, byte for byte (layers of different
    bit rates share the largest stride); the file is complete, carries the checkpoint's fingerprint and its crc table;
  * the stock ``FormStore`` opens it with the geometry of the HOST's own codec (``from_blocks`` over its arenas) and refuses it as
    another form;
  * a record lands in a 5090 / 3080 arena (``form_land_rows`` -- the buffer swap's and the hand-back's landing) with the arena's bytes;
  * a V100 member lands the SAME record through its raw ingest (``V100PayloadLoader``), refuses another ring by name, and the wiring
    picks that loader for a one-form ingest;
  * the buffer-swap executor sends a V100 lane to the host ring when told so (the 1Cat ring stays the default);
  * the cold stream's form source builds the format's own arena block over the stacked records (the Marlin block for NVFP4 as before).
"""

from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_expert_format as ef  # noqa: E402
from flliper.srt.expfmt.formats import exl3 as FX  # noqa: E402
from flliper.srt.expfmt.kernel_impl import exl3_arena as XA  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_1cat_raw as RAW  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_exec as BX  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_peer as BSP  # noqa: E402
from flliper.srt.layers.moe import formhp_cold_stream as CS  # noqa: E402
from flliper.srt.layers.moe import formhp_formstore as FS  # noqa: E402
from flliper.srt.layers.moe import formhp_formstore_build as FB  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_codec as PL  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_experts as X  # noqa: E402

import test_formhp_bufswap_exec_1119 as BXT  # noqa: E402
from test_formhp_v100_experts_exl3_1121 import BITS, CPU, E, H, I, QUIET, _bytes, _ckpt  # noqa: E402


@pytest.fixture(scope="module")
def rig(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("exl3form"))
    raw = _ckpt(root)
    lines = []
    path = FB.build_exl3(root, threads=3, log=lines.append)
    return dict(root=root, raw=raw, path=path, lines=lines)


@pytest.fixture()
def boot(rig):
    fmt = ef.activate_from_checkpoint(rig["root"])
    yield fmt
    ef.set_current(None)
    FX.set_boot_checkpoint(None)


def _host_codec(raw):
    """The codec as the HOST builds it: over its arena blocks."""
    return PL.MarlinPayloadCodec.from_blocks({L: XA.block_from_projections([raw[(L, e)] for e in range(E)]) for L in BITS})


def _store(rig, codec, mib=8, **kw):
    nb = int(codec.nbytes)
    table, _rb, _st = FS.record_layout({"payload": ((nb,), torch.uint8)})
    geo = {"payload_bytes": nb, "fields": [list(map(str, d)) for d in codec.describe()]}
    return FS.FormStore(rig["path"], mib, form=FS.FORM_PAYLOAD_EXL3, geometry=geo, fields=table, fingerprint=FS.checkpoint_fingerprint(rig["root"]), **kw)


def test_the_form_of_a_boot_is_named_by_its_expert_format():
    assert FS.host_form("nvfp4") == FS.FORM_MARLIN == "marlin-nvfp4" and FS.host_form(None) == FS.FORM_MARLIN
    assert FS.host_form("exl3") == FS.FORM_PAYLOAD_EXL3 == "payload-exl3" and FS.host_form("EXL3 ") == "payload-exl3"
    assert FS.host_form("gguf") == FS.FORM_PAYLOAD_GGUF == "payload-gguf" and FS.host_form("int4") == FS.FORM_MARLIN       # (int4 untouched: its file is named as before)
    assert FS.one_form("exl3") and FS.one_form("gguf") and not FS.one_form("nvfp4") and not FS.one_form(None)
    assert FS.build_hint("exl3", "/ck").endswith("formhp_formstore_build /ck --form exl3")
    assert FS.build_hint("nvfp4", "/ck").endswith("--form marlin")


def test_the_file_is_complete_and_a_record_is_the_checkpoints_bytes(rig):
    hdr = FS.read_header(rig["path"])
    assert rig["path"] == FS.default_path(rig["root"], FS.FORM_PAYLOAD_EXL3) and os.path.basename(rig["path"]) == "payload-exl3-v1.bin"
    assert hdr["form"] == "payload-exl3" and hdr["complete"] is True and hdr["bad"] == []
    assert (hdr["n_layers"], hdr["n_experts"]) == (len(BITS), E) and hdr["fingerprint"] == FS.checkpoint_fingerprint(rig["root"])
    codec = _host_codec(rig["raw"])
    assert hdr["record_bytes"] == codec.nbytes and hdr["stride"] % FS.PAGE == 0 and hdr["stride"] >= codec.nbytes
    assert os.path.getsize(rig["path"]) == hdr["data_off"] + len(BITS) * E * hdr["stride"]
    assert any("byte-equal to the boot's projection reader" in l for l in rig["lines"]) and any("DONE" in l for l in rig["lines"])
    with open(rig["path"], "rb") as fh:
        for (L, e), (gate, up, down) in rig["raw"].items():
            fh.seek(hdr["data_off"] + (L * E + e) * hdr["stride"])
            rec = torch.frombuffer(bytearray(fh.read(codec.nbytes)), dtype=torch.uint8)
            views, exact = PL.record_views(codec.for_layer(L), rec)
            for f, want in (("w13", torch.stack([gate[0], up[0]])), ("w2", down[0])):
                assert torch.equal(_bytes(views[f]), _bytes(want)), (L, e, f)
            assert torch.equal(_bytes(views["su13"][1]), _bytes(up[1][:H])) and torch.equal(_bytes(views["sv2"]), _bytes(down[1][I:]))
            assert bool(torch.isnan(exact).all())                                 # the format has no exact scales: the pair is NaN NaN


def test_the_stock_store_opens_it_with_the_hosts_codec_and_refuses_it_as_another_form(rig):
    codec = _host_codec(rig["raw"])
    st = _store(rig, codec)
    assert (st.L, st.E) == (len(BITS), E) and st.rec_bytes == codec.nbytes
    rec = st.get(1, 5)
    assert rec is not None and int(rec.numel()) == codec.nbytes
    st.release_now(1, 5)
    nb = int(codec.nbytes)
    table, _rb, _st = FS.record_layout({"payload": ((nb,), torch.uint8)})
    geo = {"payload_bytes": nb, "fields": [list(map(str, d)) for d in codec.describe()]}
    with pytest.raises(FS.FormStoreError, match="form 'payload-exl3' is not 'marlin-nvfp4'"):
        FS.FormStore(rig["path"], 8, form=FS.FORM_MARLIN, geometry=geo, fields=table, fingerprint=FS.checkpoint_fingerprint(rig["root"]))
    with pytest.raises(FS.FormStoreError, match="geometry payload_bytes"):
        FS.FormStore(rig["path"], 8, form=FS.FORM_PAYLOAD_EXL3, geometry=dict(geo, payload_bytes=nb + 64), fields=table, fingerprint=None)


@pytest.mark.parametrize("layer", sorted(BITS))
def test_a_record_lands_in_a_marlin_cards_arena_with_the_arenas_bytes(rig, layer):
    """The 5090's own landing (``host_land`` of the buffer swap, the hand-back) and a 3080's loader both run ``record_land_plan`` /
    ``land_records`` over the card's arena block."""
    codec = _host_codec(rig["raw"])
    st = _store(rig, codec)
    k13, k2 = BITS[layer]
    blk = XA.empty_block(4, H, I, k13, k2, "mul1")
    for f in XA.FIELDS:
        getattr(blk, f).view(torch.uint8).fill_(0xA5)
    keys = [(layer, 3), (layer, 0)]
    n = SC.form_land_rows(st, blk, [2, 1], keys, codec.for_layer(layer))
    assert n is not None and n == 2 * XA.slot_bytes(H, I, k13, k2)
    ref = XA.block_from_projections([rig["raw"][(layer, 0)], rig["raw"][(layer, 3)]])
    for f in XA.FIELDS:
        got = getattr(blk, f)
        assert torch.equal(_bytes(got[1]), _bytes(getattr(ref, f)[0])) and torch.equal(_bytes(got[2]), _bytes(getattr(ref, f)[1])), f
        assert bool((got[0].contiguous().view(torch.uint8) == 0xA5).all()) and bool((got[3].contiguous().view(torch.uint8) == 0xA5).all())
    other = sorted(set(BITS) - {layer})[0]
    assert SC.form_land_rows(st, blk, [0], [(other, 0)], codec.for_layer(other)) is None     # another layer's layout: refused, nothing written
    assert bool((blk.w13[0].contiguous().view(torch.uint8) == 0xA5).all())


def test_a_v100_member_lands_the_same_record_through_its_raw_ingest(rig):
    codec = _host_codec(rig["raw"])
    st = _store(rig, codec)
    lib = X.make_experts(rig["root"], {0: [4, 1, 3], 1: [0, 5]}, CPU, spare=2, decode_ladder=[1, 2, 4], log=QUIET)
    ing = RAW.V100RawIngest(lib, log=QUIET)
    assert ing.codec.nbytes == codec.nbytes                       # one record size on every card
    io = SimpleNamespace(ing=ing, form=None, stream=None)
    assert BSP._one_form_ingest(io) and not BSP._one_form_ingest(SimpleNamespace(ing=None)) and not BSP._one_form_ingest(SimpleNamespace())
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(2, 16) // 8, np.int64), 2, 16, create=True)
    ld = BSP.V100PayloadLoader(ing, board, 1, st.ring.t, stream=None, data=None)
    row = ing.free_slots(1)[0]
    rec = st.get(1, 2)
    assert ld._land(1, 2, row, rec, LN.RING_MARLIN) is None        # CPU: done synchronously
    st.release_now(1, 2)
    assert ing.local_of(1, 2) == row and int(ing.state[1][row]) == RAW.LANDED and int(lib.g2l[lib.li[1], 2]) == -1   # landed, NOT live
    for got, want in zip(lib.slot_projections(1, row), rig["raw"][(1, 2)]):
        assert torch.equal(_bytes(got[0]), _bytes(want[0]))
    ing.publish(1, 2)
    assert int(lib.g2l[lib.li[1], 2]) == row
    with pytest.raises(LN.LaneError, match="host ring's records only"):
        ld._land(1, 4, ing.free_slots(1)[0], st.get(1, 4), LN.RING_ONECAT)
    st.release_now(1, 4)
    with pytest.raises(RAW.V100IngestError, match="already in local slot"):
        ld._land(1, 2, ing.free_slots(1)[0], rec, LN.RING_MARLIN)


def test_the_executor_sends_a_v100_lane_to_the_host_ring_for_a_one_form_format():
    """The stock executor test with ``v100_ring=RING_MARLIN``: the soll is reached the same way, every V100 load names the host ring; the
    1Cat ring is not asked (it is None for EXL3). The default stays the 1Cat ring (test_formhp_bufswap_exec_1119)."""
    drv = BXT._setup()
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(2, 64) // 8, np.int64), 2, 64, create=True)
    peers, landed = BXT._peers(board)
    host_landed = []
    ex = BX.BufSwapHost(drv, board, {LN.RING_MARLIN: BXT._Ring(), LN.RING_ONECAT: None}, v100_tiers=[BXT.V1],
                        host_land=lambda l, e, r: host_landed.append((l, e, r)), v100_ring=LN.RING_MARLIN)
    BXT._run(drv, ex, peers)
    want = drv._central_compute({})
    tiers = [BXT.HOST, BXT.P1, BXT.V1]
    for l in range(drv.T.shape[0]):
        for e in range(drv.T.shape[1]):
            assert tiers[int(want["soll"][l, e])] == int(drv.T[l, e])
    assert drv.flips and not ex.flights and landed and host_landed
    assert all(rid == LN.RING_MARLIN for _l, _e, _r, rid in landed)
    assert BX.BufSwapHost(drv, board, {LN.RING_MARLIN: BXT._Ring(), LN.RING_ONECAT: BXT._Ring()}, v100_tiers=[BXT.V1],
                          host_land=lambda l, e, r: None).v100_ring == LN.RING_ONECAT


def test_the_cold_streams_form_source_builds_the_formats_own_block(rig, boot, monkeypatch):
    """A prefill's cold experts of a layer as ONE packed arena block straight from their records (no CPU row copy): row j*W+i = the
    record of wave j's i-th CPU row; the block is the format's (an Exl3ArenaBlock the tier call reads like a card's arena)."""
    codec = _host_codec(rig["raw"])
    st = _store(rig, codec)
    ids = np.array([5, 2, 0, 4, -1])                                    # CPU row -> expert id (row 4 has none)
    monkeypatch.setattr(CS, "FORM_SOURCE", {"store": st, "codec_fn": lambda l: codec.for_layer(int(l)), "row_expert_fn": lambda l: ids})
    monkeypatch.setattr(CS, "form_ring_only_on", lambda: False)
    cs = CS.GpuStreamColdWave({}, device="cpu", pin=False, copy_stream=False, prefetch=False)
    for layer in sorted(BITS):
        blk = cs._form_grouped(layer, [(0, 1), (2,)], 2, None)
        assert isinstance(blk, XA.Exl3ArenaBlock) and blk.num_experts == 4 and (blk.k13, blk.k2) == BITS[layer]
        ref = XA.block_from_projections([rig["raw"][(layer, e)] for e in (5, 2, 0)])
        for f in XA.FIELDS:
            for slot, r in ((0, 0), (1, 1), (2, 2)):                    # wave 0 rows 0, 1; wave 1 row 0 at index 1 * W + 0
                assert torch.equal(_bytes(getattr(blk, f)[slot]), _bytes(getattr(ref, f)[r])), (layer, f, slot)
        # the tier call over the packed block = the reference over the experts' own block
        g = torch.Generator().manual_seed(7 + layer)
        x = (torch.randn(3, H, generator=g) * 0.5).to(torch.bfloat16)
        w = torch.rand(3, 2, generator=g)
        out = XA.masked_moe(x, blk, torch.tensor([[0, 2], [1, -1], [2, 0]], dtype=torch.int32), w, out_fp32=True)
        want = XA.masked_moe(x, ref, torch.tensor([[0, 2], [1, -1], [2, 0]], dtype=torch.int32), w, out_fp32=True)
        assert torch.equal(out, want)
    assert cs.stats["form_layers"] == len(BITS) and cs.stats["form_experts"] == 3 * len(BITS)
    assert cs._form_grouped(0, [(3, 4)], 2, None) is None and cs.stats["form_norow"] == 1     # an unknown row: the row path as before


def test_without_a_format_block_the_marlin_block_is_built_as_before():
    assert CS._format_form_block({"w13": torch.zeros(2, 3, dtype=torch.int32)}) is None         # no boot format / not its fields
