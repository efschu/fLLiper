# SPDX-License-Identifier: Apache-2.0
"""formhp-v100-formats-1107, lane addition: ONE lane descriptor / stride / format id for every format (formhp_swap_lane_profile.py), CPU only.

Pinned here (byte equality is right where bytes are COPIED -- the transport -- and nowhere else):
  * NVFP4 stays byte-identical: no ``format`` key in the descriptor, the same stride, no id stamped in the slot, the unstamped slot accepted;
  * GGUF: the payload the lane writes from the host's arena block (host codec) is the payload the V100's table codec (``formhp_swap_codec.record_views``) gives back, and
    ``payload_nbytes`` == the host codec's ``nbytes`` (descriptor ``payload_bytes`` = ``payload_nbytes(sel, ckpt)``);
  * int4 / FP8 / MXFP4: the lane sends ``checkpoint_payload`` (the checkpoint's raw blocks) with a stride from ``payload_nbytes``; payload ->
    lane row -> V100 ingest -> export is byte-equal (transport both ways), ``swap.kind`` becomes 'lane' (no host mailbox of another slot size) and
    the peer's ``validate_swap`` accepts it; UP of these formats is refused by name (DOWN only);
  * a slot stamped with ANOTHER format id is refused by name on both sides (peer: ``LaneStaging.verify`` -> NACK; host: ``_verify_up`` -> refusal and
    lane off), never an exception out of the peer's swap thread, never landed;
  * no stream of its own and no work inside a CUDA graph capture: ``put_runs`` called while a capture runs is a named refusal that wrote nothing.
"""
from __future__ import annotations

import importlib.util
import inspect
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_forms as F  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_gguf as GG  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_host as vh  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_1cat_raw as RAW  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_lane_profile as vl  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_codec as PL  # noqa: E402
from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

HERE = os.path.dirname(os.path.abspath(__file__))
MOE = os.path.dirname(os.path.abspath(sc.__file__))
T4 = 4


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


PEER = _load("formhp_v100_peer_lf", os.path.join(MOE, "formhp_v100_peer.py"))
FT = _load("test_formhp_v100_formats_1107_lf", os.path.join(HERE, "test_formhp_v100_formats_1107.py"))  # synthetic checkpoints (gguf-py needed)


def _nvfp4_block(n=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randint(0, 256, s, dtype=torch.uint8, generator=g)  # noqa: E731
    return nl.MarlinExpertBlock(r(n, 160, 2560 * 4).view(torch.int32).reshape(n, 160, 2560), r(n, 40, 5120 * 4).view(torch.int32).reshape(n, 40, 5120),
                                r(n, 160, 1280).view(torch.float8_e4m3fn), r(n, 40, 2560).view(torch.float8_e4m3fn),
                                torch.randn(n, 1, generator=g).to(torch.bfloat16), torch.randn(n, 1, generator=g).to(torch.bfloat16))


def _mk_lane(tmp_path, codec, slots=4, seat=2, **kw):
    nb = kw.get("payload_bytes") or codec.nbytes
    stride = vl.lane_stride(nb)
    win = vh.ShmWindow.create(str(tmp_path / f"stg-{len(os.listdir(tmp_path))}.win"), slots * stride)
    zone = torch.zeros(slots * stride, dtype=torch.uint8)
    lane = vl.ring_lane(codec, slots, seat=seat, tier=T4, bdf="0000:14:00.0", mapping=vl.ShmLaneMapping(win), up_zone=zone, **kw)
    vl.ShmLaneMapping.log.clear()
    return lane, win, zone


def _rows(win, stride, k0, n):
    return torch.frombuffer(win.mm, dtype=torch.uint8)[k0 * stride:(k0 + n) * stride].view(n, stride)


def _staging_peer(win, lane_desc, fmt):
    """The V100 peer's view of the staging the host wrote (LaneStaging over the same bytes)."""
    t = torch.frombuffer(win.mm, dtype=torch.uint8)
    ls = PEER.LaneStaging(lane_desc, "0000:14:00.0", "/tmp", torch.device("cpu"), win=types.SimpleNamespace(t=t, kind="shm", reply={}))
    ls.fmt = fmt
    return ls


# ============================================================================================================= NVFP4: unchanged
def test_nvfp4_descriptor_stride_and_slot_bytes_are_unchanged(tmp_path):
    blk = _nvfp4_block()
    codec = sc.MarlinPayloadCodec.from_block(blk)
    up = {"kind": "shm", "path": "z", "size": 1}
    old = {"slots": 4, "stride": sc._align(64 + codec.nbytes, 4096), "payload_bytes": codec.nbytes, "staging": {"kind": "bar1"}, "up": dict(up), "check": True}
    assert vl.lane_descriptor(codec, 4, up) == old                                  # the descriptor as it was: no 'format' key
    assert vl.lane_descriptor(codec, 4, up, payload_bytes=codec.nbytes, fmt="nvfp4") == old
    lane, win, _z = _mk_lane(tmp_path, codec)
    assert lane.fmt_id is None and lane.stride == old["stride"] and lane.nb == codec.nbytes
    lane.put_runs(2, 9, [(0, 0, 10, 3)], {0: blk})
    row = _rows(win, lane.stride, 0, 1)[0]
    assert int(row[PL.FORMAT_ID_OFFSET:PL.FORMAT_ID_OFFSET + 4].contiguous().view(torch.int32)) == 0   # nothing stamped: the slot bytes of before
    assert vl.ShmLaneMapping.log == ["payload", "fence", "flag", "fence"]                              # payload -> fence -> valid -> fence


# ============================================================================================================= GGUF: host codec
def _gguf_case(tmp_path, types_=None):
    H, I, E, K = 256, 256, 4, 2
    types_ = types_ or [(FT.QT.Q4_K, FT.QT.Q4_K, FT.QT.Q6_K)]
    d, bank = FT._mk_dir(tmp_path, types_, H, I, E, K, fused=True)
    sel = F.select_for_checkpoint(d)
    ck = GG.GgufCheckpoint(d)
    rb_g, rb_d = GG.row_bytes(int(types_[0][0].value), H), GG.row_bytes(int(types_[0][2].value), I)
    from flliper.srt.expfmt.kernel_impl.gguf_arena import GgufArenaBlock

    blk = GgufArenaBlock(w2=torch.from_numpy(bank[0]["down"].copy()), t1=int(types_[0][0].value), t3=int(types_[0][1].value), t2=int(types_[0][2].value),
                         w13=torch.from_numpy(np.concatenate([bank[0]["gate"], bank[0]["up"]], 1)))
    codec = sc.MarlinPayloadCodec.from_block(blk)
    return d, sel, ck, blk, codec, bank, (H, I)


def test_gguf_lane_payload_is_the_host_codec_bytes_and_the_v100_spec_views_it_back(tmp_path):
    d, sel, ck, blk, codec, bank, (H, I) = _gguf_case(tmp_path)
    nb = RAW.payload_nbytes(sel, d)
    assert nb == codec.nbytes                                                       # ONE number: payload_nbytes == the host codec's
    assert vh.format_payload(sel, d, codec.nbytes) == (nb, None)
    lane, win, _z = _mk_lane(tmp_path, codec, payload_bytes=nb, fmt="gguf")
    assert vl.lane_descriptor(codec, 4, {"kind": "shm"}, payload_bytes=nb, fmt="gguf")["format"] == "gguf"
    lane.put_runs(2, 5, [(0, 0, 3, 1), (1, 0, 4, 2)], {0: blk})
    rows = _rows(win, lane.stride, 0, 2)
    assert int(rows[0, PL.FORMAT_ID_OFFSET:PL.FORMAT_ID_OFFSET + 4].contiguous().view(torch.int32)) == PL.FORMAT_IDS["gguf"]
    table = GG.payload_table(ck, PL)
    for j, (addr, e) in enumerate([(1, 3), (2, 4)]):
        views, _ex = PL.record_views(table.for_layer(0), rows[j, 64:64 + nb])
        assert views["w13"].numpy().tobytes() == np.concatenate([bank[0]["gate"][addr], bank[0]["up"][addr]], 0).tobytes()
        assert views["w2"].numpy().tobytes() == bank[0]["down"][addr].tobytes()
        assert views["tt"].tolist() == [int(t.value) for t in (FT.QT.Q4_K, FT.QT.Q4_K, FT.QT.Q6_K)]
        assert rows[j, 16:32].contiguous().view(torch.int64).tolist() == sc.payload_checksum_row(rows[j], nb).tolist()


def test_gguf_payload_size_mismatch_with_the_host_codec_is_named(tmp_path):
    d, sel, ck, blk, codec, bank, _g = _gguf_case(tmp_path)
    with pytest.raises(vh.V100JoinError, match="must be the same table"):
        vh.format_payload(sel, d, codec.nbytes + 64)


# ============================================================================================================= int4 / FP8 / MXFP4: raw payload
def _raw_cases(tmp_path):
    gen = torch.Generator().manual_seed(5)
    out = {}
    d = str(tmp_path / "i4")
    FT._int4_checkpoint(d, 128, 64, 4, 2, 1, 32, False, gen)
    out["int4"] = d
    d = str(tmp_path / "f8")
    FT._fp8_checkpoint(d, 256, 256, 4, 2, 1, "block", gen)
    out["fp8"] = d
    d = str(tmp_path / "mx")
    FT._mx_checkpoint(d, 256, 256, 4, 2, 1, gen)
    out["mxfp4"] = d
    return out


@pytest.mark.parametrize("fmt", ["int4", "fp8", "mxfp4"])
def test_raw_format_lane_sends_the_checkpoint_blocks_and_the_v100_lands_them_byte_equal(tmp_path, fmt):
    ck_dir = _raw_cases(tmp_path)[fmt]
    sel = F.select_for_checkpoint(ck_dir)
    host_codec = sc.MarlinPayloadCodec.from_block(_nvfp4_block(2))     # the host's arena codec of ANOTHER shape: must not decide the V100 payload
    nb, src = vh.format_payload(sel, ck_dir, host_codec.nbytes)
    assert nb == RAW.payload_nbytes(sel, ck_dir) != host_codec.nbytes and callable(src)
    desc = vl.lane_descriptor(host_codec, 4, {"kind": "shm"}, payload_bytes=nb, fmt=fmt)
    assert desc["payload_bytes"] == nb and desc["stride"] == vl.lane_stride(nb) and desc["format"] == fmt
    lane, win, _z = _mk_lane(tmp_path, host_codec, payload_bytes=nb, fmt=fmt, payload_source=src)
    assert lane.stride == vl.lane_stride(nb) and lane.up_slots == 0                # DOWN only
    lane.put_runs(2, 7, [(0, 0, 1, 0), (1, 0, 3, 0)], {})                        # no host arena block needed: the checkpoint is the source
    rows = _rows(win, lane.stride, 0, 2)
    assert vl.ShmLaneMapping.log == ["payload", "fence", "flag", "flag", "fence"]
    assert int(rows[0, PL.FORMAT_ID_OFFSET:PL.FORMAT_ID_OFFSET + 4].contiguous().view(torch.int32)) == PL.FORMAT_IDS[fmt]
    for j, e in enumerate((1, 3)):
        want = RAW.checkpoint_payload(sel, ck_dir, 0, e)
        assert torch.equal(rows[j, 64:64 + nb], want[:nb])                          # the lane copied the checkpoint's bytes
        assert rows[j, 16:32].contiguous().view(torch.int64).tolist() == sc.payload_checksum_row(rows[j], nb).tolist()
    # the peer's side: header (job, layer, expert, valid), format check, checksum, then the ingest lands it and exports it again byte-equal
    ls = _staging_peer(win, desc, fmt)
    hd = ls.headers()
    # the header index of the peer's LaneBar: (layer, expert) -> row among the rows stamped with this job
    where = {(int(h[1]), int(h[2])): j for j, h in enumerate(hd) if int(h[3]) == 1 and int(h[0]) == 7}
    assert where[(0, 3)] == 1 and ls.verify(1, hd) is None
    if fmt == "int4":
        x = XI_make(ck_dir, sel, {0: [0, 2]})
    elif fmt == "fp8" or fmt == "mxfp4":
        x = TM_make(ck_dir, sel, {0: [0, 2]})
    ing = RAW.V100RawIngest(x, log=lambda s: None)
    slot = ing.ingest_payload(0, 3, ls.rows()[1, 64:64 + nb])   # the row's payload window, the view the ingest reads where it lies
    assert torch.equal(ing.export_payload(0, 3)[:nb], rows[1, 64:64 + nb])           # lane row -> V100 arena -> payload: byte-equal
    assert slot == ing.local_of(0, 3)
    # a lane WITHOUT an up_source (the host has no arena instance of the format) keeps UP off, named
    with pytest.raises(sc.LaneRefusedError, match="UP of .* not served"):
        lane.land_runs(2, 5, [([0], 0, [7], None, [0])])
    with pytest.raises(sc.LaneRefusedError, match="UP of .* not served"):
        lane.check_zone(2, 5, [0], 0, [7])


def XI_make(ck_dir, sel, held):
    return FT.XI.V100ExpertsInt4(ck_dir, held, torch.device("cpu"), selection=sel, ops=FT.Wna16RefOps(), log=lambda s: None, spare=2, prefill_slab_tokens=8)


def TM_make(ck_dir, sel, held):
    return FT.TM.V100ExpertsTm(ck_dir, held, torch.device("cpu"), selection=sel, ops=FT.TmOpsRef(), log=lambda s: None, spare=2, prefill_slab_tokens=8)


@pytest.mark.parametrize("fmt", ["int4", "fp8", "mxfp4"])
def test_swap_section_of_a_raw_format_keeps_the_host_mailbox_and_the_lane_names_its_own_payload(tmp_path, fmt):
    """formhp-v100-up-1107: the mailbox stays the host codec's slot (CPU-tier halves are header-only for these formats: LAND = the V100's own
    checkpoint, PREPARE = release + the host fills the payload), the lane section names the format and the V100's raw payload size."""
    ck_dir = _raw_cases(tmp_path)[fmt]
    sel = F.select_for_checkpoint(ck_dir)
    codec = sc.MarlinPayloadCodec.from_block(_nvfp4_block(2))
    nb, _src = vh.format_payload(sel, ck_dir, codec.nbytes)
    mb = types.SimpleNamespace(path="/x/mb", n_seats=4, codec=codec, slots=8, stride=vl.lane_stride(codec.nbytes),
                               tensor=torch.zeros(4 * 2 * 8 * vl.lane_stride(codec.nbytes), dtype=torch.uint8))
    lane = vl.lane_descriptor(codec, 4, {"kind": "shm", "path": "z", "size": 4 * vl.lane_stride(nb)}, {"kind": "bar1"}, payload_bytes=nb, fmt=fmt,
                              up_mode="ack")
    sw = vh.swap_section(mb, 2, spare_per_layer=1, lane=lane)
    assert sw["kind"] == "shm" and sw["payload_bytes"] == codec.nbytes and sw["stride"] == mb.stride and sw["lane"]["format"] == fmt
    v = PEER.validate_swap(dict(sw))
    assert v["lane"]["payload_bytes"] == nb and v["lane"]["stride"] == vl.lane_stride(nb) and v["lane"]["up_mode"] == "ack"
    # without a lane (no UP zone could be built) the seat still swaps through the mailbox
    assert vh.swap_section(mb, 2, spare_per_layer=1, lane=None)["kind"] == "shm"
    # NVFP4 / GGUF (payload == host codec): unchanged
    sw2 = vh.swap_section(mb, 2, spare_per_layer=1, lane=vl.lane_descriptor(codec, 4, {"kind": "shm", "path": "z", "size": 4 * mb.stride}))
    assert sw2["kind"] == "shm" and "format" not in sw2["lane"] and PEER.validate_swap(dict(sw2))["lane"]["payload_bytes"] == codec.nbytes


# ============================================================================================================= format id: both sides, by name
def test_peer_refuses_a_slot_stamped_with_another_format_and_accepts_unstamped_nvfp4(tmp_path):
    blk = _nvfp4_block()
    codec = sc.MarlinPayloadCodec.from_block(blk)
    lane, win, _z = _mk_lane(tmp_path, codec)                                      # NVFP4 lane: nothing stamped
    lane.put_runs(2, 3, [(0, 0, 8, 1)], {0: blk})
    desc = vl.lane_descriptor(codec, 4, {"kind": "shm"})
    ls = _staging_peer(win, desc, "nvfp4")
    assert ls.verify(0, ls.headers()) is None
    ls.fmt = "gguf"                                                                # a GGUF peer receiving an unstamped slot: accepted (0 = not stamped)
    assert ls.verify(0, ls.headers()) is None
    # stamp the row as GGUF (as a foreign sender would): an NVFP4 peer names it
    row = _rows(win, lane.stride, 0, 1)[0]
    row[PL.FORMAT_ID_OFFSET:PL.FORMAT_ID_OFFSET + 4] = torch.tensor([PL.FORMAT_IDS["gguf"]], dtype=torch.int32).view(torch.uint8)
    ls.fmt = "nvfp4"
    msg = ls.verify(0, ls.headers())
    assert msg and "stamped format 'gguf'" in msg and "computes 'nvfp4'" in msg
    ls.fmt = "int4"
    assert "stamped format 'gguf'" in ls.verify(0, ls.headers())
    ls.fmt = "gguf"
    assert ls.verify(0, ls.headers()) is None


def test_the_peers_lane_check_turns_a_foreign_format_into_a_nack_text_not_an_exception(tmp_path):
    blk = _nvfp4_block()
    codec = sc.MarlinPayloadCodec.from_block(blk)
    lane, win, _z = _mk_lane(tmp_path, codec)
    lane.put_runs(2, 3, [(0, 0, 8, 1)], {0: blk})
    row = _rows(win, lane.stride, 0, 1)[0]
    row[PL.FORMAT_ID_OFFSET:PL.FORMAT_ID_OFFSET + 4] = torch.tensor([PL.FORMAT_IDS["fp8"]], dtype=torch.int32).view(torch.uint8)
    p = PEER.V100Peer.__new__(PEER.V100Peer)
    p.lane = _staging_peer(win, vl.lane_descriptor(codec, 4, {"kind": "shm"}), "nvfp4")
    p.swap_stream = types.SimpleNamespace(synchronize=lambda: None)
    p.vis, p.stats, p.rank, p.seat = None, {"swap": {}}, 3, 2
    bad = PEER.LaneBar(p, p.lane, types.SimpleNamespace(ack=False)).verify_row(0)
    assert isinstance(bad, str) and "stamped format 'fp8'" in bad                   # the string the NACK carries (LAND / COMMIT paths)


def test_host_refuses_an_up_row_stamped_with_another_format_by_name_and_switches_the_lane_off(tmp_path):
    d, sel, ck, blk, codec, bank, _g = _gguf_case(tmp_path)
    nb = RAW.payload_nbytes(sel, d)
    lane, win, zone = _mk_lane(tmp_path, codec, payload_bytes=nb, fmt="gguf")
    up = PEER.LaneUp({"slots": 4, "stride": lane.stride, "payload_bytes": nb, "up": {}}, "/tmp", torch.device("cpu"),
                     region=types.SimpleNamespace(t=zone, desc={}))
    up.fmt_id = PL.FORMAT_IDS["gguf"]
    row = torch.zeros((1, lane.stride), dtype=torch.uint8)
    sc.pack_block_rows(codec, blk, [1], row)
    up.push(0, 5, 0, 3, row[0, 64:64 + nb].clone())
    lane.check_zone(2, 5, [0], 0, [3])                                              # stamped GGUF into a GGUF lane: sound
    up.fmt_id = PL.FORMAT_IDS["int4"]
    up.push(1, 5, 0, 4, row[0, 64:64 + nb].clone())                                 # stamped int4 into a GGUF lane
    with pytest.raises(sc.LaneRefusedError, match="CHECKSUM MISMATCH"):
        lane.check_zone(2, 5, [1], 0, [4])
    assert lane.disabled                                                           # off for new plans, the mailbox keeps the seat
    # an NVFP4 lane takes an unstamped push (the peer stamps nothing for NVFP4) and refuses a stamped GGUF one
    blk2 = _nvfp4_block()
    codec2 = sc.MarlinPayloadCodec.from_block(blk2)
    lane2, _w2, zone2 = _mk_lane(tmp_path, codec2)
    up2 = PEER.LaneUp({"slots": 4, "stride": lane2.stride, "payload_bytes": codec2.nbytes, "up": {}}, "/tmp", torch.device("cpu"),
                      region=types.SimpleNamespace(t=zone2, desc={}))
    row2 = torch.zeros((1, lane2.stride), dtype=torch.uint8)
    sc.pack_block_rows(codec2, blk2, [2], row2)
    up2.push(0, 6, 0, 9, row2[0, 64:64 + codec2.nbytes].clone())
    lane2.check_zone(2, 6, [0], 0, [9])
    up2.fmt_id = PL.FORMAT_IDS["gguf"]
    up2.push(1, 6, 0, 10, row2[0, 64:64 + codec2.nbytes].clone())
    with pytest.raises(sc.LaneRefusedError, match="CHECKSUM MISMATCH"):
        lane2.check_zone(2, 6, [1], 0, [10])


# ============================================================================================================= capture safety
def test_the_lane_never_runs_inside_a_graph_capture_and_creates_no_stream(tmp_path, monkeypatch):
    blk = _nvfp4_block()
    codec = sc.MarlinPayloadCodec.from_block(blk)
    lane, win, _z = _mk_lane(tmp_path, codec)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(sc.LaneRefusedError, match="never runs inside a capture"):
        lane.put_runs(2, 3, [(0, 0, 8, 1)], {0: blk})
    assert not bytes(win.mm[:lane.stride]).strip(b"\0")                              # nothing was written
    # no stream of its own: the module (and the peer's lane classes) create / switch none
    for mod in (vl,):
        src = inspect.getsource(mod)
        assert "cuda.Stream(" not in src and "ExternalStream(" not in src and "torch.cuda.stream(" not in src.replace('"""', "")
    assert "torch.cuda.Stream(" not in inspect.getsource(PEER.LaneStaging) + inspect.getsource(PEER.LaneUp)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert lane.put_runs(2, 3, [(0, 0, 8, 1)], {0: blk}) == lane.stride               # outside a capture it serves as before


def test_a_capture_check_that_cannot_run_is_not_a_capture():
    vl._not_capturing("put_runs")   # CPU build / no runtime: returns, never raises
