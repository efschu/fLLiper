# SPDX-License-Identifier: Apache-2.0
"""formhp-v100-up-1107: UP (V100 -> host) of int4 / FP8 / MXFP4 experts WITHOUT a payload from the V100. CPU only.

The weights are read-only and on the host: a move off the V100 does not have to fetch bytes from it. The V100's PREPARE only RELEASES the slot; its
UP row in the lane zone is the receipt (header (job, layer, expert, valid) LAST, format id at +40, no payload); the host lands the expert from its OWN
source (the checkpoint through the format's Marlin repack -- the bytes a LAND from the checkpoint writes) into its destination slot.

Pinned: the landed slot is BYTE-equal to the checkpoint-load of that expert (``native_to_marlin`` of the checkpoint read: a copy of what the host
itself builds) and, read back through the format's own inverse, equals the checkpoint's blocks; it COMPUTES like it (dense forward, tolerance); the
peer's PREPARE pushes the receipt (and nothing else); a foreign format stamp / another job's header is refused by name; a format the host holds in no
card arena (no Marlin instance) keeps UP off, named (``up_slots`` 0) -- the one case where UP is moot.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_construct as fc  # noqa: E402
from flliper.srt.expfmt import entry as _entry  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_forms as F  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_host as vh  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_1cat_raw as RAW  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_lane_profile as vl  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_codec as PL  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

HERE = os.path.dirname(os.path.abspath(__file__))
MOE = os.path.dirname(os.path.abspath(sc.__file__))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


PEER = _load("formhp_v100_peer_up", os.path.join(MOE, "formhp_v100_peer.py"))
LF = _load("test_formhp_v100_lane_formats_1107_up", os.path.join(HERE, "test_formhp_v100_lane_formats_1107.py"))
FT = LF.FT
H, I, E = 512, 256, 3


@pytest.fixture
def boot(request):
    """Set the process-wide expert format of the checkpoint (what the host's construction does), reset afterwards."""
    state = {}

    def go(ck_dir):
        fmt, _ev = _entry.from_env_or_checkpoint(ck_dir)
        _entry.set_current(fmt)
        state["fmt"] = fmt
        return fmt

    yield go
    _entry.set_current(None)


def _ckpt(tmp_path, fmt):
    gen = torch.Generator().manual_seed(51)
    d = str(tmp_path / fmt)
    if fmt == "int4":
        FT._int4_checkpoint(d, H, I, E, 2, 1, 32, False, gen)
    elif fmt == "fp8":
        FT._fp8_checkpoint(d, H, I, E, 2, 1, "block", gen)
    else:
        FT._mx_checkpoint(d, H, I, E, 2, 1, gen)
    return d


@pytest.mark.parametrize("fmt", ["int4", "fp8", "mxfp4"])
def test_up_of_a_raw_format_lands_from_the_checkpoint_byte_equal_and_computes_the_same(tmp_path, boot, fmt):
    d = _ckpt(tmp_path, fmt)
    sel = F.select_for_checkpoint(d)
    f = boot(d)
    src = fc.CheckpointExpertSource(d)
    ne0, ne2 = src.native_expert(0, 0), src.native_expert(0, 2)
    # the host's destination arena: 4 slots of expert 0 (a live Marlin block of the boot's format); expert 2 will land in slot 3
    blk = f.native_to_marlin(fc._native_block([ne0] * 4, f), torch.bfloat16)
    ref = f.native_to_marlin(fc._native_block([ne2], f), torch.bfloat16)          # the checkpoint-load of expert 2 (S = 1)
    before0 = {k: v.clone() for k, v in sc.block_read(blk, 0).items()}
    up_source = vh.format_up_source(sel, d)
    assert callable(up_source)
    nb, payload_source = vh.format_payload(sel, d, 1)
    codec = sc.MarlinPayloadCodec.from_block(blk)
    lane, win, zone = LF._mk_lane(tmp_path, codec, payload_bytes=nb, fmt=fmt, payload_source=payload_source, up_source=up_source)
    assert lane.up_ack and lane.up_slots == lane.slots > 0                         # the planner may plan UP for this seat
    desc = vl.lane_descriptor(codec, 4, {"kind": "shm"}, payload_bytes=nb, fmt=fmt, up_mode="ack")
    assert desc["up_mode"] == "ack"
    # the V100's PREPARE: the receipt only
    up = PEER.LaneUp(dict(desc, up={}), "/tmp", torch.device("cpu"), region=types.SimpleNamespace(t=zone, desc={}))
    assert up.ack
    up.fmt_id = PL.FORMAT_IDS[fmt]
    assert up.push_ack(1, 7, 0, 2) == 0
    row = zone[lane.stride:2 * lane.stride]
    assert tuple(row[:16].view(torch.int32).tolist()) == (7, 0, 2, 1) and int(row[PL.FORMAT_ID_OFFSET:PL.FORMAT_ID_OFFSET + 4].view(torch.int32)) == PL.FORMAT_IDS[fmt]
    assert not bool(row[64:].any())                                                  # no payload crossed the V100 link
    moved = lane.land_runs(2, 7, [([1], 0, [2], blk, [3])])
    assert moved == 64 and lane.up_ack
    # landed slot == the checkpoint-load of that expert, byte for byte (a copy of what the host builds itself); the other slots are untouched
    got, want = sc.block_read(blk, 3), sc.block_read(ref, 0)
    for k in want:
        assert got[k].reshape(-1).view(torch.uint8).tolist() == want[k].reshape(-1).view(torch.uint8).tolist(), k
    for k, v in sc.block_read(blk, 0).items():
        assert torch.equal(v, before0[k]), k
    # read back through the format's inverse: the checkpoint's own blocks (codes bytes and scales as shipped)
    back = fc._read_native_from_marlin(blk, 3)
    for a, b in zip((back.gate, back.up, back.down), (ne2.gate, ne2.up, ne2.down)):
        assert torch.equal(a[0], b[0])
        sa, sb = torch.as_tensor(a[1]).float(), torch.as_tensor(b[1]).float()
        # the HOST's own Marlin arena keeps FP8 block scales in bf16 (its existing repack, not the V100's): the inverse is that rounding, 2^-8 relative
        assert torch.equal(sa, sb) if fmt != "fp8" else bool(((sa - sb).abs() <= sb.abs() * 2 ** -8).all())
    # and it computes like the checkpoint expert (tolerance)
    x = torch.randn(3, H) * 0.5
    ya, yb = fc.dense_expert_forward(back, x), fc.dense_expert_forward(ne2, x)
    assert float((ya - yb).norm() / (yb.norm() + 1e-9)) < (1e-2 if fmt == "fp8" else 1e-5) and float(yb.abs().max()) > 0   # fp8: the host arena's bf16 scales


@pytest.mark.parametrize("fmt", ["int4"])
def test_a_foreign_stamp_or_another_jobs_header_is_refused_by_name_and_nothing_lands(tmp_path, boot, fmt):
    d = _ckpt(tmp_path, fmt)
    sel = F.select_for_checkpoint(d)
    f = boot(d)
    ne = fc.CheckpointExpertSource(d).native_expert(0, 0)
    blk = f.native_to_marlin(fc._native_block([ne] * 4, f), torch.bfloat16)
    snap = {k: v.clone() for k, v in sc.block_read(blk, 3).items()}
    nb, ps = vh.format_payload(sel, d, 1)
    lane, win, zone = LF._mk_lane(tmp_path, sc.MarlinPayloadCodec.from_block(blk), payload_bytes=nb, fmt=fmt, payload_source=ps,
                                  up_source=vh.format_up_source(sel, d))
    desc = vl.lane_descriptor(lane.codec, 4, {"kind": "shm"}, payload_bytes=nb, fmt=fmt, up_mode="ack")
    up = PEER.LaneUp(dict(desc, up={}), "/tmp", torch.device("cpu"), region=types.SimpleNamespace(t=zone, desc={}))
    up.fmt_id = PL.FORMAT_IDS["gguf"]                                               # a row stamped with another format
    up.push_ack(0, 7, 0, 2)
    with pytest.raises(sc.LaneRefusedError, match="FORMAT MISMATCH"):
        lane.land_runs(2, 7, [([0], 0, [2], blk, [3])])
    assert lane.disabled
    lane2, _w, zone2 = LF._mk_lane(tmp_path, sc.MarlinPayloadCodec.from_block(blk), payload_bytes=nb, fmt=fmt, payload_source=ps,
                                   up_source=vh.format_up_source(sel, d))
    up2 = PEER.LaneUp(dict(desc, up={}), "/tmp", torch.device("cpu"), region=types.SimpleNamespace(t=zone2, desc={}))
    up2.fmt_id = PL.FORMAT_IDS[fmt]
    up2.push_ack(0, 7, 0, 2)
    with pytest.raises(sc.LaneRefusedError, match="did not land"):
        lane2.land_runs(2, 8, [([0], 0, [2], blk, [3])])                            # another job's header
    with pytest.raises(sc.FormhpControlError, match="beyond the zone"):
        lane2.land_runs(2, 7, [([9], 0, [2], blk, [3])])
    for k, v in sc.block_read(blk, 3).items():
        assert torch.equal(v, snap[k]), k                                           # nothing landed in any case


def test_the_peers_prepare_pushes_the_receipt_only_for_an_ack_lane_and_nacks_a_missing_expert():
    PP = LF.PEER
    LP = _load("test_formhp_v100_lane_peer_1107_up", os.path.join(HERE, "test_formhp_v100_lane_peer_1107.py"))
    p = LP._peer()
    p.lane_up.ack = True
    p.lane_up.fmt_id = PL.FORMAT_IDS["int4"]
    LP._post(p, LP.P.KIND_PREPARE, 6, [(0, 10, LP.T4, 0, LP.K0 + 2)])
    LP._apply(p)
    row = p.lane_up.t[2 * LP.STRIDE:3 * LP.STRIDE]
    assert tuple(row[:16].view(torch.int32).tolist()) == (6, 0, 10, 1) and not bool(row[64:].any())
    assert int(row[PL.FORMAT_ID_OFFSET:PL.FORMAT_ID_OFFSET + 4].view(torch.int32)) == PL.FORMAT_IDS["int4"]
    assert p.stats["swap"]["lane_prepared"] == 1 and p.ing.local_of(0, 10) == 0       # a PREPARE releases nothing by itself
    q = LP._peer()
    q.lane_up.ack = True
    LP._post(q, LP.P.KIND_PREPARE, 6, [(0, 77, LP.T4, 0, LP.K0)])
    LP._apply(q)
    assert LP._ack(q)[1][:8] == LP.P.NACK_FP and not bool(q.lane_up.t.any())


def test_a_format_the_host_computes_on_no_card_arena_keeps_up_off_by_name(tmp_path, boot, monkeypatch, caplog):
    d = _ckpt(tmp_path, "int4")
    sel = F.select_for_checkpoint(d)
    boot(d)
    from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg

    monkeypatch.setattr(mg, "marlin_refusal", lambda desc: "no Marlin instance for this descriptor")
    import logging

    with caplog.at_level(logging.WARNING):
        assert vh.format_up_source(sel, d) is None
    assert "no Marlin arena instance" in caplog.text and "serves static" in caplog.text
    nb, ps = vh.format_payload(sel, d, 1)
    lane, _w, _z = LF._mk_lane(tmp_path, sc.MarlinPayloadCodec.from_block(LF._nvfp4_block(2)), payload_bytes=nb, fmt="int4", payload_source=ps)
    assert not lane.up_ack and lane.up_slots == 0                                   # the seat stays DOWN only, named
    with pytest.raises(sc.LaneRefusedError, match="nothing to land"):
        lane.land_runs(2, 5, [([0], 0, [1], None, [0])])


def test_nvfp4_gguf_lanes_and_the_boot_format_check(tmp_path, boot):
    # NVFP4 / GGUF never take the receipt route
    assert vh.format_up_source(None, "x") is None
    d = _ckpt(tmp_path, "int4")
    sel = F.select_for_checkpoint(d)
    # the boot's format is still the line's default (nvfp4): the receipt route is NOT offered (named), never a wrong repack
    _entry.set_current(None)
    assert vh.format_up_source(sel, d) is None


# ============================================================================================================ mailbox halves (V100 <-> CPU tier)
def _mailbox(codec, slots=4, seats=2):
    n = sc.SwapMailbox.bytes_needed(codec, slots, seats)
    return sc.SwapMailbox(torch.zeros(n, dtype=torch.uint8), codec, slots, seats)


@pytest.mark.parametrize("fmt", ["int4", "fp8", "mxfp4"])
def test_a_header_only_mailbox_prepare_is_filled_by_the_host_from_its_own_source_byte_equal_to_the_checkpoint_load(tmp_path, boot, fmt):
    d = _ckpt(tmp_path, fmt)
    sel = F.select_for_checkpoint(d)
    f = boot(d)
    src = fc.CheckpointExpertSource(d)
    ne = src.native_expert(0, 2)
    ref = f.native_to_marlin(fc._native_block([ne], f), torch.bfloat16)
    codec = sc.MarlinPayloadCodec.from_block(ref)
    mb = _mailbox(codec)
    vh.install_up_fill(mb, 1, vh.format_up_source(sel, d))
    # the V100's mailbox PREPARE: the header only (valid last), payload untouched
    b = mb._base(1, sc.UP, 2)
    mb.tensor[b:b + 16] = torch.tensor([5, 0, 2, 1], dtype=torch.int32).view(torch.uint8)
    assert not bool(mb.tensor[b + 64:b + 64 + codec.nbytes].any())
    # what the cascade does at its landing: read the slot through rows() / get()
    rows = mb.rows(1, sc.UP, 2, 1)
    fields, exact = codec.unpack(rows[0, 64:64 + codec.nbytes])
    want = sc.block_read(ref, 0)
    for k in want:
        assert fields[k].reshape(-1).view(torch.uint8).tolist() == want[k].reshape(-1).view(torch.uint8).tolist(), k
    g_fields, g_exact = mb.get(1, sc.UP, 2, job=5, layer=0, expert=2)
    assert all(torch.equal(g_fields[k].reshape(-1).view(torch.uint8), fields[k].reshape(-1).view(torch.uint8)) for k in fields)
    # the CPU-tier landing converts the slot back to the checkpoint's blocks and it computes like the checkpoint expert (tolerance)
    back = sc.payload_to_native(g_fields, g_exact)
    x = torch.randn(3, H) * 0.5
    ya, yb = fc.dense_expert_forward(back, x), fc.dense_expert_forward(ne, x)
    assert float((ya - yb).norm() / (yb.norm() + 1e-9)) < (1e-2 if fmt == "fp8" else 1e-5)
    # another seat's slots and the DOWN direction are never touched; a second read does not refill (same header)
    assert not bool(mb.rows(0, sc.UP, 0, 4).any()) and not bool(mb.rows(1, sc.DOWN, 0, 4).any())


def test_the_peers_mailbox_halves_of_a_raw_format_move_no_bytes():
    LP = _load("test_formhp_v100_lane_peer_1107_up2", os.path.join(HERE, "test_formhp_v100_lane_peer_1107.py"))
    P_ = LP.P

    class NoPayloadMb(sc.SwapMailbox):
        """The shared mailbox of header-only halves: the header path (rows/index/put_header of the shared class) stays open -- the peer's
        identity check reads headers by design -- every PAYLOAD write is refused by name; that the payload also stayed unread shows in the
        ingest never seeing a buffer and the slot's payload window staying zero."""

        def __init__(self):
            codec = sc.MarlinPayloadCodec({"payload": ((64,), torch.uint8)})
            super().__init__(torch.zeros(sc.SwapMailbox.bytes_needed(codec, 8, 3), dtype=torch.uint8), codec, 8, n_seats=3)
            self.puts = []

        def seed(self, d, k, job, layer, expert):
            sc.SwapMailbox.put_header(self, 2, d, k, job, layer, expert)

        def put_payload(self, *a, **kw):
            raise AssertionError("a raw-format mailbox half must not write the payload")

        def put_header(self, seat, d, k, job, layer, expert):
            self.puts.append((d, k, job, layer, expert))

    p = LP._peer(cap=4)
    p.mb, p.mb_seat, p.mb_ckpt, p.raw_fmt = NoPayloadMb(), 2, True, True
    LP._data(p, mode="ckpt")
    got = []
    p.ing.ingest_checkpoint = lambda L, e, stream=None, slot=None: got.append((L, e)) or (p.ing.free_slots(L)[0] if slot is None else slot)
    p.mb.seed(P_.MB_DOWN, 0, 9, 0, 20)
    LP._post(p, P_.KIND_LAND, 9, [(0, 20, LP.T4, 2, 0)])          # k = 0: the mailbox (k < BAR_K0)
    LP._apply(p)
    assert got == [(0, 20)] and LP._ack(p)[1][:8] != P_.NACK_FP     # landed from this card's own checkpoint, ack normal
    assert not p.ing.bufs                                           # ckpt halves carry no payload buffer into the ingest: moved bytes = 0
    LP._post(p, P_.KIND_PREPARE, 10, [(0, 10, LP.T4, 0, 1)])      # a mailbox PREPARE: the receipt header, nothing else
    LP._apply(p)
    assert p.mb.puts == [(P_.MB_UP, 1, 10, 0, 10)] and LP._ack(p)[1][:8] != P_.NACK_FP
    b = p.mb._base(2, sc.DOWN, 0)                                   # both halves are header-only: the payload windows stayed empty over LAND and PREPARE
    assert not bool(p.mb.tensor[b + 64:b + p.mb.stride].any())
    q = LP._peer(cap=4)
    q.mb, q.mb_seat, q.mb_ckpt, q.raw_fmt = NoPayloadMb(), 2, True, True
    LP._data(q, mode="ckpt")
    LP._post(q, P_.KIND_PREPARE, 10, [(0, 77, LP.T4, 0, 1)])      # an expert this card does not hold: a NACK by name, no header
    LP._apply(q)
    assert LP._ack(q)[1][:8] == P_.NACK_FP and q.mb.puts == []


def test_a_planned_up_half_of_an_ack_seat_does_not_drop_the_job_and_check_zone_passes(tmp_path, boot):
    """The review's drop storm: check_zone threw for every V100 -> host pair of a raw seat and _lane_drop dropped the whole job (and the next plan chose
    the same pair). With up_slots > 0 and the receipt route the zone check passes, the landing happens, nothing is refused."""
    d = _ckpt(tmp_path, "int4")
    sel = F.select_for_checkpoint(d)
    f = boot(d)
    ne = fc.CheckpointExpertSource(d).native_expert(0, 1)
    blk = f.native_to_marlin(fc._native_block([ne] * 4, f), torch.bfloat16)
    nb, ps = vh.format_payload(sel, d, 1)
    lane, _w, zone = LF._mk_lane(tmp_path, sc.MarlinPayloadCodec.from_block(blk), payload_bytes=nb, fmt="int4", payload_source=ps,
                                 up_source=vh.format_up_source(sel, d))
    desc = vl.lane_descriptor(lane.codec, 4, {"kind": "shm"}, payload_bytes=nb, fmt="int4", up_mode="ack")
    up = PEER.LaneUp(dict(desc, up={}), "/tmp", torch.device("cpu"), region=types.SimpleNamespace(t=zone, desc={}))
    up.fmt_id = PL.FORMAT_IDS["int4"]
    for j, e in enumerate((1, 2)):
        up.push_ack(j, 6, 0, e)
    mb = types.SimpleNamespace(vlanes={2: lane})
    assert sc._vlane(mb, 2) is lane and lane.up_slots == lane.slots              # lane_of's bup = ln.slots stays valid for this seat
    lane.check_zone(2, 6, [0, 1], 0, [1, 2])                                      # no exception
    assert lane.land_runs(2, 6, [([0, 1], 0, [1, 2], blk, [2, 3])]) == 2 * 64 and not lane.disabled


# ============================================================================================================ small review items
def test_a_seat_whose_lane_descriptor_fails_serves_static_named_not_a_join_abort(tmp_path, boot, caplog):
    import logging

    d = _ckpt(tmp_path, "int4")
    boot(d)
    codec = sc.MarlinPayloadCodec.from_block(LF._nvfp4_block(2))
    ej = vh.ExternalJoin.__new__(vh.ExternalJoin)
    ej.swap_mailbox = types.SimpleNamespace(path="/x", n_seats=4, codec=codec, slots=4, stride=vl.lane_stride(codec.nbytes), tensor=torch.zeros(4))
    ej.spare_by_seat = {}
    ej._lane_descriptor = lambda rank, card: (_ for _ in ()).throw(vh.V100JoinError("GGUF payload layout differs from the host codec"))
    with caplog.at_level(logging.WARNING):
        assert ej._swap_for(3, 2, types.SimpleNamespace(swaps=True)) is None
    assert "serves STATIC" in caplog.text and "GGUF payload layout differs" in caplog.text
    assert ej._swap_for(3, 2, types.SimpleNamespace(swaps=False)) is None


def test_expert_bytes_counts_the_replicated_scales_of_the_arena(tmp_path):
    gen = torch.Generator().manual_seed(2)
    sizes = {}
    for G in (128, -1, 256):
        d = str(tmp_path / f"g{G}")
        FT._int4_checkpoint(d, 256, 256, 2, 2, 1, G, False, gen)
        sizes[G] = F.expert_bytes(F.select_for_checkpoint(d), d)
    assert sizes[-1] == sizes[256] == sizes[128]           # per channel / g256 are served over 128-value kernel groups: the arena (and the floor) is g128's


def test_the_tm_prepare_probe_is_a_named_measured_refusal(tmp_path):
    class Refuses(FT.TmOpsRef):
        def prepare(self, kind, codes, scales, group):
            raise RuntimeError("K % 128 != 0")

    d = _ckpt(tmp_path, "fp8")
    with pytest.raises(FT.TM.V100ExpertsError, match=r"prepare \[k=.*does not run on this build.*measured at load"):
        FT.TM.V100ExpertsTm(d, {0: [0]}, torch.device("cpu"), selection=F.select_for_checkpoint(d), ops=Refuses(), log=lambda s: None)


# ============================================================================================================ Kurzreview N1: A1 / A2
def _ej(up, raw=True, lane=None):
    codec = sc.MarlinPayloadCodec.from_block(LF._nvfp4_block(2))
    stride = vl.lane_stride(codec.nbytes)
    ej = vh.ExternalJoin.__new__(vh.ExternalJoin)
    ej.swap_mailbox = types.SimpleNamespace(path="/x/mb", n_seats=4, codec=codec, slots=4, stride=stride, up_sources={},
                                            tensor=torch.zeros(4 * 2 * 4 * stride, dtype=torch.uint8))
    ej.spare_by_seat = {}
    ej.sel = types.SimpleNamespace(format="int4" if raw else "nvfp4")
    ej._format_payload = lambda: ((512, (lambda l, e: None)) if raw else (None, None))
    ej._format_up = lambda: up
    ej._lane_descriptor = lambda rank, card: lane
    return ej


def test_a1_a_raw_seat_without_an_up_source_is_static_named_and_never_a_swap_seat(caplog):
    import logging

    ej = _ej(up=None)
    with caplog.at_level(logging.WARNING):
        assert ej._swap_for(3, 2, types.SimpleNamespace(swaps=True)) is None
    assert "serves STATIC" in caplog.text and "cannot be landed" in caplog.text and ej.swap_mailbox.up_sources == {}


def test_a1_with_an_up_source_the_section_carries_mb_mode_ckpt_and_the_source_is_registered_together():
    src = lambda l, e: None  # noqa: E731
    ej = _ej(up=src)
    sec = ej._swap_for(3, 2, types.SimpleNamespace(swaps=True))
    assert sec["kind"] == "shm" and sec["mb_mode"] == "ckpt" and ej.swap_mailbox.up_sources == {2: src}
    assert PEER.validate_swap(dict(sec))["mb_mode"] == "ckpt"
    # NVFP4 / GGUF: no flag, no source
    e2 = _ej(up=None, raw=False)
    sec2 = e2._swap_for(3, 2, types.SimpleNamespace(swaps=True))
    assert "mb_mode" not in sec2 and e2.swap_mailbox.up_sources == {}
    with pytest.raises(PEER.V100PeerError, match="mb_mode"):
        PEER.validate_swap(dict(sec, mb_mode="whatever"))


def test_a1_a_raw_peer_without_the_flag_refuses_its_mailbox_halves_by_name_and_never_writes_a_header():
    LP = _load("test_formhp_v100_lane_peer_1107_up3", os.path.join(HERE, "test_formhp_v100_lane_peer_1107.py"))
    P_ = LP.P

    class Mb(sc.SwapMailbox):
        """The shared mailbox, DOWN slot 0 holding (job 9, layer 0, expert 20). Header reads go through the shared class (the peer's identity
        check reads headers by design); payload writes and every header the PEER writes are recorded or refused -- the refusal below must
        leave the slot exactly as seeded and write nothing, which the byte checks after the jobs show."""

        def __init__(self):
            codec = sc.MarlinPayloadCodec({"payload": ((64,), torch.uint8)})
            super().__init__(torch.zeros(sc.SwapMailbox.bytes_needed(codec, 8, 3), dtype=torch.uint8), codec, 8, n_seats=3)
            sc.SwapMailbox.put_header(self, 2, P_.MB_DOWN, 0, 9, 0, 20)
            self.puts = []

        def put_payload(self, *a, **kw):
            raise AssertionError("payload must not be touched")

        def put_header(self, *a):
            self.puts.append(a)

    p = LP._peer(cap=4)
    p.mb, p.mb_seat, p.raw_fmt, p.mb_ckpt, p.sel = Mb(), 2, True, False, types.SimpleNamespace(format="int4")
    LP._data(p, mode="refuse")
    p.ing.ingest_checkpoint = lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not land from the checkpoint without the flag"))
    LP._post(p, P_.KIND_LAND, 9, [(0, 20, LP.T4, 2, 0)])
    LP._apply(p)
    assert LP._ack(p)[1][:8] == P_.NACK_FP and p.ing.ingested == []
    LP._post(p, P_.KIND_PREPARE, 10, [(0, 10, LP.T4, 0, 1)])
    LP._apply(p)
    assert LP._ack(p)[1][:8] == P_.NACK_FP and p.mb.puts == []                      # nothing the host could misread as a valid slot
    b = p.mb._base(2, sc.DOWN, 0)                                                   # both refused jobs left the slot exactly as seeded: header only, payload window empty
    assert tuple(p.mb.tensor[b:b + 16].view(torch.int32).tolist()) == (9, 0, 20, 1)
    assert not bool(p.mb.tensor[b + 16:b + p.mb.stride].any())


def test_a2_the_fill_hook_lives_in_swapmailbox_not_in_an_instance_patch(tmp_path, boot):
    d = _ckpt(tmp_path, "int4")
    sel = F.select_for_checkpoint(d)
    f = boot(d)
    ref = f.native_to_marlin(fc._native_block([fc.CheckpointExpertSource(d).native_expert(0, 2)], f), torch.bfloat16)
    mb = _mailbox(sc.MarlinPayloadCodec.from_block(ref))
    vh.install_up_fill(mb, 1, vh.format_up_source(sel, d))
    assert "rows" not in mb.__dict__ and "get" not in mb.__dict__ and mb.up_sources.keys() == {1} and hasattr(sc.SwapMailbox, "fill_up")
    b = mb._base(1, sc.UP, 0)
    mb.tensor[b:b + 16] = torch.tensor([5, 0, 2, 1], dtype=torch.int32).view(torch.uint8)
    codec = mb.codec
    got = mb.rows(1, sc.UP, 0, 1)[0, 64:64 + codec.nbytes]
    fields, exact = vh.format_up_source(sel, d)(0, 2)
    gf, gx = codec.unpack(got)
    for k, v in sc.block_read(ref, 0).items():     # the fields in the slot are the checkpoint-load's, byte for byte (padding gaps not compared)
        assert gf[k].reshape(-1).view(torch.uint8).tolist() == v.reshape(-1).view(torch.uint8).tolist(), k
        assert fields[k].reshape(-1).view(torch.uint8).tolist() == v.reshape(-1).view(torch.uint8).tolist(), k
    assert [str(x) for x in gx] == [str(float(x)) for x in exact]
    # a seat without a source, and an invalid slot, are untouched
    assert not bool(mb.rows(0, sc.UP, 0, 4).any())
    mb.tensor[b:b + 16] = 0
    mb.tensor[b + 64:b + 64 + 8] = 0
    mb._up_filled.clear()
    assert not bool(mb.rows(1, sc.UP, 0, 1)[0, 64:64 + 8].any())


# ============================================================================================================ merge with the integration: static seats at the PLAN
def _cards(n_ext=2):
    from flliper.srt import formhp_topology as topo

    return [types.SimpleNamespace(kernel="sm86", swaps=True, prefill=True), types.SimpleNamespace(kernel="sm86", swaps=True, prefill=True)] + \
        [types.SimpleNamespace(kernel=topo.KERNEL_SM70_NVFP4_FP16, swaps=True, prefill=True) for _ in range(n_ext)]


def test_a_host_that_cannot_land_a_raw_format_makes_the_external_seats_static_in_the_planner_not_only_at_the_join(tmp_path, boot, monkeypatch):
    """The cascade decides swap seats from swap_static_seats(cards) at the PLAN (before any handshake): a seat that becomes static only at the join would
    still be planned for (PREPARE / LAND to a peer started without a swap section = the NACK storm of 230v5k). The predicate is the same one the join asks."""
    from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg

    d = _ckpt(tmp_path, "int4")
    boot(d)
    assert vh.raw_up_blocker() is None and fc.swap_static_seats(_cards()) == ()
    assert fc.external_swap_seats(_cards()) == frozenset({2, 3})
    monkeypatch.setattr(mg, "marlin_refusal", lambda desc: "no Marlin instance for this descriptor")
    assert "no Marlin arena instance" in vh.raw_up_blocker()
    assert fc.swap_static_seats(_cards()) == (2, 3) and fc.external_swap_seats(_cards()) == frozenset()
    assert fc.swap_static_seats(_cards(0)) == ()                                  # no external card: nothing changes for the 3080 pair
    # an NVFP4 boot is never blocked (its V100 payload is the host's own form)
    _entry.set_current(None)
    assert vh.raw_up_blocker() is None and fc.swap_static_seats(_cards()) == ()


def test_the_int4g128_boot_format_is_served_by_the_receipt_route_too(tmp_path, boot):
    gen = torch.Generator().manual_seed(61)
    d = str(tmp_path / "ar")
    FT._int4_checkpoint(d, H, I, E, 2, 1, 128, True, gen)
    sel = F.select_for_checkpoint(d)
    f = boot(d)
    assert sel.format == "int4" and f.name in ("int4g128", "grouped")
    assert vh.raw_up_blocker("int4") is None and callable(vh.format_up_source(sel, d))
    ne = fc.CheckpointExpertSource(d).native_expert(0, 1)
    ref = f.native_to_marlin(fc._native_block([ne], f), torch.bfloat16)
    fields, exact = vh.format_up_source(sel, d)(0, 1)
    for k, v in sc.block_read(ref, 0).items():
        assert fields[k].reshape(-1).view(torch.uint8).tolist() == v.reshape(-1).view(torch.uint8).tolist(), k


# ============================================================================================================ A3 / A4: plan and join agree
@pytest.fixture(autouse=True)
def _clean_join_static():
    fc.reset_join_static()
    yield
    fc.reset_join_static()


def _swapping_cards():
    return _cards(2)    # seats 0, 1 = 3080s; 2, 3 = external sm70 cards, all swap-capable


def test_a3_a_raising_plan_predicate_makes_the_external_seats_static_and_says_so(monkeypatch, caplog):
    import logging

    monkeypatch.setattr(vh, "raw_up_blocker", lambda sel_format=None: (_ for _ in ()).throw(RuntimeError("descriptor unreadable")))
    with caplog.at_level(logging.WARNING):
        assert fc.swap_static_seats(_swapping_cards()) == (2, 3)
    assert "predicate raised RuntimeError" in caplog.text and "descriptor unreadable" in caplog.text
    assert fc.external_swap_seats(_swapping_cards()) == frozenset()


def test_a4_plan_and_join_agree_when_the_host_cannot_land_the_format(tmp_path, boot, monkeypatch):
    from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg

    d = _ckpt(tmp_path, "int4")
    sel = F.select_for_checkpoint(d)
    boot(d)
    monkeypatch.setattr(mg, "marlin_refusal", lambda desc: "no Marlin instance for this descriptor")
    plan_static = set(fc.swap_static_seats(_swapping_cards()))
    ej = _ej(up=vh.format_up_source(sel, d))                                       # the REAL source predicate -> None
    join_static = ej._swap_for(3, 2, types.SimpleNamespace(swaps=True)) is None
    assert plan_static >= {2, 3} and join_static                                   # both say static for the same seat


def test_a4_a_join_only_static_seat_is_reported_to_the_planner_before_the_cascade_is_wired(monkeypatch, caplog):
    """A GGUF payload layout that differs from the host codec is known only once the codec exists (the join); the join reports the seat and every later
    planner input (class table, external swap seats, link rates, the V100 reserve) leaves it out -- no NACK holds against a peer that started without swaps."""
    import logging

    cards = _swapping_cards()
    assert fc.swap_static_seats(cards) == () and fc.external_swap_seats(cards) == frozenset({2, 3})
    ej = _ej(up=None, raw=False)
    ej._format_payload = lambda: (_ for _ in ()).throw(vh.V100JoinError("GGUF payload layout of this checkpoint is 99 B, the host swap codec's slot is 98 B"))
    with caplog.at_level(logging.WARNING):
        assert ej._swap_for(3, 2, types.SimpleNamespace(swaps=True)) is None       # seat 2
    assert "STATIC for the planner" in caplog.text and fc.join_static_seats().keys() == {2}
    assert fc.swap_static_seats(cards) == (2,) and fc.external_swap_seats(cards) == frozenset({3})
    fc.note_join_static_seat(2, "same text")   # idempotent: still one seat
    assert fc.join_static_seats().keys() == {2}
    # a failing source (RuntimeError) is the same event
    fc.reset_join_static()
    ej2 = _ej(up=None)
    ej2._format_up = lambda: (_ for _ in ()).throw(RuntimeError("checkpoint unreadable"))
    assert ej2._swap_for(3, 3, types.SimpleNamespace(swaps=True)) is None and fc.join_static_seats().keys() == {3}


def test_a4_a_seat_whose_lane_could_not_be_built_is_not_static_it_swaps_through_the_mailbox():
    ej = _ej(up=lambda l, e: None, lane=None)
    sec = ej._swap_for(3, 2, types.SimpleNamespace(swaps=True))
    assert sec is not None and sec["kind"] == "shm" and "lane" not in sec and fc.join_static_seats() == {}
    assert fc.swap_static_seats(_swapping_cards()) == ()


def test_a4_the_v100_reserve_computed_before_the_handshakes_drops_the_seats_the_join_made_static(monkeypatch):
    from flliper.srt import formhp_v100_room as vr
    from flliper.srt.formhp_placement import peer_tier
    from flliper.srt.layers.moe import formhp_swap_cascade as scd

    cards = _swapping_cards()
    fc.note_join_static_seat(3, "join made it static")
    ext = fc.external_swap_seats(cards)
    assert ext == frozenset({2})
    monkeypatch.setattr(fc, "_ext_room_armed", lambda _vr: True)
    monkeypatch.setattr(scd, "_peer_tiers_obj", lambda ex: (peer_tier(2),))
    monkeypatch.setattr(vr, "on_line", lambda *a, **k: "ON")
    booked = {}
    driver = types.SimpleNamespace(add_spare_slots=lambda t, pl: booked.__setitem__(int(t), pl))
    rt = types.SimpleNamespace()
    reserve = ({2: 5, 3: 5}, {peer_tier(2): [1, 2], peer_tier(3): [3, 4]}, "note")
    fc._wire_v100_room(driver, types.SimpleNamespace(), rt, None, cards, ext, reserve=reserve)
    assert set(booked) == {int(peer_tier(2))} and rt.v100_spare_by_seat == {2: 5} and driver.room_tiers == (int(peer_tier(2)),)
