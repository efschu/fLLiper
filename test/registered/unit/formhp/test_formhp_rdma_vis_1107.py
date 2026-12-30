# SPDX-License-Identifier: Apache-2.0
"""formhp-v100-visibility-1107 FORMHP-RDMA-VIS: the receiver's visibility step of the BAR1 transfers with a V100 end -- CPU only, plain pytest.

Pinned here (the order the audit found it missing in):
  * :class:`RdmaVis`: the card's attributes (WritesOrdering / FlushWritesOptions) are read; the flush is ``cudaDeviceFlushGPUDirectRDMAWrites(0,
    ToOwner=100)`` and only when the HOST bit is set; never inside a graph capture (counted, named); the Notbremse FLLIPER_FORMHP_RDMA_VIS=0 turns
    the call off; a failing call never raises; the ON / FEATURE-EFFECT lines name the facts and the per-path counters;
  * the V100 peer, DOWN (host -> V100 staging): the headers are read BEHIND a flush; a row that fails its checksum is re-read behind a flush before it
    is a NACK and what the second look saved is counted; a header that is not the record's is looked at once more before the NACK;
  * the host, UP (V100 -> 5090 zone): the zone is flushed before its headers / checksums are read; a first mismatch is looked at again behind the
    flush (a row that became visible is landed, the lane stays ON); a mismatch that stays refuses by name and switches the lane off as before.
"""
from __future__ import annotations

import contextlib
import ctypes
import importlib.util
import os
import struct
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_v100_directlane_1107 as D  # noqa: E402
import test_formhp_v100_lane_peer_1107 as H  # noqa: E402
from flliper.srt.layers.moe import formhp_rdma_vis as rv
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.srt.layers.moe import formhp_swap_lane_profile as vl
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

MOE = os.path.dirname(os.path.abspath(rv.__file__))


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(torch.cuda, "stream", lambda s=None: contextlib.nullcontext())
    monkeypatch.setenv("FLLIPER_FORMHP_ACKFP_NOSYNC", "0")
    yield


class FakeCudart:
    """Plain Python callables standing in for the two ctypes entry points."""

    def __init__(self, attrs, flush_rc=0, on_flush=None):
        self.attrs, self.flush_rc, self.on_flush, self.flushes = dict(attrs), flush_rc, on_flush, []

        def get_attr(ref, attr, dev):
            if attr not in self.attrs:
                return 1
            ref._obj.value = self.attrs[attr]
            return 0

        def flush(target, scope):
            self.flushes.append((target, scope))
            if self.on_flush:
                self.on_flush()
            return self.flush_rc

        self.cleared = 0

        def last_error():
            self.cleared += 1
            return 0

        self.cudaDeviceGetAttribute, self.cudaDeviceFlushGPUDirectRDMAWrites, self.cudaGetLastError = get_attr, flush, last_error


V100_ATTRS = {rv.ATTR_RDMA_SUPPORTED: 1, rv.ATTR_FLUSH_OPTIONS: rv.FLUSH_HOST, rv.ATTR_WRITES_ORDERING: 0}


# ============================================================================================================ the module
def test_the_attributes_are_read_and_the_flush_is_the_documented_call():
    rt = FakeCudart(V100_ATTRS)
    v = rv.RdmaVis(0, "V100 test", cudart=rt)
    assert (v.supported, v.flush_options, v.ordering) == (1, rv.FLUSH_HOST, 0) and v.can_flush
    assert v.flush("lane-down") is True
    assert rt.flushes == [(0, 100)]  # TargetCurrentDevice, ToOwner (driver_types.h)
    assert v.n["flush"] == 1 and v.by_path["lane-down"]["flush"] == 1
    on = v.on_line()
    assert "FORMHP-RDMA-VIS ON" in on and "writes_ordering=NONE(0)" in on and "flush_options=1" in on and "FORMHP-PEER-ORDER" in on


def test_a_card_without_the_host_flush_bit_is_off_by_name_and_never_calls_it():
    rt = FakeCudart({**V100_ATTRS, rv.ATTR_FLUSH_OPTIONS: rv.FLUSH_MEMOPS})
    v = rv.RdmaVis(0, "V100 test", cudart=rt)
    assert not v.can_flush and "no HOST bit" in v.why_off and "OFF" in v.on_line()
    assert v.flush("x") is False and rt.flushes == [] and v.n["skip_off"] == 1
    v2 = rv.RdmaVis(0, "unreadable", cudart=FakeCudart({}))
    assert not v2.can_flush and "unreadable" in v2.why_off


def test_the_notbremse_turns_the_call_off_and_the_counters_still_run(monkeypatch):
    monkeypatch.setenv(rv.ENV, "0")
    rt = FakeCudart(V100_ATTRS)
    v = rv.RdmaVis(0, "V100 test", cudart=rt)
    assert not v.enabled and not v.rereads_on and "FLLIPER_FORMHP_RDMA_VIS=0" in v.on_line()
    assert v.flush("x") is False and rt.flushes == []
    v.note_reread("x", True)
    assert v.n["reread_ok"] == 1


def test_a_flush_inside_a_graph_capture_is_never_issued_and_is_counted(monkeypatch):
    rt = FakeCudart(V100_ATTRS)
    v = rv.RdmaVis(0, "V100 test", cudart=rt)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert v.flush("captured") is False and rt.flushes == [] and v.n["skip_capture"] == 1


def test_a_failing_flush_is_counted_and_never_raises():
    v = rv.RdmaVis(0, "V100 test", cudart=FakeCudart(V100_ATTRS, flush_rc=801))
    assert v.flush("x") is False and v.n["flush_fail"] == 1 and "rc=801" in v.last_error and v.n["flush"] == 0


def test_the_effect_line_names_flushes_rereads_and_paths():
    v = rv.RdmaVis(0, "V100 test", cudart=FakeCudart(V100_ATTRS))
    v.flush("lane-down")
    v.note_reread("lane-down", True)
    v.note_reread("lane-down", False)
    line = v.effect_line()
    assert "FEATURE-EFFECT FORMHP-RDMA-VIS" in line and "flush=1" in line and "reread=2" in line
    assert "clean after the flush=1" in line and "still bad=1" in line and "[lane-down:" in line and "p50" in line
    assert v.snapshot()["paths"]["lane-down"]["reread_ok"] == 1 and v.snapshot()["can_flush"] is True


# ============================================================================================================ the V100 peer, DOWN
def _peer_mod():
    spec = importlib.util.spec_from_file_location("formhp_v100_peer_vis", os.path.join(MOE, "formhp_v100_peer.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


P = _peer_mod()
NB, SLOTS = 1024, 4
STRIDE = -(-(64 + NB) // 4096) * 4096
T4 = 4
K0 = P.BAR_K0


class _Vis:
    """A recording stand-in for RdmaVis with a hook that runs at every flush (the 'late bytes become visible' event)."""

    def __init__(self, on_flush=None):
        self.paths, self.rereads, self.on_flush = [], [], on_flush
        self.n = {"reread": 0, "flush": 0}
        self.rereads_on, self.needed, self.enabled = True, True, True
        self.notes = []

    def flush(self, path=""):
        self.paths.append(path)
        self.n["flush"] += 1
        if self.on_flush:
            self.on_flush(len(self.paths))
        return True

    def note_reread(self, path, ok, ctx="", on_ok="", on_bad=""):
        self.rereads.append((path, ok))
        self.notes.append((path, ok, ctx, on_ok, on_bad))
        self.n["reread"] += 1

    def effect_line(self):
        return "FEATURE-EFFECT FORMHP-RDMA-VIS fake"

    def snapshot(self):
        return {}


def _staging(check=True):
    lane = {"slots": SLOTS, "stride": STRIDE, "payload_bytes": NB, "staging": {"kind": "bar1"}, "check": check}
    t = torch.zeros(SLOTS * STRIDE, dtype=torch.uint8)
    return P.LaneStaging(lane, "0000:14:00.0", "/tmp", torch.device("cpu"), win=types.SimpleNamespace(t=t, reply={}, kind="fake"))


PAY = torch.randint(0, 256, (NB,), dtype=torch.uint8, generator=torch.Generator().manual_seed(11))


def _write_row(st, j, job, layer, expert, hdr_valid=1):
    row = st.rows()[j]
    row[64:64 + NB] = PAY
    ck = P.payload_checksum(PAY).view(torch.uint8)
    row[16:32] = ck
    row[32:36] = torch.tensor([1], dtype=torch.int32).view(torch.uint8)
    row[0:16] = torch.tensor([job, layer, expert, hdr_valid], dtype=torch.int32).view(torch.uint8)


def _peer_with_lane(vis):
    p = P.V100Peer.__new__(P.V100Peer)
    p.lane = _staging()
    p.vis = vis
    p.swap_stream = types.SimpleNamespace(synchronize=lambda: None)
    p.stats, p.rank, p.seat = {"swap": {}}, 3, 2
    return p


def _bar(p):
    """formhp-einecode-s5a-1110: the lane as PeerSwapData reads it (``V100Peer``'s ``LaneBar``): the visibility step + the one re-look live there now."""
    return P.LaneBar(p, p.lane, types.SimpleNamespace(ack=False))


def test_the_lane_headers_are_read_behind_the_flush():
    vis = _Vis()
    p = _peer_with_lane(vis)
    _write_row(p.lane, 0, 9, 0, 20)
    bar = _bar(p)
    assert bar.index(2, 0, 9) == {(0, 20): 0} and vis.paths == ["lane-down"]
    assert bar.verify_row(0) is None and vis.paths == ["lane-down"] and vis.rereads == []  # a clean row costs no second look


def test_a_row_that_is_visible_only_after_the_flush_is_taken_and_counted():
    """The visibility case: the payload had ARRIVED (the 5090's fence read) but the first look at it was stale; the flush is the event, the second look
    is clean. The old code re-read behind a stream sync with no flush; here the re-read follows a flush and says so."""
    p = _peer_with_lane(None)
    _write_row(p.lane, 0, 9, 0, 20)
    p.lane.rows()[0, 64 + 7] ^= 0xFF  # stale byte at the first look

    def on_flush(n):
        if n == 2:  # the flush of the re-read makes the arrived byte visible (n == 1 was the one before the headers)
            _write_row(p.lane, 0, 9, 0, 20)

    p.vis = _Vis(on_flush)
    bar = _bar(p)
    bar.index(2, 0, 9)
    assert bar.verify_row(0) is None
    assert p.vis.paths == ["lane-down", "lane-down-reread"] and p.vis.rereads == [("lane-down", True)]


def test_a_row_that_stays_bad_after_the_flush_is_refused_and_counted():
    p = _peer_with_lane(_Vis())
    _write_row(p.lane, 0, 9, 0, 20)
    p.lane.rows()[0, 64 + 7] ^= 0xFF
    bar = _bar(p)
    bar.index(2, 0, 9)
    bad = bar.verify_row(0)
    assert bad and "payload words" in bad and p.vis.rereads == [("lane-down", False)] and p.stats["swap"]["lane_checksum_nacks"] == 1


def test_without_a_vis_the_old_behaviour_is_unchanged():
    p = _peer_with_lane(None)
    _write_row(p.lane, 0, 9, 0, 20)
    assert p._vis_flush("x") is False and _bar(p).verify_row(0) is None
    p.lane.rows()[0, 64 + 7] ^= 0xFF
    assert _bar(p).verify_row(0) is not None


def test_a_header_not_yet_visible_is_looked_at_once_more_before_the_nack():
    """_swap_run LAND: the row's header carries another job at the first look; the flush makes the right one visible -> the record is served."""
    # reuse the peer test harness of the lane (FakeIngest etc.) so the whole LAND path runs
    p = H._peer(cap=4)
    H._write_row(p.lane, 0, 8, 0, 20)  # stale header: another job

    def on_flush(n):
        if n == 2:  # 1 = before the first header read, 2 = before the header re-read
            H._write_row(p.lane, 0, 9, 0, 20)

    p.vis = _Vis(on_flush)
    H._post(p, H.P.KIND_LAND, 9, [(0, 20, H.T4, 2, H.K0)])
    h = H._apply(p)
    assert h.nack is None and p.ing.ingested == [(0, 20)]
    assert p.vis.paths[:2] == ["lane-down", "lane-down-hdr-reread"] and ("lane-down-hdr", True) in p.vis.rereads


def test_a_header_that_stays_wrong_is_still_a_nack_after_the_second_look():
    p = H._peer(cap=4)
    H._write_row(p.lane, 0, 8, 0, 20)
    p.vis = _Vis()
    H._post(p, H.P.KIND_LAND, 9, [(0, 20, H.T4, 2, H.K0)])
    h = H._apply(p)
    assert h.nack and "does not carry expert" in h.nack and ("lane-down-hdr", False) in p.vis.rereads


# ============================================================================================================ the host, UP
def _up_lane(tmp_path, vis):
    lane, blk, codec, win, zone = D._lane(tmp_path)
    lane.vis = vis
    return D, lane, blk, zone


def test_the_zone_is_flushed_before_it_is_read_on_landing_and_on_check_zone(tmp_path):
    vis = _Vis()
    D, lane, blk, zone = _up_lane(tmp_path, vis)
    D._push(lane, blk, 5, [(0, 0, 7, 1)])
    lane.check_zone(2, 5, [0], 0, [7])
    assert vis.paths == ["lane-up-check"]
    lane.land_runs(2, 5, [([0], 0, [7], D._block(4, seed=7), [0])])
    assert vis.paths == ["lane-up-check", "lane-up-land"] and vis.rereads == []  # a clean row costs no second look


def test_a_row_visible_only_after_the_flush_is_landed_and_the_lane_stays_on(tmp_path):
    D, lane, blk, zone = _up_lane(tmp_path, None)
    D._push(lane, blk, 5, [(0, 0, 7, 1)])
    good = zone[200].item()
    zone[200] ^= 0x5A  # the byte that had arrived but was not yet visible at the first look

    def on_flush(n):
        if n == 2:  # 1 = lane-up-land, 2 = the re-read
            zone[200] = good

    lane.vis = _Vis(on_flush)
    n = lane.land_runs(2, 5, [([0], 0, [7], D._block(4, seed=3), [0])])
    assert n == lane.stride and not lane.disabled and lane.fx["refused_checksum"] == 0
    assert lane.vis.paths == ["lane-up-land", "lane-up-reread"] and lane.vis.rereads == [("lane-up", True)]


def test_a_row_that_stays_bad_after_the_flush_refuses_by_name_and_switches_the_lane_off(tmp_path):
    D, lane, blk, zone = _up_lane(tmp_path, _Vis())
    D._push(lane, blk, 5, [(0, 0, 7, 1)])
    zone[200] ^= 0x5A
    with pytest.raises(sc.LaneRefusedError, match="CHECKSUM MISMATCH"):
        lane.land_runs(2, 5, [([0], 0, [7], D._block(4, seed=3), [0])])
    assert lane.disabled and lane.fx["refused_checksum"] == 1 and lane.vis.rereads == [("lane-up", False)]


def test_a_torn_header_is_looked_at_again_behind_the_flush_and_then_refuses(tmp_path):
    D, lane, blk, zone = _up_lane(tmp_path, _Vis())
    D._push(lane, blk, 5, [(0, 0, 7, 1)])
    with pytest.raises(sc.LaneRefusedError, match="UP zone of seat"):
        lane.check_zone(2, 6, [0], 0, [7])  # another job's header
    assert "lane-up-hdr-reread" in lane.vis.paths and ("lane-up-hdr", False) in lane.vis.rereads


def test_a_cpu_zone_builds_no_vis(tmp_path):
    lane, _blk, _c, _w, _z = D._lane(tmp_path)
    assert lane.vis is None and lane._vis_flush("x") is False


# ============================================================================================================ the V100 peer, eager prefill round
def _eager_peer(vis, hdr_seq=0):
    D_, hid, topk, rows = 1, 8, 2, 4
    # einecode S2: the peer's geometry IS the reference layout class (formhp_exchange.FormhpExchangeGeometry via P.Geometry) -- its flag/slot offsets are what the
    # round reads, so the test builds the real object (no hand-written layout numbers)
    g = P.Geometry(host_rank=9, peers=(0,), hidden_size=hid, top_k=topk, dtype_bytes=2, max_decode_rows=rows, prefill_sub_chunk_rows=rows, buffer_depth=D_,
                   layers_per_round=1, window_bytes=4096, max_uses_per_window=64, prefill_partial_bytes=4, decode_partial_bytes=4, partial_slot_bytes=4)
    buf = bytearray(4096)
    t = torch.frombuffer(buf, dtype=torch.uint8)
    peer_flag, req_chunk = g.peer_flag_bytes, g.req_chunk_bytes
    assert (peer_flag, req_chunk) == (16, 16 + rows * hid * 2 + rows * topk * 8)
    struct.pack_into("<I", buf, 0, 1)  # the request flag: use 1
    struct.pack_into("<4I", buf, peer_flag, hdr_seq, 0, 1, 1)  # header (seq, chunk 0, n 1, rows 1)
    p = P.V100Peer.__new__(P.V100Peer)
    p.g, p.cb, p.rank, p.seat, p.prefill, p.dev = g, 0, 0, 0, True, torch.device("cpu")
    p.pf_compact = False
    p.v = {"deadline_s": 1.0}
    p.win = types.SimpleNamespace(t=t, read_u32=lambda off: struct.unpack_from("<I", buf, off)[0], read=lambda off, n: bytes(buf[off:off + n]))
    p.host = types.SimpleNamespace(t=torch.zeros(1024, dtype=torch.uint8))
    p.stream = types.SimpleNamespace(synchronize=lambda: None)
    p._stop_reason = lambda: None
    p._partial = lambda layer, h, ids, w, pf: torch.zeros((h.shape[0], hid), dtype=torch.float32)
    p.vis = vis
    return p, buf, peer_flag


def test_the_eager_request_is_flushed_before_its_header_and_payload_are_read():
    vis = _Vis()
    p, _buf, _pf = _eager_peer(vis)
    p._eager_round(0)
    assert vis.paths == ["eager-request"] and vis.rereads == []  # a right header costs no second look


def test_an_eager_header_visible_only_after_the_flush_is_served_not_a_dead_peer():
    p, buf, pf = _eager_peer(None, hdr_seq=7)  # a stale header at the first look

    def on_flush(n):
        if n == 2:
            struct.pack_into("<I", buf, pf, 0)

    p.vis = _Vis(on_flush)
    p._eager_round(0)
    assert p.vis.paths == ["eager-request", "eager-request-hdr-reread"] and p.vis.rereads == [("eager-request-hdr", True)]


def test_an_eager_header_that_stays_wrong_still_kills_the_peer_by_name():
    p, _buf, _pf = _eager_peer(_Vis(), hdr_seq=7)
    with pytest.raises(P.V100PeerError, match="request header"):
        p._eager_round(0)
    assert p.vis.rereads == [("eager-request-hdr", False)]


# ============================================================================================================ review 07.11. (review): A1 A2 A3 B1 B2
def test_a1_a_failed_attribute_or_flush_call_clears_the_latched_cuda_error():
    rt = FakeCudart({rv.ATTR_RDMA_SUPPORTED: 1, rv.ATTR_FLUSH_OPTIONS: rv.FLUSH_HOST}, flush_rc=801)  # the ordering attribute is unknown -> rc 1
    v = rv.RdmaVis(0, "V100 test", cudart=rt)
    assert v.ordering is None and rt.cleared == 1  # the failed cudaDeviceGetAttribute: cudaGetLastError read it
    assert v.flush("x") is False and rt.cleared == 2 and v.n["flush_fail"] == 1  # and the failed flush
    ok = FakeCudart(V100_ATTRS)
    rv.RdmaVis(0, "ok", cudart=ok).flush("x")
    assert ok.cleared == 0  # a clean call touches nothing


def test_a2_the_effect_line_carries_p50_and_max_per_path_over_the_last_1024_flushes():
    v = rv.RdmaVis(0, "V100 test", cudart=FakeCudart(V100_ATTRS))
    for _ in range(1100):
        v.flush("lane-down")
    v.flush("eager-request")
    assert len(v.ns_by_path["lane-down"]) == 1024 and len(v.ns_by_path["eager-request"]) == 1
    line = v.effect_line()
    assert "[lane-down: flush=1100 (p50 " in line and "[eager-request: flush=1 (p50 " in line and "/max " in line


def test_a3_the_effect_line_comes_with_the_first_flush_and_every_reread_and_the_evidence_line_names_the_verdict():
    out = []
    v = rv.RdmaVis(0, "V100 test", cudart=FakeCudart(V100_ATTRS), log=out.append)
    v.flush("lane-down")
    assert len(out) == 1 and out[0].startswith("FEATURE-EFFECT FORMHP-RDMA-VIS")
    v.flush("lane-down")
    assert len(out) == 1  # not per flush
    v.note_reread("lane-up", True, ctx="seat 2 job 5")
    assert out[-2] == "FORMHP-RDMA-VIS REREAD seat 2 job 5/lane-up: clean after flush -> lane stays ON" and out[-1].startswith("FEATURE-EFFECT")
    v.note_reread("lane-up", False, ctx="seat 2 job 6")
    assert out[-2] == "FORMHP-RDMA-VIS REREAD seat 2 job 6/lane-up: still bad -> FALLBACK"


def test_a3_a_failed_reread_is_logged_before_the_refusal_is_raised(tmp_path, caplog):
    import logging

    d, lane, blk, zone = _up_lane(tmp_path, None)
    D._push(lane, blk, 5, [(0, 0, 7, 1)])
    zone[200] ^= 0x5A
    seen = []
    lane.vis = rv.RdmaVis(0, "5090 test", cudart=FakeCudart({**V100_ATTRS, rv.ATTR_WRITES_ORDERING: 0}), log=lambda m: seen.append(m))
    with caplog.at_level(logging.INFO), pytest.raises(sc.LaneRefusedError):
        lane.land_runs(2, 5, [([0], 0, [7], D._block(4, seed=3), [0])])
    assert any("REREAD seat 2 job 5/lane-up: still bad -> FALLBACK" in m for m in seen)
    assert any("FEATURE-EFFECT FORMHP-RDMA-VIS" in r.getMessage() for r in caplog.records)  # and at the fall-back event


def test_a3_a_clean_second_look_keeps_the_lane_and_up_checked_counts_each_row_once(tmp_path):
    d, lane, blk, zone = _up_lane(tmp_path, None)
    D._push(lane, blk, 5, [(0, 0, 7, 1)])
    good = zone[200].item()
    zone[200] ^= 0x5A
    seen = []
    calls = []

    def on_flush():
        calls.append(1)
        if len(calls) == 2:  # 1 = lane-up-land (before the first look), 2 = the re-look
            zone[200] = good

    v = rv.RdmaVis(0, "5090 test", cudart=FakeCudart({**V100_ATTRS, rv.ATTR_WRITES_ORDERING: 0}, on_flush=on_flush), log=seen.append)
    lane.vis = v
    lane.land_runs(2, 5, [([0], 0, [7], D._block(4, seed=3), [0])])
    assert not lane.disabled and lane.check["up_checked"] == 1
    assert any("clean after flush -> lane stays ON" in m for m in seen)


def test_b1_an_owner_card_does_not_flush_and_a_late_row_reads_as_arrived_late():
    out = []
    rt = FakeCudart({**V100_ATTRS, rv.ATTR_WRITES_ORDERING: 100})
    v = rv.RdmaVis(0, "5090 test", cudart=rt, log=out.append)
    assert v.can_flush and not v.needed and "NOT NEEDED" in v.on_line()
    assert v.flush("lane-up-land") is False and rt.flushes == [] and v.n["skip_owner"] == 1
    v.note_reread("lane-up", True, ctx="seat 2 job 5")
    assert "arrived late" in out[0] and "clean after flush" not in out[0]
    assert "owner=1" in v.effect_line() and "arrived late" in v.effect_line()
    unknown = rv.RdmaVis(0, "unknown", cudart=FakeCudart({rv.ATTR_RDMA_SUPPORTED: 1, rv.ATTR_FLUSH_OPTIONS: rv.FLUSH_HOST}))
    assert unknown.needed and unknown.flush("x") is True  # unknown ordering: the call is the safe side


def test_b2_the_notbremse_gives_the_old_behaviour_no_flush_and_none_of_the_added_rereads(tmp_path, monkeypatch):
    monkeypatch.setenv(rv.ENV, "0")
    # host UP: a bad row is refused at the first look, no second look
    d, lane, blk, zone = _up_lane(tmp_path, None)
    D._push(lane, blk, 5, [(0, 0, 7, 1)])
    zone[200] ^= 0x5A
    rt = FakeCudart(V100_ATTRS)
    lane.vis = rv.RdmaVis(0, "5090 test", cudart=rt)
    with pytest.raises(sc.LaneRefusedError, match="CHECKSUM MISMATCH"):
        lane.land_runs(2, 5, [([0], 0, [7], D._block(4, seed=3), [0])])
    assert rt.flushes == [] and lane.vis.n["reread"] == 0
    # the V100 peer: a wrong header is a straight NACK
    p, buf, pf = _eager_peer(rv.RdmaVis(0, "V100 test", cudart=FakeCudart(V100_ATTRS)), hdr_seq=7)
    with pytest.raises(P.V100PeerError, match="request header"):
        p._eager_round(0)
    assert p.vis.n["reread"] == 0 and p.vis.n["flush"] == 0
