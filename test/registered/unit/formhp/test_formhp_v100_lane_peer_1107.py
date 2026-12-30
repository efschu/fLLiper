# SPDX-License-Identifier: Apache-2.0
"""formhp-v100-lane-1107 (F10), the PEER side of the V100 direct lane (CPU, mocks): the 5090 writes a V100's DOWN halves into a staging in the
V100's own VRAM over BAR1 (no host-RAM postbox), the V100 pushes its UP halves into a zone in the 5090's VRAM.

* handshake: ``swap.kind`` 'shm' (mailbox, optional lane) | 'lane' (lane only); the S7 mailbox-only force is gone; every refusal named.
* checksum: the peer's own ``payload_checksum`` == ``formhp_swap_cascade.payload_checksum_row`` (the same function); the row layout constants agree.
* cells (formhp-einecode-s5a-1110: the V100 runs the 3080's PeerSwapData): k in [BAR_K0, DIRECT_K0) = lane row; k >= DIRECT_K0 NACK; a PAIR cell (the named slot is an
  expert's home) lands in a FREE row; no mailbox -> k < BAR_K0 NACK; no lane -> a lane cell NACK.
* LAND: header (job, layer, expert, valid) and checksum are checked on the V100 (the host fences its own writes; the checksum is the extra belt), a mismatch is re-read
  once and then a NACK (all or nothing); the ingest gets the staging row's payload itself (no copy). PREPARE: payload -> checksum -> flag -> 4-byte fence READ ->
  header LAST. COMMIT without LAND: found by header in the staging.
* §3b: FEATURE-EFFECT line + stats counters.
"""
from __future__ import annotations

import contextlib
import importlib.util
import logging
import os
import struct
import sys
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.srt.layers.moe import formhp_swap_direct as sd

MOE = os.path.dirname(os.path.abspath(sc.__file__))


def _peer_mod():
    spec = importlib.util.spec_from_file_location("formhp_v100_peer_lane", os.path.join(MOE, "formhp_v100_peer.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


P = _peer_mod()
NB, SLOTS = 1024, 4
STRIDE = -(-(64 + NB) // 4096) * 4096
T4 = 4
L_, E_ = 2, 512


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(torch.cuda, "stream", lambda s=None: contextlib.nullcontext())
    monkeypatch.setenv("FLLIPER_FORMHP_ACKFP_NOSYNC", "0")
    yield


# ============================================================================================================ handshake section
def _lane(**kw):
    d = {"slots": SLOTS, "stride": STRIDE, "payload_bytes": NB, "staging": {"kind": "bar1"},
         "up": {"kind": "bar1", "bdf": "0000:01:00.0", "bar1_offset": 0x1000000, "size": SLOTS * STRIDE}, "check": True}
    d.update(kw)
    return d


def _sw_shm(**kw):
    mb_stride = -(-(64 + NB) // 4096) * 4096
    d = {"kind": "shm", "path": "m", "size": 4 * 2 * 4 * mb_stride, "n_seats": 4, "seat": 3, "slots": 4, "stride": mb_stride,
         "payload_bytes": NB, "spare_per_layer": 2}
    d.update(kw)
    return d


def _sw_lane(**kw):
    d = {"kind": "lane", "seat": 3, "payload_bytes": NB, "spare_per_layer": 2, "lane": _lane()}
    d.update(kw)
    return d


def test_the_mailbox_form_is_accepted_unchanged_and_with_a_lane():
    sw = _sw_shm()
    assert P.validate_swap(sw) == sw
    both = _sw_shm(lane=_lane())
    assert P.validate_swap(both) == both


def test_a_lane_only_swap_section_has_no_mailbox_and_is_accepted():
    sw = _sw_lane()
    assert P.validate_swap(sw) == sw
    assert P.validate_swap(_sw_lane(lane=_lane(up={"kind": "shm", "path": "up.win", "size": SLOTS * STRIDE}, staging={"kind": "shm", "path": "s"})))


@pytest.mark.parametrize("case,why", [
    (dict(_sw_lane(), kind="bar1"), "swap.kind"),
    (dict(_sw_shm(), kind="bar1"), "swap.kind"),
    ({k: v for k, v in _sw_lane().items() if k != "lane"}, "without a swap.lane"),
    (_sw_lane(lane=_lane(stride=STRIDE + 64)), "swap.lane.stride"),
    (_sw_lane(lane=_lane(slots=0)), "slots"),
    (_sw_lane(lane=_lane(payload_bytes=NB + 4)), "payload"),
    (_sw_lane(lane=_lane(staging={"kind": "shm"})), "staging"),
    (_sw_lane(lane=_lane(up={"kind": "bar1", "bdf": "x", "bar1_offset": 5, "size": SLOTS * STRIDE})), "page aligned"),
    (_sw_lane(lane=_lane(up={"kind": "bar1", "bdf": "x", "bar1_offset": 4096, "size": STRIDE})), "swap.lane.up.size"),
    (_sw_lane(lane=_lane(up={"kind": "dma"})), "swap.lane.up.kind"),
    (_sw_lane(lane=_lane(check=1)), "swap.lane.check"),
    (_sw_lane(spare_per_layer=-1), "spare"),
    (_sw_shm(seat=4), "seat"),
    (_sw_shm(size=1), "swap.size"),
])
def test_every_swap_refusal_is_named(case, why):
    with pytest.raises(P.V100PeerError) as cm:
        P.validate_swap(case)
    assert why in str(cm.value)


# ============================================================================================================ checksum + layout
def test_the_peers_checksum_is_the_cascades_word_for_word_and_the_row_layout_agrees():
    assert P.LANE_HDR is sc._HDR_BYTES and P.LANE_CK_OFF is sc._CK_OFF and P.LANE_CK_FLAG is sc._CK_FLAG   # einecode S2: imported, one definition
    assert P.BAR_K0 is sc.BAR_K0 and P.DIRECT_K0 is sd.DIRECT_K0
    assert P.payload_checksum is sc.payload_checksum_words
    g = torch.Generator().manual_seed(7)
    for nb in (NB, 4096):
        row = torch.randint(0, 256, (64 + nb + 64,), dtype=torch.uint8, generator=g)
        assert torch.equal(P.payload_checksum(row[64:64 + nb]), sc.payload_checksum_row(row, nb))
    a = torch.randint(0, 256, (NB,), dtype=torch.uint8, generator=g)
    b = a.clone()
    b[17] ^= 1
    assert not torch.equal(P.payload_checksum(a), P.payload_checksum(b))


# ============================================================================================================ lane staging (a CPU tensor as the window)
def _staging(check=True):
    t = torch.zeros(SLOTS * STRIDE + 4096, dtype=torch.uint8)
    win = types.SimpleNamespace(t=t, kind="shm", reply={"kind": "shm", "path": "s", "size": t.numel()})
    return P.LaneStaging(_lane(check=check), "0000:14:00.0", "/tmp", torch.device("cpu"), win=win)


def _write_row(st, j, job, L, e, *, flag=1, payload=None, corrupt=False):
    rows = st.rows()
    pay = payload if payload is not None else torch.randint(0, 256, (NB,), dtype=torch.uint8, generator=torch.Generator().manual_seed(100 + j))
    rows[j, 64:64 + NB] = pay
    ck = sc.payload_checksum_row(rows[j], NB)
    rows[j, 16:32] = ck.view(torch.uint8)
    rows[j, 32:36] = torch.tensor([flag], dtype=torch.int32).view(torch.uint8)
    rows[j, :16] = torch.tensor([job, L, e, 1], dtype=torch.int32).view(torch.uint8)
    if corrupt:
        rows[j, 64 + 5] ^= 0xFF
    return pay


def test_staging_headers_find_and_verify():
    st = _staging()
    pay = _write_row(st, 2, 7, 1, 33)
    h = st.headers()
    assert h.shape == (SLOTS, 16) and st.verify(2, h) is None and torch.equal(st.rows()[2, 64:64 + NB], pay)
    bar = P.LaneBar(types.SimpleNamespace(vis=None, stats={"swap": {}}, swap_stream=types.SimpleNamespace(synchronize=lambda: None)), st, types.SimpleNamespace(ack=False))
    assert bar.index(2, 0, 7) == {(1, 33): 2} and bar.index(2, 0, 8) == {}     # the lane as PeerSwapData reads it: (layer, expert) -> row, by job
    _write_row(st, 3, 7, 1, 34, corrupt=True)
    assert "payload words" in st.verify(3, st.headers())
    _write_row(st, 1, 7, 1, 35, flag=0)
    assert "no checksum" in st.verify(1, st.headers())
    assert _staging(check=False).verify(1, _staging(check=False).headers()) is None
    assert st.reply["slots"] == SLOTS and st.reply["stride"] == STRIDE and st.reply["kind"] == "shm"


# ============================================================================================================ peer fakes
class IngErr(RuntimeError):
    pass


class FakeIngest:
    dev = torch.device("cpu")

    def __init__(self, cap, loc, fail_after=None):
        self.cap, self.loc, self.ingested, self.released, self.bufs = dict(cap), dict(loc), [], [], {}
        self.fail_after = fail_after

    def capacity(self, L):
        return self.cap[L]

    def holds(self, L):
        return [e for (l, e) in self.loc if l == L]

    def free_slots(self, L):
        used = {s for (l, _e), s in self.loc.items() if l == L}
        return [s for s in range(self.cap[L]) if s not in used]

    def local_of(self, L, e):
        return self.loc.get((L, e))

    def ingest_payload(self, L, e, buf, stream=None, slot=None):  # formhp-v100-formats-1107: the peer calls the format-blind names
        return self.ingest_marlin_payload(L, e, buf, stream, slot)

    def export_payload(self, L, e, out=None):
        self.export_marlin(L, e)
        return PAY_UP

    def ingest_checkpoint(self, L, e, stream=None, slot=None):
        return self.ingest_marlin_payload(L, e, torch.zeros(1, dtype=torch.uint8), stream, slot)

    def ingest_marlin_payload(self, L, e, buf, stream=None, slot=None):
        if self.fail_after is not None and len(self.ingested) >= self.fail_after:
            raise IngErr(f"layer {L} expert {e}: scale check failed -- not landed")
        fr = self.free_slots(L)
        if not fr:
            raise IngErr(f"layer {L}: no free local slot")
        row = fr[0] if slot is None else slot
        assert row in fr, f"the arena hook named row {row}, free rows are {fr}"
        self.loc[(L, e)] = row
        self.ingested.append((L, e))
        self.bufs[(L, e)] = buf
        return row

    def release(self, L, e, stream=None):
        self.loc.pop((L, e))
        self.released.append((L, e))

    def export_marlin(self, L, e):
        if (L, e) not in self.loc:
            raise IngErr(f"layer {L} expert {e}: not held")
        return {}, None


class Win:
    def __init__(self, n=1 << 16):
        self.b = bytearray(n)

    def read_u32(self, off):
        return struct.unpack_from("<I", self.b, off)[0]

    def read(self, off, n):
        return bytes(self.b[off:off + n])


CTL = {"inbox_flag": 0, "inbox_header": 64, "inbox_cells": 96, "max_cells": 64, "ack_flag": 4096, "ack_fp": 8192}


def _up():
    t = torch.zeros(SLOTS * STRIDE, dtype=torch.uint8)
    return P.LaneUp(_lane(), "/tmp", torch.device("cpu"), region=types.SimpleNamespace(t=t, desc="fake up")), t


def _peer(cap=3, loc=None, lane=True, mailbox=False, fail_after=None, check=True):
    p = P.V100Peer.__new__(P.V100Peer)
    p.tier, p.rank, p.seat, p.pf_tiers, p.cb, p.n_applied = T4, 3, 2, (), 0, 0
    p.ctl = CTL
    p.g = types.SimpleNamespace(layers_per_round=L_)
    p.v = {"swap": {"spare_per_layer": 1}}
    p.win = Win()
    p.host = types.SimpleNamespace(t=torch.zeros(1 << 14, dtype=torch.uint8))
    p.dev = torch.device("cpu")
    p.stream = p.swap_stream = types.SimpleNamespace(synchronize=lambda: None)
    p.ing = FakeIngest({0: cap, 1: cap}, loc if loc is not None else {(0, 10): 0, (0, 11): 1}, fail_after)
    p.vis = None
    p.mb_seat = 2
    p.mb = _mailbox() if mailbox else sc.SwapMailbox(torch.zeros(0, dtype=torch.uint8), _codec(), 0, n_seats=1)
    p.lane = _staging(check) if lane else None
    p.lane_up, p.up_t = (_up() if lane else (None, None))
    if p.lane_up is not None:
        p.up_t = p.lane_up.t
    p.G = types.SimpleNamespace(V100IngestError=IngErr, marlin_to_payload=lambda f, x, out=None: PAY_UP)
    p.swap_buf = p.swap_buf_up = torch.zeros(NB, dtype=torch.uint8)
    p.lib = types.SimpleNamespace(experts={0: [10, 11], 1: []})
    p.tier_of = np.zeros((L_, E_), np.uint8)
    p.slot_of = np.full((L_, E_), -1, np.int16)
    p.cpu_row = np.full((L_, E_), -1, np.int32)
    for (l, e), s in p.ing.loc.items():
        p.tier_of[l, e], p.slot_of[l, e] = T4, s
    p.stats = {"records": 0, "swap": {"landed": 0, "prepared": 0, "released": 0, "committed_in": 0, "land_ms": 0.0, "prepare_ms": 0.0,
                                      "nacks": 0, "reused": 0, "orphans": 0, "lane_landed": 0, "lane_prepared": 0, "lane_bytes_down": 0,
                                      "lane_bytes_up": 0, "lane_land_ms": 0.0, "lane_prepare_ms": 0.0, "lane_checksum_nacks": 0}}
    p._inflight = None
    p.data = None
    p._landed_by = {}
    p._settle_lk = threading.Lock()
    p._sync_g2l = lambda layers: None
    p.raw_fmt = p.mb_ckpt = False
    p.sel = types.SimpleNamespace(format="nvfp4")
    return _data(p)


def _codec():
    return sc.MarlinPayloadCodec({"payload": ((NB,), torch.uint8)})


def _mailbox(slots=8):
    c = _codec()
    return sc.SwapMailbox(torch.zeros(sc.SwapMailbox.bytes_needed(c, slots, 3), dtype=torch.uint8), c, slots, n_seats=3)


def _data(p, mode="payload"):
    """The V100 peer's data plane exactly as ``V100Peer.__init__`` builds it: PeerSwapData over the arena hook, the lane as ``mailbox.bar``."""
    import flliper.srt.layers.moe.formhp_arena_1cat as AR

    p.tier_map = types.SimpleNamespace(tier_of=torch.from_numpy(p.tier_of), slot_of=torch.from_numpy(p.slot_of))
    if p.lane is not None:
        p.mb.bar = P.LaneBar(p, p.lane, p.lane_up)
    p.arena_io = AR.OneCatArenaIO(p.ing, mb_mode=mode, fmt="nvfp4" if mode == "payload" else "int4", buf_down=p.swap_buf, buf_up=p.swap_buf_up, errors=(IngErr,))
    if p.data is not None:
        p.data.close()
    p.data = P.PeerSwapData(p.mb, types.SimpleNamespace(blocks={}), p.tier, p.mb_seat, p.tier_map, arena_io=p.arena_io, on_done=p._ack_at_completion)
    return p


PAY_UP = torch.randint(0, 256, (NB,), dtype=torch.uint8, generator=torch.Generator().manual_seed(5))


def _apply(p):
    """One record: the boundary applies it (the job goes to the swap thread), the job finishes, the next boundary closes it (the ack). -> the job's handle or None."""
    p._apply_control()
    inf = p._inflight
    if inf is not None:
        assert inf[2].done.wait(30)
    h = inf[2] if inf is not None else None
    p._apply_control()
    return h


def _post(p, kind, job, cells, fp=None):
    seq = (p.cb + p.n_applied + 1) % P.SEQ_MODULUS
    if fp is None:
        t, sl, r = p.tier_of.copy(), p.slot_of.copy(), p.cpu_row.copy()
        if kind == P.KIND_COMMIT:
            for l, e, tt, ss, rr in cells:
                t[l, e], sl[l, e], r[l, e] = tt, ss, rr
        fp = P.tier_map_digest_np(t, sl, r)
    struct.pack_into("<I", p.win.b, CTL["inbox_flag"], seq)
    struct.pack_into("<4I", p.win.b, CTL["inbox_header"], seq, len(cells), kind, job)
    p.win.b[CTL["inbox_header"] + 16:CTL["inbox_header"] + 24] = fp
    arr = np.asarray(cells, "<i4").reshape(-1, 5)
    p.win.b[CTL["inbox_cells"]:CTL["inbox_cells"] + arr.nbytes] = arr.tobytes()
    return seq


def _ack(p):
    flag = struct.unpack_from("<I", bytes(p.host.t[CTL["ack_flag"]:CTL["ack_flag"] + 4].numpy()))[0]
    return flag, bytes(p.host.t[CTL["ack_fp"]:CTL["ack_fp"] + 16].numpy())


K0 = P.BAR_K0


# ============================================================================================================ cells
def test_lane_cells_are_accepted_and_a_pair_cell_lands_in_a_free_row():
    p = _peer(cap=4)
    _write_row(p.lane, 1, 5, 0, 20)
    # slot 0 of layer 0 is held by expert 10 (a PAIR job: its home is still taken): the cell is accepted, the expert lands in a FREE row, the home is taken over at the COMMIT
    h = _apply(p)
    _post(p, P.KIND_LAND, 5, [(0, 20, T4, 0, K0 + 1)])
    h = _apply(p)
    assert h.nack is None and p.ing.ingested == [(0, 20)] and p.ing.local_of(0, 20) == 2 and p.data.stats["land_slot_occupied"] == 1


def test_k_at_or_above_direct_is_refused_with_a_name_and_a_lane_out_of_range_too():
    p = _peer()
    _post(p, P.KIND_LAND, 5, [(0, 20, T4, 2, P.DIRECT_K0 + 1)])
    h = _apply(p)
    assert h.nack and "direct" in h.nack and _ack(p)[1][:8] == P.NACK_FP and p.ing.ingested == []
    p = _peer()
    _post(p, P.KIND_LAND, 5, [(0, 20, T4, 2, K0 + SLOTS)])      # a lane row beyond the staging: no header there carries the expert
    h = _apply(p)
    assert h.nack and "does not carry expert" in h.nack and _ack(p)[1][:8] == P.NACK_FP and p.ing.ingested == []


def test_without_a_lane_or_without_a_mailbox_the_cell_is_refused_by_name():
    p = _peer(lane=False, mailbox=True)
    _post(p, P.KIND_LAND, 5, [(0, 20, T4, 2, K0)])
    _apply(p)
    flag, word = _ack(p)
    assert word[:8] == P.NACK_FP and p.ing.ingested == []                  # a lane cell on a seat without a lane: refused at the boundary, named
    p = _peer(lane=True)    # lane only: the mailbox has no slots
    _post(p, P.KIND_LAND, 5, [(0, 20, T4, 2, 0)])
    _apply(p)
    assert _ack(p)[1][:8] == P.NACK_FP and p.ing.ingested == []


def test_a_mailbox_cell_of_a_pair_job_is_not_refused_for_its_occupied_home():
    """review A1: the pair LAND over the MAILBOX (CPU-tier halves, lane overflow, the lane fallback) names the home of the expert that leaves in the
    same job; refused, every such cell would be a NACK (a NACK storm). The card lands in a FREE row: counted, not refused."""
    p = _peer(mailbox=True)
    pay = torch.randint(0, 256, (_codec().nbytes,), dtype=torch.uint8, generator=torch.Generator().manual_seed(9))
    p.mb.put_payload(2, sc.DOWN, 0, 5, 0, 20, pay)
    _post(p, P.KIND_LAND, 5, [(0, 20, T4, 0, 0)])  # slot 0 held by expert 10
    h = _apply(p)
    assert h.nack is None and p.ing.ingested == [(0, 20)] and p.ing.local_of(0, 20) == 2 and p.data.stats["land_slot_occupied"] == 1


# ============================================================================================================ LAND
def test_a_lane_land_ingests_the_staging_row_where_it_lies():
    p = _peer(cap=4)
    pays = {20: _write_row(p.lane, 1, 9, 0, 20), 21: _write_row(p.lane, 3, 9, 0, 21)}
    _post(p, P.KIND_LAND, 9, [(0, 20, T4, 2, K0 + 1), (0, 21, T4, 3, K0 + 3)])
    _apply(p)
    assert p.ing.ingested == [(0, 20), (0, 21)] and p.ing.local_of(0, 20) == 2 and p.ing.local_of(0, 21) == 3      # the rows the HOST named
    nb = _codec().nbytes       # the ingest window is the codec's payload unit: payload bytes + the aligned exact-scale slot (formhp_swap_codec)
    assert nb >= NB
    for e, j in ((20, 1), (21, 3)):
        buf = p.ing.bufs[(0, e)]
        assert buf.data_ptr() == p.lane.rows()[j, 64:64 + nb].data_ptr() and buf.numel() == nb   # no copy, the row itself
        assert torch.equal(buf[:NB], pays[e]) and torch.equal(buf[NB:], torch.zeros(nb - NB, dtype=torch.uint8))
    sw = p.stats["swap"]
    assert sw["lane_landed"] == 2 and sw["lane_bytes_down"] == 2 * NB and sw["lane_checksum_nacks"] == 0 and sw["nacks"] == 0
    assert sw["landed"] == 2 and p._landed_by == {(0, 20): 9, (0, 21): 9}


def test_a_corrupt_row_is_a_nack_all_or_nothing_and_counted(caplog):
    p = _peer(cap=4)
    _write_row(p.lane, 0, 9, 0, 20)
    _write_row(p.lane, 1, 9, 0, 21, corrupt=True)
    fp0 = P.tier_map_digest_np(p.tier_of, p.slot_of, p.cpu_row)
    _post(p, P.KIND_LAND, 9, [(0, 20, T4, 2, K0), (0, 21, T4, 3, K0 + 1)])
    _apply(p)
    flag, word = _ack(p)
    assert word[:8] == P.NACK_FP and struct.unpack("<4H", word[8:16])[:2] == (0, 21)
    assert p.ing.released == [(0, 20)] and p.ing.local_of(0, 20) is None  # all or nothing
    assert p.stats["swap"]["lane_checksum_nacks"] == 1 and P.tier_map_digest_np(p.tier_of, p.slot_of, p.cpu_row) == fp0


def test_a_late_landing_row_is_taken_after_the_one_reread():
    p = _peer(cap=4)
    pay = _write_row(p.lane, 0, 9, 0, 20)
    p.lane.rows()[0, 64 + 3] ^= 0xFF  # not landed yet
    calls = []

    def sync():
        calls.append(1)
        p.lane.rows()[0, 64:64 + NB] = pay  # the posted write lands while the peer waits

    p.swap_stream = types.SimpleNamespace(synchronize=sync)
    _post(p, P.KIND_LAND, 9, [(0, 20, T4, 2, K0)])
    h = _apply(p)
    assert h.nack is None and p.ing.ingested == [(0, 20)] and calls


def test_an_unmarked_row_is_refused_when_the_host_promised_a_checksum_and_taken_when_not():
    p = _peer(cap=4, check=True)
    _write_row(p.lane, 0, 9, 0, 20, flag=0)
    _post(p, P.KIND_LAND, 9, [(0, 20, T4, 2, K0)])
    h = _apply(p)
    assert h.nack and "no checksum" in h.nack
    p = _peer(cap=4, check=False)
    _write_row(p.lane, 0, 9, 0, 20, flag=0)
    _post(p, P.KIND_LAND, 9, [(0, 20, T4, 2, K0)])
    h = _apply(p)
    assert h.nack is None and p.ing.ingested == [(0, 20)]


def test_a_header_that_is_not_this_jobs_is_a_nack_not_a_dead_peer():
    """review A6: the old form raised V100PeerError (the peer died); a row the record does not name refuses the record, the peer serves on."""
    p = _peer(cap=4)
    _write_row(p.lane, 0, 8, 0, 20)  # another job
    _post(p, P.KIND_LAND, 9, [(0, 20, T4, 2, K0)])
    h = _apply(p)
    assert h.nack and "does not carry expert" in h.nack and h.landed == [] and p.stats["swap"]["lane_checksum_nacks"] == 1 and _ack(p)[1][:8] == P.NACK_FP


def test_a_lane_that_cannot_be_built_leaves_the_mailbox_and_no_swap_lane_in_the_reply(monkeypatch):
    """review A2: LaneStaging / LaneUp failing at start is named, not a dead peer; kind 'lane' (no mailbox) has nothing to fall back to."""
    def boom(*a, **k):
        raise RuntimeError("pin failed")

    monkeypatch.setattr(P, "LaneStaging", boom)
    p = P.V100Peer.__new__(P.V100Peer)
    p.rank, p.dev, p.lane, p.lane_up = 3, torch.device("cpu"), "sentinel", "sentinel"
    sw0 = {"lane": {"slots": 2, "stride": 4096, "payload_bytes": 1}, "kind": "shm"}
    p._build_lane(sw0, "x", "/tmp")
    assert p.lane is None and p.lane_up is None
    sw0["kind"] = "lane"
    with pytest.raises(P.V100PeerError, match="no mailbox"):
        p._build_lane(sw0, "x", "/tmp")


# ============================================================================================================ PREPARE
def test_a_prepare_pushes_payload_checksum_flag_then_a_fence_read_and_the_header_last():
    p = _peer()
    order = []
    tgt = p.lane_up.t

    def put(off, x):
        order.append((off, x.numel()))
        tgt[off:off + x.numel()].copy_(x)

    orig = p.lane_up.push
    orig_fence = p.lane_up._fence

    def fence(off):
        order.append((off, "fence4"))
        orig_fence(off)

    p.lane_up.push = lambda j, job, L, e, pay: orig(j, job, L, e, pay, put=put, fence=fence)
    _post(p, P.KIND_PREPARE, 6, [(0, 10, T4, 0, K0 + 2)])
    _apply(p)
    b = 2 * STRIDE
    # valid=0, payload, checksum, flag, the 4-byte fence READ of the same window, header LAST
    assert order[3 + 1] == (b, "fence4") and [o for o, _n in order] == [b, b + 64, b + 16, b + 32, b, b]
    assert [n for _o, n in order] == [16, NB, 16, 4, "fence4", 16] and p.lane_up.fences == 1
    row = tgt[b:b + STRIDE]
    assert tuple(row[:16].view(torch.int32).tolist()) == (6, 0, 10, 1) and torch.equal(row[64:64 + NB], PAY_UP)
    assert torch.equal(row[16:32].view(torch.int64), sc.payload_checksum_row(row, NB)) and int(row[32:36].view(torch.int32)[0]) == 1
    sw = p.stats["swap"]
    assert sw["lane_prepared"] == 1 and sw["lane_bytes_up"] == NB and p.ing.local_of(0, 10) == 0  # nothing released by a PREPARE


def test_a_prepare_of_a_missing_expert_is_refused_and_pushes_nothing():
    p = _peer()
    _post(p, P.KIND_PREPARE, 6, [(0, 77, T4, 0, K0)])
    _apply(p)       # the map does not know the expert in this slot either: refused at the boundary, named
    assert _ack(p)[1][:8] == P.NACK_FP and not bool(p.lane_up.t.any())


# ============================================================================================================ COMMIT without LAND
def test_a_commit_without_land_finds_the_row_by_header_in_the_staging():
    p = _peer(cap=4)
    pay = _write_row(p.lane, 2, 9, 0, 20)
    _post(p, P.KIND_COMMIT, 9, [(0, 20, T4, 2, -1)])
    p._apply_control()
    nb = _codec().nbytes       # same codec window the LAND path reads (payload bytes + aligned exact-scale slot)
    buf = p.ing.bufs[(0, 20)]
    assert p.ing.ingested == [(0, 20)] and buf.numel() == nb and torch.equal(buf[:NB], pay)
    assert torch.equal(buf[NB:], torch.zeros(nb - NB, dtype=torch.uint8))   # the staging behind the payload: untouched zeros of the window
    assert _ack(p)[1][:8] != P.NACK_FP and p.stats["swap"]["committed_in"] == 1


def test_a_commit_over_a_corrupt_staging_row_is_refused_whole():
    p = _peer(cap=4)
    _write_row(p.lane, 2, 9, 0, 20, corrupt=True)
    fp0 = P.tier_map_digest_np(p.tier_of, p.slot_of, p.cpu_row)
    _post(p, P.KIND_COMMIT, 9, [(0, 20, T4, 2, -1)], fp=b"\x01" * 8)
    p._apply_control()
    assert _ack(p)[1][:8] == P.NACK_FP and p.ing.ingested == []
    assert P.tier_map_digest_np(p.tier_of, p.slot_of, p.cpu_row) == fp0


def test_a_commit_without_land_and_without_any_row_is_refused():
    p = _peer(cap=4)
    _post(p, P.KIND_COMMIT, 9, [(0, 20, T4, 2, -1)], fp=b"\x01" * 8)
    p._apply_control()
    assert _ack(p)[1][:8] == P.NACK_FP


# ============================================================================================================ §3b
def test_the_job_line_names_the_halves_the_bytes_and_the_rate(capsys):
    p = _peer(cap=4)
    _write_row(p.lane, 0, 9, 0, 20)
    _post(p, P.KIND_LAND, 9, [(0, 20, T4, 2, K0)])
    _apply(p)
    out = capsys.readouterr().out
    assert "FORMHP-V100-LANE-EFFECT" in out and "1 half(s) over the lane" in out and "MiB/s" in out and "checksum_nacks=0" in out
